#!/usr/bin/env python3
"""
Aquarius Capacity-Scaling Energy Benchmark on One Tesla T4 (GPU 0, NVML protocol).

Measures how energy per run and per unit of work scale as problem size grows:
  1. Fluid level (batched 3D D3Q19 TRT-LBM at d = 8):
       N in [1, 4, 16, 64, 256] independent A10 junctions in one batched GPU simulation,
       settling all four inputs {(0,0), (0,1), (1,0), (1,1)}.
       Reports joules per batched run, joules per junction settle, and capacity per joule.
  2. Junction level (levelised 200-junction Aquarius A10 Fibonacci machine, 464 evals/tick):
       M in [1, 16, 256, 4096, 65536, 1048576] independent machines.
       Reports joules per batch-tick, joules per machine-tick, and capacity per joule.
  3. Native (8-bit Fibonacci add CUDA kernel):
       M in [1, 16, 256, 4096, 65536, 1048576] independent machines.
       Reports joules per batch-tick, joules per machine-tick, and capacity per joule.

Every size is held for >= 30 s (target 32 s), idle-subtracted using NVML
nvmlDeviceGetTotalEnergyConsumption on GPU 0, repeated 3 times, with exact verification
on every checkpoint and every junction settle.
"""
from __future__ import annotations

import ctypes
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR
for p in Path("/kaggle/input").rglob("triodos_lbm.py") if Path("/kaggle/input").exists() else []:
    DATA_DIR = p.parent
    break
sys.path.insert(0, str(DATA_DIR))

import batched_lbm  # noqa: E402
import levelise  # noqa: E402
import triodos_lbm as lbm  # noqa: E402


# ---------------------------------------------------------------------------
# NVML Hardware Energy Counter (GPU 0, millijoules since driver load)
# ---------------------------------------------------------------------------

class NVMLMeter:
    def __init__(self, gpu_index: int = 0):
        self.gpu_index = gpu_index
        self.lib = ctypes.CDLL("libnvidia-ml.so.1")
        rc = self.lib.nvmlInit_v2()
        if rc != 0:
            raise RuntimeError(f"nvmlInit_v2 failed with rc={rc}")
        self.handle = ctypes.c_void_p()
        rc = self.lib.nvmlDeviceGetHandleByIndex_v2(gpu_index, ctypes.byref(self.handle))
        if rc != 0:
            raise RuntimeError(f"nvmlDeviceGetHandleByIndex_v2({gpu_index}) failed with rc={rc}")
        _ = self.energy_mj()

    def energy_mj(self) -> int:
        val = ctypes.c_ulonglong(0)
        rc = self.lib.nvmlDeviceGetTotalEnergyConsumption(self.handle, ctypes.byref(val))
        if rc != 0:
            raise RuntimeError(f"nvmlDeviceGetTotalEnergyConsumption failed with rc={rc}")
        return int(val.value)

    def power_w(self) -> float:
        val = ctypes.c_uint(0)
        rc = self.lib.nvmlDeviceGetPowerUsage(self.handle, ctypes.byref(val))
        return float(val.value) / 1000.0 if rc == 0 else float("nan")

    def temp_c(self) -> int:
        val = ctypes.c_uint(0)
        rc = self.lib.nvmlDeviceGetTemperature(self.handle, 0, ctypes.byref(val))
        return int(val.value) if rc == 0 else -1

    def sm_clock_mhz(self) -> int:
        val = ctypes.c_uint(0)
        rc = self.lib.nvmlDeviceGetClockInfo(self.handle, 1, ctypes.byref(val))
        return int(val.value) if rc == 0 else -1

    def close(self) -> None:
        self.lib.nvmlShutdown()


# ---------------------------------------------------------------------------
# Reference Fibonacci mod 256 (Pisano period pi(256) = 384)
# ---------------------------------------------------------------------------

def build_fib_mod256_table() -> List[int]:
    a, b = 0, 1
    table = [0]
    for _ in range(384):
        table.append(b)
        a, b = b, (a + b) & 0xFF
    assert table[384] == 0 and ((table[383] + table[384]) & 0xFF) == 1
    return table


FIB_MOD256 = build_fib_mod256_table()


def fib_pair_mod256(k: int) -> Tuple[int, int]:
    idx = k % 384
    return FIB_MOD256[idx], FIB_MOD256[(idx + 1) % 384]


# ---------------------------------------------------------------------------
# CUDA Kernel Compilation & Binding
# ---------------------------------------------------------------------------

class LevelOpC(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_uint8),
        ("out0", ctypes.c_uint8),
        ("a0", ctypes.c_uint8),
        ("b0", ctypes.c_uint8),
        ("out1", ctypes.c_uint8),
        ("a1", ctypes.c_uint8),
        ("b1", ctypes.c_uint8),
        ("pad", ctypes.c_uint8),
    ]


def compile_cuda_kernels(cu_path: Path, work_dir: Path) -> ctypes.CDLL:
    major, minor = torch.cuda.get_device_capability(0)
    arch = f"sm_{major}{minor}"
    so_path = work_dir / "libfib_kernels.so"
    cmd_so = [
        "nvcc", "-O3", f"-arch={arch}",
        "-Xcompiler", "-fPIC", "-shared",
        str(cu_path), "-o", str(so_path),
    ]
    print("Compiling CUDA kernels:", " ".join(cmd_so), flush=True)
    subprocess.run(cmd_so, check=True)

    lib = ctypes.CDLL(str(so_path))
    lib.upload_netlist_constants.argtypes = [
        ctypes.POINTER(LevelOpC), ctypes.c_int,
        ctypes.POINTER(LevelOpC), ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.upload_netlist_constants.restype = ctypes.c_int
    lib.launch_fib_native.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.launch_fib_native.restype = ctypes.c_int
    lib.launch_fib_junction.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.launch_fib_junction.restype = ctypes.c_int
    lib.launch_extract_regs.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    lib.launch_extract_regs.restype = ctypes.c_int
    lib.launch_verify_a10.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    lib.launch_verify_a10.restype = ctypes.c_int
    return lib


def upload_netlist(lib: ctypes.CDLL, spec: dict, ops_p1: list, ops_p2: list) -> None:
    arr_p1 = (LevelOpC * len(ops_p1))(*[LevelOpC(*op, 0) for op in ops_p1])
    arr_p2 = (LevelOpC * len(ops_p2))(*[LevelOpC(*op, 0) for op in ops_p2])
    reg_a_q = (ctypes.c_uint8 * 8)(*spec["regAQ"])
    reg_b_q = (ctypes.c_uint8 * 8)(*spec["regBQ"])
    jun_a = (ctypes.c_uint8 * 200)(*[j["inA"] for j in spec["junctions"]])
    jun_b = (ctypes.c_uint8 * 200)(*[j["inB"] for j in spec["junctions"]])
    rc = lib.upload_netlist_constants(arr_p1, len(ops_p1), arr_p2, len(ops_p2), reg_a_q, reg_b_q, jun_a, jun_b)
    if rc != 0:
        raise RuntimeError(f"upload_netlist_constants CUDA error {rc}")


def init_junction_state_gpu(spec: dict, M: int) -> torch.Tensor:
    init_vec = levelise.create_init_state(spec, 0, 1)
    init_t = torch.tensor(init_vec, dtype=torch.uint8, device="cuda:0")
    return init_t[:, None].expand(spec["totalSignals"], M).contiguous()


# ---------------------------------------------------------------------------
# Verification of Batched LBM vs Unmodified triodos_lbm.py
# ---------------------------------------------------------------------------

def verify_batched_lbm_equivalence(
    mesh: Dict[str, object],
    phys: lbm.TriodosPhysics,
    bat_solver: batched_lbm.BatchedTriodosLBMSolver,
) -> Dict[str, object]:
    ref_solver = lbm.TriodosLBMSolver(mesh, phys, use_gpu=True)
    dP = phys.dP_Pa
    max_diff_n1 = 0.0
    max_diff_n4 = 0.0
    max_err_dP = 0.0
    for a_bit in (0, 1):
        for b_bit in (0, 1):
            p_ports = (a_bit * dP, b_bit * dP, 0.0)
            r_ref = ref_solver.run_case(p_ports, kelvin_shift_Pa=0.0, max_steps=8000)
            r_n1 = bat_solver.run_batch(1, p_ports, max_steps=8000)
            r_n4 = bat_solver.run_batch(4, p_ports, max_steps=8000)
            assert r_n1["steps"] == r_ref["steps"] and r_n4["steps"] == r_ref["steps"], (
                f"Step mismatch at ({a_bit},{b_bit}): ref={r_ref['steps']} n1={r_n1['steps']} n4={r_n4['steps']}"
            )
            d1 = abs(float(r_n1["p_node_center_Pa"][0]) - float(r_ref["p_node_center_Pa"]))
            d4 = float(np.max(np.abs(r_n4["p_node_center_Pa"] - float(r_ref["p_node_center_Pa"]))))
            max_diff_n1 = max(max_diff_n1, d1)
            max_diff_n4 = max(max_diff_n4, d4)
            p_ex = ((a_bit + b_bit) / 3.0) * dP
            max_err_dP = max(max_err_dP, float(np.max(np.abs(r_n4["p_node_center_Pa"] - p_ex))) / dP)
    assert max_diff_n1 < 1e-12 and max_diff_n4 < 1e-12, (
        f"Batched LBM diverged from triodos_lbm.py: d1={max_diff_n1}, d4={max_diff_n4}"
    )
    del ref_solver
    torch.cuda.empty_cache()
    res = {
        "max_abs_diff_Pa_N1_vs_ref": max_diff_n1,
        "max_abs_diff_Pa_N4_vs_ref": max_diff_n4,
        "max_err_of_dP": max_err_dP,
        "passed": True,
    }
    print(f"Batched LBM equivalence vs triodos_lbm.py PASS: max_diff_N1={max_diff_n1:.2e} Pa, max_diff_N4={max_diff_n4:.2e} Pa, max_err={max_err_dP*100:.3f}% dP", flush=True)
    return res


# ---------------------------------------------------------------------------
# Idle & Per-Size Calibration
# ---------------------------------------------------------------------------

def measure_idle(meter: NVMLMeter, target_s: float = 32.0) -> Dict[str, object]:
    torch.cuda.synchronize(0)
    time.sleep(5.0)
    temp_start = meter.temp_c()
    p_samples = []
    e0 = meter.energy_mj()
    t0 = time.perf_counter()
    while True:
        rem = target_s - (time.perf_counter() - t0)
        if rem <= 0.0:
            break
        p_samples.append(meter.power_w())
        time.sleep(min(1.0, rem))
    t1 = time.perf_counter()
    e1 = meter.energy_mj()
    dt = t1 - t0
    de_j = (e1 - e0) / 1000.0
    return {
        "dt_s": dt,
        "e0_mJ": e0,
        "e1_mJ": e1,
        "dE_J": de_j,
        "power_W": de_j / dt,
        "power_sample_mean_W": float(np.mean(p_samples)) if p_samples else de_j / dt,
        "power_sample_std_W": float(np.std(p_samples)) if p_samples else 0.0,
        "temp_start_C": temp_start,
        "temp_end_C": meter.temp_c(),
    }


def calibrate_chunks_for_M(
    lib: ctypes.CDLL,
    spec: dict,
    M_list: List[int],
    n_ops_p1: int,
    n_ops_p2: int,
    target_chk_s: float = 2.5,
) -> Tuple[Dict[int, int], Dict[int, int]]:
    k1_map: Dict[int, int] = {}
    k2_map: Dict[int, int] = {}
    for M in M_list:
        # Calibrate Way 2
        sig = init_junction_state_gpu(spec, M)
        probe_t2 = 5000 if M <= 4096 else 500
        torch.cuda.synchronize(0)
        t0 = time.perf_counter()
        rc = lib.launch_fib_junction(sig.data_ptr(), M, n_ops_p1, n_ops_p2, probe_t2)
        assert rc == 0
        torch.cuda.synchronize(0)
        dt2 = max(time.perf_counter() - t0, 1e-6)
        rate2 = probe_t2 / dt2
        # Pick clean chunk (~2.5s per checkpoint, not multiple of 384, <= 20_000_000)
        step2 = 1000 if rate2 * target_chk_s >= 5000 else 100
        k2 = max(100, min(20_000_000, int(round(rate2 * target_chk_s / step2) * step2)))
        if k2 % 384 == 0:
            k2 += step2
        k2_map[M] = k2
        del sig

        # Calibrate Way 1
        a = torch.zeros(M, dtype=torch.uint8, device="cuda:0")
        b = torch.ones(M, dtype=torch.uint8, device="cuda:0")
        probe_t1 = 50_000_000 if M <= 4096 else 2_000_000
        torch.cuda.synchronize(0)
        t0 = time.perf_counter()
        rc = lib.launch_fib_native(a.data_ptr(), b.data_ptr(), M, probe_t1)
        assert rc == 0
        torch.cuda.synchronize(0)
        dt1 = max(time.perf_counter() - t0, 1e-6)
        rate1 = probe_t1 / dt1
        # Cap at 500_000_000 so int32 n_ticks never overflows and each launch stays ~0.5-2.5s
        k1 = max(10_000, min(500_000_000, int(round(rate1 * target_chk_s / 10_000.0) * 10_000)))
        if k1 % 384 == 0:
            k1 += 10_000
        k1_map[M] = k1
        del a, b
        torch.cuda.empty_cache()
        print(f"Calibrate M={M:>9,}: Way1 rate={rate1:,.0f} t/s -> K1={k1:,}; Way2 rate={rate2:,.1f} t/s -> K2={k2:,}", flush=True)
    return k1_map, k2_map


# ---------------------------------------------------------------------------
# Measurement Runners (Way 2, Way 1, Way 3 Batched)
# ---------------------------------------------------------------------------

def run_way2_for_M(
    meter: NVMLMeter,
    lib: ctypes.CDLL,
    spec: dict,
    M: int,
    n_ops_p1: int,
    n_ops_p2: int,
    k2_chk: int,
    p_idle_w: float,
    target_s: float = 32.0,
) -> Tuple[Dict[str, object], List[Tuple[int, np.ndarray, np.ndarray]]]:
    # Warmup
    sig_w = init_junction_state_gpu(spec, M)
    rc = lib.launch_fib_junction(sig_w.data_ptr(), M, n_ops_p1, n_ops_p2, max(100, k2_chk // 3))
    assert rc == 0
    torch.cuda.synchronize(0)
    del sig_w

    sig = init_junction_state_gpu(spec, M)
    reg_a = torch.empty(M, dtype=torch.uint8, device="cuda:0")
    reg_b = torch.empty(M, dtype=torch.uint8, device="cuda:0")
    torch.cuda.synchronize(0)

    checkpoints_host: List[Tuple[int, np.ndarray, np.ndarray]] = []
    total_ticks = 0
    temp_start = meter.temp_c()
    clk_start = meter.sm_clock_mhz()

    e0 = meter.energy_mj()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < target_s:
        rc = lib.launch_fib_junction(sig.data_ptr(), M, n_ops_p1, n_ops_p2, k2_chk)
        if rc != 0:
            raise RuntimeError(f"launch_fib_junction CUDA error {rc}")
        total_ticks += k2_chk
        rc = lib.launch_extract_regs(sig.data_ptr(), reg_a.data_ptr(), reg_b.data_ptr(), M)
        if rc != 0:
            raise RuntimeError(f"launch_extract_regs CUDA error {rc}")
        exp_a, exp_b = fib_pair_mod256(total_ticks)
        if not (bool(torch.all(reg_a == exp_a).item()) and bool(torch.all(reg_b == exp_b).item())):
            raise AssertionError(f"Way 2 mismatch at M={M}, tick={total_ticks}")
        checkpoints_host.append((total_ticks, reg_a.cpu().numpy(), reg_b.cpu().numpy()))
    torch.cuda.synchronize(0)
    t1 = time.perf_counter()
    e1 = meter.energy_mj()

    # Post-run 200-junction A10 audit across ALL M machines
    mismatch_buf = torch.zeros(1, dtype=torch.int64, device="cuda:0")
    rc = lib.launch_verify_a10(sig.data_ptr(), M, mismatch_buf.data_ptr())
    assert rc == 0
    torch.cuda.synchronize(0)
    a10_mismatches = int(mismatch_buf.item())
    if a10_mismatches != 0:
        raise AssertionError(f"Way 2 A10 audit failed at M={M}: {a10_mismatches} mismatches")

    del sig, reg_a, reg_b, mismatch_buf
    torch.cuda.empty_cache()

    dt = t1 - t0
    de_gross_j = (e1 - e0) / 1000.0
    de_idle_j = p_idle_w * dt
    de_net_j = de_gross_j - de_idle_j
    total_machine_ticks = M * total_ticks
    return {
        "M": M,
        "ticks_per_machine": total_ticks,
        "total_machine_ticks": total_machine_ticks,
        "checkpoints": len(checkpoints_host),
        "k_chunk": k2_chk,
        "a10_mismatches": a10_mismatches,
        "dt_s": dt,
        "e0_mJ": e0,
        "e1_mJ": e1,
        "dE_gross_J": de_gross_j,
        "dE_idle_matched_J": de_idle_j,
        "dE_net_J": de_net_j,
        "power_gross_W": de_gross_j / dt,
        "power_net_W": de_net_j / dt,
        "batch_ticks_per_s": total_ticks / dt,
        "machine_ticks_per_s": total_machine_ticks / dt,
        "J_per_batch_tick_net": de_net_j / total_ticks,
        "J_per_batch_tick_gross": de_gross_j / total_ticks,
        "J_per_machine_tick_net": de_net_j / total_machine_ticks,
        "J_per_machine_tick_gross": de_gross_j / total_machine_ticks,
        "machine_ticks_per_J_net": (total_machine_ticks / de_net_j) if de_net_j > 0 else float("nan"),
        "machine_ticks_per_J_gross": total_machine_ticks / de_gross_j,
        "temp_start_C": temp_start,
        "temp_end_C": meter.temp_c(),
        "sm_clock_start_MHz": clk_start,
        "sm_clock_end_MHz": meter.sm_clock_mhz(),
    }, checkpoints_host


def run_way1_for_M(
    meter: NVMLMeter,
    lib: ctypes.CDLL,
    M: int,
    k1_chk: int,
    way2_checkpoints: List[Tuple[int, np.ndarray, np.ndarray]],
    p_idle_w: float,
    target_s: float = 32.0,
) -> Dict[str, object]:
    # Warmup
    aw = torch.zeros(M, dtype=torch.uint8, device="cuda:0")
    bw = torch.ones(M, dtype=torch.uint8, device="cuda:0")
    rc = lib.launch_fib_native(aw.data_ptr(), bw.data_ptr(), M, max(10_000, k1_chk // 3))
    assert rc == 0
    torch.cuda.synchronize(0)
    del aw, bw

    # Verify bit-exact parity against EVERY Way 2 checkpoint across ALL M machines
    reg_a = torch.zeros(M, dtype=torch.uint8, device="cuda:0")
    reg_b = torch.ones(M, dtype=torch.uint8, device="cuda:0")
    cur_k = 0
    for chk_k, w2_a, w2_b in way2_checkpoints:
        dk = chk_k - cur_k
        rc = lib.launch_fib_native(reg_a.data_ptr(), reg_b.data_ptr(), M, dk)
        assert rc == 0
        torch.cuda.synchronize(0)
        cur_k = chk_k
        w1_a = reg_a.cpu().numpy()
        w1_b = reg_b.cpu().numpy()
        exp_a, exp_b = fib_pair_mod256(cur_k)
        if not (np.array_equal(w1_a, w2_a) and np.array_equal(w1_b, w2_b)):
            raise AssertionError(f"Way 1 vs Way 2 register mismatch at M={M}, k={cur_k}")
        if not (np.all(w1_a == exp_a) and np.all(w1_b == exp_b)):
            raise AssertionError(f"Way 1 F(k) mismatch at M={M}, k={cur_k}")

    # Reset cleanly to (0, 1) and run timed >= 30s measurement
    reg_a.zero_()
    reg_b.fill_(1)
    torch.cuda.synchronize(0)

    total_ticks = 0
    n_chk = 0
    temp_start = meter.temp_c()
    clk_start = meter.sm_clock_mhz()

    e0 = meter.energy_mj()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < target_s:
        rc = lib.launch_fib_native(reg_a.data_ptr(), reg_b.data_ptr(), M, k1_chk)
        if rc != 0:
            raise RuntimeError(f"launch_fib_native CUDA error {rc}")
        total_ticks += k1_chk
        n_chk += 1
        exp_a, exp_b = fib_pair_mod256(total_ticks)
        if not (bool(torch.all(reg_a == exp_a).item()) and bool(torch.all(reg_b == exp_b).item())):
            raise AssertionError(f"Way 1 timed mismatch at M={M}, tick={total_ticks}")
    torch.cuda.synchronize(0)
    t1 = time.perf_counter()
    e1 = meter.energy_mj()

    del reg_a, reg_b
    torch.cuda.empty_cache()

    dt = t1 - t0
    de_gross_j = (e1 - e0) / 1000.0
    de_idle_j = p_idle_w * dt
    de_net_j = de_gross_j - de_idle_j
    total_machine_ticks = M * total_ticks
    return {
        "M": M,
        "ticks_per_machine": total_ticks,
        "total_machine_ticks": total_machine_ticks,
        "checkpoints_timed": n_chk,
        "parity_checkpoints_vs_way2": len(way2_checkpoints),
        "k_chunk": k1_chk,
        "dt_s": dt,
        "e0_mJ": e0,
        "e1_mJ": e1,
        "dE_gross_J": de_gross_j,
        "dE_idle_matched_J": de_idle_j,
        "dE_net_J": de_net_j,
        "power_gross_W": de_gross_j / dt,
        "power_net_W": de_net_j / dt,
        "batch_ticks_per_s": total_ticks / dt,
        "machine_ticks_per_s": total_machine_ticks / dt,
        "J_per_batch_tick_net": de_net_j / total_ticks,
        "J_per_batch_tick_gross": de_gross_j / total_ticks,
        "J_per_machine_tick_net": de_net_j / total_machine_ticks,
        "J_per_machine_tick_gross": de_gross_j / total_machine_ticks,
        "machine_ticks_per_J_net": (total_machine_ticks / de_net_j) if de_net_j > 0 else float("nan"),
        "machine_ticks_per_J_gross": total_machine_ticks / de_gross_j,
        "temp_start_C": temp_start,
        "temp_end_C": meter.temp_c(),
        "sm_clock_start_MHz": clk_start,
        "sm_clock_end_MHz": meter.sm_clock_mhz(),
    }


def run_way3_batched_for_N(
    meter: NVMLMeter,
    solver: batched_lbm.BatchedTriodosLBMSolver,
    phys: lbm.TriodosPhysics,
    batch_N: int,
    evals_per_tick: int,
    p_idle_w: float,
    target_s: float = 32.0,
) -> Dict[str, object]:
    dP = phys.dP_Pa
    P_c = 0.5 * dP
    inputs = [(0, 0), (0, 1), (1, 0), (1, 1)]

    # Warmup (1 batched settle on (1, 0))
    torch.cuda.reset_peak_memory_stats(0)
    _ = solver.run_batch(batch_N, (1 * dP, 0 * dP, 0.0), max_steps=8000)
    torch.cuda.synchronize(0)

    batched_runs = 0
    full_cycles = 0
    max_err_dP = 0.0
    total_lbm_steps = 0
    temp_start = meter.temp_c()
    clk_start = meter.sm_clock_mhz()

    e0 = meter.energy_mj()
    t0 = time.perf_counter()
    # Always finish complete 4-input cycles so all 4 inputs {(0,0),(0,1),(1,0),(1,1)} are settled equally
    while time.perf_counter() - t0 < target_s:
        for a_bit, b_bit in inputs:
            res = solver.run_batch(batch_N, (a_bit * dP, b_bit * dP, 0.0), max_steps=8000)
            p_arr = res["p_node_center_Pa"]  # (N,)
            p_ex = ((a_bit + b_bit) / 3.0) * dP
            errs = np.abs(p_arr - p_ex) / dP
            err_max = float(np.max(errs))
            if err_max >= 0.01:
                raise AssertionError(f"Fluid N={batch_N} ({a_bit},{b_bit}) error {err_max*100:.3f}% >= 1% dP")
            bits = (p_arr < P_c).astype(np.int64)
            expected_nand = 1 - a_bit * b_bit
            if not np.all(bits == expected_nand):
                raise AssertionError(f"Fluid N={batch_N} ({a_bit},{b_bit}) NAND mismatch!")
            max_err_dP = max(max_err_dP, err_max)
            total_lbm_steps += int(res["steps"])
            batched_runs += 1
        full_cycles += 1
    torch.cuda.synchronize(0)
    t1 = time.perf_counter()
    e1 = meter.energy_mj()
    peak_mem_mb = torch.cuda.max_memory_allocated(0) / (1024.0 * 1024.0)
    torch.cuda.empty_cache()

    dt = t1 - t0
    de_gross_j = (e1 - e0) / 1000.0
    de_idle_j = p_idle_w * dt
    de_net_j = de_gross_j - de_idle_j
    total_settles = batched_runs * batch_N

    j_per_run_net = de_net_j / batched_runs
    j_per_run_gross = de_gross_j / batched_runs
    j_per_settle_net = de_net_j / total_settles
    j_per_settle_gross = de_gross_j / total_settles

    return {
        "N": batch_N,
        "cells_per_d": int(solver.mesh["cells_per_d"]),
        "n_fluid_per_junction": solver.n_fluid,
        "total_fluid_nodes": batch_N * solver.n_fluid,
        "peak_vram_MB": peak_mem_mb,
        "batched_runs": batched_runs,
        "full_4input_cycles": full_cycles,
        "total_junction_settles": total_settles,
        "mean_lbm_steps_per_run": total_lbm_steps / float(batched_runs),
        "max_err_of_dP": max_err_dP,
        "dt_s": dt,
        "e0_mJ": e0,
        "e1_mJ": e1,
        "dE_gross_J": de_gross_j,
        "dE_idle_matched_J": de_idle_j,
        "dE_net_J": de_net_j,
        "power_gross_W": de_gross_j / dt,
        "power_net_W": de_net_j / dt,
        "runs_per_s": batched_runs / dt,
        "settles_per_s": total_settles / dt,
        "J_per_run_net": j_per_run_net,
        "J_per_run_gross": j_per_run_gross,
        "J_per_4input_cycle_net": de_net_j / full_cycles,
        "J_per_4input_cycle_gross": de_gross_j / full_cycles,
        "J_per_settle_net": j_per_settle_net,
        "J_per_settle_gross": j_per_settle_gross,
        "J_per_fib_step_net": j_per_settle_net * evals_per_tick,
        "J_per_fib_step_gross": j_per_settle_gross * evals_per_tick,
        "settles_per_J_net": (total_settles / de_net_j) if de_net_j > 0 else float("nan"),
        "settles_per_J_gross": total_settles / de_gross_j,
        "fib_steps_per_J_net": (total_settles / de_net_j / evals_per_tick) if de_net_j > 0 else float("nan"),
        "temp_start_C": temp_start,
        "temp_end_C": meter.temp_c(),
        "sm_clock_start_MHz": clk_start,
        "sm_clock_end_MHz": meter.sm_clock_mhz(),
    }


def stats(vals: List[float]) -> Dict[str, object]:
    return {
        "values": vals,
        "mean": float(statistics.mean(vals)),
        "stdev": float(statistics.stdev(vals)) if len(vals) > 1 else 0.0,
        "min": float(min(vals)),
        "max": float(max(vals)),
    }


def main() -> None:
    torch.cuda.set_device(0)
    work_dir = Path.cwd()
    gpu_name = torch.cuda.get_device_name(0)
    driver_info = subprocess.run(["nvidia-smi", "--version"], capture_output=True, text=True).stdout.strip()
    print(f"=== Aquarius Capacity-Scaling Energy Benchmark on {gpu_name} (cuda:0) ===", flush=True)
    print(driver_info, flush=True)

    meter = NVMLMeter(gpu_index=0)

    # Load and levelise 200-junction netlist
    spec = levelise.load_netlist(DATA_DIR / "fib_netlist.json")
    p1_levels = levelise.levelise_phase(spec, phi1=1, phi2=0)
    p2_levels = levelise.levelise_phase(spec, phi1=0, phi2=1)
    ops_p1 = levelise.compile_phase_ops(spec, p1_levels)
    ops_p2 = levelise.compile_phase_ops(spec, p2_levels)
    evals_per_tick = sum(len(l) for l in p1_levels) + sum(len(l) for l in p2_levels)
    print(f"Levelised netlist: {evals_per_tick} junction evals/tick", flush=True)

    lib = compile_cuda_kernels(DATA_DIR / "kernels.cu", work_dir)
    upload_netlist(lib, spec, ops_p1, ops_p2)

    M_list = [1, 16, 256, 4096, 65536, 1048576]
    N_list = [1, 4, 16, 64, 256]
    target_s = 32.0
    n_repeats = 3

    # Build 3D d=8 mesh & batched LBM solver, and verify exact equivalence vs triodos_lbm.py
    phys = lbm.TriodosPhysics()
    mesh_3d_d8 = lbm.build_sparse_triodos_mesh(3, phys, cells_per_d=8)
    bat_solver = batched_lbm.BatchedTriodosLBMSolver(mesh_3d_d8, phys, device=torch.device("cuda:0"))
    lbm_equiv = verify_batched_lbm_equivalence(mesh_3d_d8, phys, bat_solver)

    # Calibrate chunk sizes for all M
    k1_map, k2_map = calibrate_chunks_for_M(lib, spec, M_list, len(ops_p1), len(ops_p2), target_chk_s=2.5)

    # Brief 10s thermal pre-warmup so GPU starts Repeat 1 at steady thermal operating state (~70 C)
    print("Thermal stabilization warmup (10s)...", flush=True)
    wa = torch.zeros(1_048_576, dtype=torch.uint8, device="cuda:0")
    wb = torch.ones(1_048_576, dtype=torch.uint8, device="cuda:0")
    t_w0 = time.perf_counter()
    while time.perf_counter() - t_w0 < 10.0:
        assert lib.launch_fib_native(wa.data_ptr(), wb.data_ptr(), 1_048_576, 5_000_000) == 0
        torch.cuda.synchronize(0)
    del wa, wb
    torch.cuda.empty_cache()

    repeats = []
    for rep in range(1, n_repeats + 1):
        print(f"\n================ CAPACITY REPEAT {rep}/{n_repeats} ================", flush=True)
        idle_res = measure_idle(meter, target_s=target_s)
        p_idle = idle_res["power_W"]
        print(f"[Rep {rep}] Idle: {idle_res['dt_s']:.2f}s, P_idle={p_idle:.3f} W (T={idle_res['temp_start_C']}->{idle_res['temp_end_C']} C)", flush=True)

        way1_by_M = {}
        way2_by_M = {}
        for M in M_list:
            w2_res, w2_chks = run_way2_for_M(meter, lib, spec, M, len(ops_p1), len(ops_p2), k2_map[M], p_idle, target_s=target_s)
            w1_res = run_way1_for_M(meter, lib, M, k1_map[M], w2_chks, p_idle, target_s=target_s)
            del w2_chks
            way2_by_M[str(M)] = w2_res
            way1_by_M[str(M)] = w1_res
            print(
                f"  M={M:>9,} | Way2: P={w2_res['power_gross_W']:5.2f}W (net {w2_res['power_net_W']:5.2f}W) "
                f"batch={w2_res['J_per_batch_tick_net']:.3e} J/tick, per-m={w2_res['J_per_machine_tick_net']:.3e} J/mtick | "
                f"Way1: P={w1_res['power_gross_W']:5.2f}W (net {w1_res['power_net_W']:5.2f}W) "
                f"batch={w1_res['J_per_batch_tick_net']:.3e} J/tick, per-m={w1_res['J_per_machine_tick_net']:.3e} J/mtick",
                flush=True,
            )

        way3_by_N = {}
        for N in N_list:
            w3_res = run_way3_batched_for_N(meter, bat_solver, phys, N, evals_per_tick, p_idle, target_s=target_s)
            way3_by_N[str(N)] = w3_res
            print(
                f"  Fluid N={N:>3d} | P={w3_res['power_gross_W']:5.2f}W (net {w3_res['power_net_W']:5.2f}W) "
                f"VRAM={w3_res['peak_vram_MB']:6.1f}MB runs={w3_res['batched_runs']:2d} "
                f"J/run={w3_res['J_per_run_net']:7.3f} J/settle={w3_res['J_per_settle_net']:6.3f} "
                f"err={w3_res['max_err_of_dP']*100:.3f}%",
                flush=True,
            )

        repeats.append({
            "repeat": rep,
            "idle": idle_res,
            "way1_native_by_M": way1_by_M,
            "way2_junction_by_M": way2_by_M,
            "way3_fluid_d8_by_N": way3_by_N,
        })

    meter.close()

    # Aggregate statistics across 3 repeats
    summary_w1 = {}
    summary_w2 = {}
    for M in M_list:
        ms = str(M)
        summary_w1[ms] = {
            "M": M,
            "power_gross_W": stats([r["way1_native_by_M"][ms]["power_gross_W"] for r in repeats]),
            "power_net_W": stats([r["way1_native_by_M"][ms]["power_net_W"] for r in repeats]),
            "machine_ticks_per_s": stats([r["way1_native_by_M"][ms]["machine_ticks_per_s"] for r in repeats]),
            "J_per_batch_tick_net": stats([r["way1_native_by_M"][ms]["J_per_batch_tick_net"] for r in repeats]),
            "J_per_batch_tick_gross": stats([r["way1_native_by_M"][ms]["J_per_batch_tick_gross"] for r in repeats]),
            "J_per_machine_tick_net": stats([r["way1_native_by_M"][ms]["J_per_machine_tick_net"] for r in repeats]),
            "J_per_machine_tick_gross": stats([r["way1_native_by_M"][ms]["J_per_machine_tick_gross"] for r in repeats]),
            "machine_ticks_per_J_net": stats([r["way1_native_by_M"][ms]["machine_ticks_per_J_net"] for r in repeats]),
        }
        summary_w2[ms] = {
            "M": M,
            "power_gross_W": stats([r["way2_junction_by_M"][ms]["power_gross_W"] for r in repeats]),
            "power_net_W": stats([r["way2_junction_by_M"][ms]["power_net_W"] for r in repeats]),
            "machine_ticks_per_s": stats([r["way2_junction_by_M"][ms]["machine_ticks_per_s"] for r in repeats]),
            "J_per_batch_tick_net": stats([r["way2_junction_by_M"][ms]["J_per_batch_tick_net"] for r in repeats]),
            "J_per_batch_tick_gross": stats([r["way2_junction_by_M"][ms]["J_per_batch_tick_gross"] for r in repeats]),
            "J_per_machine_tick_net": stats([r["way2_junction_by_M"][ms]["J_per_machine_tick_net"] for r in repeats]),
            "J_per_machine_tick_gross": stats([r["way2_junction_by_M"][ms]["J_per_machine_tick_gross"] for r in repeats]),
            "machine_ticks_per_J_net": stats([r["way2_junction_by_M"][ms]["machine_ticks_per_J_net"] for r in repeats]),
        }

    summary_w3 = {}
    for N in N_list:
        ns = str(N)
        summary_w3[ns] = {
            "N": N,
            "total_fluid_nodes": N * bat_solver.n_fluid,
            "peak_vram_MB": max(r["way3_fluid_d8_by_N"][ns]["peak_vram_MB"] for r in repeats),
            "power_gross_W": stats([r["way3_fluid_d8_by_N"][ns]["power_gross_W"] for r in repeats]),
            "power_net_W": stats([r["way3_fluid_d8_by_N"][ns]["power_net_W"] for r in repeats]),
            "settles_per_s": stats([r["way3_fluid_d8_by_N"][ns]["settles_per_s"] for r in repeats]),
            "J_per_run_net": stats([r["way3_fluid_d8_by_N"][ns]["J_per_run_net"] for r in repeats]),
            "J_per_run_gross": stats([r["way3_fluid_d8_by_N"][ns]["J_per_run_gross"] for r in repeats]),
            "J_per_4input_cycle_net": stats([r["way3_fluid_d8_by_N"][ns]["J_per_4input_cycle_net"] for r in repeats]),
            "J_per_settle_net": stats([r["way3_fluid_d8_by_N"][ns]["J_per_settle_net"] for r in repeats]),
            "J_per_settle_gross": stats([r["way3_fluid_d8_by_N"][ns]["J_per_settle_gross"] for r in repeats]),
            "J_per_fib_step_net": stats([r["way3_fluid_d8_by_N"][ns]["J_per_fib_step_net"] for r in repeats]),
            "settles_per_J_net": stats([r["way3_fluid_d8_by_N"][ns]["settles_per_J_net"] for r in repeats]),
            "fib_steps_per_J_net": stats([r["way3_fluid_d8_by_N"][ns]["fib_steps_per_J_net"] for r in repeats]),
        }

    out = {
        "gpu_name": gpu_name,
        "gpu_index": 0,
        "driver_info": driver_info,
        "torch_version": torch.__version__,
        "cuda_capability": list(torch.cuda.get_device_capability(0)),
        "energy_method": "NVML nvmlDeviceGetTotalEnergyConsumption (libnvidia-ml.so.1, millijoules since driver load)",
        "target_window_s": target_s,
        "n_repeats": n_repeats,
        "netlist_evals_per_tick": evals_per_tick,
        "M_sweep": M_list,
        "N_sweep": N_list,
        "lbm_equivalence_check": lbm_equiv,
        "idle_power_W": stats([r["idle"]["power_W"] for r in repeats]),
        "summary_way1_native": summary_w1,
        "summary_way2_junction": summary_w2,
        "summary_way3_fluid_d8": summary_w3,
        "repeats": repeats,
    }

    out_path = work_dir / "capacity_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDONE: wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
