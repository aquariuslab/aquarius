#!/usr/bin/env python3
"""
Aquarius Energy-per-Fibonacci-Step GPU Benchmark (Ways 1, 2, 3 + Idle Baseline).

Runs strictly on one GPU (cuda:0) for >= 60 s per measurement, repeated 3 times:
  - Idle baseline (>= 60 s)
  - Way 1 (Native): 8-bit Fibonacci add per machine per tick (CUDA kernel)
  - Way 2 (Junction level): levelised 200-junction Aquarius Theorem A10 processor,
    both clock phases per tick (464 junction evaluations/tick, CUDA kernel)
  - Way 3 (Fluid level): single A10 junction settled by unmodified triodos_lbm.py
    at 3D resolutions reaching the paper's levels within 1% of dP (d=8 and d=16),
    multiplied by 464 junction evaluations/tick.

Board energy is read before and after every run via NVML
nvmlDeviceGetTotalEnergyConsumption (millijoules since driver load) on GPU 0.
"""
from __future__ import annotations

import ctypes
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

# Locate mounted Kaggle dataset files (or local job directory when testing locally)
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR
for p in Path("/kaggle/input").rglob("triodos_lbm.py") if Path("/kaggle/input").exists() else []:
    DATA_DIR = p.parent
    break
sys.path.insert(0, str(DATA_DIR))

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
        # Verify energy counter is supported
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
        if rc != 0:
            return float("nan")
        return float(val.value) / 1000.0

    def temp_c(self) -> int:
        val = ctypes.c_uint(0)
        rc = self.lib.nvmlDeviceGetTemperature(self.handle, 0, ctypes.byref(val))
        return int(val.value) if rc == 0 else -1

    def sm_clock_mhz(self) -> int:
        val = ctypes.c_uint(0)
        # NVML_CLOCK_SM = 1
        rc = self.lib.nvmlDeviceGetClockInfo(self.handle, 1, ctypes.byref(val))
        return int(val.value) if rc == 0 else -1

    def close(self) -> None:
        self.lib.nvmlShutdown()


# ---------------------------------------------------------------------------
# Reference Fibonacci table mod 256 (Pisano period pi(256) = 384)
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
# Compile CUDA kernels with nvcc and bind via ctypes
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
    ptx_path = work_dir / "kernels.ptx"

    cmd_so = [
        "nvcc",
        "-O3",
        f"-arch={arch}",
        "-Xcompiler",
        "-fPIC",
        "-shared",
        str(cu_path),
        "-o",
        str(so_path),
    ]
    print("Compiling CUDA kernels:", " ".join(cmd_so), flush=True)
    subprocess.run(cmd_so, check=True)

    # Also emit PTX for verification that neither Way 1 nor Way 2 was optimized away
    cmd_ptx = ["nvcc", "-O3", f"-arch={arch}", "-ptx", str(cu_path), "-o", str(ptx_path)]
    subprocess.run(cmd_ptx, check=True)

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
    init_t = torch.tensor(init_vec, dtype=torch.uint8, device="cuda:0")  # (204,)
    sig_soa = init_t[:, None].expand(spec["totalSignals"], M).contiguous()
    return sig_soa


# ---------------------------------------------------------------------------
# Measurement Runners
# ---------------------------------------------------------------------------

def measure_idle(meter: NVMLMeter, target_s: float = 65.0) -> Dict[str, object]:
    torch.cuda.synchronize(0)
    time.sleep(5.0)  # Let GPU settle cleanly to idle P-state
    temp_start = meter.temp_c()
    p_samples = []
    e0 = meter.energy_mj()
    t0 = time.perf_counter()
    while True:
        now = time.perf_counter()
        rem = target_s - (now - t0)
        if rem <= 0.0:
            break
        p_samples.append(meter.power_w())
        time.sleep(min(1.0, rem))
    t1 = time.perf_counter()
    e1 = meter.energy_mj()
    dt = t1 - t0
    de_j = (e1 - e0) / 1000.0
    p_w = de_j / dt
    return {
        "dt_s": dt,
        "e0_mJ": e0,
        "e1_mJ": e1,
        "dE_J": de_j,
        "power_W": p_w,
        "power_sample_mean_W": float(np.mean(p_samples)) if p_samples else p_w,
        "power_sample_std_W": float(np.std(p_samples)) if p_samples else 0.0,
        "temp_start_C": temp_start,
        "temp_end_C": meter.temp_c(),
    }


def calibrate_chunk_ticks(lib: ctypes.CDLL, spec: dict, M: int, n_ops_p1: int, n_ops_p2: int) -> Tuple[int, int]:
    # Calibrate Way 2 chunk size to ~3.5 s per checkpoint (not a multiple of 384)
    sig = init_junction_state_gpu(spec, M)
    torch.cuda.synchronize(0)
    t0 = time.perf_counter()
    rc = lib.launch_fib_junction(sig.data_ptr(), M, n_ops_p1, n_ops_p2, 200)
    assert rc == 0
    torch.cuda.synchronize(0)
    dt2 = time.perf_counter() - t0
    ticks_per_s_w2 = 200.0 / max(dt2, 1e-6)
    k2_chk = max(100, int(round(ticks_per_s_w2 * 3.5 / 100.0) * 100))
    if k2_chk % 384 == 0:
        k2_chk += 100
    del sig
    torch.cuda.empty_cache()

    # Calibrate Way 1 chunk size to ~3.5 s per checkpoint (not a multiple of 384)
    a = torch.zeros(M, dtype=torch.uint8, device="cuda:0")
    b = torch.ones(M, dtype=torch.uint8, device="cuda:0")
    torch.cuda.synchronize(0)
    t0 = time.perf_counter()
    rc = lib.launch_fib_native(a.data_ptr(), b.data_ptr(), M, 50_000)
    assert rc == 0
    torch.cuda.synchronize(0)
    dt1 = time.perf_counter() - t0
    ticks_per_s_w1 = 50_000.0 / max(dt1, 1e-6)
    k1_chk = max(10_000, min(500_000_000, int(round(ticks_per_s_w1 * 3.5 / 10_000.0) * 10_000)))
    if k1_chk % 384 == 0:
        k1_chk += 10_000
    del a, b
    torch.cuda.empty_cache()

    print(
        f"Calibration (M={M:,}): Way1 ~{ticks_per_s_w1:,.0f} ticks/s/machine -> K1_chk={k1_chk:,}; "
        f"Way2 ~{ticks_per_s_w2:,.1f} ticks/s/machine -> K2_chk={k2_chk:,}",
        flush=True,
    )
    return k1_chk, k2_chk


def run_way2_junction(
    meter: NVMLMeter,
    lib: ctypes.CDLL,
    spec: dict,
    M: int,
    n_ops_p1: int,
    n_ops_p2: int,
    k2_chk: int,
    target_s: float = 65.0,
) -> Tuple[Dict[str, object], List[Tuple[int, np.ndarray, np.ndarray]]]:
    # Warmup (2s) on separate tensor before timed measurement
    sig_warm = init_junction_state_gpu(spec, M)
    rc = lib.launch_fib_junction(sig_warm.data_ptr(), M, n_ops_p1, n_ops_p2, max(100, k2_chk // 2))
    assert rc == 0
    torch.cuda.synchronize(0)
    del sig_warm

    # Initialize fresh state (A=0, B=1) for all M machines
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
        # Extract (A, B) registers at every checkpoint and verify against F(k) mod 256
        rc = lib.launch_extract_regs(sig.data_ptr(), reg_a.data_ptr(), reg_b.data_ptr(), M)
        if rc != 0:
            raise RuntimeError(f"launch_extract_regs CUDA error {rc}")
        exp_a, exp_b = fib_pair_mod256(total_ticks)
        ok_a = bool(torch.all(reg_a == exp_a).item())
        ok_b = bool(torch.all(reg_b == exp_b).item())
        if not (ok_a and ok_b):
            raise AssertionError(
                f"Way 2 mismatch at tick {total_ticks}: expected ({exp_a}, {exp_b}), "
                f"got sample ({int(reg_a[0].item())}, {int(reg_b[0].item())})"
            )
        checkpoints_host.append((total_ticks, reg_a.cpu().numpy(), reg_b.cpu().numpy()))
    torch.cuda.synchronize(0)
    t1 = time.perf_counter()
    e1 = meter.energy_mj()

    # Post-run full 200-junction Theorem A10 audit across ALL M machines (outside energy window)
    mismatch_buf = torch.zeros(1, dtype=torch.int64, device="cuda:0")
    rc = lib.launch_verify_a10(sig.data_ptr(), M, mismatch_buf.data_ptr())
    assert rc == 0
    torch.cuda.synchronize(0)
    a10_mismatches = int(mismatch_buf.item())
    if a10_mismatches != 0:
        raise AssertionError(f"Way 2 post-run A10 audit found {a10_mismatches} mismatches!")

    del sig, reg_a, reg_b, mismatch_buf
    torch.cuda.empty_cache()

    dt = t1 - t0
    de_gross_j = (e1 - e0) / 1000.0
    total_steps = M * total_ticks
    return {
        "M": M,
        "ticks_per_machine": total_ticks,
        "total_fib_steps": total_steps,
        "checkpoints": len(checkpoints_host),
        "k_chunk": k2_chk,
        "a10_mismatches": a10_mismatches,
        "dt_s": dt,
        "e0_mJ": e0,
        "e1_mJ": e1,
        "dE_gross_J": de_gross_j,
        "power_gross_W": de_gross_j / dt,
        "steps_per_s": total_steps / dt,
        "temp_start_C": temp_start,
        "temp_end_C": meter.temp_c(),
        "sm_clock_start_MHz": clk_start,
        "sm_clock_end_MHz": meter.sm_clock_mhz(),
    }, checkpoints_host


def run_way1_native(
    meter: NVMLMeter,
    lib: ctypes.CDLL,
    M: int,
    k1_chk: int,
    way2_checkpoints: List[Tuple[int, np.ndarray, np.ndarray]],
    target_s: float = 65.0,
) -> Dict[str, object]:
    # Warmup before timed measurement
    aw = torch.zeros(M, dtype=torch.uint8, device="cuda:0")
    bw = torch.ones(M, dtype=torch.uint8, device="cuda:0")
    rc = lib.launch_fib_native(aw.data_ptr(), bw.data_ptr(), M, max(10_000, k1_chk // 2))
    assert rc == 0
    torch.cuda.synchronize(0)
    del aw, bw

    # Fresh initial state (A=0, B=1) for all M machines
    reg_a = torch.zeros(M, dtype=torch.uint8, device="cuda:0")
    reg_b = torch.ones(M, dtype=torch.uint8, device="cuda:0")
    torch.cuda.synchronize(0)

    # First verify bit-exact parity against EVERY Way 2 checkpoint across ALL M machines
    # (Done right before the timed measurement window so zero CPU numpy compare overhead enters energy,
    #  AND we also re-verify at every checkpoint inside the timed measurement window!)
    parity_checked = 0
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
            raise AssertionError(f"Way 1 vs Way 2 register mismatch at checkpoint k={cur_k}!")
        if not (np.all(w1_a == exp_a) and np.all(w1_b == exp_b)):
            raise AssertionError(f"Way 1 parity mismatch vs F({cur_k}) mod 256!")
        parity_checked += 1

    # Reset cleanly to (A=0, B=1) for the timed >= 60s measurement run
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
        ok_a = bool(torch.all(reg_a == exp_a).item())
        ok_b = bool(torch.all(reg_b == exp_b).item())
        if not (ok_a and ok_b):
            raise AssertionError(
                f"Way 1 mismatch at tick {total_ticks}: expected ({exp_a}, {exp_b}), "
                f"got sample ({int(reg_a[0].item())}, {int(reg_b[0].item())})"
            )
    torch.cuda.synchronize(0)
    t1 = time.perf_counter()
    e1 = meter.energy_mj()

    del reg_a, reg_b
    torch.cuda.empty_cache()

    dt = t1 - t0
    de_gross_j = (e1 - e0) / 1000.0
    total_steps = M * total_ticks
    return {
        "M": M,
        "ticks_per_machine": total_ticks,
        "total_fib_steps": total_steps,
        "checkpoints_timed": n_chk,
        "parity_checkpoints_vs_way2": parity_checked,
        "k_chunk": k1_chk,
        "dt_s": dt,
        "e0_mJ": e0,
        "e1_mJ": e1,
        "dE_gross_J": de_gross_j,
        "power_gross_W": de_gross_j / dt,
        "steps_per_s": total_steps / dt,
        "temp_start_C": temp_start,
        "temp_end_C": meter.temp_c(),
        "sm_clock_start_MHz": clk_start,
        "sm_clock_end_MHz": meter.sm_clock_mhz(),
    }


def run_way3_fluid(
    meter: NVMLMeter,
    solver: lbm.TriodosLBMSolver,
    phys: lbm.TriodosPhysics,
    max_steps: int,
    evals_per_tick: int,
    target_s: float = 65.0,
) -> Dict[str, object]:
    dP = phys.dP_Pa
    P_c = 0.5 * dP
    inputs = [(0, 0), (0, 1), (1, 0), (1, 1)]

    # Brief warmup (1 settle of (1, 0)) before timed measurement
    _ = solver.run_case((1 * dP, 0 * dP, 0.0), kelvin_shift_Pa=0.0, max_steps=max_steps)
    torch.cuda.synchronize(0)

    settles = 0
    cycles = 0
    max_err_dP = 0.0
    total_lbm_steps = 0
    temp_start = meter.temp_c()
    clk_start = meter.sm_clock_mhz()

    e0 = meter.energy_mj()
    t0 = time.perf_counter()
    # Always run complete 4-input cycles {(0,0),(0,1),(1,0),(1,1)} so average settle energy is unbiased
    while time.perf_counter() - t0 < target_s:
        for a_bit, b_bit in inputs:
            res = solver.run_case((a_bit * dP, b_bit * dP, 0.0), kelvin_shift_Pa=0.0, max_steps=max_steps)
            p_ex = ((a_bit + b_bit) / 3.0) * dP
            err_dP = abs(res["p_node_center_Pa"] - p_ex) / dP
            if err_dP >= 0.01:
                raise AssertionError(
                    f"Way 3 LBM error {err_dP*100:.3f}% >= 1% dP at ({a_bit},{b_bit})!"
                )
            bit = int(res["p_node_center_Pa"] < P_c)
            expected_nand = 1 - a_bit * b_bit
            if bit != expected_nand:
                raise AssertionError(f"Way 3 LBM NAND mismatch at ({a_bit},{b_bit})!")
            if err_dP > max_err_dP:
                max_err_dP = err_dP
            total_lbm_steps += int(res["steps"])
            settles += 1
        cycles += 1
    torch.cuda.synchronize(0)
    t1 = time.perf_counter()
    e1 = meter.energy_mj()

    dt = t1 - t0
    de_gross_j = (e1 - e0) / 1000.0
    return {
        "dim": solver.dim,
        "cells_per_d": int(solver.mesh["cells_per_d"]),
        "n_fluid": solver.n_fluid,
        "dx_mm": solver.dx * 1e3,
        "settles": settles,
        "full_4input_cycles": cycles,
        "evals_per_tick": evals_per_tick,
        "equiv_fib_steps": settles / float(evals_per_tick),
        "max_err_of_dP": max_err_dP,
        "mean_lbm_steps_per_settle": total_lbm_steps / float(settles),
        "dt_s": dt,
        "e0_mJ": e0,
        "e1_mJ": e1,
        "dE_gross_J": de_gross_j,
        "power_gross_W": de_gross_j / dt,
        "settles_per_s": settles / dt,
        "temp_start_C": temp_start,
        "temp_end_C": meter.temp_c(),
        "sm_clock_start_MHz": clk_start,
        "sm_clock_end_MHz": meter.sm_clock_mhz(),
    }


def main() -> None:
    torch.cuda.set_device(0)
    work_dir = Path.cwd()
    gpu_name = torch.cuda.get_device_name(0)
    driver_info = subprocess.run(["nvidia-smi", "--version"], capture_output=True, text=True).stdout.strip()
    print(f"=== Aquarius Energy-per-Step GPU Benchmark on {gpu_name} (cuda:0) ===", flush=True)
    print(driver_info, flush=True)

    meter = NVMLMeter(gpu_index=0)

    # Load and levelise the exact 200-junction Fibonacci netlist from aquarius-viewer
    spec = levelise.load_netlist(DATA_DIR / "fib_netlist.json")
    p1_levels = levelise.levelise_phase(spec, phi1=1, phi2=0)
    p2_levels = levelise.levelise_phase(spec, phi1=0, phi2=1)
    ops_p1 = levelise.compile_phase_ops(spec, p1_levels)
    ops_p2 = levelise.compile_phase_ops(spec, p2_levels)
    evals_p1 = sum(len(lvl) for lvl in p1_levels)
    evals_p2 = sum(len(lvl) for lvl in p2_levels)
    evals_per_tick = evals_p1 + evals_p2
    print(f"Levelised netlist: P1={len(p1_levels)} levels ({evals_p1} evals), P2={len(p2_levels)} levels ({evals_p2} evals), total={evals_per_tick} evals/tick", flush=True)

    # Compile and upload CUDA kernels
    lib = compile_cuda_kernels(DATA_DIR / "kernels.cu", work_dir)
    upload_netlist(lib, spec, ops_p1, ops_p2)

    # Batch size: 1,048,576 independent Fibonacci machines (fills all 40 T4 SMs cleanly)
    M = 1_048_576
    target_s = 65.0
    n_repeats = 3

    k1_chk, k2_chk = calibrate_chunk_ticks(lib, spec, M, len(ops_p1), len(ops_p2))

    # Build LBM meshes & solvers once (unmodified triodos_lbm.py):
    #   - 3D d=8 (6,338 fluid nodes, local 3D profile, 0.216% max err < 1% dP)
    #   - 3D d=16 (52,634 fluid nodes, colab GPU 3D profile, 0.681% max err < 1% dP)
    phys = lbm.TriodosPhysics()
    mesh_3d_d8 = lbm.build_sparse_triodos_mesh(3, phys, cells_per_d=8)
    solver_3d_d8 = lbm.TriodosLBMSolver(mesh_3d_d8, phys, use_gpu=True)
    mesh_3d_d16 = lbm.build_sparse_triodos_mesh(3, phys, cells_per_d=16)
    solver_3d_d16 = lbm.TriodosLBMSolver(mesh_3d_d16, phys, use_gpu=True)
    print(f"LBM solvers ready: 3D d=8 ({solver_3d_d8.n_fluid} nodes), 3D d=16 ({solver_3d_d16.n_fluid} nodes)", flush=True)

    repeats = []
    for rep in range(1, n_repeats + 1):
        print(f"\n================ REPEAT {rep}/{n_repeats} ================", flush=True)

        print(f"[Rep {rep}] Idle baseline ({target_s:.0f}s)...", flush=True)
        idle_res = measure_idle(meter, target_s=target_s)
        p_idle = idle_res["power_W"]
        print(f"  Idle: {idle_res['dt_s']:.2f}s, dE={idle_res['dE_J']:.3f} J, P_idle={p_idle:.3f} W", flush=True)

        print(f"[Rep {rep}] Way 2 — Junction level ({target_s:.0f}s, M={M:,})...", flush=True)
        w2_res, w2_chks = run_way2_junction(meter, lib, spec, M, len(ops_p1), len(ops_p2), k2_chk, target_s=target_s)
        w2_idle_j = p_idle * w2_res["dt_s"]
        w2_net_j = w2_res["dE_gross_J"] - w2_idle_j
        w2_res["dE_idle_matched_J"] = w2_idle_j
        w2_res["dE_net_J"] = w2_net_j
        w2_res["J_per_step_net"] = w2_net_j / w2_res["total_fib_steps"]
        w2_res["J_per_step_gross"] = w2_res["dE_gross_J"] / w2_res["total_fib_steps"]
        print(
            f"  Way 2: {w2_res['dt_s']:.2f}s, steps={w2_res['total_fib_steps']:,}, "
            f"P={w2_res['power_gross_W']:.2f} W, net={w2_res['J_per_step_net']:.4e} J/step, "
            f"A10_err={w2_res['a10_mismatches']}",
            flush=True,
        )

        print(f"[Rep {rep}] Way 1 — Native ({target_s:.0f}s, M={M:,})...", flush=True)
        w1_res = run_way1_native(meter, lib, M, k1_chk, w2_chks, target_s=target_s)
        del w2_chks
        w1_idle_j = p_idle * w1_res["dt_s"]
        w1_net_j = w1_res["dE_gross_J"] - w1_idle_j
        w1_res["dE_idle_matched_J"] = w1_idle_j
        w1_res["dE_net_J"] = w1_net_j
        w1_res["J_per_step_net"] = w1_net_j / w1_res["total_fib_steps"]
        w1_res["J_per_step_gross"] = w1_res["dE_gross_J"] / w1_res["total_fib_steps"]
        print(
            f"  Way 1: {w1_res['dt_s']:.2f}s, steps={w1_res['total_fib_steps']:,}, "
            f"P={w1_res['power_gross_W']:.2f} W, net={w1_res['J_per_step_net']:.4e} J/step, "
            f"parity_chks={w1_res['parity_checkpoints_vs_way2']}",
            flush=True,
        )

        print(f"[Rep {rep}] Way 3a — Fluid level 3D d=8 ({target_s:.0f}s)...", flush=True)
        w3a_res = run_way3_fluid(meter, solver_3d_d8, phys, max_steps=8000, evals_per_tick=evals_per_tick, target_s=target_s)
        w3a_idle_j = p_idle * w3a_res["dt_s"]
        w3a_net_j = w3a_res["dE_gross_J"] - w3a_idle_j
        w3a_res["dE_idle_matched_J"] = w3a_idle_j
        w3a_res["dE_net_J"] = w3a_net_j
        w3a_res["J_per_settle_net"] = w3a_net_j / w3a_res["settles"]
        w3a_res["J_per_settle_gross"] = w3a_res["dE_gross_J"] / w3a_res["settles"]
        w3a_res["J_per_step_net"] = w3a_res["J_per_settle_net"] * evals_per_tick
        w3a_res["J_per_step_gross"] = w3a_res["J_per_settle_gross"] * evals_per_tick
        print(
            f"  Way 3a (d=8): {w3a_res['dt_s']:.2f}s, settles={w3a_res['settles']}, "
            f"P={w3a_res['power_gross_W']:.2f} W, max_err={w3a_res['max_err_of_dP']*100:.3f}%, "
            f"net={w3a_res['J_per_settle_net']:.3f} J/settle -> {w3a_res['J_per_step_net']:.4e} J/step",
            flush=True,
        )

        print(f"[Rep {rep}] Way 3b — Fluid level 3D d=16 ({target_s:.0f}s)...", flush=True)
        w3b_res = run_way3_fluid(meter, solver_3d_d16, phys, max_steps=12000, evals_per_tick=evals_per_tick, target_s=target_s)
        w3b_idle_j = p_idle * w3b_res["dt_s"]
        w3b_net_j = w3b_res["dE_gross_J"] - w3b_idle_j
        w3b_res["dE_idle_matched_J"] = w3b_idle_j
        w3b_res["dE_net_J"] = w3b_net_j
        w3b_res["J_per_settle_net"] = w3b_net_j / w3b_res["settles"]
        w3b_res["J_per_settle_gross"] = w3b_res["dE_gross_J"] / w3b_res["settles"]
        w3b_res["J_per_step_net"] = w3b_res["J_per_settle_net"] * evals_per_tick
        w3b_res["J_per_step_gross"] = w3b_res["J_per_settle_gross"] * evals_per_tick
        print(
            f"  Way 3b (d=16): {w3b_res['dt_s']:.2f}s, settles={w3b_res['settles']}, "
            f"P={w3b_res['power_gross_W']:.2f} W, max_err={w3b_res['max_err_of_dP']*100:.3f}%, "
            f"net={w3b_res['J_per_settle_net']:.3f} J/settle -> {w3b_res['J_per_step_net']:.4e} J/step",
            flush=True,
        )

        repeats.append({
            "repeat": rep,
            "idle": idle_res,
            "way1_native": w1_res,
            "way2_junction": w2_res,
            "way3_fluid_3d_d8": w3a_res,
            "way3_fluid_3d_d16": w3b_res,
        })

    meter.close()

    def stats(vals: List[float]) -> Dict[str, float]:
        return {
            "values": vals,
            "mean": float(statistics.mean(vals)),
            "stdev": float(statistics.stdev(vals)) if len(vals) > 1 else 0.0,
            "min": float(min(vals)),
            "max": float(max(vals)),
        }

    w1_vals = [r["way1_native"]["J_per_step_net"] for r in repeats]
    w2_vals = [r["way2_junction"]["J_per_step_net"] for r in repeats]
    w3a_vals = [r["way3_fluid_3d_d8"]["J_per_step_net"] for r in repeats]
    w3b_vals = [r["way3_fluid_3d_d16"]["J_per_step_net"] for r in repeats]
    idle_w_vals = [r["idle"]["power_W"] for r in repeats]

    summary = {
        "gpu_name": gpu_name,
        "gpu_index": 0,
        "driver_info": driver_info,
        "torch_version": torch.__version__,
        "cuda_capability": list(torch.cuda.get_device_capability(0)),
        "energy_method": "NVML nvmlDeviceGetTotalEnergyConsumption (libnvidia-ml.so.1, millijoules since driver load)",
        "batch_machines_M": M,
        "target_window_s": target_s,
        "n_repeats": n_repeats,
        "netlist_junction_count": spec["junctionCount"],
        "netlist_evals_per_phase": {"phase1": evals_p1, "phase2": evals_p2},
        "netlist_evals_per_tick": evals_per_tick,
        "idle_power_W": stats(idle_w_vals),
        "way1_native_J_per_step_net": stats(w1_vals),
        "way2_junction_J_per_step_net": stats(w2_vals),
        "way3_fluid_3d_d8_J_per_step_net": stats(w3a_vals),
        "way3_fluid_3d_d16_J_per_step_net": stats(w3b_vals),
        "ratios_net_mean": {
            "way2_over_way1": statistics.mean(w2_vals) / statistics.mean(w1_vals),
            "way3_d8_over_way2": statistics.mean(w3a_vals) / statistics.mean(w2_vals),
            "way3_d8_over_way1": statistics.mean(w3a_vals) / statistics.mean(w1_vals),
            "way3_d16_over_way2": statistics.mean(w3b_vals) / statistics.mean(w2_vals),
            "way3_d16_over_way1": statistics.mean(w3b_vals) / statistics.mean(w1_vals),
        },
        "repeats": repeats,
    }

    out_path = work_dir / "energy_bench_results.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDONE: wrote {out_path}", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "repeats"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
