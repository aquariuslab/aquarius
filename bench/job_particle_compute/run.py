#!/usr/bin/env python3
"""
Aquarius Particle-Engine Computing Benchmark on One Tesla T4 (GPU 0, NVML protocol).

Holds the complete state of the 200-junction Aquarius Fibonacci processor (204 signals)
in particles of the exact closed-form Aquarius circulation (`generate_exact_data.py` &
`FlowParticles.ts`), with every junction output and latch bit encoded as a +pi meridional
phase offset on its own circulating particle:
  - Between ticks: advances the exact closed-form circulation flow for all 204*M particles.
  - On each tick (both clock phases, 464 levelised A10 evaluations): reads every input bit
    strictly from 3D particle world positions (x_w, y_w, z_l), evaluates Theorem A10
    (p = (a+b)/3, y = [p < 0.5]), and writes every output bit back as a +pi phase offset
    and updated 3D position.

Sweeps M from 1 up to the VRAM limit on one Tesla T4 (M = 1, 16, 256, 4096, 65536,
1048576, then doubling 2^21, 2^22, ... until OOM), holding every size for >= 32 s,
subtracting NVML idle baseline, repeating 3 times, and verifying every checkpoint across
all M machines against F(k) mod 256 and post-run Theorem A10 across all 200*M junctions.
"""
from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import ctypes
import gc
import json
import math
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
for p in Path("/kaggle/input").rglob("fib_netlist.json") if Path("/kaggle/input").exists() else []:
    DATA_DIR = p.parent
    break
sys.path.insert(0, str(DATA_DIR))

import levelise  # noqa: E402


# ---------------------------------------------------------------------------
# Exact Aquarius Circulation Tables (from generate_exact_data.py)
# ---------------------------------------------------------------------------

N_VESSELS = 12
AQUARIUS_INDEX = 10
T_TAU = 72.0
SHELL_N_TURNS = (16, 15, 14, 13, 12)
TABLE_W = 2048


def elliptic_k_agm(m: float) -> float:
    a_g = 1.0
    b_g = math.sqrt(1.0 - m)
    while abs(a_g - b_g) > 1e-15:
        a_g, b_g = 0.5 * (a_g + b_g), math.sqrt(a_g * b_g)
    return 0.5 * math.pi / a_g


def exact_period_a3(a_val: float) -> float:
    m_mod = 2.0 * a_val / (0.5 + a_val)
    return (2.0 / math.sqrt(0.5 + a_val)) * elliptic_k_agm(m_mod)


def solve_shell_a_for_period(target_p: float) -> float:
    lo, hi = 1e-12, 0.5 - 1e-12
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if exact_period_a3(mid) < target_p:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-16:
            break
    a_sol = 0.5 * (lo + hi)
    assert abs(exact_period_a3(a_sol) - target_p) < 1e-14
    return a_sol


def build_exact_shell_tables(n_grid: int = TABLE_W, n_harm: int = 128) -> Dict[str, np.ndarray]:
    shell_a = np.zeros(5, dtype=np.float64)
    shell_omega_psi = np.zeros(5, dtype=np.float64)
    tab0 = np.zeros((5, n_grid), dtype=np.float32)
    tab1 = np.zeros((5, n_grid), dtype=np.float32)

    th = np.linspace(0.0, math.tau, n_grid, endpoint=False, dtype=np.float64)
    th_tab = np.linspace(0.0, math.tau, n_grid + 1, dtype=np.float64)
    ks = np.arange(1, n_harm + 1, dtype=np.float64)
    psi_query = np.linspace(0.0, math.tau, n_grid, endpoint=False, dtype=np.float64)

    for s_idx, n_turns in enumerate(SHELL_N_TURNS):
        a_val = solve_shell_a_for_period(T_TAU / float(n_turns))
        period = exact_period_a3(a_val)
        dpsi_dth = math.tau / (period * 2.0 * np.sqrt(0.5 - a_val * np.cos(th)))
        rhat = np.fft.rfft(dpsi_dth - 1.0)
        sin_coeffs = (2.0 / n_grid) * np.real(rhat[1 : n_harm + 1]) / ks

        def eval_psi(t_arr: np.ndarray) -> np.ndarray:
            return t_arr + np.sum(np.sin(t_arr[..., None] * ks[None, ...]) * sin_coeffs[None, ...], axis=-1)

        def eval_dpsi(t_arr: np.ndarray) -> np.ndarray:
            return math.tau / (period * 2.0 * np.sqrt(0.5 - a_val * np.cos(t_arr)))

        psi_tab = eval_psi(th_tab)
        psi_tab[0] = 0.0
        psi_tab[-1] = math.tau

        theta_inv = np.interp(psi_query, psi_tab, th_tab)
        for _ in range(4):
            theta_inv = theta_inv - (eval_psi(theta_inv) - psi_query) / eval_dpsi(theta_inv)
        assert float(np.max(np.abs(eval_psi(theta_inv) - psi_query))) < 1e-12

        t_next = np.roll(theta_inv, -1)
        t_next[-1] = theta_inv[0] + math.tau

        shell_a[s_idx] = a_val
        shell_omega_psi[s_idx] = math.tau / period
        tab0[s_idx] = theta_inv.astype(np.float32)
        tab1[s_idx] = t_next.astype(np.float32)

    vessel_angles = np.array(
        [math.tau * ((n - AQUARIUS_INDEX) % N_VESSELS) / N_VESSELS for n in range(N_VESSELS)],
        dtype=np.float64,
    )
    rng = np.random.default_rng(20261129)
    psi_base = rng.uniform(0.0, math.tau, size=204).astype(np.float32)
    lam_base = rng.uniform(0.0, math.tau, size=204).astype(np.float32)
    return {
        "shell_a": shell_a.astype(np.float32),
        "shell_omega_psi": shell_omega_psi.astype(np.float32),
        "vessel_cos": np.cos(vessel_angles).astype(np.float32),
        "vessel_sin": np.sin(vessel_angles).astype(np.float32),
        "psi_base": psi_base,
        "lam_base": lam_base,
        "tab0": tab0.reshape(-1),
        "tab1": tab1.reshape(-1),
    }


# ---------------------------------------------------------------------------
# Reference Fibonacci mod 256 (Pisano period 384)
# ---------------------------------------------------------------------------

def build_fib_mod256_table() -> List[int]:
    a, b = 0, 1
    table = [0]
    for _ in range(384):
        table.append(b)
        a, b = b, (a + b) & 0xFF
    return table


FIB_MOD256 = build_fib_mod256_table()


def fib_pair_mod256(k: int) -> Tuple[int, int]:
    idx = k % 384
    return FIB_MOD256[idx], FIB_MOD256[(idx + 1) % 384]


# ---------------------------------------------------------------------------
# NVML Hardware Energy Counter (GPU 0)
# ---------------------------------------------------------------------------

class NVMLMeter:
    def __init__(self, gpu_index: int = 0):
        self.lib = ctypes.CDLL("libnvidia-ml.so.1")
        rc = self.lib.nvmlInit_v2()
        if rc != 0:
            raise RuntimeError(f"nvmlInit_v2 rc={rc}")
        self.handle = ctypes.c_void_p()
        rc = self.lib.nvmlDeviceGetHandleByIndex_v2(gpu_index, ctypes.byref(self.handle))
        if rc != 0:
            raise RuntimeError(f"nvmlDeviceGetHandleByIndex_v2 rc={rc}")
        _ = self.energy_mj()

    def energy_mj(self) -> int:
        val = ctypes.c_ulonglong(0)
        rc = self.lib.nvmlDeviceGetTotalEnergyConsumption(self.handle, ctypes.byref(val))
        if rc != 0:
            raise RuntimeError(f"nvmlDeviceGetTotalEnergyConsumption rc={rc}")
        return int(val.value)

    def temp_c(self) -> int:
        val = ctypes.c_uint(0)
        rc = self.lib.nvmlDeviceGetTemperature(self.handle, 0, ctypes.byref(val))
        return int(val.value) if rc == 0 else -1

    def close(self) -> None:
        self.lib.nvmlShutdown()


def measure_idle(meter: NVMLMeter, target_s: float = 32.0) -> Dict[str, object]:
    torch.cuda.synchronize(0)
    time.sleep(5.0)
    t_start = meter.temp_c()
    e0 = meter.energy_mj()
    t0 = time.perf_counter()
    while True:
        rem = target_s - (time.perf_counter() - t0)
        if rem <= 0.0:
            break
        time.sleep(min(1.0, rem))
    t1 = time.perf_counter()
    e1 = meter.energy_mj()
    dt = t1 - t0
    de_j = (e1 - e0) / 1000.0
    return {"dt_s": dt, "dE_J": de_j, "power_W": de_j / dt, "temp_start_C": t_start, "temp_end_C": meter.temp_c()}


def stats(vals: List[float]) -> Dict[str, object]:
    return {
        "values": vals,
        "mean": float(statistics.mean(vals)),
        "stdev": float(statistics.stdev(vals)) if len(vals) > 1 else 0.0,
        "min": float(min(vals)),
        "max": float(max(vals)),
    }


# ---------------------------------------------------------------------------
# Compile CUDA Kernels & Bind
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


def compile_and_upload(
    cu_path: Path,
    work_dir: Path,
    tables: Dict[str, np.ndarray],
    spec: dict,
    ops_p1: list,
    ops_p2: list,
) -> ctypes.CDLL:
    major, minor = torch.cuda.get_device_capability(0)
    arch = f"sm_{major}{minor}"
    so_path = work_dir / "libparticle_compute.so"
    ptx_path = work_dir / "particle_compute_kernels.ptx"
    subprocess.run(
        ["nvcc", "-O3", f"-arch={arch}", "-Xcompiler", "-fPIC", "-shared", str(cu_path), "-o", str(so_path)],
        check=True,
    )
    subprocess.run(
        ["nvcc", "-O3", f"-arch={arch}", "-ptx", str(cu_path), "-o", str(ptx_path)],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))
    f_ptr = ctypes.POINTER(ctypes.c_float)
    u8_ptr = ctypes.POINTER(ctypes.c_uint8)
    op_ptr = ctypes.POINTER(LevelOpC)

    lib.upload_particle_compute_constants.argtypes = [
        f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr,
        op_ptr, ctypes.c_int, op_ptr, ctypes.c_int,
        u8_ptr, u8_ptr, u8_ptr, u8_ptr, u8_ptr,
    ]
    lib.upload_particle_compute_constants.restype = ctypes.c_int

    lib.launch_init_particle_fib.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
    ]
    lib.launch_init_particle_fib.restype = ctypes.c_int

    lib.launch_particle_fib_ticks.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int,
    ]
    lib.launch_particle_fib_ticks.restype = ctypes.c_int

    lib.launch_verify_particle_fib.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_verify_particle_fib.restype = ctypes.c_int

    arr_p1 = (LevelOpC * len(ops_p1))(*[LevelOpC(*op, 0) for op in ops_p1])
    arr_p2 = (LevelOpC * len(ops_p2))(*[LevelOpC(*op, 0) for op in ops_p2])
    reg_a_q = (ctypes.c_uint8 * 8)(*spec["regAQ"])
    reg_b_q = (ctypes.c_uint8 * 8)(*spec["regBQ"])
    jun_a = (ctypes.c_uint8 * 200)(*[j["inA"] for j in spec["junctions"]])
    jun_b = (ctypes.c_uint8 * 200)(*[j["inB"] for j in spec["junctions"]])
    init_vec = levelise.create_init_state(spec, 0, 1)
    init_204 = (ctypes.c_uint8 * 204)(*init_vec)

    rc = lib.upload_particle_compute_constants(
        tables["shell_a"].ctypes.data_as(f_ptr),
        tables["shell_omega_psi"].ctypes.data_as(f_ptr),
        tables["vessel_cos"].ctypes.data_as(f_ptr),
        tables["vessel_sin"].ctypes.data_as(f_ptr),
        tables["psi_base"].ctypes.data_as(f_ptr),
        tables["lam_base"].ctypes.data_as(f_ptr),
        arr_p1, len(ops_p1),
        arr_p2, len(ops_p2),
        reg_a_q, reg_b_q, jun_a, jun_b, init_204,
    )
    if rc != 0:
        raise RuntimeError(f"upload_particle_compute_constants CUDA error {rc}")
    return lib


def run_particle_compute_for_M(
    meter: NVMLMeter,
    lib: ctypes.CDLL,
    tab0_gpu: torch.Tensor,
    tab1_gpu: torch.Tensor,
    M: int,
    n_ops_p1: int,
    n_ops_p2: int,
    p_idle_w: float,
    target_s: float = 32.0,
) -> Dict[str, object]:
    gc.collect()
    torch.cuda.empty_cache()

    psi0 = torch.empty((204, M), dtype=torch.float32, device="cuda:0")
    pos_x = torch.empty((204, M), dtype=torch.float32, device="cuda:0")
    pos_y = torch.empty((204, M), dtype=torch.float32, device="cuda:0")
    pos_z = torch.empty((204, M), dtype=torch.float32, device="cuda:0")
    reg_mis = torch.zeros(1, dtype=torch.int64, device="cuda:0")
    a10_mis = torch.zeros(1, dtype=torch.int64, device="cuda:0")
    vram_mb = torch.cuda.memory_allocated(0) / (1024.0 * 1024.0)

    try:
        # Init & quick calibration launch (~0.3-1s) to pick k_chk (~2.5s per checkpoint)
        assert lib.launch_init_particle_fib(
            psi0.data_ptr(), pos_x.data_ptr(), pos_y.data_ptr(), pos_z.data_ptr(),
            tab0_gpu.data_ptr(), tab1_gpu.data_ptr(), M,
        ) == 0
        torch.cuda.synchronize(0)

        probe_ticks = 200 if M <= 4096 else (20 if M <= 65536 else (4 if M <= 1_048_576 else 1))
        tp0 = time.perf_counter()
        assert lib.launch_particle_fib_ticks(
            psi0.data_ptr(), pos_x.data_ptr(), pos_y.data_ptr(), pos_z.data_ptr(),
            tab0_gpu.data_ptr(), tab1_gpu.data_ptr(),
            M, n_ops_p1, n_ops_p2, 0, probe_ticks,
        ) == 0
        torch.cuda.synchronize(0)
        dtp = max(time.perf_counter() - tp0, 1e-6)
        rate = probe_ticks / dtp
        k_chk = max(1, min(100_000, int(round(rate * 2.5))))
        if k_chk > 10 and (k_chk % 384 == 0):
            k_chk += 1

        # Verify probe state before resetting
        exp_a, exp_b = fib_pair_mod256(probe_ticks)
        reg_mis.zero_()
        a10_mis.zero_()
        assert lib.launch_verify_particle_fib(
            pos_x.data_ptr(), pos_y.data_ptr(), pos_z.data_ptr(),
            tab0_gpu.data_ptr(), tab1_gpu.data_ptr(),
            M, probe_ticks, exp_a, exp_b, 0, reg_mis.data_ptr(), a10_mis.data_ptr(),
        ) == 0
        torch.cuda.synchronize(0)
        if int(reg_mis.item()) != 0:
            raise AssertionError(f"Calibration check failed at M={M}, tick={probe_ticks}: {int(reg_mis.item())} mismatches")

        # Re-initialize cleanly to (A=0, B=1) at t=0 for timed measurement
        assert lib.launch_init_particle_fib(
            psi0.data_ptr(), pos_x.data_ptr(), pos_y.data_ptr(), pos_z.data_ptr(),
            tab0_gpu.data_ptr(), tab1_gpu.data_ptr(), M,
        ) == 0
        torch.cuda.synchronize(0)

        total_ticks = 0
        n_chk = 0
        t_start_c = meter.temp_c()
        e0 = meter.energy_mj()
        t0 = time.perf_counter()
        while True:
            rc = lib.launch_particle_fib_ticks(
                psi0.data_ptr(), pos_x.data_ptr(), pos_y.data_ptr(), pos_z.data_ptr(),
                tab0_gpu.data_ptr(), tab1_gpu.data_ptr(),
                M, n_ops_p1, n_ops_p2, total_ticks, k_chk,
            )
            if rc != 0:
                raise RuntimeError(f"launch_particle_fib_ticks CUDA error {rc}")
            total_ticks += k_chk
            n_chk += 1
            exp_a, exp_b = fib_pair_mod256(total_ticks)
            reg_mis.zero_()
            a10_mis.zero_()
            rc = lib.launch_verify_particle_fib(
                pos_x.data_ptr(), pos_y.data_ptr(), pos_z.data_ptr(),
                tab0_gpu.data_ptr(), tab1_gpu.data_ptr(),
                M, total_ticks, exp_a, exp_b, 0, reg_mis.data_ptr(), a10_mis.data_ptr(),
            )
            assert rc == 0
            torch.cuda.synchronize(0)
            if int(reg_mis.item()) != 0:
                raise AssertionError(
                    f"Particle-compute Fib mismatch at M={M}, tick={total_ticks}: {int(reg_mis.item())} bad machines"
                )
            if time.perf_counter() - t0 >= target_s:
                break
        t1 = time.perf_counter()
        e1 = meter.energy_mj()

        # Post-run full 200-junction A10 audit strictly from 3D particle positions (outside timed window)
        exp_a, exp_b = fib_pair_mod256(total_ticks)
        reg_mis.zero_()
        a10_mis.zero_()
        assert lib.launch_verify_particle_fib(
            pos_x.data_ptr(), pos_y.data_ptr(), pos_z.data_ptr(),
            tab0_gpu.data_ptr(), tab1_gpu.data_ptr(),
            M, total_ticks, exp_a, exp_b, 1, reg_mis.data_ptr(), a10_mis.data_ptr(),
        ) == 0
        torch.cuda.synchronize(0)
        bad_reg = int(reg_mis.item())
        bad_a10 = int(a10_mis.item())
        if bad_reg != 0 or bad_a10 != 0:
            raise AssertionError(f"Post-run A10 particle audit failed at M={M}: reg={bad_reg}, a10={bad_a10}")
    finally:
        del psi0, pos_x, pos_y, pos_z, reg_mis, a10_mis
        gc.collect()
        torch.cuda.empty_cache()

    dt = t1 - t0
    de_gross = (e1 - e0) / 1000.0
    de_idle = p_idle_w * dt
    de_net = de_gross - de_idle
    total_machine_steps = M * total_ticks
    return {
        "M": M,
        "total_particles": M * 204,
        "vram_allocated_MB": vram_mb,
        "ticks_per_machine": total_ticks,
        "total_machine_steps": total_machine_steps,
        "checkpoints": n_chk,
        "k_chunk": k_chk,
        "reg_mismatches": bad_reg,
        "a10_mismatches": bad_a10,
        "dt_s": dt,
        "e0_mJ": e0,
        "e1_mJ": e1,
        "dE_gross_J": de_gross,
        "dE_idle_matched_J": de_idle,
        "dE_net_J": de_net,
        "power_gross_W": de_gross / dt,
        "power_net_W": de_net / dt,
        "batch_ticks_per_s": total_ticks / dt,
        "machine_steps_per_s": total_machine_steps / dt,
        "J_per_batch_tick_net": de_net / total_ticks,
        "J_per_batch_tick_gross": de_gross / total_ticks,
        "J_per_step_net": de_net / total_machine_steps,
        "J_per_step_gross": de_gross / total_machine_steps,
        "machine_steps_per_J_net": total_machine_steps / de_net,
        "machine_steps_per_J_gross": total_machine_steps / de_gross,
        "temp_start_C": t_start_c,
        "temp_end_C": meter.temp_c(),
    }


def main() -> None:
    torch.cuda.set_device(0)
    gpu_name = torch.cuda.get_device_name(0)
    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
    driver_info = subprocess.run(["nvidia-smi", "--version"], capture_output=True, text=True).stdout.strip()
    print(f"=== Aquarius Particle-Engine Computing Benchmark on {gpu_name} ({vram_gib:.2f} GiB, cuda:0) ===", flush=True)
    print(driver_info, flush=True)

    meter = NVMLMeter(gpu_index=0)
    tables = build_exact_shell_tables()
    tab0_gpu = torch.tensor(tables["tab0"], dtype=torch.float32, device="cuda:0")
    tab1_gpu = torch.tensor(tables["tab1"], dtype=torch.float32, device="cuda:0")

    spec = levelise.load_netlist(DATA_DIR / "fib_netlist.json")
    p1_levels = levelise.levelise_phase(spec, phi1=1, phi2=0)
    p2_levels = levelise.levelise_phase(spec, phi1=0, phi2=1)
    ops_p1 = levelise.compile_phase_ops(spec, p1_levels)
    ops_p2 = levelise.compile_phase_ops(spec, p2_levels)
    evals_per_tick = sum(len(l) for l in p1_levels) + sum(len(l) for l in p2_levels)
    print(f"Levelised 200-junction netlist: {evals_per_tick} junction evals/tick across both phases", flush=True)

    cu_path = DATA_DIR / "particle_compute_kernels.cu"
    lib = compile_and_upload(cu_path, Path.cwd(), tables, spec, ops_p1, ops_p2)

    # Probe VRAM limit above 1,048,576 by doubling until OOM (isolated function so failed allocations are freed immediately)
    def _can_fit_M(m_test: int) -> Tuple[bool, str]:
        bufs = []
        try:
            for _ in range(4):
                bufs.append(torch.empty((204, m_test), dtype=torch.float32, device="cuda:0"))
            return True, ""
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            return False, f"OOM at M={m_test:,} ({m_test*204:,} particles, needs {4*4*204*m_test/(1024**3):.2f} GiB): {type(exc).__name__}"
        finally:
            bufs.clear()
            del bufs
            gc.collect()
            torch.cuda.empty_cache()

    base_Ms = [1, 16, 256, 4096, 65536, 1048576]
    M_probe = 2_097_152
    oom_reason = None
    while M_probe <= (1 << 26):
        ok, msg = _can_fit_M(M_probe)
        if ok:
            base_Ms.append(M_probe)
            print(f"VRAM probe M={M_probe:,} ({M_probe*204:,} particles, {4*4*204*M_probe/(1024**3):.2f} GiB): FITS", flush=True)
            M_probe *= 2
        else:
            oom_reason = msg
            print(f"VRAM probe STOPPED: {oom_reason}", flush=True)
            break

    M_max = base_Ms[-1]
    print(f"Sweep list: {base_Ms} (M_max={M_max:,} machines = {M_max*204:,} particles)", flush=True)

    # Thermal stabilization warmup (20s at M=65,536 so GPU reaches steady ~70 C before Repeat 1 Idle)
    print("Thermal stabilization warmup (20s)...", flush=True)
    _ = run_particle_compute_for_M(meter, lib, tab0_gpu, tab1_gpu, 65536, len(ops_p1), len(ops_p2), 30.0, target_s=20.0)

    target_s = 32.0
    n_repeats = 3
    repeats = []
    for rep in range(1, n_repeats + 1):
        print(f"\n================ PARTICLE-COMPUTE REPEAT {rep}/{n_repeats} ================", flush=True)
        idle_r = measure_idle(meter, target_s=target_s)
        p_idle = idle_r["power_W"]
        print(f"[Rep {rep}] Idle: {idle_r['dt_s']:.2f}s, P_idle={p_idle:.3f} W (T={idle_r['temp_start_C']}->{idle_r['temp_end_C']} C)", flush=True)

        by_M = {}
        for M in base_Ms:
            r = run_particle_compute_for_M(meter, lib, tab0_gpu, tab1_gpu, M, len(ops_p1), len(ops_p2), p_idle, target_s=target_s)
            by_M[str(M)] = r
            print(
                f"  M={M:>9,} ({M*204:>11,} pts, VRAM={r['vram_allocated_MB']:7.1f}MB) | "
                f"P={r['power_gross_W']:5.2f}W (net {r['power_net_W']:5.2f}W) | "
                f"steps/s={r['machine_steps_per_s']:.3e} | J/btick={r['J_per_batch_tick_net']:.3e} | "
                f"J/step={r['J_per_step_net']:.3e} | steps/J={r['machine_steps_per_J_net']:.3e} | "
                f"errs={r['reg_mismatches']}/{r['a10_mismatches']}",
                flush=True,
            )
        repeats.append({"repeat": rep, "idle": idle_r, "by_M": by_M})

    meter.close()

    summary_by_M = {}
    for M in base_Ms:
        ms = str(M)
        rows = [r["by_M"][ms] for r in repeats]
        summary_by_M[ms] = {
            "M": M,
            "total_particles": M * 204,
            "vram_allocated_MB": rows[0]["vram_allocated_MB"],
            "power_gross_W": stats([x["power_gross_W"] for x in rows]),
            "power_net_W": stats([x["power_net_W"] for x in rows]),
            "machine_steps_per_s": stats([x["machine_steps_per_s"] for x in rows]),
            "J_per_batch_tick_net": stats([x["J_per_batch_tick_net"] for x in rows]),
            "J_per_batch_tick_gross": stats([x["J_per_batch_tick_gross"] for x in rows]),
            "J_per_step_net": stats([x["J_per_step_net"] for x in rows]),
            "J_per_step_gross": stats([x["J_per_step_gross"] for x in rows]),
            "machine_steps_per_J_net": stats([x["machine_steps_per_J_net"] for x in rows]),
            "machine_steps_per_J_gross": stats([x["machine_steps_per_J_gross"] for x in rows]),
            "total_reg_mismatches": sum(x["reg_mismatches"] for x in rows),
            "total_a10_mismatches": sum(x["a10_mismatches"] for x in rows),
        }

    out = {
        "gpu_name": gpu_name,
        "gpu_index": 0,
        "vram_GiB": vram_gib,
        "driver_info": driver_info,
        "torch_version": torch.__version__,
        "energy_method": "NVML nvmlDeviceGetTotalEnergyConsumption (libnvidia-ml.so.1, millijoules since driver load)",
        "netlist_evals_per_tick": evals_per_tick,
        "particles_per_machine": 204,
        "M_sweep": base_Ms,
        "M_max": M_max,
        "oom_stop_reason": oom_reason,
        "target_window_s": target_s,
        "n_repeats": n_repeats,
        "idle_power_W": stats([r["idle"]["power_W"] for r in repeats]),
        "summary_by_M": summary_by_M,
        "repeats": repeats,
    }
    out_path = Path.cwd() / "particle_compute_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDONE: wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
