#!/usr/bin/env python3
"""
Aquarius Multi-Radix Virtual Particle State Benchmark on One Tesla T4 (GPU 0, NVML protocol).

Runs three phase-encoded symbol radices side by side on the exact same closed-form
Aquarius circulation (`generate_exact_data.py` & `FlowParticles.ts`, positions only)
at N up to the VRAM limit (N_max = 536,870,912 particles on 16 GB T4), 3 repeats x >= 32 s:
  - Binary (B = 2):  offsets {0, pi}              -> log2(2)  = 1.00000 bit/symbol
  - Ternary (B = 3): offsets {0, 2pi/3, 4pi/3}    -> log2(3)  = 1.58496 bits/symbol (Theorem A10 trit)
  - Z/12 Dial (B = 12, Trit x Z/4): offsets 2pi*k/12 -> log2(12) = 3.58496 bits/symbol

Every symbol is read back strictly from the 3D world position (x_w, y_w, z_l) alone.
Reports symbols/J, bits/J (both total and marginal above static particle load), exact error
counts over all N particles, and worst-case readout margin (smallest branch separation vs.
largest readout error in phase, meridional angle, and 3D Euclidean meters).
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
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch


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
    shell_period = np.zeros(5, dtype=np.float64)
    shell_omega_psi = np.zeros(5, dtype=np.float64)
    inv_tab0 = np.zeros((5, n_grid), dtype=np.float32)
    inv_tab1 = np.zeros((5, n_grid), dtype=np.float32)
    fwd_tab0 = np.zeros((5, n_grid), dtype=np.float32)
    fwd_tab1 = np.zeros((5, n_grid), dtype=np.float32)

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

        # Inverse table: theta(psi) on uniform psi grid
        theta_inv = np.interp(psi_query, psi_tab, th_tab)
        for _ in range(4):
            theta_inv = theta_inv - (eval_psi(theta_inv) - psi_query) / eval_dpsi(theta_inv)
        assert float(np.max(np.abs(eval_psi(theta_inv) - psi_query))) < 1e-12
        ti_next = np.roll(theta_inv, -1)
        ti_next[-1] = theta_inv[0] + math.tau

        # Forward table: psi(theta) on uniform theta grid (for O(1) exact 3D-position readout)
        psi_fwd = psi_tab[:-1]
        pf_next = np.roll(psi_fwd, -1)
        pf_next[-1] = psi_fwd[0] + math.tau

        shell_a[s_idx] = a_val
        shell_period[s_idx] = period
        shell_omega_psi[s_idx] = math.tau / period
        inv_tab0[s_idx] = theta_inv.astype(np.float32)
        inv_tab1[s_idx] = ti_next.astype(np.float32)
        fwd_tab0[s_idx] = psi_fwd.astype(np.float32)
        fwd_tab1[s_idx] = pf_next.astype(np.float32)

    vessel_angles = np.array(
        [math.tau * ((n - AQUARIUS_INDEX) % N_VESSELS) / N_VESSELS for n in range(N_VESSELS)],
        dtype=np.float64,
    )
    return {
        "shell_a": shell_a.astype(np.float32),
        "shell_period": shell_period.astype(np.float32),
        "shell_omega_psi": shell_omega_psi.astype(np.float32),
        "vessel_cos": np.cos(vessel_angles).astype(np.float32),
        "vessel_sin": np.sin(vessel_angles).astype(np.float32),
        "inv_tab0": inv_tab0.reshape(-1),
        "inv_tab1": inv_tab1.reshape(-1),
        "fwd_tab0": fwd_tab0.reshape(-1),
        "fwd_tab1": fwd_tab1.reshape(-1),
    }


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


def compile_radix_kernels(cu_path: Path, work_dir: Path, tables: Dict[str, np.ndarray]) -> ctypes.CDLL:
    major, minor = torch.cuda.get_device_capability(0)
    arch = f"sm_{major}{minor}"
    so_path = work_dir / "libparticles_radix.so"
    ptx_path = work_dir / "particles_radix_kernels.ptx"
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
    lib.upload_aquarius_constants.argtypes = [f_ptr, f_ptr, f_ptr, f_ptr, f_ptr]
    lib.upload_aquarius_constants.restype = ctypes.c_int

    lib.launch_write_radix_symbols.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int]
    lib.launch_write_radix_symbols.restype = ctypes.c_int
    lib.launch_advance_particles_step.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_float,
    ]
    lib.launch_advance_particles_step.restype = ctypes.c_int
    lib.launch_read_verify_radix.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
    ]
    lib.launch_read_verify_radix.restype = ctypes.c_int
    lib.launch_audit_radix_margin.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
    ]
    lib.launch_audit_radix_margin.restype = ctypes.c_int

    rc = lib.upload_aquarius_constants(
        tables["shell_a"].ctypes.data_as(f_ptr),
        tables["shell_period"].ctypes.data_as(f_ptr),
        tables["shell_omega_psi"].ctypes.data_as(f_ptr),
        tables["vessel_cos"].ctypes.data_as(f_ptr),
        tables["vessel_sin"].ctypes.data_as(f_ptr),
    )
    if rc != 0:
        raise RuntimeError(f"upload_aquarius_constants CUDA error {rc}")
    return lib


def run_static_advance(
    meter: NVMLMeter,
    lib: ctypes.CDLL,
    inv0: torch.Tensor,
    inv1: torch.Tensor,
    psi0: torch.Tensor,
    lam0: torch.Tensor,
    pos_x: torch.Tensor,
    pos_y: torch.Tensor,
    pos_z: torch.Tensor,
    N: int,
    p_idle_w: float,
    target_s: float = 32.0,
) -> Dict[str, object]:
    dt_step = 1.0 / 30.0
    for s in (1, 2):
        assert lib.launch_advance_particles_step(
            psi0.data_ptr(), lam0.data_ptr(), inv0.data_ptr(), inv1.data_ptr(),
            pos_x.data_ptr(), pos_y.data_ptr(), pos_z.data_ptr(), N, ctypes.c_float(s * dt_step),
        ) == 0
    torch.cuda.synchronize(0)

    steps = 0
    e0 = meter.energy_mj()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < target_s:
        for _ in range(10):
            steps += 1
            t_cur = float(steps % 900) * dt_step
            assert lib.launch_advance_particles_step(
                psi0.data_ptr(), lam0.data_ptr(), inv0.data_ptr(), inv1.data_ptr(),
                pos_x.data_ptr(), pos_y.data_ptr(), pos_z.data_ptr(), N, ctypes.c_float(t_cur),
            ) == 0
        torch.cuda.synchronize(0)
    t1 = time.perf_counter()
    e1 = meter.energy_mj()

    dt = t1 - t0
    de_gross = (e1 - e0) / 1000.0
    de_net = de_gross - p_idle_w * dt
    total_upd = N * steps
    return {
        "N": N,
        "steps": steps,
        "dt_s": dt,
        "power_gross_W": de_gross / dt,
        "power_net_W": de_net / dt,
        "updates_per_s": total_upd / dt,
        "updates_per_J_net": total_upd / de_net,
        "J_per_step_batch_net": de_net / steps,
    }


def run_radix_benchmark(
    meter: NVMLMeter,
    lib: ctypes.CDLL,
    inv0: torch.Tensor,
    inv1: torch.Tensor,
    fwd0: torch.Tensor,
    fwd1: torch.Tensor,
    psi_base: torch.Tensor,
    lam0: torch.Tensor,
    psi0: torch.Tensor,
    pos_x: torch.Tensor,
    pos_y: torch.Tensor,
    pos_z: torch.Tensor,
    syms_in: torch.Tensor,
    syms_out: torch.Tensor,
    err_buf: torch.Tensor,
    margin_buf: torch.Tensor,
    N: int,
    radix: int,
    T_steps: int,
    p_idle_w: float,
    j_per_step_static: float,
    target_s: float = 32.0,
) -> Dict[str, object]:
    bits_per_sym = math.log2(float(radix))
    dt_step = 1.0 / 30.0

    # Fill syms_in uniformly with deterministic symbols in {0 .. radix-1} (in-place, zero temp VRAM)
    gen = torch.Generator(device="cuda:0")
    gen.manual_seed(20261129 + radix * 97 + T_steps + (N & 0xFFFF))
    torch.randint(0, radix, (N,), dtype=torch.uint8, device="cuda:0", generator=gen, out=syms_in[:N])

    # Warmup 1 cycle
    assert lib.launch_write_radix_symbols(psi_base.data_ptr(), syms_in.data_ptr(), psi0.data_ptr(), N, radix) == 0
    assert lib.launch_advance_particles_step(
        psi0.data_ptr(), lam0.data_ptr(), inv0.data_ptr(), inv1.data_ptr(),
        pos_x.data_ptr(), pos_y.data_ptr(), pos_z.data_ptr(), N, ctypes.c_float(dt_step),
    ) == 0
    err_buf.zero_()
    assert lib.launch_read_verify_radix(
        psi_base.data_ptr(), fwd0.data_ptr(), fwd1.data_ptr(),
        pos_x.data_ptr(), pos_y.data_ptr(), pos_z.data_ptr(),
        syms_in.data_ptr(), syms_out.data_ptr(), N, radix, ctypes.c_float(dt_step), err_buf.data_ptr(),
    ) == 0
    torch.cuda.synchronize(0)
    if int(err_buf.item()) != 0:
        raise AssertionError(f"Warmup radix={radix} readout error: {int(err_buf.item())}")

    cycles = 0
    total_errors = 0
    e0 = meter.energy_mj()
    t0 = time.perf_counter()
    while True:
        assert lib.launch_write_radix_symbols(psi_base.data_ptr(), syms_in.data_ptr(), psi0.data_ptr(), N, radix) == 0
        for s in range(1, T_steps + 1):
            t_cur = float(s % 900) * dt_step
            assert lib.launch_advance_particles_step(
                psi0.data_ptr(), lam0.data_ptr(), inv0.data_ptr(), inv1.data_ptr(),
                pos_x.data_ptr(), pos_y.data_ptr(), pos_z.data_ptr(), N, ctypes.c_float(t_cur),
            ) == 0
        err_buf.zero_()
        t_final = float(T_steps % 900) * dt_step
        assert lib.launch_read_verify_radix(
            psi_base.data_ptr(), fwd0.data_ptr(), fwd1.data_ptr(),
            pos_x.data_ptr(), pos_y.data_ptr(), pos_z.data_ptr(),
            syms_in.data_ptr(), syms_out.data_ptr(), N, radix, ctypes.c_float(t_final), err_buf.data_ptr(),
        ) == 0
        torch.cuda.synchronize(0)
        total_errors += int(err_buf.item())
        cycles += 1
        if time.perf_counter() - t0 >= target_s:
            break
    t1 = time.perf_counter()
    e1 = meter.energy_mj()

    # Exact worst-case readout margin audit across ALL N particles (outside timed energy window)
    margin_buf.copy_(torch.tensor([0.0, 1e9, 0.0, 1e9, 0.0, 1e9], dtype=torch.float32, device="cuda:0"))
    t_final = float(T_steps % 900) * dt_step
    assert lib.launch_audit_radix_margin(
        psi_base.data_ptr(), lam0.data_ptr(),
        inv0.data_ptr(), inv1.data_ptr(),
        fwd0.data_ptr(), fwd1.data_ptr(),
        pos_x.data_ptr(), pos_y.data_ptr(), pos_z.data_ptr(),
        syms_in.data_ptr(), N, radix, ctypes.c_float(t_final), margin_buf.data_ptr(),
    ) == 0
    torch.cuda.synchronize(0)
    m_vals = [float(x) for x in margin_buf.cpu().tolist()]
    max_err_psi, min_sep_psi, max_err_th, min_sep_th, max_err_3d, min_sep_3d = m_vals

    dt = t1 - t0
    de_gross = (e1 - e0) / 1000.0
    de_net = de_gross - p_idle_w * dt
    total_syms = cycles * N
    total_bits = total_syms * bits_per_sym
    j_total_cyc = de_net / cycles
    j_particle_cyc = (j_per_step_static * T_steps) if (j_per_step_static is not None and not math.isnan(j_per_step_static)) else None
    j_state_delta_cyc = (j_total_cyc - j_particle_cyc) if j_particle_cyc is not None else None

    return {
        "radix": radix,
        "bits_per_symbol": bits_per_sym,
        "N": N,
        "T_steps": T_steps,
        "cycles": cycles,
        "total_symbols_rw": total_syms,
        "total_bits_rw": total_bits,
        "symbol_errors": total_errors,
        "dt_s": dt,
        "dE_gross_J": de_gross,
        "dE_net_J": de_net,
        "power_gross_W": de_gross / dt,
        "power_net_W": de_net / dt,
        "symbols_per_s": total_syms / dt,
        "bits_per_s": total_bits / dt,
        "symbols_per_J_net": total_syms / de_net,
        "bits_per_J_net": total_bits / de_net,
        "symbols_per_J_gross": total_syms / de_gross,
        "bits_per_J_gross": total_bits / de_gross,
        "J_total_per_cycle_net": j_total_cyc,
        "J_particle_load_per_cycle_net": j_particle_cyc,
        "J_state_delta_per_cycle_net": j_state_delta_cyc,
        "symbols_per_marginal_J_net": (N / j_state_delta_cyc) if (j_state_delta_cyc is not None and j_state_delta_cyc > 0) else None,
        "bits_per_marginal_J_net": (N * bits_per_sym / j_state_delta_cyc) if (j_state_delta_cyc is not None and j_state_delta_cyc > 0) else None,
        "margin": {
            "max_err_psi_rad": max_err_psi,
            "min_branch_sep_psi_rad": min_sep_psi,
            "psi_sep_over_err": min_sep_psi / max(max_err_psi, 1e-12),
            "psi_half_margin_over_err": (0.5 * min_sep_psi) / max(max_err_psi, 1e-12),
            "max_err_theta_rad": max_err_th,
            "min_branch_sep_theta_rad": min_sep_th,
            "theta_sep_over_err": min_sep_th / max(max_err_th, 1e-12),
            "max_err_3d_m": max_err_3d,
            "min_branch_sep_3d_m": min_sep_3d,
            "spatial_3d_sep_over_err": min_sep_3d / max(max_err_3d, 1e-12),
        },
    }


def main() -> None:
    torch.cuda.set_device(0)
    gpu_name = torch.cuda.get_device_name(0)
    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
    driver_info = subprocess.run(["nvidia-smi", "--version"], capture_output=True, text=True).stdout.strip()
    print(f"=== Aquarius Multi-Radix (B=2, 3, 12) Virtual Particle State on {gpu_name} ({vram_gib:.2f} GiB) ===", flush=True)
    print(driver_info, flush=True)

    meter = NVMLMeter(gpu_index=0)
    tables = build_exact_shell_tables()
    inv0 = torch.tensor(tables["inv_tab0"], dtype=torch.float32, device="cuda:0")
    inv1 = torch.tensor(tables["inv_tab1"], dtype=torch.float32, device="cuda:0")
    fwd0 = torch.tensor(tables["fwd_tab0"], dtype=torch.float32, device="cuda:0")
    fwd1 = torch.tensor(tables["fwd_tab1"], dtype=torch.float32, device="cuda:0")

    cu_path = Path(__file__).resolve().parent / "particles_radix_kernels.cu"
    for p in Path("/kaggle/input").rglob("particles_radix_kernels.cu") if Path("/kaggle/input").exists() else []:
        cu_path = p
        break
    lib = compile_radix_kernels(cu_path, Path.cwd(), tables)

    # Find N_max up to VRAM limit (isolated function so partial failed allocations are freed immediately)
    def _can_fit_N(n_test: int) -> tuple[bool, str]:
        bufs = []
        try:
            for _ in range(6):
                bufs.append(torch.empty(n_test, dtype=torch.float32, device="cuda:0"))
            for _ in range(2):
                bufs.append(torch.empty(n_test, dtype=torch.uint8, device="cuda:0"))
            return True, ""
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            return False, f"OOM at N={n_test:,}: {type(exc).__name__}"
        finally:
            bufs.clear()
            del bufs
            gc.collect()
            torch.cuda.empty_cache()

    N = 1_048_576
    N_max = N
    oom_reason = None
    while N <= (1 << 31):
        ok, msg = _can_fit_N(N)
        if ok:
            N_max = N
            N *= 2
        else:
            oom_reason = msg
            break
    print(f"VRAM ceiling: N_max={N_max:,} ({oom_reason})", flush=True)

    # Allocate particle buffers once at N_max (13.31 GB on T4)
    gen = torch.Generator(device="cuda:0")
    gen.manual_seed(20261129)
    psi_base = torch.rand(N_max, dtype=torch.float32, device="cuda:0", generator=gen).mul_(math.tau)
    lam0 = torch.rand(N_max, dtype=torch.float32, device="cuda:0", generator=gen).mul_(math.tau)
    psi0 = psi_base.clone()
    pos_x = torch.empty(N_max, dtype=torch.float32, device="cuda:0")
    pos_y = torch.empty(N_max, dtype=torch.float32, device="cuda:0")
    pos_z = torch.empty(N_max, dtype=torch.float32, device="cuda:0")
    syms_in = torch.empty(N_max, dtype=torch.uint8, device="cuda:0")
    syms_out = torch.empty(N_max, dtype=torch.uint8, device="cuda:0")
    err_buf = torch.zeros(1, dtype=torch.int64, device="cuda:0")
    margin_buf = torch.zeros(6, dtype=torch.float32, device="cuda:0")
    vram_mb = torch.cuda.memory_allocated(0) / (1024.0 * 1024.0)
    print(f"Allocated N_max={N_max:,} particle arrays ({vram_mb:.1f} MB VRAM)", flush=True)

    # Thermal warmup (15s)
    print("Thermal stabilization warmup (15s)...", flush=True)
    _ = run_static_advance(meter, lib, inv0, inv1, psi0, lam0, pos_x, pos_y, pos_z, N_max, 30.0, target_s=15.0)

    n_sweep = [n for n in (1_048_576, 16_777_216, 134_217_728) if n < N_max] + [N_max]
    configs = []
    for n_val in n_sweep:
        n_tag = f"N{n_val // 1_048_576}M"
        for radix in (2, 3, 12):
            configs.append((f"{n_tag}_B{radix}_T1", n_val, radix, 1))
    for radix in (2, 3, 12):
        configs.append((f"N{N_max // 1_048_576}M_B{radix}_T30", N_max, radix, 30))

    target_s = 32.0
    repeats = []

    for rep in range(1, 4):
        print(f"\n================ MULTI-RADIX REPEAT {rep}/3 ================", flush=True)
        idle_r = measure_idle(meter, target_s=target_s)
        p_idle = idle_r["power_W"]
        print(f"[Rep {rep}] Idle: P={p_idle:.3f} W (T={idle_r['temp_start_C']}->{idle_r['temp_end_C']} C)", flush=True)

        static_r = run_static_advance(meter, lib, inv0, inv1, psi0, lam0, pos_x, pos_y, pos_z, N_max, p_idle, target_s=target_s)
        j_step_static = static_r["J_per_step_batch_net"]
        print(
            f"  Static load (N={N_max:,}): P={static_r['power_gross_W']:.2f}W, upd/s={static_r['updates_per_s']:.3e}, "
            f"upd/J={static_r['updates_per_J_net']:.3e}, J/step={j_step_static:.4f} J",
            flush=True,
        )

        rad_res = {}
        for label, n_val, radix, T_steps in configs:
            j_static_ref = j_step_static if n_val == N_max else None
            r = run_radix_benchmark(
                meter, lib, inv0, inv1, fwd0, fwd1,
                psi_base, lam0, psi0, pos_x, pos_y, pos_z,
                syms_in, syms_out, err_buf, margin_buf,
                n_val, radix, T_steps, p_idle, j_static_ref, target_s=target_s,
            )
            rad_res[label] = r
            m = r["margin"]
            marg_str = (
                f" (marg {r['bits_per_marginal_J_net']:.3e})"
                if (n_val == N_max and r["bits_per_marginal_J_net"] is not None)
                else ""
            )
            print(
                f"  {label:14s} (N={n_val:>11,}, B={radix:>2d}, {r['bits_per_symbol']:.3f} b/sym) | P={r['power_gross_W']:5.2f}W | "
                f"sym/J={r['symbols_per_J_net']:.3e} | bits/J={r['bits_per_J_net']:.3e}{marg_str} | "
                f"errs={r['symbol_errors']} | psi sep/err={m['min_branch_sep_psi_rad']:.4f}/{m['max_err_psi_rad']:.2e} ({m['psi_sep_over_err']:.0f}x) | "
                f"3D sep/err={m['min_branch_sep_3d_m']:.4f}m/{m['max_err_3d_m']:.2e}m ({m['spatial_3d_sep_over_err']:.0f}x)",
                flush=True,
            )

        repeats.append({"repeat": rep, "idle": idle_r, "static_load": static_r, "radices": rad_res})

    meter.close()

    summary = {}
    for label, n_val, radix, T_steps in configs:
        rows = [r["radices"][label] for r in repeats]
        entry = {
            "radix": radix,
            "bits_per_symbol": rows[0]["bits_per_symbol"],
            "T_steps": T_steps,
            "N": n_val,
            "power_gross_W": stats([x["power_gross_W"] for x in rows]),
            "symbols_per_s": stats([x["symbols_per_s"] for x in rows]),
            "bits_per_s": stats([x["bits_per_s"] for x in rows]),
            "symbols_per_J_net": stats([x["symbols_per_J_net"] for x in rows]),
            "bits_per_J_net": stats([x["bits_per_J_net"] for x in rows]),
            "J_total_per_cycle_net": stats([x["J_total_per_cycle_net"] for x in rows]),
            "total_symbol_errors": sum(x["symbol_errors"] for x in rows),
            "total_symbols_checked": sum(x["total_symbols_rw"] for x in rows),
            "margin": {
                "max_err_psi_rad": max(x["margin"]["max_err_psi_rad"] for x in rows),
                "min_branch_sep_psi_rad": min(x["margin"]["min_branch_sep_psi_rad"] for x in rows),
                "psi_sep_over_err": min(x["margin"]["min_branch_sep_psi_rad"] for x in rows) / max(max(x["margin"]["max_err_psi_rad"] for x in rows), 1e-12),
                "max_err_theta_rad": max(x["margin"]["max_err_theta_rad"] for x in rows),
                "min_branch_sep_theta_rad": min(x["margin"]["min_branch_sep_theta_rad"] for x in rows),
                "theta_sep_over_err": min(x["margin"]["min_branch_sep_theta_rad"] for x in rows) / max(max(x["margin"]["max_err_theta_rad"] for x in rows), 1e-12),
                "max_err_3d_m": max(x["margin"]["max_err_3d_m"] for x in rows),
                "min_branch_sep_3d_m": min(x["margin"]["min_branch_sep_3d_m"] for x in rows),
                "spatial_3d_sep_over_err": min(x["margin"]["min_branch_sep_3d_m"] for x in rows) / max(max(x["margin"]["max_err_3d_m"] for x in rows), 1e-12),
            },
        }
        if n_val == N_max:
            if all(x["symbols_per_marginal_J_net"] is not None for x in rows):
                entry["symbols_per_marginal_J_net"] = stats([x["symbols_per_marginal_J_net"] for x in rows])
            if all(x["bits_per_marginal_J_net"] is not None for x in rows):
                entry["bits_per_marginal_J_net"] = stats([x["bits_per_marginal_J_net"] for x in rows])
            if all(x["J_state_delta_per_cycle_net"] is not None for x in rows):
                entry["J_state_delta_per_cycle_net"] = stats([x["J_state_delta_per_cycle_net"] for x in rows])
        summary[label] = entry

    out = {
        "gpu_name": gpu_name,
        "gpu_index": 0,
        "vram_GiB": vram_gib,
        "driver_info": driver_info,
        "torch_version": torch.__version__,
        "energy_method": "NVML nvmlDeviceGetTotalEnergyConsumption (libnvidia-ml.so.1, millijoules since driver load)",
        "N_max": N_max,
        "vram_allocated_MB": vram_mb,
        "oom_stop_reason": oom_reason,
        "n_repeats": 3,
        "target_window_s": target_s,
        "idle_power_W": stats([r["idle"]["power_W"] for r in repeats]),
        "static_load": {
            "updates_per_s": stats([r["static_load"]["updates_per_s"] for r in repeats]),
            "updates_per_J_net": stats([r["static_load"]["updates_per_J_net"] for r in repeats]),
            "J_per_step_batch_net": stats([r["static_load"]["J_per_step_batch_net"] for r in repeats]),
            "power_gross_W": stats([r["static_load"]["power_gross_W"] for r in repeats]),
        },
        "summary": summary,
        "repeats": repeats,
    }
    out_path = Path.cwd() / "particles_radix_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDONE: wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
