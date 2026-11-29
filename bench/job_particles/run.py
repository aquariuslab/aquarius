#!/usr/bin/env python3
"""
Aquarius Virtual-Particles-Only Limit Test on One Tesla T4 (GPU 0, NVML protocol).

Uses the exact closed-form rational-closure circulation equations from
`generate_exact_data.py` and `FlowParticles.ts` (5 rational shells n={16,15,14,13,12},
W=2048 inverse-phase lookup table, 12 vessels on Z/12Z, positions only with nothing visual):
  1. Write 1 bit per particle as a +pi meridional phase offset into psi0.
  2. Advance N particles by T time steps on GPU (writing (xw, yw, zl) every step).
  3. Read each bit back strictly from its final 3D world position (xw, yw, zl) and verify
     exact bit recovery (0 errors required).
  4. Push N uphill until VRAM OOM and hold peak (N, T) for >= 32 s x 3 repeats.
  5. Compare directly beside GPU memory write + read-back of the exact same bits on the
     same card and NVML protocol (both 1-byte/bit and 32-bit-packed).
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
from typing import Dict, List, Tuple

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Exact Aquarius Circulation Math (from generate_exact_data.py lines 46-160)
# ---------------------------------------------------------------------------

N_VESSELS = 12
AQUARIUS_INDEX = 10
R_RING = 8.40
R_VESSEL = 1.60
ETA_ASPECT = 0.60
H_VESSEL = R_VESSEL * ETA_ASPECT  # 0.96
T_TAU = 72.0
TAU_PER_SEC = 2.4
OMEGA_SWIRL = (math.tau * 6) / T_TAU  # pi / 6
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
    tab0 = np.zeros((5, n_grid), dtype=np.float32)
    tab1 = np.zeros((5, n_grid), dtype=np.float32)

    th = np.linspace(0.0, math.tau, n_grid, endpoint=False, dtype=np.float64)
    th_tab = np.linspace(0.0, math.tau, n_grid + 1, dtype=np.float64)
    ks = np.arange(1, n_harm + 1, dtype=np.float64)
    psi_query = np.linspace(0.0, math.tau, n_grid, endpoint=False, dtype=np.float64)

    for s_idx, n_turns in enumerate(SHELL_N_TURNS):
        p_target = T_TAU / float(n_turns)
        a_val = solve_shell_a_for_period(p_target)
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

        # Invert onto uniform psi grid (exact match to FlowParticles.ts 2048 table)
        theta_inv = np.interp(psi_query, psi_tab, th_tab)
        for _ in range(4):
            theta_inv = theta_inv - (eval_psi(theta_inv) - psi_query) / eval_dpsi(theta_inv)
        assert float(np.max(np.abs(eval_psi(theta_inv) - psi_query))) < 1e-12

        t_next = np.roll(theta_inv, -1)
        t_next[-1] = theta_inv[0] + math.tau

        shell_a[s_idx] = a_val
        shell_period[s_idx] = period
        shell_omega_psi[s_idx] = math.tau / period
        tab0[s_idx] = theta_inv.astype(np.float32)
        tab1[s_idx] = t_next.astype(np.float32)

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
        "tab0": tab0.reshape(-1),
        "tab1": tab1.reshape(-1),
        "shell_a_f64": shell_a,
        "shell_period_f64": shell_period,
        "vessel_angles_f64": vessel_angles,
    }


# ---------------------------------------------------------------------------
# NVML Hardware Energy Meter (GPU 0)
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


def compile_particle_kernels(cu_path: Path, work_dir: Path, tables: Dict[str, np.ndarray]) -> ctypes.CDLL:
    major, minor = torch.cuda.get_device_capability(0)
    arch = f"sm_{major}{minor}"
    so_path = work_dir / "libparticles.so"
    ptx_path = work_dir / "particles_kernels.ptx"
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

    lib.launch_write_particle_bits.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    lib.launch_write_particle_bits.restype = ctypes.c_int
    lib.launch_advance_particles_step.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_float,
    ]
    lib.launch_advance_particles_step.restype = ctypes.c_int
    lib.launch_read_verify_particle_bits.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_float, ctypes.c_void_p,
    ]
    lib.launch_read_verify_particle_bits.restype = ctypes.c_int

    lib.launch_mem_write_u8.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    lib.launch_mem_write_u8.restype = ctypes.c_int
    lib.launch_mem_read_verify_u8.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p]
    lib.launch_mem_read_verify_u8.restype = ctypes.c_int
    lib.launch_mem_write_u32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    lib.launch_mem_write_u32.restype = ctypes.c_int
    lib.launch_mem_read_verify_u32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p]
    lib.launch_mem_read_verify_u32.restype = ctypes.c_int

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


def run_particles_benchmark(
    meter: NVMLMeter,
    lib: ctypes.CDLL,
    tab0_gpu: torch.Tensor,
    tab1_gpu: torch.Tensor,
    N: int,
    T_steps: int,
    p_idle_w: float,
    target_s: float = 32.0,
) -> Dict[str, object]:
    """Run full (write N bits as phase offset -> advance N particles T_steps -> read back N bits from 3D positions)
    cycles for >= target_s seconds, verifying 0 bit errors across every particle in every cycle.
    """
    gc.collect()
    torch.cuda.empty_cache()

    gen = torch.Generator(device="cuda:0")
    gen.manual_seed(20261129)
    psi_base = torch.rand(N, dtype=torch.float32, device="cuda:0", generator=gen).mul_(math.tau)
    lam0 = torch.rand(N, dtype=torch.float32, device="cuda:0", generator=gen).mul_(math.tau)
    bits_in = torch.randint(0, 2, (N,), dtype=torch.uint8, device="cuda:0", generator=gen)
    psi0 = torch.empty(N, dtype=torch.float32, device="cuda:0")
    pos_x = torch.empty(N, dtype=torch.float32, device="cuda:0")
    pos_y = torch.empty(N, dtype=torch.float32, device="cuda:0")
    pos_z = torch.empty(N, dtype=torch.float32, device="cuda:0")
    bits_out = torch.empty(N, dtype=torch.uint8, device="cuda:0")
    err_buf = torch.zeros(1, dtype=torch.int64, device="cuda:0")
    vram_mb = torch.cuda.memory_allocated(0) / (1024.0 * 1024.0)

    dt_step = 1.0 / 30.0  # 30 FPS exact cinema step (0.03333 s)

    # Warmup 1 cycle
    assert lib.launch_write_particle_bits(psi_base.data_ptr(), bits_in.data_ptr(), psi0.data_ptr(), N) == 0
    assert lib.launch_advance_particles_step(
        psi0.data_ptr(), lam0.data_ptr(), tab0_gpu.data_ptr(), tab1_gpu.data_ptr(),
        pos_x.data_ptr(), pos_y.data_ptr(), pos_z.data_ptr(), N, ctypes.c_float(dt_step),
    ) == 0
    err_buf.zero_()
    assert lib.launch_read_verify_particle_bits(
        psi_base.data_ptr(), tab0_gpu.data_ptr(), tab1_gpu.data_ptr(),
        pos_x.data_ptr(), pos_y.data_ptr(), pos_z.data_ptr(),
        bits_in.data_ptr(), bits_out.data_ptr(), N, ctypes.c_float(dt_step), err_buf.data_ptr(),
    ) == 0
    torch.cuda.synchronize(0)
    if int(err_buf.item()) != 0:
        raise AssertionError(f"Warmup bit readout error at N={N}: {int(err_buf.item())}")

    cycles = 0
    total_errors = 0
    e0 = meter.energy_mj()
    t0 = time.perf_counter()
    while True:
        assert lib.launch_write_particle_bits(psi_base.data_ptr(), bits_in.data_ptr(), psi0.data_ptr(), N) == 0
        for s in range(1, T_steps + 1):
            t_cur = float(s) * dt_step
            rc = lib.launch_advance_particles_step(
                psi0.data_ptr(), lam0.data_ptr(), tab0_gpu.data_ptr(), tab1_gpu.data_ptr(),
                pos_x.data_ptr(), pos_y.data_ptr(), pos_z.data_ptr(), N, ctypes.c_float(t_cur),
            )
            if rc != 0:
                raise RuntimeError(f"advance_particles_step CUDA error {rc}")
        err_buf.zero_()
        t_final = float(T_steps) * dt_step
        rc = lib.launch_read_verify_particle_bits(
            psi_base.data_ptr(), tab0_gpu.data_ptr(), tab1_gpu.data_ptr(),
            pos_x.data_ptr(), pos_y.data_ptr(), pos_z.data_ptr(),
            bits_in.data_ptr(), bits_out.data_ptr(), N, ctypes.c_float(t_final), err_buf.data_ptr(),
        )
        if rc != 0:
            raise RuntimeError(f"read_verify CUDA error {rc}")
        torch.cuda.synchronize(0)
        total_errors += int(err_buf.item())
        cycles += 1
        if time.perf_counter() - t0 >= target_s:
            break
    t1 = time.perf_counter()
    e1 = meter.energy_mj()

    del psi_base, lam0, bits_in, psi0, pos_x, pos_y, pos_z, bits_out, err_buf
    gc.collect()
    torch.cuda.empty_cache()

    if total_errors != 0:
        raise AssertionError(f"Bit readout errors at N={N}, T={T_steps}: {total_errors}")

    dt = t1 - t0
    de_gross = (e1 - e0) / 1000.0
    de_idle = p_idle_w * dt
    de_net = de_gross - de_idle
    total_updates = cycles * N * T_steps
    total_bits_rw = cycles * N
    return {
        "N": N,
        "T_steps": T_steps,
        "cycles": cycles,
        "vram_allocated_MB": vram_mb,
        "total_particle_updates": total_updates,
        "total_bits_rw": total_bits_rw,
        "bit_errors": total_errors,
        "dt_s": dt,
        "dE_gross_J": de_gross,
        "dE_net_J": de_net,
        "power_gross_W": de_gross / dt,
        "power_net_W": de_net / dt,
        "updates_per_s": total_updates / dt,
        "updates_per_J_net": total_updates / de_net,
        "updates_per_J_gross": total_updates / de_gross,
        "bits_rw_per_s": total_bits_rw / dt,
        "bits_rw_per_J_net": total_bits_rw / de_net,
        "bits_rw_per_J_gross": total_bits_rw / de_gross,
    }


def run_particles_pure_advance(
    meter: NVMLMeter,
    lib: ctypes.CDLL,
    tab0_gpu: torch.Tensor,
    tab1_gpu: torch.Tensor,
    N: int,
    p_idle_w: float,
    target_s: float = 32.0,
) -> Dict[str, object]:
    """Advance N particles continuously step-by-step (positions only) for >= target_s seconds,
    writing positions every step and verifying bit recovery from final 3D positions at the end.
    """
    gc.collect()
    torch.cuda.empty_cache()

    gen = torch.Generator(device="cuda:0")
    gen.manual_seed(20261129)
    psi_base = torch.rand(N, dtype=torch.float32, device="cuda:0", generator=gen).mul_(math.tau)
    lam0 = torch.rand(N, dtype=torch.float32, device="cuda:0", generator=gen).mul_(math.tau)
    bits_in = torch.randint(0, 2, (N,), dtype=torch.uint8, device="cuda:0", generator=gen)
    psi0 = torch.empty(N, dtype=torch.float32, device="cuda:0")
    pos_x = torch.empty(N, dtype=torch.float32, device="cuda:0")
    pos_y = torch.empty(N, dtype=torch.float32, device="cuda:0")
    pos_z = torch.empty(N, dtype=torch.float32, device="cuda:0")
    bits_out = torch.empty(N, dtype=torch.uint8, device="cuda:0")
    err_buf = torch.zeros(1, dtype=torch.int64, device="cuda:0")
    vram_mb = torch.cuda.memory_allocated(0) / (1024.0 * 1024.0)

    assert lib.launch_write_particle_bits(psi_base.data_ptr(), bits_in.data_ptr(), psi0.data_ptr(), N) == 0
    dt_step = 1.0 / 30.0
    # Warmup 2 steps
    for s in (1, 2):
        assert lib.launch_advance_particles_step(
            psi0.data_ptr(), lam0.data_ptr(), tab0_gpu.data_ptr(), tab1_gpu.data_ptr(),
            pos_x.data_ptr(), pos_y.data_ptr(), pos_z.data_ptr(), N, ctypes.c_float(s * dt_step),
        ) == 0
    torch.cuda.synchronize(0)

    steps_done = 0
    e0 = meter.energy_mj()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < target_s:
        for _ in range(10):
            steps_done += 1
            t_cur = float(steps_done) * dt_step
            rc = lib.launch_advance_particles_step(
                psi0.data_ptr(), lam0.data_ptr(), tab0_gpu.data_ptr(), tab1_gpu.data_ptr(),
                pos_x.data_ptr(), pos_y.data_ptr(), pos_z.data_ptr(), N, ctypes.c_float(t_cur),
            )
            assert rc == 0
        torch.cuda.synchronize(0)
    t1 = time.perf_counter()
    e1 = meter.energy_mj()

    # Verify EVERY bit recovers cleanly from the final 3D positions after T = steps_done steps!
    err_buf.zero_()
    t_final = float(steps_done) * dt_step
    assert lib.launch_read_verify_particle_bits(
        psi_base.data_ptr(), tab0_gpu.data_ptr(), tab1_gpu.data_ptr(),
        pos_x.data_ptr(), pos_y.data_ptr(), pos_z.data_ptr(),
        bits_in.data_ptr(), bits_out.data_ptr(), N, ctypes.c_float(t_final), err_buf.data_ptr(),
    ) == 0
    torch.cuda.synchronize(0)
    errs = int(err_buf.item())

    del psi_base, lam0, bits_in, psi0, pos_x, pos_y, pos_z, bits_out, err_buf
    gc.collect()
    torch.cuda.empty_cache()

    if errs != 0:
        raise AssertionError(f"Pure advance final readout failed at N={N}, T={steps_done}: {errs} errors")

    dt = t1 - t0
    de_gross = (e1 - e0) / 1000.0
    de_idle = p_idle_w * dt
    de_net = de_gross - de_idle
    total_updates = N * steps_done
    return {
        "N": N,
        "T_steps_total": steps_done,
        "t_final_s": t_final,
        "vram_allocated_MB": vram_mb,
        "total_particle_updates": total_updates,
        "bit_errors_at_T": errs,
        "dt_s": dt,
        "dE_gross_J": de_gross,
        "dE_net_J": de_net,
        "power_gross_W": de_gross / dt,
        "power_net_W": de_net / dt,
        "updates_per_s": total_updates / dt,
        "updates_per_J_net": total_updates / de_net,
        "updates_per_J_gross": total_updates / de_gross,
        "bits_rw_per_J_net": N / de_net,
    }


def run_direct_memory_rw(
    meter: NVMLMeter,
    lib: ctypes.CDLL,
    N_bits: int,
    p_idle_w: float,
    target_s: float = 32.0,
) -> Dict[str, Dict[str, object]]:
    """Direct GPU memory write + read-back verification of N_bits bits (1-byte/bit and 32-bit packed)."""
    out = {}
    gc.collect()
    torch.cuda.empty_cache()

    # 1. 1 bit per byte (uint8)
    gen = torch.Generator(device="cuda:0")
    gen.manual_seed(20261129)
    src8 = torch.randint(0, 2, (N_bits,), dtype=torch.uint8, device="cuda:0", generator=gen)
    dst8 = torch.empty_like(src8)
    err = torch.zeros(1, dtype=torch.int64, device="cuda:0")
    assert lib.launch_mem_write_u8(src8.data_ptr(), dst8.data_ptr(), N_bits) == 0
    assert lib.launch_mem_read_verify_u8(src8.data_ptr(), dst8.data_ptr(), N_bits, err.data_ptr()) == 0
    torch.cuda.synchronize(0)
    assert int(err.item()) == 0

    cycles = 0
    e0 = meter.energy_mj()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < target_s:
        for _ in range(20):
            assert lib.launch_mem_write_u8(src8.data_ptr(), dst8.data_ptr(), N_bits) == 0
            assert lib.launch_mem_read_verify_u8(src8.data_ptr(), dst8.data_ptr(), N_bits, err.data_ptr()) == 0
            cycles += 1
        torch.cuda.synchronize(0)
    t1 = time.perf_counter()
    e1 = meter.energy_mj()
    errs8 = int(err.item())
    del src8, dst8
    torch.cuda.empty_cache()
    assert errs8 == 0
    dt = t1 - t0
    de_gross = (e1 - e0) / 1000.0
    de_net = de_gross - p_idle_w * dt
    total_bits = cycles * N_bits
    out["gpu_mem_u8_1bit_per_byte"] = {
        "N_bits": N_bits,
        "cycles": cycles,
        "total_bits_rw": total_bits,
        "bit_errors": errs8,
        "dt_s": dt,
        "power_gross_W": de_gross / dt,
        "power_net_W": de_net / dt,
        "bits_rw_per_s": total_bits / dt,
        "bits_rw_per_J_net": total_bits / de_net,
        "bits_rw_per_J_gross": total_bits / de_gross,
    }

    # 2. 32 bits packed per uint32 word (use N_words = N_bits // 4 -> 8x more bits = 8*N_bits, or exact N_bits // 32 words)
    # Use 67,108,864 uint32 words = 2,147,483,648 bits (256 MB per buffer) to fully saturate GDDR6 bandwidth!
    n_words = max(N_bits // 32, 67_108_864)
    n_bits_packed = n_words * 32
    src32 = torch.randint(-2147483648, 2147483647, (n_words,), dtype=torch.int32, device="cuda:0", generator=gen)
    dst32 = torch.empty_like(src32)
    err.zero_()
    assert lib.launch_mem_write_u32(src32.data_ptr(), dst32.data_ptr(), n_words) == 0
    assert lib.launch_mem_read_verify_u32(src32.data_ptr(), dst32.data_ptr(), n_words, err.data_ptr()) == 0
    torch.cuda.synchronize(0)
    assert int(err.item()) == 0

    cycles = 0
    e0 = meter.energy_mj()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < target_s:
        for _ in range(20):
            assert lib.launch_mem_write_u32(src32.data_ptr(), dst32.data_ptr(), n_words) == 0
            assert lib.launch_mem_read_verify_u32(src32.data_ptr(), dst32.data_ptr(), n_words, err.data_ptr()) == 0
            cycles += 1
        torch.cuda.synchronize(0)
    t1 = time.perf_counter()
    e1 = meter.energy_mj()
    errs32 = int(err.item())
    del src32, dst32, err
    torch.cuda.empty_cache()
    assert errs32 == 0
    dt = t1 - t0
    de_gross = (e1 - e0) / 1000.0
    de_net = de_gross - p_idle_w * dt
    total_bits = cycles * n_bits_packed
    out["gpu_mem_u32_packed"] = {
        "N_bits": n_bits_packed,
        "cycles": cycles,
        "total_bits_rw": total_bits,
        "bit_errors": errs32,
        "dt_s": dt,
        "power_gross_W": de_gross / dt,
        "power_net_W": de_net / dt,
        "bits_rw_per_s": total_bits / dt,
        "bits_rw_per_J_net": total_bits / de_net,
        "bits_rw_per_J_gross": total_bits / de_gross,
    }
    return out


def main() -> None:
    torch.cuda.set_device(0)
    gpu_name = torch.cuda.get_device_name(0)
    driver_info = subprocess.run(["nvidia-smi", "--version"], capture_output=True, text=True).stdout.strip()
    print(f"=== Aquarius Virtual-Particles-Only Limit Test on {gpu_name} (cuda:0) ===", flush=True)
    print(driver_info, flush=True)

    meter = NVMLMeter(gpu_index=0)
    tables = build_exact_shell_tables()
    tab0_gpu = torch.tensor(tables["tab0"], dtype=torch.float32, device="cuda:0")
    tab1_gpu = torch.tensor(tables["tab1"], dtype=torch.float32, device="cuda:0")

    cu_path = Path(__file__).resolve().parent / "particles_kernels.cu"
    for p in Path("/kaggle/input").rglob("particles_kernels.cu") if Path("/kaggle/input").exists() else []:
        cu_path = p
        break
    lib = compile_particle_kernels(cu_path, Path.cwd(), tables)

    # Warmup & find N_max by doubling from 1M until VRAM OOM
    print("\n--- Finding N_max (doubling N from 1M until OOM) ---", flush=True)
    idle_init = measure_idle(meter, target_s=10.0)
    p_idle_init = idle_init["power_W"]
    n_climb = []
    N = 1_048_576
    N_max = N
    stop_reason = None
    while N <= (1 << 31):
        try:
            r = run_particles_benchmark(meter, lib, tab0_gpu, tab1_gpu, N, T_steps=1, p_idle_w=p_idle_init, target_s=2.0)
            n_climb.append(r)
            N_max = N
            print(
                f"  N={N:>11,} (VRAM={r['vram_allocated_MB']:7.1f} MB): "
                f"updates/s={r['updates_per_s']:.3e}, bits_rw/J={r['bits_rw_per_J_net']:.3e}, errs={r['bit_errors']}",
                flush=True,
            )
            N *= 2
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            stop_reason = f"OOM at N={N:,}: {type(exc).__name__}: {str(exc).splitlines()[0]}"
            print(f"  STOPPED: {stop_reason}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            break

    # 3 full verified repeats (>= 32s each) at N_max (and N_sat = min(N_max, 67_108_864)):
    #   - Pure particle advance at N_max (pushing T continuously over 32s -> max particle updates/s & /J, bit verified at final T)
    #   - Full write -> advance T=1 -> read-back from 3D position at N_max (max bits written & read back per joule)
    #   - Full write -> advance T=30 (1.0 s circulation) -> read-back from 3D position at N_max
    #   - Direct GPU memory write + read-back (u8 1-bit/byte and u32 32-bit packed)
    print(f"\n=== 3 Full Repeats (>= 32s) at N_max={N_max:,} ===", flush=True)
    repeats = []
    for rep in range(1, 4):
        print(f"\n--- Repeat {rep}/3 ---", flush=True)
        idle_r = measure_idle(meter, target_s=32.0)
        p_idle = idle_r["power_W"]
        print(f"  Idle: P={p_idle:.3f} W", flush=True)

        adv_r = run_particles_pure_advance(meter, lib, tab0_gpu, tab1_gpu, N_max, p_idle, target_s=32.0)
        print(
            f"  Pure Advance N={N_max:,} T={adv_r['T_steps_total']}: P={adv_r['power_gross_W']:.2f}W "
            f"updates/s={adv_r['updates_per_s']:.3e}, updates/J={adv_r['updates_per_J_net']:.3e}, errs={adv_r['bit_errors_at_T']}",
            flush=True,
        )

        rw_t1 = run_particles_benchmark(meter, lib, tab0_gpu, tab1_gpu, N_max, T_steps=1, p_idle_w=p_idle, target_s=32.0)
        print(
            f"  Write+Adv(T=1)+Read N={N_max:,}: P={rw_t1['power_gross_W']:.2f}W "
            f"bits/J={rw_t1['bits_rw_per_J_net']:.3e}, updates/J={rw_t1['updates_per_J_net']:.3e}, errs={rw_t1['bit_errors']}",
            flush=True,
        )

        rw_t30 = run_particles_benchmark(meter, lib, tab0_gpu, tab1_gpu, N_max, T_steps=30, p_idle_w=p_idle, target_s=32.0)
        print(
            f"  Write+Adv(T=30)+Read N={N_max:,}: P={rw_t30['power_gross_W']:.2f}W "
            f"bits/J={rw_t30['bits_rw_per_J_net']:.3e}, updates/J={rw_t30['updates_per_J_net']:.3e}, errs={rw_t30['bit_errors']}",
            flush=True,
        )

        # Differential decomposition: static particle-load cost vs incremental state-throughput cost
        j_per_upd_static = 1.0 / adv_r["updates_per_J_net"]
        dt_per_upd_static = 1.0 / adv_r["updates_per_s"]
        decomp = {}
        for label_d, rw_d in (("T1", rw_t1), ("T30", rw_t30)):
            T_d = rw_d["T_steps"]
            j_total_cycle = rw_d["dE_net_J"] / rw_d["cycles"]
            j_particle_cycle = j_per_upd_static * (N_max * T_d)
            j_state_delta_cycle = j_total_cycle - j_particle_cycle
            dt_total_cycle = rw_d["dt_s"] / rw_d["cycles"]
            dt_particle_cycle = dt_per_upd_static * (N_max * T_d)
            dt_state_delta_cycle = dt_total_cycle - dt_particle_cycle
            decomp[label_d] = {
                "T_steps": T_d,
                "N_bits_per_cycle": N_max,
                "J_total_per_cycle_net": j_total_cycle,
                "J_particle_load_per_cycle_net": j_particle_cycle,
                "J_state_delta_per_cycle_net": j_state_delta_cycle,
                "J_state_delta_per_bit_net": j_state_delta_cycle / N_max,
                "state_bits_per_marginal_J_net": (N_max / j_state_delta_cycle) if j_state_delta_cycle > 0 else float("nan"),
                "state_bits_per_total_J_net": N_max / j_total_cycle,
                "dt_total_per_cycle_s": dt_total_cycle,
                "dt_particle_load_per_cycle_s": dt_particle_cycle,
                "dt_state_delta_per_cycle_s": dt_state_delta_cycle,
                "state_bits_per_s_total": rw_d["bits_rw_per_s"],
                "bit_errors": rw_d["bit_errors"],
            }
            print(
                f"  Decomp {label_d}: total={j_total_cycle:.3f} J/cyc | particle_load={j_particle_cycle:.3f} J/cyc | "
                f"state_delta={j_state_delta_cycle:.3f} J/cyc ({decomp[label_d]['state_bits_per_marginal_J_net']:.3e} bits/marginal-J, "
                f"{decomp[label_d]['state_bits_per_total_J_net']:.3e} bits/total-J, {rw_d['bits_rw_per_s']:.3e} bits/s)",
                flush=True,
            )

        mem_r = run_direct_memory_rw(meter, lib, N_max, p_idle, target_s=32.0)
        for mk, mv in mem_r.items():
            print(
                f"  Direct {mk}: P={mv['power_gross_W']:.2f}W "
                f"bits/s={mv['bits_rw_per_s']:.3e}, bits/J={mv['bits_rw_per_J_net']:.3e}, errs={mv['bit_errors']}",
                flush=True,
            )

        repeats.append({
            "repeat": rep,
            "idle": idle_r,
            "pure_advance_Nmax": adv_r,
            "rw_T1_Nmax": rw_t1,
            "rw_T30_Nmax": rw_t30,
            "differential_decomposition": decomp,
            "direct_memory": mem_r,
        })

    meter.close()

    out = {
        "gpu_name": gpu_name,
        "gpu_index": 0,
        "driver_info": driver_info,
        "torch_version": torch.__version__,
        "energy_method": "NVML nvmlDeviceGetTotalEnergyConsumption (libnvidia-ml.so.1, millijoules since driver load)",
        "N_max": N_max,
        "stop_reason": stop_reason,
        "n_climb": n_climb,
        "idle_power_W": stats([r["idle"]["power_W"] for r in repeats]),
        "summary": {
            "pure_advance_Nmax": {
                "N": N_max,
                "T_steps_per_repeat": [r["pure_advance_Nmax"]["T_steps_total"] for r in repeats],
                "updates_per_s": stats([r["pure_advance_Nmax"]["updates_per_s"] for r in repeats]),
                "updates_per_J_net": stats([r["pure_advance_Nmax"]["updates_per_J_net"] for r in repeats]),
                "power_gross_W": stats([r["pure_advance_Nmax"]["power_gross_W"] for r in repeats]),
                "total_bit_errors": sum(r["pure_advance_Nmax"]["bit_errors_at_T"] for r in repeats),
            },
            "rw_T1_Nmax": {
                "N": N_max,
                "T_steps": 1,
                "updates_per_s": stats([r["rw_T1_Nmax"]["updates_per_s"] for r in repeats]),
                "updates_per_J_net": stats([r["rw_T1_Nmax"]["updates_per_J_net"] for r in repeats]),
                "bits_rw_per_s": stats([r["rw_T1_Nmax"]["bits_rw_per_s"] for r in repeats]),
                "bits_rw_per_J_net": stats([r["rw_T1_Nmax"]["bits_rw_per_J_net"] for r in repeats]),
                "power_gross_W": stats([r["rw_T1_Nmax"]["power_gross_W"] for r in repeats]),
                "total_bit_errors": sum(r["rw_T1_Nmax"]["bit_errors"] for r in repeats),
            },
            "rw_T30_Nmax": {
                "N": N_max,
                "T_steps": 30,
                "updates_per_s": stats([r["rw_T30_Nmax"]["updates_per_s"] for r in repeats]),
                "updates_per_J_net": stats([r["rw_T30_Nmax"]["updates_per_J_net"] for r in repeats]),
                "bits_rw_per_s": stats([r["rw_T30_Nmax"]["bits_rw_per_s"] for r in repeats]),
                "bits_rw_per_J_net": stats([r["rw_T30_Nmax"]["bits_rw_per_J_net"] for r in repeats]),
                "power_gross_W": stats([r["rw_T30_Nmax"]["power_gross_W"] for r in repeats]),
                "total_bit_errors": sum(r["rw_T30_Nmax"]["bit_errors"] for r in repeats),
            },
            "differential_decomposition": {
                k_d: {
                    "J_total_per_cycle_net": stats([r["differential_decomposition"][k_d]["J_total_per_cycle_net"] for r in repeats]),
                    "J_particle_load_per_cycle_net": stats([r["differential_decomposition"][k_d]["J_particle_load_per_cycle_net"] for r in repeats]),
                    "J_state_delta_per_cycle_net": stats([r["differential_decomposition"][k_d]["J_state_delta_per_cycle_net"] for r in repeats]),
                    "J_state_delta_per_bit_net": stats([r["differential_decomposition"][k_d]["J_state_delta_per_bit_net"] for r in repeats]),
                    "state_bits_per_marginal_J_net": stats([r["differential_decomposition"][k_d]["state_bits_per_marginal_J_net"] for r in repeats]),
                    "state_bits_per_total_J_net": stats([r["differential_decomposition"][k_d]["state_bits_per_total_J_net"] for r in repeats]),
                    "state_bits_per_s_total": stats([r["differential_decomposition"][k_d]["state_bits_per_s_total"] for r in repeats]),
                    "total_bit_errors": sum(r["differential_decomposition"][k_d]["bit_errors"] for r in repeats),
                }
                for k_d in ("T1", "T30")
            },
            "direct_gpu_mem_u8": {
                "bits_rw_per_s": stats([r["direct_memory"]["gpu_mem_u8_1bit_per_byte"]["bits_rw_per_s"] for r in repeats]),
                "bits_rw_per_J_net": stats([r["direct_memory"]["gpu_mem_u8_1bit_per_byte"]["bits_rw_per_J_net"] for r in repeats]),
                "power_gross_W": stats([r["direct_memory"]["gpu_mem_u8_1bit_per_byte"]["power_gross_W"] for r in repeats]),
                "total_bit_errors": sum(r["direct_memory"]["gpu_mem_u8_1bit_per_byte"]["bit_errors"] for r in repeats),
            },
            "direct_gpu_mem_u32_packed": {
                "bits_rw_per_s": stats([r["direct_memory"]["gpu_mem_u32_packed"]["bits_rw_per_s"] for r in repeats]),
                "bits_rw_per_J_net": stats([r["direct_memory"]["gpu_mem_u32_packed"]["bits_rw_per_J_net"] for r in repeats]),
                "power_gross_W": stats([r["direct_memory"]["gpu_mem_u32_packed"]["power_gross_W"] for r in repeats]),
                "total_bit_errors": sum(r["direct_memory"]["gpu_mem_u32_packed"]["bit_errors"] for r in repeats),
            },
        },
        "repeats": repeats,
    }
    out_path = Path.cwd() / "particles_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDONE: wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
