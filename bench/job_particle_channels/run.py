#!/usr/bin/env python3
"""
Aquarius Multi-Channel Frequency-Division Particle State Benchmark on One Tesla T4 (GPU 0, NVML protocol).

Each particle of the exact closed-form Aquarius circulation carries up to THREE independent
channels decoded strictly from its 3D world position (x_w, y_w, z_l) alone:
  - Channel 1 (Meridional clock psi):   B_psi in {2, 3, 12} phase offsets 2*pi*k/B_psi
  - Channel 2 (Swirl clock lam, Thm A5): B_lam in {2, 3, 12} phase offsets 2*pi*k/B_lam
  - Channel 3 (Rational shell index):    5 nested invariant tori (n in {16, 15, 14, 13, 12}),
                                         recovered via invariant radius a = sqrt((0.5 - u)^2 + u*w^2)

Measures:
  - 2-channel modes (psi x lam):        2x2 (2.000 b), 3x3 (3.170 b), 12x12 (7.170 b)
  - 3-channel modes (psi x lam x shell): 2x2x5 (4.322 b), 3x3x5 (5.492 b), 12x12x5 (9.492 b)
  - Plus 1-channel Z/12 (12x1x1, 3.585 b) sanity check at N_max, and N scaling for 12x12x5
    from N = 1,048,576 up to N_max = 536,870,912 (VRAM limit on 16 GB T4).
  - Three repeats x >= 32 s on GPU 0, NVML hardware energy counter, idle-subtracted, with
    per-channel exact error verification and exhaustive worst-case readout margin audit across
    all N particles.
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
from typing import Dict, List, Optional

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

        theta_inv = np.interp(psi_query, psi_tab, th_tab)
        for _ in range(4):
            theta_inv = theta_inv - (eval_psi(theta_inv) - psi_query) / eval_dpsi(theta_inv)
        assert float(np.max(np.abs(eval_psi(theta_inv) - psi_query))) < 1e-12
        ti_next = np.roll(theta_inv, -1)
        ti_next[-1] = theta_inv[0] + math.tau

        psi_fwd = psi_tab[:-1]
        pf_next = np.roll(psi_fwd, -1)
        pf_next[-1] = psi_fwd[0] + math.tau

        shell_a[s_idx] = a_val
        shell_omega_psi[s_idx] = math.tau / period
        inv_tab0[s_idx] = theta_inv.astype(np.float32)
        inv_tab1[s_idx] = ti_next.astype(np.float32)
        fwd_tab0[s_idx] = psi_fwd.astype(np.float32)
        fwd_tab1[s_idx] = pf_next.astype(np.float32)

    shell_mid = 0.5 * (shell_a[:-1] + shell_a[1:])
    vessel_angles = np.array(
        [math.tau * ((n - AQUARIUS_INDEX) % N_VESSELS) / N_VESSELS for n in range(N_VESSELS)],
        dtype=np.float64,
    )
    return {
        "shell_a": shell_a.astype(np.float32),
        "shell_mid": shell_mid.astype(np.float32),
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


def compile_channel_kernels(cu_path: Path, work_dir: Path, tables: Dict[str, np.ndarray]) -> ctypes.CDLL:
    major, minor = torch.cuda.get_device_capability(0)
    arch = f"sm_{major}{minor}"
    so_path = work_dir / "libchannels.so"
    ptx_path = work_dir / "channels_kernels.ptx"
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

    lib.upload_channel_constants.argtypes = [f_ptr, f_ptr, f_ptr, f_ptr, f_ptr]
    lib.upload_channel_constants.restype = ctypes.c_int

    lib.launch_init_static_particles.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    lib.launch_init_static_particles.restype = ctypes.c_int

    lib.launch_write_channels.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.launch_write_channels.restype = ctypes.c_int

    lib.launch_advance_particles_step.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_float,
    ]
    lib.launch_advance_particles_step.restype = ctypes.c_int

    lib.launch_read_verify_channels.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
    ]
    lib.launch_read_verify_channels.restype = ctypes.c_int

    lib.launch_audit_channels_margin.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
    ]
    lib.launch_audit_channels_margin.restype = ctypes.c_int

    rc = lib.upload_channel_constants(
        tables["shell_a"].ctypes.data_as(f_ptr),
        tables["shell_mid"].ctypes.data_as(f_ptr),
        tables["shell_omega_psi"].ctypes.data_as(f_ptr),
        tables["vessel_cos"].ctypes.data_as(f_ptr),
        tables["vessel_sin"].ctypes.data_as(f_ptr),
    )
    if rc != 0:
        raise RuntimeError(f"upload_channel_constants CUDA error {rc}")
    return lib


def run_static_advance(
    meter: NVMLMeter,
    lib: ctypes.CDLL,
    inv0: torch.Tensor,
    inv1: torch.Tensor,
    psi0: torch.Tensor,
    lam0: torch.Tensor,
    shell_arr: torch.Tensor,
    pos_x: torch.Tensor,
    pos_y: torch.Tensor,
    pos_z: torch.Tensor,
    N: int,
    p_idle_w: float,
    target_s: float = 32.0,
) -> Dict[str, object]:
    dt_step = 1.0 / 30.0
    assert lib.launch_init_static_particles(psi0.data_ptr(), lam0.data_ptr(), shell_arr.data_ptr(), N) == 0
    for s in (1, 2):
        assert lib.launch_advance_particles_step(
            psi0.data_ptr(), lam0.data_ptr(), shell_arr.data_ptr(),
            inv0.data_ptr(), inv1.data_ptr(),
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
                psi0.data_ptr(), lam0.data_ptr(), shell_arr.data_ptr(),
                inv0.data_ptr(), inv1.data_ptr(),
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


def run_channel_benchmark(
    meter: NVMLMeter,
    lib: ctypes.CDLL,
    inv0: torch.Tensor,
    inv1: torch.Tensor,
    fwd0: torch.Tensor,
    fwd1: torch.Tensor,
    psi0: torch.Tensor,
    lam0: torch.Tensor,
    shell_arr: torch.Tensor,
    pos_x: torch.Tensor,
    pos_y: torch.Tensor,
    pos_z: torch.Tensor,
    sym_in: torch.Tensor,
    sym_out: torch.Tensor,
    err_buf: torch.Tensor,
    margin_buf: torch.Tensor,
    N: int,
    B_psi: int,
    B_lam: int,
    use_shell: int,
    T_steps: int,
    p_idle_w: float,
    j_per_step_static: Optional[float],
    target_s: float = 32.0,
) -> Dict[str, object]:
    n_channels = 1 + (1 if B_lam > 1 else 0) + (1 if use_shell else 0)
    n_states = B_psi * B_lam * (5 if use_shell else 1)
    bits_per_particle = math.log2(float(n_states))
    dt_step = 1.0 / 30.0

    # Fill sym_in[:N] uniformly in [0, n_states - 1] (in-place int16/uint16, zero extra VRAM)
    gen = torch.Generator(device="cuda:0")
    gen.manual_seed(20261129 + B_psi * 131 + B_lam * 17 + use_shell * 7 + T_steps * 3 + (N & 0xFFFF))
    torch.randint(0, n_states, (N,), dtype=torch.int16, device="cuda:0", generator=gen, out=sym_in[:N])

    # Warmup 1 cycle & assert exactness
    assert lib.launch_write_channels(
        sym_in.data_ptr(), psi0.data_ptr(), lam0.data_ptr(), shell_arr.data_ptr(),
        N, B_psi, B_lam, use_shell,
    ) == 0
    assert lib.launch_advance_particles_step(
        psi0.data_ptr(), lam0.data_ptr(), shell_arr.data_ptr(),
        inv0.data_ptr(), inv1.data_ptr(),
        pos_x.data_ptr(), pos_y.data_ptr(), pos_z.data_ptr(), N, ctypes.c_float(dt_step),
    ) == 0
    err_buf.zero_()
    assert lib.launch_read_verify_channels(
        fwd0.data_ptr(), fwd1.data_ptr(),
        pos_x.data_ptr(), pos_y.data_ptr(), pos_z.data_ptr(),
        sym_in.data_ptr(), sym_out.data_ptr(),
        N, B_psi, B_lam, use_shell, ctypes.c_float(dt_step), err_buf.data_ptr(),
    ) == 0
    torch.cuda.synchronize(0)
    w_errs = [int(x) for x in err_buf.cpu().tolist()]
    if w_errs[0] != 0:
        raise AssertionError(f"Warmup error (B_psi={B_psi}, B_lam={B_lam}, shell={use_shell}): {w_errs}")

    cycles = 0
    tot_err = [0, 0, 0, 0]
    e0 = meter.energy_mj()
    t0 = time.perf_counter()
    while True:
        assert lib.launch_write_channels(
            sym_in.data_ptr(), psi0.data_ptr(), lam0.data_ptr(), shell_arr.data_ptr(),
            N, B_psi, B_lam, use_shell,
        ) == 0
        for s in range(1, T_steps + 1):
            t_cur = float(s % 900) * dt_step
            assert lib.launch_advance_particles_step(
                psi0.data_ptr(), lam0.data_ptr(), shell_arr.data_ptr(),
                inv0.data_ptr(), inv1.data_ptr(),
                pos_x.data_ptr(), pos_y.data_ptr(), pos_z.data_ptr(), N, ctypes.c_float(t_cur),
            ) == 0
        err_buf.zero_()
        t_final = float(T_steps % 900) * dt_step
        assert lib.launch_read_verify_channels(
            fwd0.data_ptr(), fwd1.data_ptr(),
            pos_x.data_ptr(), pos_y.data_ptr(), pos_z.data_ptr(),
            sym_in.data_ptr(), sym_out.data_ptr(),
            N, B_psi, B_lam, use_shell, ctypes.c_float(t_final), err_buf.data_ptr(),
        ) == 0
        torch.cuda.synchronize(0)
        ec = [int(x) for x in err_buf.cpu().tolist()]
        for j in range(4):
            tot_err[j] += ec[j]
        cycles += 1
        if time.perf_counter() - t0 >= target_s:
            break
    t1 = time.perf_counter()
    e1 = meter.energy_mj()

    # Exhaustive worst-case readout margin audit across ALL N particles (outside timed window)
    margin_buf.copy_(torch.tensor([0.0, 1e9, 0.0, 1e9, 0.0, 1e9, 0.0, 1e9], dtype=torch.float32, device="cuda:0"))
    t_final = float(T_steps % 900) * dt_step
    assert lib.launch_audit_channels_margin(
        inv0.data_ptr(), inv1.data_ptr(),
        fwd0.data_ptr(), fwd1.data_ptr(),
        pos_x.data_ptr(), pos_y.data_ptr(), pos_z.data_ptr(),
        sym_in.data_ptr(), N, B_psi, B_lam, use_shell, ctypes.c_float(t_final), margin_buf.data_ptr(),
    ) == 0
    torch.cuda.synchronize(0)
    mv = [float(x) for x in margin_buf.cpu().tolist()]
    max_err_psi, min_sep_psi, max_err_lam, min_sep_lam, max_err_a, min_sep_a, max_err_3d, min_sep_3d = mv

    dt = t1 - t0
    de_gross = (e1 - e0) / 1000.0
    de_net = de_gross - p_idle_w * dt
    total_particles_rw = cycles * N
    total_bits = total_particles_rw * bits_per_particle
    j_total_cyc = de_net / cycles
    j_particle_cyc = (j_per_step_static * T_steps) if j_per_step_static is not None else None
    j_state_delta_cyc = (j_total_cyc - j_particle_cyc) if j_particle_cyc is not None else None

    return {
        "n_channels": n_channels,
        "B_psi": B_psi,
        "B_lam": B_lam,
        "use_shell": bool(use_shell),
        "n_states": n_states,
        "bits_per_particle": bits_per_particle,
        "N": N,
        "T_steps": T_steps,
        "cycles": cycles,
        "total_particles_rw": total_particles_rw,
        "total_bits_rw": total_bits,
        "errors_total": tot_err[0],
        "errors_psi": tot_err[1],
        "errors_lam": tot_err[2],
        "errors_shell": tot_err[3],
        "dt_s": dt,
        "dE_gross_J": de_gross,
        "dE_net_J": de_net,
        "power_gross_W": de_gross / dt,
        "power_net_W": de_net / dt,
        "particles_per_s": total_particles_rw / dt,
        "bits_per_s": total_bits / dt,
        "particles_per_J_net": total_particles_rw / de_net,
        "bits_per_J_net": total_bits / de_net,
        "bits_per_J_gross": total_bits / de_gross,
        "J_total_per_cycle_net": j_total_cyc,
        "J_particle_load_per_cycle_net": j_particle_cyc,
        "J_state_delta_per_cycle_net": j_state_delta_cyc,
        "bits_per_marginal_J_net": (N * bits_per_particle / j_state_delta_cyc) if (j_state_delta_cyc is not None and j_state_delta_cyc > 0) else None,
        "margin": {
            "max_err_psi_rad": max_err_psi,
            "min_sep_psi_rad": min_sep_psi,
            "psi_sep_over_err": min_sep_psi / max(max_err_psi, 1e-12),
            "max_err_lam_rad": max_err_lam,
            "min_sep_lam_rad": min_sep_lam,
            "lam_sep_over_err": (min_sep_lam / max(max_err_lam, 1e-12)) if B_lam > 1 else None,
            "max_err_shell_a": max_err_a,
            "min_sep_shell_a": min_sep_a,
            "shell_sep_over_err": (min_sep_a / max(max_err_a, 1e-12)) if use_shell else None,
            "max_err_3d_m": max_err_3d,
            "min_sep_3d_m": min_sep_3d,
            "spatial_3d_sep_over_err": min_sep_3d / max(max_err_3d, 1e-12),
        },
    }


def main() -> None:
    torch.cuda.set_device(0)
    gpu_name = torch.cuda.get_device_name(0)
    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
    driver_info = subprocess.run(["nvidia-smi", "--version"], capture_output=True, text=True).stdout.strip()
    print(f"=== Aquarius Multi-Channel Frequency-Division Particle State on {gpu_name} ({vram_gib:.2f} GiB) ===", flush=True)
    print(driver_info, flush=True)

    meter = NVMLMeter(gpu_index=0)
    tables = build_exact_shell_tables()
    inv0 = torch.tensor(tables["inv_tab0"], dtype=torch.float32, device="cuda:0")
    inv1 = torch.tensor(tables["inv_tab1"], dtype=torch.float32, device="cuda:0")
    fwd0 = torch.tensor(tables["fwd_tab0"], dtype=torch.float32, device="cuda:0")
    fwd1 = torch.tensor(tables["fwd_tab1"], dtype=torch.float32, device="cuda:0")

    cu_path = Path(__file__).resolve().parent / "channels_kernels.cu"
    lib = compile_channel_kernels(cu_path, Path.cwd(), tables)

    # Probe VRAM ceiling (25 bytes/particle: 5x float32 + 2x int16 + 1x uint8)
    def _can_fit_N(n_test: int) -> tuple[bool, str]:
        bufs = []
        try:
            for _ in range(5):
                bufs.append(torch.empty(n_test, dtype=torch.float32, device="cuda:0"))
            for _ in range(2):
                bufs.append(torch.empty(n_test, dtype=torch.int16, device="cuda:0"))
            bufs.append(torch.empty(n_test, dtype=torch.uint8, device="cuda:0"))
            return True, ""
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            return False, f"OOM at N={n_test:,} (needs {n_test*25/(1024**3):.2f} GiB): {type(exc).__name__}"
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

    # Allocate particle buffers once at N_max (12.50 GiB = 12,800 MB on T4)
    psi0 = torch.empty(N_max, dtype=torch.float32, device="cuda:0")
    lam0 = torch.empty(N_max, dtype=torch.float32, device="cuda:0")
    pos_x = torch.empty(N_max, dtype=torch.float32, device="cuda:0")
    pos_y = torch.empty(N_max, dtype=torch.float32, device="cuda:0")
    pos_z = torch.empty(N_max, dtype=torch.float32, device="cuda:0")
    sym_in = torch.empty(N_max, dtype=torch.int16, device="cuda:0")
    sym_out = torch.empty(N_max, dtype=torch.int16, device="cuda:0")
    shell_arr = torch.empty(N_max, dtype=torch.uint8, device="cuda:0")
    err_buf = torch.zeros(4, dtype=torch.int64, device="cuda:0")
    margin_buf = torch.zeros(8, dtype=torch.float32, device="cuda:0")
    vram_mb = torch.cuda.memory_allocated(0) / (1024.0 * 1024.0)
    print(f"Allocated N_max={N_max:,} multi-channel particle arrays ({vram_mb:.1f} MB VRAM)", flush=True)

    print("Thermal stabilization warmup (15s)...", flush=True)
    _ = run_static_advance(meter, lib, inv0, inv1, psi0, lam0, shell_arr, pos_x, pos_y, pos_z, N_max, 30.0, target_s=15.0)

    # Configurations:
    #   - N scaling for flagship 3-ch 12x12x5 (T=1) from 1M up to N_max
    #   - All 6 multi-channel modes (2x2, 3x3, 12x12, 2x2x5, 3x3x5, 12x12x5) + 1-ch Z/12 sanity check at N_max (T=1)
    #   - All 6 multi-channel modes at N_max (T=30 = 1.0 s circulation)
    n_tag_max = f"N{N_max // 1_048_576}M"
    configs = []
    for n_small in (1_048_576, 16_777_216, 134_217_728):
        if n_small < N_max:
            configs.append((f"N{n_small // 1_048_576}M_12x12x5_T1", n_small, 12, 12, 1, 1))
    modes_nmax_t1 = [
        (f"{n_tag_max}_12x1_T1", N_max, 12, 1, 0, 1),
        (f"{n_tag_max}_2x2_T1", N_max, 2, 2, 0, 1),
        (f"{n_tag_max}_3x3_T1", N_max, 3, 3, 0, 1),
        (f"{n_tag_max}_12x12_T1", N_max, 12, 12, 0, 1),
        (f"{n_tag_max}_2x2x5_T1", N_max, 2, 2, 1, 1),
        (f"{n_tag_max}_3x3x5_T1", N_max, 3, 3, 1, 1),
        (f"{n_tag_max}_12x12x5_T1", N_max, 12, 12, 1, 1),
    ]
    modes_nmax_t30 = [
        (f"{n_tag_max}_2x2_T30", N_max, 2, 2, 0, 30),
        (f"{n_tag_max}_3x3_T30", N_max, 3, 3, 0, 30),
        (f"{n_tag_max}_12x12_T30", N_max, 12, 12, 0, 30),
        (f"{n_tag_max}_2x2x5_T30", N_max, 2, 2, 1, 30),
        (f"{n_tag_max}_3x3x5_T30", N_max, 3, 3, 1, 30),
        (f"{n_tag_max}_12x12x5_T30", N_max, 12, 12, 1, 30),
    ]
    configs.extend(modes_nmax_t1)
    configs.extend(modes_nmax_t30)

    target_s = 32.0
    repeats = []

    for rep in range(1, 4):
        print(f"\n================ CHANNELS REPEAT {rep}/3 ================", flush=True)
        idle_r = measure_idle(meter, target_s=target_s)
        p_idle = idle_r["power_W"]
        print(f"[Rep {rep}] Idle: P={p_idle:.3f} W (T={idle_r['temp_start_C']}->{idle_r['temp_end_C']} C)", flush=True)

        static_r = run_static_advance(
            meter, lib, inv0, inv1, psi0, lam0, shell_arr, pos_x, pos_y, pos_z, N_max, p_idle, target_s=target_s
        )
        j_step_static = static_r["J_per_step_batch_net"]
        print(
            f"  Static load (N={N_max:,}): P={static_r['power_gross_W']:.2f}W, upd/s={static_r['updates_per_s']:.3e}, "
            f"upd/J={static_r['updates_per_J_net']:.3e}, J/step={j_step_static:.4f} J",
            flush=True,
        )

        cfg_res = {}
        for label, n_val, b_psi, b_lam, u_sh, t_steps in configs:
            j_ref = j_step_static if n_val == N_max else None
            r = run_channel_benchmark(
                meter, lib, inv0, inv1, fwd0, fwd1,
                psi0, lam0, shell_arr, pos_x, pos_y, pos_z,
                sym_in, sym_out, err_buf, margin_buf,
                n_val, b_psi, b_lam, u_sh, t_steps, p_idle, j_ref, target_s=target_s,
            )
            cfg_res[label] = r
            m = r["margin"]
            marg_s = f" (marg {r['bits_per_marginal_J_net']:.3e})" if r["bits_per_marginal_J_net"] is not None else ""
            lam_s = f"lam {m['lam_sep_over_err']:.0f}x" if m["lam_sep_over_err"] is not None else "lam —"
            sh_s = f"sh {m['shell_sep_over_err']:.0f}x" if m["shell_sep_over_err"] is not None else "sh —"
            print(
                f"  {label:18s} ({r['n_channels']}ch, {r['bits_per_particle']:.3f}b) | P={r['power_gross_W']:5.2f}W | "
                f"bits/J={r['bits_per_J_net']:.3e}{marg_s} | errs={r['errors_total']}({r['errors_psi']},{r['errors_lam']},{r['errors_shell']}) | "
                f"psi {m['psi_sep_over_err']:.0f}x, {lam_s}, {sh_s}, 3D {m['spatial_3d_sep_over_err']:.0f}x",
                flush=True,
            )

        repeats.append({"repeat": rep, "idle": idle_r, "static_load": static_r, "configs": cfg_res})

    meter.close()

    summary = {}
    for label, n_val, b_psi, b_lam, u_sh, t_steps in configs:
        rows = [r["configs"][label] for r in repeats]
        max_psi_e = max(x["margin"]["max_err_psi_rad"] for x in rows)
        min_psi_s = min(x["margin"]["min_sep_psi_rad"] for x in rows)
        max_lam_e = max(x["margin"]["max_err_lam_rad"] for x in rows)
        min_lam_s = min(x["margin"]["min_sep_lam_rad"] for x in rows)
        max_a_e = max(x["margin"]["max_err_shell_a"] for x in rows)
        min_a_s = min(x["margin"]["min_sep_shell_a"] for x in rows)
        max_3d_e = max(x["margin"]["max_err_3d_m"] for x in rows)
        min_3d_s = min(x["margin"]["min_sep_3d_m"] for x in rows)

        entry = {
            "n_channels": rows[0]["n_channels"],
            "B_psi": b_psi,
            "B_lam": b_lam,
            "use_shell": bool(u_sh),
            "n_states": rows[0]["n_states"],
            "bits_per_particle": rows[0]["bits_per_particle"],
            "N": n_val,
            "T_steps": t_steps,
            "power_gross_W": stats([x["power_gross_W"] for x in rows]),
            "particles_per_s": stats([x["particles_per_s"] for x in rows]),
            "bits_per_s": stats([x["bits_per_s"] for x in rows]),
            "particles_per_J_net": stats([x["particles_per_J_net"] for x in rows]),
            "bits_per_J_net": stats([x["bits_per_J_net"] for x in rows]),
            "bits_per_J_gross": stats([x["bits_per_J_gross"] for x in rows]),
            "J_total_per_cycle_net": stats([x["J_total_per_cycle_net"] for x in rows]),
            "total_particles_checked": sum(x["total_particles_rw"] for x in rows),
            "total_errors": sum(x["errors_total"] for x in rows),
            "total_errors_psi": sum(x["errors_psi"] for x in rows),
            "total_errors_lam": sum(x["errors_lam"] for x in rows),
            "total_errors_shell": sum(x["errors_shell"] for x in rows),
            "margin": {
                "max_err_psi_rad": max_psi_e,
                "min_sep_psi_rad": min_psi_s,
                "psi_sep_over_err": min_psi_s / max(max_psi_e, 1e-12),
                "max_err_lam_rad": max_lam_e,
                "min_sep_lam_rad": min_lam_s,
                "lam_sep_over_err": (min_lam_s / max(max_lam_e, 1e-12)) if b_lam > 1 else None,
                "max_err_shell_a": max_a_e,
                "min_sep_shell_a": min_a_s,
                "shell_sep_over_err": (min_a_s / max(max_a_e, 1e-12)) if u_sh else None,
                "max_err_3d_m": max_3d_e,
                "min_sep_3d_m": min_3d_s,
                "spatial_3d_sep_over_err": min_3d_s / max(max_3d_e, 1e-12),
            },
        }
        if n_val == N_max:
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
        "shell_n_turns": list(SHELL_N_TURNS),
        "shell_a": [float(x) for x in tables["shell_a"].tolist()],
        "shell_mid": [float(x) for x in tables["shell_mid"].tolist()],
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
    out_path = Path.cwd() / "channels_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDONE: wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
