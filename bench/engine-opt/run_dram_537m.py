#!/usr/bin/env python3
"""
Matched Large-N DRAM-Streaming Fused Particle Engine & DRAM Native Baselines at N = 536,870,912 / GPU
(1,073,741,824 total on 2x T4), under the exact 3 x >= 62 s NVML idle-subtracted protocol.

Measures side by side at N = 536,870,912 particles/GPU:
  1. Fused Particle Engine streaming state through DRAM (10 B/p: psi_base, lam0, state_in -> state_out; 5.0 GiB/GPU)
     for Binary (K=2), Ternary (K=3), and 12-Branch (K=12) on 1x T4 and 2x T4.
  2. Fused Particle Engine streaming state + 3D positions through DRAM (22 B/p: also writes pos_x, pos_y, pos_z; 11.0 GiB/GPU)
     for Binary (K=2), Ternary (K=3), and 12-Branch (K=12) on 1x T4 and 2x T4.
  3. Matched DRAM Native Baselines at the exact same N = 536,870,912 particles/GPU:
     - 1-pass ping-pong uint8 (K=2, 3, 12; 1 B/p read + verify + rotate + 1 B/p write)
     - 1-pass ping-pong uint32 packed (32 binary particles/word; 16,777,216 words = 64 MiB/buf >> 4 MiB L2)
     - 2-pass job_particles uint8 & uint32 write + read-verify (exact reproduction in same NVML session)
"""
from __future__ import annotations

import ctypes
import json
import math
import re
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR

WORK_DIR = SCRIPT_DIR / "out"
WORK_DIR.mkdir(parents=True, exist_ok=True)

N_VESSELS = 12
AQUARIUS_INDEX = 10
T_TAU = 72.0
SHELL_N_TURNS = (16, 15, 14, 13, 12)
TABLE_W = 2048
N_LARGE = 536_870_912  # 2^29 particles per GPU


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


def build_exact_tables() -> dict:
    shell_a = np.zeros(5, dtype=np.float64)
    shell_omega_psi = np.zeros(5, dtype=np.float64)
    tab_th_f2 = np.zeros((5, TABLE_W, 2), dtype=np.float32)
    tab_psi_f2 = np.zeros((5, TABLE_W, 2), dtype=np.float32)

    th = np.linspace(0.0, math.tau, TABLE_W, endpoint=False, dtype=np.float64)
    th_tab = np.linspace(0.0, math.tau, TABLE_W + 1, dtype=np.float64)
    ks = np.arange(1, 129, dtype=np.float64)
    psi_query = np.linspace(0.0, math.tau, TABLE_W, endpoint=False, dtype=np.float64)

    for s_idx, n_turns in enumerate(SHELL_N_TURNS):
        a_val = solve_shell_a_for_period(T_TAU / float(n_turns))
        period = exact_period_a3(a_val)
        dpsi_dth = math.tau / (period * 2.0 * np.sqrt(0.5 - a_val * np.cos(th)))
        rhat = np.fft.rfft(dpsi_dth - 1.0)
        sin_coeffs = (2.0 / TABLE_W) * np.real(rhat[1:129]) / ks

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

        shell_a[s_idx] = a_val
        shell_omega_psi[s_idx] = math.tau / period

        th_ext = np.empty(TABLE_W + 1, dtype=np.float64)
        th_ext[:TABLE_W] = theta_inv
        th_ext[TABLE_W] = theta_inv[0] + math.tau

        tab_th_f2[s_idx, :, 0] = th_ext[:TABLE_W].astype(np.float32)
        tab_th_f2[s_idx, :, 1] = (th_ext[1:] - th_ext[:TABLE_W]).astype(np.float32)
        tab_psi_f2[s_idx, :, 0] = psi_tab[:TABLE_W].astype(np.float32)
        tab_psi_f2[s_idx, :, 1] = (psi_tab[1:] - psi_tab[:TABLE_W]).astype(np.float32)

    vessel_angles = np.array(
        [math.tau * ((n - AQUARIUS_INDEX) % N_VESSELS) / N_VESSELS for n in range(N_VESSELS)],
        dtype=np.float64,
    )
    return {
        "shell_a": shell_a.astype(np.float32),
        "shell_inv_a": (1.0 / shell_a).astype(np.float32),
        "shell_omega_psi": shell_omega_psi.astype(np.float32),
        "vessel_cos": np.cos(vessel_angles).astype(np.float32),
        "vessel_sin": np.sin(vessel_angles).astype(np.float32),
        "tab_th_f2": np.ascontiguousarray(tab_th_f2),
        "tab_psi_f2": np.ascontiguousarray(tab_psi_f2),
    }


class NVMLMeter:
    def __init__(self, gpu_index: int = 0):
        self.gpu_index = gpu_index
        self.lib = ctypes.CDLL("libnvidia-ml.so.1")
        assert self.lib.nvmlInit_v2() == 0
        self.handle = ctypes.c_void_p()
        assert self.lib.nvmlDeviceGetHandleByIndex_v2(gpu_index, ctypes.byref(self.handle)) == 0
        _ = self.energy_mj()

    def energy_mj(self) -> int:
        v = ctypes.c_ulonglong(0)
        assert self.lib.nvmlDeviceGetTotalEnergyConsumption(self.handle, ctypes.byref(v)) == 0
        return int(v.value)

    def sm_clock_mhz(self) -> int:
        v = ctypes.c_uint(0)
        return int(v.value) if self.lib.nvmlDeviceGetClockInfo(self.handle, 1, ctypes.byref(v)) == 0 else -1

    def temp_c(self) -> int:
        v = ctypes.c_uint(0)
        return int(v.value) if self.lib.nvmlDeviceGetTemperature(self.handle, 0, ctypes.byref(v)) == 0 else -1


def audit_sass(sass: str) -> dict:
    audit = {}
    funcs = re.split(r"\n\s*Function : ", sass)
    for chunk in funcs[1:]:
        name = chunk.splitlines()[0].strip()
        if "particles_fused_dram" not in name and "native_dram" not in name and "mem_" not in name:
            continue
        lines = chunk.splitlines()
        stl = sum(1 for l in lines if " STL" in l)
        ldl = sum(1 for l in lines if " LDL" in l)
        calls = sum(1 for l in lines if " CALL" in l)
        mufu = sum(1 for l in lines if " MUFU." in l)
        lds = sum(1 for l in lines if " LDS." in l)
        ldg = sum(1 for l in lines if " LDG." in l)
        stg = sum(1 for l in lines if " STG." in l)
        audit[name] = {"stl": stl, "ldl": ldl, "calls": calls, "mufu": mufu, "lds": lds, "ldg": ldg, "stg": stg}
        print(f"SASS AUDIT {name}: STL={stl} LDL={ldl} CALL={calls} MUFU={mufu} LDS={lds} LDG={ldg} STG={stg}", flush=True)
        assert stl == 0 and ldl == 0, f"Spills detected in {name}!"
        if "particles_fused_dram" in name:
            assert calls == 0, f"Slow CALL detected in {name}!"
    return audit


def compile_lib(cu_path: Path) -> tuple[ctypes.CDLL, str, dict]:
    major, minor = torch.cuda.get_device_capability(0)
    arch = f"sm_{major}{minor}"
    so_path = WORK_DIR / "libmatched_dram.so"
    cmd = ["nvcc", "-O3", f"-arch={arch}", "-Xptxas", "-v", "-Xcompiler", "-fPIC", "-shared", str(cu_path), "-o", str(so_path)]
    print("Compiling:", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    print(res.stderr, flush=True)
    sass = subprocess.run(["cuobjdump", "-sass", str(so_path)], capture_output=True, text=True, check=True).stdout
    (WORK_DIR / "matched_dram.sass").write_text(sass, encoding="utf-8")
    sass_audit = audit_sass(sass)

    lib = ctypes.CDLL(str(so_path))
    fp = ctypes.POINTER(ctypes.c_float)
    lib.configure_matched_kernels.argtypes = []
    lib.configure_matched_kernels.restype = ctypes.c_int
    lib.query_matched_occupancy.argtypes = [ctypes.c_int]
    lib.query_matched_occupancy.restype = ctypes.c_int
    lib.upload_particle_constants.argtypes = [fp, fp, fp, fp, fp]
    lib.upload_particle_constants.restype = ctypes.c_int
    lib.launch_fused_dram_batch.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_fused_dram_batch.restype = ctypes.c_int
    lib.launch_native_dram_u8_1pass_batch.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.launch_native_dram_u8_1pass_batch.restype = ctypes.c_int
    lib.launch_native_dram_u32_1pass_batch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.launch_native_dram_u32_1pass_batch.restype = ctypes.c_int
    lib.launch_native_dram_u8_2pass_batch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.launch_native_dram_u8_2pass_batch.restype = ctypes.c_int
    lib.launch_native_dram_u32_2pass_batch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.launch_native_dram_u32_2pass_batch.restype = ctypes.c_int
    lib.launch_verify_final_u8.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.launch_verify_final_u8.restype = ctypes.c_int
    lib.launch_verify_final_u32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.launch_verify_final_u32.restype = ctypes.c_int
    return lib, res.stderr, sass_audit


def measure_idle_gpus(meters: list[NVMLMeter], target_s: float = 65.0) -> list[dict]:
    for m in meters:
        torch.cuda.synchronize(m.gpu_index)
    time.sleep(5.0)
    t_starts = [m.temp_c() for m in meters]
    e0s = [m.energy_mj() for m in meters]
    t0 = time.perf_counter()
    while True:
        rem = target_s - (time.perf_counter() - t0)
        if rem <= 0.0:
            break
        time.sleep(min(1.0, rem))
    t1 = time.perf_counter()
    e1s = [m.energy_mj() for m in meters]
    dt = t1 - t0
    return [
        {"gpu": m.gpu_index, "dt_s": dt, "dE_J": (e1s[i] - e0s[i]) / 1000.0, "power_W": ((e1s[i] - e0s[i]) / 1000.0) / dt, "temp_start_C": t_starts[i], "temp_end_C": m.temp_c()}
        for i, m in enumerate(meters)
    ]


def run_dram_bench(
    lib: ctypes.CDLL,
    tables: dict,
    kind: str,   # "fused_state", "fused_pos", "u8_1pass", "u32_1pass", "u8_2pass", "u32_2pass"
    K: int,
    N_per_gpu: int,
    gpu_ids: list[int],
    meters: list[NVMLMeter],
    target_s: float = 62.0,
) -> dict:
    fp = ctypes.POINTER(ctypes.c_float)
    n_words = N_per_gpu // 32
    bufs = []
    vram_mb = 0.0

    for gid in gpu_ids:
        torch.cuda.set_device(gid)
        torch.cuda.reset_peak_memory_stats(gid)
        assert lib.configure_matched_kernels() == 0
        assert lib.upload_particle_constants(
            tables["shell_a"].ctypes.data_as(fp),
            tables["shell_inv_a"].ctypes.data_as(fp),
            tables["shell_omega_psi"].ctypes.data_as(fp),
            tables["vessel_cos"].ctypes.data_as(fp),
            tables["vessel_sin"].ctypes.data_as(fp),
        ) == 0
        gen = torch.Generator(device=f"cuda:{gid}")
        gen.manual_seed(20261129 + gid * 100 + K)

        if kind in ("fused_state", "fused_pos"):
            psi_b = torch.rand(N_per_gpu, dtype=torch.float32, device=f"cuda:{gid}", generator=gen).mul_(math.tau)
            lam0 = torch.rand(N_per_gpu, dtype=torch.float32, device=f"cuda:{gid}", generator=gen).mul_(math.tau)
            st_init = torch.randint(0, K, (N_per_gpu,), dtype=torch.uint8, device=f"cuda:{gid}", generator=gen)
            st_a = st_init.clone()
            st_b = torch.empty(N_per_gpu, dtype=torch.uint8, device=f"cuda:{gid}")
            tab_th = torch.from_numpy(tables["tab_th_f2"]).to(f"cuda:{gid}").contiguous()
            tab_psi = torch.from_numpy(tables["tab_psi_f2"]).to(f"cuda:{gid}").contiguous()
            if kind == "fused_pos":
                ox = torch.empty(N_per_gpu, dtype=torch.float32, device=f"cuda:{gid}")
                oy = torch.empty(N_per_gpu, dtype=torch.float32, device=f"cuda:{gid}")
                oz = torch.empty(N_per_gpu, dtype=torch.float32, device=f"cuda:{gid}")
            else:
                ox = oy = oz = None
            err = torch.zeros(1, dtype=torch.int64, device=f"cuda:{gid}")
            bufs.append({"psi_b": psi_b, "lam0": lam0, "init": st_init, "a": st_a, "b": st_b, "tab_th": tab_th, "tab_psi": tab_psi, "ox": ox, "oy": oy, "oz": oz, "err": err})
        elif kind in ("u8_1pass", "u8_2pass"):
            st_init = torch.randint(0, K, (N_per_gpu,), dtype=torch.uint8, device=f"cuda:{gid}", generator=gen)
            st_a = st_init.clone()
            st_b = torch.empty(N_per_gpu, dtype=torch.uint8, device=f"cuda:{gid}")
            err = torch.zeros(1, dtype=torch.int64, device=f"cuda:{gid}")
            bufs.append({"init": st_init, "a": st_a, "b": st_b, "err": err})
        elif kind in ("u32_1pass", "u32_2pass"):
            w_init = torch.randint(0, 2**31 - 1, (n_words,), dtype=torch.int32, device=f"cuda:{gid}", generator=gen)
            w_a = w_init.clone()
            w_b = torch.empty(n_words, dtype=torch.int32, device=f"cuda:{gid}")
            err = torch.zeros(1, dtype=torch.int64, device=f"cuda:{gid}")
            bufs.append({"init": w_init, "a": w_a, "b": w_b, "err": err})
        vram_mb = max(vram_mb, torch.cuda.memory_allocated(gid) / (1024.0 * 1024.0))

    def launch_chunk(idx_local: int, start_step: int, n_steps: int):
        gid = gpu_ids[idx_local]
        torch.cuda.set_device(gid)
        b = bufs[idx_local]
        if kind in ("fused_state", "fused_pos"):
            wp = 1 if kind == "fused_pos" else 0
            rc = lib.launch_fused_dram_batch(
                K, wp,
                b["psi_b"].data_ptr(), b["lam0"].data_ptr(),
                b["a"].data_ptr(), b["b"].data_ptr(),
                b["tab_th"].data_ptr(), b["tab_psi"].data_ptr(),
                b["ox"].data_ptr() if wp else 0,
                b["oy"].data_ptr() if wp else 0,
                b["oz"].data_ptr() if wp else 0,
                N_per_gpu, start_step, n_steps, b["err"].data_ptr(), 0,
            )
        elif kind == "u8_1pass":
            rc = lib.launch_native_dram_u8_1pass_batch(K, b["a"].data_ptr(), b["b"].data_ptr(), N_per_gpu, start_step, n_steps, b["err"].data_ptr(), 0)
        elif kind == "u32_1pass":
            rc = lib.launch_native_dram_u32_1pass_batch(b["a"].data_ptr(), b["b"].data_ptr(), n_words, start_step, n_steps, 0)
        elif kind == "u8_2pass":
            rc = lib.launch_native_dram_u8_2pass_batch(b["init"].data_ptr(), b["b"].data_ptr(), N_per_gpu, n_steps, b["err"].data_ptr(), 0)
        elif kind == "u32_2pass":
            rc = lib.launch_native_dram_u32_2pass_batch(b["init"].data_ptr(), b["b"].data_ptr(), n_words, n_steps, b["err"].data_ptr(), 0)
        else:
            raise ValueError(kind)
        assert rc == 0, f"CUDA error {rc} on GPU {gid}"
        torch.cuda.synchronize(gid)

    # Calibrate ~10.5s chunk on GPU 0 (even step count for clean ping-pong)
    cal = 4
    while True:
        bufs[0]["a"].copy_(bufs[0]["init"])
        bufs[0]["err"].zero_()
        t0 = time.perf_counter()
        launch_chunk(0, 0, cal)
        dt_cal = time.perf_counter() - t0
        assert int(bufs[0]["err"].item()) == 0
        if dt_cal >= 0.15 or cal >= 1024:
            break
        cal *= 2
    chunk = max(2, int(round((cal / max(dt_cal, 1e-6)) * 10.5 / 2.0) * 2))

    # Reset buffers & error counters before timed window
    for b in bufs:
        b["a"].copy_(b["init"])
        b["err"].zero_()
    for gid in gpu_ids:
        torch.cuda.synchronize(gid)

    e0s = [meters[gid].energy_mj() for gid in gpu_ids]
    t_start = time.perf_counter()
    total_steps = 0
    launches = 0

    while True:
        if len(gpu_ids) == 1:
            launch_chunk(0, total_steps, chunk)
        else:
            ths = [threading.Thread(target=launch_chunk, args=(i, total_steps, chunk)) for i in range(len(gpu_ids))]
            for th in ths: th.start()
            for th in ths: th.join()
        total_steps += chunk
        launches += 1
        if (time.perf_counter() - t_start) >= target_s:
            break

    t_end = time.perf_counter()
    e1s = [meters[gid].energy_mj() for gid in gpu_ids]

    # Exactness audit: inline errors + end-to-end exact state preservation across all 536,870,912 particles/GPU!
    total_errors = sum(int(b["err"].item()) for b in bufs)
    for idx_local, gid in enumerate(gpu_ids):
        torch.cuda.set_device(gid)
        b = bufs[idx_local]
        b["err"].zero_()
        if kind in ("fused_state", "fused_pos", "u8_1pass"):
            final_buf = b["b"] if (total_steps & 1) else b["a"]
            rc = lib.launch_verify_final_u8(b["init"].data_ptr(), final_buf.data_ptr(), N_per_gpu, K, total_steps % K, b["err"].data_ptr(), 0)
            assert rc == 0
        elif kind == "u32_1pass":
            final_buf = b["b"] if (total_steps & 1) else b["a"]
            rc = lib.launch_verify_final_u32(b["init"].data_ptr(), final_buf.data_ptr(), n_words, total_steps & 1, b["err"].data_ptr(), 0)
            assert rc == 0
        torch.cuda.synchronize(gid)
        total_errors += int(b["err"].item())
    assert total_errors == 0, f"Exactness gate failed for {kind} K={K}: {total_errors} errors!"

    dt = t_end - t_start
    gross_de_j = sum((e1 - e0) / 1000.0 for e0, e1 in zip(e0s, e1s))
    N_total = len(gpu_ids) * N_per_gpu
    total_updates = N_total * total_steps
    bits_per_state = math.log2(K)
    total_bits_rw = total_updates * bits_per_state
    clks = [meters[gid].sm_clock_mhz() for gid in gpu_ids]
    temps = [meters[gid].temp_c() for gid in gpu_ids]

    del bufs
    torch.cuda.empty_cache()

    return {
        "kind": kind,
        "K": K,
        "bits_per_state": bits_per_state,
        "N_per_gpu": N_per_gpu,
        "N_total": N_total,
        "vram_per_gpu_MB": vram_mb,
        "steps_per_particle": total_steps,
        "launches": launches,
        "dt_s": dt,
        "gross_dE_J": gross_de_j,
        "gross_power_W": gross_de_j / dt,
        "total_particle_updates": total_updates,
        "total_bits_rw": total_bits_rw,
        "errors": total_errors,
        "updates_per_s": total_updates / dt,
        "batch_steps_per_s": total_steps / dt,
        "bits_rw_per_s": total_bits_rw / dt,
        "sm_clocks_MHz": clks,
        "temps_C": temps,
    }


def main():
    gpu_count = torch.cuda.device_count()
    gpu_names = [torch.cuda.get_device_name(i) for i in range(gpu_count)]
    print(f"MATCHED LARGE-N DRAM-STREAMING BENCH (N={N_LARGE:,}/GPU) — GPUs ({gpu_count}): {gpu_names}", flush=True)
    meters = [NVMLMeter(i) for i in range(gpu_count)]
    tables = build_exact_tables()
    lib, ptxas_log, sass_audit = compile_lib(DATA_DIR / "particles_matched_baselines.cu")

    torch.cuda.set_device(0)
    assert lib.configure_matched_kernels() == 0
    occ = {
        "fused_dram_state": lib.query_matched_occupancy(4),
        "fused_dram_pos": lib.query_matched_occupancy(5),
    }
    print("OCCUPANCY (blocks/SM):", occ, flush=True)

    _ctx_hold = [torch.zeros(1024, dtype=torch.uint8, device=f"cuda:{i}") for i in range(gpu_count)]

    def suite_for(gids: list[int], tag: str):
        return [
            (f"fused_dram_state_K2_{tag}", "fused_state", 2, gids),
            (f"fused_dram_state_K3_{tag}", "fused_state", 3, gids),
            (f"fused_dram_state_K12_{tag}", "fused_state", 12, gids),
            (f"fused_dram_pos_K2_{tag}", "fused_pos", 2, gids),
            (f"fused_dram_pos_K3_{tag}", "fused_pos", 3, gids),
            (f"fused_dram_pos_K12_{tag}", "fused_pos", 12, gids),
            (f"native_dram_u8_1pass_K2_{tag}", "u8_1pass", 2, gids),
            (f"native_dram_u8_1pass_K3_{tag}", "u8_1pass", 3, gids),
            (f"native_dram_u8_1pass_K12_{tag}", "u8_1pass", 12, gids),
            (f"native_dram_u32_1pass_K2_{tag}", "u32_1pass", 2, gids),
            (f"native_dram_u8_2pass_K2_{tag}", "u8_2pass", 2, gids),
            (f"native_dram_u32_2pass_K2_{tag}", "u32_2pass", 2, gids),
        ]

    benchmarks = suite_for([0], "1gpu")
    if gpu_count >= 2:
        benchmarks.extend(suite_for([0, 1], "2gpu"))

    results = {name: [] for name, *_ in benchmarks}
    idles = []

    for rep in range(3):
        print(f"\n=== REPEAT {rep + 1} / 3 ===", flush=True)
        idle_rep = measure_idle_gpus(meters, target_s=65.0)
        idles.append(idle_rep)
        print("IDLE:", idle_rep, flush=True)

        for name, kind, K, gids in benchmarks:
            r = run_dram_bench(lib, tables, kind, K, N_LARGE, gids, meters, target_s=62.0)
            p_idle = sum(idle_rep[g]["power_W"] for g in gids)
            net_de = r["gross_dE_J"] - p_idle * r["dt_s"]
            r["idle_power_W"] = p_idle
            r["net_dE_J"] = net_de
            r["net_power_W"] = net_de / r["dt_s"]
            r["updates_per_J_net"] = r["total_particle_updates"] / net_de
            r["updates_per_J_gross"] = r["total_particle_updates"] / r["gross_dE_J"]
            r["bits_rw_per_J_net"] = r["total_bits_rw"] / net_de
            r["bits_rw_per_J_gross"] = r["total_bits_rw"] / r["gross_dE_J"]
            results[name].append(r)
            print(
                f"  [{rep+1}] {name}: dt={r['dt_s']:.2f}s | {r['updates_per_s']:.3e} upd/s | "
                f"{r['bits_rw_per_J_net']:.3e} net bits/J | VRAM={r['vram_per_gpu_MB']:.0f}MB | P={r['gross_power_W']:.1f}W (net {r['net_power_W']:.1f}W) | errs={r['errors']}",
                flush=True,
            )

        out = {
            "completed_repeats": rep + 1,
            "gpu_count": gpu_count,
            "gpu_names": gpu_names,
            "N_per_gpu": N_LARGE,
            "occupancy": occ,
            "sass_audit": sass_audit,
            "ptxas_log": ptxas_log,
            "idles": idles,
            "results": results,
        }
        (WORK_DIR / "bench_dram_537m_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\nSAVED COMPLETE 3-REPEAT bench_dram_537m_results.json!", flush=True)


if __name__ == "__main__":
    main()
