#!/usr/bin/env python3
"""
Custom Fused Aquarius Exact-Circulation Particle Engine Benchmark on Tesla T4 (1x T4 & 2x T4).

Measures under the exact ../REPORT.md NVML protocol (P0 idle >= 65s x 3, active >= 62s x 3,
idle-subtracted, 0 errors required across every particle and every cycle):
  - Binary (K = 2, 1.0000 bit/particle)
  - Ternary (K = 3, log2(3) = 1.58496 bits/particle)
  - Twelve-branch (K = 12, log2(12) = 3.58496 bits/particle)
In both:
  1. Fused Write -> Advance (T=1) -> 3D Geometric Read & Exact Verify (direct comparison vs 6.84e7 bits/J)
  2. Fused Multi-Step Advance (with live 3D trajectory integral anti-DCE + CPU cross-check) + 3D Read & Verify
     (direct comparison vs 7.0e9 updates/s)
On both 1x T4 (GPU 0) and 2x T4 (GPU 0 + GPU 1 simultaneously).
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
        lines = chunk.splitlines()
        stl = sum(1 for l in lines if " STL" in l)
        ldl = sum(1 for l in lines if " LDL" in l)
        calls = sum(1 for l in lines if " CALL" in l)
        mufu = sum(1 for l in lines if " MUFU." in l)
        lds = sum(1 for l in lines if " LDS." in l)
        # Find backward branches (loops)
        back_branches = []
        for l in lines:
            m = re.search(r"/\*([0-9a-f]+)\*/.*BRA\s+0x([0-9a-f]+)", l)
            if m:
                pc = int(m.group(1), 16)
                tgt = int(m.group(2), 16)
                if tgt < pc:
                    back_branches.append((hex(pc), hex(tgt)))
        audit[name] = {
            "stl": stl,
            "ldl": ldl,
            "calls": calls,
            "mufu": mufu,
            "lds": lds,
            "back_branches": back_branches,
        }
        print(f"SASS AUDIT {name}: STL={stl} LDL={ldl} CALL={calls} MUFU={mufu} LDS={lds} loops={back_branches}", flush=True)
        assert stl == 0 and ldl == 0, f"Spills detected in {name}!"
        assert calls == 0, f"Slow math CALL detected in {name}!"
    return audit


def compile_particles(cu_path: Path) -> tuple[ctypes.CDLL, str, dict]:
    major, minor = torch.cuda.get_device_capability(0)
    arch = f"sm_{major}{minor}"
    so_path = WORK_DIR / "libparticles_fused.so"
    cmd = ["nvcc", "-O3", f"-arch={arch}", "-Xptxas", "-v", "-Xcompiler", "-fPIC", "-shared", str(cu_path), "-o", str(so_path)]
    print("Compiling:", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    print(res.stderr, flush=True)
    sass = subprocess.run(["cuobjdump", "-sass", str(so_path)], capture_output=True, text=True, check=True).stdout
    (WORK_DIR / "particles_fused.sass").write_text(sass, encoding="utf-8")
    sass_audit = audit_sass(sass)

    lib = ctypes.CDLL(str(so_path))
    fp = ctypes.POINTER(ctypes.c_float)
    lib.configure_particle_kernels.argtypes = []
    lib.configure_particle_kernels.restype = ctypes.c_int
    lib.query_particle_occupancy.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.query_particle_occupancy.restype = ctypes.c_int
    lib.upload_particle_constants.argtypes = [fp, fp, fp, fp, fp]
    lib.upload_particle_constants.restype = ctypes.c_int
    lib.launch_particles_fused_rw1.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_particles_fused_rw1.restype = ctypes.c_int
    lib.launch_particles_fused_advance.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_particles_fused_advance.restype = ctypes.c_int
    return lib, res.stderr, sass_audit


def verify_advance_trajectory_cpu(tables: dict, psi_b: np.ndarray, lam0: np.ndarray, st_in: np.ndarray,
                                  gpu_xw: np.ndarray, gpu_yw: np.ndarray, gpu_zl: np.ndarray,
                                  gpu_chk: np.ndarray, gpu_st: np.ndarray, K: int, T_steps: int, n_check: int = 1024):
    """Cross-checks GPU multi-step 3D trajectory integral (out_chk) & final position against CPU reference!"""
    dt_tau = np.float32(2.4 / 30.0)
    swirl_dt = np.float32((math.pi / 6.0) * (2.4 / 30.0))
    inv_tau_tab = np.float32(TABLE_W / math.tau)
    branch_step = np.float32(math.tau / K)
    R_V = np.float32(1.60)
    H_V = np.float32(0.96)
    R_RING = np.float32(8.40)

    max_pos_err = 0.0
    max_chk_rel_err = 0.0
    # Sample first n_check particles across blocks (block 0..n_check//512) -> better: stride 512 so we hit all 60 (shell, vessel) pairs!
    idxs = np.array([b * 512 + (b % 31) for b in range(60)], dtype=np.int64)
    for idx in idxs:
        blk = int(idx // 512)
        sh = blk % 5
        ves = (blk // 5) % 12
        aVal = tables["shell_a"][sh]
        om_dt = np.float32(tables["shell_omega_psi"][sh] * dt_tau)
        cn = tables["vessel_cos"][ves]
        snp = tables["vessel_sin"][ves]
        xr = np.float32(cn * R_RING)
        yr = np.float32(snp * R_RING)
        pb = np.float32(psi_b[idx])
        l0 = np.float32(lam0[idx])
        s = int(st_in[idx])
        psi0 = np.float32(pb + np.float32(s) * branch_step)
        th_v = tables["tab_th_f2"][sh, :, 0]
        th_s = tables["tab_th_f2"][sh, :, 1]

        sx = np.float32(0.0)
        sy = np.float32(0.0)
        sz = np.float32(0.0)
        xw = yw = zl = np.float32(0.0)
        for st in range(1, T_steps + 1):
            sf = np.float32(st & 16383)
            u_idx = np.float32((psi0 + sf * om_dt) * inv_tau_tab)
            fl = np.floor(u_idx)
            i0 = int(fl) & (TABLE_W - 1)
            theta = np.float32(th_v[i0] + (u_idx - fl) * th_s[i0])
            sn = np.sin(theta)
            cs = np.cos(theta)
            u = max(np.float32(0.5) - aVal * cs, np.float32(1e-6))
            rsu = np.float32(1.0) / np.sqrt(u)
            su = u * rsu
            w = (aVal * sn) * rsu
            lam = np.float32(l0 + sf * swirl_dt)
            suR = su * R_V
            xl = suR * np.sin(lam)
            yl = suR * np.cos(lam)
            zl = w * H_V
            xw = xl * cn - yl * snp + xr
            yw = xl * snp + yl * cn + yr
            sx = np.float32(sx + xw)
            sy = np.float32(sy + yw)
            sz = np.float32(sz + zl)

        chk_ref = float(sx + sy + sz)
        pos_err = max(abs(float(xw) - float(gpu_xw[idx])), abs(float(yw) - float(gpu_yw[idx])), abs(float(zl) - float(gpu_zl[idx])))
        chk_rel = abs(chk_ref - float(gpu_chk[idx])) / max(abs(chk_ref), 1.0)
        max_pos_err = max(max_pos_err, pos_err)
        max_chk_rel_err = max(max_chk_rel_err, chk_rel)
        assert int(gpu_st[idx]) == s, f"State mismatch at idx={idx}"

    print(f"  CPU trajectory cross-check (K={K}, T={T_steps}, 60 (shell,vessel) pairs): max_pos_err={max_pos_err:.2e}, max_chk_rel_err={max_chk_rel_err:.2e}", flush=True)
    assert max_pos_err < 1e-3, f"Position mismatch vs CPU: {max_pos_err}"
    assert max_chk_rel_err < 1e-3, f"Trajectory checksum mismatch vs CPU (DCE check failed!): {max_chk_rel_err}"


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


def run_fused_bench(
    lib: ctypes.CDLL,
    tables: dict,
    mode: str,   # "rw_T1" or "advance_only"
    K: int,
    N_per_gpu: int,
    gpu_ids: list[int],
    meters: list[NVMLMeter],
    target_s: float = 62.0,
    do_cpu_verify: bool = False,
) -> dict:
    fp = ctypes.POINTER(ctypes.c_float)
    bufs = []
    for gid in gpu_ids:
        torch.cuda.set_device(gid)
        assert lib.configure_particle_kernels() == 0
        assert lib.upload_particle_constants(
            tables["shell_a"].ctypes.data_as(fp),
            tables["shell_inv_a"].ctypes.data_as(fp),
            tables["shell_omega_psi"].ctypes.data_as(fp),
            tables["vessel_cos"].ctypes.data_as(fp),
            tables["vessel_sin"].ctypes.data_as(fp),
        ) == 0
        gen = torch.Generator(device=f"cuda:{gid}")
        gen.manual_seed(20261129 + gid * 100 + K)
        psi_b = torch.rand(N_per_gpu, dtype=torch.float32, device=f"cuda:{gid}", generator=gen).mul_(math.tau)
        lam0 = torch.rand(N_per_gpu, dtype=torch.float32, device=f"cuda:{gid}", generator=gen).mul_(math.tau)
        st_in = torch.randint(0, K, (N_per_gpu,), dtype=torch.uint8, device=f"cuda:{gid}", generator=gen)
        tab_th = torch.from_numpy(tables["tab_th_f2"]).to(f"cuda:{gid}").contiguous()
        tab_psi = torch.from_numpy(tables["tab_psi_f2"]).to(f"cuda:{gid}").contiguous()
        ox = torch.empty(N_per_gpu, dtype=torch.float32, device=f"cuda:{gid}")
        oy = torch.empty(N_per_gpu, dtype=torch.float32, device=f"cuda:{gid}")
        oz = torch.empty(N_per_gpu, dtype=torch.float32, device=f"cuda:{gid}")
        ochk = torch.empty(N_per_gpu, dtype=torch.float32, device=f"cuda:{gid}")
        st_out = torch.empty(N_per_gpu, dtype=torch.uint8, device=f"cuda:{gid}")
        err = torch.zeros(1, dtype=torch.int64, device=f"cuda:{gid}")
        bufs.append((psi_b, lam0, st_in, tab_th, tab_psi, ox, oy, oz, ochk, st_out, err))

    def launch_one(idx_local: int, count: int):
        gid = gpu_ids[idx_local]
        torch.cuda.set_device(gid)
        psi_b, lam0, st_in, tab_th, tab_psi, ox, oy, oz, ochk, st_out, err = bufs[idx_local]
        if mode == "rw_T1":
            rc = lib.launch_particles_fused_rw1(
                K, psi_b.data_ptr(), lam0.data_ptr(), st_in.data_ptr(),
                tab_th.data_ptr(), tab_psi.data_ptr(),
                ox.data_ptr(), oy.data_ptr(), oz.data_ptr(), st_out.data_ptr(),
                N_per_gpu, count, err.data_ptr(), 0,
            )
        else:
            rc = lib.launch_particles_fused_advance(
                K, psi_b.data_ptr(), lam0.data_ptr(), st_in.data_ptr(),
                tab_th.data_ptr(), tab_psi.data_ptr(),
                ox.data_ptr(), oy.data_ptr(), oz.data_ptr(), ochk.data_ptr(), st_out.data_ptr(),
                N_per_gpu, count, err.data_ptr(), 0,
            )
        assert rc == 0, f"CUDA error {rc} on GPU {gid}"
        torch.cuda.synchronize(gid)

    # Optional CPU trajectory integral verification on T=1000
    if do_cpu_verify and mode == "advance_only":
        bufs[0][10].zero_()
        launch_one(0, 1000)
        assert int(bufs[0][10].item()) == 0
        verify_advance_trajectory_cpu(
            tables,
            bufs[0][0].cpu().numpy(),
            bufs[0][1].cpu().numpy(),
            bufs[0][2].cpu().numpy(),
            bufs[0][5].cpu().numpy(),
            bufs[0][6].cpu().numpy(),
            bufs[0][7].cpu().numpy(),
            bufs[0][8].cpu().numpy(),
            bufs[0][9].cpu().numpy(),
            K,
            1000,
        )

    # Calibrate ~10.5s chunk on GPU 0
    cal = 2000
    while True:
        bufs[0][10].zero_()
        t0 = time.perf_counter()
        launch_one(0, cal)
        dt_cal = time.perf_counter() - t0
        assert int(bufs[0][10].item()) == 0, f"Warmup error on mode={mode} K={K}: {int(bufs[0][10].item())}"
        if dt_cal >= 0.05 or cal >= 10_000_000:
            break
        cal *= 5
    chunk = max(cal, int(round((cal / max(dt_cal, 1e-6)) * 10.5 / 100.0) * 100))

    # Zero error counters and run timed >= 62s benchmark
    for b in bufs:
        b[10].zero_()
    for gid in gpu_ids:
        torch.cuda.synchronize(gid)

    e0s = [meters[gid].energy_mj() for gid in gpu_ids]
    t_start = time.perf_counter()
    total_count_per_gpu = 0
    launches = 0

    while True:
        if len(gpu_ids) == 1:
            launch_one(0, chunk)
        else:
            ths = [threading.Thread(target=launch_one, args=(i, chunk)) for i in range(len(gpu_ids))]
            for th in ths: th.start()
            for th in ths: th.join()
        total_count_per_gpu += chunk
        launches += 1
        if (time.perf_counter() - t_start) >= target_s:
            break

    t_end = time.perf_counter()
    e1s = [meters[gid].energy_mj() for gid in gpu_ids]

    total_errors = sum(int(b[10].item()) for b in bufs)
    assert total_errors == 0, f"Exactness gate failed for mode={mode} K={K}: {total_errors} errors!"

    dt = t_end - t_start
    gross_de_j = sum((e1 - e0) / 1000.0 for e0, e1 in zip(e0s, e1s))
    N_total = len(gpu_ids) * N_per_gpu
    total_updates = N_total * total_count_per_gpu
    bits_per_state = math.log2(K)
    total_bits_rw = (total_updates if mode == "rw_T1" else N_total * launches) * bits_per_state

    clks = [meters[gid].sm_clock_mhz() for gid in gpu_ids]
    temps = [meters[gid].temp_c() for gid in gpu_ids]
    del bufs
    torch.cuda.empty_cache()

    return {
        "mode": mode,
        "K": K,
        "bits_per_state": bits_per_state,
        "N_per_gpu": N_per_gpu,
        "N_total": N_total,
        "steps_per_particle": total_count_per_gpu,
        "launches": launches,
        "dt_s": dt,
        "gross_dE_J": gross_de_j,
        "gross_power_W": gross_de_j / dt,
        "total_particle_updates": total_updates,
        "total_bits_rw": total_bits_rw,
        "errors": total_errors,
        "updates_per_s": total_updates / dt,
        "batch_steps_per_s": total_count_per_gpu / dt,
        "bits_rw_per_s": total_bits_rw / dt,
        "sm_clocks_MHz": clks,
        "temps_C": temps,
    }


def main():
    gpu_count = torch.cuda.device_count()
    gpu_names = [torch.cuda.get_device_name(i) for i in range(gpu_count)]
    print(f"FUSED PARTICLE BENCH v2 (SASS-AUDITED, 100% OCCUPANCY, ZERO DCE) — GPUs ({gpu_count}): {gpu_names}", flush=True)
    meters = [NVMLMeter(i) for i in range(gpu_count)]
    tables = build_exact_tables()
    lib, ptxas_log, sass_audit = compile_particles(DATA_DIR / "particles_fused.cu")

    torch.cuda.set_device(0)
    assert lib.configure_particle_kernels() == 0
    occ = {}
    for mode_id, mname in [(0, "rw1"), (1, "adv")]:
        for K in (2, 3, 12):
            blks = lib.query_particle_occupancy(K, mode_id)
            occ[f"{mname}_K{K}"] = {"blocks_per_sm": blks, "threads_per_sm": blks * 512, "occupancy_pct": (blks * 512) / 1024.0 * 100.0}
            print(f"OCCUPANCY {mname}_K{K}: {blks} blocks/SM = {blks*512} threads/SM ({(blks*512)/10.24:.1f}%)", flush=True)

    # Exact multiple of 60 (5 shells x 12 vessels) x 512 threads/block = 30,720
    # 32 x 30,720 = 983,040 particles/GPU (1,920 blocks -> 24 full waves on 40-SM T4 @ 2 blocks/SM!)
    N_per_gpu = 60 * 32 * 512  # 983,040

    _ctx_hold = [torch.zeros(1024, dtype=torch.uint8, device=f"cuda:{i}") for i in range(gpu_count)]

    def suite_for(gids: list[int], tag: str):
        return [
            (f"fused_rw_K2_{tag}", "rw_T1", 2, gids),
            (f"fused_rw_K3_{tag}", "rw_T1", 3, gids),
            (f"fused_rw_K12_{tag}", "rw_T1", 12, gids),
            (f"fused_adv_K2_{tag}", "advance_only", 2, gids),
            (f"fused_adv_K3_{tag}", "advance_only", 3, gids),
            (f"fused_adv_K12_{tag}", "advance_only", 12, gids),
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

        for name, mode, K, gids in benchmarks:
            do_cpu = (rep == 0 and len(gids) == 1)
            r = run_fused_bench(lib, tables, mode, K, N_per_gpu, gids, meters, target_s=62.0, do_cpu_verify=do_cpu)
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
                f"{r['bits_rw_per_J_net']:.3e} net bits/J | P={r['gross_power_W']:.1f}W (net {r['net_power_W']:.1f}W) | errs={r['errors']}",
                flush=True,
            )

        out = {
            "completed_repeats": rep + 1,
            "gpu_count": gpu_count,
            "gpu_names": gpu_names,
            "N_per_gpu": N_per_gpu,
            "occupancy": occ,
            "sass_audit": sass_audit,
            "ptxas_log": ptxas_log,
            "idles": idles,
            "results": results,
        }
        (WORK_DIR / "bench_particles_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\nSAVED COMPLETE 3-REPEAT SASS-AUDITED bench_particles_results.json!", flush=True)


if __name__ == "__main__":
    main()
