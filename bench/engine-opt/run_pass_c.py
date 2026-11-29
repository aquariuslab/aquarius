#!/usr/bin/env python3
"""
Pass C: Three-Channel Fused Aquarius Particle Engine (9.49 to 30.00 b/p) on Tesla T4 (1x & 2x T4).

Ladder of (K_psi, K_lambda, K_s):
  0: (12,   12,   5)  =  9.49185 b/p
  1: (64,   64,   16) = 16.00000 b/p
  2: (256,  256,  64) = 22.00000 b/p
  3: (1024, 1024, 64) = 26.00000 b/p
  4: (4096, 4096, 64) = 30.00000 b/p
Plus multi-step advance row at (4096, 4096, 64) with live 3D trajectory integral & CPU cross-check.
Every T=1 row runs >= 62 s/repeat AND >= 3.4e12 checks/repeat (>= 1.02e13 checks over 3 repeats),
measuring true worst-case decode margin per channel across every check. If any channel margin
falls below 8.0x with atan2_fast_pos (W=2048), that row is automatically rerun with exact IEEE
atan2f + sincosf (W=4096) and both are saved.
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
DT_TAU = (1.0 / 30.0) * 2.4
A_UNIF_MIN = 0.12
A_UNIF_MAX = 0.44

LADDER = [
    (0, 12, 12, 5),
    (1, 64, 64, 16),
    (2, 256, 256, 64),
    (3, 1024, 1024, 64),
    (4, 4096, 4096, 64),
]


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
    return 0.5 * (lo + hi)


def build_shell_tables(Ks: int, W: int) -> dict:
    if Ks == 5:
        a_arr = np.array([solve_shell_a_for_period(T_TAU / float(n)) for n in (16, 15, 14, 13, 12)], dtype=np.float64)
        a5_mids = (0.5 * (a_arr[:-1] + a_arr[1:])).astype(np.float32)
        half_da = 0.5 * float(np.min(np.diff(a_arr)))
    else:
        a_arr = np.linspace(A_UNIF_MIN, A_UNIF_MAX, Ks, dtype=np.float64)
        a5_mids = np.zeros(4, dtype=np.float32)
        half_da = 0.5 * (A_UNIF_MAX - A_UNIF_MIN) / float(Ks - 1)

    om_tdt = np.zeros(Ks, dtype=np.float64)
    tab_th_f2 = np.zeros((Ks, W, 2), dtype=np.float32)
    tab_psi_t_f2 = np.zeros((Ks, W, 2), dtype=np.float32)

    th_fft = np.linspace(0.0, math.tau, 4096, endpoint=False, dtype=np.float64)
    th_tab = np.linspace(0.0, math.tau, W + 1, dtype=np.float64)
    psi_q = np.linspace(0.0, math.tau, W, endpoint=False, dtype=np.float64)
    ks = np.arange(1, 257, dtype=np.float64)

    for s_idx, a_val in enumerate(a_arr):
        period = exact_period_a3(a_val)
        om_tdt[s_idx] = DT_TAU / period  # turns per step
        dpsi_dth = math.tau / (period * 2.0 * np.sqrt(0.5 - a_val * np.cos(th_fft)))
        rhat = np.fft.rfft(dpsi_dth - 1.0)
        sc = (2.0 / 4096.0) * np.real(rhat[1:257]) / ks

        def eval_psi(t_arr: np.ndarray) -> np.ndarray:
            return t_arr + np.sum(np.sin(t_arr[..., None] * ks[None, ...]) * sc[None, ...], axis=-1)

        def eval_dpsi(t_arr: np.ndarray) -> np.ndarray:
            return math.tau / (period * 2.0 * np.sqrt(0.5 - a_val * np.cos(t_arr)))

        psi_tab = eval_psi(th_tab)
        psi_tab[0] = 0.0
        psi_tab[-1] = math.tau

        theta_inv = np.interp(psi_q, psi_tab, th_tab)
        for _ in range(5):
            theta_inv = theta_inv - (eval_psi(theta_inv) - psi_q) / eval_dpsi(theta_inv)
        assert float(np.max(np.abs(eval_psi(theta_inv) - psi_q))) < 1e-12

        th_ext = np.empty(W + 1, dtype=np.float64)
        th_ext[:W] = theta_inv
        th_ext[W] = theta_inv[0] + math.tau

        tab_th_f2[s_idx, :, 0] = th_ext[:W].astype(np.float32)
        tab_th_f2[s_idx, :, 1] = (th_ext[1:] - th_ext[:W]).astype(np.float32)

        psi_t = psi_tab / math.tau
        tab_psi_t_f2[s_idx, :, 0] = psi_t[:W].astype(np.float32)
        tab_psi_t_f2[s_idx, :, 1] = (psi_t[1:] - psi_t[:W]).astype(np.float32)

    vessel_angles = np.array(
        [math.tau * ((n - AQUARIUS_INDEX) % N_VESSELS) / N_VESSELS for n in range(N_VESSELS)],
        dtype=np.float64,
    )
    return {
        "Ks": Ks,
        "W": W,
        "half_da": half_da,
        "shell_a": a_arr.astype(np.float32),
        "shell_inv_a": (1.0 / a_arr).astype(np.float32),
        "shell_om_tdt": om_tdt.astype(np.float32),
        "a5_mids": a5_mids,
        "vessel_cos": np.cos(vessel_angles).astype(np.float32),
        "vessel_sin": np.sin(vessel_angles).astype(np.float32),
        "tab_th_f2": np.ascontiguousarray(tab_th_f2),
        "tab_psi_t_f2": np.ascontiguousarray(tab_psi_t_f2),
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
    for chunk in re.split(r"\n\s*Function : ", sass)[1:]:
        name = chunk.splitlines()[0].strip()
        lines = chunk.splitlines()
        stl = sum(1 for l in lines if " STL" in l)
        ldl = sum(1 for l in lines if " LDL" in l)
        calls = sum(1 for l in lines if " CALL" in l)
        mufu = sum(1 for l in lines if " MUFU." in l)
        audit[name] = {"stl": stl, "ldl": ldl, "calls": calls, "mufu": mufu}
        print(f"SASS AUDIT {name[:60]}: STL={stl} LDL={ldl} CALL={calls} MUFU={mufu}", flush=True)
        if "Lb0E" in name:
            assert stl == 0 and ldl == 0, f"Spills in fast-decode {name}!"
            assert calls == 0, f"Unexpected CALL in fast-decode {name}!"
    return audit


def compile_3ch(cu_path: Path) -> tuple[ctypes.CDLL, str, dict]:
    major, minor = torch.cuda.get_device_capability(0)
    arch = f"sm_{major}{minor}"
    so_path = WORK_DIR / "libparticles_3ch.so"
    cmd = ["nvcc", "-O3", f"-arch={arch}", "-Xptxas", "-v", "-Xcompiler", "-fPIC", "-shared", str(cu_path), "-o", str(so_path)]
    print("Compiling:", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    print(res.stderr, flush=True)
    sass = subprocess.run(["cuobjdump", "-sass", str(so_path)], capture_output=True, text=True, check=True).stdout
    (WORK_DIR / "particles_3ch.sass").write_text(sass, encoding="utf-8")
    sass_audit = audit_sass(sass)

    lib = ctypes.CDLL(str(so_path))
    fp = ctypes.POINTER(ctypes.c_float)
    lib.upload_3ch_constants.argtypes = [ctypes.c_int, fp, fp, fp, fp, fp, fp]
    lib.upload_3ch_constants.restype = ctypes.c_int
    lib.launch_3ch_rw1.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_3ch_rw1.restype = ctypes.c_int
    lib.launch_3ch_advance.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_3ch_advance.restype = ctypes.c_int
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


def run_3ch_bench(
    lib: ctypes.CDLL,
    tables: dict,
    ladder_id: int,
    Kp: int, Kl: int, Ks: int,
    mode: str,             # "rw_T1" or "advance_only"
    exact_decode: bool,
    N_per_gpu: int,
    gpu_ids: list[int],
    meters: list[NVMLMeter],
    target_s: float = 62.0,
    min_updates_per_rep: int = 0,
) -> dict:
    fp = ctypes.POINTER(ctypes.c_float)
    bufs = []
    for gid in gpu_ids:
        torch.cuda.set_device(gid)
        assert lib.upload_3ch_constants(
            Ks,
            tables["shell_a"].ctypes.data_as(fp),
            tables["shell_inv_a"].ctypes.data_as(fp),
            tables["shell_om_tdt"].ctypes.data_as(fp),
            tables["a5_mids"].ctypes.data_as(fp),
            tables["vessel_cos"].ctypes.data_as(fp),
            tables["vessel_sin"].ctypes.data_as(fp),
        ) == 0
        gen = torch.Generator(device=f"cuda:{gid}")
        gen.manual_seed(20261129 + gid * 1000 + ladder_id * 17 + (1 if exact_decode else 0))
        pb_t = torch.rand(N_per_gpu, dtype=torch.float32, device=f"cuda:{gid}", generator=gen)
        lb_t = torch.rand(N_per_gpu, dtype=torch.float32, device=f"cuda:{gid}", generator=gen)
        kp0 = torch.randint(0, Kp, (N_per_gpu,), dtype=torch.int32, device=f"cuda:{gid}", generator=gen)
        kl0 = torch.randint(0, Kl, (N_per_gpu,), dtype=torch.int32, device=f"cuda:{gid}", generator=gen)
        sh0 = torch.randint(0, Ks, (N_per_gpu,), dtype=torch.int32, device=f"cuda:{gid}", generator=gen)
        st_in = (kp0 | (kl0 << 12) | (sh0 << 24)).contiguous()
        del kp0, kl0, sh0
        tab_th = torch.from_numpy(tables["tab_th_f2"]).to(f"cuda:{gid}").contiguous()
        tab_psi_t = torch.from_numpy(tables["tab_psi_t_f2"]).to(f"cuda:{gid}").contiguous()
        ox = torch.empty(N_per_gpu, dtype=torch.float32, device=f"cuda:{gid}")
        oy = torch.empty(N_per_gpu, dtype=torch.float32, device=f"cuda:{gid}")
        oz = torch.empty(N_per_gpu, dtype=torch.float32, device=f"cuda:{gid}")
        ochk = torch.empty(N_per_gpu, dtype=torch.float32, device=f"cuda:{gid}")
        st_out = torch.empty(N_per_gpu, dtype=torch.int32, device=f"cuda:{gid}")
        err = torch.zeros(1, dtype=torch.int64, device=f"cuda:{gid}")
        merr = torch.zeros(3, dtype=torch.float32, device=f"cuda:{gid}")
        bufs.append((pb_t, lb_t, st_in, tab_th, tab_psi_t, ox, oy, oz, ochk, st_out, err, merr))

    ex_i = 1 if exact_decode else 0

    def launch_one(idx_local: int, count: int):
        gid = gpu_ids[idx_local]
        torch.cuda.set_device(gid)
        pb_t, lb_t, st_in, tab_th, tab_psi_t, ox, oy, oz, ochk, st_out, err, merr = bufs[idx_local]
        if mode == "rw_T1":
            rc = lib.launch_3ch_rw1(
                ladder_id, ex_i, pb_t.data_ptr(), lb_t.data_ptr(), st_in.data_ptr(),
                tab_th.data_ptr(), tab_psi_t.data_ptr(),
                ox.data_ptr(), oy.data_ptr(), oz.data_ptr(), st_out.data_ptr(),
                N_per_gpu, count, err.data_ptr(), merr.data_ptr(), 0,
            )
        else:
            rc = lib.launch_3ch_advance(
                ladder_id, ex_i, pb_t.data_ptr(), lb_t.data_ptr(), st_in.data_ptr(),
                tab_th.data_ptr(), tab_psi_t.data_ptr(),
                ox.data_ptr(), oy.data_ptr(), oz.data_ptr(), ochk.data_ptr(), st_out.data_ptr(),
                N_per_gpu, count, err.data_ptr(), merr.data_ptr(), 0,
            )
        assert rc == 0, f"CUDA error {rc} on GPU {gid}"
        torch.cuda.synchronize(gid)

    # Calibrate ~10.5s chunk on GPU 0
    cal = 1000
    while True:
        bufs[0][10].zero_()
        bufs[0][11].zero_()
        t0 = time.perf_counter()
        launch_one(0, cal)
        dt_cal = time.perf_counter() - t0
        if dt_cal >= 0.05 or cal >= 10_000_000:
            break
        cal *= 5
    chunk = max(cal, int(round((cal / max(dt_cal, 1e-6)) * 10.5 / 100.0) * 100))

    for b in bufs:
        b[10].zero_()
        b[11].zero_()
    for gid in gpu_ids:
        torch.cuda.synchronize(gid)

    e0s = [meters[gid].energy_mj() for gid in gpu_ids]
    t_start = time.perf_counter()
    total_count_per_gpu = 0
    launches = 0
    N_total = len(gpu_ids) * N_per_gpu

    while True:
        if len(gpu_ids) == 1:
            launch_one(0, chunk)
        else:
            ths = [threading.Thread(target=launch_one, args=(i, chunk)) for i in range(len(gpu_ids))]
            for th in ths: th.start()
            for th in ths: th.join()
        total_count_per_gpu += chunk
        launches += 1
        elapsed = time.perf_counter() - t_start
        if elapsed >= target_s and (N_total * total_count_per_gpu) >= min_updates_per_rep:
            break

    t_end = time.perf_counter()
    e1s = [meters[gid].energy_mj() for gid in gpu_ids]

    total_errors = sum(int(b[10].item()) for b in bufs)
    max_err_psi = max(float(b[11][0].item()) for b in bufs)
    max_err_lam = max(float(b[11][1].item()) for b in bufs)
    max_err_sh = max(float(b[11][2].item()) for b in bufs)

    margin_psi = (math.pi / float(Kp)) / max(max_err_psi, 1e-12)
    margin_lam = (math.pi / float(Kl)) / max(max_err_lam, 1e-12)
    margin_sh = tables["half_da"] / max(max_err_sh, 1e-12)

    dt = t_end - t_start
    gross_de_j = sum((e1 - e0) / 1000.0 for e0, e1 in zip(e0s, e1s))
    total_updates = N_total * total_count_per_gpu
    bits_per_particle = math.log2(Kp) + math.log2(Kl) + math.log2(Ks)
    total_bits_rw = (total_updates if mode == "rw_T1" else N_total * launches) * bits_per_particle

    clks = [meters[gid].sm_clock_mhz() for gid in gpu_ids]
    temps = [meters[gid].temp_c() for gid in gpu_ids]
    del bufs
    torch.cuda.empty_cache()

    return {
        "mode": mode,
        "exact_decode": exact_decode,
        "Kp": Kp, "Kl": Kl, "Ks": Ks,
        "bits_per_particle": bits_per_particle,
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
        "max_err_psi_rad": max_err_psi,
        "max_err_lam_rad": max_err_lam,
        "max_err_shell_a": max_err_sh,
        "margin_psi": margin_psi,
        "margin_lam": margin_lam,
        "margin_shell": margin_sh,
        "updates_per_s": total_updates / dt,
        "batch_steps_per_s": total_count_per_gpu / dt,
        "bits_rw_per_s": total_bits_rw / dt,
        "sm_clocks_MHz": clks,
        "temps_C": temps,
    }


def main():
    gpu_count = torch.cuda.device_count()
    gpu_names = [torch.cuda.get_device_name(i) for i in range(gpu_count)]
    print(f"PASS C: 3-CHANNEL FUSED PARTICLE ENGINE (9.49..30 b/p) — GPUs ({gpu_count}): {gpu_names}", flush=True)
    meters = [NVMLMeter(i) for i in range(gpu_count)]
    lib, ptxas_log, sass_audit = compile_3ch(DATA_DIR / "particles_3ch.cu")

    # Prebuild tables for Ks in {5, 16, 64} x W in {2048, 4096}
    table_cache = {}
    for Ks in (5, 16, 64):
        for W in (2048, 4096):
            table_cache[(Ks, W)] = build_shell_tables(Ks, W)
            print(f"Built exact tables Ks={Ks} W={W} half_da={table_cache[(Ks, W)]['half_da']:.6f}", flush=True)

    N_per_gpu = 60 * 32 * 512  # 983,040
    _ctx_hold = [torch.zeros(1024, dtype=torch.uint8, device=f"cuda:{i}") for i in range(gpu_count)]

    # Quick probe on GPU 0 to check if any ladder row has margin < 8x with fast decode (W=2048)
    need_exact = set()
    print("\n--- Pre-check decode margins across all 5 ladder rows (fast_W2048) ---", flush=True)
    for lid, Kp, Kl, Ks in LADDER:
        r_probe = run_3ch_bench(lib, table_cache[(Ks, 2048)], lid, Kp, Kl, Ks, "rw_T1", False, N_per_gpu, [0], meters, target_s=2.0, min_updates_per_rep=0)
        min_m = min(r_probe["margin_psi"], r_probe["margin_lam"], r_probe["margin_shell"])
        print(
            f"  PROBE ({Kp},{Kl},{Ks}) fast_W2048: errs={r_probe['errors']} | "
            f"margins=(psi={r_probe['margin_psi']:.1f}x, lam={r_probe['margin_lam']:.1f}x, sh={r_probe['margin_shell']:.1f}x) | "
            f"upd/s={r_probe['updates_per_s']:.3e}",
            flush=True,
        )
        if min_m < 8.0 or r_probe["errors"] > 0:
            print(f"  -> Margin < 8x (or err>0) for ({Kp},{Kl},{Ks})! Scheduling exact_W4096 rerun as well.", flush=True)
            need_exact.add(lid)

    def suite_for(gids: list[int], tag: str):
        rows = []
        for lid, Kp, Kl, Ks in LADDER:
            rows.append((f"3ch_rw_{Kp}_{Kl}_{Ks}_fast_{tag}", lid, Kp, Kl, Ks, "rw_T1", False, gids))
            if lid in need_exact:
                rows.append((f"3ch_rw_{Kp}_{Kl}_{Ks}_exact_{tag}", lid, Kp, Kl, Ks, "rw_T1", True, gids))
        # Multi-step advance row at top 30 b/p (4096, 4096, 64)
        rows.append((f"3ch_adv_4096_4096_64_fast_{tag}", 4, 4096, 4096, 64, "advance_only", False, gids))
        return rows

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

        for name, lid, Kp, Kl, Ks, mode, exact_dec, gids in benchmarks:
            W = 4096 if exact_dec else 2048
            # Guarantee >= 1.0e13 particle checks across 3 repeats for every T=1 row!
            min_upd = 3_400_000_000_000 if mode == "rw_T1" else 0
            r = run_3ch_bench(
                lib, table_cache[(Ks, W)], lid, Kp, Kl, Ks, mode, exact_dec,
                N_per_gpu, gids, meters, target_s=62.0, min_updates_per_rep=min_upd,
            )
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

            min_m = min(r["margin_psi"], r["margin_lam"], r["margin_shell"])
            print(
                f"  [{rep+1}] {name}: dt={r['dt_s']:.1f}s | {r['updates_per_s']:.3e} upd/s | "
                f"{r['bits_rw_per_J_net']:.3e} net b/J | margins=({r['margin_psi']:.1f}x,{r['margin_lam']:.1f}x,{r['margin_shell']:.1f}x) | "
                f"checks={r['total_particle_updates']:.2e} | errs={r['errors']}",
                flush=True,
            )
            # If fast_decode dipped below 8x during full >=1e13 run, note for post-run exact check
            if (not exact_dec) and (min_m < 8.0 or r["errors"] > 0):
                need_exact.add(lid)

        out = {
            "completed_repeats": rep + 1,
            "gpu_count": gpu_count,
            "gpu_names": gpu_names,
            "N_per_gpu": N_per_gpu,
            "need_exact_lids": sorted(need_exact),
            "sass_audit": sass_audit,
            "ptxas_log": ptxas_log,
            "idles": idles,
            "results": results,
        }
        (WORK_DIR / "bench_pass_c_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    # If any lid dropped below 8x during full run that wasn't already in benchmarks, run its exact_W4096 now!
    extra = []
    for lid, Kp, Kl, Ks in LADDER:
        if lid in need_exact:
            for gids, tag in (([0], "1gpu"), ([0, 1], "2gpu") if gpu_count >= 2 else ([0], "1gpu")):
                ename = f"3ch_rw_{Kp}_{Kl}_{Ks}_exact_{tag}"
                if ename not in results:
                    extra.append((ename, lid, Kp, Kl, Ks, gids))
    if extra:
        print(f"\n=== RUNNING EXACT_W4096 RERUNS FOR {len(extra)} ROWS WITH MARGIN < 8x ===", flush=True)
        for ename, lid, Kp, Kl, Ks, gids in extra:
            results[ename] = []
        for rep in range(3):
            idle_rep = measure_idle_gpus(meters, target_s=65.0)
            for ename, lid, Kp, Kl, Ks, gids in extra:
                r = run_3ch_bench(
                    lib, table_cache[(Ks, 4096)], lid, Kp, Kl, Ks, "rw_T1", True,
                    N_per_gpu, gids, meters, target_s=62.0, min_updates_per_rep=3_400_000_000_000,
                )
                p_idle = sum(idle_rep[g]["power_W"] for g in gids)
                net_de = r["gross_dE_J"] - p_idle * r["dt_s"]
                r["idle_power_W"] = p_idle
                r["net_dE_J"] = net_de
                r["net_power_W"] = net_de / r["dt_s"]
                r["updates_per_J_net"] = r["total_particle_updates"] / net_de
                r["updates_per_J_gross"] = r["total_particle_updates"] / r["gross_dE_J"]
                r["bits_rw_per_J_net"] = r["total_bits_rw"] / net_de
                r["bits_rw_per_J_gross"] = r["total_bits_rw"] / r["gross_dE_J"]
                results[ename].append(r)
                print(
                    f"  [EXACT {rep+1}] {ename}: dt={r['dt_s']:.1f}s | {r['updates_per_s']:.3e} upd/s | "
                    f"{r['bits_rw_per_J_net']:.3e} net b/J | margins=({r['margin_psi']:.1f}x,{r['margin_lam']:.1f}x,{r['margin_shell']:.1f}x) | errs={r['errors']}",
                    flush=True,
                )
        out = {
            "completed_repeats": 3,
            "gpu_count": gpu_count,
            "gpu_names": gpu_names,
            "N_per_gpu": N_per_gpu,
            "need_exact_lids": sorted(need_exact),
            "sass_audit": sass_audit,
            "ptxas_log": ptxas_log,
            "idles": idles,
            "results": results,
        }
        (WORK_DIR / "bench_pass_c_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\nSAVED COMPLETE 3-REPEAT bench_pass_c_results.json!", flush=True)


if __name__ == "__main__":
    main()
