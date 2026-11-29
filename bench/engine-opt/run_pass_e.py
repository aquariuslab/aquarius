#!/usr/bin/env python3
"""
Pass E: Closed-Form Shell & Swirl + Shared-Memory SVD Meridional 3-Channel Kernel
        at 30 b/p (4096, 4096, 64), 33 b/p (8192, 8192, 128), and 36 b/p (16384, 16384, 256)
        on Tesla T4 (1x T4 & 2x T4).

Same NVML protocol (65 s P0 idle x 3, >= 62 s active x 3, idle-subtracted), >= 1.0e13 verified
particle checks per row, 0 errors required, exact per-channel worst-case decode margins tracked.
Automatically switches from atan2_fast_pos (mode 0) to exact 1-ULP deg-13 minimax (mode 1) or
IEEE sincosf+atan2f (mode 2) wherever any channel margin falls below 8.0x.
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
DT_TAU = (1.0 / 30.0) * 2.4
A_MIN = 0.12
A_MAX = 0.40
W_HALF = 512
W_EFF = 1024

CONFIGS = [
    (0, 4096, 4096, 64),
    (1, 8192, 8192, 128),
    (2, 16384, 16384, 256),
]
MODE_NAMES = {0: "atan2_fast_pos", 1: "atan2_deg13_exact", 2: "ieee_sincos_atan2"}


def elliptic_k_agm(m: float) -> float:
    a_g = 1.0
    b_g = math.sqrt(1.0 - m)
    while abs(a_g - b_g) > 1e-15:
        a_g, b_g = 0.5 * (a_g + b_g), math.sqrt(a_g * b_g)
    return 0.5 * math.pi / a_g


def exact_period_a3(a_val: float) -> float:
    m_mod = 2.0 * a_val / (0.5 + a_val)
    return (2.0 / math.sqrt(0.5 + a_val)) * elliptic_k_agm(m_mod)


def build_svd_smem_tables(Ks: int) -> dict:
    a_arr = np.linspace(A_MIN, A_MAX, Ks, dtype=np.float64)
    om_tdt = np.zeros(Ks, dtype=np.float64)
    th_fft = np.linspace(0.0, math.tau, 4096, endpoint=False, dtype=np.float64)
    ang_half = np.linspace(0.0, math.pi, W_HALF + 1, dtype=np.float64)
    th_full = np.linspace(0.0, math.tau, W_EFF + 1, dtype=np.float64)
    ks = np.arange(1, 257, dtype=np.float64)

    M_th = np.zeros((Ks, W_HALF + 1), dtype=np.float64)
    M_psi = np.zeros((Ks, W_HALF + 1), dtype=np.float64)

    for i, a in enumerate(a_arr):
        P = exact_period_a3(a)
        om_tdt[i] = DT_TAU / P
        rhat = np.fft.rfft(math.tau / (P * 2.0 * np.sqrt(0.5 - a * np.cos(th_fft))) - 1.0)
        sc = (2.0 / 4096.0) * np.real(rhat[1:257]) / ks

        def eval_psi(t: np.ndarray) -> np.ndarray:
            return t + np.sum(np.sin(t[..., None] * ks[None, ...]) * sc[None, ...], axis=-1)

        def eval_dpsi(t: np.ndarray) -> np.ndarray:
            return math.tau / (P * 2.0 * np.sqrt(0.5 - a * np.cos(t)))

        pt_half = eval_psi(ang_half)
        pt_half[0] = 0.0
        pt_half[-1] = math.pi
        M_psi[i] = (pt_half - ang_half) / math.tau  # odd delta_psi in turns!

        pt_full = eval_psi(th_full)
        pt_full[0] = 0.0
        pt_full[-1] = math.tau
        ti = np.interp(ang_half, pt_full, th_full)
        for _ in range(5):
            ti -= (eval_psi(ti) - ang_half) / eval_dpsi(ti)
        ti[0] = 0.0
        ti[-1] = math.pi
        M_th[i] = ti - ang_half  # odd delta_theta in rad!

    U1, S1, Vt1 = np.linalg.svd(M_th, full_matrices=False)
    U2, S2, Vt2 = np.linalg.svd(M_psi, full_matrices=False)

    # Ensure index 0 is identically 0.0f (exact odd symmetry f(0) = f(pi) = 0)
    B_th = np.ascontiguousarray(Vt1[:4, :W_HALF].T.astype(np.float32))
    B_th[0, :] = 0.0
    B_psi0 = np.ascontiguousarray(Vt2[:4, :W_HALF].T.astype(np.float32))
    B_psi0[0, :] = 0.0
    B_psi1 = np.ascontiguousarray(Vt2[4:6, :W_HALF].T.astype(np.float32))
    B_psi1[0, :] = 0.0

    c_th = np.zeros((256, 4), dtype=np.float32)
    c_th[:Ks] = (U1[:, :4] * S1[:4]).astype(np.float32)
    c_psi0 = np.zeros((256, 4), dtype=np.float32)
    c_psi0[:Ks] = (U2[:, :4] * S2[:4]).astype(np.float32)
    c_psi1_meta = np.zeros((256, 4), dtype=np.float32)
    c_psi1_meta[:Ks, 0:2] = (U2[:, 4:6] * S2[4:6]).astype(np.float32)
    c_psi1_meta[:Ks, 2] = om_tdt.astype(np.float32)
    c_psi1_meta[:Ks, 3] = (1.0 / a_arr).astype(np.float32)

    vessel_angles = np.array(
        [math.tau * ((n - AQUARIUS_INDEX) % N_VESSELS) / N_VESSELS for n in range(N_VESSELS)],
        dtype=np.float64,
    )
    return {
        "Ks": Ks,
        "half_da": 0.5 * (A_MAX - A_MIN) / float(Ks - 1),
        "B_th": B_th,
        "B_psi0": B_psi0,
        "B_psi1": B_psi1,
        "c_th": np.ascontiguousarray(c_th),
        "c_psi0": np.ascontiguousarray(c_psi0),
        "c_psi1_meta": np.ascontiguousarray(c_psi1_meta),
        "vessel_cos": np.cos(vessel_angles).astype(np.float32),
        "vessel_sin": np.sin(vessel_angles).astype(np.float32),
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
        lds = sum(1 for l in lines if " LDS." in l)
        audit[name] = {"stl": stl, "ldl": ldl, "calls": calls, "mufu": mufu, "lds": lds}
        print(f"SASS AUDIT {name[:62]}: STL={stl} LDL={ldl} CALL={calls} MUFU={mufu} LDS={lds}", flush=True)
        if "Li0EE" in name or "Li1EE" in name:
            assert stl == 0 and ldl == 0, f"Spills in branchless {name}!"
            assert calls == 0, f"Unexpected CALL in branchless {name}!"
    return audit


def compile_pass_e(cu_path: Path) -> tuple[ctypes.CDLL, str, dict]:
    major, minor = torch.cuda.get_device_capability(0)
    arch = f"sm_{major}{minor}"
    so_path = WORK_DIR / "libparticles_pass_e.so"
    cmd = ["nvcc", "-O3", f"-arch={arch}", "-Xptxas", "-v", "-Xcompiler", "-fPIC", "-shared", str(cu_path), "-o", str(so_path)]
    print("Compiling:", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.stdout: print(res.stdout, flush=True)
    if res.stderr: print(res.stderr, flush=True)
    res.check_returncode()
    sass = subprocess.run(["cuobjdump", "-sass", str(so_path)], capture_output=True, text=True, check=True).stdout
    (WORK_DIR / "particles_pass_e.sass").write_text(sass, encoding="utf-8")
    sass_audit = audit_sass(sass)

    lib = ctypes.CDLL(str(so_path))
    fp = ctypes.POINTER(ctypes.c_float)
    lib.configure_pass_e_kernels.argtypes = []
    lib.configure_pass_e_kernels.restype = ctypes.c_int
    lib.query_pass_e_occupancy.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.query_pass_e_occupancy.restype = ctypes.c_int
    lib.upload_pass_e_vessels.argtypes = [fp, fp]
    lib.upload_pass_e_vessels.restype = ctypes.c_int
    lib.launch_pass_e_rw1.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_pass_e_rw1.restype = ctypes.c_int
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


def run_pass_e_bench(
    lib: ctypes.CDLL,
    tables: dict,
    cfg_id: int, Kp: int, Kl: int, Ks: int,
    decode_mode: int,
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
        assert lib.configure_pass_e_kernels() == 0
        assert lib.upload_pass_e_vessels(
            tables["vessel_cos"].ctypes.data_as(fp),
            tables["vessel_sin"].ctypes.data_as(fp),
        ) == 0
        gen = torch.Generator(device=f"cuda:{gid}")
        gen.manual_seed(20261129 + gid * 1000 + cfg_id * 31 + decode_mode)
        pb_t = torch.rand(N_per_gpu, dtype=torch.float32, device=f"cuda:{gid}", generator=gen)
        lb_t = torch.rand(N_per_gpu, dtype=torch.float32, device=f"cuda:{gid}", generator=gen)
        kp0 = torch.randint(0, Kp, (N_per_gpu,), dtype=torch.int64, device=f"cuda:{gid}", generator=gen)
        kl0 = torch.randint(0, Kl, (N_per_gpu,), dtype=torch.int64, device=f"cuda:{gid}", generator=gen)
        sh0 = torch.randint(0, Ks, (N_per_gpu,), dtype=torch.int64, device=f"cuda:{gid}", generator=gen)
        st_in = (kp0 | (kl0 << 14) | (sh0 << 28)).contiguous()
        del kp0, kl0, sh0
        t_B_th = torch.from_numpy(tables["B_th"]).to(f"cuda:{gid}").contiguous()
        t_B_p0 = torch.from_numpy(tables["B_psi0"]).to(f"cuda:{gid}").contiguous()
        t_B_p1 = torch.from_numpy(tables["B_psi1"]).to(f"cuda:{gid}").contiguous()
        t_c_th = torch.from_numpy(tables["c_th"]).to(f"cuda:{gid}").contiguous()
        t_c_p0 = torch.from_numpy(tables["c_psi0"]).to(f"cuda:{gid}").contiguous()
        t_c_p1 = torch.from_numpy(tables["c_psi1_meta"]).to(f"cuda:{gid}").contiguous()
        ox = torch.empty(N_per_gpu, dtype=torch.float32, device=f"cuda:{gid}")
        oy = torch.empty(N_per_gpu, dtype=torch.float32, device=f"cuda:{gid}")
        oz = torch.empty(N_per_gpu, dtype=torch.float32, device=f"cuda:{gid}")
        st_out = torch.empty(N_per_gpu, dtype=torch.int64, device=f"cuda:{gid}")
        err = torch.zeros(1, dtype=torch.int64, device=f"cuda:{gid}")
        merr = torch.zeros(3, dtype=torch.float32, device=f"cuda:{gid}")
        bufs.append((pb_t, lb_t, st_in, t_B_th, t_B_p0, t_B_p1, t_c_th, t_c_p0, t_c_p1, ox, oy, oz, st_out, err, merr))

    def launch_one(idx_local: int, count: int):
        gid = gpu_ids[idx_local]
        torch.cuda.set_device(gid)
        pb_t, lb_t, st_in, t_B_th, t_B_p0, t_B_p1, t_c_th, t_c_p0, t_c_p1, ox, oy, oz, st_out, err, merr = bufs[idx_local]
        rc = lib.launch_pass_e_rw1(
            cfg_id, decode_mode,
            pb_t.data_ptr(), lb_t.data_ptr(), st_in.data_ptr(),
            t_B_th.data_ptr(), t_B_p0.data_ptr(), t_B_p1.data_ptr(),
            t_c_th.data_ptr(), t_c_p0.data_ptr(), t_c_p1.data_ptr(),
            ox.data_ptr(), oy.data_ptr(), oz.data_ptr(), st_out.data_ptr(),
            N_per_gpu, count, err.data_ptr(), merr.data_ptr(), 0,
        )
        assert rc == 0, f"CUDA error {rc} on GPU {gid}"
        torch.cuda.synchronize(gid)

    cal = 1000
    while True:
        bufs[0][13].zero_()
        bufs[0][14].zero_()
        t0 = time.perf_counter()
        launch_one(0, cal)
        dt_cal = time.perf_counter() - t0
        if dt_cal >= 0.05 or cal >= 10_000_000:
            break
        cal *= 5
    chunk = max(cal, int(round((cal / max(dt_cal, 1e-6)) * 10.5 / 100.0) * 100))

    for b in bufs:
        b[13].zero_()
        b[14].zero_()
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
        if (time.perf_counter() - t_start) >= target_s and (N_total * total_count_per_gpu) >= min_updates_per_rep:
            break

    t_end = time.perf_counter()
    e1s = [meters[gid].energy_mj() for gid in gpu_ids]

    total_errors = sum(int(b[13].item()) for b in bufs)
    max_err_psi = max(float(b[14][0].item()) for b in bufs)
    max_err_lam = max(float(b[14][1].item()) for b in bufs)
    max_err_sh = max(float(b[14][2].item()) for b in bufs)

    margin_psi = (math.pi / float(Kp)) / max(max_err_psi, 1e-12)
    margin_lam = (math.pi / float(Kl)) / max(max_err_lam, 1e-12)
    margin_sh = tables["half_da"] / max(max_err_sh, 1e-12)

    dt = t_end - t_start
    gross_de_j = sum((e1 - e0) / 1000.0 for e0, e1 in zip(e0s, e1s))
    total_updates = N_total * total_count_per_gpu
    bits_per_particle = math.log2(Kp) + math.log2(Kl) + math.log2(Ks)
    total_bits_rw = total_updates * bits_per_particle
    clks = [meters[gid].sm_clock_mhz() for gid in gpu_ids]
    temps = [meters[gid].temp_c() for gid in gpu_ids]
    del bufs
    torch.cuda.empty_cache()

    return {
        "decode_mode": decode_mode,
        "decode_name": MODE_NAMES[decode_mode],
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
    print(f"PASS E: SHARED-MEM SVD 3-CHANNEL (30, 33, 36 b/p) — GPUs ({gpu_count}): {gpu_names}", flush=True)
    meters = [NVMLMeter(i) for i in range(gpu_count)]
    lib, ptxas_log, sass_audit = compile_pass_e(DATA_DIR / "particles_pass_e.cu")

    torch.cuda.set_device(0)
    assert lib.configure_pass_e_kernels() == 0
    occ = {
        "30bp_fast": lib.query_pass_e_occupancy(0, 0),
        "30bp_deg13": lib.query_pass_e_occupancy(0, 1),
        "33bp_deg13": lib.query_pass_e_occupancy(1, 1),
        "36bp_deg13": lib.query_pass_e_occupancy(2, 1),
    }
    print("OCCUPANCY (blocks/SM, 2 = 100%):", occ, flush=True)

    table_cache = {Ks: build_svd_smem_tables(Ks) for _, _, _, Ks in CONFIGS}
    N_per_gpu = 60 * 32 * 512  # 983,040
    _ctx_hold = [torch.zeros(1024, dtype=torch.uint8, device=f"cuda:{i}") for i in range(gpu_count)]

    # Pre-probe decode modes on GPU 0 to choose optimal >= 8x margin decode per config
    probes = {}
    chosen_mode = {}
    print("\n--- Pre-probe decode margins on GPU 0 ---", flush=True)
    for cid, Kp, Kl, Ks in CONFIGS:
        sel = None
        for dm in (0, 1, 2):
            rp = run_pass_e_bench(lib, table_cache[Ks], cid, Kp, Kl, Ks, dm, N_per_gpu, [0], meters, target_s=2.0, min_updates_per_rep=0)
            min_m = min(rp["margin_psi"], rp["margin_lam"], rp["margin_shell"])
            probes[f"{Kp}_{Kl}_{Ks}_m{dm}"] = {
                "decode_name": MODE_NAMES[dm], "errors": rp["errors"],
                "margin_psi": rp["margin_psi"], "margin_lam": rp["margin_lam"], "margin_shell": rp["margin_shell"],
                "updates_per_s": rp["updates_per_s"],
            }
            print(
                f"  PROBE ({Kp},{Kl},{Ks}) {MODE_NAMES[dm]:17s}: errs={rp['errors']} | "
                f"margins=({rp['margin_psi']:.1f}x, {rp['margin_lam']:.1f}x, {rp['margin_shell']:.1f}x) | upd/s={rp['updates_per_s']:.3e}",
                flush=True,
            )
            if sel is None and rp["errors"] == 0 and min_m >= 8.0:
                sel = dm
                break
        assert sel is not None, f"No decode mode achieved >=8x margin for ({Kp},{Kl},{Ks})!"
        chosen_mode[cid] = sel
        print(f"  -> Selected {MODE_NAMES[sel]} for ({Kp},{Kl},{Ks})", flush=True)

    def suite_for(gids: list[int], tag: str):
        rows = []
        for cid, Kp, Kl, Ks in CONFIGS:
            dm = chosen_mode[cid]
            rows.append((f"passe_{Kp}_{Kl}_{Ks}_m{dm}_{tag}", cid, Kp, Kl, Ks, dm, gids))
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

        for name, cid, Kp, Kl, Ks, dm, gids in benchmarks:
            # >= 3.4e12 checks/repeat -> >= 1.02e13 verified checks across 3 repeats per row!
            r = run_pass_e_bench(
                lib, table_cache[Ks], cid, Kp, Kl, Ks, dm,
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
            results[name].append(r)
            assert r["errors"] == 0, f"Exactness gate failed for {name}: {r['errors']} errors!"
            print(
                f"  [{rep+1}] {name}: dt={r['dt_s']:.1f}s | {r['updates_per_s']:.3e} upd/s | "
                f"{r['bits_rw_per_J_net']:.3e} net b/J | margins=({r['margin_psi']:.1f}x,{r['margin_lam']:.1f}x,{r['margin_shell']:.1f}x) | "
                f"chk={r['total_particle_updates']:.2e} | err={r['errors']}",
                flush=True,
            )

        out = {
            "completed_repeats": rep + 1,
            "gpu_count": gpu_count,
            "gpu_names": gpu_names,
            "N_per_gpu": N_per_gpu,
            "occupancy": occ,
            "probes": probes,
            "chosen_mode": chosen_mode,
            "sass_audit": sass_audit,
            "ptxas_log": ptxas_log,
            "idles": idles,
            "results": results,
        }
        (WORK_DIR / "bench_pass_e_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\nSAVED COMPLETE 3-REPEAT bench_pass_e_results.json!", flush=True)


if __name__ == "__main__":
    main()
