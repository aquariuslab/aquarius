#!/usr/bin/env python3
"""Pass H (v2) Kaggle T4x2 NVML benchmark: Error-Free Arithmetic on Meridional Channel + Trimmed SASS.

Measures:
  1. SASS audit (total insns, hot-loop insns, registers, MUFU, LDS, I2F, SHFL, FRND, FP32, 0 spills, 100% occ).
  2. Pre-run GPU margin probes on Tesla T4 at K_psi = 2^18, 2^19, 2^20 and K_s = 32768, 65536.
  3. 3-repeat NVML idle-subtracted benchmark (>= 62 s/repeat, >= 1.0e13 checks/row, 0 errors) on 1x T4 and 2x T4.
"""
from __future__ import annotations

import ctypes
import json
import math
import os
import re
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR
for _p in Path("/kaggle/input").rglob("particles_pass_h.cu") if Path("/kaggle/input").exists() else []:
    DATA_DIR = _p.parent
    break
WORK_DIR = Path(".") if Path(".").exists() else (SCRIPT_DIR / "out")
WORK_DIR.mkdir(parents=True, exist_ok=True)

A_MIN = 0.12
A_MAX = 0.40
R_RING = 8.40
N_VESSELS = 12
W_HALF = 1024
W_EFF = 2048
DT_TAU = math.tau / 900.0
TWO32 = 4294967296.0
H4_SCALE = 65536.0

# Explicit margin probes covering K_psi = 2^18, 2^19, 2^20 (3-ch & 4-ch)
MARGIN_PROBES = [
    (0, 18, 20, 32768, False, "probe_2p18_psi_2p20_lam_32k"),
    (1, 18, 20, 65536, False, "probe_2p18_psi_2p20_lam_64k"),
    (3, 18, 20, 65536, True,  "probe_2p18_psi_2p20_lam_64k_v12"),
    (4, 19, 20, 32768, False, "probe_2p19_psi_2p20_lam_32k"),
    (5, 19, 20, 65536, False, "probe_2p19_psi_2p20_lam_64k"),
    (6, 19, 20, 65536, True,  "probe_2p19_psi_2p20_lam_64k_v12"),
    (7, 20, 20, 65536, False, "probe_2p20_psi_2p20_lam_64k"),
    (8, 20, 20, 65536, True,  "probe_2p20_psi_2p20_lam_64k_v12"),
]

# Candidate ladders (auto-selected by >= 8.2x probe margin rule on T4 silicon)
LADDER_BP18_KS64K = [
    (0, 18, 20, 32768, False, "53bp_3ch_262k_1M_32k"),
    (1, 18, 20, 65536, False, "54bp_3ch_262k_1M_64k"),
    (2, 18, 20, 32768, True,  "56.6bp_4ch_262k_1M_32k_v12"),
    (3, 18, 20, 65536, True,  "57.6bp_4ch_262k_1M_64k_v12"),
]
LADDER_BP19_KS64K = [
    (4, 19, 20, 32768, False, "54bp_3ch_524k_1M_32k"),
    (5, 19, 20, 65536, False, "55bp_3ch_524k_1M_64k"),
    (3, 18, 20, 65536, True,  "57.6bp_4ch_262k_1M_64k_v12"),
    (6, 19, 20, 65536, True,  "58.6bp_4ch_524k_1M_64k_v12"),
]


def elliptic_k_agm(m: float) -> float:
    a_g, b_g = 1.0, math.sqrt(1.0 - m)
    for _ in range(12):
        a_g, b_g = 0.5 * (a_g + b_g), math.sqrt(a_g * b_g)
    return 0.5 * math.pi / a_g


def exact_period_a3(a_val: float) -> float:
    m_mod = 2.0 * a_val / (0.5 + a_val)
    return (2.0 / math.sqrt(0.5 + a_val)) * elliptic_k_agm(m_mod)


def _pack_cheb_h(C: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """Pack {float32 b0, float32 b1, int16 q2, int16 q3, float16 h4, int8 aux0, int8 aux1} (16 B/entry).
    Even p stores {b5[p], b6[p]} (centered at p); odd p+1 stores {d2_b0[p+1], 0} (centered at p+1).
    All values and scales are pre-scaled by 2^32 so eval_cheb6_h returns uint32-scaled turn delta directly.
    """
    dt = np.dtype([
        ("b0", "<f4"), ("b1", "<f4"),
        ("q2", "<i2"), ("q3", "<i2"),
        ("h4", "<f2"), ("aux0", "<i1"), ("aux1", "<i1"),
    ])
    assert dt.itemsize == 16
    Cs = C * TWO32
    s2 = float(np.max(np.abs(Cs[2]))) / 32767.0
    s3 = float(np.max(np.abs(Cs[3]))) / 32767.0
    s5 = float(np.max(np.abs(Cs[5]))) / 127.0
    s6 = float(np.max(np.abs(Cs[6]))) / 127.0

    b0_ext = np.concatenate([[-Cs[0, 1]], Cs[0, :], [-Cs[0, W_HALF - 1]]])
    d2_b0 = 0.5 * (b0_ext[2:] - 2.0 * b0_ext[1:-1] + b0_ext[:-2])
    sd0 = float(np.max(np.abs(d2_b0))) / 127.0

    arr = np.empty(W_HALF, dtype=dt)
    arr["b0"] = Cs[0, :W_HALF].astype(np.float32)
    arr["b1"] = Cs[1, :W_HALF].astype(np.float32)
    arr["q2"] = np.clip(np.rint(Cs[2, :W_HALF] / s2), -32767, 32767).astype(np.int16)
    arr["q3"] = np.clip(np.rint(Cs[3, :W_HALF] / s3), -32767, 32767).astype(np.int16)
    arr["h4"] = (C[4, :W_HALF] * H4_SCALE).astype(np.float16)
    for p in range(0, W_HALF, 2):
        arr["aux0"][p]     = int(np.clip(np.rint(Cs[5, p] / s5), -127, 127))
        arr["aux1"][p]     = int(np.clip(np.rint(Cs[6, p] / s6), -127, 127))
        arr["aux0"][p + 1] = int(np.clip(np.rint(d2_b0[p + 1] / sd0), -127, 127))
        arr["aux1"][p + 1] = 0
    return np.ascontiguousarray(arr.view(np.int32).reshape(W_HALF, 4)), [s2, s3, s5, s6, sd0]


def build_pass_h_tables() -> dict:
    r_lo = math.sqrt(0.5 - A_MAX)
    r_hi = math.sqrt(0.5 - A_MIN)
    r_mid = 0.5 * (r_lo + r_hi)
    r_half = 0.5 * (r_hi - r_lo)

    Ks_fit = 64
    j = np.arange(Ks_fit, dtype=np.float64)
    r_nodes = r_mid + r_half * np.cos(math.pi * (j + 0.5) / Ks_fit)
    a_nodes = 0.5 - r_nodes ** 2
    z_nodes = (r_nodes - r_mid) / r_half

    ang_half = np.linspace(0.0, math.pi, W_HALF + 1, dtype=np.float64)
    th_full = np.linspace(0.0, math.tau, W_EFF + 1, dtype=np.float64)
    th_fft = np.linspace(0.0, math.tau, 4096, endpoint=False, dtype=np.float64)
    ks = np.arange(1, 257, dtype=np.float64)

    M_th = np.zeros((Ks_fit, W_HALF + 1), dtype=np.float64)
    M_psi = np.zeros((Ks_fit, W_HALF + 1), dtype=np.float64)
    om_nodes = np.zeros(Ks_fit, dtype=np.float64)

    for i, a in enumerate(a_nodes):
        P = exact_period_a3(a)
        om_nodes[i] = DT_TAU / P
        rhat = np.fft.rfft(math.tau / (P * 2.0 * np.sqrt(0.5 - a * np.cos(th_fft))) - 1.0)
        sc = (2.0 / 4096.0) * np.real(rhat[1:257]) / ks

        def eval_psi(t: np.ndarray) -> np.ndarray:
            return t + np.sum(np.sin(t[..., None] * ks[None, ...]) * sc[None, ...], axis=-1)

        def eval_dpsi(t: np.ndarray) -> np.ndarray:
            return math.tau / (P * 2.0 * np.sqrt(0.5 - a * np.cos(t)))

        pt_half = eval_psi(ang_half)
        pt_half[0] = 0.0
        pt_half[-1] = math.pi
        M_psi[i] = (pt_half - ang_half) / math.tau

        pt_full = eval_psi(th_full)
        pt_full[0] = 0.0
        pt_full[-1] = math.tau
        ti = np.interp(ang_half, pt_full, th_full)
        for _ in range(5):
            ti -= (eval_psi(ti) - ang_half) / eval_dpsi(ti)
        ti[0] = 0.0
        ti[-1] = math.pi
        M_th[i] = (ti - ang_half) / math.tau

    mult = a_nodes / r_nodes
    T = np.cos(np.outer(np.arange(7, dtype=np.float64), math.pi * (j + 0.5) / Ks_fit))
    C_th = (2.0 / Ks_fit) * (T @ (M_th / mult[:, None]))
    C_th[0] *= 0.5
    C_psi = (2.0 / Ks_fit) * (T @ (M_psi / mult[:, None]))
    C_psi[0] *= 0.5
    C_th[:, 0] = 0.0
    C_psi[:, 0] = 0.0

    tab_th, sc_th = _pack_cheb_h(C_th)
    tab_psi, sc_psi = _pack_cheb_h(C_psi)
    poly_om = (np.polyfit(z_nodes, om_nodes, 4) * TWO32).astype(np.float32)
    r_params = np.array([r_mid, 1.0 / r_half], dtype=np.float32)
    scales = np.array(sc_th + sc_psi, dtype=np.float32)

    sec_angles = np.array([math.tau * sec / N_VESSELS for sec in range(N_VESSELS)], dtype=np.float64)
    v_xring = (np.cos(sec_angles) * R_RING).astype(np.float32)
    v_yring = (np.sin(sec_angles) * R_RING).astype(np.float32)

    return {
        "tab_th": tab_th,
        "tab_psi": tab_psi,
        "poly_om": np.ascontiguousarray(poly_om),
        "r_params": np.ascontiguousarray(r_params),
        "scales": np.ascontiguousarray(scales),
        "v_xring": np.ascontiguousarray(v_xring),
        "v_yring": np.ascontiguousarray(v_yring),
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


def parse_ptxas_regs(ptxas_log: str) -> dict[str, int]:
    regs = {}
    cur = None
    for line in ptxas_log.splitlines():
        m = re.search(r"Compiling entry function '([^']+)'", line)
        if m:
            cur = m.group(1)
        m2 = re.search(r"Used (\d+) registers", line)
        if m2 and cur:
            regs[cur] = int(m2.group(1))
    return regs


def audit_sass(sass: str, ptxas_log: str) -> dict:
    regs_map = parse_ptxas_regs(ptxas_log)
    audit = {}
    for chunk in re.split(r"\n\s*Function : ", sass)[1:]:
        name = chunk.splitlines()[0].strip()
        if "particles_pass_h_rw1_kernel" not in name:
            continue
        lines = [l for l in chunk.splitlines() if re.match(r"^\s*/\*[0-9a-f]+\*/", l)]
        loop_insns = 0
        addr_to_idx = {}
        for i, l in enumerate(lines):
            m = re.search(r"/\*([0-9a-f]+)\*/", l)
            if m:
                addr_to_idx[int(m.group(1), 16)] = i
        for i, l in enumerate(lines):
            m = re.search(r"\bBRA(?:\.U)?\s+0x([0-9a-f]+)", l)
            if m:
                tgt = int(m.group(1), 16)
                if tgt in addr_to_idx and addr_to_idx[tgt] < i:
                    span = i - addr_to_idx[tgt] + 1
                    if span > loop_insns:
                        loop_insns = span

        stl = sum(1 for l in lines if " STL" in l)
        ldl = sum(1 for l in lines if " LDL" in l)
        calls = sum(1 for l in lines if " CALL" in l)
        mufu = sum(1 for l in lines if " MUFU." in l)
        mufu_rsq = sum(1 for l in lines if " MUFU.RSQ" in l)
        mufu_rcp = sum(1 for l in lines if " MUFU.RCP" in l)
        mufu_sc = sum(1 for l in lines if " MUFU.SIN" in l or " MUFU.COS" in l)
        lds = sum(1 for l in lines if " LDS." in l)
        i2f = sum(1 for l in lines if " I2F" in l)
        prmt = sum(1 for l in lines if " PRMT" in l)
        hadd2 = sum(1 for l in lines if " HADD2" in l or " HFMA2" in l)
        shfl = sum(1 for l in lines if " SHFL." in l)
        frnd = sum(1 for l in lines if " FRND" in l)
        fp32_alu = sum(1 for l in lines if any(op in l for op in (" FFMA ", " FMUL ", " FADD ")))
        regs = regs_map.get(name, -1)
        audit[name] = {
            "total_insns": len(lines), "loop_insns": loop_insns, "regs": regs,
            "stl": stl, "ldl": ldl, "calls": calls,
            "mufu": mufu, "mufu_rsq": mufu_rsq, "mufu_rcp": mufu_rcp, "mufu_sincos": mufu_sc,
            "lds": lds, "i2f": i2f, "prmt": prmt, "hadd2": hadd2,
            "shfl": shfl, "frnd": frnd, "fp32_alu": fp32_alu,
        }
        print(
            f"SASS AUDIT {name[:54]}: total={len(lines)} loop={loop_insns} regs={regs} "
            f"STL={stl} LDL={ldl} CALL={calls} MUFU={mufu}(RSQ={mufu_rsq},RCP={mufu_rcp},SC={mufu_sc}) "
            f"LDS={lds} I2F={i2f} PRMT={prmt} HADD2={hadd2} SHFL={shfl} FRND={frnd} FP32={fp32_alu}",
            flush=True,
        )
        assert stl == 0 and ldl == 0, f"Spills in {name}!"
        assert calls == 0, f"Unexpected CALL in {name}!"
        assert mufu_rcp == 0 and mufu_sc == 0, f"Expected 0 MUFU.RCP and 0 MUFU.SIN/COS in {name}!"
    return audit


def compile_pass_h(cu_path: Path) -> tuple[ctypes.CDLL, str, dict]:
    major, minor = torch.cuda.get_device_capability(0)
    arch = f"sm_{major}{minor}"
    so_path = WORK_DIR / "libparticles_pass_h.so"
    cmd = ["nvcc", "-O3", f"-arch={arch}", "-Xptxas", "-v", "-Xcompiler", "-fPIC", "-shared", str(cu_path), "-o", str(so_path)]
    print("Compiling:", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.stdout: print(res.stdout, flush=True)
    if res.stderr: print(res.stderr, flush=True)
    res.check_returncode()
    sass = subprocess.run(["cuobjdump", "-sass", str(so_path)], capture_output=True, text=True, check=True).stdout
    (WORK_DIR / "particles_pass_h.sass").write_text(sass, encoding="utf-8")
    sass_audit = audit_sass(sass, res.stderr)

    lib = ctypes.CDLL(str(so_path))
    fp = ctypes.POINTER(ctypes.c_float)
    lib.configure_pass_h_kernels.argtypes = []
    lib.configure_pass_h_kernels.restype = ctypes.c_int
    lib.query_pass_h_occupancy.argtypes = [ctypes.c_int]
    lib.query_pass_h_occupancy.restype = ctypes.c_int
    lib.upload_pass_h_constants.argtypes = [fp, fp, fp, fp, fp]
    lib.upload_pass_h_constants.restype = ctypes.c_int
    lib.launch_pass_h_rw1.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.launch_pass_h_rw1.restype = ctypes.c_int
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


def run_pass_h_bench(
    lib: ctypes.CDLL,
    tables: dict,
    cfg_id: int, Bp: int, Bl: int, Ks: int, use_vessel: bool,
    N_per_gpu: int,
    gpu_ids: list[int],
    meters: list[NVMLMeter],
    target_s: float = 62.0,
    min_updates_per_rep: int = 0,
) -> dict:
    Kp = 1 << Bp
    Kl = 1 << Bl
    half_da = 0.5 * (A_MAX - A_MIN) / float(Ks - 1)
    fp = ctypes.POINTER(ctypes.c_float)
    bufs = []
    for gid in gpu_ids:
        torch.cuda.set_device(gid)
        assert lib.configure_pass_h_kernels() == 0
        assert lib.upload_pass_h_constants(
            tables["poly_om"].ctypes.data_as(fp),
            tables["r_params"].ctypes.data_as(fp),
            tables["scales"].ctypes.data_as(fp),
            tables["v_xring"].ctypes.data_as(fp),
            tables["v_yring"].ctypes.data_as(fp),
        ) == 0
        gen = torch.Generator(device=f"cuda:{gid}")
        gen.manual_seed(20261130 + gid * 1000 + cfg_id * 53)
        pb_u = torch.randint(-2147483648, 2147483648, (N_per_gpu,), dtype=torch.int32, device=f"cuda:{gid}", generator=gen)
        lb_u = torch.randint(-2147483648, 2147483648, (N_per_gpu,), dtype=torch.int32, device=f"cuda:{gid}", generator=gen)
        kp0 = torch.randint(0, Kp, (N_per_gpu,), dtype=torch.int64, device=f"cuda:{gid}", generator=gen)
        kl0 = torch.randint(0, Kl, (N_per_gpu,), dtype=torch.int64, device=f"cuda:{gid}", generator=gen)
        sh0 = torch.randint(0, Ks, (N_per_gpu,), dtype=torch.int64, device=f"cuda:{gid}", generator=gen)
        v0 = torch.randint(0, N_VESSELS, (N_per_gpu,), dtype=torch.int64, device=f"cuda:{gid}", generator=gen)
        st_in = (kp0 | (kl0 << 20) | (sh0 << 40) | (v0 << 57)).contiguous()
        del kp0, kl0, sh0, v0

        t_th = torch.from_numpy(tables["tab_th"]).to(f"cuda:{gid}").contiguous()
        t_psi = torch.from_numpy(tables["tab_psi"]).to(f"cuda:{gid}").contiguous()
        ox = torch.empty(N_per_gpu, dtype=torch.float32, device=f"cuda:{gid}")
        oy = torch.empty(N_per_gpu, dtype=torch.float32, device=f"cuda:{gid}")
        oz = torch.empty(N_per_gpu, dtype=torch.float32, device=f"cuda:{gid}")
        st_out = torch.empty(N_per_gpu, dtype=torch.int64, device=f"cuda:{gid}")
        err = torch.zeros(1, dtype=torch.int64, device=f"cuda:{gid}")
        m_ang = torch.zeros(2, dtype=torch.int32, device=f"cuda:{gid}")
        m_sh = torch.zeros(1, dtype=torch.float32, device=f"cuda:{gid}")
        bufs.append((pb_u, lb_u, st_in, t_th, t_psi, ox, oy, oz, st_out, err, m_ang, m_sh))

    def launch_one(idx_local: int, count: int):
        gid = gpu_ids[idx_local]
        torch.cuda.set_device(gid)
        pb_u, lb_u, st_in, t_th, t_psi, ox, oy, oz, st_out, err, m_ang, m_sh = bufs[idx_local]
        rc = lib.launch_pass_h_rw1(
            cfg_id,
            pb_u.data_ptr(), lb_u.data_ptr(), st_in.data_ptr(),
            t_th.data_ptr(), t_psi.data_ptr(),
            ox.data_ptr(), oy.data_ptr(), oz.data_ptr(), st_out.data_ptr(),
            N_per_gpu, count,
            err.data_ptr(), m_ang.data_ptr(), m_sh.data_ptr(),
            0,
        )
        assert rc == 0, f"CUDA error {rc} on GPU {gid}"
        torch.cuda.synchronize(gid)

    cal = 1000
    while True:
        bufs[0][9].zero_()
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
        b[9].zero_()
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
        if (time.perf_counter() - t_start) >= target_s and (N_total * total_count_per_gpu) >= min_updates_per_rep:
            break

    t_end = time.perf_counter()
    e1s = [meters[gid].energy_mj() for gid in gpu_ids]

    total_errors = sum(int(b[9].item()) for b in bufs)
    max_ep_u = max(int(b[10][0].item()) & 0xFFFFFFFF for b in bufs)
    max_el_u = max(int(b[10][1].item()) & 0xFFFFFFFF for b in bufs)
    max_err_psi = float(max_ep_u) * (math.tau / TWO32)
    max_err_lam = float(max_el_u) * (math.tau / TWO32)
    max_err_sh = max(float(b[11][0].item()) for b in bufs)

    margin_psi = (math.pi / float(Kp)) / max(max_err_psi, 1e-12)
    margin_lam = (math.pi / float(Kl)) / max(max_err_lam, 1e-12)
    margin_sh = half_da / max(max_err_sh, 1e-12)

    dt = t_end - t_start
    gross_de_j = sum((e1 - e0) / 1000.0 for e0, e1 in zip(e0s, e1s))
    total_updates = N_total * total_count_per_gpu
    bits_per_particle = float(Bp + Bl) + math.log2(Ks) + (math.log2(N_VESSELS) if use_vessel else 0.0)
    total_bits_rw = total_updates * bits_per_particle
    clks = [meters[gid].sm_clock_mhz() for gid in gpu_ids]
    temps = [meters[gid].temp_c() for gid in gpu_ids]
    del bufs
    torch.cuda.empty_cache()

    return {
        "cfg_id": cfg_id,
        "Kp": Kp, "Kl": Kl, "Ks": Ks, "Kv": N_VESSELS if use_vessel else 1,
        "use_vessel": use_vessel,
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
    print(f"PASS H (v2): EFT MERIDIONAL ARITHMETIC + TRIMMED LOCAL-FRAME SASS — GPUs ({gpu_count}): {gpu_names}", flush=True)
    meters = [NVMLMeter(i) for i in range(gpu_count)]
    lib, ptxas_log, sass_audit = compile_pass_h(DATA_DIR / "particles_pass_h.cu")

    torch.cuda.set_device(0)
    assert lib.configure_pass_h_kernels() == 0
    all_cfgs = {cid: label for cid, _, _, _, _, label in LADDER_BP18_KS64K + LADDER_BP19_KS64K}
    occ = {label: lib.query_pass_h_occupancy(cid) for cid, label in all_cfgs.items()}
    print("OCCUPANCY (blocks/SM, 2 = 100%):", occ, flush=True)
    assert all(v == 2 for v in occ.values()), f"Expected 100% occupancy (2 blks/SM), got {occ}"

    tables = build_pass_h_tables()
    N_per_gpu = 60 * 32 * 512  # 983,040
    _ctx_hold = [torch.zeros(1024, dtype=torch.uint8, device=f"cuda:{i}") for i in range(gpu_count)]

    probes = {}
    print("\n--- Pre-run GPU margin probes on GPU 0 (K_psi in {2^18, 2^19, 2^20}) ---", flush=True)
    for cid, Bp, Bl, Ks, uv, label in MARGIN_PROBES:
        rp = run_pass_h_bench(lib, tables, cid, Bp, Bl, Ks, uv, N_per_gpu, [0], meters, target_s=2.5, min_updates_per_rep=0)
        probes[label] = {
            "Kp": 1 << Bp, "Kl": 1 << Bl, "Ks": Ks, "Kv": 12 if uv else 1,
            "bits_per_particle": rp["bits_per_particle"],
            "errors": rp["errors"],
            "max_err_psi_rad": rp["max_err_psi_rad"],
            "max_err_lam_rad": rp["max_err_lam_rad"],
            "max_err_shell_a": rp["max_err_shell_a"],
            "margin_psi": rp["margin_psi"],
            "margin_lam": rp["margin_lam"],
            "margin_shell": rp["margin_shell"],
            "updates_per_s": rp["updates_per_s"],
            "bits_rw_per_s": rp["bits_rw_per_s"],
        }
        print(
            f"  PROBE {label:34s} ({rp['bits_per_particle']:5.2f} b/p): err={rp['errors']} | "
            f"margins=({rp['margin_psi']:.2f}x, {rp['margin_lam']:.2f}x, {rp['margin_shell']:.2f}x) | "
            f"upd/s={rp['updates_per_s']:.3e} | b/s={rp['bits_rw_per_s']:.3e}",
            flush=True,
        )

    p19_64 = probes["probe_2p19_psi_2p20_lam_64k"]
    p19_64v = probes["probe_2p19_psi_2p20_lam_64k_v12"]
    bp19_ok = (
        p19_64["errors"] == 0 and p19_64v["errors"] == 0
        and min(p19_64["margin_psi"], p19_64["margin_lam"], p19_64["margin_shell"]) >= 8.2
        and min(p19_64v["margin_psi"], p19_64v["margin_lam"], p19_64v["margin_shell"]) >= 8.2
    )
    selected_ladder = list(LADDER_BP19_KS64K if bp19_ok else LADDER_BP18_KS64K)
    selected_bp = 19 if bp19_ok else 18
    print(f"\n-> Selected ladder (Bp={selected_bp}): {[x[5] for x in selected_ladder]}", flush=True)

    def suite_for(gids: list[int], tag: str):
        return [(f"passh_{label}_{tag}", cid, Bp, Bl, Ks, uv, gids) for cid, Bp, Bl, Ks, uv, label in selected_ladder]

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

        for name, cid, Bp, Bl, Ks, uv, gids in benchmarks:
            r = run_pass_h_bench(
                lib, tables, cid, Bp, Bl, Ks, uv,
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
                f"{r['bits_rw_per_J_net']:.3e} net b/J | margins=({r['margin_psi']:.2f}x,{r['margin_lam']:.2f}x,{r['margin_shell']:.2f}x) | "
                f"chk={r['total_particle_updates']:.2e} | err={r['errors']}",
                flush=True,
            )

        out = {
            "completed_repeats": rep + 1,
            "gpu_count": gpu_count,
            "gpu_names": gpu_names,
            "N_per_gpu": N_per_gpu,
            "selected_bp": selected_bp,
            "selected_ladder": [x[5] for x in selected_ladder],
            "occupancy": occ,
            "probes": probes,
            "sass_audit": sass_audit,
            "ptxas_log": ptxas_log,
            "idles": idles,
            "results": results,
        }
        (WORK_DIR / "bench_pass_h_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\nSAVED COMPLETE 3-REPEAT bench_pass_h_results.json!", flush=True)


if __name__ == "__main__":
    main()
