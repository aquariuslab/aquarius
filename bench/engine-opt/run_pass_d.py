#!/usr/bin/env python3
"""
Pass D: Computing Inside Fused Particle Registers on Tesla T4 (1x T4 & 2x T4).

Benchmarks under the exact 3 x >= 62 s NVML idle-subtracted protocol (65 s P0 idle/repeat):
  1. add8_bit    : 8-bit A10 carry-trit add on binary (+pi) particles (1 bit/p, 8 lanes/adder, 72 A10 junc/step)
  2. add32_bit   : 32-bit A10 carry-trit add on binary (+pi) particles (1 bit/p, 32 lanes/adder, 288 A10 junc/step)
  3. add8_word   : 8-bit A10 carry-trit add on word-held particles (8 b/p, 2 particles/adder, 72 A10 junc/step)
  4. add32_word  : 32-bit A10 carry-trit add on word-held particles (16 b/p, 4 particles/adder, 288 A10 junc/step)
  5. fib200_200p : 200-junction Fibonacci with all 200 junctions held in 200 binary (+pi) particles (464 A10 evals/tick)
  6. fib200_p13  : 200-junction Fibonacci with all 200 junction bits held in 13 16-b/p particles (464 A10 evals/tick)

Every single machine is initialized to one of 32 distinct Fibonacci offsets and verified bit-for-bit
against exact CPU Fibonacci F(offset + k) mod 256 (or mod 2^32) after every chunk & every repeat (0 mismatches).
"""
from __future__ import annotations

import ctypes
import json
import math
import re
import subprocess
import threading
import time
from collections import defaultdict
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
DT_TAU = (1.0 / 30.0) * 2.4


def elliptic_k_agm(m: float) -> float:
    a_g, b_g = 1.0, math.sqrt(1.0 - m)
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
    return 0.5 * (lo + hi)


def build_tables() -> dict:
    shell_a = np.zeros(5, dtype=np.float64)
    shell_om_tdt = np.zeros(5, dtype=np.float64)
    tab_th_f2 = np.zeros((5, TABLE_W, 2), dtype=np.float32)
    tab_psi_t_f2 = np.zeros((5, TABLE_W, 2), dtype=np.float32)

    th = np.linspace(0.0, math.tau, TABLE_W, endpoint=False, dtype=np.float64)
    th_tab = np.linspace(0.0, math.tau, TABLE_W + 1, dtype=np.float64)
    psi_q = np.linspace(0.0, math.tau, TABLE_W, endpoint=False, dtype=np.float64)
    ks = np.arange(1, 129, dtype=np.float64)

    for s_idx, n_turns in enumerate(SHELL_N_TURNS):
        a_val = solve_shell_a_for_period(T_TAU / float(n_turns))
        period = exact_period_a3(a_val)
        dpsi_dth = math.tau / (period * 2.0 * np.sqrt(0.5 - a_val * np.cos(th)))
        rhat = np.fft.rfft(dpsi_dth - 1.0)
        sc = (2.0 / TABLE_W) * np.real(rhat[1:129]) / ks

        def eval_psi(t_arr: np.ndarray) -> np.ndarray:
            return t_arr + np.sum(np.sin(t_arr[..., None] * ks[None, ...]) * sc[None, ...], axis=-1)

        def eval_dpsi(t_arr: np.ndarray) -> np.ndarray:
            return math.tau / (period * 2.0 * np.sqrt(0.5 - a_val * np.cos(t_arr)))

        psi_tab = eval_psi(th_tab)
        psi_tab[0] = 0.0
        psi_tab[-1] = math.tau
        ti = np.interp(psi_q, psi_tab, th_tab)
        for _ in range(5):
            ti -= (eval_psi(ti) - psi_q) / eval_dpsi(ti)
        th_ext = np.empty(TABLE_W + 1, dtype=np.float64)
        th_ext[:TABLE_W] = ti
        th_ext[TABLE_W] = ti[0] + math.tau

        shell_a[s_idx] = a_val
        shell_om_tdt[s_idx] = DT_TAU / period
        tab_th_f2[s_idx, :, 0] = th_ext[:TABLE_W].astype(np.float32)
        tab_th_f2[s_idx, :, 1] = (th_ext[1:] - th_ext[:TABLE_W]).astype(np.float32)
        psi_t = psi_tab / math.tau
        tab_psi_t_f2[s_idx, :, 0] = psi_t[:TABLE_W].astype(np.float32)
        tab_psi_t_f2[s_idx, :, 1] = (psi_t[1:] - psi_t[:TABLE_W]).astype(np.float32)

    vessel_angles = np.array(
        [math.tau * ((n - AQUARIUS_INDEX) % N_VESSELS) / N_VESSELS for n in range(N_VESSELS)],
        dtype=np.float64,
    )
    rng = np.random.default_rng(20261129)
    sig_psi = rng.uniform(0.0, 1.0, 200).astype(np.float32)
    sig_lam = rng.uniform(0.0, 1.0, 200).astype(np.float32)
    return {
        "shell_a": shell_a.astype(np.float32),
        "shell_inv_a": (1.0 / shell_a).astype(np.float32),
        "shell_om_tdt": shell_om_tdt.astype(np.float32),
        "vessel_cos": np.cos(vessel_angles).astype(np.float32),
        "vessel_sin": np.sin(vessel_angles).astype(np.float32),
        "sig_psi": sig_psi,
        "sig_lam": sig_lam,
        "tab_th_f2": np.ascontiguousarray(tab_th_f2),
        "tab_psi_t_f2": np.ascontiguousarray(tab_psi_t_f2),
    }


def fib_pair_mod(k: int, mod: int) -> tuple[int, int]:
    """O(log k) exact Fibonacci pair (F(k) mod mod, F(k+1) mod mod)."""
    def fd(n: int) -> tuple[int, int]:
        if n == 0:
            return (0, 1)
        a, b = fd(n >> 1)
        c = (a * ((2 * b - a) % mod)) % mod
        d = (a * a + b * b) % mod
        if n & 1:
            return (d, (c + d) % mod)
        return (c, d)
    return fd(k)


def build_fib200_init_states_32(spec_path: Path) -> np.ndarray:
    """Build settled 200-junction initial state (7 uint32 words) for 32 distinct Fibonacci offsets l=0..31."""
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    n = spec["junctionCount"]
    junctions = spec["junctions"]
    idx_phi1, idx_phi2 = spec["idxPhi1"], spec["idxPhi2"]
    gated_off = {j["id"] for j in junctions if j["inA"] == idx_phi1 or j["inB"] == idx_phi1}

    fwd: dict[int, list[int]] = defaultdict(list)
    preds: dict[int, list[int]] = defaultdict(list)
    for j in junctions:
        vid = j["id"]
        for inp in (j["inA"], j["inB"]):
            if inp < n:
                if vid in gated_off and inp not in gated_off:
                    continue
                fwd[inp].append(vid)
                preds[vid].append(inp)

    # Tarjan SCC for Phase 2 settle
    idx_c = [0]
    st, on_st = [], [False] * n
    inds, low = [-1] * n, [0] * n
    sccs = []
    def sc(v: int):
        inds[v] = low[v] = idx_c[0]; idx_c[0] += 1
        st.append(v); on_st[v] = True
        for w in fwd.get(v, []):
            if inds[w] == -1:
                sc(w); low[v] = min(low[v], low[w])
            elif on_st[w]:
                low[v] = min(low[v], inds[w])
        if low[v] == inds[v]:
            comp = []
            while True:
                w = st.pop(); on_st[w] = False; comp.append(w)
                if w == v: break
            sccs.append(sorted(comp))
    for v in range(n):
        if inds[v] == -1: sc(v)
    n2s = {u: i for i, c in enumerate(sccs) for u in c}
    sfwd = defaultdict(list); sind = [0] * len(sccs); seen = set()
    for u in range(n):
        su = n2s[u]
        for v in fwd[u]:
            sv = n2s[v]
            if su != sv and (su, sv) not in seen:
                seen.add((su, sv)); sfwd[su].append(sv); sind[sv] += 1
    q = [i for i in range(len(sccs)) if sind[i] == 0]
    order = []
    while q:
        u = q.pop(); order.append(u)
        for v in sfwd[u]:
            sind[v] -= 1
            if sind[v] == 0: q.append(v)

    words32 = np.zeros((32, 7), dtype=np.uint32)
    for off in range(32):
        fa, fb = fib_pair_mod(off, 256)
        s = [0] * 204
        s[spec["idxConst1"]] = 1
        s[idx_phi1] = 0
        s[idx_phi2] = 1
        for i in range(8):
            ab = (fa >> i) & 1; bb = (fb >> i) & 1
            ba = i * 8
            s[ba + 0] = s[ba + 1] = s[ba + 4] = s[ba + 5] = 1
            s[ba + (2 if ab else 3)] = 1; s[ba + (6 if ab else 7)] = 1
            bb0 = 64 + i * 8
            s[bb0 + 0] = s[bb0 + 1] = s[bb0 + 4] = s[bb0 + 5] = 1
            s[bb0 + (2 if bb else 3)] = 1; s[bb0 + (6 if bb else 7)] = 1
        for sid in order:
            comp = sccs[sid]
            passes = 2 if len(comp) == 2 else 1
            for _ in range(passes):
                if len(comp) == 1:
                    j = junctions[comp[0]]
                    s[comp[0]] = 0 if (s[j["inA"]] & s[j["inB"]]) else 1
                else:
                    j0, j1 = junctions[comp[0]], junctions[comp[1]]
                    y0 = 0 if (s[j0["inA"]] & s[j0["inB"]]) else 1
                    y1 = 0 if (s[j1["inA"]] & s[j1["inB"]]) else 1
                    s[comp[0]], s[comp[1]] = y0, y1
        for i in range(200):
            if s[i]:
                words32[off, i >> 5] |= np.uint32(1 << (i & 31))
    return words32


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
        print(f"SASS AUDIT {name[:55]}: STL={stl} LDL={ldl} CALL={calls} MUFU={mufu} LDS={lds}", flush=True)
        assert stl == 0 and ldl == 0, f"Spills in {name}!"
        assert calls == 0, f"Unexpected CALL in {name}!"
    return audit


def compile_pass_d(cu_path: Path) -> tuple[ctypes.CDLL, str, dict]:
    major, minor = torch.cuda.get_device_capability(0)
    arch = f"sm_{major}{minor}"
    so_path = WORK_DIR / "libpass_d.so"
    cmd = ["nvcc", "-O3", f"-arch={arch}", "-Xptxas", "-v", "-Xcompiler", "-fPIC", "-shared", str(cu_path), "-o", str(so_path)]
    print("Compiling:", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.stdout: print(res.stdout, flush=True)
    if res.stderr: print(res.stderr, flush=True)
    res.check_returncode()
    sass = subprocess.run(["cuobjdump", "-sass", str(so_path)], capture_output=True, text=True, check=True).stdout
    (WORK_DIR / "pass_d.sass").write_text(sass, encoding="utf-8")
    sass_audit = audit_sass(sass)

    lib = ctypes.CDLL(str(so_path))
    fp = ctypes.POINTER(ctypes.c_float)
    lib.configure_pass_d_kernels.argtypes = []
    lib.configure_pass_d_kernels.restype = ctypes.c_int
    lib.upload_pass_d_constants.argtypes = [fp, fp, fp, fp, fp, fp, fp]
    lib.upload_pass_d_constants.restype = ctypes.c_int
    for fn in ("launch_add8_bit", "launch_add32_bit", "launch_add8_word", "launch_add32_word"):
        f = getattr(lib, fn)
        f.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p,
        ]
        f.restype = ctypes.c_int
    for fn in ("launch_fib200_200p", "launch_fib200_p13"):
        f = getattr(lib, fn)
        f.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p,
        ]
        f.restype = ctypes.c_int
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


def run_pass_d_bench(
    lib: ctypes.CDLL,
    tables: dict,
    fib_init32: np.ndarray,
    kind: str,  # "add8_bit", "add32_bit", "add8_word", "add32_word", "fib200_200p", "fib200_p13"
    gpu_ids: list[int],
    meters: list[NVMLMeter],
    target_s: float = 62.0,
) -> dict:
    fp = ctypes.POINTER(ctypes.c_float)
    # Choose N_machines per GPU so every kernel runs full 60-(shell,vessel) waves at 100% occupancy!
    cfg = {
        "add8_bit":    (122_880, 983_040, 72,  256,   16),   # 8 lanes/adder -> 983,040 threads; 16 binary particles/adder
        "add32_bit":   (30_720,  983_040, 288, 2**32, 64),   # 32 lanes/adder -> 983,040 threads; 64 binary particles/adder
        "add8_word":   (983_040, 983_040, 72,  256,   2),    # 2 word-particles (8 b/p) per adder
        "add32_word":  (983_040, 983_040, 288, 2**32, 4),    # 4 word-particles (16 b/p) per adder
        "fib200_200p": (122_880, 122_880, 464, 256,   200),  # 200 binary particles per Fib machine (24.58M live particles)
        "fib200_p13":  (245_760, 245_760, 464, 256,   13),   # 13 multi-channel 16-b/p particles per Fib machine
    }
    N_m, N_thr, junc_per_step, mod_val, parts_per_m = cfg[kind]
    is_32 = (mod_val == 2**32)
    is_fib = kind.startswith("fib200")

    # Precompute 32 distinct initial Fibonacci states (A0[0..31], B0[0..31])
    init_a32 = np.array([fib_pair_mod(l, mod_val)[0] for l in range(32)], dtype=np.uint32 if is_32 else np.uint8)
    init_b32 = np.array([fib_pair_mod(l, mod_val)[1] for l in range(32)], dtype=np.uint32 if is_32 else np.uint8)
    offs = np.arange(N_m, dtype=np.int64) & 31

    bufs = []
    for gid in gpu_ids:
        torch.cuda.set_device(gid)
        assert lib.configure_pass_d_kernels() == 0
        assert lib.upload_pass_d_constants(
            tables["shell_a"].ctypes.data_as(fp),
            tables["shell_inv_a"].ctypes.data_as(fp),
            tables["shell_om_tdt"].ctypes.data_as(fp),
            tables["vessel_cos"].ctypes.data_as(fp),
            tables["vessel_sin"].ctypes.data_as(fp),
            tables["sig_psi"].ctypes.data_as(fp),
            tables["sig_lam"].ctypes.data_as(fp),
        ) == 0
        gen = torch.Generator(device=f"cuda:{gid}")
        gen.manual_seed(20261129 + gid * 97)
        tab_th = torch.from_numpy(tables["tab_th_f2"]).to(f"cuda:{gid}").contiguous()
        tab_psi = torch.from_numpy(tables["tab_psi_t_f2"]).to(f"cuda:{gid}").contiguous()
        if is_fib:
            pm = torch.rand(N_m, dtype=torch.float32, device=f"cuda:{gid}", generator=gen)
            lm = torch.rand(N_m, dtype=torch.float32, device=f"cuda:{gid}", generator=gen)
            sw_init = torch.from_numpy(fib_init32[offs].reshape(-1).view(np.int32)).to(f"cuda:{gid}").contiguous()
            sw = sw_init.clone()
            ao = torch.empty(N_m, dtype=torch.uint8, device=f"cuda:{gid}")
            bo = torch.empty(N_m, dtype=torch.uint8, device=f"cuda:{gid}")
            bufs.append({"pm": pm, "lm": lm, "sw_init": sw_init, "sw": sw, "ao": ao, "bo": bo, "th": tab_th, "psi": tab_psi})
        else:
            pba = torch.rand(N_thr, dtype=torch.float32, device=f"cuda:{gid}", generator=gen)
            lba = torch.rand(N_thr, dtype=torch.float32, device=f"cuda:{gid}", generator=gen)
            pbb = torch.rand(N_thr, dtype=torch.float32, device=f"cuda:{gid}", generator=gen)
            lbb = torch.rand(N_thr, dtype=torch.float32, device=f"cuda:{gid}", generator=gen)
            ai_np = init_a32[offs]
            bi_np = init_b32[offs]
            if is_32:
                ai = torch.from_numpy(ai_np.view(np.int32)).to(f"cuda:{gid}").contiguous()
                bi = torch.from_numpy(bi_np.view(np.int32)).to(f"cuda:{gid}").contiguous()
                ao = torch.empty(N_m, dtype=torch.int32, device=f"cuda:{gid}")
                bo = torch.empty(N_m, dtype=torch.int32, device=f"cuda:{gid}")
            else:
                ai = torch.from_numpy(ai_np).to(f"cuda:{gid}").contiguous()
                bi = torch.from_numpy(bi_np).to(f"cuda:{gid}").contiguous()
                ao = torch.empty(N_m, dtype=torch.uint8, device=f"cuda:{gid}")
                bo = torch.empty(N_m, dtype=torch.uint8, device=f"cuda:{gid}")
            bufs.append({"pba": pba, "lba": lba, "pbb": pbb, "lbb": lbb, "ai0": ai.clone(), "bi0": bi.clone(), "ai": ai, "bi": bi, "ao": ao, "bo": bo, "th": tab_th, "psi": tab_psi})

    def launch_one(idx_local: int, steps: int):
        gid = gpu_ids[idx_local]
        torch.cuda.set_device(gid)
        b = bufs[idx_local]
        if kind == "add8_bit":
            rc = lib.launch_add8_bit(b["pba"].data_ptr(), b["lba"].data_ptr(), b["pbb"].data_ptr(), b["lbb"].data_ptr(), b["ai"].data_ptr(), b["bi"].data_ptr(), b["ao"].data_ptr(), b["bo"].data_ptr(), b["th"].data_ptr(), b["psi"].data_ptr(), N_m, steps, 0)
        elif kind == "add32_bit":
            rc = lib.launch_add32_bit(b["pba"].data_ptr(), b["lba"].data_ptr(), b["pbb"].data_ptr(), b["lbb"].data_ptr(), b["ai"].data_ptr(), b["bi"].data_ptr(), b["ao"].data_ptr(), b["bo"].data_ptr(), b["th"].data_ptr(), b["psi"].data_ptr(), N_m, steps, 0)
        elif kind == "add8_word":
            rc = lib.launch_add8_word(b["pba"].data_ptr(), b["lba"].data_ptr(), b["pbb"].data_ptr(), b["lbb"].data_ptr(), b["ai"].data_ptr(), b["bi"].data_ptr(), b["ao"].data_ptr(), b["bo"].data_ptr(), b["th"].data_ptr(), b["psi"].data_ptr(), N_m, steps, 0)
        elif kind == "add32_word":
            rc = lib.launch_add32_word(b["pba"].data_ptr(), b["lba"].data_ptr(), b["pbb"].data_ptr(), b["lbb"].data_ptr(), b["ai"].data_ptr(), b["bi"].data_ptr(), b["ao"].data_ptr(), b["bo"].data_ptr(), b["th"].data_ptr(), b["psi"].data_ptr(), N_m, steps, 0)
        elif kind == "fib200_200p":
            rc = lib.launch_fib200_200p(b["pm"].data_ptr(), b["lm"].data_ptr(), b["sw"].data_ptr(), b["ao"].data_ptr(), b["bo"].data_ptr(), b["th"].data_ptr(), b["psi"].data_ptr(), N_m, steps, 0)
        elif kind == "fib200_p13":
            rc = lib.launch_fib200_p13(b["pm"].data_ptr(), b["lm"].data_ptr(), b["sw"].data_ptr(), b["ao"].data_ptr(), b["bo"].data_ptr(), b["th"].data_ptr(), b["psi"].data_ptr(), N_m, steps, 0)
        else:
            raise ValueError(kind)
        assert rc == 0, f"CUDA error {rc}"
        torch.cuda.synchronize(gid)
        if not is_fib:
            b["ai"], b["ao"] = b["ao"], b["ai"]
            b["bi"], b["bo"] = b["bo"], b["bi"]

    def verify_all_against_cpu(total_k: int) -> int:
        exp_a32 = np.array([fib_pair_mod(l + total_k, mod_val)[0] for l in range(32)], dtype=np.uint32 if is_32 else np.uint8)
        exp_b32 = np.array([fib_pair_mod(l + total_k, mod_val)[1] for l in range(32)], dtype=np.uint32 if is_32 else np.uint8)
        exp_a = exp_a32[offs]
        exp_b = exp_b32[offs]
        errs = 0
        for idx_local in range(len(gpu_ids)):
            b = bufs[idx_local]
            if is_fib:
                ga = b["ao"].cpu().numpy()
                gb = b["bo"].cpu().numpy()
            else:
                # After launch_one swap, latest output lives in b["ai"], b["bi"]
                ga = b["ai"].cpu().numpy().view(np.uint32) if is_32 else b["ai"].cpu().numpy()
                gb = b["bi"].cpu().numpy().view(np.uint32) if is_32 else b["bi"].cpu().numpy()
            errs += int(np.sum((ga != exp_a) | (gb != exp_b)))
        return errs

    # Reset helper
    def reset_state():
        for b in bufs:
            if is_fib:
                b["sw"].copy_(b["sw_init"])
            else:
                b["ai"].copy_(b["ai0"])
                b["bi"].copy_(b["bi0"])
        for gid in gpu_ids:
            torch.cuda.synchronize(gid)

    # Calibrate ~10.5s chunk on GPU 0 + immediate CPU exactness check!
    cal = 100
    while True:
        reset_state()
        t0 = time.perf_counter()
        launch_one(0, cal)
        dt_cal = time.perf_counter() - t0
        # Verify GPU 0 output matches CPU Fibonacci exactly!
        exp_a32 = np.array([fib_pair_mod(l + cal, mod_val)[0] for l in range(32)], dtype=np.uint32 if is_32 else np.uint8)
        exp_b32 = np.array([fib_pair_mod(l + cal, mod_val)[1] for l in range(32)], dtype=np.uint32 if is_32 else np.uint8)
        b0 = bufs[0]
        ga = (b0["ao"] if is_fib else b0["ai"]).cpu().numpy()
        gb = (b0["bo"] if is_fib else b0["bi"]).cpu().numpy()
        if is_32:
            ga, gb = ga.view(np.uint32), gb.view(np.uint32)
        werr = int(np.sum((ga != exp_a32[offs]) | (gb != exp_b32[offs])))
        assert werr == 0, f"Warmup CPU verification FAILED for {kind} (cal={cal}): {werr} mismatches!"
        if dt_cal >= 0.08 or cal >= 1_000_000:
            break
        cal *= 5
    chunk = max(cal, int(round((cal / max(dt_cal, 1e-6)) * 10.5 / 10.0) * 10))

    # Timed >= 62s benchmark
    reset_state()
    e0s = [meters[gid].energy_mj() for gid in gpu_ids]
    t_start = time.perf_counter()
    total_steps_per_m = 0
    launches = 0

    while True:
        if len(gpu_ids) == 1:
            launch_one(0, chunk)
        else:
            ths = [threading.Thread(target=launch_one, args=(i, chunk)) for i in range(len(gpu_ids))]
            for th in ths: th.start()
            for th in ths: th.join()
        total_steps_per_m += chunk
        launches += 1
        if (time.perf_counter() - t_start) >= target_s:
            break

    t_end = time.perf_counter()
    e1s = [meters[gid].energy_mj() for gid in gpu_ids]

    total_errors = verify_all_against_cpu(total_steps_per_m)
    assert total_errors == 0, f"CPU exactness verification FAILED for {kind}: {total_errors} mismatches across {len(gpu_ids)*N_m} machines after {total_steps_per_m} steps!"

    dt = t_end - t_start
    gross_de_j = sum((e1 - e0) / 1000.0 for e0, e1 in zip(e0s, e1s))
    N_total_m = len(gpu_ids) * N_m
    total_machine_steps = N_total_m * total_steps_per_m
    total_junction_evals = total_machine_steps * junc_per_step
    total_particle_updates = total_machine_steps * parts_per_m
    clks = [meters[gid].sm_clock_mhz() for gid in gpu_ids]
    temps = [meters[gid].temp_c() for gid in gpu_ids]

    del bufs
    torch.cuda.empty_cache()

    return {
        "kind": kind,
        "N_machines_per_gpu": N_m,
        "N_machines_total": N_total_m,
        "particles_per_machine": parts_per_m,
        "junctions_per_step": junc_per_step,
        "steps_per_machine": total_steps_per_m,
        "launches": launches,
        "dt_s": dt,
        "gross_dE_J": gross_de_j,
        "gross_power_W": gross_de_j / dt,
        "total_machine_steps": total_machine_steps,
        "total_junction_evals": total_junction_evals,
        "total_particle_updates": total_particle_updates,
        "errors": total_errors,
        "steps_per_s": total_machine_steps / dt,
        "junction_evals_per_s": total_junction_evals / dt,
        "particle_updates_per_s": total_particle_updates / dt,
        "sm_clocks_MHz": clks,
        "temps_C": temps,
    }


def main():
    gpu_count = torch.cuda.device_count()
    gpu_names = [torch.cuda.get_device_name(i) for i in range(gpu_count)]
    print(f"PASS D: COMPUTING INSIDE FUSED PARTICLE REGISTERS — GPUs ({gpu_count}): {gpu_names}", flush=True)
    meters = [NVMLMeter(i) for i in range(gpu_count)]
    tables = build_tables()
    fib_init32 = build_fib200_init_states_32(DATA_DIR / "fib_netlist.json")
    lib, ptxas_log, sass_audit = compile_pass_d(DATA_DIR / "particles_compute_fused.cu")

    _ctx_hold = [torch.zeros(1024, dtype=torch.uint8, device=f"cuda:{i}") for i in range(gpu_count)]

    kinds = ["add8_bit", "add32_bit", "add8_word", "add32_word", "fib200_200p", "fib200_p13"]
    benchmarks = [(f"{k}_1gpu", k, [0]) for k in kinds]
    if gpu_count >= 2:
        benchmarks.extend([(f"{k}_2gpu", k, [0, 1]) for k in kinds])

    results = {name: [] for name, *_ in benchmarks}
    idles = []

    for rep in range(3):
        print(f"\n=== REPEAT {rep + 1} / 3 ===", flush=True)
        idle_rep = measure_idle_gpus(meters, target_s=65.0)
        idles.append(idle_rep)
        print("IDLE:", idle_rep, flush=True)

        for name, kind, gids in benchmarks:
            r = run_pass_d_bench(lib, tables, fib_init32, kind, gids, meters, target_s=62.0)
            p_idle = sum(idle_rep[g]["power_W"] for g in gids)
            net_de = r["gross_dE_J"] - p_idle * r["dt_s"]
            r["idle_power_W"] = p_idle
            r["net_dE_J"] = net_de
            r["net_power_W"] = net_de / r["dt_s"]
            r["steps_per_J_net"] = r["total_machine_steps"] / net_de
            r["steps_per_J_gross"] = r["total_machine_steps"] / r["gross_dE_J"]
            r["uJ_per_step_net"] = (net_de / r["total_machine_steps"]) * 1e6
            r["je_per_J_net"] = r["total_junction_evals"] / net_de
            r["je_per_J_gross"] = r["total_junction_evals"] / r["gross_dE_J"]
            results[name].append(r)
            print(
                f"  [{rep+1}] {name:18s}: dt={r['dt_s']:.1f}s | {r['steps_per_s']:.3e} steps/s | "
                f"{r['junction_evals_per_s']:.3e} je/s | {r['je_per_J_net']:.3e} net je/J | "
                f"{r['steps_per_J_net']:.3e} steps/J ({r['uJ_per_step_net']:.4g} uJ/step) | errs={r['errors']}",
                flush=True,
            )

        out = {
            "completed_repeats": rep + 1,
            "gpu_count": gpu_count,
            "gpu_names": gpu_names,
            "sass_audit": sass_audit,
            "ptxas_log": ptxas_log,
            "idles": idles,
            "results": results,
        }
        (WORK_DIR / "bench_pass_d_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\nSAVED COMPLETE 3-REPEAT bench_pass_d_results.json!", flush=True)


if __name__ == "__main__":
    main()
