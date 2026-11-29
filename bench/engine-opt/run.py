#!/usr/bin/env python3
"""
Full 3 x >=60s NVML Hardware Energy & Throughput Benchmark for the Aquarius Engine Ceiling:
  1. 200-junction Aquarius Fibonacci machine (M = 1,048,576 diverse-offset machines per GPU):
     - Strict 464 (32-wide & 64-wide): literal 1 lop3.b32 0x3f per junction eval (464/tick)
     - Compiled O3 (32-wide & 64-wide): straight-line netlist compiled with nvcc -O3
     - LUT-3 Mapped (32-wide, 64-wide, 128-wide): automated k=3 LUT-3 tech-mapped netlist
     - Bit-Sliced Native Baselines (32-wide, 64-wide, 128-wide): direct 8-bit bitwise ripple
       adder compiled with identical nvcc flags, same M, same protocol, same exactness check
  2. 180,737-junction AQ-8R general-purpose computer:
     - Full GPU 1,000-program x 24-cycle differential test (every reg, PC, stack, flag, 240B RAM)
     - Sustained >=60s x 3 repeats in Strict 1-op/junction and Compiled LOP3 modes
  3. Runs both Single-GPU (1x T4 or 1x P100) AND Dual-GPU (2x T4 on T4x2).

Protocol matches ../REPORT.md:
  - NVML hardware board energy counter (nvmlDeviceGetTotalEnergyConsumption, mJ)
  - P0 CUDA-context idle baseline >= 65 s per repeat (3 repeats)
  - Every active benchmark >= 60 s per repeat (3 repeats), idle-subtracted.
"""
from __future__ import annotations

import ctypes
import gzip
import json
import os
import struct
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

    def power_w(self) -> float:
        v = ctypes.c_uint(0)
        return float(v.value) / 1000.0 if self.lib.nvmlDeviceGetPowerUsage(self.handle, ctypes.byref(v)) == 0 else float("nan")

    def sm_clock_mhz(self) -> int:
        v = ctypes.c_uint(0)
        return int(v.value) if self.lib.nvmlDeviceGetClockInfo(self.handle, 1, ctypes.byref(v)) == 0 else -1

    def temp_c(self) -> int:
        v = ctypes.c_uint(0)
        return int(v.value) if self.lib.nvmlDeviceGetTemperature(self.handle, 0, ctypes.byref(v)) == 0 else -1


def parse_sass_counts(so_path: Path, out_sass: Path) -> dict:
    sass_res = subprocess.run(["cuobjdump", "-sass", str(so_path)], capture_output=True, text=True, check=True)
    out_sass.write_text(sass_res.stdout, encoding="utf-8")
    counts = {}
    cur = None
    for line in sass_res.stdout.splitlines():
        if "Function :" in line:
            cur = line.split("Function :")[1].strip()
            counts[cur] = {"LOP3": 0, "BFE": 0, "STL": 0, "LDL": 0, "total_insns": 0}
        elif cur is not None and "/*" in line and "*/" in line:
            counts[cur]["total_insns"] += 1
            for tok in ("LOP3", "BFE", "STL", "LDL"):
                if tok in line:
                    counts[cur][tok] += 1
    return counts


def compile_so(cu_path: Path, name: str) -> tuple[ctypes.CDLL, str, dict]:
    major, minor = torch.cuda.get_device_capability(0)
    arch = f"sm_{major}{minor}"
    so_path = WORK_DIR / f"lib{name}.so"
    cmd = ["nvcc", "-O3", f"-arch={arch}", "-Xptxas", "-v", "-Xcompiler", "-fPIC", "-shared", str(cu_path), "-o", str(so_path)]
    print("Compiling:", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    print(res.stderr, flush=True)
    sass = parse_sass_counts(so_path, WORK_DIR / f"{name}.sass")
    return ctypes.CDLL(str(so_path)), res.stderr, sass


def build_fib_table():
    a, b = 0, 1
    t = [0]
    for _ in range(384):
        t.append(b)
        a, b = b, (a + b) & 0xFF
    return t


FIB_MOD256 = build_fib_table()


def create_fib_state_cpu(spec: dict, init_a: int, init_b: int) -> list[int]:
    out = [0] * spec["totalSignals"]
    out[spec["idxConst0"]] = 0
    out[spec["idxConst1"]] = 1
    out[spec["idxPhi1"]] = 0
    out[spec["idxPhi2"]] = 1
    for i in range(8):
        ab = (init_a >> i) & 1
        bb = (init_b >> i) & 1
        ba = i * 8
        out[ba:ba + 8] = [1, 1, ab, 1 - ab, 1, 1, ab, 1 - ab]
        bb0 = 64 + i * 8
        out[bb0:bb0 + 8] = [1, 1, bb, 1 - bb, 1, 1, bb, 1 - bb]
    juncs = spec["junctions"]
    for _ in range(28):
        nxt = out[:]
        for j in juncs:
            nxt[j["id"]] = 1 if ((out[j["inA"]] + out[j["inB"]]) / 3.0) < 0.5 else 0
        out = nxt
    return out


def make_fib_word_init(spec: dict) -> np.ndarray:
    word_init = np.zeros(spec["totalSignals"], dtype=np.uint32)
    for lane in range(32):
        st = create_fib_state_cpu(spec, FIB_MOD256[lane % 384], FIB_MOD256[(lane + 1) % 384])
        bit = np.uint32(1 << lane)
        for s_idx, val in enumerate(st):
            if val:
                word_init[s_idx] |= bit
    return word_init


def bind_fib_lib(lib: ctypes.CDLL) -> None:
    for fn in (
        "launch_fib_bs32_strict_464",
        "launch_fib_bs64_strict_464",
        "launch_fib_bs32_active",
        "launch_fib_bs64_active",
        "launch_fib_bs32_compiled",
        "launch_fib_bs64_compiled",
        "launch_fib_bs32_lut3",
        "launch_fib_bs64_lut3",
        "launch_fib_bs128_lut3",
        "launch_fib_native_bs32",
        "launch_fib_native_bs64",
        "launch_fib_native_bs128",
    ):
        f = getattr(lib, fn)
        f.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        f.restype = ctypes.c_int
    lib.launch_unpack_regs_bs32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    lib.launch_unpack_regs_bs32.restype = ctypes.c_int
    lib.launch_verify_a10_bs32.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.launch_verify_a10_bs32.restype = ctypes.c_int


def bind_aq8r_lib(lib: ctypes.CDLL) -> None:
    lib.upload_aq8r_shared_rom.argtypes = [ctypes.c_void_p]
    lib.upload_aq8r_shared_rom.restype = ctypes.c_int
    for fn in ("launch_aq8r_diff_strict", "launch_aq8r_diff_compiled"):
        f = getattr(lib, fn)
        f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        f.restype = ctypes.c_int
    for fn in ("launch_aq8r_bench_strict", "launch_aq8r_bench_compiled", "launch_aq8r_bench64_strict", "launch_aq8r_bench64_compiled"):
        f = getattr(lib, fn)
        f.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        f.restype = ctypes.c_int
    lib.aq8r_group_state_bytes.argtypes = []
    lib.aq8r_group_state_bytes.restype = ctypes.c_int
    lib.aq8r_trace_rec_bytes.argtypes = []
    lib.aq8r_trace_rec_bytes.restype = ctypes.c_int


def build_aq8r_init_group_bytes(net: dict, grp_bytes: int, rx_bytes: np.ndarray | None = None) -> bytes:
    total_sigs = net["totalSignals"]
    buf = bytearray(grp_bytes)
    sig = np.zeros(total_sigs, dtype=np.uint32)
    sig[0] = 0
    sig[1] = 0xFFFFFFFF
    for l in net["latches"]:
        sig[l["sm"]] = 0xFFFFFFFF
        sig[l["rm"]] = 0xFFFFFFFF
        sig[l["qm"]] = 0
        sig[l["qmb"]] = 0xFFFFFFFF
        sig[l["ss"]] = 0xFFFFFFFF
        sig[l["rs"]] = 0xFFFFFFFF
        sig[l["q"]] = 0
        sig[l["qb"]] = 0xFFFFFFFF
    sig_bytes = sig.tobytes()
    buf[0:len(sig_bytes)] = sig_bytes
    if rx_bytes is not None:
        rx_off = (total_sigs + 1920) * 4
        n_lanes = rx_bytes.shape[0]
        for lane in range(n_lanes):
            buf[rx_off + lane * 8: rx_off + lane * 8 + 8] = bytes(rx_bytes[lane])
        tail_off = rx_off + 256 + 32
        for lane in range(n_lanes):
            buf[tail_off + lane] = 8
    return bytes(buf)


def pack_shared_rom(words: list[int]) -> np.ndarray:
    packed = np.zeros((16, 64), dtype=np.uint32)
    for addr, w in enumerate(words[:2048]):
        wi = addr >> 5
        bi = addr & 31
        for b in range(16):
            if (w >> b) & 1:
                packed[b, wi] |= np.uint32(1 << bi)
    return packed


def measure_idle_gpus(meters: list[NVMLMeter], target_s: float = 65.0) -> list[dict]:
    for m in meters:
        torch.cuda.synchronize(m.gpu_index)
    time.sleep(5.0)
    t_starts = [m.temp_c() for m in meters]
    e0s = [m.energy_mj() for m in meters]
    t0 = time.perf_counter()
    samples = [[] for _ in meters]
    while True:
        rem = target_s - (time.perf_counter() - t0)
        if rem <= 0.0:
            break
        for idx, m in enumerate(meters):
            samples[idx].append(m.power_w())
        time.sleep(min(1.0, rem))
    t1 = time.perf_counter()
    e1s = [m.energy_mj() for m in meters]
    dt = t1 - t0
    res = []
    for idx, m in enumerate(meters):
        de_j = (e1s[idx] - e0s[idx]) / 1000.0
        res.append({
            "gpu": m.gpu_index,
            "dt_s": dt,
            "dE_J": de_j,
            "power_W": de_j / dt,
            "temp_start_C": t_starts[idx],
            "temp_end_C": m.temp_c(),
        })
    return res


def run_fib_sustained(
    lib: ctypes.CDLL,
    word_init: np.ndarray,
    fn_name: str,
    W: int,
    block: int,
    evals_per_tick: int,
    check_a10: bool,
    gpu_ids: list[int],
    meters: list[NVMLMeter],
    target_s: float = 62.0,
) -> dict:
    """Run >=60s sustained Fibonacci benchmark on 1 or 2 GPUs with periodic checkpoint verification."""
    M_per_gpu = W * 32
    launch = getattr(lib, fn_name)

    sigs, out_As, out_Bs, bad_cnts = [], [], [], []
    for gid in gpu_ids:
        t_init = torch.from_numpy(word_init.view(np.int32)).to(device=f"cuda:{gid}")
        sigs.append(t_init[:, None].expand(word_init.shape[0], W).contiguous())
        out_As.append(torch.empty(M_per_gpu, dtype=torch.uint8, device=f"cuda:{gid}"))
        out_Bs.append(torch.empty(M_per_gpu, dtype=torch.uint8, device=f"cuda:{gid}"))
        bad_cnts.append(torch.zeros(1, dtype=torch.int64, device=f"cuda:{gid}"))

    # Calibrate ~10.5s chunk on GPU 0 (escalate cal_ticks until dt >= 0.05s for fast native/LUT-3 kernels)
    torch.cuda.set_device(gpu_ids[0])
    cal_ticks = 500
    while True:
        torch.cuda.synchronize(gpu_ids[0])
        t0 = time.perf_counter()
        assert launch(sigs[0].data_ptr(), W, cal_ticks, block, 0) == 0
        torch.cuda.synchronize(gpu_ids[0])
        dt_cal = time.perf_counter() - t0
        if dt_cal >= 0.05 or cal_ticks >= 5_000_000:
            break
        cal_ticks *= 10
    chunk_ticks = max(cal_ticks, int(round((cal_ticks / max(dt_cal, 1e-6)) * 10.5 / 100.0) * 100))
    if chunk_ticks % 384 == 0:
        chunk_ticks += 137

    # Re-init cleanly before timed run
    for i, gid in enumerate(gpu_ids):
        t_init = torch.from_numpy(word_init.view(np.int32)).to(device=f"cuda:{gid}")
        sigs[i].copy_(t_init[:, None].expand(word_init.shape[0], W))
        torch.cuda.synchronize(gid)

    e0s = [meters[gid].energy_mj() for gid in gpu_ids]
    t_start = time.perf_counter()
    total_ticks_per_gpu = 0
    checkpoints_verified = 0

    while True:
        def worker(idx_local: int):
            gid = gpu_ids[idx_local]
            torch.cuda.set_device(gid)
            rc = launch(sigs[idx_local].data_ptr(), W, chunk_ticks, block, 0)
            assert rc == 0, f"{fn_name} GPU {gid} error {rc}"
            torch.cuda.synchronize(gid)

        if len(gpu_ids) == 1:
            worker(0)
        else:
            threads = [threading.Thread(target=worker, args=(i,)) for i in range(len(gpu_ids))]
            for th in threads: th.start()
            for th in threads: th.join()

        total_ticks_per_gpu += chunk_ticks

        # Verify ALL M machines against F(offset + k) mod 256 at every checkpoint!
        for i, gid in enumerate(gpu_ids):
            torch.cuda.set_device(gid)
            assert lib.launch_unpack_regs_bs32(sigs[i].data_ptr(), out_As[i].data_ptr(), out_Bs[i].data_ptr(), W, 0) == 0
            torch.cuda.synchronize(gid)
            exp_a = torch.tensor([FIB_MOD256[(l + total_ticks_per_gpu) % 384] for l in range(32)], dtype=torch.uint8, device=f"cuda:{gid}").repeat(W)
            exp_b = torch.tensor([FIB_MOD256[(l + total_ticks_per_gpu + 1) % 384] for l in range(32)], dtype=torch.uint8, device=f"cuda:{gid}").repeat(W)
            assert int((out_As[i] != exp_a).sum().item()) == 0, f"{fn_name} A mismatch at tick {total_ticks_per_gpu}"
            assert int((out_Bs[i] != exp_b).sum().item()) == 0, f"{fn_name} B mismatch at tick {total_ticks_per_gpu}"
        checkpoints_verified += 1

        if (time.perf_counter() - t_start) >= target_s:
            break

    t_end = time.perf_counter()
    e1s = [meters[gid].energy_mj() for gid in gpu_ids]

    if check_a10:
        for i, gid in enumerate(gpu_ids):
            torch.cuda.set_device(gid)
            bad_cnts[i].zero_()
            assert lib.launch_verify_a10_bs32(sigs[i].data_ptr(), W, bad_cnts[i].data_ptr(), 0) == 0
            torch.cuda.synchronize(gid)
            assert int(bad_cnts[i].item()) == 0, f"{fn_name} A10 audit mismatch on GPU {gid}!"

    dt = t_end - t_start
    gross_de_j = sum((e1 - e0) / 1000.0 for e0, e1 in zip(e0s, e1s))
    total_mt = len(gpu_ids) * M_per_gpu * total_ticks_per_gpu
    clks = [meters[gid].sm_clock_mhz() for gid in gpu_ids]
    temps = [meters[gid].temp_c() for gid in gpu_ids]

    del sigs, out_As, out_Bs, bad_cnts
    torch.cuda.empty_cache()
    return {
        "dt_s": dt,
        "gross_dE_J": gross_de_j,
        "gross_power_W": gross_de_j / dt,
        "total_machine_ticks": total_mt,
        "ticks_per_machine": total_ticks_per_gpu,
        "M_total": len(gpu_ids) * M_per_gpu,
        "checkpoints_verified": checkpoints_verified,
        "evals_per_tick": evals_per_tick,
        "a10_audited": check_a10,
        "sm_clocks_MHz": clks,
        "temps_C": temps,
    }


def run_aq8r_sustained(
    lib: ctypes.CDLL,
    net: dict,
    packed_rom: np.ndarray,
    fn_name: str,
    G: int,
    gpu_ids: list[int],
    meters: list[NVMLMeter],
    target_s: float = 62.0,
) -> dict:
    grp_bytes = lib.aq8r_group_state_bytes()
    init_one = build_aq8r_init_group_bytes(net, grp_bytes)
    launch = getattr(lib, fn_name)

    d_groups = []
    for gid in gpu_ids:
        torch.cuda.set_device(gid)
        assert lib.upload_aq8r_shared_rom(packed_rom.ctypes.data) == 0
        t_init = torch.frombuffer(bytearray(init_one), dtype=torch.uint8).to(f"cuda:{gid}")
        d_groups.append(t_init[None, :].expand(G, grp_bytes).contiguous())

    torch.cuda.set_device(gpu_ids[0])
    cal_cyc = 200
    while True:
        torch.cuda.synchronize(gpu_ids[0])
        t0 = time.perf_counter()
        assert launch(d_groups[0].data_ptr(), G, cal_cyc, 0) == 0
        torch.cuda.synchronize(gpu_ids[0])
        dt_cal = time.perf_counter() - t0
        if dt_cal >= 0.05 or cal_cyc >= 100_000:
            break
        cal_cyc *= 5
    chunk_cyc = max(cal_cyc, int(round((cal_cyc / max(dt_cal, 1e-6)) * 10.5 / 100.0) * 100))

    for i, gid in enumerate(gpu_ids):
        torch.cuda.set_device(gid)
        t_init = torch.frombuffer(bytearray(init_one), dtype=torch.uint8).to(f"cuda:{gid}")
        d_groups[i].copy_(t_init[None, :].expand(G, grp_bytes))
        torch.cuda.synchronize(gid)

    e0s = [meters[gid].energy_mj() for gid in gpu_ids]
    t_start = time.perf_counter()
    total_cyc_per_gpu = 0

    while True:
        def worker(idx_local: int):
            gid = gpu_ids[idx_local]
            torch.cuda.set_device(gid)
            rc = launch(d_groups[idx_local].data_ptr(), G, chunk_cyc, 0)
            assert rc == 0, f"{fn_name} GPU {gid} error {rc}"
            torch.cuda.synchronize(gid)

        if len(gpu_ids) == 1:
            worker(0)
        else:
            threads = [threading.Thread(target=worker, args=(i,)) for i in range(len(gpu_ids))]
            for th in threads: th.start()
            for th in threads: th.join()

        total_cyc_per_gpu += chunk_cyc
        if (time.perf_counter() - t_start) >= target_s:
            break

    t_end = time.perf_counter()
    e1s = [meters[gid].energy_mj() for gid in gpu_ids]

    ref_snap_g0 = d_groups[0][0].cpu().numpy()
    for i, gid in enumerate(gpu_ids):
        assert np.array_equal(ref_snap_g0, d_groups[i][G - 1].cpu().numpy()), f"{fn_name} GPU {gid} group divergence!"

    dt = t_end - t_start
    gross_de_j = sum((e1 - e0) / 1000.0 for e0, e1 in zip(e0s, e1s))
    M_per_gpu = G * 32
    total_mc = len(gpu_ids) * M_per_gpu * total_cyc_per_gpu
    clks = [meters[gid].sm_clock_mhz() for gid in gpu_ids]
    temps = [meters[gid].temp_c() for gid in gpu_ids]
    del d_groups
    torch.cuda.empty_cache()
    return {
        "dt_s": dt,
        "gross_dE_J": gross_de_j,
        "gross_power_W": gross_de_j / dt,
        "total_machine_ticks": total_mc,
        "cycles_per_machine": total_cyc_per_gpu,
        "M_total": len(gpu_ids) * M_per_gpu,
        "evals_per_tick": 180737,
        "sm_clocks_MHz": clks,
        "temps_C": temps,
    }


def main():
    gpu_count = torch.cuda.device_count()
    gpu_names = [torch.cuda.get_device_name(i) for i in range(gpu_count)]
    print(f"BENCH FULL — GPUs ({gpu_count}): {gpu_names}", flush=True)
    meters = [NVMLMeter(i) for i in range(gpu_count)]

    fib_spec = json.loads((DATA_DIR / "fib_netlist.json").read_text(encoding="utf-8"))
    aq8r_net = json.loads((DATA_DIR / "aq8r_netlist.json").read_text(encoding="utf-8"))
    word_init = make_fib_word_init(fib_spec)
    packed_rom = pack_shared_rom(aq8r_net["benchRomWords"])

    fib_lib, fib_ptxas, fib_sass = compile_so(DATA_DIR / "fib_bitsliced.cu", "fib_bs")
    bind_fib_lib(fib_lib)
    aq8r_lib, aq8r_ptxas, aq8r_sass = compile_so(DATA_DIR / "aq8r_bitsliced.cu", "aq8r_bs")
    bind_aq8r_lib(aq8r_lib)

    fib_W = int(os.environ.get("FIB_W", "32768"))  # M = 1,048,576 per GPU
    aq8r_strict_fn = os.environ.get("AQ8R_STRICT_FN", "launch_aq8r_bench64_strict")
    aq8r_comp_fn = os.environ.get("AQ8R_COMP_FN", "launch_aq8r_bench64_compiled")
    aq8r_G = int(os.environ.get("AQ8R_G", "320"))

    # Full AQ-8R 1,000-program differential test on GPU 0 BEFORE benchmark!
    diff_p = DATA_DIR / "aq8r_diff_1000.bin.gz"
    if not diff_p.exists():
        diff_p = DATA_DIR / "aq8r_diff_1000.bin"
    raw = gzip.decompress(diff_p.read_bytes()) if diff_p.suffix == ".gz" else diff_p.read_bytes()
    num_progs, rom_stride, steps, rx_len = struct.unpack_from("<4I", raw, 0)
    roms = np.frombuffer(raw, dtype=np.uint16, count=num_progs * rom_stride, offset=16).reshape(num_progs, rom_stride)
    rxs = np.frombuffer(raw, dtype=np.uint8, count=num_progs * rx_len, offset=16 + num_progs * rom_stride * 2).reshape(num_progs, rx_len)
    exp_traces = np.frombuffer(raw, dtype=np.uint8, count=num_progs * steps * 260, offset=16 + num_progs * rom_stride * 2 + num_progs * rx_len).reshape(num_progs, steps, 260)

    G_diff = (num_progs + 31) // 32
    grp_bytes = aq8r_lib.aq8r_group_state_bytes()
    distinct_roms = np.zeros((G_diff, 16, 2048), dtype=np.uint32)
    groups_host = bytearray(G_diff * grp_bytes)
    for g in range(G_diff):
        base = g * 32
        cnt = min(32, num_progs - base)
        groups_host[g * grp_bytes: (g + 1) * grp_bytes] = build_aq8r_init_group_bytes(aq8r_net, grp_bytes, rxs[base:base + cnt])
        for lane in range(cnt):
            mask = np.uint32(1 << lane)
            w_arr = roms[base + lane]
            for b in range(16):
                distinct_roms[g, b, :rom_stride][((w_arr >> b) & 1).astype(bool)] |= mask

    aq8r_diff_gates = []
    for mode, fn in (("strict", aq8r_lib.launch_aq8r_diff_strict), ("compiled", aq8r_lib.launch_aq8r_diff_compiled)):
        d_g = torch.frombuffer(groups_host, dtype=torch.uint8).to("cuda:0").contiguous()
        d_r = torch.from_numpy(distinct_roms.view(np.int32)).to("cuda:0").contiguous()
        d_t = torch.empty((G_diff * 32, steps, 260), dtype=torch.uint8, device="cuda:0")
        t0 = time.perf_counter()
        assert fn(d_g.data_ptr(), d_r.data_ptr(), d_t.data_ptr(), G_diff, steps, 0) == 0
        torch.cuda.synchronize(0)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        got = d_t[:num_progs].cpu().numpy()
        assert int(np.count_nonzero(got != exp_traces)) == 0, f"AQ-8R diff {mode} failed!"
        aq8r_diff_gates.append({"mode": mode, "programs": int(num_progs), "cycles": int(num_progs * steps), "mismatches": 0, "elapsed_ms": dt_ms})
        print(f"AQ-8R 1000-PROG DIFF ({mode}) PASS in {dt_ms:.1f} ms!", flush=True)
        del d_g, d_r, d_t
        torch.cuda.empty_cache()

    # Also verify exactness of BOTH shared-ROM 64-wide AQ-8R benchmark kernels at 1,000 cycles!
    def extract_lane0(gbytes: bytes) -> dict:
        ts = aq8r_net["totalSignals"]
        sig = np.frombuffer(gbytes, dtype=np.uint32, count=ts, offset=0)
        rq = np.frombuffer(gbytes, dtype=np.uint32, count=1920, offset=ts * 4)
        rb = lambda ws: int(sum(((int(sig[w]) & 1) << i) for i, w in enumerate(ws)))
        return {
            "regs": [rb(aq8r_net["regQ"][r]) for r in range(4)],
            "pc": rb(aq8r_net["pcQ"]),
            "stack": [rb(aq8r_net["stackQ"][s]) for s in range(4)],
            "z": int(sig[aq8r_net["flagZ"]] & 1),
            "c": int(sig[aq8r_net["flagC"]] & 1),
            "halt": int(sig[aq8r_net["flagHalt"]] & 1),
            "ram": [sum(((int(rq[r * 8 + b]) & 1) << b) for b in range(8)) for r in range(240)],
        }

    assert aq8r_lib.upload_aq8r_shared_rom(packed_rom.ctypes.data) == 0
    init_one = build_aq8r_init_group_bytes(aq8r_net, grp_bytes)
    t_init_chk = torch.frombuffer(bytearray(init_one), dtype=torch.uint8).to("cuda:0")
    for chk_fn in (aq8r_strict_fn, aq8r_comp_fn):
        d_chk = t_init_chk[None, :].expand(aq8r_G, grp_bytes).contiguous()
        assert getattr(aq8r_lib, chk_fn)(d_chk.data_ptr(), aq8r_G, 1000, 0) == 0
        torch.cuda.synchronize(0)
        s0 = extract_lane0(bytes(d_chk[0].cpu().numpy().tobytes()))
        sL = extract_lane0(bytes(d_chk[aq8r_G - 1].cpu().numpy().tobytes()))
        assert s0 == aq8r_net["benchCheckpoints"]["1000"] and sL == aq8r_net["benchCheckpoints"]["1000"], f"{chk_fn} chk1000 mismatch!"
        print(f"AQ-8R SHARED-ROM CHECKPOINT 1000 PASS: {chk_fn}", flush=True)
        del d_chk
    del t_init_chk
    torch.cuda.empty_cache()

    _ctx_hold = [torch.zeros(1024, dtype=torch.uint8, device=f"cuda:{i}") for i in range(gpu_count)]

    # Build complete paired suite: bit-sliced Native alongside bit-sliced Junction at 32, 64, 128 widths + AQ-8R
    def suite_for(gids: list[int], tag: str):
        return [
            # Bit-sliced Native baselines (32, 64, 128 machines/thread)
            (f"fib_native_bs32_{tag}", "fib", "launch_fib_native_bs32", fib_W, 256, 1, False, gids),
            (f"fib_native_bs64_{tag}", "fib", "launch_fib_native_bs64", fib_W, 256, 1, False, gids),
            (f"fib_native_bs128_{tag}", "fib", "launch_fib_native_bs128", fib_W, 256, 1, False, gids),
            # Bit-sliced LUT-3 Mapped Aquarius Netlist (32, 64, 128 machines/thread)
            (f"fib_lut3_bs32_{tag}", "fib", "launch_fib_bs32_lut3", fib_W, 256, 464, True, gids),
            (f"fib_lut3_bs64_{tag}", "fib", "launch_fib_bs64_lut3", fib_W, 256, 464, True, gids),
            (f"fib_lut3_bs128_{tag}", "fib", "launch_fib_bs128_lut3", fib_W, 256, 464, True, gids),
            # Bit-sliced Compiled O3 Aquarius Netlist (32, 64 machines/thread)
            (f"fib_compiled_bs32_{tag}", "fib", "launch_fib_bs32_compiled", fib_W, 256, 464, True, gids),
            (f"fib_compiled_bs64_{tag}", "fib", "launch_fib_bs64_compiled", fib_W, 256, 464, True, gids),
            # Bit-sliced Strict 464 Literal 1-op/junction Aquarius Netlist (32, 64 machines/thread)
            (f"fib_strict464_bs32_{tag}", "fib", "launch_fib_bs32_strict_464", fib_W, 256, 464, True, gids),
            (f"fib_strict464_bs64_{tag}", "fib", "launch_fib_bs64_strict_464", fib_W, 128, 464, True, gids),
            # Bit-sliced 180,737-Junction AQ-8R Computer (Strict + Compiled LOP3)
            (f"aq8r_strict_{tag}", "aq8r", aq8r_strict_fn, aq8r_G, 0, 180737, False, gids),
            (f"aq8r_compiled_{tag}", "aq8r", aq8r_comp_fn, aq8r_G, 0, 180737, False, gids),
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

        for name, kind, fn, sz, blk, ept, check_a10, gids in benchmarks:
            if kind == "fib":
                r = run_fib_sustained(fib_lib, word_init, fn, sz, blk, ept, check_a10, gids, meters, target_s=62.0)
            else:
                r = run_aq8r_sustained(aq8r_lib, aq8r_net, packed_rom, fn, sz, gids, meters, target_s=62.0)
            p_idle = sum(idle_rep[g]["power_W"] for g in gids)
            net_de = r["gross_dE_J"] - p_idle * r["dt_s"]
            mt_s = r["total_machine_ticks"] / r["dt_s"]
            je_s = mt_s * ept
            r["idle_power_W"] = p_idle
            r["net_dE_J"] = net_de
            r["net_power_W"] = net_de / r["dt_s"]
            r["machine_ticks_per_s"] = mt_s
            r["junction_evals_per_s"] = je_s
            r["net_je_per_J"] = (r["total_machine_ticks"] * ept) / net_de
            r["gross_je_per_J"] = (r["total_machine_ticks"] * ept) / r["gross_dE_J"]
            r["net_ticks_per_J"] = r["total_machine_ticks"] / net_de
            r["gross_ticks_per_J"] = r["total_machine_ticks"] / r["gross_dE_J"]
            results[name].append(r)
            print(
                f"  [{rep+1}] {name}: dt={r['dt_s']:.2f}s | {mt_s:.3e} ticks/s | "
                f"{r['net_ticks_per_J']:.3e} net ticks/J | {r['net_je_per_J']:.3e} net je/J | "
                f"P={r['gross_power_W']:.1f}W (net {r['net_power_W']:.1f}W)",
                flush=True,
            )

        # Save incremental checkpoint after every repeat so partial data is never lost!
        out_inc = {
            "completed_repeats": rep + 1,
            "gpu_count": gpu_count,
            "gpu_names": gpu_names,
            "cuda_version": torch.version.cuda,
            "fib_ptxas": fib_ptxas,
            "fib_sass": fib_sass,
            "aq8r_ptxas": aq8r_ptxas,
            "aq8r_sass": aq8r_sass,
            "aq8r_diff_gates": aq8r_diff_gates,
            "idles": idles,
            "results": results,
        }
        (WORK_DIR / "bench_full_results.json").write_text(json.dumps(out_inc, indent=2), encoding="utf-8")

    print("\nSAVED COMPLETE 3-REPEAT bench_full_results.json!", flush=True)


if __name__ == "__main__":
    main()
