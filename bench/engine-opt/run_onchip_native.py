#!/usr/bin/env python3
"""
Matched On-Chip Native Bit-Store Baselines at N = 983,040 particles/GPU (1x T4 & 2x T4).

Matches jobs/bench_particles identically:
  - Same N = 983,040 particles/GPU (1,966,080 on 2x T4)
  - Same bits per particle: Binary (K=2, 1.000 b/p), Ternary (K=3, 1.585 b/p), 12-Branch (K=12, 3.585 b/p)
  - Same on-chip residence (shared memory & registers) and kernel structure (write -> read -> exact verify -> rotate)
  - Includes both 1-state/lane (matching fused particle kernel) and 32-bit packed binary (same N = 983,040 particles)
  - Same 3 x >= 62 s NVML idle-subtracted protocol (65 s P0 idle per repeat) + SASS audit + end-to-end exact check.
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
        if "native_smem" not in name and "native_reg" not in name:
            continue
        lines = chunk.splitlines()
        stl = sum(1 for l in lines if " STL" in l)
        ldl = sum(1 for l in lines if " LDL" in l)
        sts = sum(1 for l in lines if " STS" in l)
        lds = sum(1 for l in lines if " LDS" in l)
        isetp_ne = sum(1 for l in lines if "ISETP.NE" in l)
        popc = sum(1 for l in lines if " POPC " in l)
        back_branches = []
        for l in lines:
            m = re.search(r"/\*([0-9a-f]+)\*/.*BRA\s+0x([0-9a-f]+)", l)
            if m and int(m.group(2), 16) < int(m.group(1), 16):
                back_branches.append((hex(int(m.group(1), 16)), hex(int(m.group(2), 16))))
        audit[name] = {
            "stl": stl, "ldl": ldl, "sts": sts, "lds": lds,
            "isetp_ne": isetp_ne, "popc": popc, "back_branches": back_branches,
        }
        print(f"SASS AUDIT {name}: STL={stl} LDL={ldl} STS={sts} LDS={lds} ISETP.NE={isetp_ne} POPC={popc} loops={back_branches}", flush=True)
        assert stl == 0 and ldl == 0, f"Spills in {name}!"
        if "native_smem" in name:
            assert sts >= 4 and lds >= 4, f"Expected >=4 unrolled STS/LDS in {name}, got STS={sts} LDS={lds}"
        if "u32_packed" in name:
            assert popc >= 4, f"Expected >=4 unrolled POPC checks in {name}, got {popc}"
        else:
            assert isetp_ne >= 4, f"Expected >=4 unrolled verify checks in {name}, got {isetp_ne}"
    return audit


def compile_lib(cu_path: Path) -> tuple[ctypes.CDLL, str, dict]:
    major, minor = torch.cuda.get_device_capability(0)
    arch = f"sm_{major}{minor}"
    so_path = WORK_DIR / "libmatched_onchip.so"
    cmd = ["nvcc", "-O3", f"-arch={arch}", "-Xptxas", "-v", "-Xcompiler", "-fPIC", "-shared", str(cu_path), "-o", str(so_path)]
    print("Compiling:", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    print(res.stderr, flush=True)
    sass = subprocess.run(["cuobjdump", "-sass", str(so_path)], capture_output=True, text=True, check=True).stdout
    (WORK_DIR / "matched_onchip.sass").write_text(sass, encoding="utf-8")
    sass_audit = audit_sass(sass)

    lib = ctypes.CDLL(str(so_path))
    lib.query_matched_occupancy.argtypes = [ctypes.c_int]
    lib.query_matched_occupancy.restype = ctypes.c_int
    for fn in ("launch_native_smem_rw1", "launch_native_reg_rw1"):
        f = getattr(lib, fn)
        f.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        f.restype = ctypes.c_int
    for fn in ("launch_native_smem_u32_packed", "launch_native_reg_u32_packed"):
        f = getattr(lib, fn)
        f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        f.restype = ctypes.c_int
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


def run_onchip_bench(
    lib: ctypes.CDLL,
    kind: str,   # "smem", "reg", "smem_u32", "reg_u32"
    K: int,
    N_per_gpu: int,
    gpu_ids: list[int],
    meters: list[NVMLMeter],
    target_s: float = 62.0,
) -> dict:
    is_packed = kind.endswith("_u32")
    n_words = N_per_gpu // 32
    bufs = []
    for gid in gpu_ids:
        torch.cuda.set_device(gid)
        gen = torch.Generator(device=f"cuda:{gid}")
        gen.manual_seed(20261129 + gid * 100 + K)
        if is_packed:
            init = torch.randint(0, 2**31 - 1, (n_words,), dtype=torch.int32, device=f"cuda:{gid}", generator=gen)
            cur_a = init.clone()
            cur_b = torch.empty_like(init)
        else:
            init = torch.randint(0, K, (N_per_gpu,), dtype=torch.uint8, device=f"cuda:{gid}", generator=gen)
            cur_a = init.clone()
            cur_b = torch.empty_like(init)
        err = torch.zeros(1, dtype=torch.int64, device=f"cuda:{gid}")
        bufs.append([init, cur_a, cur_b, err])

    def launch_one(idx_local: int, cycles: int, use_a_as_in: bool):
        gid = gpu_ids[idx_local]
        torch.cuda.set_device(gid)
        init, cur_a, cur_b, err = bufs[idx_local]
        b_in = cur_a if use_a_as_in else cur_b
        b_out = cur_b if use_a_as_in else cur_a
        if kind == "smem":
            rc = lib.launch_native_smem_rw1(K, b_in.data_ptr(), b_out.data_ptr(), N_per_gpu, cycles, err.data_ptr(), 0)
        elif kind == "reg":
            rc = lib.launch_native_reg_rw1(K, b_in.data_ptr(), b_out.data_ptr(), N_per_gpu, cycles, err.data_ptr(), 0)
        elif kind == "smem_u32":
            rc = lib.launch_native_smem_u32_packed(b_in.data_ptr(), b_out.data_ptr(), n_words, cycles, err.data_ptr(), 0)
        elif kind == "reg_u32":
            rc = lib.launch_native_reg_u32_packed(b_in.data_ptr(), b_out.data_ptr(), n_words, cycles, err.data_ptr(), 0)
        else:
            raise ValueError(kind)
        assert rc == 0, f"CUDA error {rc}"
        torch.cuda.synchronize(gid)

    # Calibrate ~10.5s chunk (multiple of 4, capped at 200M)
    cal = 4096
    while True:
        bufs[0][3].zero_()
        bufs[0][1].copy_(bufs[0][0])
        t0 = time.perf_counter()
        launch_one(0, cal, True)
        dt_cal = time.perf_counter() - t0
        assert int(bufs[0][3].item()) == 0
        if dt_cal >= 0.05 or cal >= 100_000_000:
            break
        cal *= 4
    chunk = int(round((cal / max(dt_cal, 1e-6)) * 10.5 / 4.0) * 4)
    chunk = max(4096, min(chunk, 200_000_000))

    # Reset state to init and zero error counters
    for b in bufs:
        b[1].copy_(b[0])
        b[3].zero_()
    for gid in gpu_ids:
        torch.cuda.synchronize(gid)

    e0s = [meters[gid].energy_mj() for gid in gpu_ids]
    t_start = time.perf_counter()
    total_cycles = 0
    launches = 0

    while True:
        use_a = (launches % 2 == 0)
        if len(gpu_ids) == 1:
            launch_one(0, chunk, use_a)
        else:
            ths = [threading.Thread(target=launch_one, args=(i, chunk, use_a)) for i in range(len(gpu_ids))]
            for th in ths: th.start()
            for th in ths: th.join()
        total_cycles += chunk
        launches += 1
        if (time.perf_counter() - t_start) >= target_s:
            break

    t_end = time.perf_counter()
    e1s = [meters[gid].energy_mj() for gid in gpu_ids]

    # Check inline read/write error count + end-to-end exact state preservation across all N particles!
    total_errors = sum(int(b[3].item()) for b in bufs)
    for idx_local, gid in enumerate(gpu_ids):
        torch.cuda.set_device(gid)
        init, cur_a, cur_b, err = bufs[idx_local]
        final_buf = cur_b if (launches % 2 == 1) else cur_a
        err.zero_()
        if is_packed:
            rc = lib.launch_verify_final_u32(init.data_ptr(), final_buf.data_ptr(), n_words, total_cycles & 1, err.data_ptr(), 0)
        else:
            rc = lib.launch_verify_final_u8(init.data_ptr(), final_buf.data_ptr(), N_per_gpu, K, total_cycles % K, err.data_ptr(), 0)
        assert rc == 0
        torch.cuda.synchronize(gid)
        total_errors += int(err.item())
    assert total_errors == 0, f"Exactness gate failed for {kind} K={K}: {total_errors} errors!"

    dt = t_end - t_start
    gross_de_j = sum((e1 - e0) / 1000.0 for e0, e1 in zip(e0s, e1s))
    N_total = len(gpu_ids) * N_per_gpu
    total_updates = N_total * total_cycles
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
        "steps_per_particle": total_cycles,
        "launches": launches,
        "dt_s": dt,
        "gross_dE_J": gross_de_j,
        "gross_power_W": gross_de_j / dt,
        "total_particle_updates": total_updates,
        "total_bits_rw": total_bits_rw,
        "errors": total_errors,
        "updates_per_s": total_updates / dt,
        "batch_steps_per_s": total_cycles / dt,
        "bits_rw_per_s": total_bits_rw / dt,
        "sm_clocks_MHz": clks,
        "temps_C": temps,
    }


def main():
    gpu_count = torch.cuda.device_count()
    gpu_names = [torch.cuda.get_device_name(i) for i in range(gpu_count)]
    print(f"MATCHED ON-CHIP NATIVE BIT-STORE BENCH — GPUs ({gpu_count}): {gpu_names}", flush=True)
    meters = [NVMLMeter(i) for i in range(gpu_count)]
    lib, ptxas_log, sass_audit = compile_lib(DATA_DIR / "particles_matched_baselines.cu")

    torch.cuda.set_device(0)
    occ = {
        "smem_rw1": lib.query_matched_occupancy(0),
        "reg_rw1": lib.query_matched_occupancy(1),
        "smem_u32_packed": lib.query_matched_occupancy(2),
        "reg_u32_packed": lib.query_matched_occupancy(3),
    }
    print("OCCUPANCY (blocks/SM):", occ, flush=True)

    N_per_gpu = 60 * 32 * 512  # 983,040 — exact match to fused on-chip particle kernel!
    _ctx_hold = [torch.zeros(1024, dtype=torch.uint8, device=f"cuda:{i}") for i in range(gpu_count)]

    def suite_for(gids: list[int], tag: str):
        return [
            (f"native_smem_K2_{tag}", "smem", 2, gids),
            (f"native_smem_K3_{tag}", "smem", 3, gids),
            (f"native_smem_K12_{tag}", "smem", 12, gids),
            (f"native_reg_K2_{tag}", "reg", 2, gids),
            (f"native_reg_K3_{tag}", "reg", 3, gids),
            (f"native_reg_K12_{tag}", "reg", 12, gids),
            (f"native_smem_u32_K2_{tag}", "smem_u32", 2, gids),
            (f"native_reg_u32_K2_{tag}", "reg_u32", 2, gids),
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
            r = run_onchip_bench(lib, kind, K, N_per_gpu, gids, meters, target_s=62.0)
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
        (WORK_DIR / "bench_onchip_native_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\nSAVED COMPLETE 3-REPEAT bench_onchip_native_results.json!", flush=True)


if __name__ == "__main__":
    main()
