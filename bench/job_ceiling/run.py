#!/usr/bin/env python3
"""
Aquarius Upper-Ceiling Energy Benchmark (Multi-GPU T4x2 or P100).

Doubles problem size uphill on each of the three ways until memory (OOM) or
per-size time stops it, using ALL available GPUs in parallel:
  1. Native (Way 1): M = 2^21, 2^22, ... until OOM (up to 2^33 = 8.59B machines on T4x2)
  2. Junction level (Way 2): M = 2^21, 2^22, ... until OOM (up to 2^27 = 134.2M machines on T4x2)
  3. Fluid level (Way 3, 3D d = 8): N = 256, 512, 1024, 2048, 4096, ... until OOM or time limit

At the largest size each way reaches, runs 3 full verified repeats (>= 32 s each,
idle-subtracted across all GPUs) and reports largest size, joules per run/batch-tick,
joules per unit work, and capacity per joule at the top.
"""
from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import ctypes
import gc
import json
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR
for p in Path("/kaggle/input").rglob("triodos_lbm.py") if Path("/kaggle/input").exists() else []:
    DATA_DIR = p.parent
    break
sys.path.insert(0, str(DATA_DIR))

import batched_lbm  # noqa: E402
import levelise  # noqa: E402
import triodos_lbm as lbm  # noqa: E402


# ---------------------------------------------------------------------------
# Multi-GPU NVML Energy Meter (TotalEnergyConsumption with 50 Hz Power fallback)
# ---------------------------------------------------------------------------

class MultiGPUNVMLMeter:
    def __init__(self, n_gpus: int):
        self.n_gpus = n_gpus
        self.lib = ctypes.CDLL("libnvidia-ml.so.1")
        rc = self.lib.nvmlInit_v2()
        if rc != 0:
            raise RuntimeError(f"nvmlInit_v2 failed with rc={rc}")
        self.handles = []
        for g in range(n_gpus):
            h = ctypes.c_void_p()
            rc = self.lib.nvmlDeviceGetHandleByIndex_v2(g, ctypes.byref(h))
            if rc != 0:
                raise RuntimeError(f"nvmlDeviceGetHandleByIndex_v2({g}) failed rc={rc}")
            self.handles.append(h)

        # Check if hardware energy counter is supported on all GPUs
        self.has_energy_counter = True
        for g in range(n_gpus):
            val = ctypes.c_ulonglong(0)
            rc = self.lib.nvmlDeviceGetTotalEnergyConsumption(self.handles[g], ctypes.byref(val))
            if rc != 0:
                self.has_energy_counter = False
                break
        self.method_name = (
            "NVML nvmlDeviceGetTotalEnergyConsumption (libnvidia-ml.so.1, millijoules since driver load)"
            if self.has_energy_counter
            else "NVML 50 Hz trapezoidal integration of nvmlDeviceGetPowerUsage (TotalEnergyConsumption unsupported on this card)"
        )

    def _read_energy_mj_all(self) -> List[int]:
        out = []
        for g in range(self.n_gpus):
            val = ctypes.c_ulonglong(0)
            rc = self.lib.nvmlDeviceGetTotalEnergyConsumption(self.handles[g], ctypes.byref(val))
            if rc != 0:
                raise RuntimeError(f"nvmlDeviceGetTotalEnergyConsumption gpu {g} rc={rc}")
            out.append(int(val.value))
        return out

    def power_w_all(self) -> List[float]:
        out = []
        for g in range(self.n_gpus):
            val = ctypes.c_uint(0)
            rc = self.lib.nvmlDeviceGetPowerUsage(self.handles[g], ctypes.byref(val))
            out.append(float(val.value) / 1000.0 if rc == 0 else float("nan"))
        return out

    def temps_c(self) -> List[int]:
        out = []
        for g in range(self.n_gpus):
            val = ctypes.c_uint(0)
            rc = self.lib.nvmlDeviceGetTemperature(self.handles[g], 0, ctypes.byref(val))
            out.append(int(val.value) if rc == 0 else -1)
        return out

    def start_window(self) -> Dict[str, object]:
        state: Dict[str, object] = {"t0": time.perf_counter(), "temps_start_C": self.temps_c()}
        if self.has_energy_counter:
            state["e0_mJ"] = self._read_energy_mj_all()
        else:
            stop_ev = threading.Event()
            samples: List[Tuple[float, List[float]]] = [(time.perf_counter(), self.power_w_all())]

            def _poll() -> None:
                while not stop_ev.is_set():
                    samples.append((time.perf_counter(), self.power_w_all()))
                    time.sleep(0.02)

            th = threading.Thread(target=_poll, daemon=True)
            th.start()
            state["stop_ev"] = stop_ev
            state["thread"] = th
            state["samples"] = samples
        return state

    def stop_window(self, state: Dict[str, object]) -> Dict[str, object]:
        t1 = time.perf_counter()
        t0 = float(state["t0"])
        dt = t1 - t0
        if self.has_energy_counter:
            e1 = self._read_energy_mj_all()
            e0 = state["e0_mJ"]
            per_gpu_j = [(e1[g] - e0[g]) / 1000.0 for g in range(self.n_gpus)]
            total_j = sum(per_gpu_j)
            return {
                "dt_s": dt,
                "e0_mJ": e0,
                "e1_mJ": e1,
                "dE_per_gpu_J": per_gpu_j,
                "dE_gross_J": total_j,
                "power_gross_W": total_j / dt,
                "power_per_gpu_W": [e / dt for e in per_gpu_j],
                "temps_start_C": state["temps_start_C"],
                "temps_end_C": self.temps_c(),
            }
        else:
            stop_ev: threading.Event = state["stop_ev"]  # type: ignore
            th: threading.Thread = state["thread"]  # type: ignore
            samples: List[Tuple[float, List[float]]] = state["samples"]  # type: ignore
            stop_ev.set()
            th.join()
            samples.append((t1, self.power_w_all()))
            per_gpu_j = [0.0] * self.n_gpus
            for i in range(1, len(samples)):
                ds = samples[i][0] - samples[i - 1][0]
                for g in range(self.n_gpus):
                    per_gpu_j[g] += 0.5 * (samples[i][1][g] + samples[i - 1][1][g]) * ds
            total_j = sum(per_gpu_j)
            return {
                "dt_s": dt,
                "n_power_samples": len(samples),
                "dE_per_gpu_J": per_gpu_j,
                "dE_gross_J": total_j,
                "power_gross_W": total_j / dt,
                "power_per_gpu_W": [e / dt for e in per_gpu_j],
                "temps_start_C": state["temps_start_C"],
                "temps_end_C": self.temps_c(),
            }

    def close(self) -> None:
        self.lib.nvmlShutdown()


def sync_all_gpus(n_gpus: int) -> None:
    for g in range(n_gpus):
        torch.cuda.synchronize(g)


def empty_cache_all(n_gpus: int) -> None:
    gc.collect()
    for g in range(n_gpus):
        with torch.cuda.device(g):
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Reference Fibonacci mod 256
# ---------------------------------------------------------------------------

def build_fib_mod256_table() -> List[int]:
    a, b = 0, 1
    table = [0]
    for _ in range(384):
        table.append(b)
        a, b = b, (a + b) & 0xFF
    return table


FIB_MOD256 = build_fib_mod256_table()


def fib_pair_mod256(k: int) -> Tuple[int, int]:
    idx = k % 384
    return FIB_MOD256[idx], FIB_MOD256[(idx + 1) % 384]


# ---------------------------------------------------------------------------
# Compile 64-bit Multi-GPU CUDA Kernels
# ---------------------------------------------------------------------------

class LevelOpC(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_uint8),
        ("out0", ctypes.c_uint8),
        ("a0", ctypes.c_uint8),
        ("b0", ctypes.c_uint8),
        ("out1", ctypes.c_uint8),
        ("a1", ctypes.c_uint8),
        ("b1", ctypes.c_uint8),
        ("pad", ctypes.c_uint8),
    ]


def compile_ceiling_kernels(cu_path: Path, work_dir: Path) -> ctypes.CDLL:
    major, minor = torch.cuda.get_device_capability(0)
    arch = f"sm_{major}{minor}"
    so_path = work_dir / "libfib_ceiling.so"
    cmd = [
        "nvcc", "-O3", f"-arch={arch}",
        "-Xcompiler", "-fPIC", "-shared",
        str(cu_path), "-o", str(so_path),
    ]
    print("Compiling ceiling CUDA kernels:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)

    lib = ctypes.CDLL(str(so_path))
    lib.upload_netlist_constants_dev.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(LevelOpC), ctypes.c_int,
        ctypes.POINTER(LevelOpC), ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.upload_netlist_constants_dev.restype = ctypes.c_int
    lib.launch_fib_native_dev.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64]
    lib.launch_fib_native_dev.restype = ctypes.c_int
    lib.launch_init_junction_dev.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int64]
    lib.launch_init_junction_dev.restype = ctypes.c_int
    lib.launch_fib_junction_dev.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int64]
    lib.launch_fib_junction_dev.restype = ctypes.c_int
    lib.launch_verify_native_dev.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_void_p,
    ]
    lib.launch_verify_native_dev.restype = ctypes.c_int
    lib.launch_verify_junction_dev.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_verify_junction_dev.restype = ctypes.c_int
    return lib


def upload_netlist_all_gpus(lib: ctypes.CDLL, n_gpus: int, spec: dict, ops_p1: list, ops_p2: list) -> None:
    arr_p1 = (LevelOpC * len(ops_p1))(*[LevelOpC(*op, 0) for op in ops_p1])
    arr_p2 = (LevelOpC * len(ops_p2))(*[LevelOpC(*op, 0) for op in ops_p2])
    reg_a_q = (ctypes.c_uint8 * 8)(*spec["regAQ"])
    reg_b_q = (ctypes.c_uint8 * 8)(*spec["regBQ"])
    jun_a = (ctypes.c_uint8 * 200)(*[j["inA"] for j in spec["junctions"]])
    jun_b = (ctypes.c_uint8 * 200)(*[j["inB"] for j in spec["junctions"]])
    init_vec = levelise.create_init_state(spec, 0, 1)
    init_204 = (ctypes.c_uint8 * 204)(*init_vec)
    for g in range(n_gpus):
        rc = lib.upload_netlist_constants_dev(
            g, arr_p1, len(ops_p1), arr_p2, len(ops_p2), reg_a_q, reg_b_q, jun_a, jun_b, init_204
        )
        if rc != 0:
            raise RuntimeError(f"upload_netlist_constants_dev(gpu={g}) failed rc={rc}")


# ---------------------------------------------------------------------------
# Idle Measurement Across All GPUs
# ---------------------------------------------------------------------------

def measure_idle_all(meter: MultiGPUNVMLMeter, n_gpus: int, target_s: float = 32.0) -> Dict[str, object]:
    sync_all_gpus(n_gpus)
    time.sleep(5.0)
    st = meter.start_window()
    t0 = time.perf_counter()
    while True:
        rem = target_s - (time.perf_counter() - t0)
        if rem <= 0.0:
            break
        time.sleep(min(1.0, rem))
    res = meter.stop_window(st)
    return res


def stats(vals: List[float]) -> Dict[str, object]:
    return {
        "values": vals,
        "mean": float(statistics.mean(vals)),
        "stdev": float(statistics.stdev(vals)) if len(vals) > 1 else 0.0,
        "min": float(min(vals)),
        "max": float(max(vals)),
    }


# ---------------------------------------------------------------------------
# Way 1 (Native) Multi-GPU Ceiling Runner
# ---------------------------------------------------------------------------

def run_native_multigpu(
    meter: MultiGPUNVMLMeter,
    lib: ctypes.CDLL,
    n_gpus: int,
    M_total: int,
    p_idle_w: float,
    target_s: float,
) -> Dict[str, object]:
    assert M_total % n_gpus == 0
    M_per = M_total // n_gpus
    empty_cache_all(n_gpus)

    # Allocate A, B on each GPU (will raise OOM cleanly if M_per exceeds VRAM)
    A_list = []
    B_list = []
    mis_list = []
    try:
        for g in range(n_gpus):
            dev = torch.device(f"cuda:{g}")
            A_list.append(torch.zeros(M_per, dtype=torch.uint8, device=dev))
            B_list.append(torch.ones(M_per, dtype=torch.uint8, device=dev))
            mis_list.append(torch.zeros(1, dtype=torch.int64, device=dev))
        sync_all_gpus(n_gpus)

        # Quick calibration launch (~200-500ms) to pick chunk size ~2.5s
        probe_ticks = max(100, min(500_000, int(round(5e11 / max(M_total, 1)))))
        t_p0 = time.perf_counter()
        for g in range(n_gpus):
            rc = lib.launch_fib_native_dev(g, A_list[g].data_ptr(), B_list[g].data_ptr(), M_per, probe_ticks)
            assert rc == 0
        sync_all_gpus(n_gpus)
        dt_p = max(time.perf_counter() - t_p0, 1e-6)
        rate = probe_ticks / dt_p
        k_chk = max(100, min(500_000_000, int(round(rate * 2.5 / 100.0) * 100)))
        if k_chk % 384 == 0:
            k_chk += 100

        # Reset cleanly to (0, 1)
        for g in range(n_gpus):
            A_list[g].zero_()
            B_list[g].fill_(1)
        sync_all_gpus(n_gpus)

        # Timed measurement
        total_ticks = 0
        n_chk = 0
        st = meter.start_window()
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < target_s:
            for g in range(n_gpus):
                rc = lib.launch_fib_native_dev(g, A_list[g].data_ptr(), B_list[g].data_ptr(), M_per, k_chk)
                if rc != 0:
                    raise RuntimeError(f"launch_fib_native_dev gpu={g} rc={rc}")
            sync_all_gpus(n_gpus)
            total_ticks += k_chk
            n_chk += 1
            exp_a, exp_b = fib_pair_mod256(total_ticks)
            for g in range(n_gpus):
                mis_list[g].zero_()
                rc = lib.launch_verify_native_dev(
                    g, A_list[g].data_ptr(), B_list[g].data_ptr(), M_per, exp_a, exp_b, mis_list[g].data_ptr()
                )
                assert rc == 0
            sync_all_gpus(n_gpus)
            total_bad = sum(int(m.item()) for m in mis_list)
            if total_bad != 0:
                raise AssertionError(f"Native M={M_total} mismatch at tick {total_ticks}: {total_bad} bad machines")
        sync_all_gpus(n_gpus)
        w = meter.stop_window(st)

        vram_per_gpu_mb = [torch.cuda.memory_allocated(g) / (1024.0 * 1024.0) for g in range(n_gpus)]
    finally:
        del A_list, B_list, mis_list
        empty_cache_all(n_gpus)

    dt = w["dt_s"]
    de_gross_j = w["dE_gross_J"]
    de_idle_j = p_idle_w * dt
    de_net_j = de_gross_j - de_idle_j
    total_machine_ticks = M_total * total_ticks
    return {
        "M": M_total,
        "M_per_gpu": M_per,
        "n_gpus": n_gpus,
        "vram_allocated_per_gpu_MB": vram_per_gpu_mb,
        "ticks_per_machine": total_ticks,
        "total_machine_ticks": total_machine_ticks,
        "checkpoints": n_chk,
        "k_chunk": k_chk,
        "dt_s": dt,
        "dE_gross_J": de_gross_j,
        "dE_idle_matched_J": de_idle_j,
        "dE_net_J": de_net_j,
        "power_gross_W": w["power_gross_W"],
        "power_per_gpu_W": w["power_per_gpu_W"],
        "power_net_W": de_net_j / dt,
        "machine_ticks_per_s": total_machine_ticks / dt,
        "J_per_batch_tick_net": de_net_j / total_ticks,
        "J_per_batch_tick_gross": de_gross_j / total_ticks,
        "J_per_machine_tick_net": de_net_j / total_machine_ticks,
        "J_per_machine_tick_gross": de_gross_j / total_machine_ticks,
        "machine_ticks_per_J_net": total_machine_ticks / de_net_j,
        "temps_end_C": w["temps_end_C"],
    }


# ---------------------------------------------------------------------------
# Way 2 (Junction) Multi-GPU Ceiling Runner
# ---------------------------------------------------------------------------

def run_junction_multigpu(
    meter: MultiGPUNVMLMeter,
    lib: ctypes.CDLL,
    n_gpus: int,
    M_total: int,
    n_ops_p1: int,
    n_ops_p2: int,
    p_idle_w: float,
    target_s: float,
) -> Dict[str, object]:
    assert M_total % n_gpus == 0
    M_per = M_total // n_gpus
    empty_cache_all(n_gpus)

    sig_list = []
    reg_mis_list = []
    a10_mis_list = []
    try:
        for g in range(n_gpus):
            dev = torch.device(f"cuda:{g}")
            sig = torch.empty((204, M_per), dtype=torch.uint8, device=dev)
            rc = lib.launch_init_junction_dev(g, sig.data_ptr(), M_per)
            assert rc == 0
            sig_list.append(sig)
            reg_mis_list.append(torch.zeros(1, dtype=torch.int64, device=dev))
            a10_mis_list.append(torch.zeros(1, dtype=torch.int64, device=dev))
        sync_all_gpus(n_gpus)

        # Quick calibration launch
        probe_ticks = max(4, min(200, int(round(5e7 / max(M_total, 1)))))
        t_p0 = time.perf_counter()
        for g in range(n_gpus):
            rc = lib.launch_fib_junction_dev(g, sig_list[g].data_ptr(), M_per, n_ops_p1, n_ops_p2, probe_ticks)
            assert rc == 0
        sync_all_gpus(n_gpus)
        dt_p = max(time.perf_counter() - t_p0, 1e-6)
        rate = probe_ticks / dt_p
        k_chk = max(5, min(5000, int(round(rate * 2.5))))
        if k_chk % 384 == 0:
            k_chk += 5

        # Reset cleanly to (A=0, B=1)
        for g in range(n_gpus):
            rc = lib.launch_init_junction_dev(g, sig_list[g].data_ptr(), M_per)
            assert rc == 0
        sync_all_gpus(n_gpus)

        total_ticks = 0
        n_chk = 0
        st = meter.start_window()
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < target_s:
            for g in range(n_gpus):
                rc = lib.launch_fib_junction_dev(g, sig_list[g].data_ptr(), M_per, n_ops_p1, n_ops_p2, k_chk)
                if rc != 0:
                    raise RuntimeError(f"launch_fib_junction_dev gpu={g} rc={rc}")
            sync_all_gpus(n_gpus)
            total_ticks += k_chk
            n_chk += 1
            exp_a, exp_b = fib_pair_mod256(total_ticks)
            for g in range(n_gpus):
                reg_mis_list[g].zero_()
                a10_mis_list[g].zero_()
                rc = lib.launch_verify_junction_dev(
                    g, sig_list[g].data_ptr(), M_per, exp_a, exp_b, 0,
                    reg_mis_list[g].data_ptr(), a10_mis_list[g].data_ptr(),
                )
                assert rc == 0
            sync_all_gpus(n_gpus)
            bad_reg = sum(int(m.item()) for m in reg_mis_list)
            if bad_reg != 0:
                raise AssertionError(f"Junction M={M_total} reg mismatch at tick {total_ticks}: {bad_reg}")
        sync_all_gpus(n_gpus)
        w = meter.stop_window(st)

        # Post-run full 200-junction A10 audit across ALL M_total machines (outside timed energy window)
        exp_a, exp_b = fib_pair_mod256(total_ticks)
        for g in range(n_gpus):
            reg_mis_list[g].zero_()
            a10_mis_list[g].zero_()
            rc = lib.launch_verify_junction_dev(
                g, sig_list[g].data_ptr(), M_per, exp_a, exp_b, 1,
                reg_mis_list[g].data_ptr(), a10_mis_list[g].data_ptr(),
            )
            assert rc == 0
        sync_all_gpus(n_gpus)
        bad_reg = sum(int(m.item()) for m in reg_mis_list)
        bad_a10 = sum(int(m.item()) for m in a10_mis_list)
        if bad_reg != 0 or bad_a10 != 0:
            raise AssertionError(f"Junction M={M_total} post-run audit failed: reg={bad_reg}, a10={bad_a10}")

        vram_per_gpu_mb = [torch.cuda.memory_allocated(g) / (1024.0 * 1024.0) for g in range(n_gpus)]
    finally:
        del sig_list, reg_mis_list, a10_mis_list
        empty_cache_all(n_gpus)

    dt = w["dt_s"]
    de_gross_j = w["dE_gross_J"]
    de_idle_j = p_idle_w * dt
    de_net_j = de_gross_j - de_idle_j
    total_machine_ticks = M_total * total_ticks
    return {
        "M": M_total,
        "M_per_gpu": M_per,
        "n_gpus": n_gpus,
        "total_junctions": M_total * 200,
        "vram_allocated_per_gpu_MB": vram_per_gpu_mb,
        "ticks_per_machine": total_ticks,
        "total_machine_ticks": total_machine_ticks,
        "checkpoints": n_chk,
        "k_chunk": k_chk,
        "a10_mismatches": bad_a10,
        "dt_s": dt,
        "dE_gross_J": de_gross_j,
        "dE_idle_matched_J": de_idle_j,
        "dE_net_J": de_net_j,
        "power_gross_W": w["power_gross_W"],
        "power_per_gpu_W": w["power_per_gpu_W"],
        "power_net_W": de_net_j / dt,
        "machine_ticks_per_s": total_machine_ticks / dt,
        "J_per_batch_tick_net": de_net_j / total_ticks,
        "J_per_batch_tick_gross": de_gross_j / total_ticks,
        "J_per_machine_tick_net": de_net_j / total_machine_ticks,
        "J_per_machine_tick_gross": de_gross_j / total_machine_ticks,
        "machine_ticks_per_J_net": total_machine_ticks / de_net_j,
        "temps_end_C": w["temps_end_C"],
    }


# ---------------------------------------------------------------------------
# Way 3 (Fluid d=8) Multi-GPU Ceiling Runner
# ---------------------------------------------------------------------------

def run_fluid_multigpu(
    meter: MultiGPUNVMLMeter,
    solvers: List[batched_lbm.BatchedTriodosLBMSolver],
    phys: lbm.TriodosPhysics,
    N_total: int,
    evals_per_tick: int,
    p_idle_w: float,
    target_s: float,
    do_warmup: bool = True,
) -> Dict[str, object]:
    n_gpus = len(solvers)
    assert N_total % n_gpus == 0
    N_per = N_total // n_gpus
    dP = phys.dP_Pa
    P_c = 0.5 * dP
    inputs = [(0, 0), (0, 1), (1, 0), (1, 1)]
    empty_cache_all(n_gpus)

    for g in range(n_gpus):
        torch.cuda.reset_peak_memory_stats(g)

    def _run_one_input(a_bit: int, b_bit: int) -> Tuple[float, int]:
        p_ports = (a_bit * dP, b_bit * dP, 0.0)
        if n_gpus == 1:
            results = [solvers[0].run_batch(N_per, p_ports, max_steps=8000)]
        else:
            with ThreadPoolExecutor(max_workers=n_gpus) as ex:
                futs = [ex.submit(solvers[g].run_batch, N_per, p_ports, 8000) for g in range(n_gpus)]
                results = [f.result() for f in futs]
        p_ex = ((a_bit + b_bit) / 3.0) * dP
        expected_nand = 1 - a_bit * b_bit
        err_max = 0.0
        steps_ref = int(results[0]["steps"])
        for res in results:
            p_arr = res["p_node_center_Pa"]
            err_max = max(err_max, float(np.max(np.abs(p_arr - p_ex))) / dP)
            bits = (p_arr < P_c).astype(np.int64)
            if not np.all(bits == expected_nand):
                raise AssertionError(f"Fluid N={N_total} ({a_bit},{b_bit}) NAND mismatch!")
        if err_max >= 0.01:
            raise AssertionError(f"Fluid N={N_total} ({a_bit},{b_bit}) err {err_max*100:.3f}% >= 1% dP")
        return err_max, steps_ref

    if do_warmup:
        _ = _run_one_input(1, 0)
        sync_all_gpus(n_gpus)

    batched_runs = 0
    full_cycles = 0
    max_err_dP = 0.0
    total_lbm_steps = 0

    st = meter.start_window()
    t0 = time.perf_counter()
    while True:
        for a_bit, b_bit in inputs:
            err_m, steps_m = _run_one_input(a_bit, b_bit)
            max_err_dP = max(max_err_dP, err_m)
            total_lbm_steps += steps_m
            batched_runs += 1
        full_cycles += 1
        if time.perf_counter() - t0 >= target_s:
            break
    sync_all_gpus(n_gpus)
    w = meter.stop_window(st)

    peak_vram_mb = [torch.cuda.max_memory_allocated(g) / (1024.0 * 1024.0) for g in range(n_gpus)]
    empty_cache_all(n_gpus)

    dt = w["dt_s"]
    de_gross_j = w["dE_gross_J"]
    de_idle_j = p_idle_w * dt
    de_net_j = de_gross_j - de_idle_j
    total_settles = batched_runs * N_total
    j_per_run_net = de_net_j / batched_runs
    j_per_settle_net = de_net_j / total_settles
    return {
        "N": N_total,
        "N_per_gpu": N_per,
        "n_gpus": n_gpus,
        "total_fluid_nodes": N_total * solvers[0].n_fluid,
        "peak_vram_per_gpu_MB": peak_vram_mb,
        "batched_runs": batched_runs,
        "full_4input_cycles": full_cycles,
        "total_junction_settles": total_settles,
        "mean_lbm_steps_per_run": total_lbm_steps / float(batched_runs),
        "max_err_of_dP": max_err_dP,
        "dt_s": dt,
        "dE_gross_J": de_gross_j,
        "dE_idle_matched_J": de_idle_j,
        "dE_net_J": de_net_j,
        "power_gross_W": w["power_gross_W"],
        "power_per_gpu_W": w["power_per_gpu_W"],
        "power_net_W": de_net_j / dt,
        "settles_per_s": total_settles / dt,
        "J_per_run_net": j_per_run_net,
        "J_per_run_gross": de_gross_j / batched_runs,
        "J_per_4input_cycle_net": de_net_j / full_cycles,
        "J_per_settle_net": j_per_settle_net,
        "J_per_settle_gross": de_gross_j / total_settles,
        "J_per_fib_step_net": j_per_settle_net * evals_per_tick,
        "settles_per_J_net": total_settles / de_net_j,
        "fib_steps_per_J_net": (total_settles / de_net_j) / evals_per_tick,
        "temps_end_C": w["temps_end_C"],
    }


def main() -> None:
    n_gpus = torch.cuda.device_count()
    gpu_names = [torch.cuda.get_device_name(g) for g in range(n_gpus)]
    vram_gb = [torch.cuda.get_device_properties(g).total_memory / (1024.0 ** 3) for g in range(n_gpus)]
    driver_info = subprocess.run(["nvidia-smi", "--version"], capture_output=True, text=True).stdout.strip()
    print(f"=== Aquarius Upper-Ceiling Benchmark: {n_gpus}x {gpu_names[0]} ({vram_gb[0]:.2f} GiB/GPU) ===", flush=True)
    print(driver_info, flush=True)

    meter = MultiGPUNVMLMeter(n_gpus=n_gpus)
    print(f"Energy meter: {meter.method_name}", flush=True)

    spec = levelise.load_netlist(DATA_DIR / "fib_netlist.json")
    p1_levels = levelise.levelise_phase(spec, phi1=1, phi2=0)
    p2_levels = levelise.levelise_phase(spec, phi1=0, phi2=1)
    ops_p1 = levelise.compile_phase_ops(spec, p1_levels)
    ops_p2 = levelise.compile_phase_ops(spec, p2_levels)
    evals_per_tick = sum(len(l) for l in p1_levels) + sum(len(l) for l in p2_levels)

    lib = compile_ceiling_kernels(DATA_DIR / "kernels_ceiling.cu", Path.cwd())
    upload_netlist_all_gpus(lib, n_gpus, spec, ops_p1, ops_p2)

    phys = lbm.TriodosPhysics()
    mesh_3d_d8 = lbm.build_sparse_triodos_mesh(3, phys, cells_per_d=8)
    fluid_solvers = [
        batched_lbm.BatchedTriodosLBMSolver(mesh_3d_d8, phys, device=torch.device(f"cuda:{g}"))
        for g in range(n_gpus)
    ]

    # Thermal warmup across all GPUs (25s so T4s reach steady ~70 C operating state)
    print("Thermal warmup (25s)...", flush=True)
    w_as = [torch.zeros(1_048_576, dtype=torch.uint8, device=f"cuda:{g}") for g in range(n_gpus)]
    w_bs = [torch.ones(1_048_576, dtype=torch.uint8, device=f"cuda:{g}") for g in range(n_gpus)]
    tw0 = time.perf_counter()
    while time.perf_counter() - tw0 < 25.0:
        for g in range(n_gpus):
            assert lib.launch_fib_native_dev(g, w_as[g].data_ptr(), w_bs[g].data_ptr(), 1_048_576, 5_000_000) == 0
        sync_all_gpus(n_gpus)
    del w_as, w_bs
    empty_cache_all(n_gpus)

    # Measure idle baseline (32s)
    idle_initial = measure_idle_all(meter, n_gpus, target_s=32.0)
    p_idle_ref = idle_initial["power_gross_W"]
    print(f"Initial Idle ({n_gpus} GPUs): P_idle={p_idle_ref:.2f} W (per-GPU {[round(x,2) for x in idle_initial['power_per_gpu_W']]})", flush=True)

    # ------------------------------------------------------------------
    # 1. Climb Way 1 (Native) by doubling M from 2^21 until OOM
    # ------------------------------------------------------------------
    print("\n--- Climbing Way 1 (Native) ---", flush=True)
    w1_climb = []
    M = 2_097_152  # 2^21
    w1_max_M = None
    w1_stop_reason = None
    while M <= (1 << 35):
        try:
            r = run_native_multigpu(meter, lib, n_gpus, M, p_idle_ref, target_s=5.0)
            w1_climb.append(r)
            w1_max_M = M
            print(
                f"  Native M={M:>13,} ({M//n_gpus:>12,}/GPU, VRAM={r['vram_allocated_per_gpu_MB'][0]:7.1f} MB/GPU): "
                f"P={r['power_gross_W']:6.2f}W, J/mtick={r['J_per_machine_tick_net']:.3e}, cap={r['machine_ticks_per_J_net']:.3e}/J",
                flush=True,
            )
            M *= 2
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            w1_stop_reason = f"OOM at M={M:,} ({M//n_gpus:,}/GPU): {type(exc).__name__}: {str(exc).splitlines()[0]}"
            print(f"  Native STOPPED: {w1_stop_reason}", flush=True)
            empty_cache_all(n_gpus)
            break

    # ------------------------------------------------------------------
    # 2. Climb Way 2 (Junction) by doubling M from 2^21 until OOM
    # ------------------------------------------------------------------
    print("\n--- Climbing Way 2 (Junction) ---", flush=True)
    w2_climb = []
    M = 2_097_152  # 2^21
    w2_max_M = None
    w2_stop_reason = None
    while M <= (1 << 32):
        try:
            r = run_junction_multigpu(meter, lib, n_gpus, M, len(ops_p1), len(ops_p2), p_idle_ref, target_s=5.0)
            w2_climb.append(r)
            w2_max_M = M
            print(
                f"  Junction M={M:>11,} ({M//n_gpus:>10,}/GPU, VRAM={r['vram_allocated_per_gpu_MB'][0]:7.1f} MB/GPU): "
                f"P={r['power_gross_W']:6.2f}W, J/mtick={r['J_per_machine_tick_net']:.3e}, cap={r['machine_ticks_per_J_net']:.3e}/J, A10_err={r['a10_mismatches']}",
                flush=True,
            )
            M *= 2
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            w2_stop_reason = f"OOM at M={M:,} ({M//n_gpus:,}/GPU): {type(exc).__name__}: {str(exc).splitlines()[0]}"
            print(f"  Junction STOPPED: {w2_stop_reason}", flush=True)
            empty_cache_all(n_gpus)
            break

    # ------------------------------------------------------------------
    # 3. Climb Way 3 (Fluid d=8) by doubling N from 256*n_gpus until OOM or time > 1200s/cycle
    # ------------------------------------------------------------------
    print("\n--- Climbing Way 3 (Fluid 3D d=8) ---", flush=True)
    w3_climb = []
    N = 256 * n_gpus
    w3_max_N = None
    w3_stop_reason = None
    while N <= 32768:
        try:
            # 1 full 4-input cycle (settling all 4 inputs (0,0),(0,1),(1,0),(1,1) for all N junctions)
            r = run_fluid_multigpu(
                meter, fluid_solvers, phys, N, evals_per_tick, p_idle_ref,
                target_s=1.0, do_warmup=(N <= 512),
            )
            w3_climb.append(r)
            w3_max_N = N
            print(
                f"  Fluid N={N:>5d} ({N//n_gpus:>4d}/GPU, nodes={r['total_fluid_nodes']:>10,}, peakVRAM={r['peak_vram_per_gpu_MB'][0]:7.1f} MB/GPU): "
                f"dt={r['dt_s']:6.1f}s, P={r['power_gross_W']:6.2f}W, J/run={r['J_per_run_net']:8.2f}, J/settle={r['J_per_settle_net']:.4f}, err={r['max_err_of_dP']*100:.3f}%",
                flush=True,
            )
            if r["dt_s"] > 2400.0:
                w3_stop_reason = f"Time limit reached after N={N} (1 4-input cycle took {r['dt_s']:.1f}s; 2N would exceed ~4800s)"
                print(f"  Fluid STOPPED: {w3_stop_reason}", flush=True)
                break
            # Also check if 2*N would exceed VRAM immediately (if dt_s > 1200s, probe 2*N allocation/1-input first so we know if OOM or time stops 2*N)
            if r["dt_s"] > 1200.0:
                next_N = N * 2
                try:
                    # Probe whether 2*N even fits in VRAM for 1 step (catch OOM cleanly without waiting 65 min!)
                    _ = run_fluid_multigpu(
                        meter, fluid_solvers, phys, next_N, evals_per_tick, p_idle_ref,
                        target_s=0.0, do_warmup=False,
                    )
                except (torch.cuda.OutOfMemoryError, RuntimeError) as exc_next:
                    w3_stop_reason = f"OOM at N={next_N} ({next_N//n_gpus}/GPU): {type(exc_next).__name__}: {str(exc_next).splitlines()[0]}"
                    print(f"  Fluid STOPPED: {w3_stop_reason}", flush=True)
                    empty_cache_all(n_gpus)
                    break
                else:
                    w3_climb.append(_)
                    w3_max_N = next_N
                    w3_stop_reason = f"Time limit reached after N={next_N} (1 4-input cycle took {_['dt_s']:.1f}s)"
                    print(f"  Fluid N={next_N} COMPLETED and STOPPED by time: {w3_stop_reason}", flush=True)
                    break
            N *= 2
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            w3_stop_reason = f"OOM at N={N} ({N//n_gpus}/GPU): {type(exc).__name__}: {str(exc).splitlines()[0]}"
            print(f"  Fluid STOPPED: {w3_stop_reason}", flush=True)
            empty_cache_all(n_gpus)
            break

    # ------------------------------------------------------------------
    # 4. Run 3 Full Verified Repeats (>= 32s each) at the Ceiling for Way 1 & Way 2,
    #    and up to 3 Repeats for Way 3 (scaling with cycle time to stay within run time budget)
    # ------------------------------------------------------------------
    w3_climb_top = w3_climb[-1]
    w3_cycle_s = float(w3_climb_top["dt_s"])
    w3_n_extra = 3 if w3_cycle_s < 240.0 else (2 if w3_cycle_s < 600.0 else 0)
    print(f"\n=== Verified Repeats at Top Ceilings: Native M={w1_max_M:,}, Junction M={w2_max_M:,}, Fluid N={w3_max_N} (cycle={w3_cycle_s:.1f}s, extra_reps={w3_n_extra}) ===", flush=True)
    ceiling_repeats = []
    w3_ceiling_runs = []
    if w3_n_extra == 0:
        # Use the already-completed full 4-input cycle at N_max (which ran > 600s, >> 30s)
        w3_ceiling_runs.append(w3_climb_top)
    elif w3_n_extra == 2:
        # Include the climb cycle + 2 additional repeats = 3 total verified 4-input cycles at N_max
        w3_ceiling_runs.append(w3_climb_top)

    for rep in range(1, 4):
        print(f"\n--- Ceiling Repeat {rep}/3 ---", flush=True)
        idle_r = measure_idle_all(meter, n_gpus, target_s=32.0)
        p_idle = idle_r["power_gross_W"]
        print(f"  Idle: P={p_idle:.2f} W", flush=True)

        w1_r = run_native_multigpu(meter, lib, n_gpus, w1_max_M, p_idle, target_s=32.0)
        print(f"  Way 1 Ceiling M={w1_max_M:,}: dt={w1_r['dt_s']:.1f}s, P={w1_r['power_gross_W']:.2f}W, J/btick={w1_r['J_per_batch_tick_net']:.4e}, J/mtick={w1_r['J_per_machine_tick_net']:.4e}, cap={w1_r['machine_ticks_per_J_net']:.4e}/J", flush=True)

        w2_r = run_junction_multigpu(meter, lib, n_gpus, w2_max_M, len(ops_p1), len(ops_p2), p_idle, target_s=32.0)
        print(f"  Way 2 Ceiling M={w2_max_M:,}: dt={w2_r['dt_s']:.1f}s, P={w2_r['power_gross_W']:.2f}W, J/btick={w2_r['J_per_batch_tick_net']:.4e}, J/mtick={w2_r['J_per_machine_tick_net']:.4e}, cap={w2_r['machine_ticks_per_J_net']:.4e}/J", flush=True)

        w3_r = None
        if rep <= w3_n_extra:
            w3_r = run_fluid_multigpu(
                meter, fluid_solvers, phys, w3_max_N, evals_per_tick, p_idle,
                target_s=32.0, do_warmup=(rep == 1 and w3_max_N <= 512),
            )
            w3_ceiling_runs.append(w3_r)
            print(f"  Way 3 Ceiling N={w3_max_N}: dt={w3_r['dt_s']:.1f}s, P={w3_r['power_gross_W']:.2f}W, J/run={w3_r['J_per_run_net']:.2f}, J/settle={w3_r['J_per_settle_net']:.4f}, cap={w3_r['settles_per_J_net']:.4f} settles/J", flush=True)

        ceiling_repeats.append({
            "repeat": rep,
            "idle": idle_r,
            "way1_ceiling": w1_r,
            "way2_ceiling": w2_r,
            "way3_ceiling": w3_r,
        })

    meter.close()

    out = {
        "n_gpus": n_gpus,
        "gpu_names": gpu_names,
        "vram_per_gpu_GiB": vram_gb,
        "total_vram_GiB": sum(vram_gb),
        "driver_info": driver_info,
        "torch_version": torch.__version__,
        "cuda_capability": list(torch.cuda.get_device_capability(0)),
        "energy_method": meter.method_name,
        "netlist_evals_per_tick": evals_per_tick,
        "idle_initial": idle_initial,
        "idle_ceiling_repeats_W": stats([r["idle"]["power_gross_W"] for r in ceiling_repeats]),
        "way1_native": {
            "max_M": w1_max_M,
            "stop_reason": w1_stop_reason,
            "climb": w1_climb,
            "ceiling_J_per_batch_tick_net": stats([r["way1_ceiling"]["J_per_batch_tick_net"] for r in ceiling_repeats]),
            "ceiling_J_per_machine_tick_net": stats([r["way1_ceiling"]["J_per_machine_tick_net"] for r in ceiling_repeats]),
            "ceiling_machine_ticks_per_J_net": stats([r["way1_ceiling"]["machine_ticks_per_J_net"] for r in ceiling_repeats]),
            "ceiling_power_gross_W": stats([r["way1_ceiling"]["power_gross_W"] for r in ceiling_repeats]),
            "ceiling_machine_ticks_per_s": stats([r["way1_ceiling"]["machine_ticks_per_s"] for r in ceiling_repeats]),
        },
        "way2_junction": {
            "max_M": w2_max_M,
            "stop_reason": w2_stop_reason,
            "climb": w2_climb,
            "ceiling_J_per_batch_tick_net": stats([r["way2_ceiling"]["J_per_batch_tick_net"] for r in ceiling_repeats]),
            "ceiling_J_per_machine_tick_net": stats([r["way2_ceiling"]["J_per_machine_tick_net"] for r in ceiling_repeats]),
            "ceiling_machine_ticks_per_J_net": stats([r["way2_ceiling"]["machine_ticks_per_J_net"] for r in ceiling_repeats]),
            "ceiling_power_gross_W": stats([r["way2_ceiling"]["power_gross_W"] for r in ceiling_repeats]),
            "ceiling_machine_ticks_per_s": stats([r["way2_ceiling"]["machine_ticks_per_s"] for r in ceiling_repeats]),
        },
        "way3_fluid_d8": {
            "max_N": w3_max_N,
            "stop_reason": w3_stop_reason,
            "n_ceiling_repeats": len(w3_ceiling_runs),
            "climb": w3_climb,
            "ceiling_J_per_run_net": stats([r["J_per_run_net"] for r in w3_ceiling_runs]),
            "ceiling_J_per_4input_cycle_net": stats([r["J_per_4input_cycle_net"] for r in w3_ceiling_runs]),
            "ceiling_J_per_settle_net": stats([r["J_per_settle_net"] for r in w3_ceiling_runs]),
            "ceiling_J_per_fib_step_net": stats([r["J_per_fib_step_net"] for r in w3_ceiling_runs]),
            "ceiling_settles_per_J_net": stats([r["settles_per_J_net"] for r in w3_ceiling_runs]),
            "ceiling_fib_steps_per_J_net": stats([r["fib_steps_per_J_net"] for r in w3_ceiling_runs]),
            "ceiling_power_gross_W": stats([r["power_gross_W"] for r in w3_ceiling_runs]),
            "ceiling_settles_per_s": stats([r["settles_per_s"] for r in w3_ceiling_runs]),
            "ceiling_runs": w3_ceiling_runs,
        },
        "ceiling_repeats": ceiling_repeats,
    }

    out_path = Path.cwd() / "ceiling_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDONE: wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
