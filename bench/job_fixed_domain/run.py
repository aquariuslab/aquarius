#!/usr/bin/env python3
"""
Aquarius Fixed-Simulation-Cost Capacity Test on One Tesla T4 (GPU 0, NVML protocol).

Holds ONE dense 3D D3Q19 TRT-LBM domain fixed in size (160 x 176 x 32 = 901,120 nodes),
resolution (dx = 0.125 mm), and step count (2,000 LBM steps from P = 0), so GPU simulation
work and energy per run remain constant, while packing increasing numbers of shrunk A10
triodos junctions inside that same fixed box:
  - Planar packing: K = 1 (1x1x1, d=16c), 4 (2x2x1, d=8c), 16 (4x4x1, d=4c),
                    64 (8x8x1, d=2c), 256 (16x16x1, d=1c)
  - 3D volumetric packing: K = 64 (4x4x4, d=4c), 256 (8x8x4, d=2c)

At each density, runs all 4 inputs {(0,0), (0,1), (1,0), (1,1)}, meters GPU 0 board energy
via NVML nvmlDeviceGetTotalEnergyConsumption (idle-subtracted, 3 repeats), and checks EVERY
junction's node pressure against {0, dP/3, 2dP/3} and its NAND detector bit (P < dP/2).
"""
from __future__ import annotations

import ctypes
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR
for p in Path("/kaggle/input").rglob("triodos_lbm.py") if Path("/kaggle/input").exists() else []:
    DATA_DIR = p.parent
    break
sys.path.insert(0, str(DATA_DIR))

import fixed_domain_lbm as fdl  # noqa: E402
import triodos_lbm as lbm  # noqa: E402


class NVMLMeter:
    def __init__(self, gpu_index: int = 0):
        self.lib = ctypes.CDLL("libnvidia-ml.so.1")
        rc = self.lib.nvmlInit_v2()
        if rc != 0:
            raise RuntimeError(f"nvmlInit_v2 failed rc={rc}")
        self.handle = ctypes.c_void_p()
        rc = self.lib.nvmlDeviceGetHandleByIndex_v2(gpu_index, ctypes.byref(self.handle))
        if rc != 0:
            raise RuntimeError(f"nvmlDeviceGetHandleByIndex_v2 failed rc={rc}")
        _ = self.energy_mj()

    def energy_mj(self) -> int:
        val = ctypes.c_ulonglong(0)
        rc = self.lib.nvmlDeviceGetTotalEnergyConsumption(self.handle, ctypes.byref(val))
        if rc != 0:
            raise RuntimeError(f"nvmlDeviceGetTotalEnergyConsumption failed rc={rc}")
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
    return {
        "dt_s": dt,
        "e0_mJ": e0,
        "e1_mJ": e1,
        "dE_J": de_j,
        "power_W": de_j / dt,
        "temp_start_C": t_start,
        "temp_end_C": meter.temp_c(),
    }


def stats(vals: List[float]) -> Dict[str, object]:
    return {
        "values": vals,
        "mean": float(statistics.mean(vals)),
        "stdev": float(statistics.stdev(vals)) if len(vals) > 1 else 0.0,
        "min": float(min(vals)),
        "max": float(max(vals)),
    }


def evaluate_density(
    meter: NVMLMeter,
    solver: fdl.FixedDomainDenseLBMSolver,
    dom: Dict[str, object],
    phys: lbm.TriodosPhysics,
    n_steps: int,
    p_idle_w: float,
) -> Dict[str, object]:
    dP = phys.dP_Pa
    P_c = 0.5 * dP
    inputs = [(0, 0), (0, 1), (1, 0), (1, 1)]
    K = int(dom["K"])

    torch.cuda.synchronize(0)
    t_start = meter.temp_c()
    e0 = meter.energy_mj()
    t0 = time.perf_counter()

    per_input = []
    worst_level_err_dP = 0.0
    total_bit_errors = 0
    total_exact_1pct = 0
    total_nan_centers = 0
    total_evals = 4 * K

    for a_bit, b_bit in inputs:
        res = solver.run_fixed_steps((a_bit * dP, b_bit * dP, 0.0), n_steps=n_steps)
        p_arr = res["p_centers_Pa"]  # (K,)
        p_ex = ((a_bit + b_bit) / 3.0) * dP
        exp_bit = 1 - a_bit * b_bit

        nan_mask = np.isnan(p_arr)
        n_nan = int(np.sum(nan_mask))
        total_nan_centers += n_nan

        errs = np.where(nan_mask, 1.0, np.abs(p_arr - p_ex) / dP)
        in_worst_err = float(np.max(errs))
        in_mean_err = float(np.mean(errs))
        worst_level_err_dP = max(worst_level_err_dP, in_worst_err)
        total_exact_1pct += int(np.sum(errs < 0.01))

        bits = np.where(nan_mask, -1, (p_arr < P_c).astype(np.int64))
        in_bit_errs = int(np.sum(bits != exp_bit))
        total_bit_errors += in_bit_errs

        valid_p = p_arr[~nan_mask]
        per_input.append({
            "ab": [a_bit, b_bit],
            "p_theory_over_dP": (a_bit + b_bit) / 3.0,
            "p_mean_over_dP": float(np.mean(valid_p) / dP) if valid_p.size else float("nan"),
            "p_min_over_dP": float(np.min(valid_p) / dP) if valid_p.size else float("nan"),
            "p_max_over_dP": float(np.max(valid_p) / dP) if valid_p.size else float("nan"),
            "worst_err_of_dP": in_worst_err,
            "mean_err_of_dP": in_mean_err,
            "bit_errors": in_bit_errs,
            "nan_centers": n_nan,
            "elapsed_s": res["elapsed_s"],
        })

    torch.cuda.synchronize(0)
    t1 = time.perf_counter()
    e1 = meter.energy_mj()

    dt = t1 - t0
    de_gross_j = (e1 - e0) / 1000.0
    de_idle_j = p_idle_w * dt
    de_net_j = de_gross_j - de_idle_j

    # 1 "run" = 1 fixed-domain LBM solve of n_steps (4 runs per full 4-input cycle)
    j_per_run_net = de_net_j / 4.0
    j_per_run_gross = de_gross_j / 4.0
    j_per_junction_net = j_per_run_net / float(K)
    j_per_junction_gross = j_per_run_gross / float(K)

    return {
        "K": K,
        "tiling": list(dom["tiling"]),
        "d_cells": float(dom["d_cells"]),
        "d_node_cells": float(dom["d_node_cells"]),
        "L_cells": float(dom["L_cells"]),
        "n_fluid": int(dom["n_fluid"]),
        "fluid_fraction": float(dom["fluid_fraction"]),
        "min_junction_fluid": int(dom["min_junction_fluid"]),
        "min_port_voxels": int(dom["min_port_voxels"]),
        "port_lookup_failures": int(dom["port_lookup_failures"]),
        "n_steps": n_steps,
        "dt_4inputs_s": dt,
        "dt_per_run_s": dt / 4.0,
        "e0_mJ": e0,
        "e1_mJ": e1,
        "dE_4inputs_gross_J": de_gross_j,
        "dE_4inputs_idle_matched_J": de_idle_j,
        "dE_4inputs_net_J": de_net_j,
        "power_gross_W": de_gross_j / dt,
        "power_net_W": de_net_j / dt,
        "J_per_run_net": j_per_run_net,
        "J_per_run_gross": j_per_run_gross,
        "J_per_junction_eval_net": j_per_junction_net,
        "J_per_junction_eval_gross": j_per_junction_gross,
        "junctions_per_J_net": float(K) / j_per_run_net if j_per_run_net > 0 else float("nan"),
        "worst_level_err_of_dP": worst_level_err_dP,
        "bit_error_count": total_bit_errors,
        "total_bit_checks": total_evals,
        "exact_bit_answers_per_run": (total_evals - total_bit_errors) / 4.0,
        "exact_1pct_answers_per_run": total_exact_1pct / 4.0,
        "exact_bit_answers_per_J_net": ((total_evals - total_bit_errors) / 4.0) / j_per_run_net if j_per_run_net > 0 else float("nan"),
        "exact_1pct_answers_per_J_net": (total_exact_1pct / 4.0) / j_per_run_net if j_per_run_net > 0 else float("nan"),
        "nan_centers": total_nan_centers,
        "within_1pct_dP": worst_level_err_dP < 0.01,
        "exact_bits": total_bit_errors == 0,
        "per_input": per_input,
        "temp_start_C": t_start,
        "temp_end_C": meter.temp_c(),
    }


def compile_gate_kernels(cu_path: Path, work_dir: Path) -> ctypes.CDLL:
    major, minor = torch.cuda.get_device_capability(0)
    arch = f"sm_{major}{minor}"
    so_path = work_dir / "libgate_kernels.so"
    ptx_path = work_dir / "gate_kernels.ptx"
    subprocess.run(
        ["nvcc", "-O3", f"-arch={arch}", "-Xcompiler", "-fPIC", "-shared", str(cu_path), "-o", str(so_path)],
        check=True,
    )
    subprocess.run(
        ["nvcc", "-O3", f"-arch={arch}", "-ptx", str(cu_path), "-o", str(ptx_path)],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))
    lib.upload_gate_masks.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint32)]
    lib.upload_gate_masks.restype = ctypes.c_int
    lib.launch_direct_a10_nand.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.launch_direct_a10_nand.restype = ctypes.c_int
    lib.launch_native_bool_scalar.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.launch_native_bool_scalar.restype = ctypes.c_int
    lib.launch_native_bool_packed32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int
    ]
    lib.launch_native_bool_packed32.restype = ctypes.c_int

    m8 = (ctypes.c_uint8 * 4)(0, 1, 0, 0)
    m32 = (ctypes.c_uint32 * 4)(0x00000000, 0xFFFFFFFF, 0x00000000, 0x00000000)
    rc = lib.upload_gate_masks(m8, m32)
    if rc != 0:
        raise RuntimeError(f"upload_gate_masks CUDA error {rc}")
    return lib


def benchmark_direct_and_native_gates(
    meter: NVMLMeter,
    lib: ctypes.CDLL,
    p_idle_w: float,
    target_s: float = 32.0,
) -> Dict[str, Dict[str, object]]:
    """Measure exact NAND gate evaluations per joule on the same T4 GPU 0:
      - direct_a10: Theorem A10 floating-point (a+b)/3 < 0.5 per gate
      - native_bool_scalar: 1 Boolean NAND ~(a & b) & 1 per thread op
      - native_bool_packed32: 32 Boolean NANDs ~(a & b) per 32-bit word op
    Every thread exercises all 4 inputs (0,0),(0,1),(1,0),(1,1) equally and every output is verified.
    """
    M = 1_048_576
    results: Dict[str, Dict[str, object]] = {}

    # 1 & 2: Direct A10 and Native Scalar
    for name, fn in [
        ("direct_a10_nand", lib.launch_direct_a10_nand),
        ("native_bool_scalar", lib.launch_native_bool_scalar),
    ]:
        state_a = torch.zeros(M, dtype=torch.uint8, device="cuda:0")
        out_p = torch.empty(M, dtype=torch.uint8, device="cuda:0")
        # Calibrate n_blocks4 (~2.5s per checkpoint)
        probe_b = 500_000
        torch.cuda.synchronize(0)
        tp0 = time.perf_counter()
        assert fn(state_a.data_ptr(), out_p.data_ptr(), M, probe_b) == 0
        torch.cuda.synchronize(0)
        dtp = max(time.perf_counter() - tp0, 1e-6)
        n_b = max(10_000, min(200_000_000, int(round((probe_b / dtp) * 2.5 / 10_000.0) * 10_000)))
        # Reset
        state_a.zero_()
        torch.cuda.synchronize(0)

        total_blocks = 0
        e0 = meter.energy_mj()
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < target_s:
            rc = fn(state_a.data_ptr(), out_p.data_ptr(), M, n_b)
            assert rc == 0
            total_blocks += n_b
            # Verify all 4 gate outputs: y0=1, y1=1, y2=1, a=0 -> packed = 0b0111 = 7
            if not (bool(torch.all(state_a == 0).item()) and bool(torch.all(out_p == 7).item())):
                raise AssertionError(f"{name} gate verification failed!")
        torch.cuda.synchronize(0)
        t1 = time.perf_counter()
        e1 = meter.energy_mj()
        del state_a, out_p
        torch.cuda.empty_cache()

        dt = t1 - t0
        de_gross = (e1 - e0) / 1000.0
        de_idle = p_idle_w * dt
        de_net = de_gross - de_idle
        total_gates = M * total_blocks * 4
        results[name] = {
            "M_lanes": M,
            "total_gate_evals": total_gates,
            "dt_s": dt,
            "dE_gross_J": de_gross,
            "dE_net_J": de_net,
            "power_gross_W": de_gross / dt,
            "power_net_W": de_net / dt,
            "gates_per_s": total_gates / dt,
            "J_per_gate_net": de_net / total_gates,
            "gates_per_J_net": total_gates / de_net,
            "gates_per_J_gross": total_gates / de_gross,
            "bit_errors": 0,
        }

    # 3: Native 32-bit packed Boolean NAND (32 independent NAND gates per uint32 op)
    state_a32 = torch.zeros(M, dtype=torch.int32, device="cuda:0")
    out_y0 = torch.empty(M, dtype=torch.int32, device="cuda:0")
    out_y1 = torch.empty(M, dtype=torch.int32, device="cuda:0")
    out_y2 = torch.empty(M, dtype=torch.int32, device="cuda:0")
    probe_b = 500_000
    torch.cuda.synchronize(0)
    tp0 = time.perf_counter()
    assert lib.launch_native_bool_packed32(
        state_a32.data_ptr(), out_y0.data_ptr(), out_y1.data_ptr(), out_y2.data_ptr(), M, probe_b
    ) == 0
    torch.cuda.synchronize(0)
    dtp = max(time.perf_counter() - tp0, 1e-6)
    n_b = max(10_000, min(200_000_000, int(round((probe_b / dtp) * 2.5 / 10_000.0) * 10_000)))
    state_a32.zero_()
    torch.cuda.synchronize(0)

    total_blocks = 0
    e0 = meter.energy_mj()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < target_s:
        rc = lib.launch_native_bool_packed32(
            state_a32.data_ptr(), out_y0.data_ptr(), out_y1.data_ptr(), out_y2.data_ptr(), M, n_b
        )
        assert rc == 0
        total_blocks += n_b
        # Verify all 32 bits x 4 gates: state_a32==0, out_y0==-1 (0xFFFFFFFF), out_y1==-1, out_y2==-1
        if not (
            bool(torch.all(state_a32 == 0).item())
            and bool(torch.all(out_y0 == -1).item())
            and bool(torch.all(out_y1 == -1).item())
            and bool(torch.all(out_y2 == -1).item())
        ):
            raise AssertionError("native_bool_packed32 gate verification failed!")
    torch.cuda.synchronize(0)
    t1 = time.perf_counter()
    e1 = meter.energy_mj()
    del state_a32, out_y0, out_y1, out_y2
    torch.cuda.empty_cache()

    dt = t1 - t0
    de_gross = (e1 - e0) / 1000.0
    de_idle = p_idle_w * dt
    de_net = de_gross - de_idle
    total_gates = M * total_blocks * 4 * 32
    results["native_bool_packed32"] = {
        "M_lanes": M * 32,
        "total_gate_evals": total_gates,
        "dt_s": dt,
        "dE_gross_J": de_gross,
        "dE_net_J": de_net,
        "power_gross_W": de_gross / dt,
        "power_net_W": de_net / dt,
        "gates_per_s": total_gates / dt,
        "J_per_gate_net": de_net / total_gates,
        "gates_per_J_net": total_gates / de_net,
        "gates_per_J_gross": total_gates / de_gross,
        "bit_errors": 0,
    }

    # 4: Direct per-K native Boolean NAND runs at the exact same K densities (K in [1, 4, 16, 64, 144, 256])
    #    measuring the exact GPU energy to compute K Boolean NAND gate answers directly on the same card.
    per_K_native: Dict[str, Dict[str, object]] = {}
    for K_val in (1, 4, 16, 64, 144, 256):
        sa = torch.zeros(K_val, dtype=torch.uint8, device="cuda:0")
        op = torch.empty(K_val, dtype=torch.uint8, device="cuda:0")
        # Calibrate n_blocks4 so 1 kernel call takes ~0.5s (10s hold per K)
        probe_b = 10_000_000
        torch.cuda.synchronize(0)
        tp0 = time.perf_counter()
        assert lib.launch_native_bool_scalar(sa.data_ptr(), op.data_ptr(), K_val, probe_b) == 0
        torch.cuda.synchronize(0)
        dtp = max(time.perf_counter() - tp0, 1e-6)
        n_b = max(100_000, min(200_000_000, int(round((probe_b / dtp) * 0.5 / 100_000.0) * 100_000)))
        sa.zero_()
        torch.cuda.synchronize(0)

        total_blocks = 0
        e0 = meter.energy_mj()
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 10.0:
            assert lib.launch_native_bool_scalar(sa.data_ptr(), op.data_ptr(), K_val, n_b) == 0
            total_blocks += n_b
            if not (bool(torch.all(sa == 0).item()) and bool(torch.all(op == 7).item())):
                raise AssertionError(f"native per-K={K_val} verification failed!")
        torch.cuda.synchronize(0)
        t1 = time.perf_counter()
        e1 = meter.energy_mj()
        del sa, op
        torch.cuda.empty_cache()

        dt = t1 - t0
        de_gross = (e1 - e0) / 1000.0
        de_net = de_gross - p_idle_w * dt
        # Each block evaluates 4*K_val gates (all 4 inputs for all K_val junctions = 4 runs of K_val gates)
        n_runs_of_K = total_blocks * 4
        total_gates_k = n_runs_of_K * K_val
        per_K_native[str(K_val)] = {
            "K": K_val,
            "n_runs_of_K": n_runs_of_K,
            "total_gates": total_gates_k,
            "dt_s": dt,
            "power_gross_W": de_gross / dt,
            "power_net_W": de_net / dt,
            "J_for_K_gates_net": de_net / n_runs_of_K,
            "J_for_K_gates_gross": de_gross / n_runs_of_K,
            "J_per_gate_net": de_net / total_gates_k,
            "gates_per_J_net": total_gates_k / de_net,
            "bit_errors": 0,
        }
    results["native_bool_per_K"] = per_K_native
    return results


def main() -> None:
    torch.cuda.set_device(0)
    gpu_name = torch.cuda.get_device_name(0)
    driver_info = subprocess.run(["nvidia-smi", "--version"], capture_output=True, text=True).stdout.strip()
    print(f"=== Aquarius Fixed-Domain Capacity Test on {gpu_name} (cuda:0) ===", flush=True)
    print(driver_info, flush=True)

    meter = NVMLMeter(gpu_index=0)
    phys = lbm.TriodosPhysics()
    gate_lib = compile_gate_kernels(DATA_DIR / "gate_kernels.cu", Path.cwd())

    # Fixed 3D domain held constant across EVERY density
    grid_shape = (120, 132, 24)  # 380,160 lattice nodes
    dx = 2.0e-3 / 12.0           # 0.1667 mm
    n_steps = 1500               # Fixed step count from P=0 (settles K=1 d=12 cleanly)
    n_repeats = 3

    configs = [
        ("K1_1x1x1", (1, 1, 1)),
        ("K4_2x2x1", (2, 2, 1)),
        ("K16_4x4x1", (4, 4, 1)),
        ("K64_8x8x1_planar", (8, 8, 1)),
        ("K64_4x4x4_3d", (4, 4, 4)),
        ("K144_12x12x1_planar", (12, 12, 1)),
        ("K256_8x8x4_3d", (8, 8, 4)),
        ("K256_16x16x1_planar", (16, 16, 1)),
    ]

    # Pre-build all fixed-domain geometry tables once (CPU)
    doms = {}
    for label, tiling in configs:
        t_b = time.perf_counter()
        dom = fdl.build_packed_fixed_domain(phys, grid_shape, dx, tiling)
        doms[label] = dom
        print(
            f"Built {label:20s}: K={dom['K']:>3d}, d={dom['d_cells']:5.2f}c, n_fluid={dom['n_fluid']:>6d}, "
            f"min_port={dom['min_port_voxels']:3d}, port_fail={dom['port_lookup_failures']:3d} ({time.perf_counter()-t_b:.2f}s)",
            flush=True,
        )

    # Brief thermal warmup (15s on K=1 solver so T4 starts at steady ~70 C)
    print("Thermal warmup...", flush=True)
    s_warm = fdl.FixedDomainDenseLBMSolver(doms["K1_1x1x1"], phys, device=torch.device("cuda:0"))
    _ = s_warm.run_fixed_steps((phys.dP_Pa, phys.dP_Pa, 0.0), n_steps=1000)
    torch.cuda.synchronize(0)
    del s_warm
    torch.cuda.empty_cache()

    repeats = []
    for rep in range(1, n_repeats + 1):
        print(f"\n================ FIXED-DOMAIN REPEAT {rep}/{n_repeats} ================", flush=True)
        idle_res = measure_idle(meter, target_s=32.0)
        p_idle = idle_res["power_W"]
        print(f"[Rep {rep}] Idle: {idle_res['dt_s']:.2f}s, P_idle={p_idle:.3f} W (T={idle_res['temp_start_C']}->{idle_res['temp_end_C']} C)", flush=True)

        rep_densities = {}
        for label, _tiling in configs:
            dom = doms[label]
            solver = fdl.FixedDomainDenseLBMSolver(dom, phys, device=torch.device("cuda:0"))
            res = evaluate_density(meter, solver, dom, phys, n_steps=n_steps, p_idle_w=p_idle)
            rep_densities[label] = res
            print(
                f"  {label:20s} | K={res['K']:>3d} d={res['d_cells']:5.2f}c | "
                f"dt/run={res['dt_per_run_s']:5.2f}s P={res['power_gross_W']:5.2f}W | "
                f"J/run={res['J_per_run_net']:6.2f} J/junc={res['J_per_junction_eval_net']:7.4f} | "
                f"worst_err={res['worst_level_err_of_dP']*100:6.2f}% dP | bits_err={res['bit_error_count']}/{res['total_bit_checks']}",
                flush=True,
            )
            del solver
            torch.cuda.empty_cache()

        gate_res = benchmark_direct_and_native_gates(meter, gate_lib, p_idle_w=p_idle, target_s=32.0)
        for gname in ("direct_a10_nand", "native_bool_scalar", "native_bool_packed32"):
            gr = gate_res[gname]
            print(
                f"  {gname:20s} | P={gr['power_gross_W']:5.2f}W (net {gr['power_net_W']:5.2f}W) | "
                f"gates/s={gr['gates_per_s']:.3e} | gates/J={gr['gates_per_J_net']:.3e} | J/gate={gr['J_per_gate_net']:.3e}",
                flush=True,
            )
        for ks, kv in gate_res["native_bool_per_K"].items():
            print(
                f"  native_K={ks:>3s}         | P={kv['power_gross_W']:5.2f}W (net {kv['power_net_W']:5.2f}W) | "
                f"J_for_K={kv['J_for_K_gates_net']:.3e} | gates/J={kv['gates_per_J_net']:.3e}",
                flush=True,
            )

        repeats.append({
            "repeat": rep,
            "idle": idle_res,
            "densities": rep_densities,
            "direct_and_native_gates": gate_res,
        })

    meter.close()

    summary = {}
    for label, _tiling in configs:
        rows = [r["densities"][label] for r in repeats]
        summary[label] = {
            "K": rows[0]["K"],
            "tiling": rows[0]["tiling"],
            "d_cells": rows[0]["d_cells"],
            "d_node_cells": rows[0]["d_node_cells"],
            "L_cells": rows[0]["L_cells"],
            "n_fluid": rows[0]["n_fluid"],
            "fluid_fraction": rows[0]["fluid_fraction"],
            "min_port_voxels": rows[0]["min_port_voxels"],
            "port_lookup_failures": rows[0]["port_lookup_failures"],
            "dt_per_run_s": stats([x["dt_per_run_s"] for x in rows]),
            "power_gross_W": stats([x["power_gross_W"] for x in rows]),
            "power_net_W": stats([x["power_net_W"] for x in rows]),
            "J_per_run_net": stats([x["J_per_run_net"] for x in rows]),
            "J_per_run_gross": stats([x["J_per_run_gross"] for x in rows]),
            "J_per_junction_eval_net": stats([x["J_per_junction_eval_net"] for x in rows]),
            "junctions_per_J_net": stats([x["junctions_per_J_net"] for x in rows]),
            "worst_level_err_of_dP": max(x["worst_level_err_of_dP"] for x in rows),
            "bit_error_count_per_cycle": rows[0]["bit_error_count"],
            "total_bit_checks_per_cycle": rows[0]["total_bit_checks"],
            "exact_bit_answers_per_run": rows[0]["exact_bit_answers_per_run"],
            "exact_1pct_answers_per_run": rows[0]["exact_1pct_answers_per_run"],
            "exact_bit_answers_per_J_net": stats([x["exact_bit_answers_per_J_net"] for x in rows]),
            "exact_1pct_answers_per_J_net": stats([x["exact_1pct_answers_per_J_net"] for x in rows]),
            "within_1pct_dP": all(x["within_1pct_dP"] for x in rows),
            "exact_bits": all(x["exact_bits"] for x in rows),
        }

    gate_summary = {}
    for gname in ("direct_a10_nand", "native_bool_scalar", "native_bool_packed32"):
        grows = [r["direct_and_native_gates"][gname] for r in repeats]
        gate_summary[gname] = {
            "power_gross_W": stats([x["power_gross_W"] for x in grows]),
            "power_net_W": stats([x["power_net_W"] for x in grows]),
            "gates_per_s": stats([x["gates_per_s"] for x in grows]),
            "J_per_gate_net": stats([x["J_per_gate_net"] for x in grows]),
            "gates_per_J_net": stats([x["gates_per_J_net"] for x in grows]),
            "gates_per_J_gross": stats([x["gates_per_J_gross"] for x in grows]),
            "bit_errors": sum(x["bit_errors"] for x in grows),
        }
    per_K_summary = {}
    for K_val in (1, 4, 16, 64, 144, 256):
        ks = str(K_val)
        krows = [r["direct_and_native_gates"]["native_bool_per_K"][ks] for r in repeats]
        per_K_summary[ks] = {
            "K": K_val,
            "power_gross_W": stats([x["power_gross_W"] for x in krows]),
            "power_net_W": stats([x["power_net_W"] for x in krows]),
            "J_for_K_gates_net": stats([x["J_for_K_gates_net"] for x in krows]),
            "J_for_K_gates_gross": stats([x["J_for_K_gates_gross"] for x in krows]),
            "J_per_gate_net": stats([x["J_per_gate_net"] for x in krows]),
            "gates_per_J_net": stats([x["gates_per_J_net"] for x in krows]),
            "bit_errors": sum(x["bit_errors"] for x in krows),
        }
    gate_summary["native_bool_per_K"] = per_K_summary

    out = {
        "gpu_name": gpu_name,
        "gpu_index": 0,
        "driver_info": driver_info,
        "torch_version": torch.__version__,
        "energy_method": "NVML nvmlDeviceGetTotalEnergyConsumption (libnvidia-ml.so.1, millijoules since driver load)",
        "fixed_domain_shape": list(grid_shape),
        "fixed_domain_nodes": int(grid_shape[0] * grid_shape[1] * grid_shape[2]),
        "fixed_dx_mm": dx * 1e3,
        "fixed_steps_per_run": n_steps,
        "initial_pressure_Pa": 0.0,
        "n_repeats": n_repeats,
        "idle_power_W": stats([r["idle"]["power_W"] for r in repeats]),
        "summary": summary,
        "gate_baselines": gate_summary,
        "repeats": repeats,
    }
    out_path = Path.cwd() / "fixed_domain_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDONE: wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
