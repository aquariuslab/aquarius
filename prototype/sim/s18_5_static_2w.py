#!/usr/bin/env python3
"""
Section 18.5: Itemized Breakdown and Physical Floor of the Fixed 2 W/L Static Power Budget.

Itemizes every peripheral subsystem inside the 2.0 W per litre integrated getter-sealed
module of Section 16.4:
  1. Master acoustic reference oscillator & PLL (clock + 2*omega_0 phase lock)
  2. Resonant flexure clock & 2*omega_0 pump driver amplifier (quiescent bias)
  3. 64-channel boundary optical readout transceivers (lasers, photodetectors, TIAs)
  4. 64-channel boundary control-bit actuator drivers & input transducers
  5. Thermal/temperature sensor & clock-tracking servo (getter-sealed vacuum shell)
  6. Digital host interface, sequencing state machine & DC-DC regulation overhead

Derives the physical floor per item (total floor = 33.0 mW/L) and computes exact
gross ops/J against static power P_static in {1 mW, 33 mW (floor), 0.1 W, 0.5 W,
2.0 W, 20.0 W, 100 W} for the smallest valid exact arrays of Section 18.3:
  - Mercury a = 3 um (smallest valid continuum Hg cell, P_dyn = 1.44 W)
  - n-Pentane a = 3 um (smallest valid bus-practical transparent cell, P_dyn = 1.38 W, P_bus = 23.1 W)
  - n-Pentane a = 1 um (absolute continuum transparent floor, P_dyn = 181 W)
  - Mercury a = 10 um (low-bus-power Hg array, P_dyn = 8.75 mW)

Outputs: data/s18_5_static_2w.json
"""

from __future__ import annotations

import json
import os
from typing import Dict, List


def main() -> None:
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    s18_3_path = os.path.join(repo, "data", "s18_3_micrometre_exact.json")
    out_path = os.path.join(repo, "data", "s18_5_static_2w.json")

    s18_3 = json.load(open(s18_3_path))
    rows_18_3 = {(r["fluid"], r["a_um"]): r for r in s18_3["part2_neckless_exact_cells"]}

    # Itemized 2.000 W/L integrated static budget & physical floor per item
    items = [
        {
            "item": "Master reference oscillator & PLL",
            "powers": "Phase-locked clock f_gate and 2*omega_0 pump reference (sigma_phi < 0.5 deg)",
            "budget_2W_mW": 250.0,
            "budget_20W_mW": 1500.0,
            "floor_mW": 1.2,
            "floor_basis": "MEMS/crystal oscillator (Q=1e5) + low-power CMOS fractional-N PLL at 40-120 MHz (-140 dBc/Hz phase noise)",
        },
        {
            "item": "Resonant clock & 2*omega_0 driver (quiescent)",
            "powers": "Class-E/resonant H-bridge quiescent bias & pre-driver stage for global flexure clock tank",
            "budget_2W_mW": 750.0,
            "budget_20W_mW": 3500.0,
            "floor_mW": 8.0,
            "floor_basis": "CMOS gate-charge + resonant Class-E bias floor for high-Q piezo/electrostatic clock manifold (load-dependent P_bus tracked separately)",
        },
        {
            "item": "Boundary optical readout (64 ch)",
            "powers": "CW probe laser(s), homodyne/heterodyne photoreceivers, and transimpedance amplifiers (TIAs)",
            "budget_2W_mW": 450.0,
            "budget_20W_mW": 3000.0,
            "floor_mW": 15.3,
            "floor_basis": "Shot-noise optical power at SNR=10 (0.3 mW across 64 ch @ 60 MHz, Sec 18.6) + laser threshold & low-noise CMOS TIA floor (15.0 mW)",
        },
        {
            "item": "Boundary control & input drivers (64 ch)",
            "powers": "Edge-cell input state excitation and pre-gate control-bit steering DACs",
            "budget_2W_mW": 200.0,
            "budget_20W_mW": 2000.0,
            "floor_mW": 3.5,
            "floor_basis": "64-ch low-swing capacitive DAC drivers (50 fF/ch @ 60 MHz, C*V^2*f + static bias)",
        },
        {
            "item": "Thermal sensing & frequency-tracking servo",
            "powers": "Getter-sealed 1 mPa shell temperature readout & PLL speed-of-sound tracking (no active TEC)",
            "budget_2W_mW": 150.0,
            "budget_20W_mW": 8000.0,
            "floor_mW": 0.5,
            "floor_basis": "Passive vacuum insulation + bandgap/RTD sensor (0.1 mW) + digital clock-rate tracking of c_0(T) (0.4 mW; benchtop 20 W includes active TEC + vacuum pump)",
        },
        {
            "item": "Host digital interface & DC-DC regulation",
            "powers": "Sequencing FSM, serial host I/O, and buck/LDO power-conversion overhead",
            "budget_2W_mW": 200.0,
            "budget_20W_mW": 2000.0,
            "floor_mW": 4.5,
            "floor_basis": "Low-power ASIC sequencer (3.0 mW) + 95% synchronous buck conversion overhead on 28.5 mW core (1.5 mW)",
        },
    ]

    tot_2W_mW = sum(x["budget_2W_mW"] for x in items)
    tot_20W_mW = sum(x["budget_20W_mW"] for x in items)
    tot_floor_mW = sum(x["floor_mW"] for x in items)
    assert abs(tot_2W_mW - 2000.0) < 1e-6
    assert abs(tot_20W_mW - 20000.0) < 1e-6

    # Sweep static power P_static for the smallest valid exact arrays of 18.3
    P_static_grid_W = [0.001, tot_floor_mW * 1e-3, 0.1, 0.5, 2.0, 20.0, 100.0]
    targets = [
        ("mercury_a3um_smallest_Hg", "mercury", 3.0),
        ("pentane_a3um_bus_practical", "pentane", 3.0),
        ("pentane_a1um_smallest_C5H12", "pentane", 1.0),
        ("mercury_a10um_low_bus_Hg", "mercury", 10.0),
    ]

    sweeps = {}
    for label, fl_k, a_um in targets:
        r = rows_18_3[(fl_k, a_um)]
        ops_s = r["ops_per_s_L"]
        P_dyn = r["P_dyn_W"]
        P_bus = r["P_bus_Q1e4_W"]
        pts = []
        for Ps in P_static_grid_W:
            pts.append({
                "P_static_W": Ps,
                "P_tot_gross_W": Ps + P_dyn + P_bus,
                "P_tot_busfree_W": Ps + P_dyn,
                "ops_per_J_gross": ops_s / (Ps + P_dyn + P_bus),
                "ops_per_J_busfree": ops_s / (Ps + P_dyn),
                "static_share_gross_pct": 100.0 * Ps / (Ps + P_dyn + P_bus),
                "static_share_busfree_pct": 100.0 * Ps / (Ps + P_dyn),
            })
        sweeps[label] = {
            "fluid": fl_k, "a_um": a_um, "ops_per_s_L": ops_s,
            "P_dyn_W": P_dyn, "P_bus_Q1e4_W": P_bus,
            "ops_per_J_intrinsic": r["ops_per_J_intrinsic"],
            "sweep": pts,
        }

    payload = {
        "section": "18.5",
        "items": items,
        "totals_mW": {"integrated_2W": tot_2W_mW, "benchtop_20W": tot_20W_mW, "physical_floor": tot_floor_mW},
        "reduction_factor_2W_over_floor": tot_2W_mW / tot_floor_mW,
        "ops_per_J_vs_static_power": sweeps,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"=== SECTION 18.5: STATIC 2 W BREAKDOWN (Floor = {tot_floor_mW:.1f} mW, {tot_2W_mW/tot_floor_mW:.1f}x below 2 W) ===")
    for x in items:
        print(f"  {x['item']:42s}: 2W={x['budget_2W_mW']:6.1f}mW | floor={x['floor_mW']:5.1f}mW")
    print("\n=== OPS/J VS STATIC POWER FOR SMALLEST VALID EXACT ARRAYS ===")
    for lbl, s in sweeps.items():
        print(f"\n[{lbl}] ops/s/L={s['ops_per_s_L']:.2e}, P_dyn={s['P_dyn_W']:.3e}W, P_bus={s['P_bus_Q1e4_W']:.3e}W")
        for pt in s["sweep"]:
            print(f"  P_stat={pt['P_static_W']:7.3f}W: GROSS={pt['ops_per_J_gross']:.3e} "
                  f"(stat={pt['static_share_gross_pct']:5.1f}%) | busfree={pt['ops_per_J_busfree']:.3e}")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
