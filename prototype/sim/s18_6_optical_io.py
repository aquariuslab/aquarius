#!/usr/bin/env python3
"""
Section 18.6: Optical I/O for the Micrometre Exact-Answer Array.

Computes shot-noise-limited optical readout at E_0 = 50 k_B T (SNR = 10) for
both exact-answer working fluids chosen in Section 18.3:
  1. Opaque Mercury (a = 100, 30, 10, 3 um):
     Vacuum-gap micro-Fabry-Perot interferometric readout of the compliant
     silicon outer wall / septum displacement w_0 at lambda = 1550 nm (zero
     liquid optical absorption, checking radiation-pressure back-action vs. E_0).
  2. Transparent n-Pentane (a = 100, 30, 10, 3, 1 um):
     Photoelastic refractive-index readout (dn/dP = 6.33e-10 Pa^-1) across
     optical path L_opt = W = sqrt(pi)*a at lambda = 532 nm (alpha_opt = 0.02 m^-1)
     and lambda = 1550 nm (alpha_opt = 2.0 m^-1), with liquid heating Delta T.
  3. Wavelength x acoustic channels per optical fibre (100 GHz and 25 GHz DWDM
     grids across telecom C+L band 11.5 THz x valid N_ch from Section 18.4).

Conventions: 300 K, E_0 = 50 k_B T = 207.097 zJ, k_B T ln 2 = 2.871 zJ.
Outputs: data/s18_6_optical_io.json
"""

from __future__ import annotations

import json
import math
import os
from typing import Dict, List

H_PLANCK = 6.62607015e-34
HBAR = H_PLANCK / (2.0 * math.pi)
C_LIGHT = 2.99792458e8
K_B = 1.380649e-23
T_300 = 300.0
E_0_J = 50.0 * K_B * T_300
E_LANDAUER_J = K_B * T_300 * math.log(2.0)


def eval_mercury_interferometric(a_um: float, C_w: float = 4.0, lam_nm: float = 1550.0,
                                 finesse: float = 30000.0, snr: float = 10.0) -> Dict[str, object]:
    """Vacuum-gap micro-Fabry-Perot interferometric wall-displacement readout on opaque mercury."""
    rho = 13534.0
    c0 = 1450.0
    a_m = a_um * 1e-6
    W_m = math.sqrt(math.pi) * a_m
    L_m = 2.0 * a_m
    V_guide = (W_m ** 2) * L_m
    C_fl = V_guide / (rho * (c0 ** 2))
    C_eff = C_w * C_fl
    C_wall = (C_w - 1.0) * C_fl
    A_w = W_m * L_m  # area of one compliant wall / septum face

    # Peak acoustic pressure at E_0 = 50 k_B T and uniform wall displacement w_0 = C_wall * p_0 / A_w
    p0_Pa = math.sqrt(E_0_J / C_eff)
    w0_m = (C_wall * p0_Pa) / A_w
    # Note: wall carries (C_w - 1)/C_w = 75% of E_0 -> stiffness k_w = A_w^2 / C_wall
    k_w = (A_w ** 2) / C_wall
    f_plus = (c0 / math.sqrt(C_w)) / (2.0 * L_m)
    m_eff = k_w / ((2.0 * math.pi * f_plus) ** 2)

    lam_m = lam_nm * 1e-9
    E_ph_J = H_PLANCK * C_LIGHT / lam_m
    # Reflection phase shift: single bounce = 4*pi*w0 / lam; FP cavity = (2*F/pi) * 4*pi*w0/lam = 8*F*w0/lam
    dphi_1 = (4.0 * math.pi / lam_m) * w0_m
    dphi_FP = (2.0 * finesse / math.pi) * dphi_1
    # Shot-noise-limited homodyne readout (matches Section 17.4 formula: N_ph = (SNR / (2 * dphi_FP))^2)
    N_ph = (snr / (2.0 * dphi_FP)) ** 2
    E_opt_J = N_ph * E_ph_J

    # Radiation-pressure quantum back-action check:
    # RMS momentum kick from N_ph intracavity bounces (2*F/pi bounces, 2*hbar*k per bounce):
    k_opt = 2.0 * math.pi / lam_m
    dp_rad = (2.0 * finesse / math.pi) * (2.0 * HBAR * k_opt) * math.sqrt(N_ph)
    E_backaction_J = (dp_rad ** 2) / (2.0 * m_eff)
    ba_over_E0 = E_backaction_J / E_0_J

    # Also evaluate localized 10%-area mirror patch on the compliant membrane (enhances displacement ~3.16x)
    # Wait: keep uniform wall w_0 as primary conservative figure!
    return {
        "fluid": "mercury", "method": "interferometric_wall_FP", "a_um": a_um, "C_w": C_w,
        "lam_nm": lam_nm, "finesse": finesse, "f_plus_MHz": f_plus * 1e-6,
        "p0_Pa": p0_Pa, "w0_pm": w0_m * 1e12,
        "dphi_1_rad": dphi_1, "dphi_FP_rad": dphi_FP,
        "N_photons_SNR10": N_ph, "E_opt_aJ": E_opt_J * 1e18,
        "E_opt_kTln2": E_opt_J / E_LANDAUER_J,
        "backaction_over_E0": ba_over_E0,
    }


def eval_pentane_photoelastic(a_um: float, C_w: float = 4.0, lam_nm: float = 532.0,
                              alpha_opt_m: float = 0.02, finesse_design: float = 30000.0,
                              snr: float = 10.0) -> Dict[str, object]:
    """Photoelastic refractive-index readout of transparent n-pentane micro-guide cell."""
    rho = 621.0
    c0 = 1005.0
    cp = 2320.0
    dn_dP = 6.33e-10  # Pa^-1 (matches Section 17.4!)

    a_m = a_um * 1e-6
    W_m = math.sqrt(math.pi) * a_m
    L_m = 2.0 * a_m
    V_guide = (W_m ** 2) * L_m
    C_eff = C_w * V_guide / (rho * (c0 ** 2))
    p0_Pa = math.sqrt(E_0_J / C_eff)
    dn = dn_dP * p0_Pa
    L_opt = W_m

    # Absorption-limited maximum cavity finesse (matches Section 17.4 formula!)
    F_max = math.pi / (alpha_opt_m * L_opt + 1.0e-5)
    finesse = min(finesse_design, 0.5 * F_max)

    lam_m = lam_nm * 1e-9
    E_ph_J = H_PLANCK * C_LIGHT / lam_m
    dphi_1 = (2.0 * math.pi / lam_m) * L_opt * dn
    dphi_FP = (2.0 * finesse / math.pi) * dphi_1
    N_ph = (snr / (2.0 * dphi_FP)) ** 2
    E_opt_J = N_ph * E_ph_J

    # Absorbed optical heating in liquid cell during 1 readout
    frac_abs = min(1.0, (2.0 * finesse / math.pi) * alpha_opt_m * L_opt)
    E_abs_J = frac_abs * E_opt_J
    dT_K = E_abs_J / (rho * V_guide * cp)
    f_plus = (c0 / math.sqrt(C_w)) / (2.0 * L_m)

    return {
        "fluid": "pentane", "method": "photoelastic_FP", "a_um": a_um, "C_w": C_w,
        "lam_nm": lam_nm, "finesse": finesse, "F_max": F_max, "f_plus_MHz": f_plus * 1e-6,
        "p0_Pa": p0_Pa, "dn": dn, "dphi_1_rad": dphi_1, "dphi_FP_rad": dphi_FP,
        "N_photons_SNR10": N_ph, "E_opt_aJ": E_opt_J * 1e18,
        "E_opt_kTln2": E_opt_J / E_LANDAUER_J,
        "liquid_dT_K": dT_K,
    }


def main() -> None:
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_path = os.path.join(repo, "data", "s18_6_optical_io.json")

    hg_rows = [eval_mercury_interferometric(a_um) for a_um in (100.0, 30.0, 10.0, 3.0)]
    pen_532_rows = [eval_pentane_photoelastic(a_um, lam_nm=532.0, alpha_opt_m=0.02) for a_um in (100.0, 30.0, 10.0, 3.0, 1.0)]
    pen_1550_rows = [eval_pentane_photoelastic(a_um, lam_nm=1550.0, alpha_opt_m=2.0) for a_um in (100.0, 30.0, 10.0, 3.0, 1.0)]

    # Wavelength x acoustic channels per optical fibre (C+L band 11.5 THz: 100 GHz -> 115 wl, 25 GHz -> 460 wl)
    fibre_mux = [
        {"config": "Hg a=3 um (single-ch peak density, N_ch=1)", "N_ch": 1, "M_lambda_100GHz": 115, "M_lambda_25GHz": 460,
         "ch_per_fibre_100GHz": 115, "ch_per_fibre_25GHz": 460, "agg_rate_25GHz_Gops_s": 460 * 0.04026},
        {"config": "Hg a=3 um (max WDM, N_ch=3)", "N_ch": 3, "M_lambda_100GHz": 115, "M_lambda_25GHz": 460,
         "ch_per_fibre_100GHz": 345, "ch_per_fibre_25GHz": 1380, "agg_rate_25GHz_Gops_s": 1380 * 0.00775},
        {"config": "Hg a=10 um (low-bus WDM, N_ch=5)", "N_ch": 5, "M_lambda_100GHz": 115, "M_lambda_25GHz": 460,
         "ch_per_fibre_100GHz": 575, "ch_per_fibre_25GHz": 2300, "agg_rate_25GHz_Gops_s": 2300 * 0.001287},
        {"config": "C5H12 a=3 um (transparent, N_ch=1)", "N_ch": 1, "M_lambda_100GHz": 115, "M_lambda_25GHz": 460,
         "ch_per_fibre_100GHz": 115, "ch_per_fibre_25GHz": 460, "agg_rate_25GHz_Gops_s": 460 * 0.02791},
        {"config": "C5H12 a=10 um (transparent WDM, N_ch=3)", "N_ch": 3, "M_lambda_100GHz": 115, "M_lambda_25GHz": 460,
         "ch_per_fibre_100GHz": 345, "ch_per_fibre_25GHz": 1380, "agg_rate_25GHz_Gops_s": 1380 * 0.001607},
        {"config": "C5H12 a=100 um (transparent WDM, N_ch=7)", "N_ch": 7, "M_lambda_100GHz": 115, "M_lambda_25GHz": 460,
         "ch_per_fibre_100GHz": 805, "ch_per_fibre_25GHz": 3220, "agg_rate_25GHz_Gops_s": 3220 * 0.0000618},
    ]

    payload = {
        "section": "18.6",
        "mercury_interferometric_1550nm": hg_rows,
        "pentane_photoelastic_532nm": pen_532_rows,
        "pentane_photoelastic_1550nm": pen_1550_rows,
        "fibre_multiplexing": fibre_mux,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    print("=== SECTION 18.6: MERCURY INTERFEROMETRIC READOUT (1550 nm, F=30,000, SNR=10) ===")
    for r in hg_rows:
        print(f"  Hg a={r['a_um']:5.1f}um: p0={r['p0_Pa']:7.1f}Pa w0={r['w0_pm']:6.3f}pm dphi_FP={r['dphi_FP_rad']:.4f}rad "
              f"N_ph={r['N_photons_SNR10']:9.1f} E_opt={r['E_opt_aJ']:8.2f}aJ ({r['E_opt_kTln2']:.2e} kTln2) BA/E0={r['backaction_over_E0']:.2e}")

    print("\n=== SECTION 18.6: n-PENTANE PHOTOELASTIC READOUT (532 nm, F=30,000, SNR=10) ===")
    for r in pen_532_rows:
        print(f"  C5H12 a={r['a_um']:5.1f}um: p0={r['p0_Pa']:7.1f}Pa dn={r['dn']:.2e} dphi_FP={r['dphi_FP_rad']:.4f}rad "
              f"N_ph={r['N_photons_SNR10']:9.1f} E_opt={r['E_opt_aJ']:8.2f}aJ ({r['E_opt_kTln2']:.2e} kTln2) dT={r['liquid_dT_K']:.2e}K")

    print("\n=== SECTION 18.6: n-PENTANE PHOTOELASTIC READOUT (1550 nm C+L band, F=30,000, SNR=10) ===")
    for r in pen_1550_rows:
        print(f"  C5H12 a={r['a_um']:5.1f}um: p0={r['p0_Pa']:7.1f}Pa F={r['finesse']:7.0f} dphi_FP={r['dphi_FP_rad']:.4f}rad "
              f"N_ph={r['N_photons_SNR10']:9.1f} E_opt={r['E_opt_aJ']:8.2f}aJ ({r['E_opt_kTln2']:.2e} kTln2) dT={r['liquid_dT_K']:.2e}K")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
