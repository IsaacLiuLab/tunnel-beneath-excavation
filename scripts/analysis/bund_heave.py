"""Shanghai Bund (Case 13, Xu et al. 2025): tunnel heave at the final stage.

Paper items reproduced
  Table 1   alpha of Case 13 (derived from the readings with the bound alpha <= 1)
  Table 2   w: measured, full slip and r at the maximum
  "Tunnel heave"  calculated and measured maxima; share of the Bund readings within 0.8-1.25
  Fig. 8(b) heave profile, band of the alpha interval, Winkler beam line, readings
Model: Pasternak beam on the free-field heave of the tunnel axis (displacement input, Eqs. (29)-(31), Winkler beam without the shear layer.
The readings (roadway deck inside the tunnel) are compared with the tunnel heave w. alpha is derived from the readings above
10% of the maximum as the geometric mean of the ratios measured/calculated at alpha = 1 (one response type), bounded by alpha <= 1. Band of Fig. 6(b): alpha interval at the source modulus,
n_obs ln(J/J_min) <= 3.84 over the alpha grid 0.2-1.2 (241 values, geometric). Winkler beam: same k, no shear layer.
Inputs: data/cases/case13_shanghai_bund.json, data/measured/xu2025_bund_heave.csv. Output: results/bund_heave.json.
Run time: a few seconds.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tunnel_excavation.io import load_case, read_csv, save_results
from tunnel_excavation.free_field import (MindlinFreeField, wff_rule, ground_below, base_depth, axis_free_field_heave)
from tunnel_excavation.beam import subgrade_kD, shear_layer_Gp, pasternak_beam_fft_direct, displacement_beam_fft_direct

DX = 0.5
X = np.arange(-400, 400, DX)
N_GAUSS = 60
ALPHA_GRID = np.geomspace(0.2, 1.2, 241)
CHI2_95 = 3.84


def main():
    t0 = time.time()
    case = load_case(13)
    ex, tu, so = case["excavation"], case["tunnel"], case["soil"]
    D, nu, Es, EI_L = tu["D"], so["nu"], so["Es"], tu["EI_L"]
    ff = MindlinFreeField(ex["L"], ex["B"], ex["He"], ex["gamma"]*ex["He"], nu, Es, n_gauss=N_GAUSS)
    q = ff.sigma_z(X, np.full_like(X, ex["e"]), np.full_like(X, tu["z0"]))*D
    kD, Gp = subgrade_kD(Es, nu, D, EI_L), shear_layer_Gp(Es, nu, D)
    rule = wff_rule()
    z_b = base_depth(ff, ex["e"], tu["z0"], ground_below(13), ex["gamma"], rule)
    if rule == "force":
        w1 = 1e3*pasternak_beam_fft_direct(q, DX, EI_L, kD, Gp)            # alpha = 1, mm
        w1_winkler = 1e3*pasternak_beam_fft_direct(q, DX, EI_L, kD, 0.0)
    else:
        wff = axis_free_field_heave(ff, X, ex["e"], tu["z0"], z_b)
        w1 = 1e3*displacement_beam_fft_direct(wff, DX, EI_L, kD, Gp)[0]
        w1_winkler = 1e3*displacement_beam_fft_direct(wff, DX, EI_L, kD, 0.0)[0]

    rows = read_csv("measured", "xu2025_bund_heave.csv")
    obs = np.array([(float(r["x_m"]), float(r["w_mm"])) for r in rows])
    use = obs[obs[:, 1] > 0.1*obs[:, 1].max()]
    lr = np.log(np.interp(use[:, 0], X, w1)/use[:, 1])
    alpha = min(float(np.exp(-lr.mean())), 1.0)                       # bound alpha <= 1
    r = lr + np.log(alpha)
    n = int(lr.size)
    J = np.array([np.mean((lr + np.log(a))**2) for a in ALPHA_GRID])
    ok = n*np.log(J/J.min()) <= CHI2_95
    a_lo, a_hi = float(ALPHA_GRID[ok].min()), float(ALPHA_GRID[ok].max())

    keep = (X >= -200) & (X <= 200)
    xp = X[keep][::4]
    res = dict(alpha=alpha, case13_alpha=alpha, n_readings=n, rule=rule, z_b=z_b,
               case13_within_0p8_1p25_pct=float(100*np.mean((r >= np.log(0.8)) & (r <= np.log(1.25)))),
               case13_heave_measured_max=float(obs[:, 1].max()),
               case13_heave_full_slip_max=float(alpha*w1.max()),
               case13_heave_winkler_max=float(alpha*w1_winkler.max()),
               alpha_interval=[a_lo, a_hi], alpha_grid_best=float(ALPHA_GRID[np.argmin(J)]),
               profile=dict(x=xp, w=alpha*w1[keep][::4], w_alpha1=w1[keep][::4], band_low=a_lo*w1[keep][::4],
                            band_high=a_hi*w1[keep][::4], winkler=alpha*w1_winkler[keep][::4]),
               observed=obs)
    res["case13_heave_r"] = res["case13_heave_full_slip_max"]/res["case13_heave_measured_max"]
    res["runtime_s"] = time.time() - t0
    save_results("bund_heave", res)
    print(f"Bund: alpha {alpha:.4f} (interval {a_lo:.3f}-{a_hi:.3f}), max {res['case13_heave_full_slip_max']:.2f} vs "
          f"{res['case13_heave_measured_max']:.2f} mm, within {res['case13_within_0p8_1p25_pct']:.0f}% of {n}; "
          f"{res['runtime_s']:.0f} s")


if __name__ == "__main__":
    main()
