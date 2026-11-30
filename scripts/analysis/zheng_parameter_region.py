"""Zheng et al. (2010) Test A (Case 1) over the (alpha, E) region of zheng_intervals.py: range of the full-slip a0 and a2 at section A
("Earth pressure on the lining") and the bands of Figs. 5(a) and 6(a).

Region: 11 ln(J/J_min) <= 3.84 on the (alpha, E) grid of zheng_intervals.py (all 11 values, beta = 0.5).
  a0, a2 range: 17 moduli spread evenly over the moduli of the region; at each modulus, alpha at both ends of its
                interval; a0 and a2 are the harmonic coefficients at the eight cell angles, as for the measurement.
  bands:        9 of these moduli; envelope of the pressure and moment distributions at section A for both ends of the
                alpha interval. The band is drawn around the full-slip curve of Figs. 5 and 6 by adding the envelope
                minus the curve at the adopted parameters (Es = 93 MPa, alpha of Case 1); the n = 1 order is omitted in
                both, so the band width does not depend on it.

Input: results/zheng_intervals.json, results/case01_zheng_test_a.json, data/cases/case01_zheng_test_A.json.
Output: results/zheng_parameter_region.json.
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tunnel_excavation import io
from tunnel_excavation import centrifuge_records as cr

CHI2_95 = 3.84
WORKERS = 8


def responses(task):
    """Responses, pressure and moment distributions at section A for one modulus and one load part."""
    Es, part = task
    g = cr.zheng_groups(io.load_case(1), float(Es), part)
    return dict(values=g["values"], dp=g["dp"], M=g["M"])


def main():
    t_start = time.time()
    case = io.load_case(1)
    beta = case["wall"]["beta"]
    t3 = io.load_results("zheng_intervals")
    c1 = io.load_results("case01_zheng_test_a")
    A, E, J = np.array(t3["alpha_grid"]), np.array(t3["E_grid_kPa"]), np.array(t3["J_all"])
    region = 11*np.log(J/J.min()) <= CHI2_95
    cols = np.where(region.any(0))[0]
    sel17 = np.unique(np.linspace(cols[0], cols[-1], 17).round().astype(int))
    sel9 = np.unique(np.linspace(cols[0], cols[-1], 9).round().astype(int))
    alpha_case, Es_case = c1["case01_alpha"], case["derived"]["Es"]

    moduli = sorted(set(E[sel17]) | set(E[sel9]) | {Es_case})
    tasks = [(e, part) for e in moduli for part in ("wall", "base")]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        res = dict(zip(tasks, pool.map(responses, tasks)))
    combined = lambda e, key: np.asarray(res[(e, "base")][key]) + beta*np.asarray(res[(e, "wall")][key])

    rows = []
    for j in sel17:
        u = combined(E[j], "values")
        a_in = A[region[:, j]]
        rows.append(dict(E_kPa=float(E[j]), alpha_min=float(a_in.min()), alpha_max=float(a_in.max()),
                         alpha_opt=float(A[np.argmin(J[:, j])]), a0_unit=float(u[0]), a2_unit=float(u[1])))
    a0 = [r[k]*r["a0_unit"] for r in rows for k in ("alpha_min", "alpha_max")]
    a2 = [r[k]*r["a2_unit"] for r in rows for k in ("alpha_min", "alpha_max")]

    dps, Ms, ends = [], [], []
    for j in sel9:
        a_in = A[region[:, j]]
        for a in (a_in.min(), a_in.max()):
            dps.append(a*combined(E[j], "dp"))
            Ms.append(a*combined(E[j], "M"))
            ends.append((float(a), float(E[j])))
    best_dp = alpha_case*combined(Es_case, "dp")
    best_M = alpha_case*combined(Es_case, "M")

    out = dict(section32_a0_region_min_kPa=min(a0), section32_a0_region_max_kPa=max(a0),
               section32_a2_region_min_kPa=min(a2), section32_a2_region_max_kPa=max(a2),
               rows=rows, theta_deg=np.degrees(cr.THETA), band_points_alpha_E=ends,
               dp_envelope=[np.min(dps, 0), np.max(dps, 0)], M_envelope=[np.min(Ms, 0), np.max(Ms, 0)],
               dp_adopted=best_dp, M_adopted=best_M, alpha_adopted=alpha_case, Es_adopted_kPa=Es_case,
               runtime_s=time.time() - t_start)
    io.save_results("zheng_parameter_region", out)
    print(f"a0 {min(a0):.1f} to {max(a0):.1f} kPa, a2 {min(a2):.2f} to {max(a2):.2f} kPa; runtime {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
