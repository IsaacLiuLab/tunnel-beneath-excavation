"""Case 1, Zheng et al. (2010) Test A: alpha and Es derived from the earth pressure alone, then the moment and the
convergence predicted ("Consistency across stages and response types", Fig. 9(b), (c)).

Derivation: a0 and a2 of the eight pressure cells, equal weights, alpha as the geometric mean of the ratios measured/calculated for each modulus;
the modulus that minimizes the mismatch is searched on 400 moduli from 30 to 300 MPa (equal steps in log E) with the
responses of zheng_modulus_grid.py interpolated linearly in log E. Wall friction beta = 0.5 (Table 1); beta = 0 is also
reported. The predicted responses are then calculated directly at the derived modulus (no interpolation); the
interpolated values are kept for comparison.

Input: results/zheng_modulus_grid.json, data/cases/case01_zheng_test_A.json.
Output: results/zheng_pressure_only.json.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tunnel_excavation import io
from tunnel_excavation import centrifuge_records as cr
from tunnel_excavation.measured_responses import alpha_from_ratios, ratio_stats

PRESSURE = [0, 1]                       # indices of pressure a0 and a2 in the response list


def main():
    t_start = time.time()
    case = io.load_case(1)
    grid = io.load_results("zheng_modulus_grid")
    E = np.array(grid["E_kPa"])
    base, wall = np.array(grid["base"]), np.array(grid["wall"])
    meas = np.array(grid["measured"])
    names = grid["names"]
    others = [i for i in range(len(names)) if i not in PRESSURE]
    E_fine = np.geomspace(E[0], E[-1], 400)

    def responses(Es, beta):
        P = base + beta*wall
        return np.array([np.interp(np.log(Es), np.log(E), P[:, j]) for j in range(P.shape[1])])

    out = dict(names=names, measured=meas)
    for beta in (0.5, 0.0):
        best = None
        for Es in E_fine:
            p = responses(Es, beta)
            a, r = alpha_from_ratios(p[PRESSURE], meas[PRESSURE])
            J = float(np.sum(r**2))
            if best is None or J < best[0]:
                best = (J, Es, a)
        J, Es, alpha = best
        interp_ratio = alpha*responses(Es, beta)/meas
        b = cr.zheng_groups(case, float(Es), "base")
        w = cr.zheng_groups(case, float(Es), "wall")
        calc = alpha*(b["values"] + beta*w["values"])
        ratio = calc/meas
        shapes = {k: dict(u_r=alpha*(b["shapes"][k]["u_r"] + beta*w["shapes"][k]["u_r"]),
                          u_t=alpha*(b["shapes"][k]["u_t"] + beta*w["shapes"][k]["u_t"])) for k in b["shapes"]}
        out[f"beta{beta:g}"] = dict(alpha=alpha, Es_kPa=float(Es), pressure_mismatch=J, calculated=calc, ratio=ratio,
                                    ratio_interpolated=interp_ratio, predicted_stats=ratio_stats(np.log(ratio[others])),
                                    M_sectionA=alpha*(b["M"] + beta*w["M"]), shapes=shapes)
        print(f"beta {beta}: alpha {alpha:.4f}, Es {Es/1e3:.2f} MPa; ratios {dict(zip(names, ratio.round(3)))}")

    r = out["beta0.5"]["ratio"]
    idx = {s: [i for i, n in enumerate(names) if n.startswith(f"dDv {s}")] for s in ("D", "E")}
    out.update(section35_zheng_alpha=out["beta0.5"]["alpha"], section35_zheng_Es_MPa=out["beta0.5"]["Es_kPa"]/1e3,
               section35_zheng_moment_ratio=float(r[2]),
               section35_zheng_dDv_D_ratio_min=float(r[idx["D"]].min()), section35_zheng_dDv_D_ratio_max=float(r[idx["D"]].max()),
               section35_zheng_dDv_E_ratio_He6=float(r[idx["E"][1]]), section35_zheng_dDv_E_ratio_He9=float(r[idx["E"][2]]),
               section35_zheng_moment_ratio_interpolated=float(out["beta0.5"]["ratio_interpolated"][2]),
               theta_deg=np.degrees(cr.THETA), runtime_s=time.time() - t_start)
    io.save_results("zheng_pressure_only", out)
    print(f"runtime {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
