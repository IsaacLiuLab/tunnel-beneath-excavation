"""Cases 3 and 4, Ng et al. (2015) tests CD68 and CD51: alpha derived from the convergence and the cross-test
prediction.

Paper items: alpha of Cases 3 and 4 (Table 1); Table 2, Cases 3 and 4 (convergence range and ratios); "Bending moment and convergence" (five
of the six convergence ratios within 0.8-1.25 in each test); "Consistency across stages and response types" (alpha of CD68 predicts CD51, share of ratios
within 0.8-1.25); data of Figs. 7(a), 7(b) and 9(d).

Model (Table 1): source modulus converted to Young's modulus, nu = 0.3, wall friction beta = 0.5, full slip, ring at the
excavation center. Vertical and horizontal convergence at He = 3, 6, 9 m in percent of D = 6 m. Responses at alpha = 1
for the base unloading and the wall friction (beta = 1); alpha is the geometric mean of the ratios measured/calculated, with
equal weight for the two response types.

Input: data/cases/case03_ng_cd68.json, case04_ng_cd51.json, data/measured/ng2015_convergence.csv.
Output: results/ng_convergence.json (convergence in percent of D; shapes in mm).
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tunnel_excavation import io
from tunnel_excavation import centrifuge_records as cr
from tunnel_excavation.measured_responses import alpha_from_ratios, type_weights, ratio_stats

TESTS = {"CD68": 3, "CD51": 4}


def main():
    t_start = time.time()
    out = dict(theta_deg=np.degrees(cr.THETA), tests={})
    for test, number in TESTS.items():
        case = io.load_case(number)
        Es, beta = case["soil"]["Es"], case["wall"]["beta"]
        meas = cr.ng_measured(test)
        base = cr.ng_groups(case, Es, "base", shapes=True)
        wall = cr.ng_groups(case, Es, "wall", shapes=True)
        unit = base["values"] + beta*wall["values"]
        w = type_weights(meas["names"])
        alpha, residual = alpha_from_ratios(unit, meas["values"], w)
        shapes = {k: dict(u_r=alpha*(base["shapes"][k]["u_r"] + beta*wall["shapes"][k]["u_r"]),
                          u_t=alpha*(base["shapes"][k]["u_t"] + beta*wall["shapes"][k]["u_t"])) for k in base["shapes"]}
        out["tests"][test] = dict(case=number, Es_kPa=Es, beta=beta, alpha=alpha, names=meas["names"], measured=meas["values"],
                                  unit=unit, unit_base=base["values"], unit_wall=wall["values"], weights=w,
                                  calculated=alpha*unit, ratio=np.exp(residual), shapes=shapes, **ratio_stats(residual))

    # cross-test prediction: alpha of one test with the modulus of the other
    for src, tgt in (("CD68", "CD51"), ("CD51", "CD68")):
        a = out["tests"][src]["alpha"]
        r = np.log(a*np.asarray(out["tests"][tgt]["unit"])/np.asarray(out["tests"][tgt]["measured"]))
        out[f"{src}_to_{tgt}"] = dict(alpha=a, calculated=a*np.asarray(out["tests"][tgt]["unit"]), ratio=np.exp(r), **ratio_stats(r))

    D = 6.0
    t68, t51 = out["tests"]["CD68"], out["tests"]["CD51"]
    meas_mm = np.abs(np.r_[t68["measured"], t51["measured"]])/100*D*1e3
    calc_mm = np.abs(np.r_[t68["calculated"], t51["calculated"]])/100*D*1e3
    ratios = np.r_[t68["ratio"], t51["ratio"]]
    out.update(
        case03_alpha=t68["alpha"], case04_alpha=t51["alpha"],
        case03_Es_MPa=t68["Es_kPa"]/1e3, case04_Es_MPa=t51["Es_kPa"]/1e3,
        case03_within_08_125_count=int(round(6*t68["within25"])), case04_within_08_125_count=int(round(6*t51["within25"])),
        cases03_04_convergence_measured_mm_min=float(meas_mm.min()), cases03_04_convergence_measured_mm_max=float(meas_mm.max()),
        cases03_04_convergence_full_slip_mm_min=float(calc_mm.min()), cases03_04_convergence_full_slip_mm_max=float(calc_mm.max()),
        cases03_04_convergence_ratio_min=float(ratios.min()), cases03_04_convergence_ratio_max=float(ratios.max()),
        ng_cd68_to_cd51_within_08_125_pct=100*out["CD68_to_CD51"]["within25"],
        ng_cd51_to_cd68_within_08_125_pct=100*out["CD51_to_CD68"]["within25"],
        runtime_s=time.time() - t_start)
    io.save_results("ng_convergence", out)
    for test in TESTS:
        print(test, f"alpha {out['tests'][test]['alpha']:.4f}", "ratios", np.round(out["tests"][test]["ratio"], 3))
    print("CD68 -> CD51 ratios", np.round(out["CD68_to_CD51"]["ratio"], 3), f"within {out['ng_cd68_to_cd51_within_08_125_pct']:.0f}%")
    print(f"runtime {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
