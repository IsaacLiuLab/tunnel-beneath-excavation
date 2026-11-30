"""Case 2, Zheng et al. (2010) Test B (tunnel below the wall), predicted with the parameters of Case 1.

Paper items: Table 2, Case 2 (moment amplitude: measured, full slip, no slip, ratio r); Discussion, "Applicability and parameter selection" (0.62 of the
measured moment).

Model: Es, beta and alpha of Case 1 (alpha recomputed by case01_zheng_test_a.py), tunnel axis 12 m from the excavation
centerline (e = -12 m, excavated side at theta = 90 deg), section A at x = 3.2 m, final stage. Moment = alpha (base +
beta wall) for full slip (psi = 0) and no slip (psi = 1e8).
Moment amplitude M2: amplitude of the second harmonic, sqrt(a_2^2 + b_2^2), from the uniform samples (144 calculated
angles; eight gauges at 45 deg spacing). The excavation is offset, so the cos 2 theta and sin 2 theta terms are combined.

Input: data/cases/case02_zheng_test_B.json, data/measured/zheng2010_testB_moment.csv, results/case01_zheng_test_a.json.
Output: results/case02_zheng_test_b.json.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tunnel_excavation import io
from tunnel_excavation import centrifuge_records as cr
from tunnel_excavation.ring import ring_response

TH = cr.THETA
NO_SLIP = 1e8


def second_harmonic(theta, v):
    """cos 2 theta and sin 2 theta coefficients of values at uniform angles over the full circle."""
    v = np.asarray(v, float)
    return float(2*np.mean(v*np.cos(2*theta))), float(2*np.mean(v*np.sin(2*theta)))


def main():
    t_start = time.time()
    case = io.load_case(2)
    Es, beta = case["derived"]["Es"], case["wall"]["beta"]
    alpha = io.load_results("case01_zheng_test_a")["case01_alpha"]
    He, xA = case["excavation"]["He"], case["sections"]["A"]
    c = cr.geometry(case, He)
    Ec, t, EIr = cr.lining(case)
    fields = dict(base=cr.excavation_field(case, He, Es), wall=cr.wall_field(case, He, Es))
    weight = dict(base=1.0, wall=beta)

    calc = {}
    for label, psi in (("full_slip", 0.0), ("no_slip", NO_SLIP)):
        M = alpha*sum(weight[k]*ring_response(f, c, TH, xA, Ec, t, EIr, psi=psi)["M"] for k, f in fields.items())
        a2, b2 = second_harmonic(TH, M)
        calc[label] = dict(M=M, a2=a2, b2=b2, M2=float(np.hypot(a2, b2)),
                           axis_deg=float(0.5*np.degrees(np.arctan2(b2, a2)) % 180))

    rows = [r for r in io.read_csv("measured", "zheng2010_testB_moment.csv") if r["section"] == "A"]
    tm = np.array(io.column(rows, "theta_cw_from_crown_deg"))
    mm = np.array(io.column(rows, "dM_kNm_per_m"))
    a2m, b2m = second_harmonic(np.radians(tm), mm)
    M2m = float(np.hypot(a2m, b2m))

    out = dict(alpha=alpha, Es_kPa=Es, beta=beta, e_m=c["e"], x_sectionA=xA, theta_deg=np.degrees(TH),
               calculated=calc, measured=dict(theta_deg=tm, M=mm, a2=a2m, b2=b2m),
               case02_M2_measured_kNm_per_m=M2m,
               case02_M2_full_slip_kNm_per_m=calc["full_slip"]["M2"],
               case02_M2_no_slip_kNm_per_m=calc["no_slip"]["M2"],
               case02_M2_full_slip_over_measured=calc["full_slip"]["M2"]/M2m,
               case02_M2_no_slip_over_measured=calc["no_slip"]["M2"]/M2m,
               case02_M2_no_slip_reduction_pct=100*(1 - calc["no_slip"]["M2"]/calc["full_slip"]["M2"]),
               case02_moment_axis_full_slip_deg=calc["full_slip"]["axis_deg"],
               case02_moment_axis_measured_deg=float(0.5*np.degrees(np.arctan2(b2m, a2m)) % 180),
               runtime_s=time.time() - t_start)
    io.save_results("case02_zheng_test_b", out)
    print(f"M2 measured {M2m:.2f}, full slip {calc['full_slip']['M2']:.2f}, no slip {calc['no_slip']['M2']:.2f} kN m/m; "
          f"ratio {calc['full_slip']['M2']/M2m:.3f}; runtime {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
