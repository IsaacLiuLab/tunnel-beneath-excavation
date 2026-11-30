"""Case 1, Zheng et al. (2010) Test A: alpha of Case 1 and the responses at the adopted parameters.

Paper items: alpha of Case 1 (Table 1); Table 2 rows of Case 1 (moment amplitude M2 and the section D convergence);
"Bending moment and convergence" (calculated and measured moment amplitudes, measured springline moments, reduction by no slip, bedded ring
model 0.56 of the measured amplitude, convergence ratios of sections D and E, first-stage ratio 1.7 without wall
friction); data of Figs. 6(a) and 7(c), 7(d).

Model (Table 1): Es = 93 MPa, nu = 0.3, wall friction of Eq. (32) with beta = 0.5, full slip. The responses are computed
at alpha = 1 for the base unloading and for the wall friction (beta = 1); a case response is alpha (base + beta wall).
alpha is derived from the measured responses of the case: the weighted geometric mean of the ratios measured/calculated at alpha = 1,
with one equal weight for each response type (pressure a0, pressure a2, moment a2, convergence at D, convergence at E),
"Cases and parameters".

Input: data/cases/case01_zheng_test_A.json, data/measured/zheng2010_testA_*.csv.
Output: results/case01_zheng_test_a.json.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tunnel_excavation import io
from tunnel_excavation import centrifuge_records as cr
from tunnel_excavation.bedded_ring import bedded_ring_response
from tunnel_excavation.measured_responses import alpha_from_ratios, type_weights, ratio_stats
from tunnel_excavation.ring import ring_response

NO_SLIP = 1e8          # psi for the no-slip limit


def cos2_amplitude(values, theta=cr.THETA):
    """Amplitude of the cos 2 theta term of a ring distribution sampled at uniform angles."""
    return float(2*np.mean(np.asarray(values)*np.cos(2*theta)))


def main():
    t_start = time.time()
    case = io.load_case(1)
    Es, beta = case["derived"]["Es"], case["wall"]["beta"]
    names = list(cr.ZHENG_NAMES)
    meas = cr.zheng_measured()

    # responses at alpha = 1: base unloading and wall friction (beta = 1), full slip
    base = cr.zheng_groups(case, Es, "base")
    wall = cr.zheng_groups(case, Es, "wall")
    unit = base["values"] + beta*wall["values"]
    weights = type_weights(names)
    alpha, residual = alpha_from_ratios(unit, meas["values"], weights)
    ratio = np.exp(residual)

    # wall friction omitted, alpha derived again from the same responses ("Bending moment and convergence")
    alpha_nowall, residual_nowall = alpha_from_ratios(base["values"], meas["values"], weights)
    ratio_nowall = np.exp(residual_nowall)

    # moments at section A for full slip, no slip and the bedded ring model
    Ec, t, EIr = cr.lining(case)
    xA = case["sections"]["A"]
    c = cr.geometry(case, 12.0)
    fields = {"base": cr.excavation_field(case, 12.0, Es), "wall": cr.wall_field(case, 12.0, Es)}
    scale = {"base": alpha, "wall": alpha*beta}
    M = {"full_slip": alpha*(base["M"] + beta*wall["M"])}
    M["no_slip"] = sum(scale[k]*ring_response(f, c, cr.THETA, xA, Ec, t, EIr, psi=NO_SLIP)["M"] for k, f in fields.items())
    M["bedded"] = sum(scale[k]*bedded_ring_response(f, c, cr.THETA, xA, Ec, t, EIr)["M"] for k, f in fields.items())
    M2 = {k: cos2_amplitude(v) for k, v in M.items()}
    Mmax = {k: float(np.max(np.abs(v))) for k, v in M.items()}
    M2_meas = float(meas["values"][2])
    spring = dict(zip(meas["moment_theta"].round().astype(int), meas["moment"]))

    # convergence in mm: percent of the inner diameter D0
    D0 = case["tunnel"]["inner_diameter"]
    calc = alpha*unit
    idx = {s: [i for i, n in enumerate(names) if n.startswith(f"dDv {s}")] for s in ("D", "E")}
    mm = lambda pct: np.asarray(pct)/100*D0*1e3

    # ring shapes of sections D and E for Fig. 7 (mm)
    shapes = {k: dict(u_r=alpha*(base["shapes"][k]["u_r"] + beta*wall["shapes"][k]["u_r"]),
                      u_t=alpha*(base["shapes"][k]["u_t"] + beta*wall["shapes"][k]["u_t"])) for k in base["shapes"]}

    out = dict(
        case01_alpha=alpha, case01_Es_kPa=Es, case01_beta=beta,
        case01_alpha_without_wall_friction=alpha_nowall,
        case01_within_08_125_share=ratio_stats(residual)["within25"],
        case01_M2_measured_kNm_per_m=M2_meas,
        case01_M2_full_slip_kNm_per_m=M2["full_slip"], case01_M2_no_slip_kNm_per_m=M2["no_slip"],
        case01_M2_bedded_kNm_per_m=M2["bedded"],
        case01_M2_full_slip_over_measured=M2["full_slip"]/M2_meas,
        case01_M2_bedded_over_measured=M2["bedded"]/M2_meas,
        case01_M2_no_slip_reduction_pct=100*(1 - M2["no_slip"]/M2["full_slip"]),
        case01_Mmax_full_slip_kNm_per_m=Mmax["full_slip"], case01_Mmax_no_slip_kNm_per_m=Mmax["no_slip"],
        case01_Mmax_no_slip_reduction_pct=100*(1 - Mmax["no_slip"]/Mmax["full_slip"]),
        case01_M_springline_90_measured_kNm_per_m=float(spring[90]),
        case01_M_springline_270_measured_kNm_per_m=float(spring[270]),
        case01_moment_a2_group_ratio=float(ratio[2]),
        case01_dDv_D_ratio_min=float(ratio[idx["D"]].min()), case01_dDv_D_ratio_max=float(ratio[idx["D"]].max()),
        case01_dDv_D_measured_mm_min=float(mm(meas["values"][idx["D"]]).min()),
        case01_dDv_D_measured_mm_max=float(mm(meas["values"][idx["D"]]).max()),
        case01_dDv_D_full_slip_mm_min=float(mm(calc[idx["D"]]).min()),
        case01_dDv_D_full_slip_mm_max=float(mm(calc[idx["D"]]).max()),
        case01_dDv_E_ratio_He3_without_wall_friction=float(ratio_nowall[idx["E"][0]]),
    )
    for s in ("D", "E"):
        for j, He in enumerate(cr.STAGES_ZHENG):
            out[f"case01_dDv_{s}_ratio_He{He:g}"] = float(ratio[idx[s][j]])
    out.update(names=names, measured=meas["values"], calculated=calc, ratio=ratio, ratio_without_wall_friction=ratio_nowall,
               unit_base=base["values"], unit_wall=wall["values"], weights=weights, inner_diameter_m=D0,
               theta_deg=np.degrees(cr.THETA), M_sectionA=M, shapes=shapes,
               measured_moment=dict(theta_deg=meas["moment_theta"], M=meas["moment"]),
               measured_pressure=dict(theta_deg=meas["pressure_theta"], dp=meas["pressure"]),
               runtime_s=time.time() - t_start)
    io.save_results("case01_zheng_test_a", out)
    print(f"alpha {alpha:.4f}; M2 full slip {M2['full_slip']:.1f}, no slip {M2['no_slip']:.1f}, bedded {M2['bedded']:.1f}, "
          f"measured {M2_meas:.1f} kN m/m")
    print("ratios", dict(zip(names, ratio.round(3))))
    print(f"without wall friction: alpha {alpha_nowall:.3f}, section E stage 1 ratio {ratio_nowall[idx['E'][0]]:.2f}")
    print(f"runtime {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
