"""Case 9, Li et al. (2025): 1g model test predicted with alpha = 1 ("Model tests with alpha = 1", Table 2, Fig. 10(a)).

Paper items reproduced:
  - measured a0 and a2 at He = 4, 8 and 12 m (-56.8 / -123.6 / -212.7 and -18.5 / -29.1 / -56.6 kPa);
  - half-space free field: a0 is 0.59-0.61 of the measured value; a0 = -125.0 kPa at He = 12 m;
  - model-box free field: a0 = -69.4 / -141.2 / -221.0 kPa, full-slip a2 = -35.0 / -75.8 / -123.6 kPa and no-slip
    a2 = -10.3 / -22.8 / -38.3 kPa;
  - the same procedure in a large domain: a0 = -123.6 kPa against -125.0 kPa of the half-space solution;
  - finite element model of the box with the tunnel (full slip): a0 within 1.5 kPa of the model-box free field;
  - soil modulus 5 or 20 MPa: full-slip a2 at He = 12 m changes by a factor of 1.22 or 0.74;
  - first harmonic: measured increments a1 = +9.7 to +27.9 kPa, net upward force 553 kN/m before excavation and the
    increments 10.0 / 21.7 / 37.3 kPa predicted by release of the initial pressure difference.
Model-box free field: finite element analysis of the box without the tunnel (fe/box/box_free_field.py, samples in
data/fe/box/free_field_li_He*_slip_exc.json); the relations of "Soil-tunnel interaction" are applied to it (tunnel_excavation.ring) and the
n = 1 order comes from the finite Pasternak beam loaded by the box free field (tunnel_excavation.model_box). The box
calculation multiplies the lining modulus by eta = 0.45 (K_0 and (EI)_r); the half-space
calculation uses Ec for K_0 and eta Ec t^3/12 for (EI)_r.
Inputs: data/cases/case09_li_2025.json, data/measured/li2025_ring_pressure.csv, data/fe/box/ (free-field samples and the
archived finite element results with the tunnel).
Output: results/li2025_model_box.json.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tunnel_excavation import io
from tunnel_excavation.measured_responses import five_term_harmonics
from tunnel_excavation.free_field import MindlinFreeField
from tunnel_excavation.model_box import SampledFreeField, axis_forces, harmonics
from tunnel_excavation.ring import earth_pressure

THETA = np.linspace(0, 2*np.pi, 144, endpoint=False)
NO_SLIP = 1e8
STAGES = (4, 8, 12)


def measured_harmonics(rows, He):
    """a0, a1, a2 of the change in earth pressure (dp read from Fig. 16 of the source) and the harmonic series of the pressures before and after."""
    r = [q for q in rows if q["B_m"] == "20" and q["h_m"] == str(He)]
    th = [float(q["theta_cw_from_crown_deg"]) for q in r]
    dp = five_term_harmonics(th, [float(q["dp_fig_kPa"]) for q in r])
    before = five_term_harmonics(th, [float(q["p_before_kPa"]) for q in r])
    after = five_term_harmonics(th, [float(q["p_after_fig_kPa"]) for q in r])
    return dict(theta=th, dp=[float(q["dp_fig_kPa"]) for q in r], a0=dp[0], a1=dp[1], a2=dp[3],
                before=before, after=after)


def half_space(case, He, psi):
    """Present solution with the Mindlin free field (n = 0 and n >= 2; n = 1 omitted for the 16.8 m model tunnel)."""
    exc, tun, soil = case["excavation"], case["tunnel"], case["soil"]
    ff = MindlinFreeField(exc["L"], exc["B"], He, exc["gamma"]*He, soil["nu"], soil["Es"], n_gauss=40)
    c = dict(D=tun["D"], nu=soil["nu"], e=0.0, z0=tun["z0"])
    EI_ring = tun["eta"]*tun["Ec"]*tun["t"]**3/12
    return earth_pressure(ff, c, THETA, 0.0, tun["Ec"], tun["t"], EI_ring, psi=psi)["dp"]


def model_box(field, case, psi, Ec_box):
    """Present solution with the model-box free field, n = 1 from the finite Pasternak beam (force input)."""
    tun = case["tunnel"]
    D, t = tun["D"], tun["t"]
    c = dict(D=D, nu=field.nu, e=field.e, z0=field.z0)
    EI_L = Ec_box*np.pi/64*(D**4 - (D - 2*t)**4)
    from tunnel_excavation.free_field import wff_rule
    n1 = (axis_forces(field, D, field.nu, EI_L, mode="force" if wff_rule() == "force" else "displacement")
          if field.axis is not None else None)
    r = earth_pressure(field, c, THETA, 0.0, Ec_box, t, Ec_box*t**3/12, psi=psi, n1=n1)
    return r["dp"], r


def fe_contact(fe):
    """Contact pressure of the quarter model at x = 0 mirrored to the full circle and interpolated at 2.5 deg."""
    th = np.array(fe["contact"]["theta"]) % 360
    dp = np.array(fe["contact"]["dp"])
    th, dp = np.r_[th, (360 - th) % 360], np.r_[dp, dp]
    o = np.argsort(th)
    th, dp = th[o], dp[o]
    keep = np.r_[True, np.diff(th) > 0.5]
    grid = np.linspace(0, 357.5, 144)
    return grid, np.interp(grid, th[keep], dp[keep], period=360)


def main():
    t0 = time.time()
    case = io.load_case(9)
    rows = io.read_csv("measured", "li2025_ring_pressure.csv")
    Ec_box = case["model_box"]["Ec"]
    out = {"theta_deg": np.degrees(THETA).tolist(), "stages_m": list(STAGES)}
    a1_increments = []
    for He in STAGES:
        m = measured_harmonics(rows, He)
        hs_fs = half_space(case, He, 0.0)
        hs_ns = half_space(case, He, NO_SLIP)
        field = SampledFreeField.from_json(io.data_path("fe", "box", f"free_field_li_He{He}_slip_exc.json"))
        box_fs, r_fs = model_box(field, case, 0.0, Ec_box)
        box_ns, _ = model_box(field, case, NO_SLIP, Ec_box)
        fe = io.load_json("fe", "box", f"li_He{He}_slip_exc.json")["fe"]
        a_hs, _ = harmonics(THETA, hs_fs)
        a_hs_ns, _ = harmonics(THETA, hs_ns)
        a_fs, _ = harmonics(THETA, box_fs)
        a_ns, _ = harmonics(THETA, box_ns)
        k = f"He{He}"
        out.update({
            f"{k}_measured_a0_kPa": m["a0"], f"{k}_measured_a1_kPa": m["a1"], f"{k}_measured_a2_kPa": m["a2"],
            f"{k}_half_space_a0_kPa": a_hs[0], f"{k}_half_space_a2_full_slip_kPa": a_hs[2],
            f"{k}_half_space_a2_no_slip_kPa": a_hs_ns[2],
            f"{k}_half_space_to_measured_a0": a_hs[0]/m["a0"],
            f"{k}_box_a0_kPa": a_fs[0], f"{k}_box_a1_kPa": a_fs[1], f"{k}_box_a2_full_slip_kPa": a_fs[2],
            f"{k}_box_a2_no_slip_kPa": a_ns[2], f"{k}_box_a1_no_slip_kPa": a_ns[1],
            f"{k}_box_to_measured_a0": a_fs[0]/m["a0"], f"{k}_box_to_measured_a2_full_slip": a_fs[2]/m["a2"],
            f"{k}_box_F_up_kNpm": r_fs["F_up"],
            f"{k}_fe_with_tunnel_a0_kPa": fe["harm"]["a0"], f"{k}_fe_with_tunnel_a1_kPa": fe["harm"]["a1"],
            f"{k}_fe_with_tunnel_a2_kPa": fe["harm"]["a2"],
            f"{k}_fe_minus_box_a0_kPa": fe["harm"]["a0"] - a_fs[0],
        })
        # release of the initial crown-invert difference in proportion to the mean pressure
        b, a = m["before"], m["after"]
        s = a[0]/b[0] - 1
        out.update({f"{k}_a0_before_kPa": b[0], f"{k}_a1_before_kPa": b[1], f"{k}_a0_after_kPa": a[0],
                    f"{k}_a1_after_kPa": a[1], f"{k}_a1_increment_measured_kPa": a[1] - b[1],
                    f"{k}_a1_increment_release_kPa": s*b[1],
                    f"{k}_F_up_before_kNpm": -np.pi*case["tunnel"]["D"]/2*b[1]})
        a1_increments.append(a[1] - b[1])
        out[f"curves_{k}"] = dict(measured_theta_deg=m["theta"], measured_dp=m["dp"], half_space_full_slip=hs_fs.tolist(),
                                  box_full_slip=box_fs.tolist(), box_no_slip=box_ns.tolist())
    grid, fe_dp = fe_contact(io.load_json("fe", "box", "li_He12_slip_exc.json")["fe"])
    out["curves_He12"].update(fe_theta_deg=grid.tolist(), fe_full_slip=fe_dp.tolist())
    out["half_space_to_measured_a0_min"] = min(out[f"He{h}_half_space_to_measured_a0"] for h in STAGES)
    out["half_space_to_measured_a0_max"] = max(out[f"He{h}_half_space_to_measured_a0"] for h in STAGES)
    out["fe_minus_box_a0_abs_max_kPa"] = max(abs(out[f"He{h}_fe_minus_box_a0_kPa"]) for h in STAGES)
    out["measured_a1_increment_min_kPa"] = min(a1_increments)
    out["measured_a1_increment_max_kPa"] = max(a1_increments)

    # the procedure in a large rigid-base domain (force sheet) against the half-space solution
    wide = SampledFreeField.from_json(io.data_path("fe", "box", "free_field_li_He12_slip_wide.json"))
    dp_wide, _ = model_box(wide, case, 0.0, Ec_box)
    out["large_domain_a0_kPa"] = float(np.mean(dp_wide))
    out["large_domain_a2_full_slip_kPa"] = harmonics(THETA, dp_wide)[0][2]

    # soil modulus 5 and 20 MPa at He = 12 m
    fe10 = io.load_json("fe", "box", "li_He12_slip.json")["fe"]["harm"]["a2"]
    field = SampledFreeField.from_json(io.data_path("fe", "box", "free_field_li_He12_slip_exc.json"))
    a2_box10 = out["He12_box_a2_full_slip_kPa"]
    for E in (5, 20):
        fe_E = io.load_json("fe", "box", f"li_He12_slip_E{E}.json")["fe"]["harm"]["a2"]
        out[f"fe_force_sheet_a2_E{E}_kPa"] = fe_E
        out[f"fe_force_sheet_a2_factor_E{E}"] = fe_E/fe10
        dp_E, _ = model_box(field.with_modulus(E*1e3), case, 0.0, Ec_box)
        a2_E = harmonics(THETA, dp_E)[0][2]
        out[f"box_a2_full_slip_E{E}_kPa"] = a2_E
        out[f"box_a2_factor_E{E}"] = a2_E/a2_box10
    out["fe_force_sheet_a2_E10_kPa"] = fe10

    # Table 2, Case 9 (He = 12 m)
    out.update(table2_case09_measured_a0_kPa=out["He12_measured_a0_kPa"], table2_case09_measured_a2_kPa=out["He12_measured_a2_kPa"],
               table2_case09_full_slip_a0_kPa=out["He12_box_a0_kPa"], table2_case09_full_slip_a2_kPa=out["He12_box_a2_full_slip_kPa"],
               table2_case09_no_slip_a2_kPa=out["He12_box_a2_no_slip_kPa"], table2_case09_r_a0=out["He12_box_to_measured_a0"],
               table2_case09_r_a2=out["He12_box_to_measured_a2_full_slip"])
    out["rigid_base_below_invert_m"] = case["model_box"]["prototype_box"][2] - case["tunnel"]["z0"] - case["tunnel"]["D"]/2
    out["runtime_s"] = time.time() - t0
    print("Li et al. (2025), alpha = 1 (kPa)")
    for He in STAGES:
        k = f"He{He}"
        print(f"  He {He:2d}: measured a0 {out[k + '_measured_a0_kPa']:7.1f} a2 {out[k + '_measured_a2_kPa']:6.1f} | "
              f"half-space a0 {out[k + '_half_space_a0_kPa']:7.1f} ({out[k + '_half_space_to_measured_a0']:.3f}) | "
              f"box a0 {out[k + '_box_a0_kPa']:7.1f} a2 FS {out[k + '_box_a2_full_slip_kPa']:7.1f} NS "
              f"{out[k + '_box_a2_no_slip_kPa']:6.1f} | FE a0 {out[k + '_fe_with_tunnel_a0_kPa']:7.1f}")
    print(f"  large domain a0 {out['large_domain_a0_kPa']:.1f}; a2 factor FE (force sheet) E5/E20 "
          f"{out['fe_force_sheet_a2_factor_E5']:.3f}/{out['fe_force_sheet_a2_factor_E20']:.3f}, box free field "
          f"{out['box_a2_factor_E5']:.3f}/{out['box_a2_factor_E20']:.3f}; {out['runtime_s']:.0f} s")
    io.save_results("li2025_model_box", out)


if __name__ == "__main__":
    main()
