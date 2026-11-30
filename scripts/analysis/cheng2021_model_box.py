"""Case 10, Cheng et al. (2021): 1g model test with twin tunnels predicted with alpha = 1 ("Model Tests Predicted with alpha = 1", Table 2, Fig. 10(b), (c)).

Paper items reproduced:
  - measured a0 (-105 kPa), a2 (-41.0 and -27.5 kPa, left and right tunnel) and a1 (+13.3 and +12.3 kPa);
  - model-box free field: a0 = -91.9 kPa (0.87 of the measured value), full-slip and no-slip a2 = -77.5 and -26.5 kPa;
    Table 2 row of Case 10;
  - half-space free field: a0 is 0.64 of the measured value;
  - first harmonic: net upward force 148-183 kN/m before excavation and the increments 12.7 / 10.1 kPa predicted by release
    of the initial pressure difference; elastic a1 of the finite element model of the box (-39.2 kPa).
Model-box free field: finite element analysis of the box without the tunnels (fe/box/box_free_field.py, case
cheng38_slip_exc, right tunnel e = +6.5 m; the left tunnel is the mirror image), relations of "Soil-tunnel interaction" and the finite
Pasternak beam for n = 1 (tunnel_excavation.model_box). Half-space free field: Mindlin solution with n = 1 from the same
finite Pasternak beam with free ends (force input).
Inputs: data/cases/case10_cheng_2021.json, data/measured/cheng2021_ring_pressure.csv, data/fe/box/.
Output: results/cheng2021_model_box.json.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tunnel_excavation import io
from tunnel_excavation.measured_responses import harmonic_coefficients, five_term_harmonics
from tunnel_excavation.free_field import MindlinFreeField
from tunnel_excavation.model_box import SampledFreeField, axis_force_input, axis_input, axis_forces, harmonics
from tunnel_excavation.free_field import wff_rule
from tunnel_excavation.ring import earth_pressure, earth_pressure_limit

THETA = np.linspace(0, 2*np.pi, 144, endpoint=False)
NO_SLIP = 1e8


def measured(rows, side):
    """Harmonics of the change in earth pressure (Fig. 10 of the source, 16 cells; seven-term harmonic series) and five-term harmonic series of the
    pressures before and after excavation. Angle clockwise from the crown = 360 - angle counterclockwise in Fig. 10 of the source."""
    r = [q for q in rows if q["tunnel"] == side]
    th = [(360 - float(q["angle_ccw_from_crown_deg"])) % 360 for q in r]
    dp = [float(q["dp_fig"]) for q in r]
    a = harmonic_coefficients(th, dp, n=3)
    before = five_term_harmonics(th, [float(q["before_fig"]) for q in r])
    after = five_term_harmonics(th, [float(q["after_fig"]) for q in r])
    return dict(theta=th, dp=dp, a0=a[0], a1=a[1], a2=a[2], before=before, after=after)


def half_space(case, e, interface):
    exc, tun, soil = case["excavation"], case["tunnel"], case["soil"]
    ff = MindlinFreeField(exc["L"], exc["B"], exc["He"], exc["gamma"]*exc["He"], soil["nu"], soil["Es"], n_gauss=40)
    c = dict(D=tun["D"], nu=soil["nu"], e=e, z0=tun["z0"], EI_L=tun["EI_L"])
    rule = wff_rule()
    z_b = None if rule in ("force", "halfspace") else case["model_box"]["prototype_box"][2]
    n1 = axis_input(ff, c, soil["Es"], -tun["length"]/2, tun["length"]/2, rule, z_b, h=0.25)
    r = earth_pressure_limit(ff, c, THETA, 0.0, tun["Ec"], tun["t"], tun["Ec"]*tun["t"]**3/12, interface=interface, n1=n1)
    return r["dp"], r


def model_box(field, case, psi):
    tun = case["tunnel"]
    D, t, Ec = tun["D"], tun["t"], tun["Ec"]
    c = dict(D=D, nu=field.nu, e=field.e, z0=field.z0)
    EI_L = Ec*np.pi/64*(D**4 - (D - 2*t)**4)
    n1 = axis_forces(field, D, field.nu, EI_L, mode="force" if wff_rule() == "force" else "displacement")
    r = earth_pressure(field, c, THETA, 0.0, Ec, t, Ec*t**3/12, psi=psi, n1=n1)
    return r["dp"], r


def mirrored(theta_deg, dp):
    """Distribution of the left tunnel from that of the right tunnel (mirror about the vertical), sorted by angle."""
    th = (360 - np.asarray(theta_deg)) % 360
    o = np.argsort(th)
    return th[o], np.asarray(dp)[o]


def fe_contact(fe, flip):
    """Full-circle contact pressure of the model with e = +6.5 m at x = 0, interpolated at 2.5 deg; flip for the left tunnel."""
    th = np.array(fe["contact"]["theta"]) % 360
    dp = np.array(fe["contact"]["dp"])
    if flip:
        th = (360 - th) % 360
    o = np.argsort(th)
    th, dp = th[o], dp[o]
    keep = np.r_[True, np.diff(th) > 0.5]
    grid = np.linspace(0, 357.5, 144)
    return grid, np.interp(grid, th[keep], dp[keep], period=360)


def main():
    t0 = time.time()
    case = io.load_case(10)
    rows = io.read_csv("measured", "cheng2021_ring_pressure.csv")
    R = case["tunnel"]["D"]/2
    out = {"theta_deg": np.degrees(THETA).tolist()}
    field = SampledFreeField.from_json(io.data_path("fe", "box", "free_field_cheng38_slip_exc.json"))
    box_fs, r_fs = model_box(field, case, 0.0)
    box_ns, _ = model_box(field, case, NO_SLIP)
    a_fs, _ = harmonics(THETA, box_fs)
    a_ns, _ = harmonics(THETA, box_ns)
    out.update(box_a0_kPa=a_fs[0], box_a1_kPa=a_fs[1], box_a2_full_slip_kPa=a_fs[2], box_a2_no_slip_kPa=a_ns[2],
               box_a1_no_slip_kPa=a_ns[1], box_F_up_kNpm=r_fs["F_up"])
    fe = io.load_json("fe", "box", "cheng38_slip_exc.json")["fe"]
    out.update(fe_with_tunnel_a0_kPa=fe["harm"]["a0"], fe_with_tunnel_a1_kPa=fe["harm"]["a1"],
               fe_with_tunnel_a2_kPa=fe["harm"]["a2"])
    a0_meas = []
    for side, e in (("L", -6.5), ("R", 6.5)):
        m = measured(rows, side)
        hs_fs, r_hs = half_space(case, e, "full_slip")
        hs_ns, _ = half_space(case, e, "no_slip")
        a_hs, _ = harmonics(THETA, hs_fs)
        a_hs_ns, _ = harmonics(THETA, hs_ns)
        b, a = m["before"], m["after"]
        s = a[0]/b[0] - 1
        out.update({f"{side}_measured_a0_kPa": m["a0"], f"{side}_measured_a1_kPa": m["a1"], f"{side}_measured_a2_kPa": m["a2"],
                    f"{side}_half_space_a0_kPa": a_hs[0], f"{side}_half_space_a1_kPa": a_hs[1],
                    f"{side}_half_space_a2_full_slip_kPa": a_hs[2], f"{side}_half_space_a2_no_slip_kPa": a_hs_ns[2],
                    f"{side}_half_space_F_up_kNpm": r_hs["F_up"],
                    f"{side}_half_space_to_measured_a0": a_hs[0]/m["a0"], f"{side}_box_to_measured_a0": a_fs[0]/m["a0"],
                    f"{side}_box_to_measured_a2_full_slip": a_fs[2]/m["a2"],
                    f"{side}_a0_before_kPa": b[0], f"{side}_a1_before_kPa": b[1], f"{side}_a0_after_kPa": a[0],
                    f"{side}_a1_after_kPa": a[1], f"{side}_a1_increment_measured_kPa": a[1] - b[1],
                    f"{side}_a1_increment_release_kPa": s*b[1], f"{side}_F_up_before_kNpm": -np.pi*R*b[1]})
        a0_meas.append(m["a0"])
        th_box, fs_side = (np.degrees(THETA), box_fs) if side == "R" else mirrored(np.degrees(THETA), box_fs)
        _, ns_side = (None, box_ns) if side == "R" else mirrored(np.degrees(THETA), box_ns)
        grid, fe_dp = fe_contact(fe, flip=side == "L")
        out[f"curves_{side}"] = dict(measured_theta_deg=m["theta"], measured_dp=m["dp"], half_space_full_slip=hs_fs.tolist(),
                                     box_theta_deg=th_box.tolist(), box_full_slip=fs_side.tolist(), box_no_slip=ns_side.tolist(),
                                     fe_theta_deg=grid.tolist(), fe_full_slip=fe_dp.tolist())
    out["measured_a0_mean_kPa"] = float(np.mean(a0_meas))
    out["box_to_measured_a0_mean"] = a_fs[0]/out["measured_a0_mean_kPa"]
    out["half_space_to_measured_a0_mean"] = out["L_half_space_a0_kPa"]/out["measured_a0_mean_kPa"]
    out["F_up_before_min_kNpm"] = min(out["L_F_up_before_kNpm"], out["R_F_up_before_kNpm"])
    out["F_up_before_max_kNpm"] = max(out["L_F_up_before_kNpm"], out["R_F_up_before_kNpm"])
    # Table 2, Case 10 (row of the left tunnel: a0 -105 / a2 -41.0)
    out.update(table2_case10_measured_a0_kPa=out["L_measured_a0_kPa"], table2_case10_measured_a2_kPa=out["L_measured_a2_kPa"],
               table2_case10_full_slip_a0_kPa=a_fs[0], table2_case10_full_slip_a2_kPa=a_fs[2],
               table2_case10_no_slip_a2_kPa=a_ns[2], table2_case10_r_a0=out["L_box_to_measured_a0"],
               table2_case10_r_a2=out["L_box_to_measured_a2_full_slip"])
    out["runtime_s"] = time.time() - t0
    print("Cheng et al. (2021), alpha = 1 (kPa)")
    for side in ("L", "R"):
        print(f"  {side}: measured a0 {out[side + '_measured_a0_kPa']:7.2f} a1 {out[side + '_measured_a1_kPa']:6.2f} "
              f"a2 {out[side + '_measured_a2_kPa']:6.2f} | half-space a0 {out[side + '_half_space_a0_kPa']:6.2f} "
              f"({out[side + '_half_space_to_measured_a0']:.3f}) | box/measured a0 {out[side + '_box_to_measured_a0']:.4f}")
    print(f"  box a0 {a_fs[0]:.2f} a1 {a_fs[1]:.2f} a2 FS {a_fs[2]:.2f} NS {a_ns[2]:.2f}; FE a0 {fe['harm']['a0']:.2f} "
          f"a1 {fe['harm']['a1']:.2f}; {out['runtime_s']:.0f} s")
    io.save_results("cheng2021_model_box", out)


if __name__ == "__main__":
    main()
