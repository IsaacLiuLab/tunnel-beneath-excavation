"""Case 8, Mao et al. (2026), centrifuge test S, predicted with alpha = 1 ("Model tests with alpha = 1", Table 2, Fig. 10(d)-(f)).

Paper items reproduced:
  - half-space free field, full slip: crown pressure -39.5 / -30.2 / -13.8 kPa at x = 0, 8, 16 m; no slip -17.7 kPa at x = 0;
    vertical convergence 7.5 and 5.5 mm at x = 0 and 10 m;
  - displacement input of the beam (Appendix A, free-field displacement at the axis): crown pressure at x = 0;
  - model-box free field: crown pressure -54.0 / -38.3 / -15.5 kPa;
  - finite element model of the box with the tunnel: -81 kPa at the center, about half of the difference from its larger
    rigid-body (a1) component; the rigid base lies 1.2 D below the invert.
Half-space free field: Mindlin solution (alpha = 1, Es = 93 MPa, nu = 0.3), ring with Ec = 36 GPa, eta = 0.59, and the
n = 1 order from the finite Pasternak beam (66 m tunnel with free ends, (EI)_L of the intact tube, zeta = 1) with the
constants of the Pasternak beam, force input (and the displacement input for comparison).
Model-box free field: finite element analysis of the box without the tunnel, excavated soil removed (fe/box/box_free_field.py,
case mao_slip_exc, sections x = 0 ... 20 m), relations of "Soil-tunnel interaction" and the same beam loaded by the box free field. The box
calculation uses the lining modulus 0.59 x 36 GPa throughout (K_0, (EI)_r and (EI)_L).
Inputs: data/cases/case08_mao_test_S.json, data/measured/mao2026_crown_pressure.csv, mao2026_vertical_convergence.csv,
data/fe/box/free_field_mao_slip_exc.json, data/fe/box/mao_slip_exc.json.
Output: results/mao2026_test_S.json.
"""
import copy
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tunnel_excavation import io
from tunnel_excavation.free_field import MindlinFreeField
from tunnel_excavation.model_box import SampledFreeField, axis_forces, first_order_forces, harmonics
from tunnel_excavation.ring import earth_pressure, ring_response

THETA = np.linspace(0, 2*np.pi, 144, endpoint=False)
NO_SLIP = 1e8
MODEL_SCALE = 80.0


def tube_I(D, t):
    return np.pi/64*(D**4 - (D - 2*t)**4)


def half_space(case, sections, h=0.5):
    """Crown pressure, ring pressure at x = 0 and vertical convergence along the tunnel with the Mindlin free field."""
    exc, tun, soil = case["excavation"], case["tunnel"], case["soil"]
    D, t, Ec, eta = tun["D"], tun["t"], tun["Ec"], tun["eta"]
    ff = MindlinFreeField(exc["L"], exc["B"], exc["He"], exc["gamma"]*exc["He"], soil["nu"], soil["Es"], n_gauss=40)
    c = dict(D=D, nu=soil["nu"], e=exc["e"], z0=tun["z0"])
    EI_L = tun["zeta"]*Ec*tube_I(D, t)
    half = tun["length"]/2
    x = np.linspace(-half, half, int(round(2*half/h)) + 1)
    _, uy, uz = ff.u(x, np.full_like(x, c["e"]), np.full_like(x, c["z0"]))
    lateral, up = uy, -uz                       # free-field displacement at the tunnel axis (Appendix A)
    q_l = D*ff.stress(x, np.full_like(x, c["e"]), np.full_like(x, c["z0"]))["szz"]
    beams = {mode: first_order_forces(x, up, lateral, q_l, D, soil["nu"], soil["Es"], EI_L, mode) for mode in
             ("force", "displacement")}
    from tunnel_excavation.free_field import wff_rule
    if wff_rule() != "force":
        beams["force"] = beams["displacement"]      # the keys named "force" below then hold the displacement-input values
    EI_ring = eta*Ec*t**3/12
    out = {lab: dict(crown_force=[], crown_displacement=[], dDv_mm=[], a0=[], a2=[]) for lab in ("full_slip", "no_slip")}
    ring_x0 = {}
    for x0 in sections:
        for lab, psi in (("full_slip", 0.0), ("no_slip", NO_SLIP)):
            res = {}
            for mode, b in beams.items():
                res[mode] = earth_pressure(ff, c, THETA, x0, Ec, t, EI_ring, psi=psi,
                                           n1=dict(x=b["x"], F_up=b["F_up"], F_y=b["F_y"]))["dp"]
            rr = ring_response(ff, c, THETA, x0, Ec, t, EI_ring, psi=psi)
            o = out[lab]
            o["crown_force"].append(float(res["force"][0]))
            o["crown_displacement"].append(float(res["displacement"][0]))
            o["dDv_mm"].append(1e3*rr["dDv"])
            a, _ = harmonics(THETA, res["force"])
            o["a0"].append(a[0])
            o["a2"].append(a[2])
            if x0 == 0.0:
                ring_x0[lab] = {mode: v.tolist() for mode, v in res.items()}
    axis_heave_mm = 1e3*float(np.interp(0.0, x, beams["force"]["w"]))
    return out, ring_x0, axis_heave_mm


def model_box(case, field):
    """Crown pressure along the tunnel and the ring at x = 0 with the model-box free field."""
    tun = case["tunnel"]
    D, t = tun["D"], tun["t"]
    Ec = case["model_box"]["Ec"]
    c = dict(D=D, nu=field.nu, e=field.e, z0=field.z0)
    from tunnel_excavation.free_field import wff_rule
    n1 = axis_forces(field, D, field.nu, Ec*tube_I(D, t), mode="force" if wff_rule() == "force" else "displacement")
    out = {lab: dict(crown=[], a0=[], a1=[], a2=[]) for lab in ("full_slip", "no_slip")}
    ring_x0 = {}
    for x0 in field.stations:
        for lab, psi in (("full_slip", 0.0), ("no_slip", NO_SLIP)):
            dp = earth_pressure(field, c, THETA, x0, Ec, t, Ec*t**3/12, psi=psi, n1=n1)["dp"]
            a, _ = harmonics(THETA, dp)
            o = out[lab]
            o["crown"].append(float(dp[0]))
            o["a0"].append(a[0])
            o["a1"].append(a[1])
            o["a2"].append(a[2])
            if x0 == 0.0:
                ring_x0[lab] = dp.tolist()
    return out, ring_x0, float(np.interp(0.0, n1["x"], n1["F_up"]))


def fe_along_tunnel(fe):
    """Crown pressure and vertical convergence (crown minus invert displacement, mm) of the box with the tunnel."""
    cx, cp = np.array(fe["crown_dp"]["x"]), np.array(fe["crown_dp"]["dp"])
    o = np.argsort(cx)
    xc = np.array(fe["crown"]["x"])
    wi = np.interp(xc, fe["invert"]["x"], fe["invert"]["w"])
    dDv = 1e3*(np.array(fe["crown"]["w"]) - wi)
    oc = np.argsort(xc)
    th = np.array(fe["contact"]["theta"]) % 360
    dp = np.array(fe["contact"]["dp"])
    th, dp = np.r_[th, (360 - th) % 360], np.r_[dp, dp]
    k = np.argsort(th)
    th, dp = th[k], dp[k]
    keep = np.r_[True, np.diff(th) > 0.5]
    grid = np.linspace(0, 357.5, 144)
    return dict(crown_x=cx[o].tolist(), crown_dp=cp[o].tolist(), dDv_x=xc[oc].tolist(), dDv_mm=dDv[oc].tolist(),
                ring_theta_deg=grid.tolist(), ring_dp=np.interp(grid, th[keep], dp[keep], period=360).tolist())


def main():
    t0 = time.time()
    case = io.load_case(8)
    crown = io.read_csv("measured", "mao2026_crown_pressure.csv")
    conv = io.read_csv("measured", "mao2026_vertical_convergence.csv")
    meas = dict(x=[float(r["x_m"]) for r in crown], dp_exc=[float(r["dp_excavation_kPa"]) for r in crown],
                dp_all=[float(r["dp_excavation_dewatering_kPa"]) for r in crown], xD=[float(r["x_m"]) for r in conv],
                dDv_exc_mm=[MODEL_SCALE*(float(r["dDv_model_after_excavation_mm"]) - float(r["dDv_model_after_dewatering_mm"]))
                            for r in conv],
                dDv_all_mm=[MODEL_SCALE*float(r["dDv_model_after_excavation_mm"]) for r in conv])
    sections = [float(v) for v in range(0, 33)]
    hs, hs_ring, axis_heave = half_space(case, sections)
    field = SampledFreeField.from_json(io.data_path("fe", "box", "free_field_mao_slip_exc.json"))
    box, box_ring, box_F_up = model_box(case, field)
    fe = io.load_json("fe", "box", "mao_slip_exc.json")["fe"]
    fe_x = fe_along_tunnel(fe)

    def at(values, xs, x0):
        return float(np.interp(x0, xs, values))
    fs, ns = hs["full_slip"], hs["no_slip"]
    out = dict(measured=meas, sections_m=sections, half_space=hs, half_space_ring_x0=hs_ring, box_sections_m=field.stations,
               box=box, box_ring_x0=box_ring, fe=fe_x, theta_deg=np.degrees(THETA).tolist())
    for x0 in (0.0, 8.0, 16.0):
        tag = f"x{x0:g}"
        out[f"half_space_crown_full_slip_{tag}_kPa"] = at(fs["crown_force"], sections, x0)
        out[f"half_space_crown_no_slip_{tag}_kPa"] = at(ns["crown_force"], sections, x0)
        out[f"half_space_crown_displacement_input_{tag}_kPa"] = at(fs["crown_displacement"], sections, x0)
        out[f"box_crown_full_slip_{tag}_kPa"] = at(box["full_slip"]["crown"], field.stations, x0)
        out[f"box_crown_no_slip_{tag}_kPa"] = at(box["no_slip"]["crown"], field.stations, x0)
    # crown pressure at x = 0 over the modulus range of Table 1 (60-140 MPa), full slip, force input: the uncertainty from
    # the unreported soil modulus, compared with the difference between the two beam inputs
    for Es in (60e3, 140e3):
        varied = copy.deepcopy(case)
        varied["soil"]["Es"] = Es
        out[f"half_space_crown_full_slip_x0_Es{Es/1e3:g}_kPa"] = half_space(varied, [0.0])[0]["full_slip"]["crown_force"][0]
    for i, x0 in enumerate(meas["x"]):
        out[f"measured_crown_x{x0:g}_kPa"] = meas["dp_exc"][i]
    for i, x0 in enumerate(meas["xD"]):
        out[f"measured_dDv_x{x0:g}_mm"] = meas["dDv_exc_mm"][i]
        out[f"half_space_dDv_full_slip_x{x0:g}_mm"] = at(fs["dDv_mm"], sections, x0)
        out[f"dDv_ratio_x{x0:g}"] = out[f"half_space_dDv_full_slip_x{x0:g}_mm"]/meas["dDv_exc_mm"][i]
    out["half_space_axis_heave_x0_mm"] = axis_heave
    out["box_F_up_x0_kNpm"] = box_F_up
    out["box_a0_x0_kPa"] = box["full_slip"]["a0"][0]
    out["box_a1_x0_kPa"] = box["full_slip"]["a1"][0]
    out["box_a2_full_slip_x0_kPa"] = box["full_slip"]["a2"][0]
    out["box_crown_to_measured_x0"] = out["box_crown_full_slip_x0_kPa"]/meas["dp_exc"][0]
    # finite element model of the box with the tunnel at the center
    out["fe_crown_x0_kPa"] = fe_x["crown_dp"][0]
    out["fe_a0_x0_kPa"] = fe["harm"]["a0"]
    out["fe_a1_x0_kPa"] = fe["harm"]["a1"]
    out["fe_a2_x0_kPa"] = fe["harm"]["a2"]
    out["fe_minus_box_crown_x0_kPa"] = out["fe_crown_x0_kPa"] - out["box_crown_full_slip_x0_kPa"]
    out["fe_minus_box_a1_x0_kPa"] = out["fe_a1_x0_kPa"] - out["box_a1_x0_kPa"]
    out["rigid_body_share_of_fe_minus_box_crown"] = out["fe_minus_box_a1_x0_kPa"]/out["fe_minus_box_crown_x0_kPa"]
    g = io.load_json("fe", "box", "mao_slip_exc.json")["case"]["geo"]
    out["rigid_base_below_invert_m"] = g["Hz"] - g["z0"] - g["R"]
    out["rigid_base_below_invert_over_D"] = out["rigid_base_below_invert_m"]/(2*g["R"])
    # Table 2, Case 8
    out.update(table2_case08_measured_crown_kPa=meas["dp_exc"][0], table2_case08_full_slip_crown_kPa=out["box_crown_full_slip_x0_kPa"],
               table2_case08_half_space_crown_kPa=out["half_space_crown_full_slip_x0_kPa"],
               table2_case08_r_crown=out["box_crown_to_measured_x0"],
               table2_case08_measured_dDv_x0_mm=meas["dDv_exc_mm"][0], table2_case08_measured_dDv_x10_mm=meas["dDv_exc_mm"][1],
               table2_case08_full_slip_dDv_x0_mm=out["half_space_dDv_full_slip_x0_mm"],
               table2_case08_full_slip_dDv_x10_mm=out["half_space_dDv_full_slip_x10_mm"],
               table2_case08_r_dDv_x0=out["dDv_ratio_x0"], table2_case08_r_dDv_x10=out["dDv_ratio_x10"])
    out["runtime_s"] = time.time() - t0
    print("Mao et al. (2026), test S, alpha = 1")
    print("  crown (kPa) x = 0/8/16: half-space FS", [round(out[f"half_space_crown_full_slip_x{v}_kPa"], 2) for v in (0, 8, 16)],
          "NS", round(out["half_space_crown_no_slip_x0_kPa"], 2), "displacement input",
          round(out["half_space_crown_displacement_input_x0_kPa"], 2), "| box FS",
          [round(out[f"box_crown_full_slip_x{v}_kPa"], 2) for v in (0, 8, 16)])
    print(f"  dDv (mm) x = 0/10: {out['half_space_dDv_full_slip_x0_mm']:.2f} / {out['half_space_dDv_full_slip_x10_mm']:.2f} "
          f"(measured {meas['dDv_exc_mm'][0]:.2f} / {meas['dDv_exc_mm'][1]:.2f})")
    print(f"  FE crown {out['fe_crown_x0_kPa']:.1f}, a1 FE {out['fe_a1_x0_kPa']:.2f} box {out['box_a1_x0_kPa']:.2f}, "
          f"share {out['rigid_body_share_of_fe_minus_box_crown']:.3f}; base {out['rigid_base_below_invert_over_D']:.3f} D; "
          f"{out['runtime_s']:.0f} s")
    io.save_results("mao2026_test_S", out)


if __name__ == "__main__":
    main()
