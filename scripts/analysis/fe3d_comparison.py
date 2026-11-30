"""Comparison of the analytical solution with the three-dimensional elastic finite element analyses ("Comparison with 3D finite element analyses").

Paper items: "Finite element model" (mesh, domain and free-field checks), "Earth pressure and bending moment" (earth
pressure and bending moment of the four matched cases, no slip, bedded ring model, rigid-body harmonic a1), "Effect of the ground below
the tunnel" (heave and the ground below the tunnel), the corresponding statements of the Abstract
and Conclusions; data of Figs. 3 and 4 (Fig. 3(a) is the mesh).

Inputs
  data/fe/fe3d/results/<case>_<mesh>.json  archived finite element runs (case definition "case" and results "fe")
  data/fe/fe3d/summary.json                archived summary of the runs (checked against the results here)
  data/fe/fe3d/ff_check.json               archived free-field runs without the tunnel
The finite element values are archived data. The analytical counterparts are recomputed here with the package from the
case definitions: the excavation center x = 0 of a tunnel under the center (e = 0), eta = 1 (the lining is a continuous
tube with Poisson's ratio zero), n_gauss = 40, n_max = 12, 144 points around the ring, force-input beam for
the n = 1 order on the grid x = -400 ... 400 m with spacing 0.5 m.
Output: results/fe3d_comparison.json (scalars quoted in the paper at the top level; per-case rows and ring curves).
"""
import json
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "fe", "fe3d"))
from tunnel_excavation.free_field import MindlinFreeField, wff_rule
from tunnel_excavation.ring import earth_pressure, ring_response
from tunnel_excavation.bedded_ring import bedded_ring_response
from tunnel_excavation.beam import subgrade_kD, shear_layer_Gp, pasternak_beam_fft, displacement_beam_fft_direct
from tunnel_excavation.io import data_path, save_results
from fe_results import summary as fe_summary

THETA = np.linspace(0, 2*np.pi, 144, endpoint=False)
PSI = {"full_slip": 0.0, "no_slip": 1e8}

REFERENCE = "B1_slip_h03"                     # reference case, finest mesh of the matched comparisons
MATCHED_FULL_SLIP = ["B1_slip_h03", "B2_clear05D_slip_h04", "B3_clear2D_slip_h04", "B4_E90_slip_h04"]
MATCHED_NO_SLIP = ["B1_bond_h04", "B4_E90_bond_h04"]
MESH_STUDY = [(0.6, "B1_slip_h06"), (0.4, "B1_slip_h04"), (0.3, "B1_slip_h03"), (0.25, "B1_slip_h025")]
DOMAIN_STUDY = [(0.75, "D1_small_slip_h04"), (1.0, "B1_slip_h04"), (1.5, "D2_large_slip_h04")]
BASE_DEPTHS = [25, 28, 34, 45, 65, 100]       # depth of the fixed bottom boundary (m), "Effect of the ground below the tunnel"
MODULUS_PROFILES = ["G1_lin_base65_slip_h04", "G2_sqrt_base65_slip_h04", "G3_lin_base34_slip_h04"]
MESH_QUANTITIES = ["a0", "M", "dDv", "w_axis"]


def analytical(geo, mat):
    """Analytical responses at the excavation center for full slip, no slip and the bedded ring model."""
    R, t, z0 = geo["R"], geo["t"], geo["z0"]
    D = 2*R
    Es, nu, Ec, q = mat["Es"], mat["nus"], mat["Ec"], mat["q"]
    ff = MindlinFreeField(geo["Lp"], geo["Bp"], geo["He"], q, nu, Es, n_gauss=40)
    EI_L = Ec*np.pi*(R**4 - (R - t)**4)/4          # continuous tube
    EI_ring = Ec*t**3/12                           # eta = 1
    c = dict(D=D, z0=z0, e=0.0, nu=nu)
    # force-input beam: the load q_l = D dsigma_z is sampled on the FFT grid itself
    x = np.arange(-400.0, 400.0, 0.5)
    q_l = ff.sigma_z(x, np.zeros_like(x), np.full_like(x, z0))*D
    k_D, G_p = subgrade_kD(Es, nu, D, EI_L), shear_layer_Gp(Es, nu, D)
    beam = pasternak_beam_fft(x, np.zeros_like(x), q_l, D, EI_L, k_D, G_p, "force", dx=0.5, half=400.0)

    # reference cases have Mindlin displacements on the far boundaries, so z_b is infinite for every rule)
    w_ff = -ff.u(x, np.zeros_like(x), np.full_like(x, z0))[2]
    w_d, F_d = displacement_beam_fft_direct(w_ff, 0.5, EI_L, k_D, G_p)
    force_rule = wff_rule() == "force"
    n1 = dict(x=beam["x"], F_up=beam["F_up"] if force_rule else F_d, F_y=np.zeros_like(beam["x"]))
    out = dict(theta_deg=np.degrees(THETA))
    for interface, psi in PSI.items():
        ep = earth_pressure(ff, c, THETA, 0.0, Ec, t, EI_ring, psi=psi, n1=n1)
        rr = ring_response(ff, c, THETA, 0.0, Ec, t, EI_ring, psi=psi)
        out[interface] = dict(dp=ep["dp"], M=rr["M"], a0=float(ep["dp0"]),
                              a1=float(2*np.mean(ep["dp1"]*np.cos(THETA))),
                              a2=float(2*np.mean(ep["dp"]*np.cos(2*THETA))),
                              Mmax=float(np.max(np.abs(rr["M"]))), M_crown=float(rr["M"][0]),
                              dDv_mm=1e3*rr["dDv"], dDh_mm=1e3*rr["dDh"], lift_mm=1e3*float(rr["u_r"][0]))
    bedded = bedded_ring_response(ff, c, THETA, 0.0, Ec, t, EI_ring)
    out["bedded"] = dict(M=bedded["M"], Mmax=float(np.max(np.abs(bedded["M"]))), dDv_mm=1e3*bedded["dDv"],
                         k_r=bedded["k_r"])
    near = (beam["x"] >= 0) & (beam["x"] <= geo["Lx"])
    i0 = int(np.argmin(np.abs(beam["x"])))
    out["beam"] = dict(x=beam["x"][near][::2], w_mm=1e3*beam["w"][near][::2], w0_mm=1e3*float(beam["w"][i0]),
                       F_up0=float(beam["F_up"][i0]), EI_L=EI_L, k_D=k_D, G_p=G_p,
                       w_disp_mm=1e3*w_d[near][::2], w0_disp_mm=1e3*float(w_d[i0]), F_up0_disp=float(F_d[i0]),
                       a1_force=float(-beam["F_up"][i0]/(np.pi*R)), a1_disp=float(-F_d[i0]/(np.pi*R)))
    out["free_field_axis_heave_mm"] = float(-1e3*ff.u(0.0, 0.0, z0)[2][0])
    return out


def analytical_key(case):
    g, m = case["geo"], case["mat"]
    return tuple(float(v) for v in (g["Lp"], g["Bp"], g["He"], g["R"], g["t"], g["z0"], m["Es"], m["nus"], m["Ec"], m["q"]))


def main():
    t0 = time.time()
    folder = data_path("fe", "fe3d", "results")
    archived = json.load(open(data_path("fe", "fe3d", "summary.json")))
    names = sorted(f[:-5] for f in os.listdir(folder) if f.endswith(".json"))
    runs = {n: json.load(open(os.path.join(folder, n + ".json"))) for n in names}

    # analytical solution, once per distinct set of analytical inputs
    sets, set_of = {}, {}
    for n in names:
        key = analytical_key(runs[n]["case"])
        if key not in sets:
            sets[key] = analytical(runs[n]["case"]["geo"], runs[n]["case"]["mat"])
        set_of[n] = key

    rows, check_fe, check_an = {}, 0.0, 0.0
    for n in names:
        case, fe = runs[n]["case"], runs[n]["fe"]
        an = sets[set_of[n]]
        interface = "no_slip" if case["interface"] == "bond" else "full_slip"
        a = an[interface]
        row = dict(interface=interface, nodes=fe["nodes"], cg_iterations=fe["solver"]["iters"], **fe_summary(fe))
        row.update(an_a0=a["a0"], an_a1=a["a1"], an_a2=a["a2"], an_M=a["Mmax"], an_M_crown=a["M_crown"],
                   an_dDv=a["dDv_mm"], an_lift=a["lift_mm"], conv_M=an["bedded"]["Mmax"], conv_dDv=an["bedded"]["dDv_mm"],
                   beam_w=an["beam"]["w0_mm"], ff_w=an["free_field_axis_heave_mm"],
                   beam_w_disp=an["beam"]["w0_disp_mm"], an_a1_force=an["beam"]["a1_force"], an_a1_disp=an["beam"]["a1_disp"],
                   fe_M_crown=float(np.array(fe["hoop"]["M"])[np.argmin(np.abs(np.array(fe["hoop"]["theta"])))]))
        rows[n] = row
        old = archived[n]
        check_fe = max(check_fe, max(abs(row[k] - old[k]) for k in old if k.startswith("fe_")))
        check_an = max(check_an, max(abs(row[k]/old[k] - 1) for k in old
                                     if (k.startswith(("an_", "conv_")) and k != "an_a1") or k in ("beam_w", "ff_w")))

    def ratio(case, q):
        return rows[case][f"fe_{q}"]/rows[case][f"an_{q}"]

    S = rows
    ref = S[REFERENCE]
    res = dict(paper_items="Comparison with 3D finite element analyses (Finite element model, Earth pressure and bending moment, Effect of the ground below the tunnel), Abstract, Conclusions, Figs. 3 and 4")

    # "Finite element model": geometry of the reference case and numerical checks
    g = runs[REFERENCE]["case"]["geo"]
    res["reference_domain_length_m"] = 2*g["Lx"]
    res["reference_domain_width_m"] = 2*g["Ly"]
    res["reference_domain_depth_m"] = g["Hz"]
    ffc = json.load(open(data_path("fe", "fe3d", "ff_check.json")))["mindlin_halfspace"]
    res["fe_free_field_displacement_error_max_pct"] = 100*max(
        abs(ffc[p]["uz_mm"]/ffc[p]["mindlin"]["uz_mm"] - 1) for p in ("crown", "axis", "invert"))
    finest = S["B1_slip_h025"]
    res["mesh_change_a0_M_dDv_w_max_pct"] = 100*max(abs(S[c][f"fe_{q}"]/finest[f"fe_{q}"] - 1)
                                                   for _, c in MESH_STUDY[:-1] for q in MESH_QUANTITIES)
    res["mesh_change_a2_max_pct"] = 100*max(abs(S[c]["fe_a2"]/finest["fe_a2"] - 1) for _, c in MESH_STUDY[:-1])
    res["mesh_change_a2_two_finest_pct"] = 100*abs(S["B1_slip_h03"]["fe_a2"]/finest["fe_a2"] - 1)
    largest = S["D2_large_slip_h04"]
    res["domain_change_max_pct"] = 100*max(abs(S[c][f"fe_{q}"]/largest[f"fe_{q}"] - 1)
                                           for _, c in DOMAIN_STUDY[:-1] for q in MESH_QUANTITIES + ["a2"])
    for label, rows_ in (("mesh", MESH_STUDY), ("domain", DOMAIN_STUDY)):
        base = rows_[-1][1]
        res[f"{label}_sweep"] = dict(x=[v for v, _ in rows_], cases=[c for _, c in rows_], reference=base,
                                     difference_pct={q: [100*(S[c][f"fe_{q}"]/S[base][f"fe_{q}"] - 1) for _, c in rows_]
                                                     for q in ["a0", "a2", "M", "dDv", "w_axis"]})

    # "Earth pressure and bending moment": four matched cases under full slip, two under no slip
    a0_err = [abs(ratio(c, "a0") - 1) for c in MATCHED_FULL_SLIP]
    M_err = [abs(ratio(c, "M") - 1) for c in MATCHED_FULL_SLIP]
    res["full_slip_a0_error_max_pct"] = 100*max(a0_err)
    res["full_slip_Mmax_error_max_pct"] = 100*max(M_err)
    res["reference_crown_moment_analytical_kNm_per_m"] = ref["an_M_crown"]
    res["reference_crown_moment_fe_kNm_per_m"] = ref["fe_M_crown"]
    res["reference_Mmax_analytical_kNm_per_m"] = ref["an_M"]
    res["reference_Mmax_fe_kNm_per_m"] = ref["fe_M"]
    a2_more = [100*(ratio(c, "a2") - 1) for c in MATCHED_FULL_SLIP]
    dDv_less = [100*(1 - ratio(c, "dDv")) for c in MATCHED_FULL_SLIP]
    res["fe_a2_larger_min_pct"], res["fe_a2_larger_max_pct"] = min(a2_more), max(a2_more)
    res["fe_convergence_smaller_min_pct"], res["fe_convergence_smaller_max_pct"] = min(dDv_less), max(dDv_less)
    M_less = [100*(1 - ratio(c, "M")) for c in MATCHED_NO_SLIP]
    res["no_slip_fe_moment_smaller_min_pct"], res["no_slip_fe_moment_smaller_max_pct"] = min(M_less), max(M_less)
    res["E90_no_slip_a2_fe_kPa"] = S["B4_E90_bond_h04"]["fe_a2"]
    res["E90_no_slip_a2_analytical_kPa"] = S["B4_E90_bond_h04"]["an_a2"]
    bedded_share = [S[c]["conv_M"]/S[c]["fe_M"] for c in MATCHED_FULL_SLIP]
    res["bedded_ring_Mmax_over_fe_min"], res["bedded_ring_Mmax_over_fe_max"] = min(bedded_share), max(bedded_share)
    res["reference_a1_fe_kPa"] = ref["fe_a1"]
    res["reference_a1_force_input_beam_kPa"] = ref["an_a1_force"]
    res["reference_a1_displacement_input_beam_kPa"] = ref["an_a1_disp"]
    res["reference_a1_analytical_kPa"] = ref["an_a1"]
    res["matched_cases"] = {c: dict(a0_ratio=ratio(c, "a0"), Mmax_ratio=ratio(c, "M"), a2_ratio=ratio(c, "a2"),
                                    dDv_ratio=ratio(c, "dDv"), bedded_over_fe_Mmax=S[c]["conv_M"]/S[c]["fe_M"])
                            for c in MATCHED_FULL_SLIP + MATCHED_NO_SLIP}

    # "Effect of the ground below the tunnel": heave and the ground below the tunnel
    D = 2*g["R"]
    invert = g["z0"] + g["R"]
    res["reference_fe_axis_heave_mm"] = ref["fe_w_axis"]
    res["reference_free_field_heave_mm"] = ref["ff_w"]
    res["reference_force_input_beam_heave_mm"] = ref["beam_w"]
    res["reference_displacement_input_beam_heave_mm"] = ref["beam_w_disp"]
    gb = runs["H_base25_slip_h04"]["case"]["geo"]
    res["heave_study_domain_length_m"] = 2*gb["Lx"]
    res["heave_study_domain_width_m"] = 2*gb["Ly"]
    base = {hb: S[f"H_base{hb}_slip_h04"] for hb in BASE_DEPTHS}
    hb_over_D = {hb: (hb - invert)/D for hb in BASE_DEPTHS}
    res["base_shallowest_hb_over_D"] = hb_over_D[BASE_DEPTHS[0]]
    res["base_deepest_hb_over_D"] = hb_over_D[BASE_DEPTHS[-1]]
    res["base34_hb_over_D"] = hb_over_D[34]
    res["base65_hb_over_D"] = hb_over_D[65]
    res["heave_base_shallowest_mm"] = base[BASE_DEPTHS[0]]["fe_w_axis"]
    res["heave_base_deepest_mm"] = base[BASE_DEPTHS[-1]]["fe_w_axis"]
    res["heave_base65_uniform_mm"] = base[65]["fe_w_axis"]
    res["heave_base65_modulus_linear_mm"] = S["G1_lin_base65_slip_h04"]["fe_w_axis"]
    M_excess = [100*(base[hb]["fe_M"]/base[hb]["an_M"] - 1) for hb in BASE_DEPTHS]
    res["uniform_soil_fe_moment_excess_min_pct"], res["uniform_soil_fe_moment_excess_max_pct"] = min(M_excess), max(M_excess)
    res["uniform_soil_a0_error_base_below_4D_max_pct"] = 100*max(abs(base[hb]["fe_a0"]/base[hb]["an_a0"] - 1)
                                                               for hb in BASE_DEPTHS if hb_over_D[hb] > 4.0)
    res["uniform_soil_a0_error_base_below_3p5D_max_pct"] = 100*max(abs(base[hb]["fe_a0"]/base[hb]["an_a0"] - 1)
                                                                 for hb in BASE_DEPTHS if hb_over_D[hb] > 3.5)
    lin = [S["G1_lin_base65_slip_h04"], S["G3_lin_base34_slip_h04"]]
    a0_up = [100*(r["fe_a0"]/r["an_a0"] - 1) for r in lin]
    M_up = [100*(r["fe_M"]/r["an_M"] - 1) for r in lin]
    res["modulus_increasing_a0_rise_min_pct"], res["modulus_increasing_a0_rise_max_pct"] = min(a0_up), max(a0_up)
    res["modulus_increasing_moment_rise_min_pct"], res["modulus_increasing_moment_rise_max_pct"] = min(M_up), max(M_up)
    ex, sheet = S["B5_excavated_slip_h04"], S["B1_slip_h04"]
    res["excavated_soil_a0_rise_pct"] = 100*(ex["fe_a0"]/sheet["fe_a0"] - 1)
    res["excavated_soil_moment_rise_pct"] = 100*(ex["fe_M"]/sheet["fe_M"] - 1)
    res["hb_over_D_all"] = [hb_over_D[hb] for hb in BASE_DEPTHS]

    # curves for Figs. 3 and 4 (analytical part; the finite element part is read from data/fe/fe3d/results)
    curves = {}
    for n in ["B1_slip_h03", "B2_clear05D_slip_h04", "B3_clear2D_slip_h04", "B4_E90_slip_h04"]:
        an = sets[set_of[n]]
        curves[n] = dict(theta_deg=an["theta_deg"], dp_full_slip=an["full_slip"]["dp"], dp_no_slip=an["no_slip"]["dp"],
                         M_full_slip=an["full_slip"]["M"], M_no_slip=an["no_slip"]["M"], M_bedded=an["bedded"]["M"],
                         beam_x=an["beam"]["x"], beam_w_mm=an["beam"]["w_mm"], beam_w_disp_mm=an["beam"]["w_disp_mm"])
    res["curves"] = curves
    res["beam_constants"] = {k: sets[set_of[REFERENCE]]["beam"][k] for k in ("EI_L", "k_D", "G_p")}
    res["cases"] = rows
    res["checks"] = dict(fe_scalars_vs_archived_summary_max_abs_diff=check_fe,
                         analytical_vs_archived_summary_max_rel_diff=check_an)
    res["runtime_s"] = time.time() - t0
    print("written", save_results("fe3d_comparison", res))
    for k, v in res.items():
        if isinstance(v, float):
            print(f"  {k} = {v:.6g}")


if __name__ == "__main__":
    main()
