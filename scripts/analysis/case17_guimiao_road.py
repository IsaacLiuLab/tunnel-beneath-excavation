"""Case 17, Guimiao Road in Shenzhen (Meng et al. 2020, 2022): responses of the left line at alpha = 1.

Paper items: derived inputs of Table 1 (Es = 52-78 MPa, hardening-soil unloading modulus; He, z0 and q from the source
elevations and unit weights) and the alpha = 1 responses from which alpha of Case 17 is derived in field_cases_14_18.py
(Table 2, "Bending moment and convergence" and "Tunnel heave").

Model:
  - plane section of the long collinear pit: L = 300 m, B = 49.7 m, He = 17.1 m, q = total weight of the removed fill
    and gravelly clay; left line at e = -11.75 m, section x = 0; homogeneous half-space with Es = 52 or 78 MPa;
  - ring with (EI)_r = eta Ec t^3/12, 144 points around the ring, full slip (psi = 0) and no slip (psi = 1e6);
  - bedded ring model: Eq. (33) with I = t^3/12 of the lining (Ec, t), as printed under Eq. (33);
  - crown heave: free-field heave of the axis above the strongly weathered granite base at El. -76.3 (Eq. 31) with the
    hardening-soil unloading modulus of each layer, plus the full-slip radial displacement of the crown.
    There is no beam: the layered free-field heave is taken as the tunnel heave, as at Toronto ("Tunnel heave" and Discussion, "Applicability and parameter selection").
Inputs: data/cases/case17_shenzhen_guimiao_road.json, data/measured/meng2020_guimiao_road.csv.
Output: results/case17_guimiao_road.json.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tunnel_excavation import io
from tunnel_excavation.free_field import MindlinFreeField, layered_heave, wff_rule, ground_below, base_depth
from tunnel_excavation.ring import ring_response
from tunnel_excavation.bedded_ring import bedded_ring_response

THETA = np.linspace(0, 2*np.pi, 144, endpoint=False)
NO_SLIP = 1e6          # psi of the no-slip limit


def hs_unloading_modulus(depth, case, layer=None):
    """Hardening-soil unloading modulus E_ur (kPa) before excavation at the given depths below ground.

    E_ur = E_ur_ref ((c cot phi + sigma_3')/(c cot phi + p_ref))^m, sigma_3' = K0 (sigma_v - u), with the parameters of
    the layer that contains the point, or of the layer named by `layer` (index) at the stress of the point."""
    soil, elev = case["soil"], case["elevations"]
    layers = soil["layers"]
    out = np.zeros(np.size(depth))
    for i, z in enumerate(np.atleast_1d(np.asarray(depth, float))):
        el = elev["ground"] - z
        sigma_v, top, home = 0.0, elev["ground"], None
        for j, lay in enumerate(layers):
            bottom = max(lay["bottom_elevation"], el)
            sigma_v += lay["gamma"]*(top - bottom)
            top = lay["bottom_elevation"]
            if el >= lay["bottom_elevation"]:
                home = j
                break
        par = layers[home if layer is None else layer]
        u = soil["gamma_w"]*max(0.0, elev["water_table"] - el)
        cc = par["c"]/np.tan(np.radians(par["phi_deg"]))
        s3 = par["K0"]*(sigma_v - u)
        out[i] = par["E_ur_ref"]*((cc + s3)/(cc + soil["p_ref"]))**par["m"]
    return out


def hs_modulus_layer8_at_axis(case):
    """Layer 8 parameters at the axis stress, with the gravelly clay unit weight continued below the fill."""
    soil, elev = case["soil"], case["elevations"]
    fill, clay = soil["layers"][0], soil["layers"][1]
    z0 = case["tunnel"]["z0"]
    t_fill = elev["ground"] - fill["bottom_elevation"]
    sigma_v = fill["gamma"]*t_fill + clay["gamma"]*(z0 - t_fill)
    u = soil["gamma_w"]*(elev["water_table"] - (elev["ground"] - z0))
    cc = clay["c"]/np.tan(np.radians(clay["phi_deg"]))
    return clay["E_ur_ref"]*((cc + clay["K0"]*(sigma_v - u))/(cc + soil["p_ref"]))**clay["m"]


def response(case, Es):
    """Convergence and crown heave (mm) at alpha = 1 for the soil modulus Es of the half-space."""
    exc, tun, elev, nu = case["excavation"], case["tunnel"], case["elevations"], case["soil"]["nu"]
    ff = MindlinFreeField(exc["L"], exc["B"], exc["He"], exc["q"], nu, Es, n_gauss=40)
    c = dict(D=tun["D"], nu=nu, e=exc["e"], z0=tun["z0"])
    EI_ring = tun["eta"]*tun["Ec"]*tun["t"]**3/12
    out = {}
    for name, psi in (("full_slip", 0.0), ("no_slip", NO_SLIP)):
        r = ring_response(ff, c, THETA, exc["x0"], tun["Ec"], tun["t"], EI_ring, psi=psi)
        out[name] = dict(dDv_mm=1e3*r["dDv"], dDh_mm=1e3*r["dDh"], ur_crown_mm=1e3*float(r["u_r"][0]),
                         Mmax=float(np.abs(r["M"]).max()))
    rb = bedded_ring_response(ff, c, THETA, exc["x0"], tun["Ec"], tun["t"], EI_ring)
    out["bedded"] = dict(dDv_mm=1e3*rb["dDv"], dDh_mm=1e3*rb["dDh"], Mmax=float(np.abs(rb["M"]).max()), k_r=rb["k_r"])
    z_rock = elev["ground"] - elev["rock"]
    rule = wff_rule()
    if rule in ("i20", "i10"):
        z_rock = base_depth(ff, exc["e"], tun["z0"], ground_below(17), 0.0, rule, x0=exc["x0"])
    out["z_b"] = z_rock
    ratio = lambda z: hs_unloading_modulus(z, case)/Es
    # step 0.1 m: the modulus jumps at the layer boundary El. -52.4 (0.25 m changes the heave by 0.05 %)
    w_axis = float(layered_heave(ff, np.array([exc["x0"]]), exc["e"], tun["z0"], z_base=z_rock, modulus_ratio=ratio, dz=0.1)[0])
    out["axis_heave_layered_mm"] = 1e3*w_axis
    out["crown_heave_full_slip_mm"] = 1e3*w_axis + out["full_slip"]["ur_crown_mm"]
    out["lambda"] = Es*(tun["D"]/2)**3/EI_ring
    return out


def main():
    t_start = time.time()
    case = io.load_case(17)
    elev, exc, tun, soil = case["elevations"], case["excavation"], case["tunnel"], case["soil"]
    fill, clay = soil["layers"][0], soil["layers"][1]
    He = elev["ground"] - elev["base"]
    t_fill = elev["ground"] - fill["bottom_elevation"]
    q = fill["gamma"]*t_fill + clay["gamma"]*(He - t_fill)
    z0 = elev["ground"] - elev["crown"] + tun["D"]/2
    E_axis = float(hs_unloading_modulus(z0, case)[0])
    E_layer8 = float(hs_modulus_layer8_at_axis(case))
    print(f"He {He:.2f} m (input {exc['He']}), q {q:.2f} kPa (input {exc['q']}), z0 {z0:.2f} m (input {tun['z0']}); "
          f"E_ur at the axis (layer 9-1) {E_axis/1e3:.2f} MPa, layer 8 at the axis stress {E_layer8/1e3:.2f} MPa")

    runs = {}
    for Es in soil["Es_range"]:
        r = response(case, Es)
        runs[f"Es_{Es/1e3:.0f}MPa"] = r
        print(f"Es {Es/1e3:.0f} MPa: dDv FS {r['full_slip']['dDv_mm']:.3f} NS {r['no_slip']['dDv_mm']:.3f} BR {r['bedded']['dDv_mm']:.3f} | "
              f"axis heave {r['axis_heave_layered_mm']:.3f} crown heave {r['crown_heave_full_slip_mm']:.3f} mm")

    meas = {row["quantity"]: (float(row["min_mm"]), float(row["max_mm"])) for row in io.read_csv("measured", "meng2020_guimiao_road.csv")}
    rs = list(runs.values())

    def span(get):
        v = sorted(get(r) for r in rs)
        return [v[0], v[-1]]
    records = []
    ranges = dict(full_slip=span(lambda r: r["full_slip"]["dDv_mm"]), no_slip=span(lambda r: r["no_slip"]["dDv_mm"]),
                  bedded=span(lambda r: r["bedded"]["dDv_mm"]))
    lo, hi = meas["dDv"]
    records.append(dict(label="Shenzhen", quantity="dDv", type="convergence", measured=0.5*(lo + hi), measured_range=[lo, hi],
                        **{k: 0.5*sum(v) for k, v in ranges.items()}, ranges=ranges))
    ranges = dict(full_slip=span(lambda r: r["crown_heave_full_slip_mm"]))
    lo, hi = meas["crown heave"]
    records.append(dict(label="Shenzhen", quantity="crown heave", type="heave", measured=0.5*(lo + hi), measured_range=[lo, hi],
                        full_slip=0.5*sum(ranges["full_slip"]), no_slip=None, bedded=None, ranges=ranges))

    elev = case["elevations"]
    rock_below_axis = (elev["ground"] - elev["rock"]) - z0       # depth of the weathered granite below the axis ("Tunnel heave")
    out = dict(case17_He_m=He, case17_q_kPa=q, case17_z0_m=z0, case17_rock_below_axis_m=rock_below_axis,
               case17_E_axis_layer9_1_MPa=E_axis/1e3, case17_E_layer8_at_axis_MPa=E_layer8/1e3,
               case17_Es_min_MPa=min(soil["Es_range"])/1e3, case17_Es_max_MPa=max(soil["Es_range"])/1e3,
               runs=runs, records=records,
               note="Responses at alpha = 1 (mm) for Es = 52 and 78 MPa; record values are the midpoints of the ranges.")
    io.save_results("case17_guimiao_road", out)
    print(f"runtime {time.time() - t_start:.1f} s")


if __name__ == "__main__":
    main()
