"""Case 14, Toronto (Lo and Ramsay 1991): responses of the two cast-iron tunnels at alpha = 1.

Paper items: derived inputs of Table 1 (Es = 125 MPa, the unloading modulus at the axis; He and z0 from the elevations of
the source) and of "Tunnel heave" (shale 33.5 m below the axis); the alpha = 1 responses from which alpha of Case 14 is derived
in field_cases_14_18.py (Table 2, "Bending moment and convergence" and "Tunnel heave").

Model:
  - one rectangular base unloading 100 m x 69 m, He = 8.8 m, q = gamma He, homogeneous half-space with the unloading
    modulus at the axis;
  - each tunnel is analyzed alone at the section through the pit center (x = 0) with its offset e from the pit center;
  - ring: axial rigidity EA and bending rigidity EI of the cast-iron lining (eta = 1); full slip (psi = 0) and no slip
    (psi = 1e6);
  - bedded ring model: Eq. (33) with an equivalent solid section of the same EA and (EI)_r;
  - crown heave: free-field heave of the axis above the shale, Eq. (31) with the unloading modulus profile of the source,
    plus the full-slip radial displacement of the crown (Eq. 28).
Inputs: data/cases/case14_toronto_york_mills.json, data/measured/loramsay1991_toronto.csv.
Output: results/case14_toronto.json (records at alpha = 1, from which alpha is derived; derived inputs at the top level).
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tunnel_excavation import io
from tunnel_excavation.free_field import MindlinFreeField, layered_heave, wff_rule, ground_below, base_depth
from tunnel_excavation.ring import ring_response
from tunnel_excavation.bedded_ring import bedded_ring_response, equivalent_section

THETA = np.linspace(0, 2*np.pi, 144, endpoint=False)
NO_SLIP = 1e6          # psi of the no-slip limit


def unloading_modulus(elevation, profile):
    """Unloading modulus (kPa) at the given elevations: linear between the break points of the source profile."""
    el = np.asarray(profile["elevation"], float)
    E = np.asarray(profile["E"], float)
    return np.interp(-np.asarray(elevation, float), -el, E)


def tunnel_response(case, ff, e, E_axis):
    """Convergence, crown displacement and heave of one tunnel at alpha = 1 (mm)."""
    elev = case["elevations"]
    tun = case["tunnel"]
    z0 = elev["ground"] - elev["axis"]
    z_rock = elev["ground"] - elev["rock"]
    rule = wff_rule()
    if rule in ("i20", "i10"):
        z_rock = base_depth(ff, e, z0, ground_below(14), case["excavation"]["gamma"], rule)
    c = dict(D=tun["D"], nu=case["soil"]["nu"], e=e, z0=z0)
    EI_ring = tun["eta"]*tun["EI_ring"]
    t_axial = tun["EA"]/tun["Ec"]

    out = {}
    for name, psi in (("full_slip", 0.0), ("no_slip", NO_SLIP)):
        r = ring_response(ff, c, THETA, 0.0, tun["Ec"], t_axial, EI_ring, psi=psi)
        out[name] = dict(dDv_mm=1e3*r["dDv"], dDh_mm=1e3*r["dDh"], ur_crown_mm=1e3*float(r["u_r"][0]),
                         Mmax=float(np.abs(r["M"]).max()))
    E_eq, t_eq = equivalent_section(tun["Ec"], t_axial, EI_ring)
    rb = bedded_ring_response(ff, c, THETA, 0.0, E_eq, t_eq, EI_ring)
    out["bedded"] = dict(dDv_mm=1e3*rb["dDv"], dDh_mm=1e3*rb["dDh"], Mmax=float(np.abs(rb["M"]).max()), k_r=rb["k_r"])

    # free-field heave of the axis above the shale, Eq. (31), with the source modulus profile
    profile = case["soil"]["modulus_profile"]
    ratio = lambda z: unloading_modulus(elev["ground"] - z, profile)/E_axis
    w_axis = float(layered_heave(ff, np.array([0.0]), e, z0, z_base=z_rock, modulus_ratio=ratio, dz=0.25)[0])
    out["axis_heave_layered_mm"] = 1e3*w_axis
    out["z_b"] = z_rock
    out["axis_heave_halfspace_mm"] = 1e3*float(layered_heave(ff, np.array([0.0]), e, z0)[0])
    out["crown_heave_full_slip_mm"] = 1e3*w_axis + out["full_slip"]["ur_crown_mm"]
    out["lambda"] = E_axis*(tun["D"]/2)**3/EI_ring
    return out


def main():
    t_start = time.time()
    case = io.load_case(14)
    elev = case["elevations"]
    exc = case["excavation"]
    He = elev["ground"] - elev["base"]
    z0 = elev["ground"] - elev["axis"]
    E_axis = float(unloading_modulus(elev["axis"], case["soil"]["modulus_profile"]))
    measured = {(r["tunnel"], r["quantity"]): (float(r["min_mm"]), float(r["max_mm"]))
                for r in io.read_csv("measured", "loramsay1991_toronto.csv")}

    ff = MindlinFreeField(exc["L"], exc["B"], He, exc["gamma"]*He, case["soil"]["nu"], E_axis, n_gauss=40)
    tunnels, records = {}, []
    for tunnel, e in exc["e"].items():
        r = tunnel_response(case, ff, e, E_axis)
        tunnels[tunnel] = r
        label = f"York Mills {tunnel}"
        for q, key in (("dDv", "dDv_mm"), ("dDh", "dDh_mm")):
            lo, hi = measured[(tunnel, q)]
            records.append(dict(label=label, quantity=q, type="convergence", measured=0.5*(lo + hi), measured_range=[lo, hi],
                                full_slip=r["full_slip"][key], no_slip=r["no_slip"][key], bedded=r["bedded"][key]))
        lo, hi = measured[(tunnel, "crown heave")]
        records.append(dict(label=label, quantity="crown heave", type="heave", measured=0.5*(lo + hi), measured_range=[lo, hi],
                            full_slip=r["crown_heave_full_slip_mm"], no_slip=None, bedded=None))
        print(f"{tunnel}: dDv FS {r['full_slip']['dDv_mm']:.3f} NS {r['no_slip']['dDv_mm']:.3f} BR {r['bedded']['dDv_mm']:.3f} | "
              f"dDh FS {r['full_slip']['dDh_mm']:.3f} NS {r['no_slip']['dDh_mm']:.3f} BR {r['bedded']['dDh_mm']:.3f} | "
              f"axis heave {r['axis_heave_layered_mm']:.3f} crown heave {r['crown_heave_full_slip_mm']:.3f} mm")

    out = dict(
        case14_E_axis_MPa=E_axis/1e3,
        case14_E_crown_level_MPa=float(unloading_modulus(elev["axis"] + case["tunnel"]["D"]/2, case["soil"]["modulus_profile"]))/1e3,
        case14_E_invert_level_MPa=float(unloading_modulus(elev["axis"] - case["tunnel"]["D"]/2, case["soil"]["modulus_profile"]))/1e3,
        case14_He_m=He,
        case14_z0_m=z0,
        case14_axis_to_shale_m=elev["axis"] - elev["rock"],
        case14_q_kPa=exc["gamma"]*He,
        tunnels=tunnels,
        records=records,
        note="Responses at alpha = 1 (mm). Measured convergence and heave from Lo and Ramsay (1991) and Abdel-Meguid et al. (2002); "
             "the measured value of a range is its midpoint.",
    )
    io.save_results("case14_toronto", out)
    print(f"E at the axis {E_axis/1e3:.2f} MPa, He {He:.2f} m, z0 {z0:.2f} m, shale {out['case14_axis_to_shale_m']:.1f} m below the axis; "
          f"runtime {time.time() - t_start:.1f} s")


if __name__ == "__main__":
    main()
