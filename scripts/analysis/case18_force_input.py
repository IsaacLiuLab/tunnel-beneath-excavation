"""Case 18, Hangzhou Yan'an Road (Wei 2013): responses at alpha = 1.

Paper items: the alpha = 1 heave and convergence from which alpha of Case 18 is derived in field_cases_14_18.py
(Tables 1 and 2, "Tunnel heave").

Model:
  - one rectangular base unloading q = gamma He, tunnel under the excavation center (e = 0), source modulus Es;
  - heave of the tunnel axis: force-input Pasternak beam, loaded by D times the vertical stress change at
    the axis (stations 0-79 m at 1 m and 80-300 m at 4 m, mirrored, spline on the grid -400 ... 400 m with 0.5 m spacing);
  - ring with (EI)_r = eta Ec t^3/12, 144 points around the ring, full slip (psi = 0) and no slip (psi = 1e6);
  - bedded ring model: Eq. (33) with an equivalent solid section of the same Ec t and (EI)_r.
Inputs: data/cases/case18_hangzhou_yanan_road.json; data/measured/wei2013_hangzhou_yanan_road.csv.
Output: results/case18_force_input.json.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tunnel_excavation import io
from tunnel_excavation.free_field import (MindlinFreeField, wff_rule, ground_below, base_depth, axis_free_field_heave)
from tunnel_excavation.ring import ring_response
from tunnel_excavation.bedded_ring import bedded_ring_response
from tunnel_excavation.beam import subgrade_kD, shear_layer_Gp, pasternak_beam_fft, longitudinal_beam

THETA = np.linspace(0, 2*np.pi, 144, endpoint=False)
NO_SLIP = 1e6          # psi of the no-slip limit
STATIONS = np.r_[np.arange(0, 80, 1.0), np.arange(80, 302, 4.0)]


def response(case):
    """Axis heave, crown displacement and convergence (mm) at alpha = 1."""
    exc, tun, soil = case["excavation"], case["tunnel"], case["soil"]
    D, z0, E, nu = tun["D"], tun["z0"], soil["Es"], soil["nu"]
    ff = MindlinFreeField(exc["L"], exc["B"], exc["He"], exc["gamma"]*exc["He"], nu, E, n_gauss=40)

    q_l = ff.sigma_z(STATIONS, 0*STATIONS, np.full_like(STATIONS, z0))*D        # force input, relief positive
    k_D = subgrade_kD(E, nu, D, tun["EI_L"])
    G_p = shear_layer_Gp(E, nu, D)
    beam = pasternak_beam_fft(STATIONS, 0*STATIONS, q_l, D, tun["EI_L"], k_D, G_p, "force")
    rule = wff_rule()
    z_b = base_depth(ff, exc["e"], z0, ground_below(case["case"]), exc["gamma"], rule)
    main = longitudinal_beam(STATIONS, ff, exc["e"], z0, D, tun["EI_L"], E, nu, z_b, rule)
    out = dict(axis_heave_force_mm=1e3*float(np.interp(0.0, beam["x"], beam["w"])),
               axis_heave_mm=1e3*float(np.interp(0.0, main["x"], main["w"])), rule=rule, z_b=z_b,
               axis_heave_halfspace_mm=-1e3*float(ff.u(np.array([0.0]), np.array([0.0]), np.array([z0]))[2][0]),
               k_D=k_D, G_p=G_p)

    c = dict(D=D, nu=nu, e=exc["e"], z0=z0)
    EI_ring = tun["eta"]*tun["Ec"]*tun["t"]**3/12
    for name, psi in (("full_slip", 0.0), ("no_slip", NO_SLIP)):
        r = ring_response(ff, c, THETA, 0.0, tun["Ec"], tun["t"], EI_ring, psi=psi)
        out[name] = dict(dDv_mm=1e3*r["dDv"], dDh_mm=1e3*r["dDh"], ur_crown_mm=1e3*float(r["u_r"][0]),
                         Mmax=float(np.abs(r["M"]).max()))
    rb = bedded_ring_response(ff, c, THETA, 0.0, tun["Ec"], tun["t"], EI_ring)           # k_r of Eq. (33) with Ec t^3/12
    out["bedded"] = dict(dDv_mm=1e3*rb["dDv"], dDh_mm=1e3*rb["dDh"], Mmax=float(np.abs(rb["M"]).max()), k_r=rb["k_r"])
    out["lambda"] = E*(D/2)**3/EI_ring
    return out


def main():
    t_start = time.time()
    hz = {row["quantity"]: float(row["value_mm"]) for row in io.read_csv("measured", "wei2013_hangzhou_yanan_road.csv")}
    number = 18
    r = response(io.load_case(number))
    runs = {f"case{number}": r}
    records = [dict(case=number, label="Hangzhou", quantity="axis heave", type="heave", measured=hz["heave"],
                    full_slip=r["axis_heave_mm"], no_slip=None, bedded=None),
               dict(case=number, label="Hangzhou", quantity="dDh", type="convergence", measured=hz["dDh"],
                    full_slip=r["full_slip"]["dDh_mm"], no_slip=r["no_slip"]["dDh_mm"], bedded=r["bedded"]["dDh_mm"])]
    print(f"Case {number}: rule {r['rule']} z_b {r['z_b']}: axis heave {r['axis_heave_mm']:.3f} (force {r['axis_heave_force_mm']:.3f}) mm | dDh FS {r['full_slip']['dDh_mm']:.3f} "
          f"NS {r['no_slip']['dDh_mm']:.3f} BR {r['bedded']['dDh_mm']:.3f} mm")
    io.save_results("case18_force_input", dict(runs=runs, records=records,
                                               note="Responses at alpha = 1 (mm); heave = force-input beam heave of the axis."))
    print(f"runtime {time.time() - t_start:.1f} s")


if __name__ == "__main__":
    main()
