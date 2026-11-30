"""Cases 3 and 4, Ng et al. (2015) tests CD68 and CD51: crown heave along the tunnel at the final stage (He = 9 m).

Paper items: Table 2, Cases 3 and 4 (crown heave: measured, full slip, ratio r); "Tunnel heave" (crown heaves near the
center 7.8 and 10.9 mm, median ratios 1.4 and 1.7); Discussion, "Applicability and parameter selection" (crown heave with the displacement input); data of Fig. 8(e).

Crown heave = tunnel-axis heave w + crown displacement of the ring u_r(0) (Eq. 28), full slip, alpha of Cases 3 and 4
(ng_convergence.py), wall friction beta = 0.5 included in both loads.
  Force input: Pasternak beam loaded by q_l = D dsigma_z at the axis.
  Displacement input (Eqs. 29-30, Appendix A): the beam is driven by the free-field heave at the tunnel axis,
  w_ff = -u_z(x, e, z0).
Ratios are taken at the measured points that exceed 10% of the largest reading of each test ("Cases and parameters").

Input: data/cases/case03_ng_cd68.json, case04_ng_cd51.json, data/measured/ng2015_crown_heave.csv, results/ng_convergence.json.
Output: results/ng_crown_heave.json (x in m, heave in mm; also read for Fig. 8(e)).
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tunnel_excavation import io
from tunnel_excavation import centrifuge_records as cr
from tunnel_excavation.beam import pasternak_beam_fft, subgrade_kD, shear_layer_Gp
from tunnel_excavation.ring import ring_response
from tunnel_excavation.free_field import wff_rule, ground_below, base_depth, axis_free_field_heave

TESTS = {"CD68": 3, "CD51": 4}
HE = 9.0
SAMPLES = np.r_[np.arange(0, 40, 1.0), np.arange(40, 182, 3.0)]          # load samples along the tunnel (m)
STATIONS = np.unique(np.r_[np.arange(0, 36.01, 0.75), np.arange(0, 21.61, 3.6)])  # ring sections (m)


def composite_sigma_z(wall, x, y, z):
    """Vertical stress of the wall friction field (sum of its shifted strip loads)."""
    return sum(f.sigma_z(x - dx, y - dy, z) for f, dx, dy in wall.parts)


def main():
    t_start = time.time()
    conv = io.load_results("ng_convergence")
    rows = io.read_csv("measured", "ng2015_crown_heave.csv")
    out = {"alpha": {}}
    scalars = {}
    for test, number in TESTS.items():
        case = io.load_case(number)
        Es, beta = case["soil"]["Es"], case["wall"]["beta"]
        alpha = conv["tests"][test]["alpha"]
        out["alpha"][test] = alpha
        c = cr.geometry(case, HE)
        D, z0, e = c["D"], c["z0"], c["e"]
        Ec, t, EIr = cr.lining(case)
        base, wall = cr.excavation_field(case, HE, Es), cr.wall_field(case, HE, Es)

        # beam inputs at the samples (alpha and beta applied)
        y, z = np.full_like(SAMPLES, e), np.full_like(SAMPLES, z0)
        q_l = alpha*D*(base.sigma_z(SAMPLES, y, z) + beta*composite_sigma_z(wall, SAMPLES, y, z))
        w_axis = -alpha*(base.u(SAMPLES, y, z)[2] + beta*wall.u(SAMPLES, y, z)[2])
        kD, Gp = subgrade_kD(Es, c["nu"], D, c["EI_L"]), shear_layer_Gp(Es, c["nu"], D)
        beams = dict(force=pasternak_beam_fft(SAMPLES, w_axis, q_l, D, c["EI_L"], kD, Gp, "force"),
                     displacement=pasternak_beam_fft(SAMPLES, w_axis, q_l, D, c["EI_L"], kD, Gp, "displacement"))


        rule = wff_rule()
        z_b = base_depth(base, e, z0, ground_below(number), case["excavation"]["gamma"], rule)
        if rule == "force":
            beams["main"] = beams["force"]
        else:
            w_main = alpha*(axis_free_field_heave(base, SAMPLES, e, z0, z_b)
                            + beta*axis_free_field_heave(wall, SAMPLES, e, z0, z_b))
            beams["main"] = pasternak_beam_fft(SAMPLES, w_main, q_l, D, c["EI_L"], kD, Gp, "displacement")

        # crown displacement of the ring relative to the axis (full slip)
        dist = np.array([1e3*alpha*(ring_response(base, c, cr.THETA, x0, Ec, t, EIr)["u_r"][0]
                                    + beta*ring_response(wall, c, cr.THETA, x0, Ec, t, EIr)["u_r"][0]) for x0 in STATIONS])
        crown = {k: 1e3*np.interp(STATIONS, b["x"], b["w"]) + dist for k, b in beams.items()}

        m = [r for r in rows if r["test"] == test]
        mx = np.array(io.column(m, "x_m"))
        mv = np.array(io.column(m, "crown_heave_mm"))
        keep = mv > 0.1*mv.max()
        ratio = np.interp(mx[keep], STATIONS, crown["main"])/mv[keep]
        i_peak = int(np.argmax(mv))
        at_peak = {k: float(np.interp(mx[i_peak], STATIONS, v)) for k, v in crown.items()}
        out[test] = dict(x=STATIONS, crown_heave=crown["main"], measured_x=mx, measured=mv, rule=rule, z_b=z_b,
                         crown_heave_force_input=crown["force"],
                         axis_heave=1e3*np.interp(STATIONS, beams["main"]["x"], beams["main"]["w"]),
                         crown_displacement_of_ring=dist, crown_heave_displacement_input=crown["displacement"],
                         ratio_x=mx[keep], ratio=ratio, Es_kPa=Es, beta=beta, k_D=kD, G_p=Gp, EI_L=c["EI_L"])
        p = f"case{number:02d}"
        scalars.update({
            f"{p}_crown_heave_x_peak_m": float(mx[i_peak]),
            f"{p}_crown_heave_measured_mm": float(mv[i_peak]),
            f"{p}_crown_heave_full_slip_mm": at_peak["main"],
            f"{p}_crown_heave_full_slip_over_measured": at_peak["main"]/float(mv[i_peak]),
            f"{p}_crown_heave_force_input_mm": at_peak["force"],
            f"{p}_z_b_m": z_b,
            f"{p}_crown_heave_ratio_median": float(np.median(ratio)),
            f"{p}_crown_heave_displacement_input_mm": at_peak["displacement"],
            f"{p}_crown_heave_ring_distortion_share": float(np.interp(mx[i_peak], STATIONS, dist))/at_peak["main"],
        })
        print(f"{test}: rule {rule}, z_b {z_b}: crown at x = {mx[i_peak]:g} m: main {at_peak['main']:.3f}, force {at_peak['force']:.3f}, displacement {at_peak['displacement']:.3f} "
              f"mm, measured {mv[i_peak]:.2f}; median ratio {np.median(ratio):.3f}")
    out.update(scalars)
    out["runtime_s"] = time.time() - t_start
    io.save_results("ng_crown_heave", out)
    print(f"runtime {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
