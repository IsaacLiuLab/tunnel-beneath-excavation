"""Center heave and rigid-body pressure harmonic a1 of the reference finite element case
("Finite element model") from the free field, the force-input beam and the displacement-input beam (Eqs. 29-30).

Items: "Effect of the ground below the tunnel" (center heave and a1 of the two beam inputs against the finite element result) and the
foundation constants of Appendix A, (EI)_L, k_D and G_p.

Inputs: the reference case definition and the finite element result in data/fe/fe3d/results/B1_slip_h03.json.
The beams use the free field sampled on x = 0 ... 59 m (1 m) and 60 ... 300 m (4 m), interpolated by cubic splines on
the FFT grid x = -400 ... 400 m (spacing 0.5 m). a1 = -F_up / (pi R) at x = 0 (Eq. 22).
Outputs: results/beam_input_comparison.json and .csv.
"""
import csv
import json
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "fe", "fe3d"))
from tunnel_excavation.free_field import MindlinFreeField, layered_heave
from tunnel_excavation.beam import subgrade_kD, shear_layer_Gp, pasternak_beam_fft
from tunnel_excavation.io import data_path, save_results, RESULTS
from fe_results import summary as fe_summary


def main():
    t0 = time.time()
    run = json.load(open(data_path("fe", "fe3d", "results", "B1_slip_h03.json")))
    geo, mat = run["case"]["geo"], run["case"]["mat"]
    R, t, z0 = geo["R"], geo["t"], geo["z0"]
    D = 2*R
    Es, nu, Ec = mat["Es"], mat["nus"], mat["Ec"]
    EI_L = Ec*np.pi*(R**4 - (R - t)**4)/4                     # continuous tube of the finite element model
    k_D = subgrade_kD(Es, nu, D, EI_L)
    G_p = shear_layer_Gp(Es, nu, D)
    ff = MindlinFreeField(geo["Lp"], geo["Bp"], geo["He"], mat["q"], nu, Es, n_gauss=40)

    xs = np.r_[np.arange(0, 60, 1.0), np.arange(60, 302, 4.0)]
    q_l = ff.sigma_z(xs, 0*xs, z0 + 0*xs)*D                    # force input, relief positive
    w_ff = layered_heave(ff, xs, 0.0, z0)                      # half-space free-field heave of the axis
    force = pasternak_beam_fft(xs, 0*xs, q_l, D, EI_L, k_D, G_p, "force")
    disp = pasternak_beam_fft(xs, w_ff, q_l, D, EI_L, k_D, G_p, "displacement")
    i0 = int(np.argmin(np.abs(force["x"])))
    fe = fe_summary(run["fe"])

    res = dict(paper_items="Appendix A, Effect of the ground below the tunnel",
               EI_L_kNm2=EI_L, k_D_kN_per_m2=k_D, G_p_kN=G_p,
               free_field_heave_mm=1e3*float(w_ff[0]),
               force_input_heave_mm=1e3*float(force["w"][i0]),
               force_input_a1_kPa=float(-force["F_up"][i0]/(np.pi*R)),
               displacement_input_heave_mm=1e3*float(disp["w"][i0]),
               displacement_input_a1_kPa=float(-disp["F_up"][i0]/(np.pi*R)),
               fe_heave_mm=fe["fe_w_axis"], fe_a1_kPa=fe["fe_a1"])
    res["displacement_input_over_fe_heave"] = res["displacement_input_heave_mm"]/res["fe_heave_mm"]
    res["displacement_input_over_fe_a1"] = res["displacement_input_a1_kPa"]/res["fe_a1_kPa"]
    res["runtime_s"] = time.time() - t0
    print("written", save_results("beam_input_comparison", res))

    with open(os.path.join(RESULTS, "beam_input_comparison.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["quantity", "free_field_no_tunnel", "force_input_eq29", "displacement_input_eq39", "finite_element"])
        w.writerow(["tunnel heave w (mm)", f"{res['free_field_heave_mm']:.1f}", f"{res['force_input_heave_mm']:.1f}",
                    f"{res['displacement_input_heave_mm']:.1f}", f"{res['fe_heave_mm']:.1f}"])
        w.writerow(["a1 (kPa)", "", f"{res['force_input_a1_kPa']:.1f}", f"{res['displacement_input_a1_kPa']:.1f}",
                    f"{res['fe_a1_kPa']:.1f}"])
    for k, v in res.items():
        if isinstance(v, float):
            print(f"  {k} = {v:.6g}")


if __name__ == "__main__":
    main()
