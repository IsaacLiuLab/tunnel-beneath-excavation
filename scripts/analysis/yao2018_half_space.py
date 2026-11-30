"""Case 11, Yao et al. (2018): 1g model test predicted with alpha = 1 and the half-space free field ("Model tests with alpha = 1", Table 2).

Paper items reproduced: measured a0 = -71.0 kPa and a2 = -34.8 kPa (16 cells); calculated a0 = -70.7 kPa and a2 = -41.2 kPa
(full slip) and +5.8 kPa (no slip).
Model: Mindlin free field of the 15 m x 15 m pit (q = 20.73 x 9 kPa, Es = 58.2 MPa, nu = 0.26), ring with Ec = 34.5 GPa,
t = 0.3 m, eta = 1, orders n = 0 and n >= 2 (Eq. 21 with psi = 0 and 1e8).
Measured: five-term harmonic series (a0, a1, b1, a2, b2) of the change in earth pressure at the 16 cells of Fig. 6 of the source.
Inputs: data/cases/case11_yao_2018.json, data/measured/yao2018_ring_pressure.csv.
Output: results/yao2018_half_space.json.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tunnel_excavation import io
from tunnel_excavation.measured_responses import five_term_harmonics
from tunnel_excavation.free_field import MindlinFreeField
from tunnel_excavation.model_box import harmonics
from tunnel_excavation.ring import earth_pressure

THETA = np.linspace(0, 2*np.pi, 144, endpoint=False)
NO_SLIP = 1e8


def main():
    t0 = time.time()
    case = io.load_case(11)
    exc, tun, soil = case["excavation"], case["tunnel"], case["soil"]
    rows = io.read_csv("measured", "yao2018_ring_pressure.csv")
    th = [float(r["theta_cw_from_crown_deg"]) for r in rows]
    dp_meas = [float(r["after_excavation_kPa"]) - float(r["initial_kPa"]) for r in rows]
    a0, a1, b1, a2, b2 = five_term_harmonics(th, dp_meas)
    ff = MindlinFreeField(exc["L"], exc["B"], exc["He"], exc["gamma"]*exc["He"], soil["nu"], soil["Es"], n_gauss=40)
    c = dict(D=tun["D"], nu=soil["nu"], e=0.0, z0=tun["z0"])
    EI_ring = tun["eta"]*tun["Ec"]*tun["t"]**3/12
    dp_fs = earth_pressure(ff, c, THETA, 0.0, tun["Ec"], tun["t"], EI_ring, psi=0.0)["dp"]
    dp_ns = earth_pressure(ff, c, THETA, 0.0, tun["Ec"], tun["t"], EI_ring, psi=NO_SLIP)["dp"]
    h_fs, _ = harmonics(THETA, dp_fs)
    h_ns, _ = harmonics(THETA, dp_ns)
    out = dict(measured_a0_kPa=a0, measured_a1_kPa=a1, measured_a2_kPa=a2, measured_b1_kPa=b1, measured_b2_kPa=b2,
               half_space_a0_kPa=h_fs[0], half_space_a2_full_slip_kPa=h_fs[2], half_space_a2_no_slip_kPa=h_ns[2],
               unloading_kPa=exc["gamma"]*exc["He"],
               r_a0=h_fs[0]/a0, r_a2=h_fs[2]/a2,
               table2_case11_measured_a0_kPa=a0, table2_case11_measured_a2_kPa=a2, table2_case11_full_slip_a0_kPa=h_fs[0],
               table2_case11_full_slip_a2_kPa=h_fs[2], table2_case11_no_slip_a2_kPa=h_ns[2],
               table2_case11_r_a0=h_fs[0]/a0, table2_case11_r_a2=h_fs[2]/a2,
               theta_deg=np.degrees(THETA).tolist(), curves=dict(measured_theta_deg=th, measured_dp=dp_meas,
                                                                 full_slip=dp_fs.tolist(), no_slip=dp_ns.tolist()))
    out["runtime_s"] = time.time() - t0
    print(f"Yao et al. (2018): measured a0 {a0:.2f} a2 {a2:.2f} | half-space a0 {h_fs[0]:.2f} a2 FS {h_fs[2]:.2f} "
          f"NS {h_ns[2]:.2f} | r {out['r_a0']:.3f} / {out['r_a2']:.3f}; {out['runtime_s']:.1f} s")
    io.save_results("yao2018_half_space", out)


if __name__ == "__main__":
    main()
