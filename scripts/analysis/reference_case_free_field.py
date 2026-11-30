"""Data of Fig. 1(b) and 1(f): free field and earth pressure of the reference finite element case ("Finite element model").

Fig. 1 is a diagram and is not redrawn here; this script provides the computed data shown in two of its panels.
  (b) free field without the tunnel in the section x = 0: displacement vectors on a 5 m grid and heave contours
      (heave in mm, upward positive; the excavated soil is left blank)
  (f) change in earth pressure at the excavation center (compression positive) for the free field, the bedded ring model,
      no slip and full slip. The n = 1 order (set by the beam) is left out of all curves, so that only the ring terms are
      compared.
Reference case: excavation 40 m x 24 m, H_e = 10 m, q = 180 kPa; D = 6 m, z0 = 19 m, t = 0.3 m; Es = 30 MPa, nu = 0.3;
Ec = 30 GPa, eta = 1 (data/fe/fe3d/results/B1_slip_h03.json, "case").
Output: results/reference_case_free_field.json
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tunnel_excavation.free_field import MindlinFreeField
from tunnel_excavation.ring import sample_boundary, fourier_coefficients, earth_pressure
from tunnel_excavation.bedded_ring import bedded_ring_pressure
from tunnel_excavation.io import data_path, save_results


def harmonic(v, theta, n):
    return float(2*np.mean(v*np.cos(n*theta))) if n else float(np.mean(v))


def main():
    t0 = time.time()
    case = json.load(open(data_path("fe", "fe3d", "results", "B1_slip_h03.json")))["case"]
    geo, mat = case["geo"], case["mat"]
    R, t, z0 = geo["R"], geo["t"], geo["z0"]
    Lp, Bp, He = geo["Lp"], geo["Bp"], geo["He"]
    ff = MindlinFreeField(Lp, Bp, He, mat["q"], mat["nus"], mat["Es"], n_gauss=40)
    c = dict(D=2*R, z0=z0, e=0.0, nu=mat["nus"])
    EI_ring = mat["Ec"]*t**3/12
    theta = np.linspace(0, 2*np.pi, 144, endpoint=False)

    # (b) section x = 0
    ys, zs = np.arange(-30.0, 30.1, 5.0), np.arange(2.5, 47.6, 5.0)
    Y, Z = np.meshgrid(ys, zs)
    _, uy, uz = ff.u(np.zeros(Y.size), Y.ravel(), Z.ravel())
    uy, uz = uy.reshape(Y.shape), uz.reshape(Y.shape)
    inside_pit = (np.abs(Y) < Bp/2) & (Z < He)
    uy[inside_pit] = np.nan
    uz[inside_pit] = np.nan
    yc, zc = np.arange(-36.0, 36.1, 1.0), np.arange(0.5, 48.1, 1.0)
    YC, ZC = np.meshgrid(yc, zc)
    heave = -1e3*ff.u(np.zeros(YC.size), YC.ravel(), ZC.ravel())[2].reshape(YC.shape)
    heave[(np.abs(YC) < Bp/2) & (ZC < He)] = np.nan

    # (f) earth pressure without the n = 1 order
    p, tau, ur, ut, _ = sample_boundary(ff, theta, 0.0, 0.0, z0, R)
    ap, bp = fourier_coefficients(theta, p, 12)
    free_field = -(p - (ap[1]*np.cos(theta) + bp[1]*np.sin(theta)))
    full = earth_pressure(ff, c, theta, 0.0, mat["Ec"], t, EI_ring, psi=0.0)
    no = earth_pressure(ff, c, theta, 0.0, mat["Ec"], t, EI_ring, psi=1e8)
    curves = dict(dp_free_field=free_field, dp_bedded=bedded_ring_pressure(ff, c, theta, 0.0, mat["Ec"], t, EI_ring),
                  dp_no_slip=no["dp0"] + no["dp2"], dp_full_slip=full["dp0"] + full["dp2"])

    def nan_to_none(a):
        return [[None if np.isnan(v) else float(v) for v in row] for row in a]
    res = dict(paper_items="Fig. 1(b) and 1(f) data (reference case of 'Finite element model')",
               axis_heave_mm=float(-1e3*ff.u(0.0, 0.0, z0)[2][0]),
               vectors=dict(y=ys, z=zs, uy_mm=nan_to_none(1e3*uy), uz_mm=nan_to_none(1e3*uz)),
               heave_contours=dict(y=yc, z=zc, heave_mm=nan_to_none(heave)),
               theta_deg=np.degrees(theta), **curves)
    for k in curves:
        res[k + "_a0_kPa"] = harmonic(curves[k], theta, 0)
        res[k + "_a2_kPa"] = harmonic(curves[k], theta, 2)
    res["runtime_s"] = time.time() - t0
    print("written", save_results("reference_case_free_field", res))
    for k, v in res.items():
        if isinstance(v, float):
            print(f"  {k} = {v:.6g}")


if __name__ == "__main__":
    main()
