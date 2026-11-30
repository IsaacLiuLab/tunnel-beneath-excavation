"""Numerical convergence of the analytical solution (the paper states that "convergence is checked with the finite-element
model" in "Finite element model").

Two settings are varied, one at a time, and every response is compared with the finest setting:
  Gauss-Legendre points per direction over the excavation base: 6 ... 80 (adopted 40; n_max = 12, 144 points)
  highest harmonic n_max: 2 ... 24 (adopted 12; 40 Gauss points, 288 points around the ring)
Responses (full slip, no n = 1 order, unloading stress gamma H_e; relative differences do not depend on alpha):
  Case 1 (Zheng et al. 2010, Test A, final stage H_e = 12 m, excavation load only): a0, a2 and maximum |M| at
    section A (x = 3.2 m), vertical convergence at section D (x = 8 m)
  Case 12 (Changsha, final stage H_e = 10.5 m): a0, a2, maximum |M| and vertical convergence at x = 0; the tunnel is
    placed under the excavation center (e = 0) (the case file gives e = 0.8 m)
Largest relative difference at the adopted settings over both cases and the four responses: see the keys of the output file.
Inputs: data/cases/case01_*.json, data/cases/case12_*.json. Output: results/numerical_convergence.json.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tunnel_excavation.free_field import MindlinFreeField
from tunnel_excavation.ring import earth_pressure, ring_response
from tunnel_excavation.io import load_case, save_results

GAUSS_POINTS = [6, 8, 12, 16, 20, 30, 40, 60, 80]
HARMONICS = [2, 3, 4, 6, 8, 12, 16, 24]
ADOPTED_GAUSS, ADOPTED_NMAX = 40, 12


def setup(number, e=None):
    case = load_case(number)
    exc, tun, soil = case["excavation"], case["tunnel"], case["soil"]
    c = dict(D=tun["D"], z0=tun["z0"], e=exc["e"] if e is None else e, nu=soil["nu"])
    return case, c, tun["eta"]*tun["Ec"]*tun["t"]**3/12


def case01_responses(n_gauss=40, nmax=12, n_theta=144):
    case, c, EI_ring = setup(1)
    exc, tun, soil = case["excavation"], case["tunnel"], case["soil"]
    theta = np.linspace(0, 2*np.pi, n_theta, endpoint=False)
    He = exc["He"]
    ff = MindlinFreeField(exc["L"], exc["B"], He, exc["gamma"]*He, soil["nu"], soil["Es"], n_gauss=n_gauss)
    ep = earth_pressure(ff, c, theta, case["sections"]["A"], tun["Ec"], tun["t"], EI_ring, psi=0.0, nmax=nmax)
    rr = ring_response(ff, c, theta, case["sections"]["D"], tun["Ec"], tun["t"], EI_ring, psi=0.0, nmax=nmax)
    return dict(a0=float(np.mean(ep["dp"])), a2=float(2*np.mean(ep["dp"]*np.cos(2*theta))),
                Mmax=float(np.abs(ep["M"]).max()), dDv=float(rr["dDv"]))


def case12_responses(n_gauss=40, nmax=12, n_theta=144):
    case, c, EI_ring = setup(12, e=0.0)
    exc, tun, soil = case["excavation"], case["tunnel"], case["soil"]
    theta = np.linspace(0, 2*np.pi, n_theta, endpoint=False)
    He = exc["He"]
    ff = MindlinFreeField(exc["L"], exc["B"], He, exc["gamma"]*He, soil["nu"], soil["Es"], n_gauss=n_gauss)
    ep = earth_pressure(ff, c, theta, 0.0, tun["Ec"], tun["t"], EI_ring, psi=0.0, nmax=nmax)
    rr = ring_response(ff, c, theta, 0.0, tun["Ec"], tun["t"], EI_ring, psi=0.0, nmax=nmax)
    return dict(a0=float(np.mean(ep["dp"])), a2=float(2*np.mean(ep["dp"]*np.cos(2*theta))),
                Mmax=float(np.abs(ep["M"]).max()), dDv=float(rr["dDv"]))


def study(function, settings, keyword, **fixed):
    values = [function(**{keyword: s}, **fixed) for s in settings]
    ref = values[-1]
    rel = [{k: v[k]/ref[k] - 1 for k in ref} for v in values]
    return dict(n=settings, values=values, rel=rel, max_abs_rel=[max(abs(x) for x in r.values()) for r in rel])


def main():
    t0 = time.time()
    res = dict(paper_items="Finite element model (numerical accuracy)")
    for name, function in (("case01", case01_responses), ("case12", case12_responses)):
        res[f"{name}_gauss"] = study(function, GAUSS_POINTS, "n_gauss")
        res[f"{name}_nmax"] = study(function, HARMONICS, "nmax", n_theta=288)
    res["adopted_gauss_points_max_rel_diff"] = max(
        res[f"{n}_gauss"]["max_abs_rel"][GAUSS_POINTS.index(ADOPTED_GAUSS)] for n in ("case01", "case12"))
    res["adopted_nmax_max_rel_diff"] = max(
        res[f"{n}_nmax"]["max_abs_rel"][HARMONICS.index(ADOPTED_NMAX)] for n in ("case01", "case12"))
    res["runtime_s"] = time.time() - t0
    print("written", save_results("numerical_convergence", res))
    for key in ("case01_gauss", "case12_gauss", "case01_nmax", "case12_nmax"):
        print(key, [f"{n}:{e:.2e}" for n, e in zip(res[key]["n"], res[key]["max_abs_rel"])])
    print("adopted settings:", f"{res['adopted_gauss_points_max_rel_diff']:.3e}", f"{res['adopted_nmax_max_rel_diff']:.3e}")


if __name__ == "__main__":
    main()
