"""Free-field check without the tunnel ("Finite element model" and "Effect of the ground below the tunnel"): vertical and horizontal stress change and heave below the
excavation center at the crown, axis and invert depths, for the half-space and the ground variants of "Effect of the ground below the tunnel",
compared with Mindlin's solution.

Usage: python ff_check.py [output file]   (default fe/fe3d/output/ff_check.json; archived run: data/fe/fe3d/ff_check.json)
Each variant takes about 25 s on 32 logical cores.
"""
import copy
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fem3d as F
import mesh3d
import cases3d
import run3d
from tunnel_excavation.free_field import MindlinFreeField

VARIANTS = [("mindlin_halfspace", "B1_slip"), ("base25", "H_base25_slip"), ("base34", "H_base34_slip"),
            ("base65", "H_base65_slip"), ("G1_lin_base65", "G1_lin_base65_slip"), ("G3_lin_base34", "G3_lin_base34_slip")]
H_SHEET, GROW = 0.6, 0.2          # finer elements at the loaded rectangle than in the runs with the tunnel


def local_value_at(points, values, p0, radius):
    """Value at p0 of a linear function (linear regression) through the values at the points within `radius` of p0; returns that value and the number of points."""
    d = np.linalg.norm(points - p0, axis=1)
    near = d < radius
    A = np.c_[np.ones(near.sum()), points[near] - p0]
    return float(np.linalg.lstsq(A, values[near], rcond=None)[0][0]), int(near.sum())


def run(case_key):
    t0 = time.time()
    case = copy.deepcopy(cases3d.case_with_mesh(case_key, "h04"))
    geo, mat = case["geo"], case["mat"]
    mesh = mesh3d.build(geo["Lx"], geo["Ly"], geo["Hz"], geo["R"], geo["t"], geo["z0"], geo["Lp"], geo["Bp"], geo["He"],
                        h_lin=0.4, h_far=case["mesh"]["h_far"], h_sheet=H_SHEET, grow=GROW, with_tunnel=False)
    mesh = run3d.prepare(mesh)
    xyz = mesh["xyz"]
    n_nodes = len(xyz)
    ndof = 3*n_nodes
    E = run3d.soil_modulus(xyz, mesh["soil"], mat, geo)
    K = F.assemble(xyz, mesh["soil"], E, mat["nus"], ndof)
    f = F.surface_load(xyz, mesh["load"], np.array([0.0, 0.0, mat["q"]]), ndof)
    prescribed = run3d.boundary_values(mesh, case)
    fixed = np.array([3*node + i for (node, i) in prescribed])
    values = np.array(list(prescribed.values()))
    fixed, first = np.unique(fixed, return_index=True)
    u, solver = F.solve(K, f, fixed, values[first], B=F.rigid_body_modes(xyz))
    S_unit, P = F.stress_at_points(xyz, mesh["soil"], u, 1.0, mat["nus"])     # stress is linear in E
    S = S_unit*(E if np.ndim(E) == 0 else np.asarray(E)[:, None, None, None])
    S, P = S.reshape(-1, 3, 3), P.reshape(-1, 3)
    U = u.reshape(-1, 3)
    out = dict(case=case_key, nodes=n_nodes, cg=solver, seconds=None)
    depths = {"crown": geo["z0"] - geo["R"], "axis": geo["z0"], "invert": geo["z0"] + geo["R"]}
    ff = MindlinFreeField(geo["Lp"], geo["Bp"], geo["He"], mat["q"], mat["nus"], mat["Es"], n_gauss=40)
    for label, depth in depths.items():
        p0 = np.array([0.0, 0.0, -depth])
        szz, n_points = local_value_at(P, S[:, 2, 2], p0, 2.5)
        syy, _ = local_value_at(P, S[:, 1, 1], p0, 2.5)
        nearest = np.argsort(np.linalg.norm(xyz - p0, axis=1))[:12]
        A = np.c_[np.ones(12), xyz[nearest] - p0]
        uz = float(np.linalg.lstsq(A, U[nearest, 2], rcond=None)[0][0])
        st = ff.stress(np.array([0.0]), np.array([0.0]), np.array([depth]))
        uu = ff.u(np.array([0.0]), np.array([0.0]), np.array([depth]))
        out[label] = dict(szz=szz, syy=syy, uz_mm=1e3*uz, npts=n_points,
                          mindlin=dict(szz=float(st["szz"][0]), syy=float(st["syy"][0]), uz_mm=float(-1e3*uu[2][0])))
    out["seconds"] = time.time() - t0
    return out


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "output", "ff_check.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    results = {}
    for name, key in VARIANTS:
        results[name] = run(key)
        a = results[name]["axis"]
        print(f"{name}: nodes {results[name]['nodes']} {results[name]['seconds']:.0f} s | axis szz {a['szz']:.1f} "
              f"(Mindlin {a['mindlin']['szz']:.1f}) uz {a['uz_mm']:.1f} mm ({a['mindlin']['uz_mm']:.1f})", flush=True)
        with open(path, "w") as f:
            json.dump(results, f, indent=1)
