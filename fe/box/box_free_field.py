"""Free field of a model box ("Model tests with alpha = 1"): elastic finite element analysis of the box WITHOUT the tunnel, sampled on the
tunnel boundary and along the tunnel axis.

The box has a rough rigid base and smooth side walls; the excavated soil is removed (or the unloading acts on a force sheet)
as defined in box_cases.py. The samples are the input of the "model-box free field" calculations: the ring relations of
"Soil-tunnel interaction" (tunnel_excavation.ring) are applied to them, and the axis samples load the beam of the n = 1 order
(tunnel_excavation.model_box).

Output: <out>/free_field_<case>.json with
  ring:  stresses syy, szz, tyz (tension positive) and displacements ux, uy, uz at 144 points of the tunnel boundary at each
         station x0, in the convention of the analytical solution (z positive downward, uz > 0 downward);
  axis:  stations x >= 0 along the tunnel, ring-mean upward displacement (m), ring-mean lateral displacement (m) and the
         line load q_l = D sigma_z at the axis (kN/m, relief positive).
Usage: python fe/box/box_free_field.py <case> [--stations 0 1 2 ...] [--refine-x 4] [--out DIR]
The finite element kernel is fe/fe3d/fem3d.py (TET10 elasticity, PyAMG-preconditioned conjugate gradients).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "fe", "fe3d"))
sys.path.insert(0, HERE)
try:
    import fem3d
except ImportError as err:
    raise ImportError("the finite element kernel fe/fe3d/fem3d.py is required") from err
import box_cases
import box_mesh

THETA = np.linspace(0, 2*np.pi, 144, endpoint=False)
THETA_MEAN = np.linspace(0, 2*np.pi, 24, endpoint=False)      # points for the ring-mean displacement


def prepare(mesh):
    """Gmsh node order of the TET10 and TRI6 elements -> order of the kernel."""
    mesh["soil"] = fem3d.reorder_from_gmsh(mesh["soil"])
    if len(mesh["lining"]):
        mesh["lining"] = fem3d.reorder_from_gmsh(mesh["lining"])
    mesh["load"] = fem3d.reorder_from_gmsh(mesh["load"])
    return mesh


def solve_free_field(case, h_ring=0.5, refine_x=4.0):
    """Displacements of the box without the tunnel. A refinement box of size h_ring surrounds the tunnel position from
    x = 0 to refine_x so that the sampled sections lie in a fine mesh."""
    g, mat, msh = case["geo"], case["mat"], case["mesh"]
    e, R = g.get("e", 0.0), g["R"]
    refine = (0.0, refine_x, max(0.0, e - R - 2.0), e + R + 2.0, -g["z0"] - R - 2.0, -g["z0"] + R + 2.0, h_ring)
    mesh = box_mesh.build(g["Lx"], g["Ly"], g["Hz"], R, g["t"], g["z0"], g["Lp"], g["Bp"], g["He"], h_lin=msh["h_lin"],
                          h_far=msh["h_far"], h_sheet=msh["h_sheet"], grow=msh["grow"], excavated=g.get("excavated", False),
                          h_cap=msh.get("h_cap", 0.8), with_tunnel=False, refine=refine)
    mesh = prepare(mesh)
    xyz = mesh["xyz"]
    n_nodes = len(xyz)
    ndof = 3*n_nodes
    K = fem3d.assemble(xyz, mesh["soil"], mat["Es"], mat["nus"], ndof)
    f = fem3d.surface_load(xyz, mesh["load"], np.array([0.0, 0.0, mat["q"]]), ndof)     # upward traction q
    x, y, z = xyz.T
    tol = 1e-6
    used = np.zeros(n_nodes, bool)
    used[np.unique(mesh["soil"])] = True
    fixed_values = {}
    for nd in np.where(used & (z < -g["Hz"] + tol))[0]:                                  # rough rigid base
        fixed_values[(nd, 0)] = fixed_values[(nd, 1)] = fixed_values[(nd, 2)] = 0.0
    for nd in np.where(used & (x > g["Lx"] - tol))[0]:                                  # smooth end wall
        fixed_values.setdefault((nd, 0), 0.0)
    for nd in np.where(used & (y > g["Ly"] - tol))[0]:                                  # smooth side wall
        fixed_values.setdefault((nd, 1), 0.0)
    for nd in np.where(used & (x < tol))[0]:                                            # symmetry planes
        fixed_values.setdefault((nd, 0), 0.0)
    for nd in np.where(used & (y < tol))[0]:
        fixed_values.setdefault((nd, 1), 0.0)
    for nd in np.where(~used)[0]:                                                       # nodes not in any element
        for i in range(3):
            fixed_values[(nd, i)] = 0.0
    fixed = np.array([3*nd + i for (nd, i) in fixed_values])
    values = np.array(list(fixed_values.values()))
    u, info = fem3d.solve(K, f, fixed, values, B=fem3d.rigid_body_modes(xyz))
    return xyz, mesh["soil"], u, info


class BoxFieldSampler(object):
    """Displacement and stress of the finite element solution at arbitrary points (TET10 interpolation)."""

    def __init__(self, xyz, conn, u, E, nu):
        self.xyz, self.conn, self.U = xyz, conn, u.reshape(-1, 3)
        self.E, self.nu = E, nu
        self.G = E/(2*(1 + nu))
        self.lam = 2*self.G*nu/(1 - 2*nu)
        self.V = xyz[conn[:, :4]]
        self.tree = cKDTree(self.V.mean(1))

    def _locate(self, p):
        """Element containing p and its barycentric coordinates (vertex tetrahedra)."""
        _, candidates = self.tree.query(p, k=200)
        best, best_k, best_lam = -1e9, None, None
        for k in candidates:
            A = np.c_[self.V[k, 1:] - self.V[k, 0]].T
            lam = np.linalg.solve(A, p - self.V[k, 0])
            l4 = np.r_[1 - lam.sum(), lam]
            if l4.min() > best:
                best, best_k, best_lam = l4.min(), k, lam
            if l4.min() >= -1e-9:
                break
        if best < -1e-9:                    # search all elements whose bounding box contains p
            V = self.V
            hit = np.where(np.all((V.min(1) <= p + 1e-7) & (V.max(1) >= p - 1e-7), 1))[0]
            for k in hit:
                A = np.c_[V[k, 1:] - V[k, 0]].T
                lam = np.linalg.solve(A, p - V[k, 0])
                l4 = np.r_[1 - lam.sum(), lam]
                if l4.min() > best:
                    best, best_k, best_lam = l4.min(), k, lam
        if best < -1e-3:
            raise RuntimeError(f"point {p} not located (best barycentric coordinate {best:.2e})")
        return best_k, best_lam

    def at(self, p):
        """Displacement (3,) and stress (3, 3) at p = (x, y, z), finite element convention (z up)."""
        k, lam = self._locate(p)
        N, dN = fem3d.tet10_shape(*lam)
        X = self.xyz[self.conn[k]]
        Ue = self.U[self.conn[k]]
        J = X.T @ dN
        grad_N = dN @ np.linalg.inv(J)
        grad_u = Ue.T @ grad_N
        eps = 0.5*(grad_u + grad_u.T)
        S = self.lam*np.trace(eps)*np.eye(3) + 2*self.G*eps
        return N @ Ue, S

    def ring_sample(self, theta, x0, e, z0, R):
        """Stresses and displacements on the circle y = e + R sin(theta), z = z0 - R cos(theta) (z down) at x = x0, in the
        convention of the analytical solution: uz_theory = -uz_FE, tyz_theory = -tyz_FE. Points at y < 0 are taken from
        the mirror image of the quarter model."""
        n = len(theta)
        u = np.zeros((n, 3))
        syy, szz, tyz = np.zeros(n), np.zeros(n), np.zeros(n)
        for i, th in enumerate(theta):
            yt, zt = e + R*np.sin(th), z0 - R*np.cos(th)
            sign = 1.0
            if yt < 0:
                yt, sign = -yt, -1.0
            ui, S = self.at(np.array([abs(x0), yt, -zt]))
            u[i] = (ui[0], sign*ui[1], -ui[2])
            syy[i], szz[i], tyz[i] = S[1, 1], S[2, 2], -sign*S[1, 2]
        return dict(syy=syy, szz=szz, tyz=tyz), (u[:, 0], u[:, 1], u[:, 2])


def axis_samples(sampler, g):
    """Ring-mean displacements and the line load D sigma_z at the axis for x = 0 ... Lt."""
    Lt, e, R, z0 = g["Lt"], g.get("e", 0.0), g["R"], g["z0"]
    xs = np.linspace(0, Lt, max(13, int(np.ceil(Lt/0.75)) + 1))
    up, lateral, q_l = [], [], []
    for x0 in xs:
        _, (_, uy, uz) = sampler.ring_sample(THETA_MEAN, float(x0), e, z0, R)
        up.append(float(-np.mean(uz)))
        lateral.append(float(np.mean(uy)))
        _, S = sampler.at(np.array([x0, e, -z0]))
        q_l.append(2*R*float(S[2, 2]))
    return dict(x=xs.tolist(), up=up, lateral=lateral, q_l=q_l)


def run(name, stations=(0.0,), refine_x=4.0, out_dir=None, with_axis=True):
    case = box_cases.get(name)
    g, mat = case["geo"], case["mat"]
    t0 = time.time()
    xyz, conn, u, info = solve_free_field(case, refine_x=refine_x)
    t_solve = time.time() - t0
    sampler = BoxFieldSampler(xyz, conn, u, mat["Es"], mat["nus"])
    ring = {}
    for x0 in stations:
        st, (ux, uy, uz) = sampler.ring_sample(THETA, float(x0), g.get("e", 0.0), g["z0"], g["R"])
        ring[f"{float(x0):g}"] = dict(syy=st["syy"].tolist(), szz=st["szz"].tolist(), tyz=st["tyz"].tolist(),
                                      ux=ux.tolist(), uy=uy.tolist(), uz=uz.tolist())
    out = dict(case_name=name, case=case, h_ring=0.5, refine_x=refine_x, soil_elements=int(len(conn)), nodes=int(len(xyz)),
               solver=info, Es=mat["Es"], nu=mat["nus"], e=g.get("e", 0.0), z0=g["z0"], R=g["R"],
               theta_deg=np.degrees(THETA).tolist(), ring=ring,
               axis=axis_samples(sampler, g) if with_axis else None,
               seconds_solve=t_solve, seconds_total=time.time() - t0,
               convention="z positive downward; stresses tension positive; uz positive downward; q_l relief positive")
    out_dir = out_dir or os.path.join(HERE, "output")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"free_field_{name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print(f"free_field_{name}: {len(conn)} elements, solve {t_solve:.0f} s, total {out['seconds_total']:.0f} s -> {path}",
          flush=True)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cases", nargs="+")
    ap.add_argument("--stations", nargs="*", type=float, default=[0.0], help="ring sections x0 (m)")
    ap.add_argument("--refine-x", type=float, default=4.0, help="length of the refined zone along the tunnel (m)")
    ap.add_argument("--no-axis", action="store_true", help="skip the samples along the axis")
    ap.add_argument("--out", default=None, help="output folder (default fe/box/output)")
    args = ap.parse_args()
    for name in args.cases:
        run(name, args.stations, args.refine_x, args.out, not args.no_axis)
