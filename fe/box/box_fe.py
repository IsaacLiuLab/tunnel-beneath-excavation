"""Finite element model of a model box WITH the tunnel ("Model tests with alpha = 1"): elastic TET10 analysis of the quarter box with a rough
rigid base and smooth side walls, a continuous lining (full slip or no slip), and the unloading on the pit base (excavated
soil removed) or on a force sheet. Used as a check of the model-box free field and plotted in Fig. 10 (dotted lines).

Interface: no slip ("bond") with shared nodes; full slip ("slip") with duplicated interface nodes that share only the
radial displacement (exact linear constraint u = T v). The tunnel axis may be offset across (geo["e"], Cheng et al. 2021).
Results at the section x = 0 (the excavation center): change in earth pressure from the nodal forces of the lining,
harmonics a0-a4 (and b1-b4), hoop force and moment from the linear distribution of the hoop stress through the thickness, convergence; along the tunnel: crown
pressure and the crown and invert displacements.

Usage: python fe/box/box_fe.py <case> [<case> ...] [--out DIR]   (cases in box_cases.py, e.g. li_He12_slip_exc)
Writes <DIR>/<case>.json (default fe/box/output) with the keys "case" and "fe", the layout of the archived files in
data/fe/box/. The finite element kernel is fe/fe3d/fem3d.py.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "fe", "fe3d"))
sys.path.insert(0, HERE)
try:
    import fem3d as F
except ImportError as err:
    raise ImportError("the finite element kernel fe/fe3d/fem3d.py is required") from err
import box_cases
import box_mesh
from box_free_field import prepare


def split_interface(mesh):
    """Duplicate the nodes shared by soil and lining for the lining; return the mesh and the node pairs (soil, lining)."""
    xyz = mesh["xyz"]
    shared = np.intersect1d(np.unique(mesh["soil"]), np.unique(mesh["lining"]))
    new = np.arange(len(xyz), len(xyz) + len(shared))
    new_of = dict(zip(shared.tolist(), new.tolist()))
    lining = mesh["lining"].copy()
    on_interface = np.isin(lining, shared)
    lining[on_interface] = np.vectorize(new_of.get)(lining[on_interface])
    out = dict(mesh)
    out["xyz"] = np.vstack([xyz, xyz[shared]])
    out["lining"] = lining
    return out, shared, new


def slip_transform(xyz, soil_nodes, lining_nodes, z0, ndof, e=0.0):
    """u_full = T v: each interface pair shares the radial displacement; the tangential components stay independent.
    Local basis at a pair: e_r (radial in the y-z plane about the axis at y = e), e_t (circumferential), e_x."""
    n_nodes = ndof//3
    on_interface = np.zeros(n_nodes, bool)
    on_interface[soil_nodes] = True
    on_interface[lining_nodes] = True
    rows, cols, vals = [], [], []
    col = 0
    reduced_of = {}
    for nd in np.where(~on_interface)[0]:
        for i in range(3):
            rows.append(3*nd + i)
            cols.append(col)
            vals.append(1.0)
            reduced_of[(nd, i)] = col
            col += 1
    info = []
    for s, l in zip(soil_nodes, lining_nodes):
        y, z = xyz[s, 1] - e, xyz[s, 2] + z0
        r = np.hypot(y, z)
        er = np.array([0.0, y/r, z/r])
        et = np.array([0.0, z/r, -y/r])
        ex = np.array([1.0, 0.0, 0.0])
        c_radial = col
        col += 1
        c_soil = (col, col + 1)
        col += 2
        c_lining = (col, col + 1)
        col += 2
        for i in range(3):
            for nd, (ct, cx) in ((s, c_soil), (l, c_lining)):
                rows += [3*nd + i]*3
                cols += [c_radial, ct, cx]
                vals += [er[i], et[i], ex[i]]
        info.append((s, l, c_radial, c_soil, c_lining, er, et))
    T = sp.csr_matrix((vals, (rows, cols)), shape=(ndof, col))
    return T, reduced_of, info


def run(case, label, verbose=True):
    t0 = time.time()
    g, mat, msh = case["geo"], case["mat"], case["mesh"]
    e = g.get("e", 0.0)
    m = box_mesh.build(g["Lx"], g["Ly"], g["Hz"], g["R"], g["t"], g["z0"], g["Lp"], g["Bp"], g["He"], h_lin=msh["h_lin"],
                       h_far=msh["h_far"], h_sheet=msh["h_sheet"], grow=msh["grow"], excavated=g.get("excavated", False),
                       h_cap=msh.get("h_cap", 0.8), Lt=g["Lt"], e=e)
    m = prepare(m)
    slip = case["interface"] == "slip"
    if slip:
        m, shared, new = split_interface(m)
    xyz = m["xyz"]
    n_nodes = len(xyz)
    ndof = 3*n_nodes
    if verbose:
        print(f"[{label}] mesh {time.time() - t0:.0f} s: nodes {n_nodes}, soil {len(m['soil'])}, lining {len(m['lining'])}",
              flush=True)
    K = F.assemble(xyz, m["soil"], mat["Es"], mat["nus"], ndof) + F.assemble(xyz, m["lining"], mat["Ec"], mat["nuc"], ndof)
    f = F.surface_load(xyz, m["load"], np.array([0.0, 0.0, mat["q"]]), ndof)       # upward traction q
    x, y, z = xyz.T
    tol = 1e-6
    used = np.zeros(n_nodes, bool)
    used[np.unique(np.concatenate([m["soil"].ravel(), m["lining"].ravel()]))] = True
    lining_nodes = np.zeros(n_nodes, bool)
    lining_nodes[np.unique(m["lining"])] = True
    fixed_values = {}
    for nd in np.where(used & (z < -g["Hz"] + tol))[0]:                                 # rough rigid base
        fixed_values[(nd, 0)], fixed_values[(nd, 1)], fixed_values[(nd, 2)] = 0.0, 0.0, 0.0
    for nd in np.where(used & (x > g["Lx"] - tol) & ~lining_nodes)[0]:                  # smooth end wall
        fixed_values.setdefault((nd, 0), 0.0)
    for nd in np.where(used & (y > g["Ly"] - tol))[0]:                                 # smooth side wall
        fixed_values.setdefault((nd, 1), 0.0)
    for nd in np.where(used & (x < tol))[0]:                                           # symmetry planes
        fixed_values.setdefault((nd, 0), 0.0)
    for nd in np.where(used & (y < tol))[0]:
        fixed_values.setdefault((nd, 1), 0.0)
    for nd in np.where(~used)[0]:
        for i in range(3):
            fixed_values[(nd, i)] = 0.0
    if slip:
        T, reduced_of, info = slip_transform(xyz, shared, new, g["z0"], ndof, e)
        fixed, values = [], []
        for (nd, i), v in fixed_values.items():
            if (nd, i) in reduced_of:
                fixed.append(reduced_of[(nd, i)])
                values.append(v)
        for s, l, c_radial, c_soil, c_lining, er, et in info:          # symmetry planes at the interface pairs
            if x[s] < tol:
                fixed += [c_soil[1], c_lining[1]]
                values += [0.0, 0.0]
            if y[s] < tol:
                fixed += [c_soil[0], c_lining[0]]
                values += [0.0, 0.0]
        fixed, values = np.array(fixed), np.array(values)
        first = np.unique(fixed, return_index=True)[1]
        fixed, values = fixed[first], values[first]
        modes = F.rigid_body_modes(xyz)
        B = np.zeros((T.shape[1], 6))                                  # rigid-body modes in the reduced basis
        for (nd, i), c in reduced_of.items():
            B[c] = modes[3*nd + i]
        for s, l, c_radial, c_soil, c_lining, er, et in info:
            v = modes[3*s:3*s + 3]
            B[c_radial] = er @ v
            B[c_soil[0]] = et @ v
            B[c_soil[1]] = v[0]
            B[c_lining[0]] = et @ v
            B[c_lining[1]] = v[0]
        u, solver = F.solve(K, f, fixed, values, T=T, B=B, verbose=verbose)
    else:
        fixed = np.array([3*nd + i for (nd, i) in fixed_values])
        values = np.array(list(fixed_values.values()))
        first = np.unique(fixed, return_index=True)[1]
        fixed, values = fixed[first], values[first]
        u, solver = F.solve(K, f, fixed, values, B=F.rigid_body_modes(xyz), verbose=verbose)
    if verbose:
        print(f"[{label}] solved {time.time() - t0:.0f} s", flush=True)
    r = K @ u - f
    res = post(m, u, case)
    res["equilibrium"] = dict(applied_z=float(f[2::3].sum()), reaction_z=float(-r[2::3].sum()),
                              reaction_x=float(-r[0::3].sum()), reaction_y=float(-r[1::3].sum()))
    res.update(label=label, nodes=n_nodes, soil_elems=len(m["soil"]), lining_elems=len(m["lining"]), solver=solver,
               seconds=time.time() - t0)
    return res


def post(m, u, case):
    """Lining results at x = 0 and along the crown and invert."""
    g, mat = case["geo"], case["mat"]
    xyz = m["xyz"]
    R, t, z0, e = g["R"], g["t"], g["z0"], g.get("e", 0.0)
    U = u.reshape(-1, 3)
    out = {}
    # contact traction from the nodal forces of the lining on its outer surface (variationally consistent)
    ndof = 3*len(xyz)
    K_lining = F.assemble(xyz, m["lining"], mat["Ec"], mat["nuc"], ndof)
    f_int = (K_lining @ u).reshape(-1, 3)
    r_all = np.hypot(xyz[:, 1] - e, xyz[:, 2] + z0)
    faces = [(0, 1, 2, 4, 5, 6), (0, 1, 3, 4, 8, 7), (1, 2, 3, 5, 9, 8), (0, 2, 3, 6, 9, 7)]
    tri = []
    for fc in faces:
        cand = m["lining"][:, fc]
        ok = np.all(np.abs(r_all[cand] - R) < 1e-6, axis=1)
        tri.append(cand[ok])
    tri = np.vstack(tri)
    Ms = F.surface_mass(xyz, tri, len(xyz))
    sn = np.unique(tri)
    Mss = Ms[sn][:, sn].tocsc()
    y, z = xyz[sn, 1] - e, xyz[sn, 2] + z0
    rr = np.hypot(y, z)
    er = np.stack([0*y, y/rr, z/rr], 1)
    et = np.stack([0*y, z/rr, -y/rr], 1)
    fr = np.einsum("ni,ni->n", f_int[sn], er)
    ft = np.einsum("ni,ni->n", f_int[sn], et)
    if e == 0.0:            # on the plane y = 0, e_t carries the symmetry reaction; the true shear is zero there
        ft[np.abs(xyz[sn, 1]) < 1e-6] = 0.0
    tr = spla.spsolve(Mss, fr)
    tt = spla.spsolve(Mss, ft)
    theta = np.degrees(np.arctan2(y, z)) % 360                      # from the crown toward +y
    crown_line = (np.abs(y) < 1e-6) & (z > 0)
    oc = np.argsort(xyz[sn, 0][crown_line])
    out["crown_dp"] = dict(x=xyz[sn, 0][crown_line][oc].tolist(), dp=(-tr[crown_line][oc]).tolist())
    sel = xyz[sn, 0] < 1e-6
    o = np.argsort(theta[sel])
    out["contact"] = dict(theta=theta[sel][o].tolist(), dp=(-tr[sel][o]).tolist(), tau=(tt[sel][o]).tolist())
    thr, dpv = np.radians(theta[sel][o]), -tr[sel][o]
    scale = 2/np.pi                                                  # half circle of the quarter model
    if e != 0.0:                                                     # full circle: close the period
        thr, dpv, scale = np.append(thr, thr[0] + 2*np.pi), np.append(dpv, dpv[0]), 1/np.pi
    out["harm_sin"] = {f"b{n}": float(np.trapezoid(dpv*np.sin(n*thr), thr)*scale) for n in range(1, 5)}
    out["harm"] = {f"a{n}": float(np.trapezoid(dpv*np.cos(n*thr), thr)*(0.5 if n == 0 else 1.0)*scale) for n in range(5)}
    # hoop force and moment from the lining stresses near x = 0 (linear distribution through the thickness in 5-degree bins)
    S, P = F.stress_at_points(xyz, m["lining"], u, mat["Ec"], mat["nuc"])
    S, P = S.reshape(-1, 3, 3), P.reshape(-1, 3)
    keep = P[:, 0] < case["post"]["x_band"]
    S, P = S[keep], P[keep]
    yy, zz = P[:, 1] - e, P[:, 2] + z0
    r = np.hypot(yy, zz)
    th = np.arctan2(yy, zz)
    e_t = np.stack([0*yy, zz/r, -yy/r], 1)
    s_tt = np.einsum("ni,nij,nj->n", e_t, S, e_t)
    r_mid = R - t/2
    rows = []
    for a in np.arange(0, 181, 5):
        mk = np.abs(np.degrees(th) - a) < 2.5
        if a == 0:
            mk = np.degrees(th) < 2.5
        if a == 180:
            mk = np.degrees(th) > 177.5
        if mk.sum() < 6:
            continue
        A = np.stack([np.ones(mk.sum()), r[mk] - r_mid], 1)
        cf = np.linalg.lstsq(A, s_tt[mk], rcond=None)[0]
        rows.append((a, cf[0]*t, cf[1]*t**3/12))
    rows = np.array(rows)
    out["hoop"] = dict(theta=rows[:, 0].tolist(), N=rows[:, 1].tolist(), M=rows[:, 2].tolist())
    # displacements of the outer surface at x = 0 and along the crown and invert
    ln = np.unique(m["lining"])
    outer = ln[np.abs(np.hypot(xyz[ln, 1] - e, xyz[ln, 2] + z0) - R) < 1e-6]

    def pick(x_target, theta_target):
        yv, zv = xyz[outer, 1] - e, xyz[outer, 2] + z0
        tv = np.degrees(np.arctan2(yv, zv)) % 360
        d = np.hypot(xyz[outer, 0] - x_target, (tv - theta_target)*np.pi/180*R)
        return outer[np.argmin(d)]
    cr, inv, sp_right, sp_left = pick(0.0, 0.0), pick(0.0, 180.0), pick(0.0, 90.0), pick(0.0, 270.0)
    out["dDv"] = float(U[cr, 2] - U[inv, 2])
    out["dDh"] = float(U[sp_right, 1] - U[sp_left, 1])
    out["w_crown0"], out["w_invert0"] = float(U[cr, 2]), float(U[inv, 2])
    crown = outer[(np.abs(xyz[outer, 1] - e) < 1e-6) & (xyz[outer, 2] + z0 > 0)]
    invert = outer[(np.abs(xyz[outer, 1] - e) < 1e-6) & (xyz[outer, 2] + z0 < 0)]
    oc, oi = np.argsort(xyz[crown, 0]), np.argsort(xyz[invert, 0])
    out["crown"] = dict(x=xyz[crown, 0][oc].tolist(), w=U[crown, 2][oc].tolist())
    out["invert"] = dict(x=xyz[invert, 0][oi].tolist(), w=U[invert, 2][oi].tolist())
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cases", nargs="+")
    ap.add_argument("--out", default=os.path.join(HERE, "output"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for name in args.cases:
        case = box_cases.get(name)
        fe = run(case, name)
        with open(os.path.join(args.out, f"{name}.json"), "w", encoding="utf-8") as fo:
            json.dump(dict(case=case, fe=fe), fo)
        h = fe["harm"]
        print(f"{name}: {fe['seconds']:.0f} s | a0 {h['a0']:.1f} a1 {h['a1']:.1f} a2 {h['a2']:.1f}", flush=True)
