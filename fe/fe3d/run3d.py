"""Three-dimensional finite element analysis of one case of "Comparison with 3D finite element analyses": mesh, assembly, boundary conditions, solution and
the lining results at the excavation center.

Boundary conditions: symmetry on x = 0 and y = 0; on the far faces (x = Lx, y = Ly, z = -Hz) either the Mindlin
displacement of the excavation load (bc "mindlin", the half-space of the analytical solution) or a rigid rough base
with rollers on the far sides (bc "rigid_base", "Effect of the ground below the tunnel"). The end face of the lining at x = Lx is free.
Interface: no slip ("bond") with shared nodes; full slip ("slip") with duplicated interface nodes that share only the
radial displacement (an exact linear constraint u = T v).
Results at the excavation center (x = 0): change in earth pressure from the lining nodal forces, hoop force and
moment from the linear distribution of the hoop stress through the thickness, vertical and horizontal convergence; heave of the crown and
invert along the tunnel.

Usage: python run3d.py <case> <mesh> [output folder]   e.g. python run3d.py B1_slip h06
Writes <output folder>/<case>_<mesh>.json (default folder: fe/fe3d/output) with the keys "case" and "fe", the layout
of the archived files in data/fe/fe3d/results (which also hold the analytical values of the archived runs).
"""
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import fem3d as F
import mesh3d
import cases3d
from fe_results import summary
from tunnel_excavation.free_field import MindlinFreeField


def prepare(mesh):
    """Convert the connectivities from the Gmsh node order to the order of fem3d."""
    mesh["soil"] = F.reorder_from_gmsh(mesh["soil"])
    if len(mesh["lining"]):
        mesh["lining"] = F.reorder_from_gmsh(mesh["lining"])
    mesh["load"] = F.reorder_from_gmsh(mesh["load"])
    return mesh


def split_interface(mesh):
    """Duplicate the nodes shared by soil and lining (outer cylinder) for the lining.

    Returns the new mesh, the soil-side node numbers and the lining-side (new) node numbers of the pairs."""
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


def slip_transform(xyz, soil_nodes, lining_nodes, z0, ndof):
    """Full-slip constraint u = T v: each interface pair shares the radial displacement; the circumferential and
    axial components of the soil and lining nodes stay independent. Local basis e_r, e_t (circumferential), e_x."""
    n_nodes = ndof//3
    on_interface = np.zeros(n_nodes, bool)
    on_interface[soil_nodes] = True
    on_interface[lining_nodes] = True
    rows, cols, vals = [], [], []
    column = 0
    reduced_of = {}
    for node in np.where(~on_interface)[0]:
        for i in range(3):
            rows.append(3*node + i)
            cols.append(column)
            vals.append(1.0)
            reduced_of[(node, i)] = column
            column += 1
    pairs = []
    for s, l in zip(soil_nodes, lining_nodes):
        y, z = xyz[s, 1], xyz[s, 2] + z0
        r = np.hypot(y, z)
        e_r = np.array([0.0, y/r, z/r])
        e_t = np.array([0.0, z/r, -y/r])
        e_x = np.array([1.0, 0.0, 0.0])
        c_radial = column
        column += 1
        c_soil = (column, column + 1)
        column += 2
        c_lining = (column, column + 1)
        column += 2
        for i in range(3):
            for node, (c_t, c_x) in ((s, c_soil), (l, c_lining)):
                rows += [3*node + i]*3
                cols += [c_radial, c_t, c_x]
                vals += [e_r[i], e_t[i], e_x[i]]
        pairs.append((s, l, c_radial, c_soil, c_lining, e_r, e_t))
    T = sp.csr_matrix((vals, (rows, cols)), shape=(ndof, column))
    return T, reduced_of, pairs


def soil_modulus(xyz, conn, mat, geo):
    """Element moduli: uniform Es, or for the profile ("power", m) E = Es (z/z0)^m at the element centroid depth z,
    not below 0.1 Es."""
    profile = mat.get("profile")
    if not profile:
        return mat["Es"]
    depth = -xyz[conn[:, :4]].mean(axis=1)[:, 2]
    return mat["Es"]*np.maximum((np.maximum(depth, 1e-3)/geo["z0"])**profile[1], 0.1)


def boundary_values(mesh, case):
    """Prescribed displacements {(node, component): value} of the symmetry planes and the far faces."""
    geo, mat = case["geo"], case["mat"]
    xyz = mesh["xyz"]
    n_nodes = len(xyz)
    Lx, Ly, Hz = geo["Lx"], geo["Ly"], geo["Hz"]
    tol = 1e-6
    x, y, z = xyz.T
    used = np.zeros(n_nodes, bool)
    used[np.unique(np.concatenate([mesh["soil"].ravel(), mesh["lining"].ravel()]))] = True
    lining_node = np.zeros(n_nodes, bool)
    lining_node[np.unique(mesh["lining"])] = True
    far = used & ((x > Lx - tol) | (y > Ly - tol) | (z < -Hz + tol)) & ~lining_node
    prescribed = {}
    if case.get("bc", "mindlin") == "mindlin":
        ff = MindlinFreeField(geo["Lp"], geo["Bp"], geo["He"], mat["q"], mat["nus"], mat["Es"], n_gauss=40)
        ux, uy, uz = ff.u(x[far], y[far], -z[far])                  # analytical z is downward
        for node, a, b, c in zip(np.where(far)[0], ux, uy, -uz):
            prescribed[(node, 0)], prescribed[(node, 1)], prescribed[(node, 2)] = a, b, c
    else:
        for node in np.where(used & (z < -Hz + tol))[0]:
            prescribed[(node, 0)], prescribed[(node, 1)], prescribed[(node, 2)] = 0.0, 0.0, 0.0
        for node in np.where(used & (x > Lx - tol) & ~lining_node)[0]:
            prescribed.setdefault((node, 0), 0.0)
        for node in np.where(used & (y > Ly - tol))[0]:
            prescribed.setdefault((node, 1), 0.0)
    for node in np.where(used & (x < tol))[0]:
        prescribed.setdefault((node, 0), 0.0)
    for node in np.where(used & (y < tol))[0]:
        prescribed.setdefault((node, 1), 0.0)
    for node in np.where(~used)[0]:
        for i in range(3):
            prescribed[(node, i)] = 0.0
    return prescribed


def run(case, label, verbose=True):
    """Mesh and solve one case; returns the lining results (see post) with mesh size, solver data and run time."""
    t0 = time.time()
    geo, mat = case["geo"], case["mat"]
    mesh = mesh3d.build(geo["Lx"], geo["Ly"], geo["Hz"], geo["R"], geo["t"], geo["z0"], geo["Lp"], geo["Bp"], geo["He"],
                        h_lin=case["mesh"]["h_lin"], h_far=case["mesh"]["h_far"], h_sheet=case["mesh"]["h_sheet"],
                        grow=case["mesh"]["grow"], excavated=geo.get("excavated", False),
                        h_cap=case["mesh"].get("h_cap", 0.8))
    mesh = prepare(mesh)
    slip = case["interface"] == "slip"
    if slip:
        mesh, soil_pairs, lining_pairs = split_interface(mesh)
    xyz = mesh["xyz"]
    n_nodes = len(xyz)
    ndof = 3*n_nodes
    if verbose:
        print(f"[{label}] mesh {time.time() - t0:.0f} s: nodes {n_nodes}, soil {len(mesh['soil'])}, "
              f"lining {len(mesh['lining'])}", flush=True)
    E_soil = soil_modulus(xyz, mesh["soil"], mat, geo)
    K = (F.assemble(xyz, mesh["soil"], E_soil, mat["nus"], ndof)
         + F.assemble(xyz, mesh["lining"], mat["Ec"], mat["nuc"], ndof))
    f = F.surface_load(xyz, mesh["load"], np.array([0.0, 0.0, mat["q"]]), ndof)          # upward stress q
    if verbose:
        print(f"[{label}] assembled {time.time() - t0:.0f} s, nnz {K.nnz/1e6:.1f} M, "
              f"load resultant {f[2::3].sum():.1f} kN (quarter)", flush=True)
    prescribed = boundary_values(mesh, case)
    if slip:
        T, reduced_of, pairs = slip_transform(xyz, soil_pairs, lining_pairs, geo["z0"], ndof)
        fixed, values = [], []
        for (node, i), v in prescribed.items():
            if (node, i) in reduced_of:
                fixed.append(reduced_of[(node, i)])
                values.append(v)
        x, y = xyz[:, 0], xyz[:, 1]
        for s, l, c_radial, c_soil, c_lining, e_r, e_t in pairs:   # symmetry planes at the interface pairs
            if x[s] < 1e-6:
                fixed += [c_soil[1], c_lining[1]]
                values += [0.0, 0.0]
            if y[s] < 1e-6:
                fixed += [c_soil[0], c_lining[0]]
                values += [0.0, 0.0]
        fixed, first = np.unique(np.array(fixed), return_index=True)
        values = np.array(values)[first]
        # rigid-body modes in the reduced basis (exact for a rigid motion)
        B_full = F.rigid_body_modes(xyz)
        B = np.zeros((T.shape[1], 6))
        for (node, i), column in reduced_of.items():
            B[column] = B_full[3*node + i]
        for s, l, c_radial, c_soil, c_lining, e_r, e_t in pairs:
            v = B_full[3*s:3*s + 3]
            B[c_radial] = e_r @ v
            B[c_soil[0]] = e_t @ v
            B[c_soil[1]] = v[0]
            B[c_lining[0]] = e_t @ v
            B[c_lining[1]] = v[0]
        u, solver = F.solve(K, f, fixed, values, T=T, B=B, verbose=verbose)
    else:
        fixed = np.array([3*node + i for (node, i) in prescribed])
        values = np.array(list(prescribed.values()))
        fixed, first = np.unique(fixed, return_index=True)
        values = values[first]
        u, solver = F.solve(K, f, fixed, values, B=F.rigid_body_modes(xyz), verbose=verbose)
    if verbose:
        print(f"[{label}] solved {time.time() - t0:.0f} s", flush=True)
    residual = K @ u - f
    res = post(mesh, u, case)
    res["equilibrium"] = dict(applied_z=float(f[2::3].sum()), reaction_z=float(-residual[2::3].sum()),
                              reaction_x=float(-residual[0::3].sum()), reaction_y=float(-residual[1::3].sum()))
    res.update(label=label, nodes=n_nodes, soil_elems=len(mesh["soil"]), lining_elems=len(mesh["lining"]),
               solver=solver, seconds=time.time() - t0)
    return res


def post(mesh, u, case):
    """Lining results at the excavation center and the heave along the tunnel (finite element sign conventions:
    z upward; the change in earth pressure dp is positive in compression, theta from the crown toward +y)."""
    geo, mat = case["geo"], case["mat"]
    xyz = mesh["xyz"]
    R, t, z0 = geo["R"], geo["t"], geo["z0"]
    U = u.reshape(-1, 3)
    out = {}

    # earth pressure from the lining nodal forces (variationally consistent tractions on the outer surface)
    ndof = 3*len(xyz)
    K_lining = F.assemble(xyz, mesh["lining"], mat["Ec"], mat["nuc"], ndof)
    f_int = (K_lining @ u).reshape(-1, 3)
    r_all = np.hypot(xyz[:, 1], xyz[:, 2] + z0)
    faces = [(0, 1, 2, 4, 5, 6), (0, 1, 3, 4, 8, 7), (1, 2, 3, 5, 9, 8), (0, 2, 3, 6, 9, 7)]
    tri = []
    for face in faces:
        candidates = mesh["lining"][:, face]
        on_outer = np.all(np.abs(r_all[candidates] - R) < 1e-6, axis=1)
        tri.append(candidates[on_outer])
    tri = np.vstack(tri)
    M_surface = F.surface_mass(xyz, tri, len(xyz))
    surface_nodes = np.unique(tri)
    M_ss = M_surface[surface_nodes][:, surface_nodes].tocsc()
    y, z = xyz[surface_nodes, 1], xyz[surface_nodes, 2] + z0
    rr = np.hypot(y, z)
    e_r = np.stack([0*y, y/rr, z/rr], 1)
    e_t = np.stack([0*y, z/rr, -y/rr], 1)
    f_r = np.einsum("ni,ni->n", f_int[surface_nodes], e_r)
    f_t = np.einsum("ni,ni->n", f_int[surface_nodes], e_t)
    f_t[np.abs(xyz[surface_nodes, 1]) < 1e-6] = 0.0     # on y = 0, e_t = e_y carries the symmetry reaction
    traction_r = spla.spsolve(M_ss, f_r)
    traction_t = spla.spsolve(M_ss, f_t)
    theta = np.degrees(np.arctan2(y, z)) % 360
    at_center = xyz[surface_nodes, 0] < 1e-6
    order = np.argsort(theta[at_center])
    out["contact"] = dict(theta=theta[at_center][order].tolist(), dp=(-traction_r[at_center][order]).tolist(),
                          tau=(traction_t[at_center][order]).tolist())
    th, dp = np.radians(theta[at_center][order]), -traction_r[at_center][order]
    out["harm"] = {f"a{n}": float(np.trapezoid(dp*np.cos(n*th), th)*(0.5 if n == 0 else 1.0)*2/np.pi) for n in range(5)}

    # hoop force and moment: hoop stress with a linear distribution through the thickness in 5-degree bins near x = 0
    S, P = F.stress_at_points(xyz, mesh["lining"], u, mat["Ec"], mat["nuc"])
    S, P = S.reshape(-1, 3, 3), P.reshape(-1, 3)
    near = P[:, 0] < case["post"]["x_band"]
    S, P = S[near], P[near]
    yy, zz = P[:, 1], P[:, 2] + z0
    r = np.hypot(yy, zz)
    th = np.arctan2(yy, zz)
    e_hoop = np.stack([0*yy, zz/r, -yy/r], 1)
    s_hoop = np.einsum("ni,nij,nj->n", e_hoop, S, e_hoop)
    r_mid = R - t/2
    rows = []
    for angle in np.arange(0, 181, 5):
        in_bin = np.abs(np.degrees(th) - angle) < 2.5
        if angle == 0:
            in_bin = np.degrees(th) < 2.5
        if angle == 180:
            in_bin = np.degrees(th) > 177.5
        if in_bin.sum() < 6:
            continue
        A = np.stack([np.ones(in_bin.sum()), r[in_bin] - r_mid], 1)
        coef = np.linalg.lstsq(A, s_hoop[in_bin], rcond=None)[0]
        rows.append((angle, coef[0]*t, coef[1]*t**3/12))
    rows = np.array(rows)
    out["hoop"] = dict(theta=rows[:, 0].tolist(), N=rows[:, 1].tolist(), M=rows[:, 2].tolist())

    # displacements of the outer surface at x = 0 and along the crown and invert
    lining_nodes = np.unique(mesh["lining"])
    outer = lining_nodes[np.abs(np.hypot(xyz[lining_nodes, 1], xyz[lining_nodes, 2] + z0) - R) < 1e-6]

    def nearest(x_target, theta_target):
        yv, zv = xyz[outer, 1], xyz[outer, 2] + z0
        tv = np.degrees(np.arctan2(yv, zv)) % 360
        d = np.hypot(xyz[outer, 0] - x_target, (tv - theta_target)*np.pi/180*R)
        return outer[np.argmin(d)]
    crown, invert, springline = nearest(0.0, 0.0), nearest(0.0, 180.0), nearest(0.0, 90.0)
    out["dDv"] = float(U[crown, 2] - U[invert, 2])
    out["dDh"] = float(2*U[springline, 1])
    out["w_crown0"] = float(U[crown, 2])
    out["w_invert0"] = float(U[invert, 2])
    crown_line = outer[(np.abs(xyz[outer, 1]) < 1e-6) & (xyz[outer, 2] + z0 > 0)]
    invert_line = outer[(np.abs(xyz[outer, 1]) < 1e-6) & (xyz[outer, 2] + z0 < 0)]
    oc, oi = np.argsort(xyz[crown_line, 0]), np.argsort(xyz[invert_line, 0])
    out["crown"] = dict(x=xyz[crown_line, 0][oc].tolist(), w=U[crown_line, 2][oc].tolist())
    out["invert"] = dict(x=xyz[invert_line, 0][oi].tolist(), w=U[invert_line, 2][oi].tolist())
    return out


if __name__ == "__main__":
    name, mesh_key = sys.argv[1], sys.argv[2]
    folder = sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, "output")
    os.makedirs(folder, exist_ok=True)
    case = cases3d.case_with_mesh(name, mesh_key)
    fe = run(case, f"{name}_{mesh_key}")
    path = os.path.join(folder, f"{name}_{mesh_key}.json")
    with open(path, "w") as f:
        json.dump(dict(case=case, fe=fe), f)
    s = summary(fe)
    print(f"{name}_{mesh_key}: {fe['seconds']:.0f} s | a0 {s['fe_a0']:.1f} a1 {s['fe_a1']:.1f} a2 {s['fe_a2']:.1f} kPa, "
          f"max |M| {s['fe_M']:.1f} kN m/m, dDv {s['fe_dDv']:.2f} mm, axis heave {s['fe_w_axis']:.1f} mm -> {path}")
