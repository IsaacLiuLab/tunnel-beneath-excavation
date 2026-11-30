"""Linear elastic finite elements with curved ten-node tetrahedra (TET10), used for the verification of "Comparison with 3D finite element analyses".

The kernel is independent of the analytical solution:
  - stiffness: isoparametric TET10 with the 11-point Keast rule (degree 4; the center weight is negative);
  - surface loads and traction recovery: six-node triangles (TRI6) with a 6-point degree-4 rule;
  - solver: conjugate gradients preconditioned by PyAMG smoothed aggregation with the rigid-body modes as near-null space.
Node and element arrays are 0-based. Element node order (after reorder_from_gmsh): vertices 0-3, then the mid-edge
nodes of the edges in EDGES; for TRI6, vertices 0-2, then the mid-edge nodes of TRI_EDGES.
Units: kN, m, kPa.
"""
import numpy as np
import scipy.sparse as sp
import pyamg

_KEAST_A, _KEAST_B = 0.399403576166799219, 0.100596423833200785
KEAST_RULE = np.array(
    [[0.25, 0.25, 0.25, -74/5625]]
    + [[p[0], p[1], p[2], 343/45000]
       for p in ((1/14, 1/14, 1/14), (11/14, 1/14, 1/14), (1/14, 11/14, 1/14), (1/14, 1/14, 11/14))]
    + [[p[0], p[1], p[2], 56/2250]
       for p in ((_KEAST_A, _KEAST_A, _KEAST_B), (_KEAST_A, _KEAST_B, _KEAST_A), (_KEAST_A, _KEAST_B, _KEAST_B),
                 (_KEAST_B, _KEAST_A, _KEAST_A), (_KEAST_B, _KEAST_A, _KEAST_B), (_KEAST_B, _KEAST_B, _KEAST_A))])

_TRI_POINTS = [(0.445948490915965, 0.108103018168070, 0.223381589678011),
               (0.091576213509771, 0.816847572980459, 0.109951743655322)]
TRI6_RULE = np.array([[p[0], p[1], w/2] for a, b, w in _TRI_POINTS for p in ((a, a), (a, b), (b, a))])

EDGES = [(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)]        # TET10 mid-edge nodes 4-9
TRI_EDGES = [(0, 1), (1, 2), (0, 2)]                            # TRI6 mid-edge nodes 3-5


def reorder_from_gmsh(conn):
    """Gmsh node order to the order used here.

    Gmsh TET10 mid-edge nodes: 4 (0,1), 5 (1,2), 6 (2,0), 7 (3,0), 8 (3,2), 9 (3,1); here (0,1), (1,2), (0,2), (0,3),
    (1,3), (2,3), so nodes 8 and 9 are swapped. The Gmsh TRI6 order is already the one used here. The permutation was
    confirmed on straight soil elements, where matching mid-edge nodes by position is unambiguous."""
    if conn.shape[1] == 10:
        return conn[:, [0, 1, 2, 3, 4, 5, 6, 7, 9, 8]].copy()
    return conn.copy()


def tet10_shape(xi, eta, zeta):
    """TET10 shape functions (10,) and their derivatives with respect to (xi, eta, zeta) (10, 3)."""
    L = np.array([1 - xi - eta - zeta, xi, eta, zeta])
    dL = np.array([[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    N = [L[i]*(2*L[i] - 1) for i in range(4)] + [4*L[i]*L[j] for i, j in EDGES]
    dN = [(4*L[i] - 1)*dL[i] for i in range(4)] + [4*(L[i]*dL[j] + L[j]*dL[i]) for i, j in EDGES]
    return np.array(N), np.array(dN)


def tri6_shape(xi, eta):
    """TRI6 shape functions (6,) and their derivatives with respect to (xi, eta) (6, 2)."""
    L = np.array([1 - xi - eta, xi, eta])
    dL = np.array([[-1, -1], [1, 0], [0, 1]], float)
    N = [L[i]*(2*L[i] - 1) for i in range(3)] + [4*L[i]*L[j] for i, j in TRI_EDGES]
    dN = [(4*L[i] - 1)*dL[i] for i in range(3)] + [4*(L[i]*dL[j] + L[j]*dL[i]) for i, j in TRI_EDGES]
    return np.array(N), np.array(dN)


SHAPE_AT_POINTS = [tet10_shape(*q[:3]) for q in KEAST_RULE]


def shape_gradients(X):
    """For element coordinates X (ne, 10, 3): list over the Keast points of (dN/dx (ne, 10, 3), weight * det J (ne,))."""
    out = []
    for (N, dN), q in zip(SHAPE_AT_POINTS, KEAST_RULE):
        J = np.einsum("eai,aj->eij", X, dN)
        det = np.linalg.det(J)
        Jinv = np.linalg.inv(J)
        if np.any(det <= 0):
            raise ValueError("non-positive Jacobian determinant")
        out.append((np.einsum("aj,eji->eai", dN, Jinv), q[3]*det))
    return out


def assemble(xyz, conn, E, nu, ndof, batch=4000):
    """Global stiffness matrix of the TET10 elements conn. E is a scalar or one value per element."""
    E_elem = np.broadcast_to(np.asarray(E, float), (len(conn),))
    K = sp.csr_matrix((ndof, ndof))
    I3 = np.eye(3)
    for start in range(0, len(conn), batch):
        c = conn[start:start + batch]
        X = xyz[c]
        ne = len(c)
        Eb = E_elem[start:start + batch]
        lam = (Eb*nu/((1 + nu)*(1 - 2*nu)))[:, None, None, None, None]
        mu = (Eb/(2*(1 + nu)))[:, None, None, None, None]
        Ke = np.zeros((ne, 10, 3, 10, 3))
        for G, wdet in shape_gradients(X):
            Ke += wdet[:, None, None, None, None]*(lam*np.einsum("eai,ebj->eaibj", G, G)
                                                   + mu*np.einsum("eak,ebk,ij->eaibj", G, G, I3)
                                                   + mu*np.einsum("eaj,ebi->eaibj", G, G))
        dof = (3*c[:, :, None] + np.arange(3)).reshape(ne, 30)
        rows = np.repeat(dof, 30, axis=1).ravel()
        cols = np.tile(dof, (1, 30)).ravel()
        K = K + sp.csr_matrix((Ke.reshape(ne, 30*30).ravel(), (rows, cols)), shape=(ndof, ndof))
    return K


def _facet_area_factors(xyz, tri, q):
    N, dN = tri6_shape(q[0], q[1])
    X = xyz[tri]
    t1 = np.einsum("eai,a->ei", X, dN[:, 0])
    t2 = np.einsum("eai,a->ei", X, dN[:, 1])
    return N, np.linalg.norm(np.cross(t1, t2), axis=1)*q[2]


def surface_load(xyz, tri, traction, ndof):
    """Consistent nodal forces of a constant traction vector over TRI6 facets (curved facets allowed)."""
    f = np.zeros(ndof)
    for q in TRI6_RULE:
        N, dA = _facet_area_factors(xyz, tri, q)
        for a in range(6):
            for i in range(3):
                np.add.at(f, 3*tri[:, a] + i, traction[i]*N[a]*dA)
    return f


def surface_mass(xyz, tri, n_nodes):
    """Scalar TRI6 mass matrix of the facets, used to recover tractions from nodal forces."""
    rows, cols, vals = [], [], []
    for q in TRI6_RULE:
        N, dA = _facet_area_factors(xyz, tri, q)
        for a in range(6):
            for b in range(6):
                rows.append(tri[:, a])
                cols.append(tri[:, b])
                vals.append(N[a]*N[b]*dA)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_nodes, n_nodes))


def stress_at_points(xyz, conn, u, E, nu):
    """Stress (ne, 11, 3, 3) and coordinates (ne, 11, 3) at the Keast points of the elements conn (scalar E)."""
    lam = E*nu/((1 + nu)*(1 - 2*nu))
    mu = E/(2*(1 + nu))
    X = xyz[conn]
    U = u.reshape(-1, 3)[conn]
    S, P = [], []
    for (N, dN), (G, wdet) in zip(SHAPE_AT_POINTS, shape_gradients(X)):
        grad_u = np.einsum("eai,eaj->eij", U, G)
        eps = 0.5*(grad_u + grad_u.transpose(0, 2, 1))
        tr = np.trace(eps, axis1=1, axis2=2)
        S.append(lam*tr[:, None, None]*np.eye(3) + 2*mu*eps)
        P.append(np.einsum("eai,a->ei", X, N))
    return np.stack(S, 1), np.stack(P, 1)


def rigid_body_modes(xyz):
    """Six rigid-body modes (3 dof per node) for node coordinates (n, 3)."""
    n = len(xyz)
    B = np.zeros((3*n, 6))
    x, y, z = xyz.T
    for i in range(3):
        B[i::3, i] = 1.0
    B[0::3, 3], B[1::3, 3] = -y, x
    B[1::3, 4], B[2::3, 4] = -z, y
    B[0::3, 5], B[2::3, 5] = z, -x
    return B


def solve(K, f, fixed, u_fixed, T=None, B=None, tol=1e-9, maxiter=4000, verbose=False):
    """Solve K u = f with u[fixed] = u_fixed.

    With a constraint transformation T (u = T v), T'KT v = T'f is solved and u = T v is returned; fixed and u_fixed
    then refer to the reduced numbering. B: near-null space for the multigrid preconditioner."""
    if T is not None:
        K = (T.T @ K @ T).tocsr()
        f = T.T @ f
    n = K.shape[0]
    free = np.ones(n, bool)
    free[fixed] = False
    u = np.zeros(n)
    u[fixed] = u_fixed
    rhs = f[free] - K[free][:, fixed] @ u_fixed
    K_ff = K[free][:, free].tocsr()
    ml = pyamg.smoothed_aggregation_solver(K_ff, B=None if B is None else B[free], max_coarse=2000, symmetry="symmetric")
    residuals = []
    u[free] = ml.solve(rhs, tol=tol, accel="cg", maxiter=maxiter, residuals=residuals)
    info = dict(iters=len(residuals) - 1, relres=float(residuals[-1]/residuals[0]))
    if verbose:
        print("CG iterations", info["iters"], "final relative residual", info["relres"], flush=True)
    return (T @ u if T is not None else u), info
