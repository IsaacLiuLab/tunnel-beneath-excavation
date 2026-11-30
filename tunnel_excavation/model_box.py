"""Model tests evaluated with alpha = 1 ("Model tests with alpha = 1"): free field of a model box and the finite beam of the n = 1 order.

Model-box free field. In the Li et al. (2025), Cheng et al. (2021) and Mao et al. (2026) tests, the excavation occupies most of
the model box, so the free field is taken from a finite element analysis of the box without the tunnel
(fe/box/box_free_field.py). SampledFreeField holds the stresses and displacements of that analysis on the tunnel boundary
and offers the ring_sample interface of MindlinFreeField, so that the relations of "Soil-tunnel interaction" (tunnel_excavation.ring)
apply without modification.

Finite beam. The model tunnels have free ends, so the n = 1 order uses a Pasternak beam of finite length
(Eqs. 29-31, force and displacement input) discretized with Hermite cubic elements: Euler-Bernoulli bending stiffness, consistent Winkler matrix
for k_D and the shear-layer matrix for G_p. The natural end conditions include the shear-layer edge term.
  force input        (EI)_L w'''' - G_p w'' + k_D w = q_l                    F = q_l - k_D w + G_p w''
  displacement input (EI)_L w'''' - G_p w'' + k_D w = k_D w_ff - G_p w_ff''   F = k_D (w_ff - w) + G_p (w'' - w_ff'')
F is the net upward soil force per unit length; Eq. (22) turns it into the n = 1 pressure.
Units: kN, m, kPa. Heave w is positive upward.
"""
import json

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from .beam import subgrade_kD, shear_layer_Gp


class SampledFreeField(object):
    """Free field given by samples on the tunnel boundary (finite element analysis of a model box).

    ring: {x0 (str): dict(syy, szz, tyz, ux, uy, uz)} at the boundary angles theta_deg, in the convention of the analytical
    solution (z positive downward, stresses tension positive). axis: dict(x, up, lateral, q_l) along the tunnel (x >= 0).
    The samples belong to one tunnel position (e, z0, R); ring_sample checks that they are requested for it."""

    def __init__(self, E, nu, theta_deg, ring, e, z0, R, axis=None, displacement_scale=1.0):
        self.E, self.nu = float(E), float(nu)
        self.G = self.E/(2*(1 + self.nu))
        self.lam = 2*self.G*self.nu/(1 - 2*self.nu)
        self.theta = np.radians(np.asarray(theta_deg, float))
        self.ring = {float(k): {q: np.asarray(v, float) for q, v in s.items()} for k, s in ring.items()}
        self.e, self.z0, self.R = float(e), float(z0), float(R)
        self.axis = None if axis is None else {k: np.asarray(v, float) for k, v in axis.items()}
        self.displacement_scale = displacement_scale

    @classmethod
    def from_json(cls, path):
        """Samples written by fe/box/box_free_field.py."""
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return cls(d["Es"], d["nu"], d["theta_deg"], d["ring"], d["e"], d["z0"], d["R"], d.get("axis"))

    def with_modulus(self, E):
        """The same box with soil modulus E. With prescribed loads and fixed boundaries the stresses of a homogeneous
        elastic body do not depend on E (same nu), and the displacements scale with 1/E."""
        scale = self.displacement_scale*self.E/E
        out = SampledFreeField(E, self.nu, np.degrees(self.theta), {}, self.e, self.z0, self.R, None, scale)
        out.ring = self.ring
        if self.axis is not None:
            out.axis = dict(self.axis, up=self.axis["up"]*self.E/E, lateral=self.axis["lateral"]*self.E/E)
        return out

    @property
    def stations(self):
        return sorted(self.ring)

    def ring_sample(self, theta, x0, e, z0, R):
        """Stresses and displacements on the boundary at station x0 (same interface as MindlinFreeField.ring_sample)."""
        if not (np.allclose(theta, self.theta) and abs(e - self.e) < 1e-9 and abs(z0 - self.z0) < 1e-9
                and abs(R - self.R) < 1e-9):
            raise ValueError("the samples belong to another boundary")
        key = min(self.ring, key=lambda k: abs(k - x0))
        if abs(key - x0) > 1e-9:
            raise ValueError(f"no samples at x0 = {x0}")
        s = self.ring[key]
        k = self.displacement_scale
        return dict(syy=s["syy"], szz=s["szz"], tyz=s["tyz"]), (k*s["ux"], k*s["uy"], k*s["uz"])


def symmetric_spline(xs, v, x):
    """Cubic spline through samples on x >= 0, mirrored to x < 0 (even function), evaluated at x."""
    xs = np.asarray(xs, float)
    v = np.asarray(v, float)
    return CubicSpline(np.r_[-xs[:0:-1], xs], np.r_[v[:0:-1], v])(x)


def hermite_second_derivative(x, sol):
    """Second derivative of the Hermite cubic solution (w, w' at the nodes); element values averaged at inner nodes."""
    w, rot, h = sol[::2], sol[1::2], np.diff(x)
    left = (-6*w[:-1] - 4*h*rot[:-1] + 6*w[1:] - 2*h*rot[1:])/h**2
    right = (6*w[:-1] + 2*h*rot[:-1] - 6*w[1:] + 4*h*rot[1:])/h**2
    return np.r_[left[0], (right[:-1] + left[1:])/2, right[-1]]


def pasternak_beam_fe(x, w_ff, q_l, EI_L, k_D, G_p, mode, fix=(), max_residual=1e-7):
    """Finite Pasternak beam on the nodes x (Hermite cubic elements).

    mode "force": loaded by q_l (kN/m, upward positive); mode "displacement": driven by the free-field heave w_ff (m).
    fix: ("rot", i) zero slope at node i (symmetry plane), ("follow", i) w and w' follow the drive at node i,
    ("value", i) w follows the drive at node i. Free ends otherwise. The solution is refined iteratively and rejected
    if the relative residual exceeds max_residual (very stiff beams on a fine grid reach only about 1e-7 in double
    precision).
    Returns the heave w, the rotation, w'', the net upward soil force F and the bending moment -(EI)_L w''."""
    x = np.asarray(x, float)
    w_ff = np.asarray(w_ff, float)
    q_l = np.asarray(q_l, float)
    n_dof = 2*len(x)
    drive = w_ff if mode == "displacement" else q_l/k_D
    slope = np.gradient(drive, x)
    rows, cols, vals = [], [], []
    f = np.zeros(n_dof)
    for j, h in enumerate(np.diff(x)):
        kb = EI_L/h**3*np.array([[12, 6*h, -12, 6*h], [6*h, 4*h*h, -6*h, 2*h*h], [-12, -6*h, 12, -6*h],
                                 [6*h, 2*h*h, -6*h, 4*h*h]])
        kw = k_D*h/420*np.array([[156, 22*h, 54, -13*h], [22*h, 4*h*h, 13*h, -3*h*h], [54, 13*h, 156, -22*h],
                                 [-13*h, -3*h*h, -22*h, 4*h*h]])
        kg = G_p/(30*h)*np.array([[36, 3*h, -36, 3*h], [3*h, 4*h*h, -3*h, -h*h], [-36, -3*h, 36, -3*h],
                                  [3*h, -h*h, -3*h, 4*h*h]])
        ix = np.arange(2*j, 2*j + 4)
        ue = np.array([drive[j], slope[j], drive[j + 1], slope[j + 1]])
        rows.append(np.repeat(ix, 4))
        cols.append(np.tile(ix, 4))
        vals.append((kb + kw + kg).ravel())
        f[ix] += (kw + (kg if mode == "displacement" else 0))@ue
    K = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_dof, n_dof)).tocsr()
    prescribed = {}
    for kind, i in fix:
        i = i % len(x)
        if kind == "rot":
            prescribed[2*i + 1] = 0.0
        elif kind == "follow":
            prescribed.update({2*i: drive[i], 2*i + 1: slope[i]})
        elif kind == "value":
            prescribed[2*i] = drive[i]
    free = np.ones(n_dof, bool)
    sol = np.zeros(n_dof)
    for d, v in prescribed.items():
        free[d] = False
        sol[d] = v
    rhs = f - K@sol
    K_free = K[free][:, free]
    sol[free] = spsolve(K_free, rhs[free])
    scale = max(np.linalg.norm(rhs[free]), np.linalg.norm(f[free]), 1e-30)
    residual = np.linalg.norm((K@sol - f)[free])/scale
    for _ in range(5):              # iterative refinement for stiff beams (residuals in extended precision)
        if residual <= max_residual or not np.all(np.isfinite(sol)):
            break
        r_ext = K.astype(np.longdouble)@np.asarray(sol, np.longdouble) - np.asarray(f, np.longdouble)
        sol[free] += spsolve(K_free, -np.asarray(r_ext[free], float))
        residual = float(np.linalg.norm((K.astype(np.longdouble)@np.asarray(sol, np.longdouble)
                                         - np.asarray(f, np.longdouble))[free])/scale)
    if not np.all(np.isfinite(sol)) or residual > max_residual:
        raise RuntimeError(f"beam solution residual {residual:.2e}")
    w = sol[::2]
    wpp = hermite_second_derivative(x, sol)
    if mode == "force":
        F = q_l - k_D*w + G_p*wpp
    else:
        F = k_D*(w_ff - w) + G_p*(wpp - CubicSpline(x, w_ff).derivative(2)(x))
    return dict(x=x, w=w, rotation=sol[1::2], wpp=wpp, F=F, M=-EI_L*wpp, residual=float(residual))


def first_order_forces(x, up, lateral, q_l, D, nu, Es, EI_L, mode="force", fix=(), max_residual=1e-7):
    """Net soil forces on a finite tunnel per unit length, upward (F_up) and lateral (F_y), from the Pasternak beam with
    the constants of the Pasternak beam: k_D = subgrade_kD (c = 1.3) and G_p = shear_layer_Gp (h_s = 2.5 D).

    up, lateral: free-field displacements (m, upward and +y) at the tunnel axis at the nodes x; q_l: D sigma_z at the axis
    (kN/m, relief positive). Force input loads only the vertical beam (no lateral line load), so F_y = 0 there."""
    k_D = subgrade_kD(Es, nu, D, EI_L)
    G_p = shear_layer_Gp(Es, nu, D)
    vertical = pasternak_beam_fe(x, up, q_l, EI_L, k_D, G_p, mode, fix, max_residual)
    horizontal = pasternak_beam_fe(x, lateral, np.zeros_like(np.asarray(q_l, float)), EI_L, k_D, G_p, mode, fix,
                                    max_residual)
    return dict(x=np.asarray(x, float), w=vertical["w"], v=horizontal["w"], F_up=vertical["F"], F_y=horizontal["F"],
                M_long=vertical["M"], k_D=k_D, G_p=G_p, residual=max(vertical["residual"], horizontal["residual"]))


def axis_force_input(ff, c, Es, x0, x1, h=0.25, fix=(), max_residual=1e-7):
    """first_order_forces with force input for a tunnel of finite length [x0, x1] in an analytical free field ff
    (model tunnels of Zheng et al. 2010 and Cheng et al. 2021): q_l = D sigma_z at the axis (relief positive), sampled
    at 1-m spacing and interpolated linearly onto nodes at spacing h. c: dict with D, nu, e, z0, EI_L.
    fix: ("rot", "start") etc., as in pasternak_beam_fe with "start" and "end" for the first and last node."""
    x = np.arange(x0, x1 + 1e-9, h)
    xs = np.linspace(x0, x1, max(int((x1 - x0)/1.0) + 1, 20))
    st = ff.stress(xs, np.full_like(xs, c["e"]), np.full_like(xs, c["z0"]))
    q_l = np.interp(x, xs, st["szz"]*c["D"])
    zero = np.zeros_like(x)
    nodes = [(kind, 0 if end == "start" else len(x) - 1) for kind, end in fix]
    return first_order_forces(x, zero, zero, q_l, c["D"], c["nu"], Es, c["EI_L"], "force", nodes, max_residual)


def axis_input(ff, c, Es, x0, x1, rule, z_b, h=0.25, fix=(), max_residual=1e-7):
    """Forces of order n = 1 of a finite tunnel [x0, x1] in an analytical free field. rule "force": axis_force_input.
    Otherwise displacement input with w_ff of Eq. (31) to the level z_b (None: half-space); no lateral drive."""
    if rule == "force":
        return axis_force_input(ff, c, Es, x0, x1, h, fix, max_residual)
    from .free_field import axis_free_field_heave
    x = np.arange(x0, x1 + 1e-9, h)
    xs = np.linspace(x0, x1, max(int((x1 - x0)/1.0) + 1, 20))
    up = CubicSpline(xs, axis_free_field_heave(ff, xs, c["e"], c["z0"], z_b))(x)
    zero = np.zeros_like(x)
    nodes = [(kind, 0 if end == "start" else len(x) - 1) for kind, end in fix]
    return first_order_forces(x, up, zero, zero, c["D"], c["nu"], Es, c["EI_L"], "displacement", nodes, max_residual)


def axis_forces(field, D, nu, EI_L, mode="force", h=0.25, max_residual=1e-7):
    """first_order_forces for a model box: the axis samples of the free field (x >= 0) are interpolated by an even cubic
    spline onto nodes at spacing h over the whole tunnel [-Lt, Lt] (free ends)."""
    xs = field.axis["x"]
    Lt = float(xs[-1])
    x = np.linspace(-Lt, Lt, int(np.ceil(2*Lt/h)) + 1)
    up = symmetric_spline(xs, field.axis["up"], x)
    lateral = symmetric_spline(xs, field.axis["lateral"], x)
    q_l = symmetric_spline(xs, field.axis["q_l"], x)
    return first_order_forces(x, up, lateral, q_l, D, nu, field.E, EI_L, mode, max_residual=max_residual)


def harmonics(theta, dp, nmax=2):
    """a_n = (2 - delta_n0) mean(dp cos n theta) and b_n of a distribution sampled uniformly over the full circle."""
    a = [float(np.mean(dp))] + [float(2*np.mean(dp*np.cos(n*theta))) for n in range(1, nmax + 1)]
    b = [0.0] + [float(2*np.mean(dp*np.sin(n*theta))) for n in range(1, nmax + 1)]
    return a, b
