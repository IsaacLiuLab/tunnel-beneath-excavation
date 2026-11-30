"""Free field of the excavation: Mindlin's solution integrated over the excavation base (Eqs. 2-7).

Conventions ("Geometry and assumptions"): z is positive downward, x follows the tunnel, y is horizontal.
Stress changes are positive in tension, so a positive vertical stress change is a loss of compression.
Displacements are the rebound of the ground; u_z < 0 is heave.
Units: kN, m, kPa.
"""
import numpy as np


def mindlin_point_displacement(x, y, z, c, nu, G):
    """Displacements (u_x, u_y, u_z) at (x, y, z) for a unit downward point force at (0, 0, c), Eqs. (3)-(5)."""
    r2 = x*x + y*y
    r = np.sqrt(r2)
    R1 = np.sqrt(r2 + (z - c)**2)
    R2 = np.sqrt(r2 + (z + c)**2)
    zc, zpc = z - c, z + c
    A = 1.0/(16*np.pi*G*(1 - nu))
    uz = A*((3 - 4*nu)/R1 + (8*(1 - nu)**2 - (3 - 4*nu))/R2
            + zc**2/R1**3 + ((3 - 4*nu)*zpc**2 - 2*c*z)/R2**3
            + 6*c*z*zpc**2/R2**5)
    u_rho = A*(zc/R1**3 + (3 - 4*nu)*zc/R2**3
               - 4*(1 - nu)*(1 - 2*nu)/(R2*(R2 + zpc))
               + 6*c*z*zpc/R2**5)*r
    with np.errstate(invalid="ignore", divide="ignore"):
        cos_a = np.where(r > 0, x/np.maximum(r, 1e-30), 0.0)
        sin_a = np.where(r > 0, y/np.maximum(r, 1e-30), 0.0)
    return u_rho*cos_a, u_rho*sin_a, uz


def mindlin_point_sigma_z(x, y, z, c, nu):
    """Vertical stress for a unit downward point force at depth c (Mindlin 1936)."""
    rho2 = x*x + y*y
    R1 = np.sqrt(rho2 + (z - c)**2)
    R2 = np.sqrt(rho2 + (z + c)**2)
    zc, zpc = z - c, z + c
    return (1.0/(8*np.pi*(1 - nu)))*(
        (1 - 2*nu)*zc/R1**3 - (1 - 2*nu)*zc/R2**3 + 3*zc**3/R1**5
        + (3*(3 - 4*nu)*z*zpc**2 - 3*c*zpc*(5*z - c))/R2**5
        + 30*c*z*zpc**3/R2**7)


class ElasticField(object):
    """Shared part of a displacement field: stresses from central differences of u and Hooke's law,
    and sampling on the tunnel boundary. Subclasses supply u(x, y, z) and the elastic constants."""

    def stress(self, xq, yq, zq):
        """Stress changes (tension positive) from displacement gradients with step h."""
        h = self.h

        def U(a, b, c):
            return np.stack(self.u(a, b, c))
        dux = (U(xq + h, yq, zq) - U(xq - h, yq, zq))/(2*h)
        duy = (U(xq, yq + h, zq) - U(xq, yq - h, zq))/(2*h)
        duz = (U(xq, yq, zq + h) - U(xq, yq, zq - h))/(2*h)
        exx, eyy, ezz = dux[0], duy[1], duz[2]
        exy = 0.5*(dux[1] + duy[0])
        exz = 0.5*(dux[2] + duz[0])
        eyz = 0.5*(duy[2] + duz[1])
        tr = exx + eyy + ezz

        def hooke(e):
            return self.lam*tr + 2*self.G*e
        return dict(sxx=hooke(exx), syy=hooke(eyy), szz=hooke(ezz),
                    txy=2*self.G*exy, txz=2*self.G*exz, tyz=2*self.G*eyz)

    def ring_sample(self, theta, x0, e, z0, R):
        """Stresses and displacements on the tunnel boundary at station x0, Eq. (1)."""
        y = e + R*np.sin(theta)
        z = z0 - R*np.cos(theta)
        x = np.full_like(theta, float(x0))
        s = self.stress(x, y, z)
        ux, uy, uz = self.u(x, y, z)
        return s, (ux, uy, uz)


class MindlinFreeField(ElasticField):
    """Uniform unloading stress q over the excavation base [-L/2, L/2] x [-B/2, B/2] at depth `depth`, Eqs. (2) and (6).

    q > 0 is relief (upward unloading). The base integral uses n_gauss Gauss-Legendre points in each direction.
    Stresses come from central differences of the displacements with step h (m)."""

    def __init__(self, L, B, depth, q, nu, E, n_gauss=40, h=1e-3):
        self.L, self.B, self.d, self.q, self.nu, self.E = L, B, depth, q, nu, E
        self.G = E/(2*(1 + nu))
        self.lam = 2*self.G*nu/(1 - 2*nu)
        self.ng, self.h = n_gauss, h
        g, w = np.polynomial.legendre.leggauss(n_gauss)
        self.X, self.WX = g*L/2.0, w*L/2.0
        self.Y, self.WY = g*B/2.0, w*B/2.0

    def u(self, xq, yq, zq):
        xq = np.atleast_1d(np.asarray(xq, float))
        yq = np.atleast_1d(np.asarray(yq, float))
        zq = np.atleast_1d(np.asarray(zq, float))
        xq, yq, zq = np.broadcast_arrays(xq, yq, zq)
        ux = np.zeros(xq.shape)
        uy = np.zeros_like(ux)
        uz = np.zeros_like(ux)
        for Xi, wxi in zip(self.X, self.WX):
            dx = xq[..., None] - Xi
            dy = yq[..., None] - self.Y
            zz = np.broadcast_to(zq[..., None], dx.shape)
            a, b, c = mindlin_point_displacement(dx, dy, zz, self.d, self.nu, self.G)
            ux = ux + (a*self.WY).sum(-1)*wxi
            uy = uy + (b*self.WY).sum(-1)*wxi
            uz = uz + (c*self.WY).sum(-1)*wxi
        return -self.q*ux, -self.q*uy, -self.q*uz

    def sigma_z(self, xq, yq, zq):
        """Vertical stress change integrated directly from the point-force stress (input of the force-input beam)."""
        xq = np.atleast_1d(np.asarray(xq, float))
        yq = np.atleast_1d(np.asarray(yq, float))
        zq = np.atleast_1d(np.asarray(zq, float))
        xq, yq, zq = np.broadcast_arrays(xq, yq, zq)
        s = np.zeros(xq.shape)
        for Xi, wxi in zip(self.X, self.WX):
            dx = xq[..., None] - Xi
            dy = yq[..., None] - self.Y
            zz = np.broadcast_to(zq[..., None], dx.shape)
            s = s + (mindlin_point_sigma_z(dx, dy, zz, self.d, self.nu)*self.WY).sum(-1)*wxi
        return self.q*s


class CompositeField(ElasticField):
    """Sum of shifted fields: parts = [(field, dx, dy), ...]. Used for the wall-friction loads and for superposition."""

    def __init__(self, parts):
        self.parts = parts
        f0 = parts[0][0]
        self.E, self.nu, self.G, self.lam, self.h = f0.E, f0.nu, f0.G, f0.lam, f0.h

    def u(self, xq, yq, zq):
        total = None
        for ff, dx, dy in self.parts:
            r = np.stack(ff.u(np.asarray(xq) - dx, np.asarray(yq) - dy, zq))
            total = r if total is None else total + r
        return total[0], total[1], total[2]


def wall_friction_field(L, B, He, wall_toe, gamma, K_w, phi_deg, nu, E, strip_width=0.5, slice_height=1.0, n_gauss=16):
    """Downward shear of the retaining wall on the heaving soil inside the excavation, Eq. (32) with beta = 1.

    The limit shear K_w gamma (z - He) tan(delta), delta = 2 phi/3, acts on the inner face of the four walls between
    the current base He and the wall toe. Each 1 m slice is applied as a downward strip load of width strip_width
    along the inner face of each wall (Mindlin point forces). Responses are linear in the load, so a mobilized
    fraction beta multiplies the result."""
    tan_delta = np.tan(np.radians(2*phi_deg/3))
    parts = []
    for zc in np.arange(He + 0.5*slice_height, wall_toe, slice_height):
        q = -K_w*gamma*(zc - He)*tan_delta*slice_height/strip_width      # downward load (relief is positive)
        for dx, dy, Ls, Bs in ((L/2 - strip_width/2, 0.0, strip_width, B), (-(L/2 - strip_width/2), 0.0, strip_width, B),
                               (0.0, B/2 - strip_width/2, L, strip_width), (0.0, -(B/2 - strip_width/2), L, strip_width)):
            parts.append((MindlinFreeField(Ls, Bs, zc, q, nu, E, n_gauss=n_gauss), dx, dy))
    return CompositeField(parts)


def layered_heave(ff, x, y, z0, z_base=None, modulus_ratio=None, dz=0.25, z_max=None):
    """Free-field heave (upward positive) at (x, y, z0) above a stiff stratum, Eq. (31).

    The Mindlin stress increments do not depend on the modulus, so the vertical strain of a layer with modulus
    E(z) is the half-space strain scaled by E0/E(z), E0 = ff.E. The strain is summed from z0 down to z_base.
    z_base None and modulus_ratio None: half-space heave. modulus_ratio(z) returns E(z)/E0."""
    x = np.atleast_1d(np.asarray(x, float))
    if z_base is None and modulus_ratio is None:
        return -ff.u(x, np.full_like(x, y), np.full_like(x, z0))[2]
    zb = z_base if z_base is not None else z_max
    zn = np.arange(z0, zb + 1e-9, dz)
    if zn[-1] < zb - 1e-9:
        zn = np.r_[zn, zb]
    X, Z = np.meshgrid(x, zn, indexing="ij")
    uz = ff.u(X.ravel(), np.full(X.size, y), Z.ravel())[2].reshape(X.shape)
    du = np.diff(uz, axis=1)
    zm = 0.5*(zn[1:] + zn[:-1])
    weight = np.ones_like(zm) if modulus_ratio is None else 1.0/modulus_ratio(zm)
    w = (du*weight).sum(1)
    if z_base is None:                       # half-space tail below z_max (modulus profile not applied there)
        w = w - uz[:, -1]
    return w


# ---------------------------------------------------------------------------------------------------------------------
# Free-field heave of the tunnel axis for the displacement-input beam (Eqs. 29-31) and the lower limit z_b
# ---------------------------------------------------------------------------------------------------------------------
import json as _json
import os as _os

GAMMA_W = 9.81
RULES = ("force", "halfspace", "rigid", "i20", "i10", "ri20", "ri10")
RULE = "ri20"       # rule of the paper for the lower limit z_b


def wff_rule():
    """Rule for the lower limit z_b of Eq. (31); the paper uses "ri20".
    ri20: z_b = reported rigid base or stiff stratum of the source; if none is reported, the depth where the stress relief
    below the excavation at alpha = 1 falls to 20% of the initial effective overburden stress.
    Other rules (for comparison): force: force-input beam; halfspace: z_b = infinity; rigid: rigid base or stiff
    stratum of the source, half-space otherwise; i20 / i10: z_b = min(rigid base, depth where the relief falls to 20% / 10%
    of the initial effective overburden stress); ri10: as ri20 with 10%."""
    return RULE


def ground_below(case_key):
    """Entry of data/cases/ground_below.json (rigid base depth, water table depth, unit weights) for a case key."""
    path = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "data", "cases", "ground_below.json")
    with open(path, encoding="utf-8") as f:
        return _json.load(f)[str(case_key)]


def field_sigma_z(ff, x, y, z):
    """Vertical stress change (relief positive) of a Mindlin field or a composite of shifted Mindlin fields."""
    if isinstance(ff, CompositeField):
        return sum(field_sigma_z(f, np.asarray(x) - dx, np.asarray(y) - dy, z) for f, dx, dy in ff.parts)
    return ff.sigma_z(x, y, z)


def effective_overburden(ground, gamma):
    """Initial effective vertical stress (kPa) as a function of depth. ground: dict with water_table_depth (None: dry)
    and either layers [[bottom_depth, gamma], ...] or the single unit weight gamma."""
    zw = ground.get("water_table_depth")
    layers = ground.get("layers") or [[1e9, ground.get("gamma", gamma)]]

    def sv(z):
        total, top = 0.0, 0.0
        for bottom, g in layers:
            total += g*max(min(z, bottom) - top, 0.0)
            top = bottom
            if z <= bottom:
                break
        if z > top:                                           # below the last listed layer: its unit weight continues
            total += layers[-1][1]*(z - top)
        return total - (GAMMA_W*max(z - zw, 0.0) if zw is not None else 0.0)
    return sv


def influence_depth(ff, e, z0, sv_eff, fraction, x0=0.0, z_max=600.0):
    """Depth z_i >= z0 at which the stress relief at (x0, e, z) equals fraction x the effective overburden stress.
    ff: base unloading field at alpha = 1."""
    from scipy.optimize import brentq

    def f(z):
        return float(np.ravel(field_sigma_z(ff, np.array([x0]), np.array([e]), np.array([z])))[0]) - fraction*sv_eff(z)
    if f(z0) <= 0:
        return float(z0)
    return float(brentq(f, z0, z_max))


def base_depth(ff, e, z0, ground, gamma, rule=None, x0=0.0):
    """Lower limit z_b of Eq. (31) for the rule (None: half-space). ff: base unloading field at alpha = 1."""
    rule = rule or wff_rule()
    rigid = ground.get("rigid_base_depth")
    if rule in ("force", "halfspace"):
        return None
    if rule == "rigid":
        return rigid
    if rule in ("ri20", "ri10") and rigid is not None:       # reported rigid base or stiff stratum; depth of influence otherwise
        return rigid
    zi = influence_depth(ff, e, z0, effective_overburden(ground, gamma), 0.2 if rule in ("i20", "ri20") else 0.1, x0)
    return zi if rigid is None else min(zi, rigid)


def axis_free_field_heave(ff, x, e, z0, z_b, modulus_ratio=None, dz=0.25):
    """w_ff(x) of Eq. (31): heave of the tunnel axis relative to the level z_b (None: half-space, Eq. 6)."""
    x = np.atleast_1d(np.asarray(x, float))
    if z_b is not None and z_b <= z0:
        return np.zeros_like(x)
    if modulus_ratio is not None:
        return layered_heave(ff, x, e, z0, z_base=z_b, modulus_ratio=modulus_ratio, dz=dz)
    w = -ff.u(x, np.full_like(x, e), np.full_like(x, z0))[2]
    if z_b is not None:
        w = w + ff.u(x, np.full_like(x, e), np.full_like(x, float(z_b)))[2]
    return w
