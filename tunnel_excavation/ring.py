"""Soil-lining interaction of the ring, one Fourier order at a time ("Free field of the excavation" to "Internal forces and displacement", Eqs. 7-28).

Conventions ("Geometry and assumptions"): theta from the crown toward +y; n = (sin theta, -cos theta) is the outward normal and
e_theta = (cos theta, sin theta). The boundary normal stress p is positive outward (tension), the shear stress tau acts
along e_theta. The returned change in earth pressure dp = -p is positive in compression. M is positive for outer-fiber
tension, N positive in compression. Units: kN, m, kPa.

Interface conditions:
  psi = k_i R / G = 0 is full slip (Eqs. 14-16), psi -> infinity is no slip (Eqs. 17-19), finite psi follows Eq. (21).
"""
import numpy as np


# Free-field quantities on the boundary
def boundary_tractions(theta, syy, szz, tyz):
    """Normal stress p (outward positive) and shear stress tau (along e_theta) on the boundary, Eq. (7)."""
    ny, nz = np.sin(theta), -np.cos(theta)
    Ty = syy*ny + tyz*nz
    Tz = tyz*ny + szz*nz
    p = Ty*ny + Tz*nz
    tau = Ty*np.cos(theta) + Tz*np.sin(theta)
    return p, tau


def polar_displacements(theta, uy, uz):
    """Radial and tangential displacements u_r, u_theta of the boundary, Eq. (7)."""
    ur = uy*np.sin(theta) - uz*np.cos(theta)
    ut = uy*np.cos(theta) + uz*np.sin(theta)
    return ur, ut


def fourier_coefficients(theta, f, nmax):
    """Uniform full-circle samples -> f = a_0 + sum(a_n cos n theta + b_n sin n theta), Eq. (8)."""
    a = np.zeros(nmax + 1)
    b = np.zeros(nmax + 1)
    a[0] = np.mean(f)
    for n in range(1, nmax + 1):
        a[n] = 2*np.mean(f*np.cos(n*theta))
        b[n] = 2*np.mean(f*np.sin(n*theta))
    return a, b


def sample_boundary(ff, theta, x0, e, z0, R):
    """Free-field p, tau, u_r, u_theta on the tunnel boundary at station x0."""
    st, (ux, uy, uz) = ff.ring_sample(theta, x0, e, z0, R)
    p, tau = boundary_tractions(theta, st["syy"], st["szz"], st["tyz"])
    ur, ut = polar_displacements(theta, uy, uz)
    return p, tau, ur, ut, st


# Soil stiffness of order n (Eq. 10, Appendix B)
def modal_coefficients(n, nu):
    """A_n and B_n of Eq. (10)."""
    return 2*n + 1 - (2*n + 2)*nu, n + 2 - (2*n + 2)*nu


def soil_stiffness(n, nu, G, R, interface="full_slip"):
    """k_n^fs (Eq. 14) or k_n^ns (Eq. 17)."""
    A, B = modal_coefficients(n, nu)
    D = 3 - 4*nu
    if interface == "full_slip":
        return 4*G*(n**2 - 1)/(R*((n + 1)*D + n - 1))
    if interface == "no_slip":
        return (2*G/(R*D*n**2))*(A*(n**2 + 1) - 2*B*n)
    raise ValueError(interface)


def rigid_ring_factor(nu, interface="full_slip"):
    """Q_infinity: moment ratio for a rigid lining under a uniform free-field stress (n = 2)."""
    if interface == "full_slip":
        return 8*(1 - nu)/(5 - 6*nu)
    if interface == "no_slip":
        return 4*(1 - nu)/(3 - 4*nu)
    raise ValueError(interface)


def ring_stiffness(n, EI_ring, R):
    """K_n of Eq. (12) for an inextensible ring."""
    return EI_ring*(n*n - 1)**2/R**4


# Orders n >= 2, limiting interfaces
def solve_orders_limit(theta, p_ff, t_ff, ur_ff, ut_ff, R, EI_ring, nu, G, nmax=8, model="consistent",
                       interface="full_slip", k_r=None, k_t=0.0):
    """Orders n >= 2 for full slip or no slip (Eqs. 14-19), or for a ring on fixed springs (model = "bedded").

    model = "consistent": this solution (free-field stresses and displacements)
    model = "bedded"    : bedded ring model, (K_n + k_r + k_t/n^2) U = P - T/n, no free-field displacement.
    Returns the moment, axial and shear forces, radial displacement and the total boundary stresses (outward +)."""
    ap, bp = fourier_coefficients(theta, p_ff, nmax)
    ct, dt = fourier_coefficients(theta, t_ff, nmax)
    au, bu = fourier_coefficients(theta, ur_ff, nmax)
    av, bv = fourier_coefficients(theta, ut_ff, nmax)

    M = np.zeros_like(theta)
    Q = np.zeros_like(theta)
    ur = np.zeros_like(theta)
    N = np.full_like(theta, -ap[0]*R)
    p_tot = np.full_like(theta, ap[0])
    t_tot = np.zeros_like(theta)
    modal = {}
    for n in range(2, nmax + 1):
        Kn = ring_stiffness(n, EI_ring, R)
        A, B = modal_coefficients(n, nu)
        k_fs = soil_stiffness(n, nu, G, R, "full_slip")
        k_ns = soil_stiffness(n, nu, G, R, "no_slip")
        c0 = 2*G/(R*(3 - 4*nu))
        out = {}
        # radial cos / tangential sin pair, and radial sin / tangential -cos pair ("Free field of the excavation")
        for fam, (P, T, Uff, Vff) in (("c", (ap[n], dt[n], au[n], bv[n])),
                                       ("s", (bp[n], -ct[n], bu[n], -av[n]))):
            if model == "bedded":
                load = P - T/n
                U = load/(Kn + k_r + k_t/n**2)
                P_tot = P - k_r*U
                T_tot = T - k_t*(-U/n)
                k_eff = k_r + k_t/n**2
            elif interface == "full_slip":                                       # Eqs. (15), (16)
                U = (P + k_fs*Uff - (B/A)*T)/(Kn + k_fs)
                P_tot = P - k_fs*(U - Uff) - (B/A)*T
                T_tot = 0.0
                k_eff = k_fs
            elif interface == "no_slip":                                         # Eqs. (17)-(19)
                Lam = -c0*((A - B/n)*Uff + (B - A/n)*Vff)
                U = ((P - T/n) - Lam)/(Kn + k_ns)
                P_tot = P - c0*(A*(U - Uff) + B*(-U/n - Vff))
                T_tot = T - c0*(B*(U - Uff) + A*(-U/n - Vff))
                k_eff = k_ns
            else:
                raise ValueError(interface)
            out[fam] = dict(U=U, P_tot=P_tot, T_tot=T_tot, load=P - T/n, k_eff=k_eff)
        Uc, Us = out["c"]["U"], out["s"]["U"]
        cn, sn = np.cos(n*theta), np.sin(n*theta)
        M = M + R*R*Kn/(n*n - 1)*(Uc*cn + Us*sn)                                 # Eq. (24)
        Q = Q + R*n*Kn/(n*n - 1)*(Us*cn - Uc*sn)                                 # Eq. (25)
        ur = ur + Uc*cn + Us*sn
        N = N + R/(n*n - 1)*((out["c"]["P_tot"] - n*out["c"]["T_tot"])*cn       # Eq. (26)
                             + (out["s"]["P_tot"] - n*out["s"]["T_tot"])*sn)
        p_tot = p_tot + out["c"]["P_tot"]*cn + out["s"]["P_tot"]*sn
        t_tot = t_tot + out["c"]["T_tot"]*sn - out["s"]["T_tot"]*cn
        modal[n] = dict(Uc=Uc, Us=Us, Kn=Kn, k_fs=k_fs, k_ns=k_ns, k_eff=out["c"]["k_eff"],
                        load_c=out["c"]["load"], load_s=out["s"]["load"],
                        P_tot_c=out["c"]["P_tot"], P_tot_s=out["s"]["P_tot"],
                        T_tot_c=out["c"]["T_tot"], T_tot_s=out["s"]["T_tot"])
    Uc, Us = modal[2]["Uc"], modal[2]["Us"]
    return dict(M=M, N=N, Q=Q, u_r=ur, modal=modal, theta=theta, p_tot=p_tot, t_tot=t_tot,
                Uc=Uc, Us=Us, delta2=float(np.hypot(Uc, Us)), Mmax=float(np.max(np.abs(M))),
                harm=dict(ap=ap, bp=bp, ct=ct, dt=dt, au=au, bu=bu, av=av, bv=bv))


# Orders n >= 2, finite interface stiffness
def solve_orders(theta, p_ff, t_ff, ur_ff, ut_ff, R, EI_ring, nu, G, psi, nmax=12):
    """Orders n >= 2 with the interface stiffness psi = k_i R / G, Eqs. (13), (20), (21).

    psi = 0 reproduces full slip; a large psi (1e8) reproduces no slip. Returns the n >= 2 part of the total normal
    stress (outward +), the moment, and the radial and tangential lining displacements."""
    ki = psi*G/R
    ap, bp = fourier_coefficients(theta, p_ff, nmax)
    ct, dt = fourier_coefficients(theta, t_ff, nmax)
    au, bu = fourier_coefficients(theta, ur_ff, nmax)
    av, bv = fourier_coefficients(theta, ut_ff, nmax)
    c0 = 2*G/(R*(3 - 4*nu))
    p_n2 = np.zeros_like(theta)
    t_n2 = np.zeros_like(theta)
    M = np.zeros_like(theta)
    ur = np.zeros_like(theta)
    ut = np.zeros_like(theta)
    modal = {}
    for n in range(2, nmax + 1):
        Kn = ring_stiffness(n, EI_ring, R)
        A, B = modal_coefficients(n, nu)
        res = {}
        for fam, (P, T, Uff, Vff) in (("c", (ap[n], dt[n], au[n], bv[n])), ("s", (bp[n], -ct[n], bu[n], -av[n]))):
            K = np.array([[Kn + c0*A - c0*B/n, c0*B - c0*A/n], [c0*B + ki/n, c0*A + ki]])
            rhs = np.array([P - T/n + c0*A*Uff - c0*B*Uff/n, T + c0*B*Uff - ki*Vff])
            U, dVs = np.linalg.solve(K, rhs)
            P_tot = P - c0*(A*(U - Uff) + B*dVs)
            T_tot = T - c0*(B*(U - Uff) + A*dVs)
            res[fam] = (U, P_tot, T_tot)
        cn, sn = np.cos(n*theta), np.sin(n*theta)
        p_n2 += res["c"][1]*cn + res["s"][1]*sn
        t_n2 += res["c"][2]*sn - res["s"][2]*cn
        M += R*R*Kn/(n*n - 1)*(res["c"][0]*cn + res["s"][0]*sn)
        ur += res["c"][0]*cn + res["s"][0]*sn
        ut += (-res["c"][0]*sn + res["s"][0]*cn)/n                              # inextensible ring, Eq. (27)
        modal[n] = dict(Uc=res["c"][0], Us=res["s"][0], P_tot_c=res["c"][1], P_tot_s=res["s"][1],
                        T_tot_c=res["c"][2], T_tot_s=res["s"][2])
    return dict(p_n2=p_n2, t_n2=t_n2, M=M, u_r=ur, u_t=ut, modal=modal,
                delta2=float(np.hypot(modal[2]["Uc"], modal[2]["Us"])), Mmax=float(np.abs(M).max()))


# Order n = 0 (Eq. 11)
def uniform_mode(P0, U0, Ec, t, G, R):
    """Uniform radial displacement u_0 and change in earth pressure dp_0 = -K_0 u_0 (compression +), Eq. (11)."""
    k0 = 2*G/R
    K0 = Ec*t/R**2
    u0 = (P0 + k0*U0)/(K0 + k0)
    return u0, -K0*u0


# Response at one station
def ring_response(ff, c, theta, x0, Ec, t, EI_ring, psi=0.0, nmax=12):
    """Radial and tangential displacement of the lining relative to the tunnel axis (n = 0 and n >= 2; the rigid n = 1
    translation is excluded), bending moment and convergence, Eqs. (11), (24), (27), (28).

    c: dict with D, e, z0, nu. psi: interface stiffness (0 full slip, 1e8 no slip)."""
    R = c["D"]/2
    G = ff.G
    nu = c["nu"]
    p, tau, urf, utf, _ = sample_boundary(ff, theta, x0, c["e"], c["z0"], R)
    K0 = Ec*t/R**2
    r = solve_orders(theta, p, tau, urf, utf, R, EI_ring, nu, G, psi, nmax)
    k0 = 2*G/R
    u0 = (np.mean(p) + k0*np.mean(urf))/(K0 + k0)
    ur = r["u_r"] + u0

    def at(deg):
        return float(np.interp(np.radians(deg), theta, ur, period=2*np.pi))
    return dict(u_r=ur, u_t=r["u_t"], M=r["M"], u0=u0, dDv=at(0) + at(180), dDh=at(90) + at(270))


def first_order_pressure(theta, F_up, F_y, R):
    """Equivalent radial pressure of the n = 1 order from the net soil forces per unit length, Eq. (22)."""
    return -(F_up*np.cos(theta) + F_y*np.sin(theta))/(np.pi*R)


def earth_pressure(ff, c, theta, x0, Ec, t, EI_ring, psi=0.0, n1=None, nmax=12):
    """Change in earth pressure dp(theta) (compression +) at station x0, Eq. (23), with its parts.

    n1: None, or a dict with arrays x, F_up, F_y (net upward and lateral soil force per unit length from the
    longitudinal beam); its value at x0 gives the n = 1 order of Eq. (22)."""
    R = c["D"]/2
    G = ff.G
    nu = c["nu"]
    p, tau, urf, utf, _ = sample_boundary(ff, theta, x0, c["e"], c["z0"], R)
    r = solve_orders(theta, p, tau, urf, utf, R, EI_ring, nu, G, psi, nmax)
    _, dp0 = uniform_mode(np.mean(p), np.mean(urf), Ec, t, G, R)
    dp1 = np.zeros_like(theta)
    F_up = F_y = 0.0
    if n1 is not None:
        F_up = float(np.interp(x0, n1["x"], n1["F_up"]))
        F_y = float(np.interp(x0, n1["x"], n1["F_y"]))
        dp1 = first_order_pressure(theta, F_up, F_y, R)
    return dict(dp=dp0 + dp1 - r["p_n2"], dp0=dp0, dp1=dp1, dp2=-r["p_n2"], tau=r["t_n2"],
                F_up=F_up, F_y=F_y, M=r["M"], Mmax=r["Mmax"], delta2=r["delta2"], dp_ff=-p, tau_ff=tau, modal=r["modal"])


def earth_pressure_limit(ff, c, theta, x0, Ec, t, EI_ring, interface="full_slip", n1=None, nmax=12):
    """As earth_pressure, with the closed-form limiting interfaces (Eqs. 15-19) for the orders n >= 2."""
    R = c["D"]/2
    G = ff.G
    nu = c["nu"]
    p, tau, urf, utf, st = sample_boundary(ff, theta, x0, c["e"], c["z0"], R)
    r = solve_orders_limit(theta, p, tau, urf, utf, R, EI_ring, nu, G, nmax=nmax, model="consistent", interface=interface)
    hm = r["harm"]
    _, dp0 = uniform_mode(hm["ap"][0], hm["au"][0], Ec, t, G, R)
    dp2 = -(r["p_tot"] - hm["ap"][0])
    dp1 = np.zeros_like(theta)
    F_up = F_y = 0.0
    if n1 is not None:
        F_up = float(np.interp(x0, n1["x"], n1["F_up"]))
        F_y = float(np.interp(x0, n1["x"], n1["F_y"]))
        dp1 = first_order_pressure(theta, F_up, F_y, R)
    N = r["N"] + hm["ap"][0]*R + R*dp0              # uniform part N0 = R dp0 (Eq. 11) instead of the free-field -R P0
    return dict(theta=theta, dp=dp0 + dp1 + dp2, dp0=dp0*np.ones_like(theta), dp1=dp1, dp2=dp2, dp_ff=-p,
                F_up=F_up, F_y=F_y, M=r["M"], N=N, Q=r["Q"], modal=r["modal"], harm=hm, a0_ff=-hm["ap"][0])
