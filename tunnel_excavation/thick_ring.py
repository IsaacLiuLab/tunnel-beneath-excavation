"""Thick elastic lining in an infinite elastic ground (plane strain), (navier_tangential_ratio is used in Appendix B).

The lining is an annulus R - t <= r <= R with modulus E_l and Poisson's ratio nu_l. For each Fourier order n >= 2 the
displacements in the lining and in the soil disturbance are sums of the Navier power-law solutions
u_r = r^p cos(n theta), u_theta = chi(p) r^p sin(n theta), p = n + 1, n - 1, 1 - n, -n - 1 (the soil disturbance uses
only the decaying exponents 1 - n and -n - 1; chi(1 - n) is chi_n of Appendix B and chi(-n - 1) = 1, Appendix B).
Six conditions fix the six amplitudes of one order: a traction-free intrados (2), continuity of the radial stress,
shear stress and radial displacement at r = R (3), and the interface law (1): tangential continuity for no slip, or
tau = k_i (u_theta,soil - u_theta,lining) for a finite interface stiffness k_i (k_i = 0 is full slip). The free field
enters through its values on r = R. Order n = 0 couples a Lame annulus with the soil disturbance C/r.
Stresses are tension positive, as in the rest of the package. Units: kN, m, kPa.
"""
import numpy as np
from .ring import boundary_tractions, polar_displacements, fourier_coefficients


def navier_tangential_ratio(n, nu, p):
    """Ratio chi of the tangential to the radial amplitude of the power-law solution r^p of order n."""
    if p == n + 1:
        if abs(n + 4*nu - 2) < 1e-12:
            # n = 2 with nu = 0: the mode r^3 is purely tangential and cannot be scaled by its radial amplitude
            raise ValueError("thick ring: n = 2 needs a lining Poisson's ratio > 0")
        return -(n - 4*nu + 4)/(n + 4*nu - 2)
    if p == n - 1:
        return -1.0
    if p == 1 - n:
        return (n + 4*nu - 4)/(n - 4*nu + 2)
    if p == -n - 1:
        return 1.0
    raise ValueError(p)


def power_law_mode(n, nu, G, p, r):
    """Amplitudes (u_r [cos], u_theta [sin], s_rr [cos], s_rtheta [sin], s_thetatheta [cos]) of the mode r^p at radius r."""
    b = navier_tangential_ratio(n, nu, p)
    lam = 2*G*nu/(1 - 2*nu)
    e_rr = p*r**(p - 1)
    e_tt = (1 + n*b)*r**(p - 1)
    e_rt = 0.5*(b*(p - 1) - n)*r**(p - 1)
    return np.array([r**p, b*r**p, lam*(e_rr + e_tt) + 2*G*e_rr, 2*G*e_rt, lam*(e_rr + e_tt) + 2*G*e_tt])


def thick_ring_order(n, R, t, E_l, nu_l, G_s, nu_s, ff_values, k_i):
    """One order n >= 2 of the thick lining driven by the free-field values ff_values = (U_r, U_theta, P, T) at r = R.

    k_i: interface shear stiffness (kPa/m); 0 is full slip, np.inf is no slip.
    Returns the total normal and shear stress at r = R (P_tot, T_tot), the bending moment about the mid-surface
    (outer-fiber tension positive) and the radial displacement of the extrados."""
    r_i = R - t
    G_l = E_l/(2*(1 + nu_l))
    p_lining = [n + 1, n - 1, 1 - n, -n - 1]
    p_soil = [1 - n, -n - 1]
    F = np.asarray(ff_values, float)
    inner = [power_law_mode(n, nu_l, G_l, p, r_i) for p in p_lining]
    outer = [power_law_mode(n, nu_l, G_l, p, R) for p in p_lining]
    soil = [power_law_mode(n, nu_s, G_s, p, R) for p in p_soil]
    A = np.zeros((6, 6))
    b = np.zeros(6)
    for j in range(4):
        A[0, j], A[1, j] = inner[j][2], inner[j][3]                      # traction-free intrados
        A[2, j], A[3, j], A[4, j] = outer[j][2], outer[j][3], outer[j][0]  # continuity at r = R
    for k in range(2):
        A[2, 4 + k], A[3, 4 + k], A[4, 4 + k] = -soil[k][2], -soil[k][3], -soil[k][0]
    b[2], b[3], b[4] = F[2], F[3], F[0]
    if np.isinf(k_i):                                                    # no slip: tangential continuity
        for j in range(4):
            A[5, j] = outer[j][1]
        for k in range(2):
            A[5, 4 + k] = -soil[k][1]
        b[5] = F[1]
    else:                                                                # shear = k_i (u_theta soil - u_theta lining)
        for k in range(2):
            A[5, 4 + k] = soil[k][3] - k_i*soil[k][1]
        for j in range(4):
            A[5, j] = k_i*outer[j][1]
        b[5] = -(F[3] - k_i*F[1])
    amp = np.linalg.solve(A, b)
    P_tot = F[2] + sum(amp[4 + k]*soil[k][2] for k in range(2))
    T_tot = F[3] + sum(amp[4 + k]*soil[k][3] for k in range(2))
    r = np.linspace(r_i, R, 401)
    r_mid = 0.5*(r_i + R)
    s_tt = sum(amp[j]*power_law_mode(n, nu_l, G_l, p_lining[j], r)[4] for j in range(4))
    M = float(np.trapezoid(s_tt*(r - r_mid), r))
    U = float(sum(amp[j]*outer[j][0] for j in range(4)))
    return P_tot, T_tot, M, U


def thick_ring_uniform(R, t, E_l, nu_l, G_s, P0, U0):
    """Order n = 0: Lame annulus (u = a r + b/r) and soil disturbance C/r driven by the free-field P0, U0 at r = R.
    Returns the extrados displacement and the total normal stress at r = R."""
    r_i = R - t
    G_l = E_l/(2*(1 + nu_l))
    lam_l = 2*G_l*nu_l/(1 - 2*nu_l)
    A = np.array([[2*(lam_l + G_l), -2*G_l/r_i**2, 0.0],
                  [2*(lam_l + G_l), -2*G_l/R**2, 2*G_s/R**2],
                  [R, 1/R, -1/R]])
    a, b, C = np.linalg.solve(A, np.array([0.0, P0, U0]))
    return a*R + b/R, P0 - 2*G_s*C/R**2


def thick_ring_response(ff, c, theta, x0, E_l, nu_l, t, psi, nmax=8):
    """Change in earth pressure (compression +), moment and radial displacement of a thick lining at station x0,
    driven by the free-field harmonics sampled on r = R. psi = k_i R / G (0 full slip, >= 1e6 no slip).
    The n = 1 order is not included (it follows from the longitudinal beam)."""
    R = c["D"]/2
    G_s = ff.G
    nu_s = c["nu"]
    k_i = np.inf if psi >= 1e6 else psi*G_s/R
    st, (ux, uy, uz) = ff.ring_sample(theta, x0, c["e"], c["z0"], R)
    p, tau = boundary_tractions(theta, st["syy"], st["szz"], st["tyz"])
    ur_ff, ut_ff = polar_displacements(theta, uy, uz)
    ap, bp = fourier_coefficients(theta, p, nmax)
    ct, dt = fourier_coefficients(theta, tau, nmax)
    au, bu = fourier_coefficients(theta, ur_ff, nmax)
    av, bv = fourier_coefficients(theta, ut_ff, nmax)
    U0, P0_tot = thick_ring_uniform(R, t, E_l, nu_l, G_s, ap[0], au[0])
    dp = np.full_like(theta, -P0_tot)
    M = np.zeros_like(theta)
    ur = np.full_like(theta, U0)
    for n in range(2, nmax + 1):
        Pc, Tc, Mc, Uc = thick_ring_order(n, R, t, E_l, nu_l, G_s, nu_s, (au[n], bv[n], ap[n], dt[n]), k_i)
        Ps, Ts, Ms, Us = thick_ring_order(n, R, t, E_l, nu_l, G_s, nu_s, (bu[n], -av[n], bp[n], -ct[n]), k_i)
        cn, sn = np.cos(n*theta), np.sin(n*theta)
        dp = dp - (Pc*cn + Ps*sn)
        M = M + Mc*cn + Ms*sn
        ur = ur + Uc*cn + Us*sn
    return dict(dp=dp, M=M, u_r=ur, dp0=-P0_tot, Mmax=float(np.abs(M).max()))
