"""Bedded ring model used for comparison ("Bedded ring model and load amplification factor", Eq. 33).

The free-field normal and shear stresses act on a ring supported by radial springs k_r (and optionally tangential
springs k_t) on fixed ground. The free-field displacement is not part of the loading.
"""
import numpy as np
from .ring import sample_boundary, solve_orders_limit


def vesic_radial_spring(Es, nu, D, Ec, I):
    """Radial spring stiffness k_r of Eq. (33) (kPa/m); I is the second moment of area per unit length."""
    return 0.65/D*(Es*D**4/(Ec*I))**(1/12.0)*Es/(1 - nu**2)


def bedded_ring_response(ff, c, theta, x0, Ec, t, EI_ring, k_r=None, k_t=0.0, nmax=12):
    """Displacement, moment and convergence of the bedded ring model at station x0.

    k_r None: Eq. (33) with the soil modulus of the free field and I = t^3/12 of the lining (Ec, t).
    The uniform order uses u_0 = P_0/(K_0 + k_r), and its pressure on the ring is P_0 - k_r u_0 = P_0 K_0/(K_0 + k_r)."""
    R = c["D"]/2
    G = ff.G
    nu = c["nu"]
    p, tau, urf, utf, _ = sample_boundary(ff, theta, x0, c["e"], c["z0"], R)
    K0 = Ec*t/R**2
    kr = vesic_radial_spring(ff.E, nu, c["D"], Ec, t**3/12) if k_r is None else k_r
    r = solve_orders_limit(theta, p, tau, urf, utf, R, EI_ring, nu, G, nmax=nmax, model="bedded", k_r=kr, k_t=k_t)
    u0 = np.mean(p)/(K0 + kr)
    ur = r["u_r"] + u0
    ut = sum((-m["Uc"]*np.sin(n*theta) + m["Us"]*np.cos(n*theta))/n for n, m in r["modal"].items())

    def at(deg):
        return float(np.interp(np.radians(deg), theta, ur, period=2*np.pi))
    # earth pressure on the bedded ring: dp = -p_tot, where every order, including the uniform one, is reduced by the
    # reaction of the radial springs (P - k_r U for n >= 2, P_0 - k_r u_0 for n = 0)
    return dict(u_r=ur, u_t=ut, M=r["M"], u0=u0, k_r=kr, dDv=at(0) + at(180), dDh=at(90) + at(270),
                dp=-(np.asarray(r["p_tot"]) - kr*u0), modal=r["modal"])


def bedded_ring_pressure(ff, c, theta, x0, Ec, t, EI_ring, k_r=None, k_t=0.0, nmax=12):
    """Change in earth pressure (compression +) of the bedded ring model, as dp of bedded_ring_response."""
    R = c["D"]/2
    p, tau, urf, utf, _ = sample_boundary(ff, theta, x0, c["e"], c["z0"], R)
    kr = vesic_radial_spring(ff.E, c["nu"], c["D"], Ec, t**3/12) if k_r is None else k_r
    r = solve_orders_limit(theta, p, tau, urf, utf, R, EI_ring, c["nu"], ff.G, nmax=nmax, model="bedded", k_r=kr, k_t=k_t)
    u0 = np.mean(p)/(Ec*t/R**2 + kr)
    return -(np.asarray(r["p_tot"]) - kr*u0)


def equivalent_section(Ec, t, EI_ring):
    """Modulus and thickness of a solid section with the axial rigidity Ec t and the bending rigidity EI_ring.

    Used for the cast-iron lining of Toronto (Case 14), whose bending rigidity is not that of a solid section of
    thickness t; the concrete linings evaluate Eq. (33) with Ec and t, as printed."""
    t_eq = np.sqrt(12*EI_ring/(Ec*t))
    return Ec*t/t_eq, t_eq
