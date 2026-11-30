"""Closed-form ratio of the maximum moments of the present solution and of a ring on springs (Discussion, "Earth pressure and lining response", Eqs. 35-37).

For n = 2 and a free-field stress that is uniform over the tunnel section (P = S, T = -S, U_ff = -V_ff = R S/(2G)):
  full slip : (K_2 + k_fs) U = 12(1 - nu)/(5 - 6 nu) S,   k_fs = 6G/[R(5 - 6 nu)]
  no slip   : (K_2 + k_ns) U = 6(1 - nu)/(3 - 4 nu) S,    k_ns = 3G(3 - 2 nu)/[2R(3 - 4 nu)]
  springs   : (K_2 + k_r + k_t/4) U = 3/2 S
so Q_F = Q_inf (K_2 + k_r + k_t/4)/(K_2 + k_s), K_2 = 9 (EI)_r / R^4.
"""


def moment_ratio(EI_ring, R, Es, nu, k_r, k_t=0.0):
    """Q_F for full slip and for no slip, Eqs. (36) and (37). Returns (Q_F full slip, Q_F no slip)."""
    G = Es/(2*(1 + nu))
    K2 = 9*EI_ring/R**4
    k_fs = 6*G/(R*(5 - 6*nu))
    k_ns = 3*G*(3 - 2*nu)/(2*R*(3 - 4*nu))
    q_fs, q_ns = 8*(1 - nu)/(5 - 6*nu), 4*(1 - nu)/(3 - 4*nu)
    k_springs = k_r + k_t/4
    return q_fs*(K2 + k_springs)/(K2 + k_fs), q_ns*(K2 + k_springs)/(K2 + k_ns)


def flexibility_ratio(Es, R, EI_ring):
    """lambda = Es R^3 / (EI)_r, Eq. (34)."""
    return Es*R**3/EI_ring
