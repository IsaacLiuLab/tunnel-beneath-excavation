"""Longitudinal response of the tunnel: beam on an elastic foundation ("Longitudinal Response and Restraint by the Retaining Wall", Appendix A).

Pasternak beam (Eqs. 29-31, Appendix A) solved by Fourier transformation:
  force input        (EI)_L w'''' - G_p w'' + k_D w = q_l,                 q_l = D dsigma_z(x, e, z0)
  displacement input (EI)_L w'''' - G_p w'' + k_D w = k_D w_ff - G_p w_ff''  (Eqs. 29-30)
with k_D = k D and G_p = G_c D. Heave w is positive upward. The net upward soil force is F_up = (EI)_L w''''.

Tunnels of finite length (model tests) use the finite-element Pasternak beam of tunnel_excavation.model_box.
Units: kN, m, kPa.
"""
import numpy as np


# Foundation constants of the Pasternak beam
def subgrade_kD(Es, nu, D, EI_L, c=1.3):
    """k_D = k D (kN/m per m of tunnel): modified Vesic relation with the factor c = 1.3."""
    return c*Es/(1 - nu**2)*(Es*D**4/EI_L)**(1/12)


def shear_layer_Gp(Es, nu, D, h_s_over_D=2.5):
    """G_p = G_c D, G_c = Es h_s / (6 (1 + nu)), h_s = 2.5 D."""
    return Es*h_s_over_D*D/(6*(1 + nu))*D


# Fourier solution on a uniform grid
def smooth_samples(xs, v, X):
    """Cubic-spline interpolation of samples onto the grid X; samples on x >= 0 are mirrored (even function).
    Zero outside the sampled range. A C2 interpolant keeps the curvature of w_ff free of kinks."""
    from scipy.interpolate import CubicSpline
    if xs[0] >= 0:
        xx = np.r_[-xs[:0:-1], xs]
        vv = np.r_[v[:0:-1], v]
    else:
        xx, vv = xs, v
    cs = CubicSpline(xx, vv)
    return np.where((X >= xx[0]) & (X <= xx[-1]), cs(np.clip(X, xx[0], xx[-1])), 0.0)


def pasternak_beam_fft(xs, w_ff, q_l, D, EI_L, k_D, G_p, mode, dx=0.5, half=400.0):
    """Beam heave and net upward soil force on the grid [-half, half) with spacing dx.

    xs: sample stations; w_ff: free-field heave at the tunnel axis (displacement input);
    q_l: D dsigma_z at the axis, relief positive (force input). mode: "force" or "displacement"."""
    X = np.arange(-half, half, dx)
    xi = 2*np.pi*np.fft.fftfreq(X.size, dx)
    wff, ql = smooth_samples(xs, w_ff, X), smooth_samples(xs, q_l, X)
    den = EI_L*xi**4 + G_p*xi**2 + k_D
    W = (k_D + G_p*xi**2)*np.fft.fft(wff)/den if mode == "displacement" else np.fft.fft(ql)/den
    w = np.real(np.fft.ifft(W))
    F = np.real(np.fft.ifft(EI_L*xi**4*W))
    return dict(x=X, w=w, F_up=F, wff=wff, ql=ql)


def pasternak_beam_fft_direct(q_grid, dx, EI_L, k_D, G_p):
    """Force-input beam with the load already sampled on a uniform periodic grid (no interpolation)."""
    xi = 2*np.pi*np.fft.fftfreq(q_grid.size, dx)
    return np.real(np.fft.ifft(np.fft.fft(q_grid)/(EI_L*xi**4 + G_p*xi**2 + k_D)))


def displacement_beam_fft_direct(wff_grid, dx, EI_L, k_D, G_p):
    """displacement-input beam (Eqs. 29-30) with w_ff sampled on a uniform periodic grid. Returns w and F_up."""
    xi = 2*np.pi*np.fft.fftfreq(wff_grid.size, dx)
    W = (k_D + G_p*xi**2)*np.fft.fft(wff_grid)/(EI_L*xi**4 + G_p*xi**2 + k_D)
    return np.real(np.fft.ifft(W)), np.real(np.fft.ifft(EI_L*xi**4*W))


def relative_beam(x, uff, EI, kGA, kl):
    """Relative displacement v = w - u_ff of a Timoshenko beam on Winkler springs driven by u_ff (finite differences):
    EI v'''' - s kl v'' + kl v = -EI u_ff'''', s = EI/kGA, with v = v' = 0 at both far ends."""
    from scipy.sparse import lil_matrix
    from scipy.sparse.linalg import spsolve
    m = len(x)
    h = x[1] - x[0]
    s = 0.0 if not np.isfinite(kGA) else EI/kGA
    u4 = np.zeros(m)
    u4[2:-2] = (uff[4:] - 4*uff[3:-1] + 6*uff[2:-2] - 4*uff[1:-3] + uff[:-4])/h**4
    rhs = -EI*u4
    A = lil_matrix((m, m))
    for i in range(2, m - 2):
        A[i, i - 2] = EI/h**4
        A[i, i - 1] = -4*EI/h**4 - s*kl/h**2
        A[i, i] = 6*EI/h**4 + 2*s*kl/h**2 + kl
        A[i, i + 1] = -4*EI/h**4 - s*kl/h**2
        A[i, i + 2] = EI/h**4
    for i in (0, 1, m - 2, m - 1):
        A[i, i] = 1.0
        rhs[i] = 0.0
    return spsolve(A.tocsr(), rhs)


def longitudinal_beam(xs, ff, e, z0, D, EI_L, Es, nu, z_b, rule, modulus_ratio=None, dx=0.5, half=400.0):
    """Longitudinal beam of the tunnel on the FFT grid for the samples xs (x >= 0, mirrored).
    rule "force": force-input beam (load = vertical stress change at the axis times D). Otherwise the displacement-input beam (Eqs. 29-30)
    driven by w_ff of Eq. (31) with the lower limit z_b (None: half-space). Returns x, w, F_up, wff (m, kN/m)."""
    from .free_field import field_sigma_z, axis_free_field_heave
    xs = np.asarray(xs, float)
    k_D, G_p = subgrade_kD(Es, nu, D, EI_L), shear_layer_Gp(Es, nu, D)
    if rule == "force":
        q_l = field_sigma_z(ff, xs, np.full_like(xs, e), np.full_like(xs, z0))*D
        b = pasternak_beam_fft(xs, 0*xs, q_l, D, EI_L, k_D, G_p, "force", dx=dx, half=half)
    else:
        w_ff = axis_free_field_heave(ff, xs, e, z0, z_b, modulus_ratio)
        b = pasternak_beam_fft(xs, w_ff, 0*xs, D, EI_L, k_D, G_p, "displacement", dx=dx, half=half)
    b.update(k_D=k_D, G_p=G_p, z_b=z_b, rule=rule)
    return b
