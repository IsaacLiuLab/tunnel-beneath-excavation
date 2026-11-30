"""Scalars of a finite element result (the "fe" block written by run3d.py) in the units of the paper.

Only numpy is needed, so the analysis scripts can read the archived results without Gmsh or PyAMG.
"""
import numpy as np


def summary(fe):
    """Harmonics a0, a1, a2 of the change in earth pressure at x = 0 (kPa), maximum |M| (kN m/m), vertical
    convergence (mm), heave of the tunnel axis (mean of crown and invert) and of the crown at x = 0 (mm), and the crown
    displacement relative to the axis (mm). Same definitions as data/fe/fe3d/summary.json."""
    w_axis = 0.5*(fe["w_crown0"] + fe["w_invert0"])
    return dict(fe_a0=fe["harm"]["a0"], fe_a1=fe["harm"]["a1"], fe_a2=fe["harm"]["a2"],
                fe_M=float(max(np.abs(fe["hoop"]["M"]))), fe_dDv=fe["dDv"]*1e3, fe_w_axis=w_axis*1e3,
                fe_w_crown=fe["w_crown0"]*1e3, fe_lift=(fe["w_crown0"] - w_axis)*1e3)


def axis_heave_profile(fe, n=181):
    """Heave of the tunnel axis along x (m, mm): mean of the crown and invert lines interpolated on n stations."""
    xc, wc = np.array(fe["crown"]["x"]), np.array(fe["crown"]["w"])
    xi, wi = np.array(fe["invert"]["x"]), np.array(fe["invert"]["w"])
    x = np.linspace(0, min(xc.max(), xi.max()), n)
    return x, 0.5*(np.interp(x, xc, wc) + np.interp(x, xi, wi))*1e3
