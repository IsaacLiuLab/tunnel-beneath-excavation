"""Calculated responses of the centrifuge records of Zheng et al. (2010) and Ng et al. (2015), Cases 1-4 ("Earth pressure on the lining" to "Consistency across stages and response types").

Each record is compared through a list of named responses:
  Zheng Test A: harmonics a0 and a2 of the eight pressure cells and the cos 2 theta amplitude of the eight moment gauges at
                section A (final stage), and the vertical convergence of sections D and E at the four stages (percent of
                the inner diameter);
  Ng CD68, CD51: vertical and horizontal convergence at the excavation center at the three stages (percent of D).
The base unloading (q = gamma He, alpha = 1) and the wall friction of Eq. (32) (beta = 1) are computed separately. All
responses are linear in the loads, so a case response is alpha (base + beta wall).
Units: kN, m, kPa; convergence in percent.
"""
import numpy as np
from .free_field import MindlinFreeField, wall_friction_field
from .ring import ring_response, earth_pressure
from .measured_responses import harmonic_coefficients
from . import io

THETA = np.linspace(0, 2*np.pi, 144, endpoint=False)
STAGES_ZHENG = (3.0, 6.0, 9.0, 12.0)
ZHENG_NAMES = (["pressure a0", "pressure a2", "moment a2"] + [f"dDv D He={h:g}" for h in STAGES_ZHENG]
               + [f"dDv E He={h:g}" for h in STAGES_ZHENG])
MOMENT_ANGLES = np.arange(0, 360, 45)


def geometry(case, He=None):
    """Dictionary used by the ring functions (D, e, z0, nu, EI_L) for the excavation depth He."""
    ex, tu, so = case["excavation"], case["tunnel"], case["soil"]
    return dict(L=ex["L"], B=ex["B"], He=ex["He"] if He is None else He, gamma=ex["gamma"], nu=so["nu"], D=tu["D"],
                z0=tu["z0"], e=ex["e"], EI_L=tu["EI_L"])


def lining(case):
    """Lining modulus, thickness and ring rigidity (EI)_r = eta Ec t^3/12 (Eq. 12)."""
    tu = case["tunnel"]
    return tu["Ec"], tu["t"], tu["eta"]*tu["Ec"]*tu["t"]**3/12


def excavation_field(case, He, Es, n_gauss=40):
    """Base unloading q = gamma He (alpha = 1) over the excavation, Eqs. (2) and (6)."""
    ex = case["excavation"]
    return MindlinFreeField(ex["L"], ex["B"], He, ex["gamma"]*He, case["soil"]["nu"], Es, n_gauss=n_gauss)


def wall_field(case, He, Es):
    """Wall friction of Eq. (32) with beta = 1 between the base He and the wall toe."""
    ex, w = case["excavation"], case["wall"]
    return wall_friction_field(ex["L"], ex["B"], He, w["toe_depth"], ex["gamma"], w["K_w"], w["phi_cs_deg"],
                               case["soil"]["nu"], Es, strip_width=w["strip_width"], slice_height=w["slice_height"])


def field(case, part, He, Es):
    """part = "base" (excavation unloading) or "wall" (wall friction, beta = 1)."""
    return excavation_field(case, He, Es) if part == "base" else wall_field(case, He, Es)


def at_angles(theta_deg, values, theta=THETA):
    """Periodic linear interpolation of a ring distribution at angles in degrees from the crown."""
    t = np.radians(np.asarray(theta_deg, float)) % (2*np.pi)
    return np.interp(t, theta, values, period=2*np.pi)


def zheng_measured():
    """Measured responses of Zheng Test A in the order of ZHENG_NAMES, with the cell and gauge readings."""
    p = io.read_csv("measured", "zheng2010_testA_pressure.csv")
    m = io.read_csv("measured", "zheng2010_testA_moment.csv")
    d = io.read_csv("measured", "zheng2010_testA_convergence.csv")
    tp, vp = io.column(p, "theta_cw_from_crown_deg"), io.column(p, "dp_kPa")
    tm, vm = io.column(m, "theta_cw_from_crown_deg"), io.column(m, "dM_kNm_per_m")
    hp, hm = harmonic_coefficients(tp, vp), harmonic_coefficients(tm, vm)
    dD = [float(r["dDv_over_D0_pct_sectionD"]) for r in d if float(r["He_m"]) > 0]
    dE = [float(r["dDv_over_D0_pct_sectionE"]) for r in d if float(r["He_m"]) > 0]
    values = [hp[0], hp[2], hm[2]] + dD + dE
    return dict(names=list(ZHENG_NAMES), values=np.array(values, float), pressure_theta=np.array(tp),
                pressure=np.array(vp), moment_theta=np.array(tm), moment=np.array(vm))


def zheng_groups(case, Es, part="base", psi=0.0, pressure_theta=None, nmax=12):
    """Responses of Zheng Test A (order of ZHENG_NAMES) for one load part at alpha = 1 (and beta = 1 for the wall).

    The pressure at section A excludes the n = 1 order; it does not change a0 and a2 of the harmonic series, which keeps
    the cos theta and sin theta terms. Returns the responses, the ring distributions of pressure and moment at A, and
    the ring displacements u_r, u_theta (mm) of sections D and E at each stage."""
    if pressure_theta is None:
        pressure_theta = zheng_measured()["pressure_theta"]
    Ec, t, EIr = lining(case)
    sec = case["sections"]
    Din = case["tunnel"]["inner_diameter"]
    conv = {"D": [], "E": []}
    shapes = {}
    for He in STAGES_ZHENG:
        ff, c = field(case, part, He, Es), geometry(case, He)
        for s in ("D", "E"):
            r = ring_response(ff, c, THETA, sec[s], Ec, t, EIr, psi=psi, nmax=nmax)
            conv[s].append(r["dDv"]/Din*100)
            shapes[f"{s}_{He:g}"] = dict(u_r=r["u_r"]*1e3, u_t=r["u_t"]*1e3)
    ff, c = field(case, part, 12.0, Es), geometry(case, 12.0)
    dp = earth_pressure(ff, c, THETA, sec["A"], Ec, t, EIr, psi=psi, nmax=nmax)["dp"]
    M = ring_response(ff, c, THETA, sec["A"], Ec, t, EIr, psi=psi, nmax=nmax)["M"]
    hp = harmonic_coefficients(pressure_theta, at_angles(pressure_theta, dp))
    hm = harmonic_coefficients(MOMENT_ANGLES, at_angles(MOMENT_ANGLES, M))
    values = [hp[0], hp[2], hm[2]] + conv["D"] + conv["E"]
    return dict(values=np.array(values, float), dp=np.asarray(dp), M=np.asarray(M), shapes=shapes)


def ng_measured(test):
    """Measured convergence of Ng test (CD68 or CD51): [dDv at 3 stages] + [dDh at 3 stages], percent of D."""
    rows = [r for r in io.read_csv("measured", "ng2015_convergence.csv") if r["test"] == test]
    v = [float(r["value_pct_of_D"]) for r in rows if r["quantity"] == "dDv"]
    h = [float(r["value_pct_of_D"]) for r in rows if r["quantity"] == "dDh"]
    stages = (3.0, 6.0, 9.0)
    names = [f"dDv He={s:g}" for s in stages] + [f"dDh He={s:g}" for s in stages]
    return dict(names=names, values=np.array(v + h, float))


def ng_groups(case, Es, part="base", psi=0.0, nmax=12, shapes=False):
    """Convergence (percent of D) at the excavation center for the three stages, [dDv] + [dDh], at alpha = 1.

    shapes: also return u_r and u_theta (mm) of the ring at each stage."""
    Ec, t, EIr = lining(case)
    D = case["tunnel"]["D"]
    v, h, sh = [], [], {}
    for He in case["excavation"]["stages"]:
        r = ring_response(field(case, part, He, Es), geometry(case, He), THETA, 0.0, Ec, t, EIr, psi=psi, nmax=nmax)
        v.append(r["dDv"]/D*100)
        h.append(r["dDh"]/D*100)
        sh[f"{He:g}"] = dict(u_r=r["u_r"]*1e3, u_t=r["u_t"]*1e3)
    out = dict(values=np.array(v + h, float))
    if shapes:
        out["shapes"] = sh
    return out
