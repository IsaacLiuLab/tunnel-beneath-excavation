"""Model of the centrifuge tests of Huang et al. (2014), Cases 5-7, shared by huang_tests.py and huang_parameter_ranges.py.

Set-up ("Cases and parameters", Table 1 note c):
  soil modulus   hardening-soil relation of the source evaluated around each tunnel at each stage, times k_HS
  ring           aluminium tube, Ec = 72 GPa, t = 0.3 m, (EI)_r = eta Ec t^3/12, full slip unless stated
  moments        five-point cosine series of the moment at 0, 45, 90, 135 and 180 deg (as the measured gauges), amplitude a2
  heave          force-input Pasternak beam with (EI)_L = zeta x (EI)_L of the uncut tube, plus the crown
                 displacement of the ring (Eq. 28): w_crown = w + u_r(0)
All responses are computed for alpha = 1; they are linear in alpha. Units: kN, m, kPa; heave in mm.
Inputs: data/cases/case05-07, data/measured/huang2014_bending_moment.csv, data/measured/huang2014_crown_heave.csv.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tunnel_excavation.io import load_case, read_csv
from tunnel_excavation.free_field import (MindlinFreeField, wff_rule, ground_below, base_depth, axis_free_field_heave)
from tunnel_excavation.ring import ring_response
from tunnel_excavation.bedded_ring import bedded_ring_response
from tunnel_excavation.beam import subgrade_kD, shear_layer_Gp, pasternak_beam_fft_direct, displacement_beam_fft_direct
from tunnel_excavation.measured_responses import harmonic_coefficients

TESTS = ("1", "2", "3")
CASE_OF_TEST = {"1": 5, "2": 6, "3": 7}
STAGES = (3.8, 7.1, 11.0)
THETA = np.linspace(0, 2*np.pi, 144, endpoint=False)
GAUGE_DEG = [0, 45, 90, 135, 180]
# heave series compared with the readings: (test, He)
SERIES = {"test1_He3.8": ("1", 3.8), "test1_He7.1": ("1", 7.1), "test1_He11": ("1", 11.0),
          "test2_He11": ("2", 11.0), "test3_He11": ("3", 11.0)}
DX = 0.5                                   # beam grid spacing (m)
X_BEAM = np.arange(-400, 400, DX)          # beam grid; the load is sampled directly on it
X_LIFT = np.arange(0, 60.01, 3.0)          # stations of the ring crown displacement, interpolated in between
N_GAUSS_RING = 40                          # "Finite element model" (numerical accuracy)
N_GAUSS_HEAVE = 50                         # beam load and crown displacement of the heave profiles


def cases():
    return {t: load_case(CASE_OF_TEST[t]) for t in TESTS}


def geometry(case, He):
    ex, tu, so = case["excavation"], case["tunnel"], case["soil"]
    return dict(L=ex["L"], B=ex["B"], He=He, gamma=ex["gamma"], nu=so["nu"], D=tu["D"], z0=tu["z0"], e=ex["e"])


def free_field(case, He, E, n_gauss):
    c = geometry(case, He)
    return MindlinFreeField(c["L"], c["B"], He, c["gamma"]*He, c["nu"], E, n_gauss=n_gauss), c


def hardening_soil_modulus(case, He, n_points=72, n_gauss=30):
    """Unloading modulus E_ur of the source's hardening-soil relation around the ring at the excavation center.

    The minor of the three normal stresses (sigma_x', sigma_y', sigma_z') is averaged around the ring before and after
    excavation (alpha = 1); E_ur = E_ur_ref ((c cot phi + s3)/(c cot phi + p_ref))^m with s3 the mean of the two states.
    Initial stress: water table at the surface, K0 = 1 - sin phi."""
    hs, so = case["soil"]["hardening_soil"], case["soil"]
    c = geometry(case, He)
    ff = MindlinFreeField(c["L"], c["B"], He, c["gamma"]*He, c["nu"], hs["E_ur_ref"], n_gauss=n_gauss)
    R = c["D"]/2
    th = np.linspace(0, 2*np.pi, n_points, endpoint=False)
    y = c["e"] + R*np.sin(th)
    z = c["z0"] - R*np.cos(th)
    d = ff.stress(np.zeros_like(y), y, z)                      # tension positive
    gamma_eff = c["gamma"] - so["gamma_w"]
    K0 = 1 - np.sin(np.radians(hs["phi_deg"]))
    sv0 = gamma_eff*z
    sh0 = K0*sv0
    before = np.stack([sh0, sh0, sv0])
    after = np.stack([sh0 - d["sxx"], sh0 - d["syy"], sv0 - d["szz"]])
    s3 = 0.5*(before.min(0).mean() + after.min(0).mean())
    c_cot = hs["c"]/np.tan(np.radians(hs["phi_deg"]))
    return float(hs["E_ur_ref"]*((c_cot + s3)/(c_cot + hs["p_ref"]))**hs["m"])


def lining(case, eta):
    tu = case["tunnel"]
    return tu["Ec"], tu["t"], eta*tu["Ec"]*tu["t"]**3/12


def moment_a2(M):
    """Five-point cosine amplitude a2 of a moment curve, as for the measured gauges."""
    Mi = [float(np.interp(np.radians(a), THETA, M, period=2*np.pi)) for a in GAUGE_DEG]
    return float(harmonic_coefficients(GAUGE_DEG, Mi, cos_only=True)[2])


def fourier_a2(M):
    """cos 2 theta coefficient of the full moment curve."""
    return float(2*np.mean(np.asarray(M)*np.cos(2*THETA)))


def moments(case, E_stage, eta, interface="full_slip"):
    """Moment curves (alpha = 1) at the excavation center for each stage. interface: full_slip, no_slip or bedded."""
    Ec, t, EIr = lining(case, eta)
    out = {}
    for He in STAGES:
        ff, c = free_field(case, He, E_stage[He], N_GAUSS_RING)
        if interface == "bedded":
            r = bedded_ring_response(ff, c, THETA, 0.0, Ec, t, EIr)
        else:
            r = ring_response(ff, c, THETA, 0.0, Ec, t, EIr, psi=0.0 if interface == "full_slip" else 1e8)
        out[He] = np.asarray(r["M"])
    return out


def crown_heave(case, He, E, eta, zeta):
    """Tunnel-axis heave and crown heave (mm, alpha = 1) on x = 0-60 m, Eqs. (28)-(30)."""
    tu, so = case["tunnel"], case["soil"]
    D, nu = tu["D"], so["nu"]
    EI_L = zeta*tu["EI_L_tube"]
    ff, c = free_field(case, He, E, N_GAUSS_HEAVE)
    q = ff.sigma_z(X_BEAM, np.full_like(X_BEAM, c["e"]), np.full_like(X_BEAM, c["z0"]))*D
    rule = wff_rule()
    z_b = base_depth(ff, c["e"], c["z0"], ground_below(case["case"]), c["gamma"], rule)
    if rule == "force":
        w = 1e3*pasternak_beam_fft_direct(q, DX, EI_L, subgrade_kD(E, nu, D, EI_L), shear_layer_Gp(E, nu, D))
    else:
        wff = axis_free_field_heave(ff, X_BEAM, c["e"], c["z0"], z_b)
        w = 1e3*displacement_beam_fft_direct(wff, DX, EI_L, subgrade_kD(E, nu, D, EI_L), shear_layer_Gp(E, nu, D))[0]
    Ec, t, EIr = lining(case, eta)
    lift = np.array([1e3*ring_response(ff, c, THETA, x0, Ec, t, EIr, psi=0.0)["u_r"][0] for x0 in X_LIFT])
    keep = (X_BEAM >= 0) & (X_BEAM <= 60)
    x = X_BEAM[keep]
    axis = w[keep]
    return dict(x=x, axis=axis, crown=axis + np.interp(x, X_LIFT, lift), z_b=z_b)


def measured_moments():
    """{test: {He: (theta_deg, M)}} from Fig. 15 of the source."""
    out = {}
    for r in read_csv("measured", "huang2014_bending_moment.csv"):
        d = out.setdefault(r["test"], {}).setdefault(float(r["He_m"]), ([], []))
        d[0].append(float(r["theta_deg"]))
        d[1].append(float(r["M_kNm_per_m"]))
    return out


def measured_a2():
    """Measured moment amplitude a2 for each test and stage (five-point cosine series)."""
    mm = measured_moments()
    return {t: [float(harmonic_coefficients(mm[t][He][0], mm[t][He][1], cos_only=True)[2]) for He in STAGES] for t in TESTS}


def measured_heave(all_points=False):
    """Crown heave readings per series. Test 1 from Fig. 11(a), tests 2 and 3 from Fig. 14(a).
    Readings below 10% of the series maximum (the point at 43.5 m, where the heave is zero) are left out unless all_points."""
    out = {}
    for r in read_csv("measured", "huang2014_crown_heave.csv"):
        name = f"test{r['test']}_He{float(r['He_m']):g}"
        if r["figure"] == "14a" and r["test"] == "1":
            continue
        out.setdefault(name, []).append((float(r["x_m"]), float(r["w_crown_mm"])))
    out = {k: np.array(v) for k, v in out.items()}
    if not all_points:
        out = {k: v[v[:, 1] > 0.1*v[:, 1].max()] for k, v in out.items()}
    return out


def stage_moduli(cs, k_HS):
    """Soil modulus k_HS x E_ur for every test and stage, from the hardening-soil relation."""
    return {t: {He: k_HS*hardening_soil_modulus(cs[t], He) for He in STAGES} for t in TESTS}


def evaluate(k_HS, eta, zeta, cs=None, E_HS=None, heave=True, curves=False):
    """Responses at alpha = 1 for one parameter set: moment amplitudes for each test and stage, and the crown heave at
    the measured points. curves = True also returns the moment curves at He = 11 m and the heave profiles."""
    cs = cs or cases()
    if E_HS is None:
        E_HS = stage_moduli(cs, 1.0)
    E = {t: {He: k_HS*E_HS[t][He] for He in STAGES} for t in TESTS}
    out = dict(a2={}, M11={}, heave={}, profiles={})
    for t in TESTS:
        M = moments(cs[t], E[t], eta)
        out["a2"][t] = [moment_a2(M[He]) for He in STAGES]
        out["M11"][t] = M[11.0]
    if heave:
        meas = measured_heave()
        for name, (t, He) in SERIES.items():
            p = crown_heave(cs[t], He, E[t][He], eta, zeta)
            out["heave"][name] = np.interp(meas[name][:, 0], p["x"], p["crown"])
            out["profiles"][name] = p
    if not curves:
        out.pop("M11")
        out.pop("profiles")
    return out


def residuals(ev, a2_meas=None, heave_meas=None):
    """Log ratios computed/measured at alpha = 1: moments (9) and crown heave (20)."""
    a2_meas = a2_meas or measured_a2()
    heave_meas = heave_meas or measured_heave()
    lm = np.concatenate([np.log(np.array(ev["a2"][t])/np.array(a2_meas[t])) for t in TESTS])
    lh = np.concatenate([np.log(ev["heave"][s]/heave_meas[s][:, 1]) for s in SERIES])
    return lm, lh


def derive_alpha(lm, lh):
    """alpha as the geometric mean of the ratios measured/calculated, with equal weight for the two response types (moment, heave)."""
    la = -(lm.mean() + lh.mean())/2
    return float(np.exp(la)), la


def mismatch(lm, lh, la):
    return float(0.5*np.mean((lm + la)**2) + 0.5*np.mean((lh + la)**2))
