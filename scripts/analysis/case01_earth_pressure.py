"""Case 1, Zheng et al. (2010) Test A: change in earth pressure on the lining at the final stage (He = 12 m).

Paper items: Table 2, Case 1 (a0 and a2 for full slip, no slip and the bedded ring model); "Earth pressure on the lining" (measured
harmonics with the leave-one-out values, a2 for psi = 1, the four-term split of the full-slip a2, the distributions along
the tunnel); Conclusions (interface stiffness psi < 1); data of Fig. 5.

Model: parameters of Table 1 (Es = 93 MPa, wall friction beta = 0.5, alpha of Case 1 from case01_zheng_test_a.py).
The n = 1 order of Eq. (22) uses the net soil force of a Pasternak beam of finite length with the constants of the Pasternak beam
(half tunnel 0-74.6 m, slope fixed at the symmetry plane) loaded by the base unloading; the wall friction is not applied to it. Full slip psi = 0, no slip
psi = 1e8 (Eq. 21). Bedded ring model: radial springs of Eq. (33) on fixed ground ("Bedded ring model and load amplification factor").
Measured harmonics: coefficients a0, a1, b1, a2, b2 of the five-term harmonic series through the eight cells, and the same coefficients with each cell omitted.

Input: data/cases/case01_zheng_test_A.json, data/measured/zheng2010_testA_pressure.csv, results/case01_zheng_test_a.json.
Output: results/case01_earth_pressure.json (pressures in kPa, compression positive; angles in degrees from the crown).
"""
import functools
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tunnel_excavation import io
from tunnel_excavation import centrifuge_records as cr
from tunnel_excavation.bedded_ring import bedded_ring_pressure
from tunnel_excavation.measured_responses import five_term_harmonics
from tunnel_excavation.model_box import axis_force_input, axis_input
from tunnel_excavation.free_field import wff_rule, ground_below, base_depth
from tunnel_excavation.ring import (earth_pressure, sample_boundary, modal_coefficients, soil_stiffness, ring_stiffness)

TH = cr.THETA
NO_SLIP = 1e8
HE = 12.0
STATIONS = np.arange(0.0, 70.1, 2.0)              # x along the tunnel (m)
RING_STATIONS = (0.0, 20.0, 30.0, 40.0, 50.0, 60.0)
PSI_SWEEP = np.logspace(-2, 4, 25)
WORKERS = 8


@functools.lru_cache(maxsize=1)
def model():
    """Fields, lining and n = 1 forces of Case 1 at the final stage (alpha = 1, wall friction beta = 1)."""
    case = io.load_case(1)
    Es = case["derived"]["Es"]
    c = cr.geometry(case, HE)
    Ec, t, EIr = cr.lining(case)
    base, wall = cr.excavation_field(case, HE, Es), cr.wall_field(case, HE, Es)
    b = case["n1_beam"]
    rule = wff_rule()
    z_b = base_depth(base, c["e"], c["z0"], ground_below(1), case["excavation"]["gamma"], rule)
    n1 = axis_input(base, c, Es, b["x0"], b["x1"], rule, z_b, h=b["element_length"], fix=[tuple(f) for f in b["fix"]])
    alpha = io.load_results("case01_zheng_test_a")["case01_alpha"]
    return dict(case=case, c=c, Ec=Ec, t=t, EIr=EIr, base=base, wall=wall, n1=n1, alpha=alpha, beta=case["wall"]["beta"])


def pressure(x0, psi):
    """Change in earth pressure and moment of this solution at station x0: alpha (base + beta wall)."""
    m = model()
    pb = earth_pressure(m["base"], m["c"], TH, x0, m["Ec"], m["t"], m["EIr"], psi=psi, n1=m["n1"])
    pw = earth_pressure(m["wall"], m["c"], TH, x0, m["Ec"], m["t"], m["EIr"], psi=psi, n1=None)
    return m["alpha"]*(pb["dp"] + m["beta"]*pw["dp"]), m["alpha"]*(pb["M"] + m["beta"]*pw["M"])


def bedded_pressure(x0):
    """Change in earth pressure of the bedded ring model at station x0 (same loads, no n = 1 order)."""
    m = model()
    args = (m["c"], TH, x0, m["Ec"], m["t"], m["EIr"])
    return m["alpha"]*(bedded_ring_pressure(m["base"], *args) + m["beta"]*bedded_ring_pressure(m["wall"], *args))


def station(x0):
    """Distributions at one station for full slip, no slip and the bedded ring model."""
    return dict(full_slip=pressure(x0, 0.0)[0], no_slip=pressure(x0, NO_SLIP)[0], bedded=bedded_pressure(x0))


def sweep(psi):
    dp, M = pressure(model()["case"]["sections"]["A"], psi)
    return dp, M


def harmonic(v, n, f=np.cos):
    """Fourier coefficient of order n of a distribution sampled at uniform angles (a0 for n = 0)."""
    v = np.asarray(v)
    return float(np.mean(v)) if n == 0 else float(2*np.mean(v*f(n*TH)))


def coefficients(v):
    return dict(a0=harmonic(v, 0), a1=harmonic(v, 1), b1=harmonic(v, 1, np.sin), a2=harmonic(v, 2), b2=harmonic(v, 2, np.sin))


def a2_split(m, x0):
    """Terms of the full-slip cos 2 theta pressure, Eq. (16): P_tot = P - (B_2/A_2) T - k_2 (U - U_ff), compression +."""
    R, nu = m["c"]["D"]/2, m["c"]["nu"]
    G = m["base"].G
    A2, B2 = modal_coefficients(2, nu)
    K2 = ring_stiffness(2, m["EIr"], R)
    k2 = soil_stiffness(2, nu, G, R, "full_slip")
    tot = dict(P=0.0, T=0.0, Uff=0.0, U=0.0)
    for f, w in ((m["base"], 1.0), (m["wall"], m["beta"])):
        p, tau, ur, ut, _ = sample_boundary(f, TH, x0, m["c"]["e"], m["c"]["z0"], R)
        P, T, Uff = harmonic(p, 2), harmonic(tau, 2, np.sin), harmonic(ur, 2)
        U = (P + k2*Uff - (B2/A2)*T)/(K2 + k2)                                  # Eq. (15)
        for k, v in (("P", P), ("T", T), ("Uff", Uff), ("U", U)):
            tot[k] += m["alpha"]*w*v
    split = dict(free_field_normal=-tot["P"], free_field_shear=(B2/A2)*tot["T"], free_field_displacement=-k2*tot["Uff"],
                 ring_reaction=k2*tot["U"])
    split["sum"] = sum(split.values())
    split.update(K2=K2, k2_full_slip=k2, U_mm=1e3*tot["U"], Uff_mm=1e3*tot["Uff"])
    return split


def main():
    t_start = time.time()
    m = model()
    xA = m["case"]["sections"]["A"]

    # measured harmonics and leave-one-out values
    meas = cr.zheng_measured()
    tm, pm = meas["pressure_theta"], meas["pressure"]
    keys = ["a0", "a1", "b1", "a2", "b2"]
    full = five_term_harmonics(tm, pm)
    loo = np.array([five_term_harmonics(np.delete(tm, i), np.delete(pm, i)) for i in range(len(tm))])

    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        along = list(pool.map(station, [xA] + list(STATIONS)))
        swept = list(pool.map(sweep, PSI_SWEEP))
    secA, along = along[0], dict(zip(STATIONS, along[1:]))

    out = dict(alpha=m["alpha"], beta=m["beta"], Es_kPa=m["case"]["derived"]["Es"], x_sectionA=xA,
               theta_deg=np.degrees(TH))
    out["measured"] = dict(theta_deg=tm, dp=pm, harmonics={k: float(full[i]) for i, k in enumerate(keys)},
                           leave_one_out={k: [float(loo[:, i].min()), float(loo[:, i].max())] for i, k in enumerate(keys)})
    out["sectionA"] = {k: dict(dp=v, min=float(v.min()), theta_min=float(np.degrees(TH[np.argmin(v)])), **coefficients(v))
                       for k, v in secA.items()}
    out["psi_sweep"] = [dict(psi=float(p), a0=harmonic(dp, 0), a2=harmonic(dp, 2), Mmax=float(np.max(np.abs(M))))
                        for p, (dp, M) in zip(PSI_SWEEP, swept)]
    out["along"] = dict(x=STATIONS, **{k: dict(a0=[harmonic(along[x][k], 0) for x in STATIONS],
                                               a2=[harmonic(along[x][k], 2) for x in STATIONS],
                                               min=[float(along[x][k].min()) for x in STATIONS])
                                       for k in ("full_slip", "no_slip", "bedded")})
    out["rings"] = {f"{x:g}": {k: dict(dp=v, min=float(v.min()), max=float(v.max()), theta_min=float(np.degrees(TH[np.argmin(v)])))
                               for k, v in along[x].items()} for x in RING_STATIONS}
    out["a2_split_full_slip"] = split = a2_split(m, xA)

    # values quoted in the paper
    fs, ns, bd = out["sectionA"]["full_slip"], out["sectionA"]["no_slip"], out["sectionA"]["bedded"]
    lo = out["measured"]["leave_one_out"]
    psi = np.array([r["psi"] for r in out["psi_sweep"]])
    a2_psi = np.array([r["a2"] for r in out["psi_sweep"]])
    i1 = int(np.argmin(np.abs(psi - 1.0)))
    # largest psi with a2 inside the leave-one-out range (a2 increases with psi): interpolation in log psi
    a2_loo_max = lo["a2"][1]
    j = int(np.argmax(a2_psi > a2_loo_max))
    psi_limit = float(np.exp(np.interp(a2_loo_max, a2_psi[j - 1:j + 1], np.log(psi[j - 1:j + 1]))))
    i40 = int(np.argmin(np.abs(STATIONS - 40.0)))
    i0 = int(np.argmin(np.abs(STATIONS - 0.0)))
    r = out["rings"]
    vals = dict(
        case01_a0_measured_kPa=out["measured"]["harmonics"]["a0"], case01_a2_measured_kPa=out["measured"]["harmonics"]["a2"],
        case01_b1_measured_kPa=out["measured"]["harmonics"]["b1"], case01_b2_measured_kPa=out["measured"]["harmonics"]["b2"],
        case01_a0_full_slip_kPa=fs["a0"], case01_a2_full_slip_kPa=fs["a2"],
        case01_a0_no_slip_kPa=ns["a0"], case01_a2_no_slip_kPa=ns["a2"],
        case01_a0_bedded_kPa=bd["a0"], case01_a2_bedded_kPa=bd["a2"],
        case01_a0_full_slip_over_measured=fs["a0"]/out["measured"]["harmonics"]["a0"],
        case01_a2_full_slip_over_measured=fs["a2"]/out["measured"]["harmonics"]["a2"],
        case01_loo_a0_change_min_kPa=lo["a0"][0] - out["measured"]["harmonics"]["a0"],
        case01_loo_a0_change_max_kPa=lo["a0"][1] - out["measured"]["harmonics"]["a0"],
        case01_loo_a2_change_min_kPa=lo["a2"][0] - out["measured"]["harmonics"]["a2"],
        case01_loo_a2_change_max_kPa=lo["a2"][1] - out["measured"]["harmonics"]["a2"],
        case01_loo_a2_max_kPa=lo["a2"][1], case01_loo_a2_min_kPa=lo["a2"][0],
        case01_a2_psi1_kPa=out["psi_sweep"][i1]["a2"],
        case01_psi_limit_for_loo_a2=psi_limit,
        case01_a2_split_free_field_normal_kPa=split["free_field_normal"],
        case01_a2_split_free_field_shear_kPa=split["free_field_shear"],
        case01_a2_split_free_field_displacement_kPa=split["free_field_displacement"],
        case01_a2_split_ring_reaction_kPa=split["ring_reaction"],
        case01_full_slip_largest_decrease_x0_kPa=-r["0"]["full_slip"]["min"],
        case01_full_slip_largest_decrease_x30_kPa=-r["30"]["full_slip"]["min"],
        case01_full_slip_largest_decrease_x40_kPa=-r["40"]["full_slip"]["min"],
        case01_full_slip_a2_x40_kPa=out["along"]["full_slip"]["a2"][i40],
        case01_full_slip_a2_x40_over_x0=out["along"]["full_slip"]["a2"][i40]/out["along"]["full_slip"]["a2"][i0],
        case01_no_slip_largest_decrease_x0_kPa=-r["0"]["no_slip"]["min"],
        case01_bedded_decrease_x0_min_kPa=-r["0"]["bedded"]["max"],
        case01_bedded_decrease_x0_max_kPa=-r["0"]["bedded"]["min"],
        case01_bedded_largest_over_full_slip_largest_x0=r["0"]["bedded"]["min"]/r["0"]["full_slip"]["min"],
        case01_full_slip_angle_largest_decrease_x0_deg=r["0"]["full_slip"]["theta_min"],
        case01_full_slip_angle_largest_decrease_x30_deg=r["30"]["full_slip"]["theta_min"],
        case01_full_slip_angle_largest_decrease_x50_deg=r["50"]["full_slip"]["theta_min"],
        case01_full_slip_angle_largest_decrease_x60_deg=r["60"]["full_slip"]["theta_min"],
        case01_largest_decrease_x50_x60_kPa=-min(r[s][k]["min"] for s in ("50", "60") for k in ("full_slip", "no_slip", "bedded")),
    )
    for x in RING_STATIONS:
        for k in ("full_slip", "no_slip", "bedded"):
            vals[f"fig03b_{k}_min_x{x:g}_kPa"] = r[f"{x:g}"][k]["min"]
    out.update(vals)
    out["runtime_s"] = time.time() - t_start
    io.save_results("case01_earth_pressure", out)
    print({k: round(v, 3) for k, v in vals.items() if not k.startswith("fig03b")})
    print("crown/invert of the largest full-slip decrease:", {x: r[f"{x:g}"]["full_slip"]["theta_min"] for x in RING_STATIONS})
    print(f"runtime {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
