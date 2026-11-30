"""Changsha (Case 12, Yin et al. 2023): crown heave of the up line at three excavation stages.

Paper items reproduced
  Table 1   alpha of Case 12 (crown heave of all three stages)
  Table 2   w_crown, stages 1-3: measured, full slip and r at the maximum
  "Tunnel heave"  share of the Changsha readings within 0.8-1.25
  "Consistency across stages and response types"  alpha from the final stage alone; share of the stage 1-2 ratios within 0.8-1.25 (prediction, Fig. 9(a))
  Parameter interval   Changsha: only alpha/E^p is identified (alpha derived at Es and 2 Es, exponent p in changsha_alpha_E_exponent)
  Fig. 8(a) curves and readings; Fig. 9(a) data (results/changsha_heave.json)
Model: Pasternak beam on the free-field heave of the tunnel axis (displacement input, Eqs. (29)-(31) plus the crown
displacement of the ring (full slip, Ec = 34.5 GPa, eta = 0.7): w_crown = w + u_r(0), Eq. (28). The readings are the
arch-crown vertical deformation (Yin et al. 2023). alpha is the geometric mean of the ratios measured/calculated over the readings
above 10% of the stage maximum (one response type). Responses are computed at alpha = 1 and scaled.
Inputs: data/cases/case12_changsha.json, data/measured/yin2023_changsha_crown_heave.csv.
Output: results/changsha_heave.json. Run time: about 1 min with 6 processes.
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tunnel_excavation.io import load_case, read_csv, save_results
from tunnel_excavation.free_field import (MindlinFreeField, wff_rule, ground_below, base_depth, axis_free_field_heave)
from tunnel_excavation.ring import ring_response
from tunnel_excavation.beam import subgrade_kD, shear_layer_Gp, pasternak_beam_fft, longitudinal_beam

STAGES = ("1.5", "7.5", "10.5")
THETA = np.linspace(0, 2*np.pi, 144, endpoint=False)
X_LOAD = np.r_[np.arange(0, 80, 1.0), np.arange(80, 302, 4.0)]     # stations of the beam load (mirrored about x = 0)
X_OUT = np.arange(-100, 101, 5.0)                                   # stations of the crown heave
N_GAUSS = 60
LOW, HIGH = np.log(0.8), np.log(1.25)


def stage_heave(args):
    """Tunnel-axis and crown heave (mm) at alpha = 1 for one stage and soil modulus."""
    case, He, Es = args
    ex, tu, so = case["excavation"], case["tunnel"], case["soil"]
    D, nu, e, z0, EI_L = tu["D"], so["nu"], ex["e"], tu["z0"], tu["EI_L"]
    ff = MindlinFreeField(ex["L"], ex["B"], He, ex["gamma"]*He, nu, Es, n_gauss=N_GAUSS)
    rule = wff_rule()
    z_b = base_depth(ff, e, z0, ground_below(12), ex["gamma"], rule)
    b = longitudinal_beam(X_LOAD, ff, e, z0, D, EI_L, Es, nu, z_b, rule)
    keep = (b["x"] >= -150) & (b["x"] <= 150)
    axis = np.interp(X_OUT, b["x"][keep], b["w"][keep])
    c = dict(D=D, e=e, z0=z0, nu=nu)
    EIr = tu["eta"]*tu["Ec"]*tu["t"]**3/12
    u_crown = np.array([ring_response(ff, c, THETA, x0, tu["Ec"], tu["t"], EIr, psi=0.0)["u_r"][0] for x0 in X_OUT])
    return (He, Es), dict(x=X_OUT, crown=1e3*(axis + u_crown), axis=1e3*axis, z_b=z_b)


def readings():
    out = {}
    for r in read_csv("measured", "yin2023_changsha_crown_heave.csv"):
        out.setdefault(f"{float(r['He_m']):g}", []).append((float(r["x_m"]), float(r["w_crown_mm"])))
    return {k: np.array(v) for k, v in out.items()}


def used(obs):
    """Readings above 10% of the stage maximum ("Cases and parameters")."""
    return obs[obs[:, 1] > 0.1*obs[:, 1].max()]


def derive_alpha(S, obs, stages):
    P, M = [], []
    for st in stages:
        o = used(obs[st])
        P += list(np.interp(o[:, 0], S[st]["x"], S[st]["crown"]))
        M += list(o[:, 1])
    P, M = np.array(P), np.array(M)
    ok = P > 0
    return float(np.exp(-np.mean(np.log(P[ok]/M[ok]))))


def within(S, obs, alpha, st):
    o = used(obs[st])
    r = np.log(alpha*np.interp(o[:, 0], S[st]["x"], S[st]["crown"])/o[:, 1])
    return int(np.sum((r >= LOW) & (r <= HIGH))), int(r.size)


def main():
    t0 = time.time()
    case = load_case(12)
    Es = case["soil"]["Es"]
    obs = readings()
    jobs = [(case, float(st), E) for E in (Es, 2*Es) for st in STAGES]
    with Pool(len(jobs)) as pool:
        runs = dict(pool.map(stage_heave, jobs))
    S1 = {st: runs[(float(st), Es)] for st in STAGES}
    S2 = {st: runs[(float(st), 2*Es)] for st in STAGES}
    a_all = derive_alpha(S1, obs, STAGES)
    a_final = derive_alpha(S1, obs, ["10.5"])
    a_all_2E = derive_alpha(S2, obs, STAGES)
    res = dict(alpha_all=a_all, alpha_final=a_final, alpha_all_2E=a_all_2E, Es_kPa=Es,
               case12_alpha=a_all, case12_alpha_final_stage=a_final,
               changsha_alpha_E_exponent=float(np.log(a_all_2E/a_all)/np.log(2.0)))
    n_in = n_tot = 0
    for i, st in enumerate(STAGES, start=1):
        k, n = within(S1, obs, a_all, st)
        n_in += k
        n_tot += n
        res[f"case12_stage{i}_within_count"], res[f"case12_stage{i}_n_readings"] = k, n
        wm = float(obs[st][:, 1].max())
        wc = float(a_all*np.max(S1[st]["crown"]))
        res[f"case12_stage{i}_crown_heave_measured_max"] = wm
        res[f"case12_stage{i}_crown_heave_full_slip_max"] = wc
        res[f"case12_stage{i}_crown_heave_r"] = wc/wm
    res["case12_within_0p8_1p25_pct"] = 100*n_in/n_tot
    res["case12_n_readings"] = n_tot
    n_in = n_tot = 0
    for i, st in enumerate(STAGES[:2], start=1):
        k, n = within(S1, obs, a_final, st)
        res[f"case12_prediction_stage{i}_within_count"] = k
        n_in += k
        n_tot += n
    res["case12_prediction_stages12_within_pct"] = 100*n_in/n_tot
    res["case12_prediction_stages12_n_readings"] = n_tot
    res["stages"] = {st: dict(x=S1[st]["x"], crown_alpha1=S1[st]["crown"], axis_alpha1=S1[st]["axis"], z_b=S1[st]["z_b"]) for st in STAGES}
    res["rule"] = wff_rule()
    res["stages_2Es"] = {st: dict(x=S2[st]["x"], crown_alpha1=S2[st]["crown"], axis_alpha1=S2[st]["axis"]) for st in STAGES}
    res["observed"] = {st: obs[st] for st in STAGES}
    res["runtime_s"] = time.time() - t0
    save_results("changsha_heave", res)
    print(f"Changsha: alpha all stages {a_all:.4f}, final stage {a_final:.4f}, alpha ~ E^{res['changsha_alpha_E_exponent']:.3f}; "
          f"within {res['case12_within_0p8_1p25_pct']:.1f}% of {res['case12_n_readings']}; prediction "
          f"{res['case12_prediction_stages12_within_pct']:.1f}%; {res['runtime_s']:.0f} s")


if __name__ == "__main__":
    main()
