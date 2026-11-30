"""Parameter sensitivity and response mechanisms at the Changsha baseline (Case 12): the Discussion ("Earth pressure and lining response", "Crown heave and interface slip").

Computes the responses at the excavation center of the baseline (Changsha geometry and parameters, full slip)
and of four parameter studies:
  sweeps  one parameter at a time: Es, nu, h_c/H_e, B, L, e, eta, psi, (EI)_L
  along   responses along the tunnel, full slip and no slip                                     (Fig. 12(a))
  flex    present solution (full slip, no slip) and bedded ring model over lambda = 2.5-318     (Figs. 12(b), 12(c))
  crown   crown heave and its ring-distortion part for Es = 30, 60, 120 MPa and five depths    (Fig. 12(d))
The sweep values are listed in the script.

Each response at a station x0:
  a0, a2     uniform and cos 2theta components of the change in earth pressure (Eq. 23 without the n = 1 order), kPa
  a1         cos theta component of Eq. (22) from the net upward soil force F_up of the beam, kPa
  Mmax       maximum |M| (Eq. 24), kN m/m
  dDv        vertical convergence (Eq. 28), mm
  w_axis     tunnel heave from the Pasternak beam (displacement input, Eqs. (29)-(31), mm
  lift       radial displacement of the crown relative to the axis, u_r(0), mm
  w_crown    crown heave w + u_r(0) (Eq. 28), mm
Full slip and no slip (psi = 1e8) use the finite-psi solution of Eq. (21); the bedded ring model uses Eq. (33).

All responses are linear in the unloading coefficient alpha. They are stored here per unit alpha (q = gamma H_e); the figure
scripts multiply them by alpha of Case 12. Ratios between responses do not depend on alpha.

Inputs: data/cases/case12_*.json if present; otherwise the Changsha inputs listed below.
Output: results/sensitivity_changsha.json
Runtime: about 20 s with 8 processes (32 logical cores).
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tunnel_excavation.free_field import (MindlinFreeField, wff_rule, ground_below, base_depth, axis_free_field_heave)
from tunnel_excavation.ring import ring_response, earth_pressure
from tunnel_excavation.bedded_ring import bedded_ring_response
from tunnel_excavation.beam import subgrade_kD, shear_layer_Gp, pasternak_beam_fft_direct, displacement_beam_fft_direct
from tunnel_excavation.io import load_case, save_results, data_path

THETA = np.linspace(0, 2*np.pi, 144, endpoint=False)
DX = 0.5
X = np.arange(-600, 600, DX)                 # beam grid (m), periodic length 1200 m
N_GAUSS = 40
NO_SLIP = 1e8

# Changsha inputs (Yin et al. 2023). Ec and eta are assumed (Table 1 note).
DEFAULT_INPUTS = dict(L=89.0, B=52.8, He=10.5, gamma=19.7, nu=0.35, D=6.0, t=0.3, e=0.8, z0=19.6, Es=60e3, eta=0.7,
                       Ec=34.5e6, EI_L=7.8e7)


def baseline_inputs():
    """Baseline of the Discussion from the Case 12 file, or the default inputs when the file is not available."""
    try:
        case = load_case(12)
    except FileNotFoundError:
        return dict(DEFAULT_INPUTS), "default inputs; no Case 12 file"
    ex, tu, so = case["excavation"], case["tunnel"], case["soil"]
    p = dict(L=ex["L"], B=ex["B"], He=ex["He"], gamma=ex["gamma"], e=ex["e"], D=tu["D"], z0=tu["z0"], t=tu["t"],
             Ec=tu["Ec"], eta=tu["eta"], EI_L=tu["EI_L"], Es=so["Es"], nu=so["nu"])
    name = [n for n in sorted(os.listdir(data_path("cases"))) if n.startswith("case12_")][0]
    return p, "data/cases/" + name


def beam_heave(ff, p):
    """Pasternak beam on the periodic grid X: heave w and net upward soil force F_up (displacement input unless the rule is "force")."""
    D, Es, nu, EI_L = p["D"], p["Es"], p["nu"], p["EI_L"]
    k_D = subgrade_kD(Es, nu, D, EI_L)
    G_p = shear_layer_Gp(Es, nu, D)
    rule = wff_rule()
    if rule != "force":
        gb = ground_below(12)
        if gb.get("rigid_base_depth") is not None and rule in ("rigid", "ri20", "ri10"):
            # stratum at the baseline distance below the tunnel axis (DEFAULT_INPUTS z0), or at the
            # distance p["zb_below_axis"] (None: half-space) in the study of the thickness of the ground below the axis
            dz = p.get("zb_below_axis", gb["rigid_base_depth"] - DEFAULT_INPUTS["z0"])
            z_b = None if dz is None else p["z0"] + dz
        else:
            z_b = base_depth(ff, p["e"], p["z0"], gb, p["gamma"], rule)
        return displacement_beam_fft_direct(axis_free_field_heave(ff, X, p["e"], p["z0"], z_b), DX, EI_L, k_D, G_p)
    q_l = ff.sigma_z(X, np.full_like(X, p["e"]), np.full_like(X, p["z0"]))*D
    w = pasternak_beam_fft_direct(q_l, DX, EI_L, k_D, G_p)
    xi = 2*np.pi*np.fft.fftfreq(X.size, DX)
    w_xx = np.real(np.fft.ifft(-xi**2*np.fft.fft(w)))
    return w, q_l - (k_D*w - G_p*w_xx)


def station_response(p, x0=0.0, psi=0.0, bedded=False, curves=False):
    """Responses at station x0 per unit alpha (see the module docstring)."""
    ff = MindlinFreeField(p["L"], p["B"], p["He"], p["gamma"]*p["He"], p["nu"], p["Es"], n_gauss=N_GAUSS)
    c = dict(D=p["D"], e=p["e"], z0=p["z0"], nu=p["nu"])
    R = p["D"]/2
    EI_ring = p["eta"]*p["Ec"]*p["t"]**3/12
    if bedded:
        r = bedded_ring_response(ff, c, THETA, x0, p["Ec"], p["t"], EI_ring)
        dp = np.asarray(r["dp"])
        a0 = float(np.mean(dp))
    else:
        r = ring_response(ff, c, THETA, x0, p["Ec"], p["t"], EI_ring, psi=psi)
        q = earth_pressure(ff, c, THETA, x0, p["Ec"], p["t"], EI_ring, psi=psi)
        dp = np.asarray(q["dp"])
        a0 = float(q["dp0"])
    w, F_up = beam_heave(ff, p)
    w_axis = float(np.interp(x0, X, w))
    lift = float(r["u_r"][0])
    harmonics = [float(2*np.mean(dp*np.cos(n*THETA))) for n in range(13)]
    F = float(np.interp(x0, X, F_up))
    out = dict(a0=a0, a2=harmonics[2], a3plus=float(np.sqrt(sum(h**2 for h in harmonics[3:]))),
               F_up=F, a1=-F/(np.pi*R), Mmax=float(np.max(np.abs(r["M"]))), dDv=1e3*r["dDv"],
               w_axis=1e3*w_axis, lift=1e3*lift, w_crown=1e3*(w_axis + lift))
    if curves:
        out.update(dp=dp, M=np.asarray(r["M"]), u_r=1e3*np.asarray(r["u_r"]))
    return out


def run_task(task):
    group, label, value, p, kw = task
    out = station_response(p, **kw)
    return group, label, value, out


def build_tasks(P0):
    R0 = P0["D"]/2
    EIL0 = P0["EI_L"]
    sweeps = {
        "Es": [20e3, 40e3, 60e3, 90e3, 120e3],
        "nu": [0.25, 0.30, 0.35, 0.40, 0.45],
        "hc_He": [0.2, 0.4, (P0["z0"] - R0 - P0["He"])/P0["He"], 1.0, 1.5],
        "B": [13.2, 26.4, 52.8, 105.6],                       # B0/4 ... 2 B0
        "L": [22.25, 44.5, 89.0, 178.0],                      # L0/4 ... 2 L0
        "e": [0.0, 6.6, 13.2, 19.8, 26.4],                    # e/B = 0 ... 0.5
        "eta": [0.3, 0.5, 0.7, 1.0],
        "psi": [0.0, 0.3, 1.0, 3.0, 10.0, NO_SLIP],
        "EI_L": [0.25*EIL0, 0.5*EIL0, EIL0, 2*EIL0, 4*EIL0],
    }
    tasks = [("base", "full_slip", None, P0, dict(curves=True)),
             ("base", "no_slip", None, P0, dict(psi=NO_SLIP, curves=True)),
             ("base", "bedded", None, P0, dict(bedded=True, curves=True))]
    for name, values in sweeps.items():
        for v in values:
            p = dict(P0)
            kw = dict(curves=name in ("hc_He", "psi", "Es"))
            if name == "hc_He":
                p["z0"] = P0["He"]*(1 + v) + R0
            elif name == "psi":
                kw["psi"] = v
            else:
                p[name] = v
            tasks.append(("sweep", name, v, p, kw))
    for x0 in np.arange(0.0, 100.1, 5.0):
        tasks.append(("along", "full_slip", float(x0), P0, dict(x0=float(x0))))
        tasks.append(("along", "no_slip", float(x0), P0, dict(x0=float(x0), psi=NO_SLIP)))
    for Es in (5e3, 10e3, 20e3, 40e3, 80e3, 160e3, 320e3, 640e3):
        p = dict(P0, Es=Es)
        tasks.append(("flex", "full_slip", Es, p, {}))
        tasks.append(("flex", "no_slip", Es, p, dict(psi=NO_SLIP)))
        tasks.append(("flex", "bedded", Es, p, dict(bedded=True)))
    for Es in (30e3, 60e3, 120e3):
        for hr in (0.2, 0.4, 0.6, 1.0, 1.5):
            tasks.append(("crown", "full_slip", (Es, hr), dict(P0, Es=Es, z0=P0["He"]*(1 + hr) + R0), {}))
    # share of ring deformation against the thickness of the ground between the axis and the stiff stratum
    for dz in (3.0, 6.0, 12.0, 30.0, None):          # (z_b - z0)/D = 0.5 and larger
        for hr in (0.2, 0.4, 0.6, 1.0, 1.5):
            tasks.append(("crown_hb", "full_slip", (dz, hr), dict(P0, z0=P0["He"]*(1 + hr) + R0, zb_below_axis=dz), {}))
    return tasks


def main():
    start = time.time()
    P0, source = baseline_inputs()
    tasks = build_tasks(P0)
    with Pool(8) as pool:
        done = pool.map(run_task, tasks, chunksize=1)
    R0 = P0["D"]/2
    EI_ring0 = P0["eta"]*P0["Ec"]*P0["t"]**3/12
    res = dict(description="Responses per unit alpha at the Changsha baseline (Case 12) and parameter studies; "
                           "kPa, kN m/m, mm. Multiply by alpha for absolute values.",
               inputs=P0, input_source=source, theta_deg=np.degrees(THETA),
               base={}, sweeps={}, along=[], flex=[], crown=[], crown_hb=[])
    flex = {}
    along = {}
    for group, label, value, out in done:
        if group == "base":
            res["base"][label] = out
        elif group == "sweep":
            res["sweeps"].setdefault(label, []).append(dict(out, value=value))
        elif group == "along":
            along.setdefault(value, {})[label] = out
        elif group == "flex":
            flex.setdefault(value, {})[label] = out
        elif group == "crown":
            Es, hr = value
            res["crown"].append(dict(Es=Es, hc_He=hr, w_axis=out["w_axis"], lift=out["lift"], w_crown=out["w_crown"]))
        elif group == "crown_hb":
            dz, hr = value
            res["crown_hb"].append(dict(zb_below_axis=dz, hc_He=hr, w_axis=out["w_axis"], lift=out["lift"],
                                        w_crown=out["w_crown"]))
    for x0 in sorted(along):
        res["along"].append(dict(along[x0]["full_slip"], x=x0, a2_no_slip=along[x0]["no_slip"]["a2"],
                                 Mmax_no_slip=along[x0]["no_slip"]["Mmax"]))
    for Es in sorted(flex):
        res["flex"].append(dict(Es=Es, lam=Es*R0**3/EI_ring0, **{k: {q: flex[Es][k][q] for q in ("a0", "a2", "Mmax", "dDv")}
                                                               for k in ("full_slip", "no_slip", "bedded")}))
    res["runtime_s"] = time.time() - start
    path = save_results("sensitivity_changsha", res)
    print(f"{len(tasks)} runs, {res['runtime_s']:.1f} s -> {path}")
    b = res["base"]["full_slip"]
    print("baseline per unit alpha: a0 %.3f a2 %.3f Mmax %.3f dDv %.4f w_crown %.4f lift %.4f a1 %.5f"
          % (b["a0"], b["a2"], b["Mmax"], b["dDv"], b["w_crown"], b["lift"], b["a1"]))


if __name__ == "__main__":
    main()
