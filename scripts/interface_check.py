"""Normal stress at the soil-lining interface and shear stress required for no slip after excavation.

Quoted in the Discussion ("Crown heave and interface slip"): the check covers all cases calculated with the
half-space free field (Cases 1, 3-7, 11-18; 17 records for 14 cases, Cases 14, 15 and 17 with two tunnels or two moduli):
normal stress compressive in all cases; the no-slip shear exceeds the capacity in Cases 3, 4, 5, 11, 12, 13, 14, 15, 16 and 17;
the share of the perimeter where it does so is 46%-92%. Not included: Case 2 (tunnel beneath the wall) and Cases 8-10 (free
field of the model box). For each record: phi, K_geo, water table, min sigma_n/sigma_n0 (full slip), max no-slip shear (kPa),
max shear/capacity (no slip, capacity sigma_n' tan(2 phi/3)).

Method: excavation-induced increments at the excavation center at the final stage (alpha of Table 1, not larger than 1; Zheng
with the wall friction beta = 0.5 of Table 1; Cases 3 and 4 without wall friction, as in the Discussion) superimposed on geostatic stresses:
sigma_v0 = gamma z, sigma_h0 = K_geo sigma_v0' + u, K_geo = 1 - sin phi, water table at the ground surface for the saturated
cases, no initial interface shear; sigma_n0 = sigma_v0 cos^2 theta + sigma_h0 sin^2 theta. Increments: orders n = 0 and
n >= 2 of Eq. (23) (no n = 1 order), full slip (psi = 0) for the normal stress and no slip (psi = 1e8, Eq. 21) for the shear.
Added records: Case 11 (dry, phi = 30 deg assumed, alpha = 1); Case 14 (two tunnels, cast-iron lining with t = EA/Ec and
(EI)_r = eta EI_ring, water table at the ground surface, phi = 30 deg assumed); Case 15 (stage 4, section x0 = 10 m, two
tunnels); Case 16; Case 17 (q = 298.05 kPa of the source, unit weight q/He for the geostatic stress, Es = 52 and 78 MPa);
phi = 30 deg assumed for Cases 11 and 14-17.
Inputs: data/cases/case01, 03-07, 11-18; results/accuracy_statistics.json (alpha of each case), results/huang_tests.json
(Huang moduli), results/changsha_heave.json. Case 13 enters with alpha = 1 (the bound alpha <= 1).
Outputs: results/interface_check.json and .csv. Run time: about 1 min.
"""
import csv
import json
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tunnel_excavation.io import load_case, load_results, save_results, RESULTS
from tunnel_excavation.free_field import MindlinFreeField, wall_friction_field
from tunnel_excavation.ring import earth_pressure

THETA = np.linspace(0, 2*np.pi, 144, endpoint=False)
GAMMA_W = 9.81
N_GAUSS = 40
PSI_NO_SLIP = 1e8
ALPHA_MAX = 1.0        # alpha is not larger than 1


def geostatic(c, gamma, K_geo, saturated):
    """Total and effective initial normal stress on the lining (compression positive, kPa)."""
    z = c["z0"] - c["D"]/2*np.cos(THETA)
    u = GAMMA_W*z if saturated else 0.0*z
    sv = gamma*z
    sh = K_geo*(sv - u) + u
    sn = sv*np.cos(THETA)**2 + sh*np.sin(THETA)**2
    return sn, sn - u


def increments(rec, psi):
    """Change in earth pressure and interface shear (alpha = 1, plus beta x wall friction) at the excavation center."""
    c = rec["c"]
    q = rec["q"] if rec.get("q") is not None else c["gamma"]*c["He"]
    ff = MindlinFreeField(c["L"], c["B"], c["He"], q, c["nu"], rec["E"], n_gauss=N_GAUSS)
    EIr = rec["EIr"] if rec.get("EIr") is not None else rec["eta"]*rec["Ec"]*rec["t"]**3/12
    r = earth_pressure(ff, c, THETA, rec["x0"], rec["Ec"], rec["t"], EIr, psi=psi)
    dp, tau = r["dp"], r["tau"]
    if rec.get("beta"):
        w = rec["wall"]
        W = wall_friction_field(c["L"], c["B"], c["He"], w["toe_depth"], c["gamma"], w["K_w"], w["phi_cs_deg"], c["nu"], rec["E"],
                                strip_width=w["strip_width"], slice_height=w["slice_height"])
        rw = earth_pressure(W, c, THETA, rec["x0"], rec["Ec"], rec["t"], EIr, psi=psi)
        dp, tau = dp + rec["beta"]*rw["dp"], tau + rec["beta"]*rw["tau"]
    return dp, tau


def record(case, name, alpha, E, phi, saturated, x0=0.0, Ec=None, t=None, eta=None, beta=0.0, He=None):
    ex, tu, so = case["excavation"], case["tunnel"], case["soil"]
    He = ex["He"] if He is None else He
    c = dict(L=ex["L"], B=ex["B"], He=He, gamma=ex["gamma"], nu=so["nu"], D=tu["D"], z0=tu["z0"], e=ex["e"])
    return dict(name=name, case=case["case"], c=c, alpha=alpha, E=E, phi=phi, saturated=saturated, x0=x0, beta=beta,
                Ec=tu["Ec"] if Ec is None else Ec, t=tu["t"] if t is None else t, eta=tu["eta"] if eta is None else eta,
                wall=case.get("wall"))


def records():
    out = []
    alpha = {int(k): min(v, ALPHA_MAX) for k, v in load_results("accuracy_statistics")["alpha"].items()}
    z = load_case(1)
    out.append(record(z, "Zheng et al. (2010), Test A", alpha[1], z["derived"]["Es"], z["soil"]["phi_cs_deg"],
                      False, x0=z["sections"]["A"], beta=z["derived"]["beta"]))
    for n, lab in ((3, "CD68"), (4, "CD51")):
        cs = load_case(n)
        out.append(record(cs, f"Ng et al. (2015), {lab}", alpha[n], cs["soil"]["Es"], cs["soil"]["phi_cs_deg"], False))
    hu = load_results("huang_tests")
    for t, n in (("1", 5), ("2", 6), ("3", 7)):
        cs = load_case(n)
        out.append(record(cs, f"Huang et al. (2014), test {t}", min(hu["alpha"], ALPHA_MAX), hu["Es_kPa"][t]["11"],
                          cs["interface_check"]["phi_deg"], True, eta=hu["eta"]))
    cs = load_case(12)
    out.append(record(cs, "Changsha (Yin et al. 2023)", min(load_results("changsha_heave")["alpha_all"], ALPHA_MAX), cs["soil"]["Es"],
                      cs["interface_check"]["phi_deg"], True))
    cs = load_case(13)
    out.append(record(cs, "Shanghai Bund (Xu et al. 2025)", alpha[13], cs["soil"]["Es"],
                      cs["interface_check"]["phi_deg"], True))
    cs = load_case(18)
    out.append(record(cs, "Hangzhou (Wei 2013)", alpha[18], cs["soil"]["Es"], 25.0, True))   # phi = 25 deg assumed (note a)
    # cases calculated with the half-space free field; phi = 30 deg assumed
    cs = load_case(11)
    out.append(record(cs, "Yao et al. (2018)", 1.0, cs["soil"]["Es"], 30.0, False))
    cs = load_case(14)
    el, tu = cs["elevations"], cs["tunnel"]
    He, z0 = el["ground"] - el["base"], el["ground"] - el["axis"]
    for tunnel, e in cs["excavation"]["e"].items():
        r = record(cs, f"Toronto {tunnel}", alpha[14], cs["soil"]["Es"], 30.0, True, Ec=tu["Ec"], t=tu["EA"]/tu["Ec"],
                   eta=tu["eta"], He=He)
        r["c"]["z0"], r["c"]["e"] = z0, e
        r["EIr"] = tu["eta"]*tu["EI_ring"]
        out.append(r)
    cs = load_case(15)
    for tunnel, e in cs["excavation"]["e"].items():
        r = record(cs, f"Gangxia {tunnel}", alpha[15], cs["soil"]["Es"], 30.0, True, x0=cs["excavation"]["x0"],
                   He=cs["excavation"]["stages"]["stage 4"])
        r["c"]["e"] = e
        out.append(r)
    cs = load_case(16)
    out.append(record(cs, "Suzhou", alpha[16], cs["soil"]["Es"], 30.0, True, x0=cs["excavation"]["x0"]))
    cs = load_case(17)
    ex = cs["excavation"]
    for Es in (52000.0, 78000.0):
        cs2 = json.loads(json.dumps(cs))
        cs2["excavation"]["gamma"] = ex["q"]/ex["He"]                      # unit weight for the geostatic stress
        r = record(cs2, f"Guimiao Road Es {Es/1e3:.0f}", alpha[17], Es, 30.0, True, x0=ex["x0"])
        r["q"] = ex["q"]
        out.append(r)
    return out


def main():
    t0 = time.time()
    rows = []
    for rec in records():
        K_geo = 1 - np.sin(np.radians(rec["phi"]))
        dp_fs, _ = increments(rec, 0.0)
        dp_ns, tau_ns = increments(rec, PSI_NO_SLIP)
        a = rec["alpha"]
        sn0, sn0_eff = geostatic(rec["c"], rec["c"]["gamma"], K_geo, rec["saturated"])
        capacity = np.maximum((sn0_eff + a*dp_ns)*np.tan(np.radians(2*rec["phi"]/3)), 1e-9)
        # Diagnostics: where the ratio peaks, the effective normal stress there, and the share of the perimeter
        # where the no-slip shear exceeds the capacity. A ratio far above 1 means that the effective normal stress of
        # the no-slip state is close to zero at that point, not that the shear is large.
        ratio_theta = np.abs(a*tau_ns)/capacity
        i_max = int(np.argmax(ratio_theta))
        sn_eff_ns = sn0_eff + a*dp_ns
        sn_eff_fs = sn0_eff + a*dp_fs
        diag = dict(theta_of_max_ratio_deg=float(np.degrees(THETA[i_max])), sigma_n_eff_no_slip_at_max_kPa=float(sn_eff_ns[i_max]),
                    sigma_n_eff_initial_at_max_kPa=float(sn0_eff[i_max]), shear_no_slip_at_max_kPa=float(abs(a*tau_ns[i_max])),
                    min_sigma_n_eff_no_slip_kPa=float(sn_eff_ns.min()), min_sigma_n_eff_full_slip_kPa=float(sn_eff_fs.min()),
                    min_sigma_n_eff_ratio_full_slip=float((sn_eff_fs/sn0_eff).min()),
                    perimeter_share_shear_exceeds_capacity=float(np.mean(ratio_theta > 1.0)),
                    median_shear_over_capacity=float(np.median(ratio_theta)))
        rows.append(dict(record=rec["name"], case=rec["case"], phi_deg=rec["phi"], K_geo=K_geo,
                         water_table="surface" if rec["saturated"] else "dry", alpha=a,
                         min_sigma_n_ratio=float(((sn0 + a*dp_fs)/sn0).min()),
                         min_sigma_n_kPa=float((sn0 + a*dp_fs).min()),
                         max_no_slip_shear_kPa=float(np.abs(a*tau_ns).max()),
                         max_shear_over_capacity=float((np.abs(a*tau_ns)/capacity).max()), **diag))
    ratios = [r["max_shear_over_capacity"] for r in rows]
    res = dict(rows=rows,
               interface_n_records=len(rows),
               interface_min_sigma_n_ratio_min=min(r["min_sigma_n_ratio"] for r in rows),
               interface_all_compressive=bool(all(r["min_sigma_n_kPa"] > 0 for r in rows)),
               interface_n_records_shear_exceeds_capacity=int(sum(v > 1 for v in ratios)),
               interface_max_shear_over_capacity_max=max(ratios),
               interface_min_sigma_n_eff_no_slip_min_kPa=min(r["min_sigma_n_eff_no_slip_kPa"] for r in rows),
               interface_all_effective_compressive_full_slip=bool(all(r["min_sigma_n_eff_full_slip_kPa"] > 0 for r in rows)),
               interface_perimeter_share_exceeds_max=max(r["perimeter_share_shear_exceeds_capacity"] for r in rows))
    keys = {1: "case01_zheng", 3: "case03_ng_cd68", 4: "case04_ng_cd51", 5: "case05_huang1", 6: "case06_huang2", 7: "case07_huang3",
            12: "case12_changsha", 13: "case13_bund", 18: "case18_hangzhou"}
    by_case = {}
    for r in rows:
        b = by_case.setdefault(r["case"], dict(min_sigma_n_ratio=9.0, perimeter_share=0.0, max_shear_over_capacity=0.0))
        b["min_sigma_n_ratio"] = min(b["min_sigma_n_ratio"], r["min_sigma_n_ratio"])
        b["perimeter_share"] = max(b["perimeter_share"], r["perimeter_share_shear_exceeds_capacity"])
        b["max_shear_over_capacity"] = max(b["max_shear_over_capacity"], r["max_shear_over_capacity"])
    exceed = sorted(k for k, b in by_case.items() if b["max_shear_over_capacity"] > 1)
    shares = [by_case[k]["perimeter_share"] for k in exceed]
    res.update(by_case=by_case, interface_n_cases=len(by_case), interface_cases=sorted(by_case),
               interface_min_sigma_n_ratio=min(b["min_sigma_n_ratio"] for b in by_case.values()),
               interface_case_of_min_ratio=min(by_case, key=lambda c: by_case[c]["min_sigma_n_ratio"]),
               interface_cases_shear_exceeds_capacity=exceed,
               interface_perimeter_share_range=[min(shares), max(shares)] if shares else None)
    for r in rows:
        k = keys.get(r["case"]) if r["case"] in keys else f"case{r['case']:02d}_" + re.sub(r"[^a-z0-9]+", "_", r["record"].lower()).strip("_")
        res[f"interface_{k}_K_geo"] = r["K_geo"]
        res[f"interface_{k}_min_sigma_n_ratio"] = r["min_sigma_n_ratio"]
        res[f"interface_{k}_max_no_slip_shear_kPa"] = r["max_no_slip_shear_kPa"]
        res[f"interface_{k}_max_shear_over_capacity"] = r["max_shear_over_capacity"]
    res["runtime_s"] = time.time() - t0
    save_results("interface_check", res)
    with open(os.path.join(RESULTS, "interface_check.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["record", "phi_deg", "K_geo", "water_table", "min_sigma_n_over_sigma_n0", "max_no_slip_shear_kPa",
                    "max_shear_over_capacity"])
        for r in rows:
            w.writerow([r["record"], f"{r['phi_deg']:g}", f"{r['K_geo']:.2f}", r["water_table"], f"{r['min_sigma_n_ratio']:.2f}",
                        f"{r['max_no_slip_shear_kPa']:.0f}", f"{r['max_shear_over_capacity']:.2f}"])
    for r in rows:
        print(f"{r['record']:45s} {r['phi_deg']:4.0f} {r['K_geo']:.2f} {r['water_table']:8s} {r['min_sigma_n_ratio']:.3f} "
              f"{r['max_no_slip_shear_kPa']:6.2f} {r['max_shear_over_capacity']:.3f}")
    print(f"cases {res['interface_cases']}; shear exceeds capacity in {res['interface_cases_shear_exceeds_capacity']}; perimeter share "
          f"{res['interface_perimeter_share_range']}")
    print(f"min ratio {res['interface_min_sigma_n_ratio_min']:.3f}; {res['interface_n_records_shear_exceeds_capacity']} records exceed; "
          f"max {res['interface_max_shear_over_capacity_max']:.2f}; {res['runtime_s']:.0f} s")


if __name__ == "__main__":
    main()
