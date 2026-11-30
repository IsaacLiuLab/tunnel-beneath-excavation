"""Huang et al. (2014) centrifuge tests 1-3 (Cases 5-7): alpha, bending moments and crown heave.

Paper items reproduced
  Table 1   Cases 5-7: alpha, k_HS = 1 (hardening-soil relation of the source, unscaled), eta = 0.70 (source value), Es
  Table 2   Cases 5-7: M2 and w_crown, measured and full slip, r
  "Bending moment and convergence"  calculated and measured moment amplitudes; reduction of the moments by no slip;
            bedded ring model relative to the measured amplitude
  "Tunnel heave"  final center crown heave, calculated and measured; ring distortion as a share of the crown heave (test 1)
  Fig. 6(b)-(d) and Fig. 8(c), (d) data (bands: full slip over the eta interval of huang_parameter_ranges.py, alpha derived again for each eta, at most 1)
Inputs: data/cases/case05-07, data/measured/huang2014_*.csv
Outputs: results/huang_tests.json (curves of Fig. 8(c), (d) included), results/huang_moments.json (Fig. 6(b)-(d)).
alpha ("Cases and parameters"): one value for the three tests, derived from the measured moment amplitudes (9 values) and the
crown heave readings above 10% of the series maximum (20 values) as the geometric mean of the ratios measured/calculated, with
equal weight for the two response types.
Requires results/huang_parameter_ranges.json (run analysis/huang_parameter_ranges.py first): its eta interval gives the bands.
Run time: about 45 s with 7 processes.
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tunnel_excavation.io import load_results, save_results
from tunnel_excavation.measured_responses import ratio_stats
import huang_model as H

K_HS = 1.0                                # hardening-soil relation of the source, unscaled
K_SCAN = (K_HS,)
K_BAND = K_HS
ETA = 0.70                                # ring rigidity ratio of the source
ZETA = 0.17                               # longitudinal rigidity ratio of the source


def run(args):
    k, eta, zeta, cs, E_HS = args
    return (k, eta), H.evaluate(k, eta, zeta, cs=cs, E_HS=E_HS, curves=True)


def envelope(curves):
    a = np.array(curves)
    return a.min(0), a.max(0)


def main():
    t0 = time.time()
    cs = H.cases()
    ranges = load_results("huang_parameter_ranges")
    # eta interval of huang_parameter_ranges.py (ends rounded to four decimals), bands of Figs. 8 and 10
    ETA_BAND = (float(f"{ranges['huang_eta_interval_min']:.4f}"), ETA, float(f"{ranges['huang_eta_interval_max']:.4f}"))
    E_HS = H.stage_moduli(cs, 1.0)
    a2_meas = H.measured_a2()
    heave_meas = H.measured_heave()
    jobs = [(k, ETA, ZETA, cs, E_HS) for k in K_SCAN] + [(K_BAND, e, ZETA, cs, E_HS) for e in ETA_BAND if (K_BAND, e) not in [(k, ETA) for k in K_SCAN]]
    with Pool(min(len(jobs), 8)) as pool:
        ev = dict(pool.map(run, jobs))

    # k_HS: largest scale with alpha <= 1 (only alpha/Es is identified); a single value is used
    scan = []
    for k in K_SCAN:
        lm, lh = H.residuals(ev[(k, ETA)], a2_meas, heave_meas)
        a, la = H.derive_alpha(lm, lh)
        scan.append(dict(k=k, alpha=a, mismatch=H.mismatch(lm, lh, la)))
    k_HS = max(s["k"] for s in scan if s["alpha"] <= 1.0)
    best = ev[(k_HS, ETA)]
    lm, lh = H.residuals(best, a2_meas, heave_meas)
    alpha, la = H.derive_alpha(lm, lh)
    E = {t: {He: k_HS*E_HS[t][He] for He in H.STAGES} for t in H.TESTS}

    # moments at alpha of the case: full slip, no slip and bedded ring model (He = 11 m)
    res = dict(k_HS=k_HS, eta=ETA, zeta=ZETA, alpha=alpha, k_scan=scan,
               Es_kPa={t: {f"{He:g}": E[t][He] for He in H.STAGES} for t in H.TESTS},
               Es_HS_kPa={t: {f"{He:g}": E_HS[t][He] for He in H.STAGES} for t in H.TESTS},
               moment_stats=ratio_stats(lm + la), heave_stats=ratio_stats(lh + la), all_stats=ratio_stats(np.r_[lm, lh] + la),
               measured_a2=a2_meas)
    curves = {}
    for t in H.TESTS:
        ns = H.moments(cs[t], E[t], ETA, "no_slip")[11.0]
        bd = H.moments(cs[t], E[t], ETA, "bedded")[11.0]
        curves[t] = dict(full_slip=alpha*best["M11"][t], no_slip=alpha*ns, bedded=alpha*bd)

    # bands: eta interval, alpha derived again for each eta and capped at 1
    band_alpha, M_band, prof_band = [], {t: [] for t in H.TESTS}, {s: [] for s in H.SERIES}
    for e in ETA_BAND:
        lm_e, lh_e = H.residuals(ev[(K_BAND, e)], a2_meas, heave_meas)
        a_e = min(H.derive_alpha(lm_e, lh_e)[0], 1.0)
        band_alpha.append(a_e)
        for t in H.TESTS:
            M_band[t].append(a_e*ev[(K_BAND, e)]["M11"][t])
        for s in H.SERIES:
            prof_band[s].append(a_e*ev[(K_BAND, e)]["profiles"][s]["crown"])
    res["band_eta"], res["band_alpha"] = list(ETA_BAND), band_alpha

    # Table 2, "Bending moment and convergence" and "Tunnel heave"
    mm = H.measured_moments()
    heave_all = H.measured_heave(all_points=True)
    for t, case_no in H.CASE_OF_TEST.items():
        c = f"case{case_no:02d}"
        fs, ns, bd = curves[t]["full_slip"], curves[t]["no_slip"], curves[t]["bedded"]
        m2 = a2_meas[t][2]
        res[f"{c}_M2_measured"] = m2
        res[f"{c}_M2_full_slip"] = H.moment_a2(fs)                      # five-point cosine series, as the measured amplitude
        res[f"{c}_M2_full_slip_fourier"] = H.fourier_a2(fs)
        res[f"{c}_M2_no_slip"] = H.moment_a2(ns)
        res[f"{c}_M2_bedded"] = H.fourier_a2(bd)
        res[f"{c}_M2_r"] = res[f"{c}_M2_full_slip"]/m2
        res[f"{c}_no_slip_reduction_pct"] = 100*(1 - H.moment_a2(ns)/H.moment_a2(fs))
        res[f"{c}_bedded_over_measured"] = H.fourier_a2(bd)/m2
        res[f"{c}_M2_by_stage_full_slip"] = [alpha*v for v in best["a2"][t]]
        p = best["profiles"][f"test{t}_He11"]
        wc, wa = alpha*p["crown"][0], alpha*p["axis"][0]
        wm = float(heave_all[f"test{t}_He11"][0, 1])                     # reading at the excavation center
        res[f"{c}_crown_heave_measured"] = wm
        res[f"{c}_crown_heave_full_slip"] = wc
        res[f"{c}_axis_heave_full_slip"] = wa
        res[f"{c}_crown_heave_r"] = wc/wm
        tu = cs[t]["tunnel"]
        res[f"{c}_clearance_below_base_over_D"] = (tu["z0"] - tu["D"]/2 - cs[t]["excavation"]["He"])/tu["D"]
    res["case05_ring_distortion_share_of_crown_heave_pct"] = 100*(1 - res["case05_axis_heave_full_slip"]/res["case05_crown_heave_full_slip"])
    res["huang_no_slip_reduction_min_pct"] = min(res[f"case{n:02d}_no_slip_reduction_pct"] for n in (5, 6, 7))
    res["huang_no_slip_reduction_max_pct"] = max(res[f"case{n:02d}_no_slip_reduction_pct"] for n in (5, 6, 7))
    res["huang_bedded_over_measured_min"] = min(res[f"case{n:02d}_bedded_over_measured"] for n in (5, 6, 7))
    res["huang_bedded_over_measured_max"] = max(res[f"case{n:02d}_bedded_over_measured"] for n in (5, 6, 7))
    Es_all = [E[t][He] for t in H.TESTS for He in H.STAGES]
    res["huang_Es_min_MPa"], res["huang_Es_max_MPa"] = min(Es_all)/1e3, max(Es_all)/1e3
    res["case05_07_alpha"] = alpha

    # curves for Figs. 6 and 8
    res["profiles"] = {}
    for s in H.SERIES:
        p = best["profiles"][s]
        lo, hi = envelope(prof_band[s])
        res["profiles"][s] = dict(x=p["x"][::2], crown=alpha*p["crown"][::2], axis=alpha*p["axis"][::2],
                                  band_low=lo[::2], band_high=hi[::2], measured=heave_all[s])
    res["runtime_s"] = time.time() - t0
    save_results("huang_tests", res)

    fig4 = {"theta_deg": np.degrees(H.THETA), "He": 11.0, "alpha": alpha, "tests": {}}
    for t in H.TESTS:
        lo, hi = envelope(M_band[t])
        th, mv = mm[t][11.0]
        fig4["tests"][t] = dict(full_slip=curves[t]["full_slip"], no_slip=curves[t]["no_slip"], bedded=curves[t]["bedded"],
                                band_low=lo, band_high=hi, measured_theta_deg=th, measured=mv)
    save_results("huang_moments", fig4)
    print(f"Huang: k_HS {k_HS}, alpha {alpha:.4f}; M2 full slip " +
          ", ".join(f"{res[f'case{n:02d}_M2_full_slip']:.1f}" for n in (5, 6, 7)) +
          "; crown heave " + ", ".join(f"{res[f'case{n:02d}_crown_heave_full_slip']:.2f}" for n in (5, 6, 7)) +
          f"; {res['runtime_s']:.0f} s")


if __name__ == "__main__":
    main()
