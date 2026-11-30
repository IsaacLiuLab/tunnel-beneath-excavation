"""Data of Fig. 12 and the numbers of the Discussion (response mechanisms at the Changsha baseline).

Paper items:
  Discussion, "Earth pressure and lining response"  variation of pressure, moment and convergence along the tunnel (Fig. 12(a)); a1 at
               the baseline center; flexibility range lambda = 2.5-318 (Eq. 34); the bedded ring model compared with the
               present solution (Figs. 12(b), 12(c)); sign change of a2 for no slip; Q_F (Eqs. 35-37) compared with the full solution
  Discussion, "Crown heave and interface slip"  difference between crown heave and tunnel-axis heave at the baseline
               center; ring deformation as a share of the crown heave over the analyzed range (Fig. 12(d))
  Conclusions  lower end of the change of the maximum bending moment from full slip to no slip (the upper end comes from the
               case comparisons)
  Fig. 12      (a) distributions along the tunnel; (b) a2 and (c) force ratios against lambda, with 1/Q_F (Eqs. 35-37) as a
               dotted line; (d) share of ring deformation in the crown heave (the plotted share is the
               radial crown displacement of all orders over the crown heave)
Absolute values (a1, the crown lift, Fig. 12(b)) use alpha of Case 12; all ratios are independent of alpha.
Q_F uses the radial springs of Eq. (33) (I = t^3/12 with the lining modulus Ec) and (EI)_r = eta Ec t^3/12.

Input: results/sensitivity_changsha.json, the alpha of Case 12 from results/changsha_heave.json
(data/cases/case12_changsha.json if not yet computed).
Output: results/response_mechanisms.json
Runtime: about 2 s.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tunnel_excavation.io import load_case, load_results, save_results
from tunnel_excavation.bedded_ring import vesic_radial_spring
from tunnel_excavation.moment_ratio import moment_ratio
from tunnel_excavation.plotting import plt, COLORS, FONT_SIZE, save

ALONG = [("a0", "Uniform component", COLORS["full_slip"], "-", "o"),
         ("a2", r"cos 2$\theta$ component", COLORS["blue"], (0, (5, 1.5)), "s"),
         ("Mmax", "Maximum moment", COLORS["green"], (0, (3, 1, 1, 1)), "^"),
         ("dDv", "Convergence", COLORS["purple"], ":", "D"),
         ("w_crown", "Crown heave", "0.35", "-", "v")]


def changsha_alpha():
    """alpha of Case 12 (Table 1): recomputed by scripts/analysis/changsha_heave.py, or the value stored in
    the case file when that result is not available. Returns (alpha, source)."""
    try:
        return load_results("changsha_heave")["case12_alpha"], "results/changsha_heave.json"
    except FileNotFoundError:
        return load_case(12)["derived"]["alpha"], "data/cases/case12_changsha.json (stored value)"


def closed_form_ratio(P0, Es):
    """Q_F (Eqs. 35-37) with the radial springs of Eq. (33): (full slip, no slip)."""
    EI_ring = P0["eta"]*P0["Ec"]*P0["t"]**3/12
    k_r = vesic_radial_spring(Es, P0["nu"], P0["D"], P0["Ec"], P0["t"]**3/12)
    return moment_ratio(EI_ring, P0["D"]/2, Es, P0["nu"], k_r)


def mechanism_numbers(S, alpha):
    P0 = S["inputs"]
    half = P0["L"]/2
    out = dict(alpha_case12=alpha)
    along = S["along"]
    x = np.array([r["x"] for r in along])
    ring_keys = ("a0", "a2", "Mmax", "dDv")
    rel = {k: np.array([r[k] for r in along])/along[0][k] for k in ring_keys}
    dev = np.max([np.abs(rel[k] - 1) for k in ring_keys], axis=0)
    within = x[:np.argmax(dev > 0.03)]                  # stations from the center before the first one beyond 3%
    out["along_within_3pct_x_over_half_length"] = within.max()/half
    out["along_max_deviation_up_to_within_pct"] = 100*dev[:within.size].max()
    out["along_first_station_beyond_3pct_x_over_half_length"] = x[within.size]/half
    end = {k: float(np.interp(half, x, rel[k])) for k in ring_keys}
    out["along_end_ratio_min"] = min(end.values())
    out["along_end_ratio_max"] = max(end.values())
    out.update({f"along_end_ratio_{k}": v for k, v in end.items()})
    base = S["base"]["full_slip"]
    out["baseline_a1_kPa"] = alpha*base["a1"]
    out["baseline_F_up_kN_per_m"] = alpha*base["F_up"]
    flex = S["flex"]
    lam = np.array([r["lam"] for r in flex])
    out["lambda_min"], out["lambda_max"] = lam.min(), lam.max()
    fs = {k: np.array([r["full_slip"][k] for r in flex]) for k in ("a0", "a2", "Mmax")}
    ns = {k: np.array([r["no_slip"][k] for r in flex]) for k in ("a0", "a2", "Mmax")}
    bd = {k: np.array([r["bedded"][k] for r in flex]) for k in ("a0", "a2", "Mmax")}
    a0_under = 100*(1 - bd["a0"]/fs["a0"])
    m_under = 100*(1 - bd["Mmax"]/fs["Mmax"])
    out.update(bedded_a0_underestimate_min_pct=a0_under.min(), bedded_a0_underestimate_max_pct=a0_under.max(),
               bedded_mmax_underestimate_min_pct=m_under.min(), bedded_mmax_underestimate_max_pct=m_under.max())
    k = np.argmax(ns["a2"] > 0)                          # first lambda with a positive no-slip a2
    s = ns["a2"][k - 1]/(ns["a2"][k - 1] - ns["a2"][k])
    out["no_slip_a2_sign_change_lambda"] = float(10**(np.log10(lam[k - 1]) + s*(np.log10(lam[k]) - np.log10(lam[k - 1]))))
    ratio_ns = ns["Mmax"]/fs["Mmax"]
    out.update(no_slip_mmax_ratio_min=ratio_ns.min(), no_slip_mmax_ratio_max=ratio_ns.max())
    q_fs, q_ns = closed_form_ratio(P0, np.array([r["Es"] for r in flex]))
    full_fs, full_ns = fs["Mmax"]/bd["Mmax"], ns["Mmax"]/bd["Mmax"]
    out["eq36_max_error_full_slip_pct"] = 100*np.max(np.abs(q_fs/full_fs - 1))
    out["eq36_max_error_no_slip_pct"] = 100*np.max(np.abs(q_ns/full_ns - 1))
    # Conclusions: change of the maximum moment from full slip to no slip in this analysis
    out["interface_mmax_change_flex_min_pct"] = 100*(1 - ratio_ns.max())
    out["interface_mmax_change_flex_max_pct"] = 100*(1 - ratio_ns.min())
    out["interface_mmax_change_baseline_pct"] = 100*(1 - S["base"]["no_slip"]["Mmax"]/base["Mmax"])
    out["baseline_crown_minus_axis_mm"] = alpha*base["lift"]
    share = np.array([r["lift"]/r["w_crown"] for r in S["crown"]])
    out["distortion_share_min_pct"], out["distortion_share_max_pct"] = 100*share.min(), 100*share.max()
    # share against the thickness of the ground between the tunnel axis and the stiff stratum (Es of Case 12)
    for r in S.get("crown_hb", []):
        tag = "halfspace" if r["zb_below_axis"] is None else f"{r['zb_below_axis']:g}m"
        out.setdefault(f"distortion_share_zb_{tag}_min_pct", 100.0)
        out.setdefault(f"distortion_share_zb_{tag}_max_pct", 0.0)
        s = 100*r["lift"]/r["w_crown"]
        out[f"distortion_share_zb_{tag}_min_pct"] = min(out[f"distortion_share_zb_{tag}_min_pct"], s)
        out[f"distortion_share_zb_{tag}_max_pct"] = max(out[f"distortion_share_zb_{tag}_max_pct"], s)
    out["baseline_distortion_share_pct"] = 100*base["lift"]/base["w_crown"]
    return out


def plot(S, alpha):
    P0 = S["inputs"]
    half = P0["L"]/2
    fig, axs = plt.subplots(2, 2, figsize=(6.5, 6.9), layout="constrained")
    a, b, c, d = axs.ravel()
    data = {}
    along = S["along"]
    x = np.array([r["x"] for r in along])/half
    a.axvspan(0, 1, color="0.92", zorder=0, lw=0)
    a.text(0.45, 0.4, "Excavation", ha="center", color="0.4")
    data["a_x_over_half_length"] = x
    for key, label, col, ls, mk in ALONG:
        v = np.array([r[key] for r in along])
        data[f"a_{key}"] = v/v[0]
        a.plot(x, v/v[0], c=col, ls=ls, lw=1.2, marker=mk, ms=4, mfc="white", mec=col, label=label, markevery=2)
    a.axhline(0, c="0.75", lw=0.6)
    a.set(xlim=(0, 2.25), ylim=(-0.15, 1.75), xlabel="Distance, $x/(L/2)$", ylabel="Response / center value")
    a.legend(loc="upper right", frameon=False, labelspacing=0.15, handlelength=2.0, fontsize=FONT_SIZE - 1)
    flex = S["flex"]
    lam = np.array([r["lam"] for r in flex])
    data["lambda"] = lam
    for label, key, col, ls, mk in (("Analytical, full slip", "full_slip", COLORS["full_slip"], "-", "v"),
                                    ("Analytical, no slip", "no_slip", COLORS["blue"], (0, (5, 1.5)), "^"),
                                    ("Bedded ring model", "bedded", "0.45", (0, (3, 1, 1, 1)), "D")):
        a2 = alpha*np.array([r[key]["a2"] for r in flex])
        data[f"b_a2_{key}_kPa"] = a2
        b.plot(lam, a2, c=col, ls=ls, lw=1.2, marker=mk, ms=4, mfc="white", mec=col, label=label)
    b.axhline(0, c="k", lw=0.6)
    b.set(xscale="log", ylim=(-45, 30), xlabel="Flexibility, $E_sR^3/(EI)_r$", ylabel=r"cos 2$\theta$ component, $a_2$ (kPa)")
    b.legend(loc="lower right", frameon=False, labelspacing=0.15, handlelength=2.0, fontsize=FONT_SIZE - 1)
    fs = {k: np.array([r["full_slip"][k] for r in flex]) for k in ("a0", "Mmax")}
    lam_line = np.logspace(np.log10(2), np.log10(400), 200)
    EI_ring = P0["eta"]*P0["Ec"]*P0["t"]**3/12
    q_fs, _ = closed_form_ratio(P0, lam_line*EI_ring/(P0["D"]/2)**3)
    series = [("Moment, bedded ring", np.array([r["bedded"]["Mmax"] for r in flex])/fs["Mmax"], dict(c="0.4", ls="-", marker="D")),
              ("Moment, no slip", np.array([r["no_slip"]["Mmax"] for r in flex])/fs["Mmax"],
               dict(c=COLORS["blue"], ls=(0, (5, 1.5)), marker="^")),
              ("Pressure, bedded ring", np.array([r["bedded"]["a0"] for r in flex])/fs["a0"],
               dict(c=COLORS["full_slip"], ls=":", marker="o"))]
    c.plot(lam, series[0][1], lw=1.2, ms=4, mfc="white", mec="0.4", label=series[0][0], **series[0][2])
    c.plot(lam_line, 1/q_fs, c="k", ls=(0, (1.5, 1.2)), lw=1.3, label=r"Moment, $1/Q_F$ (Eqs. 35-37)")
    for label, y, sty in series[1:]:
        c.plot(lam, y, lw=1.2, ms=4, mfc="white", mec=sty["c"], label=label, **sty)
    data.update(c_moment_bedded=series[0][1], c_moment_no_slip=series[1][1], c_pressure_bedded=series[2][1],
                c_eq36_lambda=lam_line, c_eq36_reciprocal_qf=1/q_fs)
    c.set(xscale="log", xlim=(2, 400), ylim=(0.3, 1.1), xlabel="Flexibility, $E_sR^3/(EI)_r$",
          ylabel="Response relative to full slip")
    c.legend(loc="lower left", frameon=False, labelspacing=0.15, handlelength=2.0, fontsize=FONT_SIZE - 1)
    for Es, col, ls, mk in ((30e3, COLORS["full_slip"], "-", "o"), (60e3, COLORS["blue"], (0, (5, 1.5)), "^"),
                            (120e3, COLORS["green"], (0, (3, 1, 1, 1)), "v")):
        rows = [r for r in S["crown"] if r["Es"] == Es]
        share = [r["lift"]/r["w_crown"] for r in rows]
        data[f"d_share_Es{Es/1e3:g}"] = share
        d.plot([r["hc_He"] for r in rows], share, c=col, ls=ls, lw=1.2, marker=mk, ms=4, mfc="white", mec=col,
               label=f"$E_s$ = {Es/1e3:g} MPa")
    data["d_hc_He"] = [r["hc_He"] for r in S["crown"] if r["Es"] == 30e3]
    d.set(ylim=(0.2, 0.58), xlabel="Relative depth, $h_c/H_e$", ylabel="Ring deformation / crown heave")
    d.legend(loc="lower right", frameon=False, labelspacing=0.15, handlelength=2.0, fontsize=FONT_SIZE - 1)
    for ax, letter in zip(axs.flat, "abcd"):
        ax.text(0.03, 0.97, f"({letter})", transform=ax.transAxes, ha="left", va="top", fontweight="bold", zorder=30)
        ax.tick_params(direction="in", top=True, right=True, which="both")
    save(fig)
    return data


def main():
    start = time.time()
    S = load_results("sensitivity_changsha")
    alpha, alpha_source = changsha_alpha()
    out = mechanism_numbers(S, alpha)
    out["alpha_source"] = alpha_source
    out["plotted"] = plot(S, alpha)
    out["runtime_s"] = time.time() - start
    path = save_results("response_mechanisms", out)
    for k, v in out.items():
        if isinstance(v, (float, np.floating)):
            print(f"{k:52s} {v:10.4f}")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
