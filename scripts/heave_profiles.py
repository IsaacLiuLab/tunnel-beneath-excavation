"""Fig. 8: heave of the tunnel, calculated (lines) and measured (symbols).

Panels
  (a) crown heave at Changsha (Yin et al. 2023), three stages, alpha derived from all stages
  (b) Shanghai Bund (Xu et al. 2025), tunnel heave; band: alpha interval at the source modulus; Winkler beam line
  (c) Huang et al. (2014) test 1 by stage and (d) tests 1-3 at He = 11 m, crown heave; bands: eta interval of huang_parameter_ranges.py
  (e) crown heave of Ng et al. (2015), CD68 and CD51 (data of results/ng_crown_heave.json, computed with Cases 3 and 4)
  (f) all heave readings above 10% of the stage maximum against the calculation, with the band 0.8-1.25
Inputs: results/changsha_heave.json, results/bund_heave.json, results/huang_tests.json, results/ng_crown_heave.json
(panel (e) and the Ng points of (f) are left empty if that file is missing).
Outputs: results/heave_profiles.json (plotted pairs of panel (f)). Run time: about 3 s.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tunnel_excavation.io import load_results, save_results, RESULTS
from tunnel_excavation.plotting import plt, COLORS, save
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple

STAGE_COLORS = ["#D62728", "#1F5FB4", "#2CA02C"]
STAGE_MARKERS = ["o", "^", "v"]
LINE_STYLES = ["-", (0, (5, 1.5)), (0, (3, 1.2, 1, 1.2))]
CROWN = r"Crown heave, $w_{\mathrm{crown}}$ (mm)"
ALONG = r"Distance along tunnel, $x$ (m)"


def heave_panel(ax, series, title, xlim, ylim, ylabel, bands=None, extra=None, xlabel=ALONG, ms=None):
    """series: [(x, w, readings, label)]; bands: [(low, high) or None]; extra: [(x, w, label, style)]."""
    handles, labels = [], []
    for i, (x, w, obs, lab) in enumerate(series):
        if bands and bands[i] is not None:
            ax.fill_between(x, bands[i][0], bands[i][1], color=STAGE_COLORS[i], alpha=0.16, lw=0, zorder=1)
        ax.plot(x, w, c=STAGE_COLORS[i], lw=1.5, ls=LINE_STYLES[i], zorder=4)
        o = np.asarray(obs)
        if o.size:
            inside = (o[:, 0] >= xlim[0]) & (o[:, 0] <= xlim[1])
            ax.plot(o[inside, 0], o[inside, 1], ls="none", marker=STAGE_MARKERS[i], ms=(ms or [5]*3)[i],
                    mfc=STAGE_COLORS[i], mec="k", mew=0.5, zorder=6, clip_on=False)
        handles.append((Line2D([], [], c=STAGE_COLORS[i], lw=1.5, ls=LINE_STYLES[i]),
                        Line2D([], [], ls="none", marker=STAGE_MARKERS[i], ms=(ms or [5]*3)[i], mfc=STAGE_COLORS[i],
                               mec="k", mew=0.5)))
        labels.append(lab)
    for x, w, lab, style in (extra or []):
        ax.plot(x, w, zorder=3, **style)
        handles.append(Line2D([], [], **style))
        labels.append(lab)
    ax.axhline(0, c="0.8", lw=0.6, zorder=0)
    ax.set(xlim=xlim, ylim=ylim, xlabel=xlabel, ylabel=ylabel)
    ax.set_title(title, loc="left", pad=4)
    ax.legend(handles, labels, loc="upper right", handlelength=2.6, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.5)},
              borderpad=0.6, labelspacing=0.3, frameon=False, borderaxespad=0.8)


def used(obs):
    obs = np.asarray(obs)
    return obs[obs[:, 1] > 0.1*obs[:, 1].max()]


def load_ng():
    """Crown heave of the Ng tests written by the Case 3 and 4 analysis, or None."""
    if not os.path.exists(os.path.join(RESULTS, "ng_crown_heave.json")):
        return None
    d = load_results("ng_crown_heave")
    out = {}
    for t in ("68", "51"):
        r = d["CD" + t]
        out[t] = (np.asarray(r["x"]), np.asarray(r["crown_heave"]), np.column_stack([r["measured_x"], r["measured"]]))
    return out


def main():
    t0 = time.time()
    cs = load_results("changsha_heave")
    bd = load_results("bund_heave")
    hu = load_results("huang_tests")
    ng = load_ng()
    fig, axs = plt.subplots(3, 2, figsize=(6.5, 7.5), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.05, w_pad=0.05)

    a = cs["alpha_all"]
    stages = ("1.5", "7.5", "10.5")
    heave_panel(axs[0, 0], [(cs["stages"][s]["x"], a*np.array(cs["stages"][s]["crown_alpha1"]), cs["observed"][s],
                             f"$H_e$ = {float(s):g} m") for s in stages],
                "(a) Changsha, field", (-100, 100), (-1, 12), CROWN)
    p = bd["profile"]
    heave_panel(axs[0, 1], [(p["x"], p["w"], bd["observed"], "$H_e$ = 11 m")], "(b) Shanghai Bund, field", (-80, 80), (-0.5, 12),
                r"Heave, $w$ (mm)", bands=[(p["band_low"], p["band_high"])],
                extra=[(p["x"], p["winkler"], "Winkler beam", dict(c="0.45", ls=(0, (3, 1.2, 1, 1.2)), lw=1.4))])
    P = hu["profiles"]
    s1 = (("test1_He3.8", "$H_e$ = 3.8 m"), ("test1_He7.1", "$H_e$ = 7.1 m"), ("test1_He11", "$H_e$ = 11 m"))
    heave_panel(axs[1, 0], [(P[s]["x"], P[s]["crown"], P[s]["measured"], lab) for s, lab in s1],
                "(c) Huang et al. (2014), test 1", (0, 50), (-1, 50), CROWN,
                bands=[(P[s]["band_low"], P[s]["band_high"]) for s, _ in s1])
    s2 = (("test1_He11", "Test 1"), ("test2_He11", "Test 2"), ("test3_He11", "Test 3"))
    heave_panel(axs[1, 1], [(P[s]["x"], P[s]["crown"], P[s]["measured"], lab) for s, lab in s2],
                "(d) Huang et al. (2014), $H_e$ = 11 m", (0, 50), (-1, 50), CROWN,
                bands=[(P[s]["band_low"], P[s]["band_high"]) for s, _ in s2])
    if ng is not None:
        heave_panel(axs[2, 0], [(ng[t][0], ng[t][1], ng[t][2], f"CD{t}") for t in ("68", "51")],
                    "(e) Ng et al. (2015), $H_e$ = 9 m", (0, 40), (-0.5, 16), CROWN,
                    xlabel=r"Distance from center, $x$ (m)", ms=[8, 5])
    else:
        ax = axs[2, 0]
        ax.set(xlim=(0, 40), ylim=(-0.5, 16), xlabel=r"Distance from center, $x$ (m)", ylabel=CROWN)
        ax.set_title("(e) Ng et al. (2015), $H_e$ = 9 m", loc="left", pad=4)
        ax.text(20, 8, "results/ng_crown_heave.json\nnot available", ha="center", va="center", color="0.4")

    # (f) every reading above 10% of its stage maximum
    pairs = {}
    m, c = [], []
    for s in stages:
        o = used(cs["observed"][s])
        m += list(o[:, 1])
        c += list(a*np.interp(o[:, 0], cs["stages"][s]["x"], cs["stages"][s]["crown_alpha1"]))
    pairs["Changsha"] = (m, c)
    o = used(bd["observed"])
    pairs["Bund"] = (list(o[:, 1]), list(np.interp(o[:, 0], p["x"], p["w"])))
    m, c = [], []
    for s in ("test1_He3.8", "test1_He7.1", "test1_He11", "test2_He11", "test3_He11"):
        o = used(P[s]["measured"])
        m += list(o[:, 1])
        c += list(np.interp(o[:, 0], P[s]["x"], P[s]["crown"]))
    pairs["Huang"] = (m, c)
    if ng is not None:
        m, c = [], []
        for t in ("68", "51"):
            o = used(ng[t][2])
            m += list(o[:, 1])
            c += list(np.interp(o[:, 0], ng[t][0], ng[t][1]))
        pairs["Ng"] = (m, c)
    ax = axs[2, 1]
    lim = (0.3, 100)
    ax.fill_between(lim, [lim[0]*0.8, lim[1]*0.8], [lim[0]*1.25, lim[1]*1.25], color="0.88", lw=0, zorder=0)
    ax.plot(lim, lim, c="k", lw=0.9, zorder=1)
    handles, labels = [], []
    for i, (lab, (m, c)) in enumerate(pairs.items()):
        m, c = np.array(m), np.array(c)
        ok = c > 0
        mk, col = ("o", "^", "s", "D")[i], ("#D62728", "#1F5FB4", "#2CA02C", "#8C4FB0")[i]
        ax.plot(m[ok], c[ok], ls="none", marker=mk, ms=4.5, mfc=col, mec="k", mew=0.4, zorder=3)
        handles.append(Line2D([], [], ls="none", marker=mk, ms=4.5, mfc=col, mec="k", mew=0.4))
        labels.append(lab)
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="Measured heave (mm)", ylabel="Computed heave (mm)")
    ax.set_aspect("equal")
    ax.set_title("(f) All heave readings", loc="left", pad=4)
    ax.legend(handles, labels, loc="upper left", handletextpad=0.3, labelspacing=0.3, frameon=False, borderaxespad=0.8)
    save(fig)

    res = dict(pairs={k: dict(measured=v[0], computed=v[1]) for k, v in pairs.items()},
               ng_panel_available=ng is not None, runtime_s=time.time() - t0)
    for k, (m, c) in pairs.items():
        r = np.log(np.array(c)/np.array(m))
        res[f"fig6f_{k.lower()}_n"] = len(m)
        res[f"fig6f_{k.lower()}_within_0p8_1p25_pct"] = float(100*np.mean((r >= np.log(0.8)) & (r <= np.log(1.25))))
    save_results("heave_profiles", res)
    print(f"({res['runtime_s']:.1f} s)")


if __name__ == "__main__":
    main()
