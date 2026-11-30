"""Fig. 9: calculations with alpha derived from other measurements of the same case ("Consistency across stages and response types").

(a) Crown heave at Changsha (Case 12), stages 1 and 2 predicted with alpha derived from stage 3 (data of
    scripts/analysis/changsha_heave.py); (b) bending moment and (c) vertical convergence of Zheng et al. (2010) Test A
    with alpha and Es derived from the earth pressure (zheng_pressure_only.py); (d) test CD51 of Ng et al. (2015) with the
    alpha of CD68 (ng_convergence.py). Lines: predictions; symbols: measurements.

Input: results/changsha_heave.json, results/zheng_pressure_only.json, results/case01_zheng_test_a.json,
       results/ng_convergence.json.
Output: results/alpha_from_other_measurements.json (plotted data).
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tunnel_excavation import io
from tunnel_excavation.plotting import plt, panel_title, save
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple

RED, BLUE, GREEN, GRAY = "#D62728", "#1F5FB4", "#2CA02C", "0.5"
PAIR = {tuple: HandlerTuple(ndivide=None, pad=0.5)}


def pair(color, marker, ls="-"):
    return (Line2D([], [], c=color, lw=1.5, ls=ls), Line2D([], [], ls="none", marker=marker, ms=5.5, mfc=color, mec="k", mew=0.5))


def main():
    t0 = time.time()
    po = io.load_results("zheng_pressure_only")
    c1 = io.load_results("case01_zheng_test_a")
    ng = io.load_results("ng_convergence")
    data = {}
    fig, axs = plt.subplots(2, 2, figsize=(6.5, 6.4), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.06, w_pad=0.06)

    # (a) Changsha
    ax = axs[0, 0]
    path_cs = os.path.join(io.RESULTS, "changsha_heave.json")
    if os.path.exists(path_cs):
        cs = io.load_results("changsha_heave")
        a = cs["alpha_final"]
        hh, ll = [], []
        for i, (st, lab, ls, col, mk) in enumerate((("1.5", "Stage 1", "-", RED, "o"), ("7.5", "Stage 2", "-", BLUE, "^"),
                                                    ("10.5", "Stage 3 (alpha)", (0, (5, 1.5)), GRAY, "s"))):
            s = cs["stages"][st]
            w = a*np.array(s["crown_alpha1"])
            ax.plot(s["x"], w, c=col, lw=1.5, ls=ls)
            o = np.array(cs["observed"][st])
            ax.plot(o[:, 0], o[:, 1], ls="none", marker=mk, ms=5, mfc=col, mec="k", mew=0.5)
            hh.append(pair(col, mk, ls))
            ll.append(lab)
            data[f"changsha_{st}"] = dict(x=s["x"], crown_heave=w, observed=o)
        data["changsha_alpha_final"] = a
        ax.legend(hh, ll, loc="upper left", handler_map=PAIR, handlelength=2.6, frameon=False, borderaxespad=0.6)
    else:
        print("results/changsha_heave.json not found: panel (a) left empty")
    ax.axhline(0, c="0.8", lw=0.6, zorder=0)
    ax.set(xlim=(-100, 100), ylim=(-1, 9), xlabel="Distance along tunnel, $x$ (m)", ylabel="Crown heave, $w_{\mathrm{crown}}$ (mm)")
    panel_title(ax, "(a) Changsha")

    # (b) Zheng moment, alpha and Es from the earth pressure
    ax = axs[0, 1]
    th = np.array(po["theta_deg"])
    M = np.array(po["beta0.5"]["M_sectionA"])
    mt = np.r_[c1["measured_moment"]["theta_deg"], 360.0]
    mv = np.r_[c1["measured_moment"]["M"], c1["measured_moment"]["M"][0]]
    ax.plot(np.r_[th, 360.0], np.r_[M, M[0]], c=RED, lw=1.5)
    ax.plot(mt, mv, ls="none", marker="s", ms=6, mfc="k", mec="k")
    ax.axhline(0, c="0.75", lw=0.6, zorder=0)
    ax.set(xlim=(-8, 368), xticks=range(0, 361, 90), ylim=(-150, 210), xlabel="Angle from crown, $\\theta$ (°)",
           ylabel="$\\Delta M$ (kN·m/m)")
    ax.legend([Line2D([], [], c=RED, lw=1.5), Line2D([], [], ls="none", marker="s", ms=6, mfc="k", mec="k")],
              ["Predicted", "Measured"], loc="upper center", ncol=2, frameon=False, handlelength=1.8, columnspacing=1.2)
    panel_title(ax, "(b) Zheng et al. (2010), moment")
    data["zheng_moment"] = dict(theta_deg=th, M=M, measured_theta_deg=mt, measured=mv)

    # (c) Zheng convergence (percent of the inner diameter)
    ax = axs[1, 0]
    names = po["names"]
    calc, meas = np.array(po["beta0.5"]["calculated"]), np.array(po["measured"])
    He = np.array([0, 3, 6, 9, 12.0])
    hh, ll = [], []
    for sec, col, mk in (("D", BLUE, "o"), ("E", GREEN, "^")):
        idx = [i for i, n in enumerate(names) if n.startswith(f"dDv {sec}")]
        ax.plot(He, np.r_[0, calc[idx]], c=col, lw=1.5)
        ax.plot(He[1:], meas[idx], ls="none", marker=mk, ms=6, mfc=col, mec="k", mew=0.5)
        hh.append(pair(col, mk))
        ll.append(f"Section {sec}")
        data[f"zheng_section_{sec}"] = dict(He=He, predicted=np.r_[0, calc[idx]], measured=meas[idx])
    ax.set(xlim=(0, 12.5), ylim=(-0.006, 0.13), xticks=[0, 3, 6, 9, 12], xlabel="Excavation depth, $H_e$ (m)",
           ylabel="$\\Delta D_v/D$ (%)")
    ax.legend(hh, ll, loc="upper left", handler_map=PAIR, handlelength=2.6, frameon=False, borderaxespad=0.6)
    panel_title(ax, "(c) Zheng et al. (2010), convergence")

    # (d) Ng CD51 with the alpha of CD68
    ax = axs[1, 1]
    pred = np.array(ng["CD68_to_CD51"]["calculated"])
    m51 = np.array(ng["tests"]["CD51"]["measured"])
    Hn = np.array([0, 3, 6, 9.0])
    hh, ll = [], []
    for j, (lab, col, mk) in enumerate((("Vertical", RED, "o"), ("Horizontal", BLUE, "s"))):
        ax.plot(Hn, np.r_[0, pred[3*j:3*j + 3]], c=col, lw=1.5)
        ax.plot(Hn[1:], m51[3*j:3*j + 3], ls="none", marker=mk, ms=6, mfc=col, mec="k", mew=0.5)
        hh.append(pair(col, mk))
        ll.append(lab)
    data["ng_cd51"] = dict(He=Hn, predicted=pred, measured=m51, alpha_cd68=ng["CD68_to_CD51"]["alpha"])
    ax.axhline(0, c="0.75", lw=0.6, zorder=0)
    ax.set(xlim=(0, 9.5), ylim=(-0.32, 0.3), xticks=[0, 3, 6, 9], xlabel="Excavation depth, $H_e$ (m)", ylabel="$\\Delta D/D$ (%)")
    ax.legend(hh, ll, loc="upper left", handler_map=PAIR, handlelength=2.6, frameon=False, borderaxespad=0.6)
    panel_title(ax, "(d) Ng et al. (2015), CD51")
    for a_ in axs.ravel():
        a_.tick_params(direction="in", top=True, right=True)

    save(fig)
    data.update(runtime_s=time.time() - t0)
    io.save_results("alpha_from_other_measurements", data)
    print(f"runtime {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
