"""Fig. 6: change in bending moment at the final stage.

(a) Section A of Zheng et al. (2010) (Case 1); (b)-(d) tests 1-3 of Huang et al. (2014) (Cases 5-7) at He = 11 m.
Lines: full slip, no slip and the bedded ring model; band: full slip over the parameter range of zheng_intervals.py and huang_parameter_ranges.py (Zheng: the
(alpha, E) region; Huang: the eta interval with alpha derived again for each eta); symbols: measured moments.
Ring diagrams: angle from the crown, clockwise toward +y; the thick circle is dM = 0; points outside it are outer-fiber
tension.

Input: results/case01_zheng_test_a.json, results/zheng_parameter_region.json (Case 1);
       results/huang_moments.json (Cases 5-7, written by scripts/analysis/huang_tests.py).
Output: results/bending_moment.json (plotted data).
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tunnel_excavation import io
from tunnel_excavation.plotting import plt, RingAxes, STYLE, COLORS, FONT_SIZE, panel_title, save
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


def radial_ruler(ring, ax, step, label, x0=-1.32):
    """Value scale of a ring diagram drawn as a vertical ruler on the left, mirrored about the center (radius = value)."""
    for t in list(ax.texts):
        if t.get_color() == "0.4" or t.get_rotation() == 90:
            t.remove()
    ax.plot([x0, x0], [-1, 1], c="k", lw=0.8, clip_on=False)
    for v in np.arange(ring.vmax, ring.vmin + 1e-9, -step):
        r = float(ring.r(v))
        if r < 0.15:
            continue
        for s in (1, -1):
            ax.plot([x0 - 0.04, x0], [s*r, s*r], c="k", lw=0.8, clip_on=False)
            ax.text(x0 - 0.07, s*r, f"{v:g}".replace("-", "−"), ha="right", va="center", fontsize=FONT_SIZE - 1)
    ax.text(x0 - 0.62, 0, label, rotation=90, ha="center", va="center")
    ax.set_xlim(x0 - 0.75, 1.22)


def main():
    t0 = time.time()
    c1 = io.load_results("case01_zheng_test_a")
    reg = io.load_results("zheng_parameter_region")
    th = np.array(c1["theta_deg"])
    M = c1["M_sectionA"]
    fs = np.array(M["full_slip"])
    panels = [dict(title="(a) Zheng et al. (2010)", theta=th, full_slip=fs, no_slip=np.array(M["no_slip"]),
                   bedded=np.array(M["bedded"]),
                   band=[fs + np.array(reg["M_envelope"][i]) - np.array(reg["M_adopted"]) for i in (0, 1)],
                   measured_theta=np.array(c1["measured_moment"]["theta_deg"]), measured=np.array(c1["measured_moment"]["M"]))]
    huang_path = os.path.join(io.RESULTS, "huang_moments.json")
    if os.path.exists(huang_path):
        hm = io.load_results("huang_moments")
        for t in ("1", "2", "3"):
            d = hm["tests"][t]
            panels.append(dict(title=f"({'bcd'[int(t) - 1]}) Huang et al. (2014), test {t}", theta=np.array(hm["theta_deg"]),
                               full_slip=np.array(d["full_slip"]), no_slip=np.array(d["no_slip"]), bedded=np.array(d["bedded"]),
                               band=[np.array(d["band_low"]), np.array(d["band_high"])],
                               measured_theta=np.array(d["measured_theta_deg"]), measured=np.array(d["measured"])))
    else:
        print("results/huang_moments.json not found: panels (b)-(d) left empty")

    fig = plt.figure(figsize=(6.5, 5.9), layout="constrained")
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.12])
    fig.get_layout_engine().set(h_pad=0.04, w_pad=0.04)
    for k in range(4):
        ax = fig.add_subplot(gs[k // 2, k % 2])
        ring = RingAxes(ax, -200, 200, 50, "")
        radial_ruler(ring, ax, 100, "$\\Delta M$ (kN·m/m)")
        if k < len(panels):
            p = panels[k]
            ring.band(p["theta"], p["band"][0], p["band"][1], COLORS["full_slip"], alpha=0.18)
            ring.line(p["theta"], p["bedded"], **STYLE["bedded"])
            ring.line(p["theta"], p["no_slip"], **STYLE["no_slip"])
            ring.line(p["theta"], p["full_slip"], **STYLE["full_slip"])
            ring.points(p["measured_theta"], p["measured"], ms=6)
            panel_title(ax, p["title"])
        else:
            panel_title(ax, f"({'abcd'[k]}) Huang et al. (2014), test {k} (no data)")
    axl = fig.add_subplot(gs[2, :])
    axl.axis("off")
    axl.legend([Line2D([], [], ls="none", marker="s", ms=6, mfc="k", mec="k"), Line2D([], [], **STYLE["full_slip"]),
                Patch(fc=COLORS["full_slip"], alpha=0.18, ec="none"), Line2D([], [], **STYLE["no_slip"]),
                Line2D([], [], **STYLE["bedded"])],
               ["Measured", "Full slip", "Full slip, parameter interval", "No slip", "Bedded ring model"],
               loc="center", ncol=3, frameon=False, handlelength=2.4, columnspacing=1.6, fontsize=FONT_SIZE)

    save(fig)
    out = dict(panels=[{k: v for k, v in p.items()} for p in panels],
               runtime_s=time.time() - t0)
    io.save_results("bending_moment", out)
    print(f"{len(panels)} panels with data; runtime {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
