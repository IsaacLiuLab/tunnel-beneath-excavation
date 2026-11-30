"""Fig. 5: change in earth pressure on the lining at the final stage of the centrifuge test of Zheng et al. (2010) (Case 1).

(a) Section A (x = 3.2 m): measured cells, full slip with the band over the parameter range of zheng_intervals.py, no slip, and the
    bedded ring model. (b) Calculated distributions at x = 0, 20, 30, 40, 50 and 60 m for the three models; the number
    below each ring is the largest decrease (most negative change, kPa).
Ring diagrams: angle from the crown, clockwise toward +y; radius proportional to the value; the thick circle is dp = 0, so
curves inside it are a decrease.

Input: results/case01_earth_pressure.json, results/zheng_parameter_region.json (run the Case 1 analyses first).
Output: results/earth_pressure_zheng.json (plotted data and the numbers written in (b)).
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tunnel_excavation import io
from tunnel_excavation.plotting import plt, RingAxes, STYLE, COLORS, FONT_SIZE, panel_title, save
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle, Circle

MODELS = (("full_slip", "Full slip"), ("no_slip", "No slip"), ("bedded", "Bedded ring\nmodel"))
STATIONS = (0, 20, 30, 40, 50, 60)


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
    ax.text(x0 - 0.55, 0, label, rotation=90, ha="center", va="center")
    ax.set_xlim(x0 - 0.68, 1.22)


def main():
    t0 = time.time()
    ep = io.load_results("case01_earth_pressure")
    reg = io.load_results("zheng_parameter_region")
    th = np.array(ep["theta_deg"])
    A = ep["sectionA"]
    fs = np.array(A["full_slip"]["dp"])
    band = [fs + np.array(reg["dp_envelope"][i]) - np.array(reg["dp_adopted"]) for i in (0, 1)]
    bedded_style = STYLE["bedded"]

    fig = plt.figure(figsize=(6.5, 6.9), layout="constrained")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.2])
    fig.get_layout_engine().set(h_pad=0.05, w_pad=0.04)
    top = gs[0].subgridspec(1, 2, width_ratios=[1.2, 1.0])

    # (a) section A
    ax = fig.add_subplot(top[0])
    ring = RingAxes(ax, -100, 20, 20, "")
    radial_ruler(ring, ax, 40, "$\\Delta p$ (kPa)")
    ring.band(th, band[0], band[1], COLORS["full_slip"], alpha=0.18)
    ring.line(th, A["bedded"]["dp"], **bedded_style)
    ring.line(th, A["no_slip"]["dp"], **STYLE["no_slip"])
    ring.line(th, fs, **STYLE["full_slip"])
    ring.points(ep["measured"]["theta_deg"], ep["measured"]["dp"], ms=6)
    panel_title(ax, "(a) Section A, $x$ = 3.2 m")
    axl = fig.add_subplot(top[1])
    axl.axis("off")
    axl.legend([Line2D([], [], ls="none", marker="s", ms=6, mfc="k", mec="k"), Line2D([], [], **STYLE["full_slip"]),
                Patch(fc=COLORS["full_slip"], alpha=0.18, ec="none"), Line2D([], [], **STYLE["no_slip"]),
                Line2D([], [], **bedded_style)],
               ["Measured (8 cells)", "Full slip", "Full slip, parameter range\nof Table 3", "No slip", "Bedded ring model"],
               loc="center left", frameon=False, handlelength=2.4, labelspacing=0.9, fontsize=FONT_SIZE)

    # (b) rings along the tunnel (drawing units: m along the tunnel; ring radius R0 represents 100 kPa)
    ax = fig.add_subplot(gs[1])
    ax.set_aspect("equal")
    ax.axis("off")
    R0, row_gap, y_tunnel, y_exc = 4.1, 13.0, 12.5, 17.5
    ax.add_patch(Rectangle((-6, y_exc), 46, 4.0, fc="white", ec="0.55", hatch="////", lw=0, zorder=1))
    ax.plot([-6, 40, 40], [y_exc, y_exc, y_exc + 4.0], c="k", lw=0.9, zorder=2)
    ax.plot([-6, 68], [y_exc + 4.0, y_exc + 4.0], c="0.3", lw=0.9, zorder=2)
    ax.text(17, y_exc + 2.0, "Excavation", ha="center", va="center", zorder=3, bbox=dict(fc="white", ec="none", pad=1.5))
    ax.add_patch(Rectangle((-6, y_tunnel - 1.4), 74, 2.8, fc="0.85", ec="k", lw=0.9, zorder=1))
    ax.text(-7, y_tunnel, "Tunnel", ha="right", va="center")
    phi = np.radians(th)
    numbers = {}
    for x in STATIONS:
        ax.plot([x, x], [y_tunnel - 1.4, y_tunnel + 1.4], c=COLORS["orange"], lw=2.0, zorder=2)
        ax.text(x, y_tunnel - 2.2, "$x$ = 0 m" if x == 0 else f"{x} m", ha="center", va="top")
    for j, (key, name) in enumerate(MODELS):
        yc = -j*row_gap
        sty = STYLE[key]
        ax.text(-7, yc, name, ha="right", va="center", linespacing=1.0)
        for x in STATIONS:
            d = ep["rings"][f"{x}"][key]
            r = R0*(1 + np.array(d["dp"])/100.0)
            xx, yy = x + r*np.sin(phi), yc + r*np.cos(phi)
            ax.add_patch(Circle((x, yc), R0, fc="none", ec="k", lw=1.5, zorder=2))
            ax.fill(np.r_[xx, xx[:1]], np.r_[yy, yy[:1]], color=sty["c"], alpha=0.13, lw=0, zorder=1)
            ax.plot(np.r_[xx, xx[:1]], np.r_[yy, yy[:1]], zorder=3, **{**sty, "lw": 1.3})
            ax.text(x, yc - R0 - 0.7, f"{d['min']:.0f}".replace("-", "−"), ha="center", va="top", color=sty["c"])
            numbers[f"fig03b_{key}_min_x{x}_kPa"] = d["min"]
    ax.set_xlim(-22, 66)
    ax.set_ylim(-2*row_gap - R0 - 3.6, y_exc + 6.0)
    panel_title(ax, "(b) Sections along the tunnel")

    save(fig)
    out = dict(theta_deg=th, sectionA=dict(full_slip=fs, no_slip=A["no_slip"]["dp"], bedded=A["bedded"]["dp"],
                                          band_low=band[0], band_high=band[1]),
               measured=ep["measured"], stations=list(STATIONS),
               rings={f"{x}": {k: ep["rings"][f"{x}"][k]["dp"] for k, _ in MODELS} for x in STATIONS},
               **numbers, runtime_s=time.time() - t0)
    io.save_results("earth_pressure_zheng", out)
    print(f"runtime {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
