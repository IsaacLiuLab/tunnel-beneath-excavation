"""Fig. 10: calculations with alpha = 1 for the model tests.

(a) Li et al. (2025), He = 12 m; (b) left and (c) right tunnel of Cheng et al. (2021); test S of Mao et al. (2026): (d) ring
at the excavation center, (e) crown pressure and (f) vertical convergence along the tunnel.
Lines: full slip and no slip with the model-box free field, full slip with the half-space free field, and the finite
element model of the box with the tunnel (full slip). Symbols: measurements (Mao: after excavation, and after excavation
and dewatering).
Inputs: results/li2025_model_box.json, cheng2021_model_box.json, mao2026_test_S.json (run scripts/analysis/li2025_model_box.py,
cheng2021_model_box.py and mao2026_test_S.py first).
Output: results/model_tests_rings.json (the plotted data).
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tunnel_excavation import io
from tunnel_excavation.plotting import plt, RingAxes, STYLE, panel_title, save, FONT_SIZE
from matplotlib.lines import Line2D

BOX_FS = STYLE["full_slip"]
BOX_NS = STYLE["no_slip"]
HALF_SPACE = dict(c="0.45", ls=(0, (5, 1.5, 1, 1.5)), lw=1.3)
FE = STYLE["fe"]
MEAS = dict(ls="none", marker="s", ms=5.5, mfc="k", mec="k")
MEAS_DEWATER = dict(ls="none", marker="^", ms=6.5, mfc="white", mec="k", mew=1.1)


def scale_ruler(ring, ax, step, label, label_step):
    """Move the values of the grid circles from the inside of the ring to a ruler on its left (radius scale), so that no
    value lies under a curve. Ticks at every grid circle, values at multiples of label_step."""
    for t in list(ax.texts):
        if t.get_color() == "0.4" or t.get_rotation() == 90:
            t.remove()
    x0 = -1.36
    values = np.arange(ring.vmax, ring.vmin - 1e-9, -step)
    ax.plot([x0, x0], [0, 1], c="k", lw=0.8, clip_on=False)
    for v in values:
        r = float(ring.r(v))
        ax.plot([x0 - 0.04, x0], [r, r], c="k", lw=0.8, clip_on=False)
        if r > 0.05 and abs(v/label_step - round(v/label_step)) < 1e-9:
            ax.text(x0 - 0.07, r, f"{v:g}".replace("-", chr(0x2212)), ha="right", va="center", fontsize=FONT_SIZE - 1)
    ax.text(x0 - 0.62, 0.5, label, rotation=90, ha="center", va="center")
    ax.set_xlim(-2.08, 1.22)


def ring_panel(ax, vmin, vmax, step, label_step, title, lines, measured):
    ring = RingAxes(ax, vmin, vmax, step, "$\\Delta p$ (kPa)")
    scale_ruler(ring, ax, step, "$\\Delta p$ (kPa)", label_step)
    for theta, values, style in lines:
        ring.line(theta, values, **style)
    for theta, values, style in measured:
        ring.points(theta, values, **style)
    panel_title(ax, title)
    return ring


def main():
    t0 = time.time()
    li = io.load_results("li2025_model_box")
    ch = io.load_results("cheng2021_model_box")
    mao = io.load_results("mao2026_test_S")
    th = np.array(li["theta_deg"])
    data = {}

    fig = plt.figure(figsize=(6.5, 7.6), layout="constrained")
    gs = fig.add_gridspec(4, 2, height_ratios=[1.3, 1.3, 0.85, 0.32])
    fig.get_layout_engine().set(h_pad=0.04, w_pad=0.04)

    # (a) Li et al. (2025), He = 12 m
    c = li["curves_He12"]
    ax = fig.add_subplot(gs[0, 0])
    ring_panel(ax, -400, 100, 100, 100, "(a) Li et al. (2025), $H_e$ = 12 m",
               [(th, c["half_space_full_slip"], HALF_SPACE), (c["fe_theta_deg"], c["fe_full_slip"], FE),
                (th, c["box_no_slip"], BOX_NS), (th, c["box_full_slip"], BOX_FS)],
               [(c["measured_theta_deg"], c["measured_dp"], MEAS)])
    data["a"] = c

    # (b), (c) Cheng et al. (2021), left and right tunnel
    for k, (side, name, cell) in enumerate((("L", "left", gs[0, 1]), ("R", "right", gs[1, 0]))):
        c = ch[f"curves_{side}"]
        ax = fig.add_subplot(cell)
        ring_panel(ax, -250, 50, 50, 100, f"({'bc'[k]}) Cheng et al. (2021), {name}",
                   [(th, c["half_space_full_slip"], HALF_SPACE), (c["fe_theta_deg"], c["fe_full_slip"], FE),
                    (c["box_theta_deg"], c["box_no_slip"], BOX_NS), (c["box_theta_deg"], c["box_full_slip"], BOX_FS)],
                   [(c["measured_theta_deg"], c["measured_dp"], MEAS)])
        data["bc"[k]] = c

    # (d) Mao et al. (2026), ring at x = 0
    m = mao["measured"]
    ax = fig.add_subplot(gs[1, 1])
    ring = ring_panel(ax, -100, 20, 20, 40, "(d) Mao et al. (2026), ring at $x$ = 0",
                      [(th, mao["half_space_ring_x0"]["full_slip"]["force"], HALF_SPACE),
                       (mao["fe"]["ring_theta_deg"], mao["fe"]["ring_dp"], FE),
                       (th, mao["box_ring_x0"]["no_slip"], BOX_NS), (th, mao["box_ring_x0"]["full_slip"], BOX_FS)], [])
    ring.points([0.0], [m["dp_exc"][0]], **MEAS)
    ring.points([0.0], [m["dp_all"][0]], **MEAS_DEWATER)
    data["d"] = dict(theta_deg=th.tolist(), half_space_full_slip=mao["half_space_ring_x0"]["full_slip"]["force"],
                     box_full_slip=mao["box_ring_x0"]["full_slip"], box_no_slip=mao["box_ring_x0"]["no_slip"],
                     fe_theta_deg=mao["fe"]["ring_theta_deg"], fe_full_slip=mao["fe"]["ring_dp"],
                     measured_crown=m["dp_exc"][0], measured_crown_dewatering=m["dp_all"][0])

    # (e) crown pressure along the tunnel
    x = np.array(mao["sections_m"])
    xb = np.array(mao["box_sections_m"])
    fe = mao["fe"]
    cx, cp = np.array(fe["crown_x"]), np.array(fe["crown_dp"])
    ax = fig.add_subplot(gs[2, 0])
    ax.axvspan(0, 8, color="0.93", zorder=0, lw=0)
    ax.plot(x, mao["half_space"]["full_slip"]["crown_force"], **HALF_SPACE)
    ax.plot(xb, mao["box"]["no_slip"]["crown"], **BOX_NS)
    ax.plot(xb, mao["box"]["full_slip"]["crown"], **BOX_FS)
    ax.plot(cx[cx <= 30], cp[cx <= 30], **FE)
    ax.plot(m["x"], m["dp_exc"], **MEAS)
    ax.plot(m["x"], m["dp_all"], **MEAS_DEWATER)
    ax.set(xlim=(-1, 30), ylim=(-95, 10), xticks=[0, 8, 16, 24], xlabel="Distance from center, $x$ (m)",
           ylabel="Crown pressure, $\\Delta p$ (kPa)")
    ax.text(4, 5, "Excavation", fontsize=FONT_SIZE - 1, ha="center", va="top", color="0.35")
    panel_title(ax, "(e) Mao et al. (2026), crown")
    data["e"] = dict(x_half_space=x.tolist(), half_space_full_slip=mao["half_space"]["full_slip"]["crown_force"],
                     x_box=xb.tolist(), box_full_slip=mao["box"]["full_slip"]["crown"], box_no_slip=mao["box"]["no_slip"]["crown"],
                     x_fe=cx[cx <= 30].tolist(), fe_full_slip=cp[cx <= 30].tolist(), measured=m)

    # (f) vertical convergence along the tunnel
    fx, fd = np.array(fe["dDv_x"]), np.array(fe["dDv_mm"])
    ax = fig.add_subplot(gs[2, 1])
    ax.axvspan(0, 8, color="0.93", zorder=0, lw=0)
    ax.plot(x, mao["half_space"]["full_slip"]["dDv_mm"], **HALF_SPACE)
    ax.plot(fx[fx <= 30], fd[fx <= 30], **FE)
    ax.plot(m["xD"], m["dDv_exc_mm"], **MEAS)
    ax.plot(m["xD"], m["dDv_all_mm"], **MEAS_DEWATER)
    ax.set(xlim=(-1, 30), ylim=(0, 12), xticks=[0, 8, 16, 24], xlabel="Distance from center, $x$ (m)",
           ylabel="Convergence, $\\Delta D_v$ (mm)")
    ax.text(4, 11.6, "Excavation", fontsize=FONT_SIZE - 1, ha="center", va="top", color="0.35")
    panel_title(ax, "(f) Mao et al. (2026), convergence")
    data["f"] = dict(x_half_space=x.tolist(), half_space_full_slip=mao["half_space"]["full_slip"]["dDv_mm"],
                     x_fe=fx[fx <= 30].tolist(), fe_full_slip=fd[fx <= 30].tolist(), measured_x=m["xD"],
                     measured_excavation=m["dDv_exc_mm"], measured_excavation_dewatering=m["dDv_all_mm"])

    ax = fig.add_subplot(gs[3, :])
    ax.axis("off")
    handles = [Line2D([], [], **MEAS), Line2D([], [], **MEAS_DEWATER), Line2D([], [], **BOX_FS), Line2D([], [], **BOX_NS),
               Line2D([], [], **HALF_SPACE), Line2D([], [], **FE)]
    labels = ["Measured after excavation", "Measured after excavation and dewatering", "Full slip, model-box free field",
              "No slip, model-box free field", "Full slip, half-space free field", "3D finite element analysis"]
    ax.legend(handles, labels, loc="center", ncol=2, frameon=False, handlelength=2.4, columnspacing=1.5)
    save(fig)
    data["runtime_s"] = time.time() - t0
    io.save_results("model_tests_rings", data)
    print(f"model tests ({data['runtime_s']:.1f} s)")


if __name__ == "__main__":
    main()
