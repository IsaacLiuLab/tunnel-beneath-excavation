"""Fig. 4: effect of the ground below the tunnel in the finite element analyses with full slip ("Effect of the ground below the tunnel").

  (a) schematic section: excavation, tunnel, depth h_b of the fixed bottom boundary below the invert, modulus profiles
      (uniform, E proportional to z, E proportional to z^0.5)
  (b) tunnel heave at the excavation center against h_b/D, with the free field and the force-input beam
  (c) heave of the tunnel axis along x for h_b = 0.5D, 2D, 7.2D, E proportional to z (7.2D), and the force-input beam
  (d) uniform component -a0 and (e) maximum |M| against h_b/D, with the analytical solution and the bedded ring model
The markers of the modulus profiles at h_b = 7.2D are shifted by -0.2 (E ~ z) and +0.2 (E ~ z^0.5) for legibility.
Inputs: results/fe3d_comparison.json (finite element scalars and recomputed analytical values),
data/fe/fe3d/results (heave profiles). Outputs: results/ground_below_tunnel.json.
"""
import json
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "fe", "fe3d"))
from tunnel_excavation.io import data_path, load_results, save_results
from tunnel_excavation.plotting import plt, COLORS, panel_title, save
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon, FancyArrowPatch
from fe_results import axis_heave_profile

BASE_DEPTHS = [25, 28, 34, 45, 65, 100]
PROFILES = [("G1_lin_base65_slip_h04", 65, "s", COLORS["blue"], -0.2),
            ("G3_lin_base34_slip_h04", 34, "s", COLORS["blue"], 0.0),
            ("G2_sqrt_base65_slip_h04", 65, "D", COLORS["orange"], 0.2)]
HEAVE_LINES = [("H_base25_slip_h04", "$h_b$ = 0.5$D$", COLORS["full_slip"], "-"),
               ("H_base34_slip_h04", "$h_b$ = 2$D$", COLORS["orange"], (0, (5, 1.5))),
               ("H_base65_slip_h04", "$h_b$ = 7.2$D$", COLORS["purple"], (0, (3, 1.2, 1, 1.2))),
               ("G1_lin_base65_slip_h04", r"$E_s \propto z$, 7.2$D$", COLORS["blue"], (0, (1.2, 1.0)))]
DASH_DOT = (0, (5, 1.5, 1, 1.5))


def section(ax, geo):
    """Schematic of the section through the excavation center (not to scale in the modulus panel)."""
    B, He, z0, R = geo["Bp"], geo["He"], geo["z0"], geo["R"]
    invert = z0 + R
    zb = invert + 2*2*R                                 # drawn with h_b = 2D
    W = 22.0
    ax.add_patch(Polygon([(-W, 0), (-B/2, 0), (-B/2, -He), (B/2, -He), (B/2, 0), (W, 0), (W, -zb - 2), (-W, -zb - 2)],
                         fc="#EFE9DC", ec="none"))
    ax.plot([-W, -B/2, -B/2, B/2, B/2, W], [0, 0, -He, -He, 0, 0], c="k", lw=1.0)
    ax.plot([-W, W], [-zb, -zb], c="k", lw=2.5)
    ax.add_patch(Circle((0, -z0), R, fc="white", ec="k", lw=1.0))
    ax.add_patch(FancyArrowPatch((7.0, -invert), (7.0, -zb), arrowstyle="<|-|>", mutation_scale=7, lw=0.8, color="k"))
    ax.text(8.0, -0.5*(invert + zb), "$h_b$", ha="left", va="center")
    ax.text(0, -zb - 1.6, "Fixed bottom boundary", ha="center", va="top")
    ax.text(0, -He/2, "Excavation", ha="center", va="center")
    x0 = 26.0
    z = np.linspace(0, zb, 40)
    ax.plot([x0, x0], [0, -zb], c="k", lw=0.8)
    ax.plot([x0, x0 + 10], [0, 0], c="k", lw=0.8)
    ax.plot(np.full_like(z, x0 + 6), -z, c=COLORS["full_slip"], lw=1.4)
    ax.plot(x0 + 10*z/zb, -z, c=COLORS["blue"], lw=1.4)
    ax.plot(x0 + 10*np.sqrt(z/zb), -z, c=COLORS["orange"], lw=1.4, ls=(0, (4, 1.5)))
    ax.text(x0 + 5, 1.2, "$E_s$", ha="center", va="bottom")
    ax.set_xlim(-23, 37)
    ax.set_ylim(-zb - 6, 5)
    ax.set_aspect("equal")
    ax.axis("off")


def main():
    t0 = time.time()
    FC = load_results("fe3d_comparison")
    S = FC["cases"]
    ref = S["B1_slip_h03"]
    geo = json.load(open(data_path("fe", "fe3d", "results", "B1_slip_h03.json")))["case"]["geo"]
    D, invert = 2*geo["R"], geo["z0"] + geo["R"]
    hb = [(h - invert)/D for h in BASE_DEPTHS]
    plotted = dict(hb_over_D=hb)

    def versus_base(ax, key, sign=1.0):
        y = [sign*S[f"H_base{h}_slip_h04"][key] for h in BASE_DEPTHS]
        ax.plot(hb, y, c=COLORS["full_slip"], lw=1.4, marker="o", ms=4.5, mfc="white", mec=COLORS["full_slip"])
        points = {}
        for case, h, marker, color, shift in PROFILES:
            x, v = (h - invert)/D + shift, sign*S[case][key]
            ax.plot(x, v, ls="none", marker=marker, ms=5.5, mfc=color, mec="k", mew=0.5)
            points[case] = dict(x=x, value=v)
        plotted[key] = dict(uniform=y, profiles=points)

    fig, axs = plt.subplots(3, 2, figsize=(6.5, 7.5), layout="constrained")
    section(axs[0, 0], geo)
    panel_title(axs[0, 0], "(a) Section and modulus profiles")

    ax = axs[0, 1]
    versus_base(ax, "fe_w_axis")
    ax.axhline(ref["beam_w"], c="k", lw=1.2, ls=DASH_DOT)
    ax.text(13.3, ref["beam_w"] + 3, "Force-input beam", ha="right", va="bottom")
    ax.axhline(ref["ff_w"], c="0.45", lw=1.0, ls=(0, (1.2, 1.0)))
    ax.text(13.3, ref["ff_w"] - 3, "Free field", color="0.3", ha="right", va="top")
    ax.set(xlim=(0, 13.5), ylim=(0, 150), xlabel="Invert to bottom boundary, $h_b/D$", ylabel="Tunnel heave, $w$ (mm)")
    panel_title(ax, "(b) Heave at center")

    ax = axs[1, 0]
    profiles = {}
    for case, label, color, ls in HEAVE_LINES:
        x, w = axis_heave_profile(json.load(open(data_path("fe", "fe3d", "results", case + ".json")))["fe"])
        ax.plot(x, w, c=color, lw=1.4, ls=ls, label=label)
        profiles[case] = dict(x=x, w_mm=w)
    beam_x, beam_w = FC["curves"]["B1_slip_h03"]["beam_x"], FC["curves"]["B1_slip_h03"]["beam_w_mm"]
    ax.plot(beam_x, beam_w, c="k", lw=1.8, label="Force-input beam")
    ax.axvspan(0, geo["Lp"]/2, color="0.93", zorder=0, lw=0)
    ax.set(xlim=(0, 90), ylim=(0, 140), xlabel="Distance from center, $x$ (m)", ylabel="Tunnel heave, $w$ (mm)")
    ax.legend(loc="upper right", frameon=False, labelspacing=0.25, handlelength=2.2)
    panel_title(ax, "(c) Heave profiles")
    plotted["heave_profiles"] = profiles

    ax = axs[1, 1]
    versus_base(ax, "fe_a0", -1.0)
    ax.axhline(-ref["an_a0"], c="k", lw=1.2, ls=DASH_DOT)
    ax.text(0.3, -ref["an_a0"] - 1.5, "Analytical", ha="left", va="top")
    ax.set(xlim=(0, 13.5), ylim=(70, 140), xlabel="Invert to bottom boundary, $h_b/D$", ylabel="$-a_0$ (kPa)")
    panel_title(ax, "(d) Uniform component")

    ax = axs[2, 0]
    versus_base(ax, "fe_M")
    ax.axhline(ref["an_M"], c="k", lw=1.2, ls=DASH_DOT)
    ax.text(13.3, ref["an_M"] - 6, "Analytical", ha="right", va="top")
    ax.axhline(ref["conv_M"], c="0.45", lw=1.0, ls=(0, (5, 1.5)))
    ax.text(13.3, ref["conv_M"] + 4, "Bedded ring model", color="0.3", ha="right", va="bottom")
    ax.set(xlim=(0, 13.5), ylim=(100, 300), xlabel="Invert to bottom boundary, $h_b/D$", ylabel="max $|M|$ (kN·m/m)")
    panel_title(ax, "(e) Maximum moment")

    axl = axs[2, 1]
    axl.axis("off")
    axl.legend([Line2D([], [], c=COLORS["full_slip"], lw=1.4, marker="o", ms=4.5, mfc="white", mec=COLORS["full_slip"]),
                Line2D([], [], ls="none", marker="s", ms=5.5, mfc=COLORS["blue"], mec="k", mew=0.5),
                Line2D([], [], ls="none", marker="D", ms=5.5, mfc=COLORS["orange"], mec="k", mew=0.5),
                Line2D([], [], c="k", lw=1.2, ls=DASH_DOT)],
               ["Finite element, uniform $E_s$", r"Finite element, $E_s \propto z$", r"Finite element, $E_s \propto z^{0.5}$",
                "Analytical solution"], loc="center left", frameon=False, labelspacing=0.9, handlelength=2.2)
    plotted.update(analytical_a0_kPa=ref["an_a0"], analytical_Mmax=ref["an_M"], bedded_Mmax=ref["conv_M"],
                   free_field_heave_mm=ref["ff_w"], force_input_beam_heave_mm=ref["beam_w"])
    save(fig)
    save_results("ground_below_tunnel", dict(paper_items="Fig. 4", plotted=plotted, runtime_s=time.time() - t0))


if __name__ == "__main__":
    main()
