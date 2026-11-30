"""Fig. 3: analytical and finite element results at the excavation center ("Earth pressure and bending moment").

  (a) finite element mesh in the section x = 0 (reference case, lining element size 0.4 m), loaded rectangle at z = -He
  (b) change in earth pressure, reference case: full slip (finite element mesh h = 0.3 m) and no slip (h = 0.4 m)
  (c) bending moment, reference case, with the bedded ring model
  (d), (e) bending moment for crown clearances of 0.5D and 2D (full slip)
  (f) change in earth pressure for Es = 90 MPa, full slip and no slip
Analytical curves: results/fe3d_comparison.json (recomputed). Finite element points: data/fe/fe3d/results (archived),
every 15 degrees from 0 to 180 degrees and mirrored about the vertical axis (quarter model).
Ring diagrams: the thick circle is zero; inside it the earth pressure decreases, or the moment gives inner-fiber tension.
Outputs: results/fe_ring_comparison.json (plotted finite element points).
The mesh of (a) is generated with Gmsh (fe/fe3d/mesh3d.py, about 5 s).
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
from tunnel_excavation.plotting import plt, RingAxes, STYLE, COLORS, panel_title, save
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D

FE_FULL = dict(ls="none", marker="o", ms=4.5, mfc="white", mec=COLORS["full_slip"], mew=1.0)
FE_NO = dict(ls="none", marker="s", ms=4.2, mfc="white", mec=COLORS["blue"], mew=1.0)
PRESSURE = (-160, 40, 40, r"$\Delta p$ (kPa)")
MOMENT = (-300, 300, 100, r"$\Delta M$ (kN·m/m)")
PANELS = [  # position, quantity, scale, title, analytical set, [(finite element run, interface)]
    ((0, 1), "dp", PRESSURE, "(b) Pressure, reference", "B1_slip_h03", [("B1_slip_h03", "full_slip"), ("B1_bond_h04", "no_slip")]),
    ((1, 0), "M", MOMENT, "(c) Moment, reference", "B1_slip_h03", [("B1_slip_h03", "full_slip"), ("B1_bond_h04", "no_slip")]),
    ((1, 1), "M", MOMENT, "(d) Moment, $h_c$ = 0.5$D$", "B2_clear05D_slip_h04", [("B2_clear05D_slip_h04", "full_slip")]),
    ((2, 0), "M", MOMENT, "(e) Moment, $h_c$ = 2$D$", "B3_clear2D_slip_h04", [("B3_clear2D_slip_h04", "full_slip")]),
    ((2, 1), "dp", PRESSURE, "(f) Pressure, $E_s$ = 90 MPa", "B4_E90_slip_h04",
     [("B4_E90_slip_h04", "full_slip"), ("B4_E90_bond_h04", "no_slip")]),
]


def mirror(theta, v, step=15.0):
    """Finite element values every `step` degrees on 0-180 degrees, mirrored to 180-360 degrees."""
    theta, v = np.asarray(theta, float), np.asarray(v, float)
    pick = np.unique([np.argmin(np.abs(theta - a)) for a in np.arange(0, 180.1, step)])
    t, y = theta[pick], v[pick]
    inner = (t > 1e-6) & (t < 180 - 1e-6)
    return np.r_[t, 360 - t[inner]], np.r_[y, y[inner]]


def scale_bar(ring, vmin, vmax, step):
    """Replace the value labels on the crown spoke by a scale bar left of the ring (labels every second grid circle),
    so that no label lies under the curves."""
    ax = ring.ax
    for text in list(ax.texts):
        x, y = text.get_position()
        if text.get_ha() == "left" and abs(x - 0.02) < 1e-9:
            text.remove()
        elif text.get_rotation() == 90:
            text.set_x(-1.9)
    x0 = -1.32
    ax.plot([x0, x0], [-1.0, 1.0], c="k", lw=0.8)
    for v in np.arange(vmax, vmin, -step):
        r = float(ring.r(v))
        for y in (r, -r):
            ax.plot([x0 - 0.04, x0], [y, y], c="k", lw=0.7)
    for v in np.arange(vmax, vmin, -2*step):
        r = float(ring.r(v))
        for y in (r, -r):
            ax.text(x0 - 0.07, y, f"{v:g}".replace("-", "−"), ha="right", va="center", fontsize=8)
    ax.set_xlim(-2.02, 1.25)


def mesh_section(ax):
    """Triangles of the reference mesh (h = 0.4 m) in the plane x = 0, mirrored about y = 0."""
    import mesh3d
    import cases3d
    case = cases3d.case_with_mesh("B1_slip", "h04")
    g, m = case["geo"], case["mesh"]
    mesh = mesh3d.build(g["Lx"], g["Ly"], g["Hz"], g["R"], g["t"], g["z0"], g["Lp"], g["Bp"], g["He"], h_lin=m["h_lin"],
                        h_far=m["h_far"], h_sheet=m["h_sheet"], grow=m["grow"], h_cap=m["h_cap"])
    xyz = mesh["xyz"]
    for part, color in (("soil", "#EFE7D6"), ("lining", "0.55")):
        tets = mesh[part][:, :4]
        polys = []
        for face in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
            f = tets[:, face]
            on_plane = np.all(np.abs(xyz[f, 0]) < 1e-9, axis=1)
            for tri in f[on_plane]:
                yz = xyz[tri][:, 1:]
                polys += [yz, yz*np.array([-1, 1])]
        ax.add_collection(PolyCollection(polys, facecolor=color, edgecolor="0.3", linewidth=0.15))
    ax.plot([-12.5, 12.5], [-g["He"], -g["He"]], c=COLORS["blue"], lw=1.4)
    ax.set(xlim=(-12.5, 12.5), ylim=(-29.8, -8.2))
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    t0 = time.time()
    curves = load_results("fe3d_comparison")["curves"]
    runs = {}
    fig = plt.figure(figsize=(6.5, 7.5), layout="constrained")
    gs = fig.add_gridspec(3, 2)
    sub = gs[0, 0].subgridspec(2, 1, height_ratios=[1.0, 0.85])
    ax = fig.add_subplot(sub[0])
    mesh_section(ax)
    panel_title(ax, "(a) Mesh at $x$ = 0")
    axl = fig.add_subplot(sub[1])
    axl.axis("off")
    axl.legend([Line2D([], [], **STYLE["full_slip"]), Line2D([], [], **STYLE["no_slip"]), Line2D([], [], **STYLE["bedded"]),
                Line2D([], [], **FE_FULL), Line2D([], [], **FE_NO)],
               ["Analytical, full slip", "Analytical, no slip", "Bedded ring model", "Finite element, full slip",
                "Finite element, no slip"], loc="center", frameon=False, handlelength=2.2, labelspacing=0.3)
    plotted = {}
    for pos, q, (vmin, vmax, step, label), title, an_key, fe_runs in PANELS:
        ax = fig.add_subplot(gs[pos])
        ring = RingAxes(ax, vmin, vmax, step, label)
        scale_bar(ring, vmin, vmax, step)
        an = curves[an_key]
        th = np.array(an["theta_deg"])
        if q == "M":
            ring.line(th, an["M_bedded"], **STYLE["bedded"])
        for name, interface in fe_runs:
            ring.line(th, an[f"{q}_{interface}"], **STYLE[interface])
        for name, interface in fe_runs:
            if name not in runs:
                runs[name] = json.load(open(data_path("fe", "fe3d", "results", name + ".json")))["fe"]
            src = runs[name]["hoop"] if q == "M" else runs[name]["contact"]
            t, v = mirror(src["theta"], src[q])
            ring.points(t, v, **(FE_FULL if interface == "full_slip" else FE_NO))
            plotted[f"{title[:3]}_{name}"] = dict(theta_deg=t, value=v, quantity=q)
        panel_title(ax, title)
    save(fig)
    save_results("fe_ring_comparison", dict(paper_items="Fig. 3", finite_element_points=plotted,
                                                  runtime_s=time.time() - t0))


if __name__ == "__main__":
    main()
