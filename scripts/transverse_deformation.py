"""Fig. 7: transverse deformation of the lining (calculated rings and measured convergence).

(a), (b) Ng et al. (2015) tests CD68 and CD51 at the excavation center (Cases 3 and 4), He = 3, 6, 9 m;
(c), (d) Zheng et al. (2010) Test A, sections D (x = 8 m) and E (x = 40 m, beneath the end wall) (Case 1), He = 3-12 m.
Lines: calculated ring (full slip, alpha of the case, wall friction beta = 0.5), displacements magnified. Symbols: measured
convergence. The measured crown and invert points are spread horizontally by 0.56 m per stage so that the stages can be
read; each is placed at its own calculated ring plus the difference between the measured and calculated displacement
at the crown (half the change in vertical diameter). Ng: the springline points show half the measured horizontal change.

Input: results/ng_convergence.json, results/case01_zheng_test_a.json.
Output: results/transverse_deformation.json (plotted data).
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tunnel_excavation import io
from tunnel_excavation.plotting import plt, FONT_SIZE, save
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple

STAGE_COLORS = ["#D62728", "#1F5FB4", "#2CA02C", "#8C4FB0"]
STAGE_LINES = ["-", (0, (5, 1.5)), (0, (3, 1.2, 1, 1.2)), (0, (1.2, 1.0))]
STAGE_MARKERS = ["o", "^", "v", "D"]
SPREAD = 0.56                      # horizontal spacing of the measured crown and invert points (m)


def ring_xy(R, u_r_mm, u_t_mm, mag, theta):
    """Deformed ring: radial and tangential displacements (mm) magnified mag times."""
    t = np.r_[theta, theta[:1]]
    ur, ut = np.r_[u_r_mm, u_r_mm[:1]]/1e3, np.r_[u_t_mm, u_t_mm[:1]]/1e3
    return (R + mag*ur)*np.sin(t) + mag*ut*np.cos(t), (R + mag*ur)*np.cos(t) - mag*ut*np.sin(t)


def ring_z(ring, xq, top):
    """Elevation of a plotted ring at abscissa xq on its upper or lower branch."""
    x, y = ring
    k = (y > 0) if top else (y < 0)
    o = np.argsort(x[k])
    return float(np.interp(xq, x[k][o], y[k][o]))


def panel(ax, title, R, mag, shapes, stages, crown_meas, spring_meas, theta):
    """Rings for each stage, measured points and legend. crown_meas: half the measured vertical diameter change (m)."""
    phi = np.linspace(0, 2*np.pi, 361)
    ax.plot(R*np.sin(phi), R*np.cos(phi), c="k", lw=0.9, zorder=3)
    ax.plot([-5.5, 5.5], [0, 0], c="0.85", lw=0.5, zorder=0)
    ax.plot([0, 0], [-6.9, 5.4], c="0.85", lw=0.5, zorder=0)
    handles, labels = [Line2D([], [], c="k", lw=0.9)], ["Before excavation"]
    points = []
    n = len(stages)
    for i, He in enumerate(stages):
        sh = shapes[f"{He:g}"]
        ring = ring_xy(R, np.asarray(sh["u_r"]), np.asarray(sh["u_t"]), mag, theta)
        ax.plot(*ring, c=STAGE_COLORS[i], ls=STAGE_LINES[i], lw=1.4, zorder=4)
        xo = (i - (n - 1)/2)*SPREAD
        dv = crown_meas[i]
        zt = ring_z(ring, xo, True) + (R + mag*dv - ring_z(ring, 0.0, True))
        zb = ring_z(ring, xo, False) - (R + mag*dv + ring_z(ring, 0.0, False))
        xs, zs = [xo, xo], [zt, zb]
        if spring_meas is not None:
            dh = spring_meas[i]
            xs += [R + mag*dh, -(R + mag*dh)]
            zs += [0.0, 0.0]
        ax.plot(xs, zs, ls="none", marker=STAGE_MARKERS[i], ms=6, mfc=STAGE_COLORS[i], mec="k", mew=0.8, zorder=6)
        points.append(dict(He=He, y=xs, z=zs))
        handles.append((Line2D([], [], c=STAGE_COLORS[i], ls=STAGE_LINES[i], lw=1.4),
                        Line2D([], [], ls="none", marker=STAGE_MARKERS[i], ms=5.5, mfc=STAGE_COLORS[i], mec="k", mew=0.8)))
        labels.append(f"$H_e$ = {He:g} m")
    ax.set(xlim=(-5.5, 5.5), ylim=(-6.9, 8.6), yticks=np.arange(-6, 6.1, 2), xlabel="Horizontal coordinate, $y$ (m)", ylabel="Elevation from initial axis (m)")
    ax.set_aspect("equal")
    ax.text(-5.2, 8.3, title, ha="left", va="top")
    ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.0, 0.935), ncol=2, frameon=False, handlelength=2.0,
              columnspacing=0.5, labelspacing=0.25, handletextpad=0.4, borderaxespad=0.3, fontsize=FONT_SIZE - 1,
              handler_map={tuple: HandlerTuple(ndivide=None, pad=0.4)})
    ax.text(5.15, -6.75, f"Magnified × {mag}", ha="right", va="bottom")
    ax.tick_params(direction="in", top=True, right=True)
    return points


def main():
    t0 = time.time()
    ng = io.load_results("ng_convergence")
    c1 = io.load_results("case01_zheng_test_a")
    theta = np.radians(ng["theta_deg"])
    D0 = c1["inner_diameter_m"]
    fig, axs = plt.subplots(2, 2, figsize=(6.5, 8.2), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.06, w_pad=0.06)
    data = {}
    for ax, test, letter in ((axs[0, 0], "CD68", "a"), (axs[0, 1], "CD51", "b")):
        t = ng["tests"][test]
        m = np.asarray(t["measured"])
        data[test] = panel(ax, f"({letter}) Ng et al. (2015), Test {test}", 3.0, 350, t["shapes"], (3.0, 6.0, 9.0),
                           m[:3]/100*6.0/2, m[3:]/100*6.0/2, theta)
    names = c1["names"]
    meas = np.asarray(c1["measured"])
    for ax, sec, letter, mag in ((axs[1, 0], "D", "c", 700), (axs[1, 1], "E", "d", 1500)):
        idx = [i for i, n in enumerate(names) if n.startswith(f"dDv {sec}")]
        shapes = {k.split("_")[1]: v for k, v in c1["shapes"].items() if k.startswith(sec + "_")}
        data[sec] = panel(ax, f"({letter}) Zheng et al. (2010), Section {sec}", 3.05, mag, shapes, (3.0, 6.0, 9.0, 12.0),
                          meas[idx]/100*D0/2, None, np.radians(c1["theta_deg"]))
    save(fig)
    io.save_results("transverse_deformation", dict(
        magnification=dict(CD68=350, CD51=350, D=700, E=1500), measured_points=data,
        ng_shapes={k: ng["tests"][k]["shapes"] for k in ("CD68", "CD51")}, zheng_shapes=c1["shapes"],
        runtime_s=time.time() - t0))
    print(f"runtime {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
