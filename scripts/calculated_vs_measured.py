"""Fig. 11: calculated against measured responses of all cases (numbers: case numbers of Table 1).

(a) uniform component |a0| (Cases 1 and 9-11) and crown pressure of Case 8; (b) cos 2theta component |a2| (Cases 1 and
9-11; no-slip values as separate points, positive no-slip a2 of Cases 1 and 11 not shown); (c) moment amplitude M2
(Cases 1, 2 and 5-7) with no slip and the bedded ring model; (d) convergence (Cases 1, 3, 4, 8 and 14-18) with the bedded
ring model; (e) heave (Cases 3-7, 12-14, 17 and 18). Filled circles: full slip with alpha of the case; open circles: full
slip with alpha = 1 (Cases 8-11; Case 2 uses the parameters of Case 1). Full-slip and no-slip values of a
case are plotted against the same measured value.

Case numbers: panels (a)-(c) label the full-slip values; panels (d) and (e) label the values
outside 0.8-1.25 times the measured value and some others (no number in the dense clusters of (d), Cases 15, 16 and 18);
Table 2 lists all values. Each number stands next to its point or at the end of a leader no longer than 6 mm. The
placement routine below rejects any position where a number touches a marker, a line, the frame, another number or
another leader, where a leader crosses a marker, a solid line or another leader, or where the number is nearer to another
point than to its own. Points that coincide on the plot share one number (Cases 9 and 10 in (b), Cases 4 and 14 in (d)).

Input: results/accuracy_statistics.json. Output: results/calculated_vs_measured.json.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tunnel_excavation import io
from tunnel_excavation.plotting import plt, COLORS, panel_title, save
from matplotlib.lines import Line2D

RED, BLUE = COLORS["full_slip"], COLORS["blue"]
MARK = dict(ms=5.5, mew=1.0, ls="none", zorder=3)
BEDDED = dict(marker="D", mfc="0.6", mec="0.35", ms=4.5, mew=1.0, ls="none", zorder=3)

LABEL_FONT = 9
CLEAR = 2.0                 # a number with a leader keeps this clearance (pt) from every other point
MAX_LEADER_PT = 17.0        # 6 mm
MIN_LEADER_PT = 5.0
# Offsets and search radii are scaled by K for the 9 pt numbers and 5.5 pt markers used here.
K = 0.7
NEAR = [(K*r*np.cos(a), K*r*np.sin(a)) for r in (11, 13) for a in np.radians(np.arange(0, 360, 22.5))] + \
       [(K*r*np.cos(a), K*r*np.sin(a)) for r in (15, 17, 19, 21) for a in np.radians(np.arange(0, 360, 15))]
FAR = [(f*r*np.cos(a), f*r*np.sin(a)) for f in (K, 1.0) for r in (18, 21, 24, 27, 30) for a in np.radians(np.arange(0, 360, 7.5))]


def frame(ax, lim, name, title, ticks):
    """Log axes with the 1:1 line and the ratios 0.8 and 1.25."""
    x = np.array(lim)
    ax.plot(x, x, c="0.25", lw=0.9, zorder=1)
    ax.plot(x, 0.8*x, c="0.45", lw=0.8, ls=":", zorder=1)
    ax.plot(x, 1.25*x, c="0.45", lw=0.8, ls=":", zorder=1)
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel=f"Measured {name}", ylabel=f"Calculated {name}")
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.set_yticklabels([f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_aspect("equal")
    panel_title(ax, title)


def point(ax, measured, calculated, alpha_derived):
    ax.plot(abs(measured), abs(calculated), marker="o", mfc=RED if alpha_derived else "white", mec=RED, **MARK)


# ---------------------------------------------------------------------------------------------------------------------
# Placement of the case numbers
# ---------------------------------------------------------------------------------------------------------------------

def _geometry(fig, ax):
    """Display-space markers (X, Y, half size) and polylines of the lines of ax."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    tr = ax.transData
    marks, paths, lines = [], [], []
    for ln in ax.lines:
        xy = tr.transform(np.column_stack([ln.get_xdata(), ln.get_ydata()]))
        if ln.get_marker() not in ("None", "", None):
            h = 0.5*(ln.get_markersize() + ln.get_markeredgewidth())*fig.dpi/72
            marks += [(X, Y, h) for X, Y in xy]
        if ln.get_linestyle() not in ("None", "", None):
            xs = np.linspace(xy[:, 0].min(), xy[:, 0].max(), 800)
            o = np.argsort(xy[:, 0])
            paths.append(np.column_stack([xs, np.interp(xs, xy[o, 0], xy[o, 1])]))
            lines.append(ln)
    return r, tr, marks, paths, lines


def _problems(b, own, marks, paths, others, axb, pt):
    """What the text box b (display units) touches; own = (X, Y) of its point."""
    x0, y0, x1, y1 = b.x0 - pt, b.y0 - pt, b.x1 + pt, b.y1 + pt
    why = []
    if not (axb.x0 + 2*pt < x0 and axb.y0 + 2*pt < y0 and axb.x1 - 2*pt > x1 and axb.y1 - 2*pt > y1):
        why.append("frame")
    if any(x0 < X + h and x1 > X - h and y0 < Y + h and y1 > Y - h for X, Y, h in marks):
        why.append("marker")
    if any(((p[:, 0] > x0) & (p[:, 0] < x1) & (p[:, 1] > y0) & (p[:, 1] < y1)).any() for p in paths):
        why.append("line")
    if any(x0 < o.x1 and x1 > o.x0 and y0 < o.y1 and y1 > o.y0 for o in others):
        why.append("label")
    cx, cy = 0.5*(b.x0 + b.x1), 0.5*(b.y0 + b.y1)
    d_own = np.hypot(cx - own[0], cy - own[1])
    far_marks = [(X, Y) for X, Y, h in marks if np.hypot(X - own[0], Y - own[1]) > 3*pt]
    if any(np.hypot(cx - X, cy - Y) < d_own + 2*pt for X, Y in far_marks):
        why.append("nearer to another point")
    # a number far from its point must be well clear of every other point
    elif d_own > 13.5*K*pt and any(np.hypot(cx - X, cy - Y) < 1.5*d_own for X, Y in far_marks):
        why.append("nearer to another point")
    return why


def _seg_hits(p0, p1, marks, paths, boxes, own, pt):
    """True if the leader p0-p1 passes through another marker, a solid line or a text box."""
    s = np.linspace(0.0, 1.0, 60)[:, None]
    P = np.asarray(p0) + s*(np.asarray(p1) - np.asarray(p0))
    for X, Y, h in marks:
        if np.hypot(X - own[0], Y - own[1]) > 3*pt and (np.hypot(P[:, 0] - X, P[:, 1] - Y) < h + pt).any():
            return True
    for p in paths:
        yi = np.interp(P[:, 0], p[:, 0], p[:, 1], left=np.nan, right=np.nan)
        d = P[:, 1] - yi
        d = d[~np.isnan(d)]
        if d.size and (np.sign(d).min() != np.sign(d).max() or (np.abs(d) < pt).any()):
            return True
    return any(((P[:, 0] > b.x0 - pt) & (P[:, 0] < b.x1 + pt) & (P[:, 1] > b.y0 - pt) & (P[:, 1] < b.y1 + pt)).any() for b in boxes)


def _cross(a, b, c, d):
    """True if the segments a-b and c-d intersect."""
    def side(p, q, r):
        return np.sign((q[0] - p[0])*(r[1] - p[1]) - (q[1] - p[1])*(r[0] - p[0]))
    return side(a, b, c) != side(a, b, d) and side(c, d, a) != side(c, d, b)


def _edge(b, X, Y):
    """Point of the box b nearest to (X, Y)."""
    return min(max(X, b.x0), b.x1), min(max(Y, b.y0), b.y1)


def _exit(own, u, shared):
    """Distance along the unit vector u from own at which the ray leaves every marker of shared."""
    t = 0.0
    for X, Y, h in shared:
        c = np.array([X, Y]) - own
        b = c @ u
        d2 = c @ c - h*h
        if b*b - d2 >= 0:
            t = max(t, b + np.sqrt(b*b - d2))
    return t


def label_cases(fig, ax, items):
    """Write one number per item (text, (x, y) of the point, preferred offset in points[, clearance]).

    The number stands next to the point if a clear spot exists that is nearer to this point than to any other; otherwise
    it is moved away and joined to the point by a straight leader (5-17 pt) that crosses no marker, solid line, number or
    other leader. Prints any number that cannot be placed."""
    r, tr, marks, paths, lines = _geometry(fig, ax)
    solid = [p for ln, p in zip(lines, paths) if ln.get_linestyle() not in (":", "dotted")]
    axb = ax.get_window_extent(r)
    pt = fig.dpi/72
    placed, leaders, bad = [], [], 0
    key = ax.get_title(loc="left")[:3]
    for it in items:
        s, xy, pref = it[:3]
        pref = (K*pref[0], K*pref[1])
        clear = it[3] if len(it) > 3 else CLEAR
        own = tr.transform(xy)
        shared = [m for m in marks if np.hypot(m[0] - own[0], m[1] - own[1]) < 3*pt] or [(own[0], own[1], 3.8*pt)]
        done = None
        for stage, offs in (("near", [pref] + NEAR), ("leader", [pref] + FAR)):
            for off in offs:
                t = ax.annotate(s, xy, xytext=off, textcoords="offset points", fontsize=LABEL_FONT, color="0.1",
                                ha="center", va="center", zorder=5)
                b = t.get_window_extent(r)
                why = _problems(b, own, marks, paths, placed, axb, 1.0*pt)
                seg = None
                if stage == "leader":
                    why = [w for w in why if w != "nearer to another point"]
                    others = [m for m in marks if np.hypot(m[0] - own[0], m[1] - own[1]) > 3*pt]
                    if "marker" in _problems(b, own, others, [], [], axb, clear*pt):
                        why.append("text near another point")
                    e = _edge(b, *own)
                    v = np.array(e) - own
                    L = np.hypot(*v)
                    if L < 1e-6:
                        t.remove()
                        continue
                    p0 = own + v/L*(_exit(own, v/L, shared) + 0.4*pt)
                    p1 = np.array(e) - v/L*1.0*pt
                    seg = (p0, p1)
                    length = np.hypot(*(p1 - p0))
                    if length > MAX_LEADER_PT*pt:
                        why.append("leader > 6 mm")
                    elif length < MIN_LEADER_PT*pt:
                        why.append("leader < 5 pt")
                    elif _seg_hits(p0, p1, marks, solid, placed, own, 0.6*pt) or any(_cross(p0, p1, q0, q1) for q0, q1 in leaders):
                        why.append("leader crosses")
                if not why:
                    done = (stage, off, b, seg)
                    break
                t.remove()
            if done:
                break
        if not done:
            bad += 1
            print("LAYOUT:", key, repr(s), "not placed")
            continue
        stage, off, b, seg = done
        placed.append(b)
        if stage == "leader":
            leaders.append(seg)
            p0, p1 = (tr.inverted().transform(q) for q in seg)
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], c="0.25", lw=0.7, zorder=4, solid_capstyle="butt")
    print(key, len(items), "numbers,", bad, "layout problems")


def main():
    rows = io.load_results("accuracy_statistics")["rows"]
    select = lambda *prefixes: [r for r in rows if r["quantity"].startswith(prefixes)]

    def pt(case, qty, label=None):
        """(measured, full slip) magnitudes of the single row matching case, quantity and label."""
        m = [r for r in rows if r["case"] == case and r["quantity"] == qty and (label is None or r["label"] == label)]
        assert len(m) == 1, (case, qty, label, len(m))
        return abs(m[0]["measured"]), abs(m[0]["full_slip"])

    def mid(*points):
        """Geometric mean of points that coincide on the log-log plot."""
        return tuple(np.exp(np.log(np.array(points)).mean(axis=0)))

    # case numbers: (text, point, preferred offset in points); panel (a)-(c): every full-slip value, (d), (e): values
    # outside 0.8-1.25 and some others
    numbers = [
        [("1", pt(1, "a0"), (-18, 6)), ("8", pt(8, "crown dp x=0"), (15, -15)),
         ("9", pt(9, "a0", "Li 2025 He=4"), (-11, 0)), ("9", pt(9, "a0", "Li 2025 He=8"), (-11, 0)),
         ("9", pt(9, "a0", "Li 2025 He=12"), (-11, 0)), ("10", pt(10, "a0", "Cheng left"), (13, 0)),
         ("11", pt(11, "a0", "Yao"), (15, -15))],
        [("9", pt(9, "a2", "Li 2025 He=4"), (-11, 0)),
         ("9, 10", mid(pt(9, "a2", "Li 2025 He=8"), pt(10, "a2", "Cheng right")), (0, 12)),
         ("9", pt(9, "a2", "Li 2025 He=12"), (11, 0)),
         ("1", pt(1, "a2"), (-6, -19)), ("11", pt(11, "a2", "Yao"), (-16, 8))],     # "10" of the left tunnel omitted (beside "11")
        [("5", pt(5, "M2"), (11, 0)), ("2", pt(2, "M2"), (11, 0)), ("1", pt(1, "M2"), (14, 14)),
         ("6", pt(6, "M2"), (-11, 0)), ("7", pt(7, "M2"), (-11, 0))],
        [("3", pt(3, "dDv He=3"), (-11, 0)),
         ("4, 14", mid(pt(4, "dDh He=3"), pt(14, "dDh", "York Mills NB")), (19, -4), 1.0),
         ("8", pt(8, "dDv x=10"), (-11, 0)), ("1", pt(1, "dDv He=3"), (11, 0)),
         ("17", pt(17, "dDv", "Shenzhen"), (12, 0))],
        [("3", pt(3, "crown heave"), (-4.7, 17.4)), ("4", pt(4, "crown heave"), (0, 11)),
         ("12", pt(12, "crown heave", "Changsha, stage 1 (He = 1.5 m)"), (12, 0)),
         ("18", pt(18, "axis heave", "Hangzhou"), (-12, 0)), ("13", pt(13, "axis heave", "Shanghai Bund"), (12, 0)),
         ("5", pt(5, "crown heave"), (-11, 0)),
         ("6", pt(6, "crown heave"), (5, -17)), ("17", pt(17, "crown heave", "Shenzhen"), (-12, 0))],
    ]

    fig, axs = plt.subplots(3, 2, figsize=(6.5, 9.0), layout="constrained")

    ax = axs[0, 0]
    frame(ax, (25, 400), "|$a_0$| (kPa)", "(a) Uniform component |$a_0$|", [30, 100, 300])
    for r in select("a0", "crown dp"):
        point(ax, r["measured"], r["full_slip"], r["alpha_derived"])

    ax = axs[0, 1]
    frame(ax, (8, 200), "|$a_2$| (kPa)", r"(b) cos 2$\theta$ component |$a_2$|", [10, 30, 100])
    for r in select("a2"):
        point(ax, r["measured"], r["full_slip"], r["alpha_derived"])
        if r["no_slip"] is not None and r["no_slip"] < 0:
            ax.plot(abs(r["measured"]), abs(r["no_slip"]), marker="s", mfc="white", mec=BLUE, **MARK)

    ax = axs[1, 0]
    frame(ax, (35, 220), "$M_2$ (kN·m/m)", "(c) Moment amplitude, $n$ = 2", [50, 100, 200])
    for r in select("M2"):
        point(ax, r["measured"], r["full_slip"], r["alpha_derived"])
        if r["no_slip"] is not None:
            ax.plot(abs(r["measured"]), abs(r["no_slip"]), marker="s", mfc="white", mec=BLUE, **MARK)
        if r["bedded"] is not None:
            ax.plot(abs(r["measured"]), abs(r["bedded"]), **BEDDED)

    ax = axs[1, 1]
    frame(ax, (0.7, 20), "|Δ$D$| (mm)", "(d) Convergence |Δ$D$|", [1, 2, 5, 10, 20])
    for r in select("dD"):
        point(ax, r["measured"], r["full_slip"], r["alpha_derived"])
        if r["bedded"] is not None:
            ax.plot(abs(r["measured"]), abs(r["bedded"]), **BEDDED)

    ax = axs[2, 0]
    frame(ax, (0.6, 50), "heave (mm)", "(e) Heave", [1, 2, 5, 10, 20, 50])
    for r in select("crown heave", "axis heave"):
        point(ax, r["measured"], r["full_slip"], r["alpha_derived"])

    for ax, items in zip(list(axs.flat)[:5], numbers):
        label_cases(fig, ax, items)

    ax = axs[2, 1]
    ax.axis("off")
    handles = [Line2D([], [], marker="o", mfc=RED, mec=RED, **MARK), Line2D([], [], marker="o", mfc="white", mec=RED, **MARK),
               Line2D([], [], marker="s", mfc="white", mec=BLUE, **MARK), Line2D([], [], **BEDDED),
               Line2D([], [], c="0.25", lw=0.9), Line2D([], [], c="0.45", lw=0.8, ls=":")]
    labels = [r"Full slip, derived $\alpha$", r"Full slip, $\alpha$ = 1", "No slip", "Bedded ring model", "1:1",
              "Ratios 0.8 and 1.25"]
    ax.legend(handles, labels, loc="center left", frameon=False, labelspacing=0.9)
    save(fig)
    io.save_results("calculated_vs_measured", dict(rows=rows))
    print("done")


if __name__ == "__main__":
    main()
