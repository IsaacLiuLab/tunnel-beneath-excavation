"""Plot helpers shared by the figure scripts: a common style and ring diagrams.

A ring diagram draws a quantity around the lining (angle from the crown, clockwise toward +y as seen in the figures)
as a radius: r = (v - vmin)/(vmax - vmin). The thick circle marks zero; curves inside it are negative (a decrease in
earth pressure, or inner-fiber tension for the moment).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FONT_SIZE = 9
plt.rcParams.update({"font.size": FONT_SIZE, "axes.titlesize": FONT_SIZE, "axes.labelsize": FONT_SIZE,
                     "legend.fontsize": FONT_SIZE - 1, "xtick.labelsize": FONT_SIZE - 1, "ytick.labelsize": FONT_SIZE - 1,
                     "font.family": "serif", "mathtext.fontset": "stix", "axes.unicode_minus": True,
                     "savefig.dpi": 300, "figure.dpi": 100})

COLORS = dict(full_slip="#C0392B", no_slip="#16808A", bedded="0.35", measured="k", fe="k",
              blue="#1F5FB4", green="#2CA02C", purple="#8C4FB0", orange="#E08E0B")
STYLE = dict(full_slip=dict(c=COLORS["full_slip"], ls="-", lw=1.6),
             no_slip=dict(c=COLORS["no_slip"], ls=(0, (5, 1.5)), lw=1.5),
             bedded=dict(c=COLORS["bedded"], ls=(0, (3, 1.2, 1, 1.2)), lw=1.3),
             fe=dict(c="k", ls=(0, (1, 1.3)), lw=1.4),
             measured=dict(ls="none", marker="s", ms=5, mfc="k", mec="k"))


class RingAxes(object):
    """Ring diagram on a Cartesian axes with equal aspect."""

    def __init__(self, ax, vmin, vmax, step, label, spoke=30):
        self.ax, self.vmin, self.vmax = ax, vmin, vmax
        phi = np.linspace(0, 2*np.pi, 361)
        for v in np.arange(vmax, vmin - 1e-9, -step):
            r = self.r(v)
            if r <= 1e-9 or abs(v) < 1e-9:
                continue
            ax.plot(r*np.sin(phi), r*np.cos(phi), c="0.8", lw=0.5, zorder=1)
            ax.text(0.02, r, f"{v:g}".replace("-", "−"), fontsize=FONT_SIZE - 2, color="0.4", ha="left", va="bottom", zorder=1)
        r0 = self.r(0.0)
        ax.plot(r0*np.sin(phi), r0*np.cos(phi), c="k", lw=1.4, zorder=2)
        for a in np.arange(0, 360, spoke):
            t = np.radians(a)
            ax.plot([0, np.sin(t)], [0, np.cos(t)], c="0.85", lw=0.5, zorder=0)
            ax.text(1.12*np.sin(t), 1.12*np.cos(t), f"{a:g}°" if a == 0 else f"{a:g}", ha="center", va="center",
                    fontsize=FONT_SIZE - 1)
        ax.text(-1.32, 0, label, rotation=90, ha="center", va="center")
        ax.set_xlim(-1.42, 1.25)
        ax.set_ylim(-1.25, 1.25)
        ax.set_aspect("equal")
        ax.axis("off")

    def r(self, v):
        return (np.asarray(v, float) - self.vmin)/(self.vmax - self.vmin)

    def _xy(self, theta_deg, v, close=True):
        t = np.radians(np.asarray(theta_deg, float))
        o = np.argsort(t)
        t, rr = t[o], self.r(np.asarray(v, float)[o])
        if close:
            t, rr = np.r_[t, t[:1]], np.r_[rr, rr[:1]]
        return rr*np.sin(t), rr*np.cos(t)

    def line(self, theta_deg, v, **kw):
        x, y = self._xy(theta_deg, v)
        return self.ax.plot(x, y, zorder=3, **kw)

    def band(self, theta_deg, lo, hi, color, alpha=0.2):
        t = np.radians(np.asarray(theta_deg, float))
        o = np.argsort(t)
        t = np.r_[t[o], t[o][:1]]
        r1 = np.r_[self.r(np.asarray(lo)[o]), self.r(np.asarray(lo)[o][:1])]
        r2 = np.r_[self.r(np.asarray(hi)[o]), self.r(np.asarray(hi)[o][:1])]
        xs = np.r_[r1*np.sin(t), (r2*np.sin(t))[::-1]]
        ys = np.r_[r1*np.cos(t), (r2*np.cos(t))[::-1]]
        return self.ax.fill(xs, ys, color=color, alpha=alpha, lw=0, zorder=2)

    def points(self, theta_deg, v, **kw):
        t = np.radians(np.asarray(theta_deg, float))
        rr = self.r(v)
        style = dict(STYLE["measured"])
        style.update(kw)
        return self.ax.plot(rr*np.sin(t), rr*np.cos(t), zorder=4, **style)


def panel_title(ax, text):
    ax.set_title(text, loc="left", pad=4)


def save(fig, path=None):
    """Figures are not written; the figure is closed after the plotted data have been collected."""
    plt.close(fig)
    return path
