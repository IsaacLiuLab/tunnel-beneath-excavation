"""Harmonic coefficients of measured ring data and the unloading coefficient alpha derived from measured responses ("Cases and parameters" and "Consistency across stages and response types")."""
import numpy as np


def harmonic_coefficients(theta_deg, v, n=3, cos_only=False):
    """Harmonic coefficients of values measured at a few angles (degrees from the crown).

    cos_only: coefficients [a_0, a_1, a_2, ...] with as many cosine terms as points (symmetric half-ring data).
    Otherwise the series a_0 + sum_{k<=n} (a_k cos k theta + b_k sin k theta) is solved for the values and [a_0, a_1, a_2] returned."""
    t = np.radians(np.asarray(theta_deg, float))
    v = np.asarray(v, float)
    if cos_only:
        A = np.array([np.cos(k*t) for k in range(len(t))]).T
        return np.linalg.lstsq(A, v, rcond=None)[0]
    cols = [np.ones_like(t)]
    for k in range(1, n + 1):
        cols += [np.cos(k*t), np.sin(k*t)]
    c = np.linalg.lstsq(np.array(cols).T, v, rcond=None)[0]
    return np.array([c[0], c[1], c[3]])


def five_term_harmonics(theta_deg, v):
    """Coefficients a_0, a_1, b_1, a_2, b_2 of the five-term series through the values (used for the eight pressure cells of Zheng et al. 2010)."""
    t = np.radians(np.asarray(theta_deg, float))
    X = np.column_stack([np.ones_like(t), np.cos(t), np.sin(t), np.cos(2*t), np.sin(2*t)])
    return np.linalg.lstsq(X, np.asarray(v, float), rcond=None)[0]


def type_weights(names):
    """Equal weight for each response type: the type is the name before " He=" (e.g. "dDv D He=3" -> "dDv D")."""
    t = np.array([n.split(" He=")[0] for n in names])
    w = np.array([1.0/np.sum(t == x) for x in t])
    return w/w.sum()


def alpha_from_ratios(computed, measured, weights=None):
    """alpha of a case from its measured responses; responses are linear in alpha (computed at alpha = 1).

    alpha is the weighted geometric mean of measured/computed: ln alpha = -sum w ln(computed/measured), the value that
    minimizes the weighted sum of squared logarithmic ratios. Returns alpha and the residuals ln(alpha computed/measured)."""
    p = np.asarray(computed, float)
    m = np.asarray(measured, float)
    w = np.ones_like(p)/p.size if weights is None else np.asarray(weights)/np.sum(weights)
    lr = np.log(np.abs(p/m))
    la = -np.sum(w*lr)
    return float(np.exp(la)), lr + la


def ratio_stats(residuals):
    """Share of log-ratios within 0.8-1.25 (|ln r| <= ln 1.25), rms and median absolute error in percent."""
    res = np.asarray(residuals)
    return dict(n=int(res.size), within25=float(np.mean(np.abs(res) <= np.log(1.25))),
                rms_log=float(np.sqrt(np.mean(res**2))), median_abs_pct=float(100*(np.exp(np.median(np.abs(res))) - 1)))
