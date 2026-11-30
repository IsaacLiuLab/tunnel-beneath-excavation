"""Parameter ranges of the Huang et al. (2014) tests, with the displacement-input beam.

Fixed values: k_HS = 1.0 (hardening-soil relation of the source, unscaled), eta = 0.70 and zeta = 0.17 (source).
Profiles of the mismatch J = 0.5 mean(moment log ratios^2) + 0.5 mean(heave log ratios^2); for every parameter set alpha is derived
as the geometric mean of the ratios measured/calculated, with equal weight for moment and heave:
  eta    0.30 ... 1.00 in steps of 0.025 at k_HS = 1.0, zeta = 0.17
  k_HS   0.5 ... 1.5 at eta = 0.70, zeta = 0.17 (only alpha/Es is identified; values with alpha > 1 are excluded)
  zeta   0.05 ... 1.0 at k_HS = 1.0, eta = 0.70
Interval of one parameter: n_obs ln(J/J_min) <= 3.84, n_obs = 29; interval ends interpolated linearly between grid
points. Convergence of the eta interval: the same rule on the coarser sub-grids (steps 0.05 and 0.10).
Output: results/huang_parameter_ranges.json. Run this script before huang_tests.py, which reads the eta interval.
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "analysis"))
from tunnel_excavation.io import save_results
import huang_model as H

K0, ETA0, ZETA0 = 1.0, 0.70, 0.17
ETA_GRID = [round(v, 3) for v in np.arange(0.30, 1.0001, 0.025)]
K_GRID = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5]
ZETA_GRID = [0.05, 0.1, 0.17, 0.3, 0.5, 0.75, 1.0]
CHI2_95 = 3.84


def run(args):
    k, eta, zeta, cs, E_HS = args
    ev = H.evaluate(k, eta, zeta, cs=cs, E_HS=E_HS)
    lm, lh = H.residuals(ev)
    alpha, la = H.derive_alpha(lm, lh)
    return (k, eta, zeta), dict(alpha=alpha, J=H.mismatch(lm, lh, la), n=int(lm.size + lh.size))


def interval(values, profile, n):
    """Interval with linearly interpolated ends; flags tell whether an end is a grid edge."""
    v, g = np.asarray(values, float), n*np.log(np.asarray(profile, float)/np.nanmin(profile)) - CHI2_95
    ok = np.where(g <= 0)[0]
    lo, hi = ok.min(), ok.max()
    a = v[lo] if lo == 0 else v[lo - 1] + (v[lo] - v[lo - 1])*g[lo - 1]/(g[lo - 1] - g[lo])
    b = v[hi] if hi == len(v) - 1 else v[hi] + (v[hi + 1] - v[hi])*g[hi]/(g[hi] - g[hi + 1])
    return [float(a), float(b)], bool(lo == 0), bool(hi == len(v) - 1)


def parabola_minimum(values, profile):
    i = int(np.nanargmin(profile))
    if i == 0 or i == len(values) - 1:
        return float(values[i])
    x, y = np.asarray(values[i - 1:i + 2], float), np.asarray(profile[i - 1:i + 2], float)
    c = np.polyfit(x, y, 2)
    return float(-c[1]/(2*c[0]))


def main():
    t0 = time.time()
    cs = H.cases()
    E_HS = H.stage_moduli(cs, 1.0)
    keys = ([(K0, e, ZETA0) for e in ETA_GRID] + [(k, ETA0, ZETA0) for k in K_GRID if k != K0]
            + [(K0, ETA0, z) for z in ZETA_GRID if z != ZETA0])
    with Pool(int(os.environ.get("TBE_POOL", "8"))) as pool:
        out = dict(pool.map(run, [(k, e, z, cs, E_HS) for k, e, z in keys]))
    n = out[(K0, ETA0, ZETA0)]["n"]
    eta_J = [out[(K0, e, ZETA0)]["J"] for e in ETA_GRID]
    eta_A = [out[(K0, e, ZETA0)]["alpha"] for e in ETA_GRID]
    k_J = [out[(k, ETA0, ZETA0)]["J"] for k in K_GRID]
    k_A = [out[(k, ETA0, ZETA0)]["alpha"] for k in K_GRID]
    z_J = [out[(K0, ETA0, z)]["J"] for z in ZETA_GRID]
    z_A = [out[(K0, ETA0, z)]["alpha"] for z in ZETA_GRID]
    eta_ci, eta_lo_edge, eta_hi_edge = interval(ETA_GRID, eta_J, n)
    coarse = {}
    for step in (2, 4):                                                # sub-grids with steps 0.05 and 0.10
        ci, _, _ = interval(ETA_GRID[::step], eta_J[::step], n)
        coarse[f"step_{0.025*step:.3f}"] = dict(interval=ci, best=parabola_minimum(ETA_GRID[::step], eta_J[::step]))
    k_ok = [a <= 1.0 for a in k_A]
    kv, kj = [k for k, o in zip(K_GRID, k_ok) if o], [j for j, o in zip(k_J, k_ok) if o]
    k_ci, k_lo_edge, k_hi_edge = interval(kv, kj, n)
    z_ci, z_lo_edge, z_hi_edge = interval(ZETA_GRID, z_J, n)
    res = dict(
        k_fixed=K0, eta_fixed=ETA0, zeta_fixed=ZETA0, n_obs=n,
        eta_grid=ETA_GRID, eta_profile=eta_J, eta_alpha=eta_A,
        k_grid=K_GRID, k_profile=k_J, k_alpha=k_A, zeta_grid=ZETA_GRID, zeta_profile=z_J, zeta_alpha=z_A,
        eta_interval=eta_ci, eta_interval_coarser_grids=coarse,
        eta_interval_reaches_grid_edge=[eta_lo_edge, eta_hi_edge],
        k_interval=k_ci, k_interval_reaches_grid_edge=[k_lo_edge, k_hi_edge],
        zeta_interval=z_ci, zeta_interval_reaches_grid_edge=[z_lo_edge, z_hi_edge],
        huang_best_eta=parabola_minimum(ETA_GRID, eta_J), huang_best_eta_grid=ETA_GRID[int(np.argmin(eta_J))],
        huang_best_kHS=K0,
        huang_J_at_source_eta=out[(K0, ETA0, ZETA0)]["J"], huang_J_min_eta=float(min(eta_J)),
        huang_source_eta_inside_interval=bool(eta_ci[0] <= ETA0 <= eta_ci[1]),
        huang_alpha_at_source_values=out[(K0, ETA0, ZETA0)]["alpha"],
        huang_eta_interval_min=eta_ci[0], huang_eta_interval_max=eta_ci[1],
        huang_kHS_interval_min=k_ci[0], huang_kHS_interval_max=k_ci[1],
        huang_kHS_profile_min=min(kv), huang_kHS_profile_max=max(kv),
        huang_kHS_mismatch_spread_pct=float(100*(max(kj)/min(kj) - 1)),
        huang_kHS_largest_with_alpha_le_1=max(kv),
        huang_zeta_interval_min=z_ci[0], huang_zeta_interval_max=z_ci[1],
        huang_zeta_mismatch_spread_0p05_to_1_pct=float(100*(max(z_J)/min(z_J) - 1)),
        runtime_s=time.time() - t0)
    save_results("huang_parameter_ranges", res)
    print(f"eta: best {res['huang_best_eta']:.3f}, interval {eta_ci} (coarser grids {coarse}); k_HS interval {k_ci} "
          f"(alpha <= 1 up to {max(kv)}), spread {res['huang_kHS_mismatch_spread_pct']:.1f}%; zeta interval {z_ci}, spread "
          f"{res['huang_zeta_mismatch_spread_0p05_to_1_pct']:.1f}%; alpha at source values {res['huang_alpha_at_source_values']:.4f}; "
          f"{res['runtime_s']:.0f} s")


if __name__ == "__main__":
    main()
