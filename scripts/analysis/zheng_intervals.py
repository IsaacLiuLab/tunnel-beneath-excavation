"""Parameter intervals of Zheng et al. (2010) consistent with the Test A record (Case 1, "Consistency across stages and response types").

Mismatch J = weighted sum of the squared logarithms of the computed-to-measured ratios (equal weight per response type).
A parameter value lies in the interval when its profile satisfies n_obs ln(J/J_min) <= 3.84.
  alpha and E (all 11 values): profiles over a 241 x 240 grid of (alpha, E), wall factor beta = 0.5;
  wall factor beta (all 11 values): profile over beta = 0-1, with alpha optimal and E free;
  alpha and E from the earth pressure alone (a0 and a2): two values reproduced by two parameters, so the interval is
  obtained by adding a scatter of 5 kPa to the measured a0 and a2 (400 random draws, fixed seed) and taking the 5% and 95%
  quantiles of alpha and E derived again from the perturbed values (13 kPa, the leave-one-out spread of a2, is also reported).
The responses at moduli between the grid points of zheng_modulus_grid.py are interpolated linearly in log E.

Input: results/zheng_modulus_grid.json.
Output: results/zheng_intervals.json and .csv; the (alpha, E) region is used by zheng_parameter_region.py.
"""
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tunnel_excavation import io
from tunnel_excavation.measured_responses import alpha_from_ratios, type_weights

CHI2_95 = 3.84
BETA = 0.5
SEED = 20260929


def interval(xs, profile, n_obs):
    """Range of xs where n_obs ln(J/J_min) <= 3.84, and whether it reaches an end of the grid."""
    profile = np.asarray(profile)
    ok = n_obs*np.log(profile/profile.min()) <= CHI2_95
    return [float(np.min(np.asarray(xs)[ok])), float(np.max(np.asarray(xs)[ok]))], bool(ok[0] or ok[-1])


def main():
    t_start = time.time()
    grid = io.load_results("zheng_modulus_grid")
    E = np.array(grid["E_kPa"])
    base, wall = np.array(grid["base"]), np.array(grid["wall"])
    meas = np.array(grid["measured"])
    names = grid["names"]
    w_all = type_weights(names)
    E_fine = np.geomspace(E[0], E[-1], 240)
    A_fine = np.geomspace(0.2, 1.2, 241)
    B_fine = np.linspace(0.0, 1.0, 101)

    def responses(Es, beta):
        """Responses at alpha = 1 for modulus Es and wall factor beta, interpolated in log E."""
        P = base + beta*wall
        return np.array([np.interp(np.log(Es), np.log(E), P[:, j]) for j in range(P.shape[1])])

    def mismatch(p, m, w, a):
        if np.any(p/m <= 0):
            return np.inf                      # computed sign opposite to the measured one: not admissible
        return float(np.sum(w*np.log(a*p/m)**2))

    P_half = np.array([responses(e, BETA) for e in E_fine])
    out = dict(alpha_grid=A_fine, E_grid_kPa=E_fine, beta=BETA)
    for label, idx, w in (("all", np.arange(len(names)), w_all), ("pressure", np.array([0, 1]), np.array([0.5, 0.5]))):
        w = w/w.sum()
        J = np.array([[mismatch(P_half[j][idx], meas[idx], w, a) for j in range(len(E_fine))] for a in A_fine])
        n_obs = max(len(idx), 2)
        ia, je = np.unravel_index(np.argmin(J), J.shape)
        a_ci, a_edge = interval(A_fine, J.min(1), n_obs)
        e_ci, e_edge = interval(E_fine, J.min(0), n_obs)
        out[label] = dict(alpha_best=float(A_fine[ia]), E_best_kPa=float(E_fine[je]), alpha_interval=a_ci,
                          E_interval_kPa=e_ci, interval_reaches_grid_end=[a_edge, e_edge], n_obs=n_obs)
        if label == "all":
            out["J_all"] = J
        print(f"{label}: alpha {A_fine[ia]:.3f} [{a_ci[0]:.3f}, {a_ci[1]:.3f}], "
              f"E {E_fine[je]/1e3:.0f} MPa [{e_ci[0]/1e3:.0f}, {e_ci[1]/1e3:.0f}]")

    # earth pressure alone: scatter of the measured a0 and a2 propagated by random draws
    rng = np.random.default_rng(SEED)
    Pp = P_half[:, :2]
    scatter = {}
    for sigma in (5.0, 13.0):
        alphas, moduli = [], []
        for _ in range(400):
            m = meas[:2] + rng.normal(0, sigma, 2)
            if np.any(m >= 0):
                continue
            a_opt = np.exp(-np.mean(np.log(Pp/m), axis=1))
            J = np.sum(np.log(a_opt[:, None]*Pp/m)**2, axis=1)
            j = int(np.argmin(J))
            alphas.append(float(a_opt[j]))
            moduli.append(float(E_fine[j]))
        scatter[f"sigma{sigma:g}"] = dict(alpha_p5_p50_p95=np.percentile(alphas, [5, 50, 95]),
                                          E_p5_p50_p95_kPa=np.percentile(moduli, [5, 50, 95]), n=len(alphas))
        print(f"pressure alone, scatter {sigma:g} kPa: alpha {np.round(np.percentile(alphas, [5, 50, 95]), 3)}, "
              f"E {np.round(np.percentile(moduli, [5, 50, 95])/1e3, 0)} MPa")
    out["pressure_scatter"] = scatter

    # wall factor beta: alpha optimal, E free (every fourth modulus of the fine grid)
    profile, E_opt = [], []
    for b in B_fine:
        best = None
        for e in E_fine[::4]:
            p = responses(e, b)
            if np.any(p/meas <= 0):
                continue
            a, r = alpha_from_ratios(p, meas, w_all)
            J = float(np.sum(w_all*r**2))
            if best is None or J < best[0]:
                best = (J, e)
        profile.append(best[0])
        E_opt.append(best[1])
    b_ci, b_edge = interval(B_fine, profile, len(names))
    out["beta_profile"] = dict(beta=B_fine, J=profile, E_opt_kPa=E_opt, interval=b_ci, interval_reaches_grid_end=b_edge,
                               beta_best=float(B_fine[int(np.argmin(profile))]))
    print(f"beta: best {B_fine[int(np.argmin(profile))]:.2f}, interval [{b_ci[0]:.2f}, {b_ci[1]:.2f}]")

    s5 = scatter["sigma5"]
    out.update(
        interval_zheng_alpha_min=out["all"]["alpha_interval"][0], interval_zheng_alpha_max=out["all"]["alpha_interval"][1],
        interval_zheng_E_min_MPa=out["all"]["E_interval_kPa"][0]/1e3, interval_zheng_E_max_MPa=out["all"]["E_interval_kPa"][1]/1e3,
        interval_zheng_beta_min=b_ci[0], interval_zheng_beta_max=b_ci[1],
        interval_zheng_alpha_best=out["all"]["alpha_best"], interval_zheng_E_best_MPa=out["all"]["E_best_kPa"]/1e3,
        interval_zheng_beta_best=out["beta_profile"]["beta_best"],
        interval_zheng_pressure_alpha_min=float(s5["alpha_p5_p50_p95"][0]),
        interval_zheng_pressure_alpha_max=float(s5["alpha_p5_p50_p95"][2]),
        interval_zheng_pressure_E_min_MPa=float(s5["E_p5_p50_p95_kPa"][0])/1e3,
        interval_zheng_pressure_E_max_MPa=float(s5["E_p5_p50_p95_kPa"][2])/1e3,
        runtime_s=time.time() - t_start)
    io.save_results("zheng_intervals", out)

    rows = [("Zheng et al. (2010)", "alpha", f"{out['interval_zheng_alpha_min']:.2f} to {out['interval_zheng_alpha_max']:.2f}", "all 11 values"),
            ("Zheng et al. (2010)", "E (MPa)", f"{out['interval_zheng_E_min_MPa']:.0f} to {out['interval_zheng_E_max_MPa']:.0f}", "all 11 values"),
            ("Zheng et al. (2010)", "wall factor beta", f"{b_ci[0]:.2f} to {b_ci[1]:.2f}", "all 11 values"),
            ("Zheng et al. (2010)", "alpha, E (MPa)",
             f"{out['interval_zheng_pressure_alpha_min']:.2f} to {out['interval_zheng_pressure_alpha_max']:.2f}; "
             f"{out['interval_zheng_pressure_E_min_MPa']:.0f} to {out['interval_zheng_pressure_E_max_MPa']:.0f} (5 kPa scatter)",
             "earth pressure only")]
    with open(os.path.join(io.RESULTS, "zheng_intervals.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["Record", "Parameter", "Interval or finding", "Data used"])
        wr.writerows(rows)
    print(f"runtime {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
