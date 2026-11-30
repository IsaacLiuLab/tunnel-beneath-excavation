"""Closed-form moment ratio Q_F (Eqs. 35-37) with the springs and parameters of Li et al. (2026), Discussion, "Earth pressure and lining response".

Paper items (Discussion, "Earth pressure and lining response"): with their springs (Zhang et al. 2023) and parameters (lambda = 12-73), Eqs. 35-37 give Q_F for
no slip and full slip with radial springs and with radial and tangential springs. The factors quoted in the same paragraph
from Li et al. (2026) are not computed here.

Springs of Zhang et al. (2023), as used by Li et al. (2026), with r = R and mu = nu:
  k_r = eta_z 3 Es / [r (5 - 6 mu)(1 + mu)],  eta_z = 1 + 0.0014 [(EI)_r/(Es r^3) + 0.006]^(-0.93),  k_t = Es / [r (1 + mu)]
Parameter set of Li et al. (2026): D = 6.2 m, t = 0.35 m, lining E = 24.15 GPa (full section, (EI)_r = E t^3/12), nu = 0.3,
Es = 35, 70, 140 and 210 MPa (values of that study). The printed ranges are the extremes over these four moduli; the extremes over the
continuous range lambda = 12.1-72.5 are stored as well.

Output: results/moment_ratio_li2026.json
Runtime: under 1 s.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tunnel_excavation.moment_ratio import moment_ratio, flexibility_ratio
from tunnel_excavation.io import save_results

R_LI = 6.2/2
EI_LI = 24.15e6*0.35**3/12          # kN m2/m
NU_LI = 0.3
ES_LI = np.array([35e3, 70e3, 140e3, 210e3])     # kPa


def zhang_springs(EI_ring, r, Es, mu):
    """Radial and tangential spring stiffness of Zhang et al. (2023) (kPa/m)."""
    eta_z = 1 + 0.0014*(EI_ring/(Es*r**3) + 0.006)**(-0.93)
    return eta_z*3*Es/(r*(5 - 6*mu)*(1 + mu)), Es/(r*(1 + mu))


def ratios(Es):
    k_r, k_t = zhang_springs(EI_LI, R_LI, Es, NU_LI)
    fs_r, ns_r = moment_ratio(EI_LI, R_LI, Es, NU_LI, k_r)
    fs_rt, ns_rt = moment_ratio(EI_LI, R_LI, Es, NU_LI, k_r, k_t)
    return dict(full_slip_radial=fs_r, no_slip_radial=ns_r, full_slip_radial_tangential=fs_rt,
                no_slip_radial_tangential=ns_rt)


def main():
    start = time.time()
    lam = flexibility_ratio(ES_LI, R_LI, EI_LI)
    q = ratios(ES_LI)
    lam_cont = np.linspace(lam.min(), lam.max(), 2001)
    q_cont = ratios(lam_cont*EI_LI/R_LI**3)
    out = dict(description="Q_F (Eqs. 35-37) with the springs of Zhang et al. (2023) and the parameter set of Li et al. (2026)",
               li_lambda_min=float(lam.min()), li_lambda_max=float(lam.max()))
    for key in ("no_slip_radial", "no_slip_radial_tangential", "full_slip_radial", "full_slip_radial_tangential"):
        out[f"qf_{key}_min"] = float(q[key].min())
        out[f"qf_{key}_max"] = float(q[key].max())
        out[f"qf_{key}_continuous_min"] = float(q_cont[key].min())
        out[f"qf_{key}_continuous_max"] = float(q_cont[key].max())
    out["points"] = [dict(Es=float(E), lam=float(lm), **{k: float(v[i]) for k, v in q.items()})
                     for i, (E, lm) in enumerate(zip(ES_LI, lam))]
    out["runtime_s"] = time.time() - start
    path = save_results("moment_ratio_li2026", out)
    for p in out["points"]:
        print("lambda %5.1f  no slip %.3f / %.3f  full slip %.3f / %.3f" % (p["lam"], p["no_slip_radial"],
              p["no_slip_radial_tangential"], p["full_slip_radial"], p["full_slip_radial_tangential"]))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
