"""Cases 15 and 16, the field records of Li et al. (2026): Gangxia (Shenzhen) and Suzhou, responses at alpha = 1.

Paper items: the alpha = 1 convergence from which alpha of Cases 15 and 16 is derived in field_cases_14_18.py (Table 2,
"Bending moment and convergence") and the measured horizontal convergence of Case 15, which is read from the digitized ring shapes.

Model:
  - Case 15: pit 140 m along x 32 m across the tunnels, stages 2 (He = 5.4 m) and 4 (He = 13.77 m), section x0 = 10 m;
    left and right tunnels analyzed alone (e = -8.2 and +9.4 m); 80 Gauss points per direction;
  - Case 16: pit 19 m along x 40 m across, He = 6.77 m, south tunnel at e = 7.0 m, center station of the record;
    60 Gauss points per direction;
  - ring with (EI)_r = eta Ec t^3/12, 360 points around the ring, full slip (psi = 0) and no slip (psi = 1e6);
  - bedded ring model: Eq. (33) with I = t^3/12 of the lining (Ec, t), as printed under Eq. (33).
Measured horizontal convergence of Case 15: the ring shapes of Li et al. (2026) Fig. 11 are magnified 350 times; the
radial displacement of a marker is (r - R0)/350 with R0 = 3.0 m, and the convergence is the sum at the two springline
markers (|z| < 0.6 m on the plot).
Inputs: data/cases/case15_shenzhen_gangxia.json, case16_suzhou.json; data/measured/li2026_gangxia_ring_points.csv,
li2026_suzhou_convergence.csv.
Output: results/case15_16_li2026_field.json.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tunnel_excavation import io
from tunnel_excavation.free_field import MindlinFreeField
from tunnel_excavation.ring import ring_response
from tunnel_excavation.bedded_ring import bedded_ring_response

NO_SLIP = 1e6          # psi of the no-slip limit


def ring_convergence(case, He, e, x0):
    """Vertical and horizontal convergence (mm) at alpha = 1: full slip, no slip and bedded ring model."""
    exc, tun, soil, num = case["excavation"], case["tunnel"], case["soil"], case["numerics"]
    theta = np.linspace(0, 2*np.pi, num["n_theta"], endpoint=False)
    ff = MindlinFreeField(exc["L"], exc["B"], He, exc["gamma"]*He, soil["nu"], soil["Es"], n_gauss=num["n_gauss"])
    c = dict(D=tun["D"], nu=soil["nu"], e=e, z0=tun["z0"])
    EI_ring = tun["eta"]*tun["Ec"]*tun["t"]**3/12
    out = {}
    for name, psi in (("full_slip", 0.0), ("no_slip", NO_SLIP)):
        r = ring_response(ff, c, theta, x0, tun["Ec"], tun["t"], EI_ring, psi=psi)
        out[name] = dict(dDv_mm=1e3*r["dDv"], dDh_mm=1e3*r["dDh"], Mmax=float(np.abs(r["M"]).max()))
    rb = bedded_ring_response(ff, c, theta, x0, tun["Ec"], tun["t"], EI_ring)
    out["bedded"] = dict(dDv_mm=1e3*rb["dDv"], dDh_mm=1e3*rb["dDh"], Mmax=float(np.abs(rb["M"]).max()), k_r=rb["k_r"])
    out["lambda"] = soil["Es"]*(tun["D"]/2)**3/EI_ring
    return out


def gangxia_measured_dDh(case):
    """Horizontal convergence (mm) of each ring of Li et al. (2026) Fig. 11, keyed by (stage, tunnel)."""
    R0 = case["measured_reading"]["R0"]
    mag = case["measured_reading"]["magnification"]
    rows = io.read_csv("measured", "li2026_gangxia_ring_points.csv")
    out = {}
    for key in sorted({(int(r["stage"]), r["tunnel"]) for r in rows}):
        pts = np.array([[float(r["x_plot_m"]), float(r["z_plot_m"])] for r in rows
                        if (int(r["stage"]), r["tunnel"]) == key])
        springline = np.abs(pts[:, 1]) < 0.6
        out[key] = float(1e3*(np.hypot(*pts[springline].T).sum() - 2*R0)/mag)
    return out


def axis_depth(case):
    """Axis depth from the final excavation depth and the clear distance from the base to the crown (Table 1)."""
    return case["excavation"]["He"] + case["excavation"]["crown_clearance"] + case["tunnel"]["D"]/2


def main():
    t_start = time.time()
    records, details, out = [], {}, {}

    # Case 15, Gangxia: two stages, two tunnels
    case = io.load_case(15)
    out["case15_z0_m"] = axis_depth(case)
    meas = gangxia_measured_dDh(case)
    for stage, He in case["excavation"]["stages"].items():
        n = int(stage.split()[-1])
        for tunnel, e in case["excavation"]["e"].items():
            r = ring_convergence(case, He, e, case["excavation"]["x0"])
            details[f"case15_stage{n}_{tunnel}"] = r
            out[f"case15_stage{n}_{tunnel}_dDh_measured_mm"] = meas[(n, tunnel)]
            records.append(dict(case=15, label=f"Gangxia S{n} {tunnel}", quantity="dDh", type="convergence",
                                measured=meas[(n, tunnel)], full_slip=r["full_slip"]["dDh_mm"],
                                no_slip=r["no_slip"]["dDh_mm"], bedded=r["bedded"]["dDh_mm"]))
            print(f"Case 15 stage {n} {tunnel:5s}: measured dDh {meas[(n, tunnel)]:.3f} | FS {r['full_slip']['dDh_mm']:.3f} "
                  f"NS {r['no_slip']['dDh_mm']:.3f} BR {r['bedded']['dDh_mm']:.3f} mm")

    # Case 16, Suzhou: south tunnel at the pit center
    case = io.load_case(16)
    out["case16_z0_m"] = axis_depth(case)
    x0 = case["excavation"]["x0"]
    rows = io.read_csv("measured", "li2026_suzhou_convergence.csv")
    center = min(rows, key=lambda row: abs(float(row["x_m"]) - x0))
    r = ring_convergence(case, case["excavation"]["He"], case["excavation"]["e"], x0)
    details["case16_center"] = r
    for q in ("dDh", "dDv"):
        records.append(dict(case=16, label="Suzhou", quantity=q, type="convergence", measured=float(center[f"{q}_mm"]),
                            full_slip=r["full_slip"][f"{q}_mm"], no_slip=r["no_slip"][f"{q}_mm"], bedded=r["bedded"][f"{q}_mm"]))
        print(f"Case 16 {q}: measured {float(center[f'{q}_mm']):.3f} | FS {r['full_slip'][f'{q}_mm']:.3f} "
              f"NS {r['no_slip'][f'{q}_mm']:.3f} BR {r['bedded'][f'{q}_mm']:.3f} mm")

    out.update(records=records, details=details,
               note="Responses at alpha = 1 (mm). Case 15 measured values from the ring shapes of Li et al. (2026) Fig. 11 "
                    "(R0 = 3.0 m, magnification 350); Case 16 measured values at the pit center of Fig. 13 of Li et al. (2026).")
    io.save_results("case15_16_li2026_field", out)
    print(f"runtime {time.time() - t_start:.1f} s")


if __name__ == "__main__":
    main()
