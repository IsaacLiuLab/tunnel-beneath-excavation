"""Table 2 entries and Fig. 11 rows of Cases 1-4: Zheng et al. (2010) Tests A and B, Ng et al. (2015) CD68 and CD51.

Collects the values computed by the case analyses (no new calculation):
  Case 1: a0 and a2 at section A: measured and full slip as harmonic coefficients at the eight cell angles (case01_zheng_test_a.py),
          no slip and bedded ring model from the ring distributions (case01_earth_pressure.py); moment amplitude M2
          (case01_zheng_test_a.py); vertical convergence of section D at four stages (mm; percent of the inner diameter
          5.588 m times that diameter);
  Case 2: moment amplitude (case02_zheng_test_b.py), parameters of Case 1;
  Cases 3, 4: vertical and horizontal convergence at three stages (mm, D = 6 m; ng_convergence.py) and crown heave near
          the center (ng_crown_heave.py).
Signs as in the measurements. r = full slip / measured.

Input: results/case01_zheng_test_a.json, case01_earth_pressure.json, case02_zheng_test_b.json, ng_convergence.json,
       ng_crown_heave.json.
Output: results/table2_cases01_04.json (display values of Table 2) and results/rows_cases01_04.json (rows of Fig. 11).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tunnel_excavation import io


def main():
    c1 = io.load_results("case01_zheng_test_a")
    ep = io.load_results("case01_earth_pressure")
    c2 = io.load_results("case02_zheng_test_b")
    ng = io.load_results("ng_convergence")
    ch = io.load_results("ng_crown_heave")
    rows = []

    def add(case, label, quantity, measured, full_slip, no_slip=None, bedded=None, alpha_derived=True):
        rows.append(dict(case=case, label=label, quantity=quantity, measured=float(measured), full_slip=float(full_slip),
                         no_slip=None if no_slip is None else float(no_slip), bedded=None if bedded is None else float(bedded),
                         alpha_derived=alpha_derived))

    # Case 1: measured harmonics (cosine and sine terms up to n = 3), calculated full slip from the
    # responses at alpha of Case 1; no slip and bedded ring from the Fourier coefficients at section A
    lab1 = "Zheng et al. (2010), Test A"
    names, meas, calc = c1["names"], c1["measured"], c1["calculated"]
    add(1, lab1, "a0", meas[0], calc[0], ep["case01_a0_no_slip_kPa"], None)
    add(1, lab1, "a2", meas[1], calc[1], ep["case01_a2_no_slip_kPa"], ep["case01_a2_bedded_kPa"])
    add(1, lab1, "M2", c1["case01_M2_measured_kNm_per_m"], c1["case01_M2_full_slip_kNm_per_m"], None, c1["case01_M2_bedded_kNm_per_m"])
    D0 = c1["inner_diameter_m"]
    for i, n in enumerate(names):
        if n.startswith("dDv D"):
            add(1, lab1 + ", section D", "dDv He=" + n.split("He=")[1], meas[i]/100*D0*1e3, calc[i]/100*D0*1e3)
    add(2, "Zheng et al. (2010), Test B", "M2", c2["case02_M2_measured_kNm_per_m"], c2["case02_M2_full_slip_kNm_per_m"],
        c2["case02_M2_no_slip_kNm_per_m"], None, alpha_derived=False)
    for test, number, label in (("CD68", 3, "Ng et al. (2015), CD68"), ("CD51", 4, "Ng et al. (2015), CD51")):
        t = ng["tests"][test]
        for n, m, p in zip(t["names"], t["measured"], t["calculated"]):
            add(number, label, n, m/100*6.0*1e3, p/100*6.0*1e3)
        p = f"case{number:02d}"
        add(number, label, "crown heave", ch[f"{p}_crown_heave_measured_mm"], ch[f"{p}_crown_heave_full_slip_mm"])
    with open(os.path.join(io.RESULTS, "rows_cases01_04.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)

    d_rows = [r for r in rows if r["case"] == 1 and r["quantity"].startswith("dDv")]
    # a0 and a2 of Table 2: harmonic coefficients at the eight cell angles for both the measured and the calculated pressure (the
    # responses used for alpha); the Fourier coefficients of the calculated ring are kept as ..._ring
    out = dict(
        table2_case01_a0_measured_kPa=float(meas[0]), table2_case01_a2_measured_kPa=float(meas[1]),
        table2_case01_a0_full_slip_kPa=float(calc[0]), table2_case01_a2_full_slip_kPa=float(calc[1]),
        table2_case01_a0_full_slip_ring_kPa=ep["case01_a0_full_slip_kPa"], table2_case01_a2_full_slip_ring_kPa=ep["case01_a2_full_slip_kPa"],
        table2_case01_a0_no_slip_kPa=ep["case01_a0_no_slip_kPa"], table2_case01_a2_no_slip_kPa=ep["case01_a2_no_slip_kPa"],
        table2_case01_a2_bedded_kPa=ep["case01_a2_bedded_kPa"],
        table2_case01_a0_r=float(calc[0]/meas[0]), table2_case01_a2_r=float(calc[1]/meas[1]),
        table2_case01_M2_measured_kNm_per_m=c1["case01_M2_measured_kNm_per_m"],
        table2_case01_M2_full_slip_kNm_per_m=c1["case01_M2_full_slip_kNm_per_m"],
        table2_case01_M2_bedded_kNm_per_m=c1["case01_M2_bedded_kNm_per_m"],
        table2_case01_M2_r=c1["case01_M2_full_slip_over_measured"],
        table2_case01_dDv_D_measured_mm_min=min(r["measured"] for r in d_rows),
        table2_case01_dDv_D_measured_mm_max=max(r["measured"] for r in d_rows),
        table2_case01_dDv_D_full_slip_mm_min=min(r["full_slip"] for r in d_rows),
        table2_case01_dDv_D_full_slip_mm_max=max(r["full_slip"] for r in d_rows),
        table2_case01_dDv_D_r_min=c1["case01_dDv_D_ratio_min"], table2_case01_dDv_D_r_max=c1["case01_dDv_D_ratio_max"],
        table2_case01_dDv_D_measured_mm_min_outer_diameter=min(r["measured"] for r in d_rows)*6.1/D0,
        table2_case01_dDv_D_measured_mm_max_outer_diameter=max(r["measured"] for r in d_rows)*6.1/D0,
        table2_case01_dDv_D_full_slip_mm_min_outer_diameter=min(r["full_slip"] for r in d_rows)*6.1/D0,
        table2_case01_dDv_D_full_slip_mm_max_outer_diameter=max(r["full_slip"] for r in d_rows)*6.1/D0,
        table2_case02_M2_measured_kNm_per_m=c2["case02_M2_measured_kNm_per_m"],
        table2_case02_M2_full_slip_kNm_per_m=c2["case02_M2_full_slip_kNm_per_m"],
        table2_case02_M2_no_slip_kNm_per_m=c2["case02_M2_no_slip_kNm_per_m"],
        table2_case02_M2_r=c2["case02_M2_full_slip_over_measured"],
        table2_cases03_04_convergence_measured_mm_min=ng["cases03_04_convergence_measured_mm_min"],
        table2_cases03_04_convergence_measured_mm_max=ng["cases03_04_convergence_measured_mm_max"],
        table2_cases03_04_convergence_full_slip_mm_min=ng["cases03_04_convergence_full_slip_mm_min"],
        table2_cases03_04_convergence_full_slip_mm_max=ng["cases03_04_convergence_full_slip_mm_max"],
        table2_cases03_04_convergence_r_min=ng["cases03_04_convergence_ratio_min"],
        table2_cases03_04_convergence_r_max=ng["cases03_04_convergence_ratio_max"],
    )
    for number in (3, 4):
        p = f"case{number:02d}"
        out[f"table2_{p}_crown_heave_measured_mm"] = ch[f"{p}_crown_heave_measured_mm"]
        out[f"table2_{p}_crown_heave_full_slip_mm"] = ch[f"{p}_crown_heave_full_slip_mm"]
        out[f"table2_{p}_crown_heave_r"] = ch[f"{p}_crown_heave_full_slip_over_measured"]
    out["table1_case01_alpha"] = c1["case01_alpha"]
    out["table1_case03_alpha"] = ng["case03_alpha"]
    out["table1_case04_alpha"] = ng["case04_alpha"]
    out["fig09_rows"] = len(rows)
    io.save_results("table2_cases01_04", out)
    for k, v in out.items():
        print(f"{k:58s} {v:.4g}" if isinstance(v, float) else f"{k:58s} {v}")


if __name__ == "__main__":
    main()
