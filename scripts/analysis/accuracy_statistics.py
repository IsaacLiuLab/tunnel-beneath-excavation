"""Agreement statistics of the calculated peak values (Abstract, "Consistency across stages and response types" and "Model tests with alpha = 1", Conclusions, Fig. 11).

The peak values of all cases (Table 2) are collected from the case analyses (results/rows_cases*.json). The ratio
r = full slip / measured is computed for every value.
  derived set:    cases whose alpha is derived from the measured responses of the case (Cases 1, 3-7, 12-18);
  predicted set:  Case 2 (parameters of Case 1) and Cases 8-11 (alpha = 1).
Also the ranges of alpha of the derived set ("Consistency across stages and response types") and the five field tunnels with measured convergence.

Also the range of the change in maximum moment from full slip to no slip quoted in Conclusions.

Inputs: results/rows_cases01_04.json (Cases 1-4), rows_cases05_07_12_13.json (5-7, 12, 13), rows_cases14_18.json (14-18),
rows_cases08_11.json (8-11), alpha of each case from the case analyses, and results/response_mechanisms.json.
Output: results/accuracy_statistics.json (also the combined rows used by Table 2 and Fig. 11).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tunnel_excavation import io

ROW_FILES = ("rows_cases01_04", "rows_cases05_07_12_13", "rows_cases08_11", "rows_cases14_18")
CENTRIFUGE_DERIVED = (1, 3, 4, 5, 6, 7)
FIELD_CASES = tuple(range(12, 19))


def response_group(quantity):
    if quantity.startswith(("a0", "a2", "crown dp")):
        return "earth pressure"
    if quantity.startswith("M2"):
        return "bending moment"
    if quantity.startswith("dD"):
        return "convergence"
    return "heave"


def summarize(rows):
    r = np.array([row["full_slip"]/row["measured"] for row in rows])
    inside = (r >= 0.8) & (r <= 1.25)
    groups = {}
    for g in ("earth pressure", "bending moment", "convergence", "heave"):
        sel = [i for i, row in enumerate(rows) if response_group(row["quantity"]) == g]
        groups[g] = dict(n=len(sel), within=int(inside[sel].sum()) if sel else 0)
    outside = [(row["case"], row["quantity"], round(float(x), 3)) for row, x in zip(rows, r) if not 0.8 <= x <= 1.25]
    return dict(cases=sorted({row["case"] for row in rows}), n=int(r.size), within=int(inside.sum()),
                median=float(np.median(r)), min=float(r.min()), max=float(r.max()), by_group=groups, outside=outside)


def derived_alphas():
    """Alpha of every case of the derived set, from the case analyses."""
    t = io.load_results("table2_cases01_04")
    huang = io.load_results("huang_tests")
    field = io.load_results("field_cases_14_18")
    alpha = {1: t["table1_case01_alpha"], 3: t["table1_case03_alpha"], 4: t["table1_case04_alpha"]}
    for c in (5, 6, 7):
        alpha[c] = huang["case05_07_alpha"]
    alpha[12] = io.load_results("changsha_heave")["case12_alpha"]
    alpha[13] = io.load_results("bund_heave")["case13_alpha"]
    for c in range(14, 19):
        alpha[c] = field[f"case{c}_alpha"]
    return alpha


def main():
    rows = []
    for name in ROW_FILES:
        rows += io.load_results(name)
    rows.sort(key=lambda row: row["case"])
    derived = [row for row in rows if row["alpha_derived"]]
    predicted = [row for row in rows if not row["alpha_derived"]]
    s_der, s_pre = summarize(derived), summarize(predicted)

    # Conclusions: change of the maximum moment from full slip to no slip over the cases examined
    # (Cases 1 and 2, Huang tests 1-3, and the flexibility sweep of Discussion, "Earth pressure and lining response")
    huang = io.load_results("huang_tests")
    flex = io.load_results("response_mechanisms")
    moment_change = [io.load_results("case01_zheng_test_a")["case01_Mmax_no_slip_reduction_pct"],
                     io.load_results("case02_zheng_test_b")["case02_M2_no_slip_reduction_pct"],
                     huang["huang_no_slip_reduction_min_pct"], huang["huang_no_slip_reduction_max_pct"],
                     flex["interface_mmax_change_flex_min_pct"], flex["interface_mmax_change_flex_max_pct"]]

    alpha = derived_alphas()
    centrifuge = [alpha[c] for c in CENTRIFUGE_DERIVED]
    field = [alpha[c] for c in FIELD_CASES]

    out = dict(
        rows=rows, derived=s_der, predicted=s_pre, alpha=alpha,
        derived_n_values=s_der["n"], derived_n_within_0p8_1p25=s_der["within"],
        derived_median_ratio=s_der["median"], derived_n_cases=len(s_der["cases"]),
        predicted_n_values=s_pre["n"], predicted_n_within_0p8_1p25=s_pre["within"],
        alpha_centrifuge_min=min(centrifuge), alpha_centrifuge_max=max(centrifuge),
        alpha_field_min=min(field), alpha_field_max=max(field),
        moment_change_no_slip_min_pct=min(moment_change), moment_change_no_slip_max_pct=max(moment_change),
    )
    io.save_results("accuracy_statistics", out)
    print(f"derived set: {s_der['within']} of {s_der['n']} values within 0.8-1.25 ({len(s_der['cases'])} cases), "
          f"median {s_der['median']:.3f}")
    print(f"predicted set: {s_pre['within']} of {s_pre['n']}; alpha centrifuge {min(centrifuge):.3f}-{max(centrifuge):.3f}, "
          f"field {min(field):.3f}-{max(field):.3f}")
    print("outside 0.8-1.25 (derived set):", s_der["outside"])


if __name__ == "__main__":
    main()
