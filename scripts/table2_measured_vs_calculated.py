"""Table 2: measured and calculated responses of the 18 cases, one line per measured value.

Full slip, no slip and the bedded ring model at alpha of the case (alpha = 1 for Cases 8-11; Case 2 uses the
parameters of Case 1); r = full slip / measured. The printed table groups some of these lines (stages, tunnels) into
ranges; the grouped display values are stored by the case analyses (keys table2_* in their result files).
Case 17 is listed at the midpoint of the range for the two source moduli (52 and 78 MPa), as in the paper.

Input: results/accuracy_statistics.json (rows collected from the case analyses).
Output: results/table2_measured_vs_calculated.csv and .json.
"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tunnel_excavation import io

UNITS = {"a0": "kPa", "a2": "kPa", "crown dp": "kPa", "M2": "kN m/m", "dD": "mm", "crown heave": "mm", "axis heave": "mm"}


def unit(quantity):
    for prefix, u in UNITS.items():
        if quantity.startswith(prefix):
            return u
    return ""


def fmt(v):
    return "" if v is None else f"{v:.4g}"


def main():
    rows = io.load_results("accuracy_statistics")["rows"]
    table = []
    for r in rows:
        table.append(dict(case=r["case"], label=r["label"], quantity=r["quantity"], unit=unit(r["quantity"]),
                          measured=fmt(r["measured"]), full_slip=fmt(r["full_slip"]), no_slip=fmt(r["no_slip"]),
                          bedded_ring=fmt(r["bedded"]), r=f"{r['full_slip']/r['measured']:.3f}",
                          alpha="derived" if r["alpha_derived"] else ("parameters of Case 1" if r["case"] == 2 else "1")))
    with open(os.path.join(io.RESULTS, "table2_measured_vs_calculated.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    io.save_results("table2_measured_vs_calculated", dict(rows=table, n_lines=len(table)))
    for t in table:
        print(f"{t['case']:2d} {t['quantity']:13s} {t['unit']:7s} meas {t['measured']:>8s} fs {t['full_slip']:>8s} "
              f"ns {t['no_slip']:>8s} br {t['bedded_ring']:>8s} r {t['r']}")


if __name__ == "__main__":
    main()
