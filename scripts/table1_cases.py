"""Table 1: comparison cases, adopted parameters and unloading coefficient alpha.

Inputs are read from data/cases/caseNN_*.json; alpha comes from the case analyses (derived from the measured responses of
the case), with the bound alpha <= 1; the value stored in the case file is listed next to it.
Output: results/table1_cases.csv and results/table1_cases.json (top-level keys table1_caseNN_alpha and table1_caseNN_gamma;
the unit weights are listed in the note of Table 1).
"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tunnel_excavation import io

NOT_DERIVED = {2: "parameters of Case 1", 8: "alpha = 1", 9: "alpha = 1", 10: "alpha = 1", 11: "alpha = 1"}


def soil_modulus_text(case):
    soil = case["soil"]
    if soil.get("Es") is not None:
        return f"{soil['Es']/1e3:.4g}"
    by_stage = soil.get("Es_by_stage")
    if by_stage:
        values = [v for stage in by_stage.values() for v in (stage.values() if isinstance(stage, dict) else [stage])]
        return f"{min(values)/1e3:.0f}-{max(values)/1e3:.0f}"
    return ""


def main():
    stats = io.load_results("accuracy_statistics")
    recomputed = {int(k): v for k, v in stats["alpha"].items()}
    recomputed[2] = recomputed[1]
    rows, out = [], {}
    for n in range(1, 19):
        case = io.load_case(n)
        ex, tu = case["excavation"], case["tunnel"]
        alpha_paper = case["derived"]["alpha"]
        alpha = recomputed.get(n, alpha_paper)
        rows.append(dict(case=n, label=case["label"], type=case["type"],
                         L_m=ex.get("L"), B_m=ex.get("B"), He_m=ex.get("He"), D_m=tu.get("D"), z0_m=tu.get("z0"),
                         Es_MPa=soil_modulus_text(case), nu=case["soil"].get("nu"), gamma_kNm3=ex.get("gamma"),
                         alpha=round(alpha, 4),
                         alpha_case_file=round(alpha_paper, 4),
                         alpha_note=NOT_DERIVED.get(n, "derived from the measured responses")))
        out[f"table1_case{n:02d}_alpha"] = alpha
        out[f"table1_case{n:02d}_gamma"] = ex.get("gamma")
    with open(os.path.join(io.RESULTS, "table1_cases.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out["rows"] = rows
    io.save_results("table1_cases", out)
    for r in rows:
        print(f"{r['case']:2d} {r['label'][:45]:45s} alpha {r['alpha']:.3f} ({r['alpha_note']})")


if __name__ == "__main__":
    main()
