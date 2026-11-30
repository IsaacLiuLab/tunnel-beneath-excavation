"""Rows of Fig. 9 and Table 2 for Cases 5-7 (Huang et al. 2014), 12 (Changsha) and 13 (Shanghai Bund).

Peak values at alpha of each case, signs as measured:
  Cases 5-7  M2 (five-point cos 2 theta amplitude at He = 11 m) and crown heave at the excavation center (He = 11 m)
  Case 12    maximum crown heave of each stage (all readings; calculation on the 5 m output grid)
  Case 13    maximum tunnel heave
Table 2 display values (ranges, ratios r) are stored as top-level scalars in results/huang_tests.json,
results/changsha_heave.json and results/bund_heave.json; this script collects them in one place as well.
Inputs: results/huang_tests.json, results/changsha_heave.json, results/bund_heave.json.
Outputs: results/rows_cases05_07_12_13.json (list of rows) and results/table2_cases05_07_12_13.json (Table 1 and Table 2 values).
Run time: under 1 s.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tunnel_excavation.io import load_results, save_results


def main():
    hu = load_results("huang_tests")
    cs = load_results("changsha_heave")
    bd = load_results("bund_heave")
    rows = []
    for n, t in ((5, 1), (6, 2), (7, 3)):
        c = f"case{n:02d}"
        rows.append(dict(case=n, label=f"Huang et al. (2014), test {t}", quantity="M2", measured=hu[f"{c}_M2_measured"],
                         full_slip=hu[f"{c}_M2_full_slip"], no_slip=None, bedded=None, alpha_derived=True))
        rows.append(dict(case=n, label=f"Huang et al. (2014), test {t}", quantity="crown heave",
                         measured=hu[f"{c}_crown_heave_measured"], full_slip=hu[f"{c}_crown_heave_full_slip"],
                         no_slip=None, bedded=None, alpha_derived=True))
    for i, He in ((1, 1.5), (2, 7.5), (3, 10.5)):
        rows.append(dict(case=12, label=f"Changsha, stage {i} (He = {He:g} m)", quantity="crown heave",
                         measured=cs[f"case12_stage{i}_crown_heave_measured_max"],
                         full_slip=cs[f"case12_stage{i}_crown_heave_full_slip_max"], no_slip=None, bedded=None, alpha_derived=True))
    rows.append(dict(case=13, label="Shanghai Bund", quantity="axis heave", measured=bd["case13_heave_measured_max"],
                     full_slip=bd["case13_heave_full_slip_max"], no_slip=None, bedded=None, alpha_derived=True))
    save_results("rows_cases05_07_12_13", rows)

    table = {}
    for n in (5, 6, 7):
        c = f"case{n:02d}"
        for k in ("M2_measured", "M2_full_slip", "M2_r", "crown_heave_measured", "crown_heave_full_slip", "crown_heave_r"):
            table[f"table2_{c}_{k}"] = hu[f"{c}_{k}"]
    for i in (1, 2, 3):
        for k in ("crown_heave_measured_max", "crown_heave_full_slip_max", "crown_heave_r"):
            table[f"table2_case12_stage{i}_{k}"] = cs[f"case12_stage{i}_{k}"]
    for k in ("heave_measured_max", "heave_full_slip_max", "heave_r"):
        table[f"table2_case13_{k}"] = bd[f"case13_{k}"]
    table["table1_case05_07_alpha"] = hu["alpha"]
    table["table1_case05_07_k_HS"] = hu["k_HS"]
    table["table1_case05_07_eta"] = hu["eta"]
    table["table1_case05_07_Es_min_MPa"] = hu["huang_Es_min_MPa"]
    table["table1_case05_07_Es_max_MPa"] = hu["huang_Es_max_MPa"]
    table["table1_case12_alpha"] = cs["alpha_all"]
    table["table1_case13_alpha"] = bd["alpha"]
    save_results("table2_cases05_07_12_13", table)
    for r in rows:
        print(f"{r['case']:3d} {r['label']:36s} {r['quantity']:12s} {r['measured']:8.2f} {r['full_slip']:8.2f}")


if __name__ == "__main__":
    main()
