"""Unloading coefficient alpha of the field Cases 14-18 and comparison of the responses with the measurements.

Paper items
  Table 1   alpha of Cases 14-18.
  Table 2   rows of Cases 14-18: full slip, no slip, bedded ring model and r = full slip / measured at alpha of the case
            (Case 17: ranges for Es = 52 and 78 MPa, r from the midpoints).
  "Bending moment and convergence"  calculated convergence 0.74-1.16 times the measurements, bedded ring model 0.33-0.69 (also Abstract and
            Conclusions); Toronto 0.99-1.03 and 0.74; alpha of Cases 14-18; alpha derived from the convergence
            alone: bedded ring model 1.5-1.7, present solution 0.86-0.89 (Cases 14-16).
  "Tunnel heave"  Toronto crown heave 1.01-1.13 times the measurements; Yan'an Road heave and
            horizontal convergence 1.22 and 0.82 times the measurements; 1,570 kN per uplift pile, shaft friction 16 kPa.
  "Consistency across stages and response types"  upper end of the field alpha range.
  Fig. 11    rows of Cases 14-18 (results/rows_cases14_18.json).
Method ("Cases and parameters"): all responses are linear in alpha (q = alpha gamma He, elastic), so alpha of a case is
obtained directly from the full-slip responses at alpha = 1 and the measured values. It is the weighted geometric mean of the
ratios measured/calculated, with one equal weight for each response type (convergence, heave):
ln alpha = -sum_i w_i ln(computed_i/measured_i). This is the value of alpha that minimizes the weighted sum of squared
logarithmic ratios. The bedded ring model is compared at the same alpha.
Inputs: results/case14_toronto.json, case15_16_li2026_field.json, case17_guimiao_road.json, case18_force_input.json
(run the four case scripts first); data/cases/case18_hangzhou_yanan_road.json (uplift piles).
Outputs: results/field_cases_14_18.json, results/rows_cases14_18.json.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tunnel_excavation import io
from tunnel_excavation.measured_responses import alpha_from_ratios, type_weights


def case_records():
    """Records at alpha = 1 of each case, from the case analyses."""
    by_case = {14: io.load_results("case14_toronto")["records"]}
    for rec in io.load_results("case15_16_li2026_field")["records"]:
        by_case.setdefault(rec["case"], []).append(rec)
    by_case[17] = io.load_results("case17_guimiao_road")["records"]
    for rec in io.load_results("case18_force_input")["records"]:
        by_case.setdefault(rec["case"], []).append(rec)
    return dict(sorted(by_case.items()))


def scaled(value, alpha):
    return None if value is None else alpha*value


def derive(records):
    """alpha of the case (equal weight per response type) and the records at that alpha."""
    computed = [r["full_slip"] for r in records]
    measured = [r["measured"] for r in records]
    alpha, _ = alpha_from_ratios(computed, measured, type_weights([r["type"] for r in records]))
    scaled_records = []
    for r in records:
        f = dict(label=r["label"], quantity=r["quantity"], type=r["type"], measured=r["measured"],
                 full_slip=scaled(r["full_slip"], alpha), no_slip=scaled(r["no_slip"], alpha), bedded=scaled(r["bedded"], alpha),
                 r=alpha*r["full_slip"]/r["measured"], r_bedded=None if r["bedded"] is None else alpha*r["bedded"]/r["measured"],
                 full_slip_alpha1=r["full_slip"])
        if "measured_range" in r:
            f["measured_range"] = r["measured_range"]
        if "ranges" in r:
            f["ranges"] = {k: [alpha*v[0], alpha*v[1]] for k, v in r["ranges"].items()}
        scaled_records.append(f)
    return alpha, scaled_records


def convergence_only_alpha(records, model):
    """alpha derived from the convergence values alone (equal weights), for the present solution or the bedded ring model."""
    conv = [r for r in records if r["type"] == "convergence"]
    return alpha_from_ratios([r[model] for r in conv], [r["measured"] for r in conv])[0]


def main():
    records = case_records()
    out, by_case, rows = {}, {}, []
    for number, recs in records.items():
        alpha, scaled_records = derive(recs)
        by_case[number] = dict(alpha=alpha, records=scaled_records)
        out[f"case{number}_alpha"] = alpha
        for f in scaled_records:
            rows.append(dict(case=number, label=f["label"], quantity=f["quantity"], measured=f["measured"],
                             full_slip=f["full_slip"], no_slip=f["no_slip"], bedded=f["bedded"], alpha_derived=True))
        print(f"Case {number}: alpha = {alpha:.4f}")
        for f in scaled_records:
            print(f"    {f['label']:18s} {f['quantity']:12s} measured {f['measured']:7.3f} full slip {f['full_slip']:7.3f}"
                  + ("" if f["no_slip"] is None else f" no slip {f['no_slip']:7.3f}")
                  + ("" if f["bedded"] is None else f" bedded {f['bedded']:7.3f}")
                  + f"  r {f['r']:.3f}" + ("" if f["r_bedded"] is None else f"  r bedded {f['r_bedded']:.3f}"))

    def rec(number, label, quantity):
        return next(f for f in by_case[number]["records"] if f["label"] == label and f["quantity"] == quantity)

    # Table 2, Case 14 (two tunnels; measured ranges are inputs, r from the midpoints)
    for tunnel in ("SB", "NB"):
        for q, key in (("dDv", "dDv"), ("dDh", "dDh"), ("crown heave", "crown_heave")):
            f = rec(14, f"York Mills {tunnel}", q)
            out[f"case14_{tunnel}_{key}_full_slip_mm"] = f["full_slip"]
            if f["no_slip"] is not None:
                out[f"case14_{tunnel}_{key}_no_slip_mm"] = f["no_slip"]
                out[f"case14_{tunnel}_{key}_bedded_mm"] = f["bedded"]
                out[f"case14_{tunnel}_{key}_bedded_r"] = f["r_bedded"]
            out[f"case14_{tunnel}_{key}_r"] = f["r"]
    r14 = [out["case14_SB_dDv_r"], out["case14_NB_dDv_r"], out["case14_SB_dDh_r"]]
    out["case14_r_dDv_both_and_SB_dDh_min"] = min(r14)
    out["case14_r_dDv_both_and_SB_dDh_max"] = max(r14)
    out["case14_crown_heave_r_min"] = min(out["case14_SB_crown_heave_r"], out["case14_NB_crown_heave_r"])
    out["case14_crown_heave_r_max"] = max(out["case14_SB_crown_heave_r"], out["case14_NB_crown_heave_r"])

    # Table 2, Case 15 (stages 2 and 4, left and right tunnels)
    for stage in (2, 4):
        for tunnel in ("left", "right"):
            f = rec(15, f"Gangxia S{stage} {tunnel}", "dDh")
            for model in ("measured", "full_slip", "no_slip", "bedded"):
                out[f"case15_stage{stage}_{tunnel}_dDh_{model}_mm"] = f[model]
            out[f"case15_stage{stage}_{tunnel}_dDh_r"] = f["r"]
            out[f"case15_stage{stage}_{tunnel}_dDh_bedded_r"] = f["r_bedded"]

    # Table 2, Case 16
    for q in ("dDh", "dDv"):
        f = rec(16, "Suzhou", q)
        for model in ("measured", "full_slip", "no_slip", "bedded"):
            out[f"case16_{q}_{model}_mm"] = f[model]
        out[f"case16_{q}_r"] = f["r"]
        out[f"case16_{q}_bedded_r"] = f["r_bedded"]

    # Table 2, Case 17 (ranges for Es = 52 and 78 MPa; r from the midpoints)
    f = rec(17, "Shenzhen", "dDv")
    out["case17_dDv_measured_min_mm"], out["case17_dDv_measured_max_mm"] = f["measured_range"]
    for model in ("full_slip", "no_slip", "bedded"):
        out[f"case17_dDv_{model}_min_mm"], out[f"case17_dDv_{model}_max_mm"] = f["ranges"][model]
        out[f"case17_dDv_{model}_mid_mm"] = f[model]
    out["case17_dDv_r"] = f["r"]
    out["case17_dDv_bedded_r"] = f["r_bedded"]
    f = rec(17, "Shenzhen", "crown heave")
    out["case17_crown_heave_measured_min_mm"], out["case17_crown_heave_measured_max_mm"] = f["measured_range"]
    out["case17_crown_heave_full_slip_min_mm"], out["case17_crown_heave_full_slip_max_mm"] = f["ranges"]["full_slip"]
    out["case17_crown_heave_full_slip_mid_mm"] = f["full_slip"]
    out["case17_crown_heave_r"] = f["r"]

    # Table 2, Case 18
    f = rec(18, "Hangzhou", "dDh")
    for model in ("full_slip", "no_slip", "bedded"):
        out[f"case18_dDh_{model}_mm"] = f[model]
    out["case18_dDh_r"] = f["r"]
    out["case18_dDh_bedded_r"] = f["r_bedded"]
    f = rec(18, "Hangzhou", "axis heave")
    out["case18_heave_full_slip_mm"] = f["full_slip"]
    out["case18_heave_r"] = f["r"]

    # "Bending moment and convergence": convergence ratios of the five field cases with measured convergence (Cases 14-18)
    conv = [f for n in range(14, 19) for f in by_case[n]["records"] if f["type"] == "convergence"]
    out["field_convergence_n"] = len(conv)
    out["field_convergence_r_min"] = min(f["r"] for f in conv)
    out["field_convergence_r_max"] = max(f["r"] for f in conv)
    out["field_convergence_r_bedded_min"] = min(f["r_bedded"] for f in conv)
    out["field_convergence_r_bedded_max"] = max(f["r_bedded"] for f in conv)
    out["case15_16_alpha_min"] = min(out["case15_alpha"], out["case16_alpha"])
    out["case15_16_alpha_max"] = max(out["case15_alpha"], out["case16_alpha"])

    # "Bending moment and convergence": alpha derived from the convergence alone (Cases 14-18; the paper quotes Cases 14-16)
    for number in range(14, 19):
        out[f"case{number}_alpha_convergence_only_bedded"] = convergence_only_alpha(records[number], "bedded")
        out[f"case{number}_alpha_convergence_only_full_slip"] = convergence_only_alpha(records[number], "full_slip")
    for model in ("bedded", "full_slip"):
        v = [out[f"case{n}_alpha_convergence_only_{model}"] for n in (14, 15, 16)]
        out[f"cases14_16_alpha_convergence_only_{model}_min"] = min(v)
        out[f"cases14_16_alpha_convergence_only_{model}_max"] = max(v)

    # "Tunnel heave": alpha of the field cases
    out["cases14_18_alpha_max"] = max(out[f"case{n}_alpha"] for n in range(14, 19))

    # "Tunnel heave": unloading not transferred to the ground at Yan'an Road, if carried by the uplift piles alone
    hz = io.load_case(18)
    piles = hz["uplift_piles"]
    q = hz["excavation"]["gamma"]*hz["excavation"]["He"]
    reduction = (1 - out["case18_alpha"])*q
    force_per_strip = reduction*hz["excavation"]["B"]*piles["spacing"]           # kN per pile spacing along the tunnel
    out["case18_q_kPa"] = q
    out["case18_unloading_not_transferred_kPa"] = reduction
    out["case18_pile_force_kN"] = force_per_strip/piles["rows"]
    out["case18_pile_shaft_friction_kPa"] = out["case18_pile_force_kN"]/(np.pi*piles["diameter"]*piles["length"])

    out["records_by_case"] = {str(k): v for k, v in by_case.items()}
    out["note"] = ("Values at alpha of the case (mm). r = full slip / measured; r_bedded = bedded ring model / measured at the same "
                   "alpha. Measured ranges (Cases 14 and 17) enter through their midpoints; Case 17 computed ranges are for Es = 52 "
                   "and 78 MPa and enter through their midpoints.")
    io.save_results("field_cases_14_18", out)
    with open(os.path.join(io.RESULTS, "rows_cases14_18.json"), "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=1)

    print(f"convergence r {out['field_convergence_r_min']:.3f}-{out['field_convergence_r_max']:.3f}, bedded ring "
          f"{out['field_convergence_r_bedded_min']:.3f}-{out['field_convergence_r_bedded_max']:.3f}")
    print("alpha from convergence alone (Cases 14-16): bedded ring "
          + ", ".join(f"{out[f'case{n}_alpha_convergence_only_bedded']:.3f}" for n in (14, 15, 16))
          + "; present solution " + ", ".join(f"{out[f'case{n}_alpha_convergence_only_full_slip']:.3f}" for n in (14, 15, 16)))
    print(f"Yan'an Road uplift piles: {out['case18_pile_force_kN']:.0f} kN per pile, shaft friction {out['case18_pile_shaft_friction_kPa']:.1f} kPa")


if __name__ == "__main__":
    main()
