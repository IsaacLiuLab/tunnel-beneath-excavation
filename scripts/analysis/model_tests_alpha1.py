"""Model tests predicted with alpha = 1 (Cases 8-11): statements of "Model tests with alpha = 1", the Abstract and
Conclusions that combine several tests, the Table 2 rows of Cases 8-11 and the rows of Fig. 11.

Paper items reproduced:
  - Abstract and Conclusions: the calculated uniform component is 0.87-1.22 times the measured value in three 1g model
    tests (model-box free field for Li et al. 2025 and Cheng et al. 2021) and 1.00 times in the third (Yao et al. 2018,
    half-space free field);
  - "Model tests with alpha = 1", first harmonic: measured a1 = +13.3 and +12.3 kPa (Cheng) and +9.7 to +27.9 kPa (Li); elastic calculations
    -39.2 to +3.6 kPa; net upward normal forces before excavation 553 kN/m (Li) and 148-183 kN/m (Cheng) against the
    weight of a concrete lining of the same size, about 135 kN/m; increments predicted by proportional release of the
    initial difference 10.0 / 21.7 / 37.3 kPa (Li) and 12.7 / 10.1 kPa (Cheng);
  - Table 2 rows of Cases 8-11 (copied from the case results) and results/rows_cases08_11.json.
Inputs: results/li2025_model_box.json, cheng2021_model_box.json, yao2018_half_space.json, mao2026_test_S.json (run the four
analysis scripts first).
Output: results/model_tests_alpha1.json, results/rows_cases08_11.json.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tunnel_excavation import io

GAMMA_CONCRETE = 25.0       # unit weight of the concrete lining, kN/m3 (assumed)
STAGES = (4, 8, 12)


def main():
    t0 = time.time()
    li = io.load_results("li2025_model_box")
    ch = io.load_results("cheng2021_model_box")
    yao = io.load_results("yao2018_half_space")
    mao = io.load_results("mao2026_test_S")
    out = {}

    # uniform component a0: calculated / measured (Abstract, Conclusion 5)
    box_ratios = [li[f"He{h}_box_to_measured_a0"] for h in STAGES] + [ch["L_box_to_measured_a0"], ch["R_box_to_measured_a0"]]
    out["a0_ratio_li_He4"], out["a0_ratio_li_He8"], out["a0_ratio_li_He12"] = box_ratios[:3]
    out["a0_ratio_cheng_left"], out["a0_ratio_cheng_right"] = box_ratios[3:]
    out["a0_ratio_cheng_mean_of_tunnels"] = ch["box_to_measured_a0_mean"]
    out["a0_ratio_yao_half_space"] = yao["r_a0"]
    out["a0_ratio_model_box_min"] = min(box_ratios)
    out["a0_ratio_model_box_max"] = max(box_ratios)
    out["a0_ratio_three_1g_tests_min"] = min(box_ratios + [yao["r_a0"]])
    out["a0_ratio_three_1g_tests_max"] = max(box_ratios + [yao["r_a0"]])

    # first harmonic
    out["cheng_measured_a1_left_kPa"] = ch["L_a1_increment_measured_kPa"]
    out["cheng_measured_a1_right_kPa"] = ch["R_a1_increment_measured_kPa"]
    out["cheng_measured_a1_left_fig10_dp_kPa"] = ch["L_measured_a1_kPa"]
    out["cheng_measured_a1_right_fig10_dp_kPa"] = ch["R_measured_a1_kPa"]
    li_a1 = [li[f"He{h}_a1_increment_measured_kPa"] for h in STAGES]
    out["li_measured_a1_min_kPa"], out["li_measured_a1_max_kPa"] = min(li_a1), max(li_a1)
    for h, v in zip(STAGES, li_a1):
        out[f"li_measured_a1_He{h}_kPa"] = v
        out[f"li_release_a1_He{h}_kPa"] = li[f"He{h}_a1_increment_release_kPa"]
    out["cheng_release_a1_left_kPa"] = ch["L_a1_increment_release_kPa"]
    out["cheng_release_a1_right_kPa"] = ch["R_a1_increment_release_kPa"]
    # elastic a1: finite element model of the box with the tunnel (full slip), model-box free field (full slip and no slip,
    # n = 1 from the beam) and half-space free field (Cheng with the n = 1 beam; Li without n = 1)
    elastic = {f"li_He{h}_fe": li[f"He{h}_fe_with_tunnel_a1_kPa"] for h in STAGES}
    elastic.update({f"li_He{h}_box_full_slip": li[f"He{h}_box_a1_kPa"] for h in STAGES})
    elastic.update({f"li_He{h}_box_no_slip": li[f"He{h}_box_a1_no_slip_kPa"] for h in STAGES})
    elastic.update(cheng_fe=ch["fe_with_tunnel_a1_kPa"], cheng_box_full_slip=ch["box_a1_kPa"], cheng_box_no_slip=ch["box_a1_no_slip_kPa"],
                   cheng_half_space_left=ch["L_half_space_a1_kPa"], cheng_half_space_right=ch["R_half_space_a1_kPa"],
                   li_half_space=0.0)
    out["elastic_a1_values_kPa"] = elastic
    out["elastic_a1_min_kPa"] = min(elastic.values())
    out["elastic_a1_max_kPa"] = max(elastic.values())
    out["li_F_up_before_kNpm"] = li["He12_F_up_before_kNpm"]
    out["cheng_F_up_before_min_kNpm"] = ch["F_up_before_min_kNpm"]
    out["cheng_F_up_before_max_kNpm"] = ch["F_up_before_max_kNpm"]
    D, t = io.load_case(9)["tunnel"]["D"], io.load_case(9)["tunnel"]["t"]
    out["lining_weight_kNpm"] = np.pi*(D - t)*t*GAMMA_CONCRETE
    out["lining_weight_note"] = "pi x mean diameter x thickness x 25 kN/m3, D = 6 m, t = 0.3 m"

    # Table 2 rows of Cases 8-11
    for src in (mao, li, ch, yao):
        out.update({k: v for k, v in src.items() if k.startswith("table2_")})
    out["table2_case08_note_b_half_space_crown_kPa"] = mao["half_space_crown_full_slip_x0_kPa"]
    out["runtime_s"] = time.time() - t0
    io.save_results("model_tests_alpha1", out)

    # rows of Fig. 11 (signs as in the measurements; Case 10 a0 of the left tunnel as in Table 2)
    rows = [dict(case=8, label="Mao S", quantity="crown dp x=0", measured=mao["measured_crown_x0_kPa"],
                 full_slip=mao["box_crown_full_slip_x0_kPa"], no_slip=None, bedded=None, alpha_derived=False),
            dict(case=8, label="Mao S", quantity="dDv x=0", measured=mao["measured_dDv_x0_mm"],
                 full_slip=mao["half_space_dDv_full_slip_x0_mm"], no_slip=None, bedded=None, alpha_derived=False),
            dict(case=8, label="Mao S", quantity="dDv x=10", measured=mao["measured_dDv_x10_mm"],
                 full_slip=mao["half_space_dDv_full_slip_x10_mm"], no_slip=None, bedded=None, alpha_derived=False)]
    for h in STAGES:
        rows.append(dict(case=9, label=f"Li 2025 He={h}", quantity="a0", measured=li[f"He{h}_measured_a0_kPa"],
                         full_slip=li[f"He{h}_box_a0_kPa"], no_slip=None, bedded=None, alpha_derived=False))
        rows.append(dict(case=9, label=f"Li 2025 He={h}", quantity="a2", measured=li[f"He{h}_measured_a2_kPa"],
                         full_slip=li[f"He{h}_box_a2_full_slip_kPa"], no_slip=li[f"He{h}_box_a2_no_slip_kPa"], bedded=None,
                         alpha_derived=False))
    rows.append(dict(case=10, label="Cheng left", quantity="a0", measured=ch["L_measured_a0_kPa"], full_slip=ch["box_a0_kPa"],
                     no_slip=None, bedded=None, alpha_derived=False))
    for side, name in (("L", "Cheng left"), ("R", "Cheng right")):
        rows.append(dict(case=10, label=name, quantity="a2", measured=ch[f"{side}_measured_a2_kPa"], full_slip=ch["box_a2_full_slip_kPa"],
                         no_slip=ch["box_a2_no_slip_kPa"], bedded=None, alpha_derived=False))
    rows.append(dict(case=11, label="Yao", quantity="a0", measured=yao["measured_a0_kPa"], full_slip=yao["half_space_a0_kPa"],
                     no_slip=None, bedded=None, alpha_derived=False))
    rows.append(dict(case=11, label="Yao", quantity="a2", measured=yao["measured_a2_kPa"], full_slip=yao["half_space_a2_full_slip_kPa"],
                     no_slip=yao["half_space_a2_no_slip_kPa"], bedded=None, alpha_derived=False))
    with open(os.path.join(io.RESULTS, "rows_cases08_11.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)
    print(f"a0 ratio, three 1g tests: {out['a0_ratio_three_1g_tests_min']:.4f}-{out['a0_ratio_three_1g_tests_max']:.4f} "
          f"(Cheng left/right/mean {out['a0_ratio_cheng_left']:.4f}/{out['a0_ratio_cheng_right']:.4f}/"
          f"{out['a0_ratio_cheng_mean_of_tunnels']:.4f}; Yao {out['a0_ratio_yao_half_space']:.4f})")
    print(f"a1: elastic {out['elastic_a1_min_kPa']:.2f} to {out['elastic_a1_max_kPa']:.2f}; F_up before Li "
          f"{out['li_F_up_before_kNpm']:.1f}, Cheng {out['cheng_F_up_before_min_kNpm']:.1f}-{out['cheng_F_up_before_max_kNpm']:.1f}; "
          f"lining weight {out['lining_weight_kNpm']:.1f} kN/m")
    print("release:", [round(out[f"li_release_a1_He{h}_kPa"], 2) for h in STAGES], round(out["cheng_release_a1_left_kPa"], 2),
          round(out["cheng_release_a1_right_kPa"], 2), "| measured:", [round(v, 2) for v in li_a1],
          round(out["cheng_measured_a1_left_kPa"], 2), round(out["cheng_measured_a1_right_kPa"], 2))


if __name__ == "__main__":
    main()
