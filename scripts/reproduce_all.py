"""Run every analysis, table and plotted-data script in dependency order.

Writes results/*.json and *.csv, results/runtimes.json (wall-clock time of each script).
Usage: python scripts/reproduce_all.py
The finite element results are archived in data/fe/ and are not recomputed here (see fe/README.md).
"""
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

STEPS = [
    # Cases 1-4: Zheng et al. (2010), Ng et al. (2015)
    "analysis/case01_zheng_test_a.py",
    "analysis/zheng_modulus_grid.py",
    "analysis/zheng_intervals.py",
    "analysis/zheng_parameter_region.py",
    "analysis/case01_earth_pressure.py",
    "analysis/case02_zheng_test_b.py",
    "analysis/ng_convergence.py",
    "analysis/ng_crown_heave.py",
    "analysis/zheng_pressure_only.py",
    "analysis/table2_cases01_04.py",
    # Cases 5-7, 12, 13: Huang et al. (2014), Changsha, Shanghai Bund
    # (the parameter ranges come first: huang_tests.py reads the eta interval for its bands)
    "analysis/huang_parameter_ranges.py",
    "analysis/huang_tests.py",
    "analysis/changsha_heave.py",
    "analysis/bund_heave.py",
    "analysis/table2_cases05_07_12_13.py",
    # Cases 8-11: model tests with alpha = 1
    "analysis/li2025_model_box.py",
    "analysis/cheng2021_model_box.py",
    "analysis/yao2018_half_space.py",
    "analysis/mao2026_test_S.py",
    "analysis/model_tests_alpha1.py",
    # Cases 14-18
    "analysis/case14_toronto.py",
    "analysis/case15_16_li2026_field.py",
    "analysis/case17_guimiao_road.py",
    "analysis/case18_force_input.py",
    "analysis/field_cases_14_18.py",
    # Finite element comparison and numerical accuracy
    "analysis/fe3d_comparison.py",
    "analysis/numerical_convergence.py",
    "analysis/reference_case_free_field.py",
    # Sensitivity, mechanisms, moment ratio
    "analysis/sensitivity_changsha.py",
    "analysis/moment_ratio_li2026.py",
    # Data plotted in the figures of the paper (no figure files are written)
    "earth_pressure_zheng.py",
    "bending_moment.py",
    "transverse_deformation.py",
    "heave_profiles.py",
    "alpha_from_other_measurements.py",
    "model_tests_rings.py",
    "fe_ring_comparison.py",
    "ground_below_tunnel.py",
    "response_mechanisms.py",
    # Statistics over all cases, Tables 1 and 2, calculated against measured
    "analysis/accuracy_statistics.py",
    "table1_cases.py",
    "table2_measured_vs_calculated.py",
    # Interface check quoted in the Discussion, and the comparison of the two beam inputs
    "interface_check.py",
    "beam_input_comparison.py",
    "calculated_vs_measured.py",
]


def main():
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")
    times, failed = {}, []
    t_all = time.time()
    for step in STEPS:
        path = os.path.join(ROOT, "scripts", step)
        t0 = time.time()
        print(f"--- {step}", flush=True)
        run = subprocess.run([sys.executable, path], cwd=ROOT, env=env, capture_output=True, text=True)
        times[step] = round(time.time() - t0, 1)
        if run.returncode != 0:
            failed.append(step)
            print(run.stdout[-2000:])
            print(run.stderr[-4000:])
        print(f"    {times[step]:.1f} s{'  FAILED' if run.returncode else ''}", flush=True)
    total = time.time() - t_all
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "runtimes.json"), "w", encoding="utf-8") as f:
        json.dump(dict(total_s=round(total, 1), steps_s=times, failed=failed), f, indent=1)
    print(f"\n{len(STEPS)} scripts in {total/60:.1f} min; failed: {failed if failed else 'none'}\n")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
