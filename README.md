# Shield tunnel beneath an overlying excavation: analytical solution, code and data

Code and data for the paper

> Liu, M., Fan, M., and Liu, Z. Analytical solution for shield tunnel response to overlying excavation.
> Submitted to the Canadian Geotechnical Journal.

## What the package computes

The solution gives the change in earth pressure, the interface shear stress, the internal forces and the deformation of a
circular tunnel lining below an excavation, and the heave of the tunnel. The excavation is a uniform unloading stress
alpha gamma H_e on the excavation base; Mindlin's solution gives the free field. The free-field stresses and displacements on
the tunnel boundary are expanded in Fourier orders, and each order is solved from equilibrium and compatibility between the
soil and the ring for full slip, no slip or a finite interface stiffness psi. The n = 1 order and the tunnel heave come from
an Euler-Bernoulli beam on a Pasternak foundation. In the paper the beam is driven by the free-field heave of the tunnel axis
relative to a lower limit z_b (displacement input, Eqs. 29-31 and Appendix A); the force input (load = vertical stress
change at the axis times D) is available for comparison. Where a stiff stratum lies below the tunnel (Cases 14 and 17), the
tunnel heave is the layered free-field heave of Eq. 31. A bedded ring model (radial springs on fixed ground, Eq. 33) and the
closed-form moment ratio Q_F (Eqs. 35-37) are included for comparison.

The unloading coefficient alpha of each case is derived from the measured responses of that case. All calculated responses are
proportional to alpha, so alpha is the weighted geometric mean of the ratios measured/calculated at alpha = 1, with one equal
weight for each response type (for example convergence and heave), and alpha <= 1 (Case 13 has alpha = 1). Cases 8-11 are
calculated with alpha = 1, and Case 2 uses the parameters of Case 1. For Case 1, Es and alpha are derived together from the
measured earth pressure, bending moment, and convergence.

The package computes the numbers of Tables 1 and 2 of the paper and the data plotted in Figs. 3-12 from the case inputs and
the measured data. It does not draw the figures.

## The 18 cases

| Cases | Source | Type |
|---|---|---|
| 1, 2 | Zheng et al. (2010), Tests A and B | centrifuge, dry sand |
| 3, 4 | Ng et al. (2015), tests CD68 and CD51 | centrifuge, dry sand |
| 5-7 | Huang et al. (2014), tests 1-3 | centrifuge, Shanghai clay |
| 8 | Mao et al. (2026), test S | centrifuge, saturated dense sand |
| 9 | Li et al. (2025) | 1g model |
| 10 | Cheng et al. (2021), twin tunnels | 1g model |
| 11 | Yao et al. (2018) | 1g model |
| 12 | Yin et al. (2023), Changsha | field |
| 13 | Xu et al. (2025), Shanghai Bund | field |
| 14 | Lo and Ramsay (1991), Toronto | field |
| 15, 16 | Li et al. (2026), Shenzhen and Suzhou | field |
| 17 | Meng et al. (2020, 2022), Shenzhen Guimiao Road | field |
| 18 | Wei (2013), Hangzhou Yan'an Road | field |

## How to cite

Please cite the paper:

> Liu, M., Fan, M., and Liu, Z. Analytical solution for shield tunnel response to overlying excavation. Submitted to the
> Canadian Geotechnical Journal.

`CITATION.cff` holds the same information in machine-readable form. If you use the measured values in `data/`, please also cite
the original publications (see `data/README.md`).

## Contents

```
tunnel_excavation/        Python package (the solution)
  free_field.py           Mindlin free field of the excavation (Eqs. 2-7), wall friction (Eq. 32), heave above a stiff stratum (Eq. 31), lower limit z_b
  ring.py                 Fourier orders and soil-lining interaction: full slip, no slip, finite psi (Eqs. 8-28)
  bedded_ring.py          bedded ring model with the springs of Eq. (33)
  moment_ratio.py         closed-form moment ratio Q_F (Eqs. 35-37)
  beam.py                 Pasternak beam for the tunnel heave, force and displacement input; n = 1 order
  measured_responses.py   harmonic coefficients of measured ring data, alpha from measured responses
  thick_ring.py           thick elastic lining in elastic ground (used in Appendix B)
  model_box.py            free field of a model box sampled from finite element runs (Cases 8-10)
  centrifuge_records.py   response groups of the centrifuge records of Cases 1-4
  io.py, plotting.py      file helpers and figure style
data/
  cases/                  inputs of the 18 cases (one JSON file each, with sources) and ground_below.json
  measured/               measured values used in the comparisons (CSV, with source and units)
  fe/                     archived finite element results (finite-element comparison and the model boxes of Cases 8-10)
fe/                       finite element code (gmsh + scipy.sparse + pyamg) and how to rerun it
scripts/
  analysis/               case analyses -> results/*.json
  table1_cases.py, table2_measured_vs_calculated.py   Tables 1 and 2
  one script per figure of the paper with computed data (names in the table below)
  interface_check.py      interface stresses quoted in the Discussion
  beam_input_comparison.py  force-input and displacement-input beams against the finite element case
  reproduce_all.py        runs everything in order
results/                  JSON and CSV outputs of the scripts (written by reproduce_all.py)
CITATION.cff              citation metadata
LICENSE                   MIT License (code)
```

## Requirements

Python 3.11 (tested with 3.11.9 on Windows 11).

```
pip install -r requirements.txt
```

`numpy`, `scipy` and `matplotlib` are enough for the solution, the case analyses, the tables and the data of all figures except
the mesh of Fig. 3(a). `gmsh` and `pyamg` are needed only for the finite element code in `fe/` and for the mesh of Fig. 3(a).

## Reproducing the paper

No environment variables or options are needed. Run from the repository root:

```
python scripts/reproduce_all.py
```

This runs 45 scripts in dependency order and writes `results/` (JSON and CSV). No figure files are written; the scripts that belong to a
figure collect the data plotted in it. It takes about 10 minutes (12.9 minutes in the last full run) on a workstation with 32 logical
cores. The wall-clock time of every script is written to `results/runtimes.json`. The longest steps are the parameter grids
(`huang_parameter_ranges.py`, `zheng_modulus_grid.py`), which use up to 8 processes. Any script can also be run on its own once the
results it reads exist (see its docstring), for example

```
python scripts/calculated_vs_measured.py
```

`analysis/huang_parameter_ranges.py` must run before `analysis/huang_tests.py`, which reads its eta interval; `reproduce_all.py`
keeps this order. The finite element results are archived in `data/fe/` and are read by the scripts; the finite element
models are not rerun by `reproduce_all.py`. To rerun them, see `fe/README.md` (one case takes 1-6 minutes).

## Paper items, scripts and outputs

Figs. 1 and 2 are diagrams; the data of the reference case in Fig. 1 are computed by `scripts/analysis/reference_case_free_field.py`.
Unless stated otherwise, outputs are in `results/`.

| Paper item | Scripts | Output |
|---|---|---|
| Table 1 (cases, alpha, unit weights) | case analyses below; `table1_cases.py` | `table1_cases.csv` |
| Table 2 (measured and calculated) | case analyses below; `analysis/accuracy_statistics.py`; `table2_measured_vs_calculated.py` | `table2_measured_vs_calculated.csv` |
| Fig. 3 (analytical and finite element results at the excavation center) | `analysis/fe3d_comparison.py`; `fe_ring_comparison.py` | `fe_ring_comparison.json` |
| Fig. 4 (effect of the ground below the tunnel) | `analysis/fe3d_comparison.py`; `ground_below_tunnel.py` | `ground_below_tunnel.json` |
| Fig. 5 (earth pressure, Case 1) | `analysis/case01_zheng_test_a.py`, `case01_earth_pressure.py`, `zheng_modulus_grid.py`, `zheng_intervals.py`, `zheng_parameter_region.py`; `earth_pressure_zheng.py` | `earth_pressure_zheng.json` |
| Fig. 6 (bending moment, Cases 1, 5-7) | `analysis/case01_zheng_test_a.py`, `huang_parameter_ranges.py`, `huang_tests.py`; `bending_moment.py` | `bending_moment.json` |
| Fig. 7 (transverse deformation, Cases 1, 3, 4) | `analysis/case01_zheng_test_a.py`, `ng_convergence.py`; `transverse_deformation.py` | `transverse_deformation.json` |
| Fig. 8 (heave, Cases 3-7, 12, 13) | `analysis/changsha_heave.py`, `bund_heave.py`, `huang_tests.py`, `ng_crown_heave.py`; `heave_profiles.py` | `heave_profiles.json` |
| Fig. 9 (alpha from other measurements of the same case) | `analysis/zheng_pressure_only.py`, `changsha_heave.py`, `ng_convergence.py`; `alpha_from_other_measurements.py` | `alpha_from_other_measurements.json` |
| Fig. 10 (model tests with alpha = 1, Cases 8-11) | `analysis/li2025_model_box.py`, `cheng2021_model_box.py`, `yao2018_half_space.py`, `mao2026_test_S.py`, `model_tests_alpha1.py`; `model_tests_rings.py` | `model_tests_rings.json` |
| Fig. 11 (calculated against measured, Abstract statistics) | `analysis/accuracy_statistics.py`; `calculated_vs_measured.py` | `calculated_vs_measured.json`, `accuracy_statistics.json` |
| Fig. 12 (response mechanisms), Discussion "Earth pressure and lining response" | `analysis/sensitivity_changsha.py`, `moment_ratio_li2026.py`; `response_mechanisms.py` | `response_mechanisms.json`, `sensitivity_changsha.json` |
| Field Cases 14-18 | `analysis/case14_toronto.py`, `case15_16_li2026_field.py`, `case17_guimiao_road.py`, `case18_force_input.py`, `field_cases_14_18.py` | `field_cases_14_18.json` |
| Discussion, "Crown heave and interface slip" | `interface_check.py` | `interface_check.csv`, `interface_check.json` |
| Discussion, "Applicability and parameter selection" | `analysis/case02_zheng_test_b.py`, `ng_crown_heave.py` | JSON files of these scripts |
| "Finite element model" (numerical accuracy of the solution) | `analysis/numerical_convergence.py` | `numerical_convergence.json` |
| Appendix A (beam constants) and the displacement-input beam | `beam_input_comparison.py` | `beam_input_comparison.csv` |
| Eq. (10) and Appendix B | `tunnel_excavation/ring.py` (`modal_coefficients`, `soil_stiffness`); `tunnel_excavation/thick_ring.py` (`navier_tangential_ratio`) | - |

### Interface check

`interface_check.py` superimposes the excavation-induced increments at the final stage on the geostatic stresses
(K_geo = 1 - sin phi, water table at the ground surface for the saturated cases) and reports, for the cases calculated with
the half-space free field (Cases 1, 3-7 and 11-18), the minimum total normal stress relative to its initial value (full slip),
the maximum no-slip shear stress, and its ratio to the capacity sigma_n' tan(2 phi/3). The friction angle of Cases 11 and 14-17
is assumed (30 degrees). Case 13 enters with alpha = 1.

## Conventions

Units kN, m, kPa. z is positive downward; the angle theta is measured from the crown toward +y. Stress increments are
positive in tension; the change in earth pressure dp is positive in compression; the bending moment is positive for
outer-fiber tension; heave and the tunnel displacement w are positive upward. All responses are excavation-induced
increments and are linear in alpha, so most analyses compute them at alpha = 1 and scale them.

Symbols follow the paper: alpha unloading coefficient, eta ring rigidity ratio, zeta longitudinal rigidity ratio,
psi = k_i R / G interface stiffness, beta wall-friction fraction, E_s and nu of the soil, a0, a1, b1, a2, b2 Fourier
coefficients of dp, k_r and k_t spring stiffnesses of the bedded ring model, Q_F moment ratio.

## Data sources

The case inputs and the measured values come from the publications listed in `data/README.md` (one row per case). The measured
data in `data/measured` were digitized from figures or transcribed from tables of those publications; the source (paper,
figure or table) and the way the values were obtained are given in the header lines of each file and in the notes of each case
file. Only numbers are stored, no figures or text of the source papers. The finite element results in `data/fe/` were produced
by the code in `fe/`.

## License

The code is released under the MIT License (`LICENSE`). The data in `data/` are licensed under CC BY 4.0; please also cite the
original publications of the measured values.
