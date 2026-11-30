# Data

The data in this folder are licensed under CC BY 4.0. Measured values come from the publications listed below; please
cite them when you use the values. Units: kN, m, kPa unless a file states otherwise (moduli in kPa in the case files).

## `cases/`: inputs of the 18 cases

One JSON file per case (Table 1 of the paper): excavation geometry, tunnel and lining, soil, the parameters derived from the measured responses (block `derived`),
measured quantities, the source of every value (`sources`, `notes`), and case-specific keys (stages,
sections, wall friction, beam length, modulus profiles, model box). The stored values of the block `derived` (alpha, eta, ...) document
Table 1; the analysis scripts recompute alpha and use the recomputed values.

| Case | File | Source |
|---|---|---|
| 1, 2 | `case01_zheng_test_A.json`, `case02_zheng_test_B.json` | Zheng et al. (2010), centrifuge, Physical modelling in geotechnics, 549-554 |
| 3, 4 | `case03_ng_cd68.json`, `case04_ng_cd51.json` | Ng et al. (2013), Can. Geotech. J. 50 (8); Ng et al. (2015), Can. Geotech. J. 52 (11) |
| 5-7 | `case05_huang_test1.json` ... `case07_huang_test3.json` | Huang et al. (2014), Proc. ICE Geotech. Eng. 167 (1) |
| 8 | `case08_mao_test_S.json` | Mao et al. (2026), Tunn. Undergr. Space Technol. 170: 107389 |
| 9 | `case09_li_2025.json` | Li et al. (2025), Hazard Control Tunnelling Underground Eng. 7 (1) |
| 10 | `case10_cheng_2021.json` | Cheng et al. (2021), Appl. Sci. 11 (22): 10938 |
| 11 | `case11_yao_2018.json` | Yao et al. (2018), Rock Soil Mech. 39 (7) |
| 12 | `case12_changsha.json` | Yin et al. (2023), Adv. Civ. Eng. 2023: 8897139 |
| 13 | `case13_shanghai_bund.json` | Xu et al. (2025), Sci. Rep. 15: 14561 |
| 14 | `case14_toronto_york_mills.json` | Lo and Ramsay (1991), Tunn. Undergr. Space Technol. 6 (3); Abdel-Meguid et al. (2002), Int. J. Geomech. 2 (4) (tunnel heave: layered free-field heave of Eq. (31) down to the shale, 33.5 m below the axis) |
| 15, 16 | `case15_shenzhen_gangxia.json`, `case16_suzhou.json` | Li et al. (2026), Transp. Geotech. 66: 102448 |
| 17 | `case17_shenzhen_guimiao_road.json` | Meng et al. (2020), Tunn. Undergr. Space Technol. 103: 103504; Meng et al. (2022), 123: 104417 (tunnel heave: layered free-field heave of Eq. (31) down to the weathered granite at El. -76.3 m, 53.6 m below the axis) |
| 18 | `case18_hangzhou_yanan_road.json` | Wei (2013), Rock Soil Mech. 34 (5); Huang et al. (2022), Tunn. Undergr. Space Technol. 122: 104342 |

## `measured/`: measured values used in the comparisons

CSV files. The `#` lines at the top of each file give the source (paper, figure or table), how the values were obtained
(read from a table, or digitized from a figure), the scale, and the unit of every column. Only numbers are stored; no
figures or text of the source papers.

| File | Case | Content |
|---|---|---|
| `zheng2010_testA_pressure.csv`, `_moment.csv`, `_convergence.csv` | 1 | earth pressure (8 cells), moment, vertical convergence at sections D and E |
| `zheng2010_testB_moment.csv` | 2 | moment of Test B |
| `ng2015_convergence.csv`, `ng2015_crown_heave.csv` | 3, 4 | convergence by stage, crown heave along the tunnel |
| `huang2014_bending_moment.csv`, `huang2014_crown_heave.csv` | 5-7 | moments at five positions, crown heave profiles |
| `mao2026_crown_pressure.csv`, `mao2026_vertical_convergence.csv` | 8 | crown pressure at three sections, vertical convergence |
| `li2025_ring_pressure.csv` | 9 | earth pressure at 8 cells, three excavation depths |
| `cheng2021_ring_pressure.csv` | 10 | earth pressure at 16 cells of each tunnel |
| `yao2018_ring_pressure.csv` | 11 | earth pressure at 16 cells |
| `yin2023_changsha_crown_heave.csv` | 12 | crown heave along the tunnel, three stages |
| `xu2025_bund_heave.csv` | 13 | heave along the tunnel |
| `loramsay1991_toronto.csv` | 14 | convergence of both tunnels, maximum heave |
| `li2026_gangxia_ring_points.csv`, `li2026_suzhou_convergence.csv` | 15, 16 | measured ring shapes, convergence along the tunnel |
| `meng2020_guimiao_road.csv` | 17 | vertical convergence and crown heave |
| `wei2013_hangzhou_yanan_road.csv` | 18 | heave and horizontal convergence |

## `fe/`: finite element results

- `fe/fe3d/`: three-dimensional elastic analyses of "Comparison with 3D finite element analyses" (`summary.json`, `results/<case>_<mesh>.json`,
  `ff_check.json`); code in `fe/fe3d/` of the repository root, see `fe/README.md`.
- `fe/box/`: analyses of the model boxes of "Model tests with alpha = 1" (free field without the tunnel, sampled on the tunnel boundary;
  box with the tunnel); see `data/fe/box/README.md` and the code in `fe/box/`.
