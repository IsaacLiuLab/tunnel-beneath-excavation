# Finite element code

Two finite element models are used in the paper:

- `fe3d/`: the three-dimensional elastic verification of "Comparison with 3D finite element analyses" (Figs. 3 and 4; Fig. 1(b), 1(f) and the Appendix A beam constants).
- `box/`: the free field of the model boxes of "Model tests with alpha = 1" (see the module docstrings in `box/`); it uses the kernel
  `fe3d/fem3d.py`.

The archived results used by the paper are in `data/fe/`. The analysis scripts read those files; rerunning the finite
element models is not needed to reproduce the paper.

## fe3d: three-dimensional verification

### Model

- Quarter of the domain (symmetry about the excavation center x = 0 and the vertical plane through the tunnel axis
  y = 0). Reference domain 180 m x 140 m x 65 m; heave study 260 m x 220 m with the depth of the fixed bottom boundary
  varied ("Effect of the ground below the tunnel").
- Excavation: the unloading stress q = 180 kPa acts upward on the 40 m x 24 m rectangle at the excavation depth
  (the idealization of the analytical solution, "Free field of the excavation"). Case B5 removes the excavated soil instead.
- Elements: curved ten-node tetrahedra (TET10) for the soil and the solid lining, nodes on the true cylinders
  (Gmsh, HXT algorithm, second order with high-order optimization). Stiffness with the 11-point Keast rule (degree 4);
  loads and traction recovery with six-node triangles and a 6-point rule.
- Lining: continuous tube, Ec = 30 GPa, Poisson's ratio zero, t = 0.3 m, D = 6 m (eta = 1 in the analytical solution).
- Interface: no slip with shared nodes; full slip with duplicated interface nodes sharing only the radial displacement
  (exact linear constraint u = T v).
- Boundaries: Mindlin displacements of the excavation load on the far faces (half-space cases), or a rigid rough base
  with rollers on the far sides ("Effect of the ground below the tunnel").
- Solver: conjugate gradients preconditioned by PyAMG smoothed aggregation with the rigid-body modes as near-null
  space; relative residual 1e-9.
- Output at x = 0: change in earth pressure from the lining nodal forces (harmonics a0 ... a4), hoop force and moment
  from the hoop stress with a linear distribution through the thickness in 5-degree bins within 0.6 m of x = 0, vertical and
  horizontal convergence, and the heave of the crown and invert lines along the tunnel.

### Files

| File | Content |
|---|---|
| `fe3d/fem3d.py` | TET10 kernel: shape functions, assembly, surface loads, stresses, rigid-body modes, solver |
| `fe3d/mesh3d.py` | Gmsh mesh of the quarter domain with the lining and the loaded rectangle |
| `fe3d/cases3d.py` | case definitions (B1-B5, D1-D2, H_base25-100, G1-G3) and mesh settings (h06, h04, h03, h025) |
| `fe3d/run3d.py` | driver: boundary conditions, full-slip constraint, solution, results at the excavation center |
| `fe3d/fe_results.py` | scalars of a result (a0, a1, a2, max \|M\|, convergence, heave) without Gmsh or PyAMG |
| `fe3d/ff_check.py` | free-field runs without the tunnel compared with Mindlin's solution ("Finite element model" and "Effect of the ground below the tunnel") |

### Rerunning a case

```
cd fe/fe3d
python run3d.py B1_slip h06          # -> fe/fe3d/output/B1_slip_h06.json
python run3d.py B1_slip h03          # reference case of "Earth pressure and bending moment"
python ff_check.py                   # -> fe/fe3d/output/ff_check.json
```

The result files of `run3d.py` have the layout of the archived files in `data/fe/fe3d/results/` (keys `case` and `fe`;
the archived files also hold the analytical values of the archived runs under `analytic`, which
`scripts/analysis/fe3d_comparison.py` recomputes). Requirements: Python 3.11, numpy, scipy, gmsh 4.15, pyamg 5.3.

The paper uses these runs (`<case>_<mesh>`): B1_slip_h06, B1_slip_h04, B1_slip_h03, B1_slip_h025, B1_bond_h04,
B2_clear05D_slip_h04, B3_clear2D_slip_h04, B4_E90_slip_h04, B4_E90_bond_h04, B5_excavated_slip_h04,
D1_small_slip_h04, D2_large_slip_h04, H_base{25,28,34,45,65,100}_slip_h04, G1_lin_base65_slip_h04,
G2_sqrt_base65_slip_h04, G3_lin_base34_slip_h04.

### Size and run time

Run times recorded in the original logs (wall clock, single process; the logs do not name the machine):

| Run | Nodes | CG iterations | Time (s) |
|---|---|---|---|
| B1_slip_h06 | 64,325 | 109 | 63 |
| B1_slip_h04 | 88,995 | 112 | 102 |
| B1_slip_h03 | 138,513 | 85 | 204 |
| B1_slip_h025 | 182,439 | 81 | 368 |
| other h04 runs (B1_bond, B2-B5, D1, D2) | 78,100-106,937 | 99-130 | 90-140 |
| H and G runs, 260 m x 220 m domain | 97,688-104,726 | 138-148 | 144-232 |
| ff_check.py, each of six variants | 33,423-36,639 | 26-31 | 22-27 |

Check run with this code (Intel Core i9-14900HX, 32 logical cores, 32 GB memory): `python run3d.py B1_slip h06`
took 69 s (64,325 nodes, 109 iterations, relative residual 8.9e-10). Its a0, a1, a2, max |M|, convergence and heave
equal the archived run `data/fe/fe3d/results/B1_slip_h06.json` within a relative difference of 2e-10; the largest
difference in the earth pressure distribution is 3e-7 kPa. Load resultant 43,200 kN (quarter) and the vertical
reaction balance it within 4e-8 kN.
`python ff_check.py` took 208 s for the six variants (other jobs were running on the machine); every stress and
displacement equals the archived `data/fe/fe3d/ff_check.json` within a relative difference of 1e-11.
