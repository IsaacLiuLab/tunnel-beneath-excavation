# Finite element models of the model boxes ("Model tests with alpha = 1")

Elastic three-dimensional finite element analyses of the 1g model boxes of Li et al. (2025) and Cheng et al. (2021) and of
the centrifuge box of Mao et al. (2026). Quarter models (x along the tunnel, y across, z up) with a rough rigid base, smooth
side walls (rollers), symmetry planes x = 0 and y = 0, curved ten-node tetrahedra (TET10), prototype scale (kN, m, kPa).

| File | Purpose |
|---|---|
| `box_cases.py` | geometry, materials and mesh sizes of every box case used in the paper |
| `box_mesh.py` | Gmsh mesh of the quarter box, with or without the lined tunnel (pit removed or force sheet) |
| `box_free_field.py` | box WITHOUT the tunnel: the free field of the model box, sampled on the tunnel boundary and along the axis |
| `box_fe.py` | box WITH the tunnel (full slip or no slip): check of the model-box free field, dotted lines of Fig. 10 |

The finite element kernel (stiffness, loads, PyAMG-preconditioned conjugate gradients) is `fe/fe3d/fem3d.py`, shared with
the verification of "Comparison with 3D finite element analyses". Requirements: Python 3.11, numpy, scipy, gmsh (4.15.2 used here), pyamg.

## Model-box free field
The free field of the box is the finite element solution without the tunnel. `box_free_field.py` writes, for each case,
the stresses and displacements at 144 points of the tunnel boundary at the requested sections and the ring-mean
displacements and the line load D sigma_z along the axis. The relations of "Soil-tunnel interaction" are then applied to these samples
without modification (`tunnel_excavation.model_box.SampledFreeField` with `tunnel_excavation.ring.earth_pressure`), and the
n = 1 order follows from the finite Pasternak beam loaded by the same free field (`tunnel_excavation.model_box.axis_forces`).

Commands used for `data/fe/box/free_field_*.json` (run from the repository root):

    python fe/box/box_free_field.py li_He4_slip_exc li_He8_slip_exc li_He12_slip_exc li_He12_slip_wide cheng38_slip_exc --out data/fe/box
    python fe/box/box_free_field.py mao_slip_exc --stations 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 --refine-x 22 --out data/fe/box

Runtime on this machine (32 logical cores, the two commands run at the same time): Li 14-16 s per case, large Li domain
23 s, Cheng 16 s, Mao 380 s (122,666 elements; the refined zone extends to x = 22 m so that all 21 sections lie in the fine
mesh). The archived runs logged 9-20 s for the Li and Cheng boxes and 230 s for the Mao box.
The element counts (10,053 / 10,368 / 10,183 / 18,254 / 14,548 / 122,666) are those of the archived runs, and the ring
samples reproduce the archived free-field results of the archived analysis to 2e-10 kPa. The rerun of the archived campaign on a cluster (gmsh 4.13.1) gave slightly different meshes; the model-box
pressures differ from those by at most 0.09 kPa.

## Box with the tunnel
`box_fe.py` reproduces the archived analyses in `data/fe/box/<case>.json` (copied from the archived runs, see the README
there). They were not rerun for this repository. Logged runtimes of the archived runs (same workstation): Li boxes 18-20 s,
Li force-sheet boxes about 20-25 s, Cheng 52-59 s, Mao 32-59 s per case. Example:

    python fe/box/box_fe.py li_He12_slip_exc --out fe/box/output

Boundary conditions: base nodes fixed in x, y, z; end wall x = Lx: u_x = 0 (soil only; the lining end is free); side wall
y = Ly: u_y = 0; symmetry planes x = 0 and y = 0. Loading: upward traction q on the pit base (or on the force sheet at
z = -He over the pit area). Full slip: duplicated interface nodes sharing only the radial displacement.
