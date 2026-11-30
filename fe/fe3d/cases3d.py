"""Finite element cases of "Comparison with 3D finite element analyses" (linear elastic; the excavation is the unloading stress on the base rectangle,
as in the analytical solution, except in B5). Units: kN, m, kPa.

Geometry of the quarter model: Lx along the tunnel, Ly across, Hz deep (full domain 2 Lx x 2 Ly x Hz).
The lining has Poisson's ratio zero, so that the plane-strain ring and the longitudinal tube have the same modulus
(eta = 1 in the analytical solution).

Reference case ("Finite element model"): excavation 40 m x 24 m, He = 10 m, q = 180 kPa; D = 6 m, z0 = 19 m, t = 0.3 m;
Es = 30 MPa, nu = 0.3; Ec = 30 GPa; domain 180 m x 140 m x 65 m.
  B1  reference case, full slip ("slip") and no slip ("bond")
  B2  crown clearance 0.5D (z0 = 16 m);  B3  clearance 2D (z0 = 25 m);  B4  Es = 90 MPa
  B5  excavated soil removed, the same stress on the excavation base
  D1, D2  domain 0.75 and 1.5 times as large in each direction
  H_base<hb>  rigid rough base at depth hb (25-100 m), rollers on the far sides, domain 260 m x 220 m ("Effect of the ground below the tunnel")
  G1, G2, G3  modulus increasing with depth, E = Es (z/z0)^m (m = 1 or 0.5), not below 0.1 Es, rigid base
Mesh settings: h_lin is the element size at the lining (mesh sweep).
"""
import copy

REFERENCE = dict(geo=dict(Lx=90.0, Ly=70.0, Hz=65.0, R=3.0, t=0.3, z0=19.0, Lp=40.0, Bp=24.0, He=10.0),
                 mat=dict(Es=30e3, nus=0.3, Ec=30e6, nuc=0.0, q=180.0),
                 mesh=dict(h_lin=0.4, h_far=8.0, h_sheet=1.0, grow=0.3),
                 interface="slip", post=dict(x_band=0.6))


def make(**changes):
    """Copy of the reference case with changes given as group__key=value (group "top" for top-level keys)."""
    case = copy.deepcopy(REFERENCE)
    for name, value in changes.items():
        group, key = name.split("__")
        if group == "top":
            case[key] = value
        else:
            case[group][key] = value
    return case


CASES = {
    "B1_slip": make(),
    "B1_bond": make(top__interface="bond"),
    "B2_clear05D_slip": make(geo__z0=16.0),
    "B3_clear2D_slip": make(geo__z0=25.0),
    "B4_E90_slip": make(mat__Es=90e3),
    "B4_E90_bond": make(mat__Es=90e3, top__interface="bond"),
    "B5_excavated_slip": make(geo__excavated=True),
    "D1_small_slip": make(geo__Lx=67.5, geo__Ly=52.5, geo__Hz=48.75),
    "D2_large_slip": make(geo__Lx=135.0, geo__Ly=105.0, geo__Hz=97.5, mesh__h_far=12.0),
}
for _hb in (25, 28, 34, 45, 65, 100):
    CASES[f"H_base{_hb}_slip"] = make(geo__Lx=130.0, geo__Ly=110.0, geo__Hz=float(_hb), top__bc="rigid_base",
                                      mesh__h_far=12.0)
CASES["G1_lin_base65_slip"] = make(geo__Lx=130.0, geo__Ly=110.0, geo__Hz=65.0, top__bc="rigid_base", mesh__h_far=12.0,
                                   mat__profile=("power", 1.0))
CASES["G2_sqrt_base65_slip"] = make(geo__Lx=130.0, geo__Ly=110.0, geo__Hz=65.0, top__bc="rigid_base", mesh__h_far=12.0,
                                    mat__profile=("power", 0.5))
CASES["G3_lin_base34_slip"] = make(geo__Lx=130.0, geo__Ly=110.0, geo__Hz=34.0, top__bc="rigid_base", mesh__h_far=12.0,
                                   mat__profile=("power", 1.0))

# lining element size h (m) and its cap away from the excavation
MESH = {"h06": dict(h_lin=0.6, h_cap=0.8), "h04": dict(h_lin=0.4, h_cap=0.8), "h03": dict(h_lin=0.3, h_cap=0.6),
        "h025": dict(h_lin=0.25, h_cap=0.5)}


def case_with_mesh(name, mesh):
    """Case `name` with the mesh setting `mesh` (e.g. "h04"); the result file is <name>_<mesh>.json."""
    case = copy.deepcopy(CASES[name])
    case["mesh"].update(MESH[mesh])
    return case
