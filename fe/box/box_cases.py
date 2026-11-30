"""Model-box finite element cases of "Model tests with alpha = 1" (prototype scale; kN, m, kPa).

Quarter models (x >= 0 along the tunnel, y >= 0 across, z up) with a rough rigid base and smooth side walls (rollers).
geo: Lx, Ly, Hz quarter box; R, t outer radius and thickness of the lining; z0 axis depth; Lp, Bp full pit length and
width; He excavation depth; Lt tunnel length in the quarter model (tunnel from x = 0 to Lt); e axis offset across;
excavated: the soil above the pit base is removed and the unloading q acts on the pit base (otherwise on a force sheet).
mat: Es, nus soil; Ec, nuc lining (Ec includes the ring rigidity ratio eta, see the notes); q unloading stress.
interface: "slip" (full slip) or "bond" (no slip) for the analyses with the tunnel.
"""
import copy

GAMMA_LI = 20.73        # unit weight used by Li et al. (2025) for the unloading, kN/m3

# Li et al. (2025): box 1.2 x 0.6 x 0.8 m at 1:40 -> 48 x 24 x 32 m; pit B = 20 m across over the full box length;
# tunnel D 6 m, axis 19 m, 16.8 m long; Es 10 MPa (assumed), nu 0.3; lining 34.5 GPa x eta 0.45, t 0.3 m.
LI = dict(geo=dict(Lx=24.0, Ly=12.0, Hz=32.0, R=3.0, t=0.3, z0=19.0, Lp=48.0, Bp=20.0, He=12.0, Lt=8.4),
          mat=dict(Es=10e3, nus=0.30, Ec=34.5e6*0.45, nuc=0.0, q=GAMMA_LI*12.0),
          mesh=dict(h_lin=0.4, h_far=3.0, h_sheet=0.8, grow=0.3, h_cap=0.8), interface="slip", post=dict(x_band=0.6))

# Cheng et al. (2021): box 4.0 x 1.5 x 2.0 m at 1:20 -> 80 m across x 30 m along; soil 1925 mm -> 38.5 m; tunnels 30 m
# long (wall to wall), axes at y = +-6.5 m, depth 20 m; pit 35 m across x 20 m along, He 8 m; q 154.1 kPa;
# Es 19.7 MPa, nu 0.31; lining 34.5 GPa, t 0.3 m. Model walls 400 mm high (= He, not embedded): no wall friction.
CHENG = dict(geo=dict(Lx=15.0, Ly=40.0, Hz=38.5, R=3.0, t=0.3, z0=20.0, Lp=20.0, Bp=35.0, He=8.0, Lt=15.0, e=6.5),
             mat=dict(Es=19.7e3, nus=0.31, Ec=34.5e6, nuc=0.0, q=154.1),
             mesh=dict(h_lin=0.4, h_far=3.0, h_sheet=0.8, grow=0.3, h_cap=0.8), interface="slip", post=dict(x_band=0.6))

# Mao et al. (2026), test S: box 900 x 800 x 850 mm, soil 750 mm, 80 g -> quarter 36 x 32 x 60 m; tunnel D 15.4 m,
# t 0.65 m, axis 33.1 m, 825 mm long -> Lt 33 m; pit 16 x 16 m, He 10 m; q = 19.7 x 10 kPa; Es 93 MPa (assumed);
# lining 36 GPa x 0.59 (measured ring stiffness ratio, applied to the whole continuous lining).
MAO = dict(geo=dict(Lx=36.0, Ly=32.0, Hz=60.0, R=7.7, t=0.65, z0=33.1, Lp=16.0, Bp=16.0, He=10.0, Lt=33.0, e=0.0),
           mat=dict(Es=93e3, nus=0.30, Ec=36e6*0.59, nuc=0.0, q=197.0),
           mesh=dict(h_lin=0.8, h_far=4.0, h_sheet=0.8, grow=0.3, h_cap=1.2), interface="slip", post=dict(x_band=1.0))


def li(He, interface="slip", Es=10e3, excavated=True, **geo):
    case = copy.deepcopy(LI)
    case["geo"].update(He=float(He), excavated=excavated, **geo)
    case["mat"].update(Es=Es, q=GAMMA_LI*He)
    case["interface"] = interface
    return case


CASES = {}
for He in (4, 8, 12):
    for itf in ("slip", "bond"):
        CASES[f"li_He{He}_{itf}_exc"] = li(He, itf)
# force sheet instead of soil removal: soil modulus 5, 10 and 20 MPa at He = 12 m
CASES["li_He12_slip"] = li(12, excavated=False)
CASES["li_He12_slip_E5"] = li(12, Es=5e3, excavated=False)
CASES["li_He12_slip_E20"] = li(12, Es=20e3, excavated=False)
# same pit in a large rigid-base domain (check of the procedure against the half-space solution)
CASES["li_He12_slip_wide"] = li(12, excavated=False, Lx=80.0, Ly=70.0, Hz=90.0)
CASES["li_He12_slip_wide"]["mesh"]["h_far"] = 8.0
for itf in ("slip", "bond"):
    case = copy.deepcopy(CHENG)
    case["geo"]["excavated"] = True
    case["interface"] = itf
    CASES[f"cheng38_{itf}_exc"] = case
for itf in ("slip", "bond"):
    case = copy.deepcopy(MAO)
    case["geo"]["excavated"] = True
    case["interface"] = itf
    CASES[f"mao_{itf}_exc"] = case


def get(name):
    """A copy of the case definition."""
    return copy.deepcopy(CASES[name])
