"""Quarter-model mesh of a model box (x >= 0 along the tunnel, y >= 0 across, z up, ground surface z = 0) with an
optional lined circular tunnel along x, built with Gmsh (OpenCASCADE kernel).

The tunnel axis lies at (y = e, z = -z0) and the tunnel runs from x = 0 to x = Lt. The unloading acts either on an internal
rectangle at z = -He (force sheet, the idealization of the Mindlin superposition) or on the base of the excavated pit
(excavated = True, the soil above the base is removed). Elements are second-order curved tetrahedra (TET10) with the nodes
on the true cylinders. Returns the node coordinates and the TET10 (soil, lining) and TRI6 (loaded surface) connectivities,
0-based, in Gmsh node order.
"""
import numpy as np
import gmsh


def build(Lx, Ly, Hz, R, t, z0, Lp, Bp, He, h_lin=0.35, h_far=8.0, h_sheet=1.0, grow=0.25, excavated=False, verbose=False,
          h_cap=0.8, with_tunnel=True, Lt=None, e=0.0, refine=None):
    """Lx, Ly, Hz: quarter box; R, t: outer radius and thickness of the lining; z0: axis depth; Lp, Bp: full pit length
    (along x) and width; He: excavation depth. Mesh sizes: h_lin at the lining (capped at h_cap), growing with distance at
    the rate grow; h_sheet at the loaded surface; h_far elsewhere. refine = (xmin, xmax, ymin, ymax, zmin, zmax, h) adds a
    box of size h (used around the ring sections where the free field is sampled)."""
    Lt = Lx if Lt is None else Lt
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
    gmsh.model.add("q")
    occ = gmsh.model.occ
    box = occ.addBox(0, 0, -Hz, Lx, Ly, Hz)
    tools = []
    if with_tunnel:
        outer = occ.addCylinder(0, e, -z0, Lt, 0, 0, R)
        inner = occ.addCylinder(0, e, -z0, Lt, 0, 0, R - t)
        tools = [(3, outer), (3, inner)]
    if excavated:
        pit = occ.addBox(0, 0, -He, Lp/2, Bp/2, He)
        occ.cut([(3, box)], [(3, pit)], removeObject=True, removeTool=True)
        occ.synchronize()
        box = gmsh.model.getEntities(3)[0][1]
    sheet = [] if excavated else [(2, occ.addRectangle(0, 0, -He, Lp/2, Bp/2))]
    occ.fragment([(3, box)], tools + sheet)
    occ.synchronize()

    # remove the cylinder parts outside the box (y < 0) and the void inside the lining
    eps = 1e-6
    lining, voids = [], []
    for dim, tag in gmsh.model.getEntities(3):
        xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(dim, tag)
        if ymin < -eps:
            voids.append((dim, tag))
            continue
        inside_outer = (ymin >= e - R - 1e-3 and ymax <= e + R + 1e-3 and zmin >= -z0 - R - 1e-3 and zmax <= -z0 + R + 1e-3)
        if with_tunnel and inside_outer:
            # bounding box within the inner radius: void; otherwise the lining annulus
            if ymax <= e + R - t + 1e-3 and ymin >= e - (R - t) - 1e-3 and zmin >= -z0 - (R - t) - 1e-3:
                voids.append((dim, tag))
            else:
                lining.append(tag)
    gmsh.model.removeEntities(voids, recursive=True)
    soil_tags = [tg for d, tg in gmsh.model.getEntities(3) if tg not in lining]
    gmsh.model.addPhysicalGroup(3, soil_tags, 1)
    if lining:
        gmsh.model.addPhysicalGroup(3, lining, 2)

    # loaded surface: the rectangle (or pit base) at z = -He inside the pit
    load = []
    for dim, tag in gmsh.model.getEntities(2):
        xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(dim, tag)
        if abs(zmin + He) < 1e-4 and abs(zmax + He) < 1e-4 and xmax <= Lp/2 + 1e-4 and ymax <= Bp/2 + 1e-4:
            load.append(tag)
    gmsh.model.addPhysicalGroup(2, load, 3)

    # mesh size fields
    f = gmsh.model.mesh.field
    fields = []
    if with_tunnel:
        tunnel_surfaces = [tag for dim, tag in gmsh.model.getEntities(2)
                           if abs(gmsh.model.getBoundingBox(dim, tag)[4] - e - R) < 1e-3
                           or abs(gmsh.model.getBoundingBox(dim, tag)[4] - e - (R - t)) < 1e-3]
        d1 = f.add("Distance")
        f.setNumbers(d1, "SurfacesList", tunnel_surfaces)
        f.setNumber(d1, "Sampling", 120)
        size_lining = f.add("MathEval")
        f.setString(size_lining, "F", f"min(({h_lin})*(1 + max(0, x - {Lp/2 + 8.0})/12), {h_cap}) + {grow}*F{d1}")
        fields.append(size_lining)
    d2 = f.add("Distance")
    f.setNumbers(d2, "SurfacesList", load)
    f.setNumber(d2, "Sampling", 80)
    size_sheet = f.add("MathEval")
    f.setString(size_sheet, "F", f"{h_sheet} + {grow}*F{d2}")
    fields.append(size_sheet)
    size_far = f.add("MathEval")
    f.setString(size_far, "F", f"{h_far}")
    fields.append(size_far)
    if refine is not None:
        bx = f.add("Box")
        f.setNumber(bx, "VIn", refine[6])
        f.setNumber(bx, "VOut", 1e3)
        for key, value in zip(("XMin", "XMax", "YMin", "YMax", "ZMin", "ZMax"), refine[:6]):
            f.setNumber(bx, key, value)
        fields.append(bx)
    size_min = f.add("Min")
    f.setNumbers(size_min, "FieldsList", fields)
    f.setAsBackgroundMesh(size_min)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.option.setNumber("Mesh.Algorithm3D", 10)          # HXT
    gmsh.model.mesh.generate(3)
    gmsh.option.setNumber("Mesh.HighOrderOptimize", 2)     # untangle curved elements (elastic + optimization)
    gmsh.option.setNumber("Mesh.HighOrderThresholdMin", 0.3)
    gmsh.model.mesh.setOrder(2)

    tags, xyz, _ = gmsh.model.mesh.getNodes()
    xyz = xyz.reshape(-1, 3)
    index = {int(tg): i for i, tg in enumerate(tags)}

    def elements(dim, physical, etype):
        out = []
        for ent in gmsh.model.getEntitiesForPhysicalGroup(dim, physical):
            types, _, nodes = gmsh.model.mesh.getElements(dim, ent)
            for et, nt in zip(types, nodes):
                if et == etype:
                    k = 10 if etype == 11 else 6
                    out.append(np.vectorize(index.get)(nt.astype(np.int64)).reshape(-1, k))
        return np.vstack(out) if out else np.zeros((0, 10 if etype == 11 else 6), int)

    mesh = dict(xyz=xyz, soil=elements(3, 1, 11), lining=elements(3, 2, 11) if lining else np.zeros((0, 10), int),
                load=elements(2, 3, 9), geo=dict(Lx=Lx, Ly=Ly, Hz=Hz, R=R, t=t, z0=z0, Lp=Lp, Bp=Bp, He=He, excavated=excavated))
    gmsh.finalize()
    return mesh
