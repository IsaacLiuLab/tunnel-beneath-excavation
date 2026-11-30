"""Quarter-model mesh (x >= 0, y >= 0) of the ground with a lined circular tunnel along x and the excavation load (Gmsh OCC).

Coordinates of the finite element model: x along the tunnel, y across, z upward with the ground surface at z = 0
(the analytical solution uses z downward). The tunnel axis is at y = 0, z = -z0. The excavation is represented
either by a rectangle of the unloading stress at z = -He (the idealization of the analytical solution, "Free field of the excavation"),
or by removing the excavated soil and loading the excavation base (excavated = True).
Elements: second-order curved tetrahedra (TET10) with nodes on the true cylinders, six-node triangles on the loaded
surface. Returns node coordinates and connectivities (0-based, Gmsh node order).
"""
import numpy as np
import gmsh


def build(Lx, Ly, Hz, R, t, z0, Lp, Bp, He, h_lin=0.35, h_far=8.0, h_sheet=1.0, grow=0.25, excavated=False,
          verbose=False, h_cap=0.8, with_tunnel=True):
    """Mesh of the quarter domain [0, Lx] x [0, Ly] x [-Hz, 0].

    Lp, Bp: full length and width of the excavation (the quarter model holds Lp/2 x Bp/2); He: excavation depth.
    Element size: h_lin at the lining (growing to h_cap away from the excavation along x), h_sheet at the loaded
    rectangle, growing at the rate grow with distance, at most h_far."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
    gmsh.model.add("quarter")
    occ = gmsh.model.occ
    box = occ.addBox(0, 0, -Hz, Lx, Ly, Hz)
    tools = []
    if with_tunnel:
        outer = occ.addCylinder(0, 0, -z0, Lx, 0, 0, R)
        inner = occ.addCylinder(0, 0, -z0, Lx, 0, 0, R - t)
        tools = [(3, outer), (3, inner)]
    if excavated:
        pit = occ.addBox(0, 0, -He, Lp/2, Bp/2, He)
        occ.cut([(3, box)], [(3, pit)], removeObject=True, removeTool=True)
        occ.synchronize()
        box = gmsh.model.getEntities(3)[0][1]
    sheet = [] if excavated else [(2, occ.addRectangle(0, 0, -He, Lp/2, Bp/2))]
    occ.fragment([(3, box)], tools + sheet)
    occ.synchronize()

    # remove the cylinder parts at y < 0 and the void inside the lining
    eps = 1e-6
    lining, voids = [], []
    for dim, tag in gmsh.model.getEntities(3):
        xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(dim, tag)
        if ymin < -eps:
            voids.append((dim, tag))
            continue
        if with_tunnel and ymax <= R + 1e-3 and zmin >= -z0 - R - 1e-3 and zmax <= -z0 + R + 1e-3:
            if ymax <= R - t + 1e-3 and zmin >= -z0 - (R - t) - 1e-3:
                voids.append((dim, tag))
            else:
                lining.append(tag)
    gmsh.model.removeEntities(voids, recursive=True)
    soil = [tag for dim, tag in gmsh.model.getEntities(3) if tag not in lining]
    gmsh.model.addPhysicalGroup(3, soil, 1)
    if lining:
        gmsh.model.addPhysicalGroup(3, lining, 2)

    # loaded surface: the part of the plane z = -He inside the quarter excavation
    load = []
    for dim, tag in gmsh.model.getEntities(2):
        xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(dim, tag)
        if abs(zmin + He) < 1e-4 and abs(zmax + He) < 1e-4 and xmax <= Lp/2 + 1e-4 and ymax <= Bp/2 + 1e-4:
            load.append(tag)
    gmsh.model.addPhysicalGroup(2, load, 3)

    # element size fields
    field = gmsh.model.mesh.field
    fields = []
    if with_tunnel:
        tunnel_surfaces = [tag for dim, tag in gmsh.model.getEntities(2)
                           if abs(gmsh.model.getBoundingBox(dim, tag)[4] - R) < 1e-3
                           or abs(gmsh.model.getBoundingBox(dim, tag)[4] - (R - t)) < 1e-3]
        d_tunnel = field.add("Distance")
        field.setNumbers(d_tunnel, "SurfacesList", tunnel_surfaces)
        field.setNumber(d_tunnel, "Sampling", 120)
        size_tunnel = field.add("MathEval")
        field.setString(size_tunnel, "F", f"min(({h_lin})*(1 + max(0, x - {Lp/2 + 8.0})/12), {h_cap}) + {grow}*F{d_tunnel}")
        fields.append(size_tunnel)
    d_load = field.add("Distance")
    field.setNumbers(d_load, "SurfacesList", load)
    field.setNumber(d_load, "Sampling", 80)
    size_load = field.add("MathEval")
    field.setString(size_load, "F", f"{h_sheet} + {grow}*F{d_load}")
    fields.append(size_load)
    size_cap = field.add("MathEval")
    field.setString(size_cap, "F", f"{h_far}")
    fields.append(size_cap)
    size_min = field.add("Min")
    field.setNumbers(size_min, "FieldsList", fields)
    field.setAsBackgroundMesh(size_min)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.option.setNumber("Mesh.Algorithm3D", 10)               # HXT
    gmsh.model.mesh.generate(3)
    gmsh.option.setNumber("Mesh.HighOrderOptimize", 2)          # untangle curved elements (elastic + optimization)
    gmsh.option.setNumber("Mesh.HighOrderThresholdMin", 0.3)
    gmsh.model.mesh.setOrder(2)

    tags, xyz, _ = gmsh.model.mesh.getNodes()
    xyz = xyz.reshape(-1, 3)
    index = {int(tg): i for i, tg in enumerate(tags)}

    def elements(dim, physical, etype):
        nodes_per_element = 10 if etype == 11 else 6
        out = []
        for entity in gmsh.model.getEntitiesForPhysicalGroup(dim, physical):
            etypes, _, node_tags = gmsh.model.mesh.getElements(dim, entity)
            for e_type, n_tags in zip(etypes, node_tags):
                if e_type == etype:
                    out.append(np.vectorize(index.get)(n_tags.astype(np.int64)).reshape(-1, nodes_per_element))
        return np.vstack(out) if out else np.zeros((0, nodes_per_element), int)

    mesh = dict(xyz=xyz, soil=elements(3, 1, 11), lining=elements(3, 2, 11) if lining else np.zeros((0, 10), int),
                load=elements(2, 3, 9),
                geo=dict(Lx=Lx, Ly=Ly, Hz=Hz, R=R, t=t, z0=z0, Lp=Lp, Bp=Bp, He=He, excavated=excavated))
    gmsh.finalize()
    return mesh
