"""Design kit, meshes of OCC shapes read into numpy (docs/design/design-kit.md section 6, items 28 and 33).

build123d's `Shape.tessellate` makes one Python `Vector` per vertex and one tuple per triangle: on the shin frame's final
that was 37 of 70 s (the edge classifier's neighbours and the frame, the closed-mesh check, the front lips). `tessellate`
here meshes the same way (Shape.mesh: BRepMesh only when the shape has no triangulation within the tolerance) and reads
the same faces in the same order into arrays, so the vertices and triangles are the ones build123d returns, bit for bit.
Nothing here knows a part."""
from __future__ import annotations

import numpy as np


def tessellate(shape, tolerance: float, angular_tolerance: float = 0.1):
    """(vertices (n, 3) float, triangles (m, 3) int) of a build123d shape: build123d's Shape.tessellate as arrays."""
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.TopLoc import TopLoc_Location
    shape.mesh(tolerance, angular_tolerance)
    V, F, off = [], [], 0
    for face in shape.faces():
        loc = TopLoc_Location()
        poly = BRep_Tool.Triangulation_s(face.wrapped, loc)
        n = poly.NbNodes()
        if loc.IsIdentity():
            v = np.array([(q.X(), q.Y(), q.Z()) for q in (poly.Node(i) for i in range(1, n + 1))], float)
        else:
            tr = loc.Transformation()
            v = np.array([(q.X(), q.Y(), q.Z()) for q in (poly.Node(i).Transformed(tr) for i in range(1, n + 1))], float)
        t = np.array([poly.Triangle(i).Get() for i in range(1, poly.NbTriangles() + 1)], np.int64).reshape(-1, 3) - 1
        if face.wrapped.Orientation() == TopAbs_REVERSED:
            t = t[:, [0, 2, 1]]
        V.append(v.reshape(-1, 3))
        F.append(t + off)
        off += n
    if not V:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    return np.vstack(V), np.vstack(F)


def sample_surface_even(mesh, count: int, radius=None, seed=None):
    """trimesh.sample.sample_surface_even (4.12) with the close-pair query on a sliding-midpoint KD-tree (balanced_tree=False,
    compact_nodes=False): the same pairs (i < j), so the same points and faces, the query about twice as fast on the
    edge classifier's 4 M point clouds (design kit section 6, items 7 and 20)."""
    import trimesh
    from scipy.spatial import cKDTree
    if radius is None:
        radius = np.sqrt(mesh.area / (3 * count))
    points, index = trimesh.sample.sample_surface(mesh, count * 3, seed=seed)
    pairs = cKDTree(points, balanced_tree=False, compact_nodes=False).query_pairs(radius, output_type="ndarray")
    degree = np.bincount(pairs.ravel(), minlength=len(points))
    column = degree[pairs].argmax(axis=1)                  # of each close pair, the point with more close neighbours goes
    mask = np.ones(len(points), dtype=bool)
    mask[pairs.ravel()[column + 2 * np.arange(len(column))]] = False
    points = points[mask]
    if len(points) >= count:
        return points[:count], index[mask][:count]
    return points, index[mask]
