"""Foot sole variants for the WBC physics model: a printed sole mesh replaces the ground-contact layer of both feet.

The R3 training body's feet are 24 convex pieces each, scaled 1.3 x 1.3 about the ankle-roll frame on the long-arm
body (tracking.scale_feet). A variant keeps everything above the sole's top face exactly as that baseline (each scaled
piece clipped at the sole top) and puts the sole below it as vertical prisms of its bottom outline, cut into a grid of
convex cells. MuJoCo and mujoco_warp keep at most four contacts per convex piece on a plane, so one convex sole would
stand on an inscribed quadrilateral; the cells put contact points along the whole outline (the build reports the
flat-ground support area each arm actually gets). Mass, inertia, contact parameters and the ankle frames are unchanged:
the foot's collision shape is the one change.

A contact solid (the sole united with the printed boot up to some height, filled) is built with --sole-top: the sole
cells stop at the sole's top face as above, the solid between that face and its own top is cut into boot cells (the
convex hull, per grid column of the boot's outline, of the solid's horizontal sections), and the baseline is clipped at
the solid's top. The boot cells start at the sole top, far above plane_convex's 1 mm search band, so the ground contact
is the sole's alone; they add the boot's outline, which bulges past the sole, to collisions with the other foot and the
world.

    .venv/bin/python -B control/wbc/feet.py build --sole SOLE.stl --out FEET.json   # local, trimesh + shapely
    .venv/bin/python -B control/wbc/feet.py build --sole CONTACT.stl --sole-top 2 --out FEET.json
    tracking.env_cfg(..., sole=FEET.json)                                          # worker, numpy + mujoco only

Frames. The sole mesh is in the body manifest frame (mm): +x outboard of the R_ leg, -y toe, +z up, ground z = -2,
ankle roll axis along y through ANKLE_ROLL_MM, ankle pitch axis along x through ANKLE_PITCH_MM. The R3 R_foot frame (m)
has its origin on the roll axis, +x toe, +y outboard (R_ links are on +y, frames.json), +z up: (x, y, z)_manifest ->
(-(y + 13.5), x - 67, z - 19) / 1000. The R3 pitch axis is 42 mm above and 17.5 mm behind the roll axis and 9 mm
inboard, as in the manifest (61 - 19, 4 - -13.5, 67 - 58). The left foot is the mirror image. R3's L_foot frame sits
5.5 mm further forward of its pitch axis than R_foot's (body pos x 0.023 against 0.0175; its foot meshes are shifted
back by the same amount), so the left sole is placed by the pitch axis, like R3's own left foot: x_L = x_R - 0.0055,
y_L = -y_R.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MJCF = ROOT / 'artifacts/robot/model/timestep/cove50-rigid.xml'
ANKLE_ROLL_MM = (67.0, -13.5, 19.0)    # a point on the R ankle roll axis (along y), manifest frame, zero pose
ANKLE_PITCH_MM = (58.0, 4.0, 61.0)     # a point on the R ankle pitch axis (along x)
GROUND_MM = -2.0                        # the sole bottom
L_SHIFT_M = -0.0055                     # R3 L_foot frame against R_foot frame along x, relative to the pitch axes
BASE_SCALE = (1.3, 1.3)                 # the long-arm body's feet (tracking.scale_feet), the baseline arm
# FSR 402 stack sites (head centres) in the manifest frame, from the candidate's pocket report (report_c1.json
# sole_pockets); the 10 mm silicone actuator presses the sensor (robot/electronics/sensing/foot-contact-coupon.json).
FSR_SITES_MM = dict(toe_lateral=(72.0, -50.45), heel_lateral=(72.0, 12.0), mid_medial=(41.0, -5.0))
FSR_ACTUATOR_D_MM = 10.0


def to_foot(p_mm):
    """Manifest points (mm, [..., 2 or 3]) in the R3 R_foot frame (m)."""
    p = np.asarray(p_mm, float)
    x, y = -(p[..., 1] - ANKLE_ROLL_MM[1]), p[..., 0] - ANKLE_ROLL_MM[0]
    out = [x, y] + ([p[..., 2] - ANKLE_ROLL_MM[2]] if p.shape[-1] == 3 else [])
    return np.stack(out, -1) / 1000.0


def mirror(p):
    """R_foot frame points to the matching L_foot frame points (by the pitch axes)."""
    q = np.array(p, float)
    q[..., 0] += L_SHIFT_M
    q[..., 1] *= -1
    return q


def r3_foot_pieces(side, scale=BASE_SCALE):
    """The R3 foot's collision pieces as vertex arrays in the foot body frame (m), scaled as tracking.scale_feet."""
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(MJCF))
    b, out = m.body(f'{side}_foot').id, []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == b and m.geom(g).name.startswith('collision_'):
            i = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]].astype(float)
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, m.geom_quat[g])
            w = v @ R.reshape(3, 3).T + m.geom_pos[g]  # MJCF geoms have no pos: the mesh files are in the body frame
            out.append(w * np.array([scale[0], scale[1], 1.0]))
    return out


def clip_above(V, z0):
    """The convex hull of V cut to z >= z0 (vertices), or None when nothing is left above."""
    from scipy.spatial import ConvexHull
    if V[:, 2].min() >= z0:
        return V
    if V[:, 2].max() <= z0 + 1e-4:
        return None
    hull = ConvexHull(V)
    keep = [V[V[:, 2] >= z0]]
    for s in hull.simplices:
        for a, b in ((s[0], s[1]), (s[1], s[2]), (s[2], s[0])):
            za, zb = V[a, 2], V[b, 2]
            if (za - z0) * (zb - z0) < 0:
                t = (z0 - za) / (zb - za)
                keep.append((V[a] + t * (V[b] - V[a]))[None])
    P = np.unique(np.round(np.concatenate(keep), 7), axis=0)
    return P if len(P) >= 4 and np.ptp(P[:, 2]) > 1e-4 else None


def plane_contacts(V):
    """The (up to) four contacts mujoco_warp's plane_convex keeps for a convex piece standing flat (exhaustive search,
    collision_primitive.plane_convex): deepest vertex, the farthest from it, then the farthest from those lines."""
    s = -V[:, 2]
    a = V[np.argmax(s)]
    ok = s > s.max() - 1e-3
    pick = lambda d: V[np.argmax(np.where(ok, d, -1e9))]
    b = pick(((V - a) ** 2).sum(1))
    n = np.array([0, 0, 1.0])
    c = pick(np.abs((a - V) @ np.cross(n, a - b)))
    d = pick(np.abs((a - V) @ np.cross(n, a - c)) + np.abs((b - V) @ np.cross(n, b - c)))
    P = np.array([a, b, c, d])
    return P[P[:, 2] < V[:, 2].min() + 1e-5]


def footprint(pieces):
    """Flat-ground footprint (shapely, m) and the hull of the contacts MuJoCo keeps standing flat."""
    from shapely.geometry import MultiPoint
    from shapely.ops import unary_union
    zmin = min(p[:, 2].min() for p in pieces)
    faces, pts = [], []
    for p in pieces:
        low = p[p[:, 2] < zmin + 1e-3]
        if len(low) >= 3:
            faces.append(MultiPoint(low[:, :2]).convex_hull)
        if p[:, 2].min() < zmin + 1e-5:
            pts += list(plane_contacts(p))
    return unary_union(faces), MultiPoint(np.array(pts)[:, :2]).convex_hull, len(pts), zmin


def boot_cells(mesh, z_mm, cells, step_mm=2.75, tol_mm=0.25, max_dev_mm=0.5, min_mm=4.0):
    """Convex cells of the solid between heights z_mm = (sole top, solid top), manifest mm, as foot-frame vertex arrays:
    per column of a grid over the boot's outline, the hull of the solid's sections (taken 0.05 mm inside each end,
    placed at the ends) cut to that column. A column whose sections' hulls stand off them by more than max_dev_mm (a
    concave stretch, such as where the boot's medial bulge meets the heel taper) is halved along its longer side until
    they do or it is min_mm wide; the boot never touches the ground, so its cells are free to follow the outline."""
    from scipy.spatial import ConvexHull
    from shapely.geometry import MultiPoint, Polygon, box
    from shapely.ops import unary_union
    n = int(np.ceil((z_mm[1] - z_mm[0]) / step_mm - 1e-9)) + 1
    levels = np.linspace(z_mm[0], z_mm[1], n)
    secs = []
    for zl in levels:
        cut = mesh.section(plane_origin=[0, 0, float(np.clip(zl, z_mm[0] + 0.05, z_mm[1] - 0.05))], plane_normal=[0, 0, 1])
        sec = unary_union([Polygon(d[:, :2]).buffer(0) for d in cut.discrete]).simplify(tol_mm)
        secs.append(unary_union([Polygon(to_foot(np.array(g.exterior.coords[:-1]))) for g in getattr(sec, 'geoms', [sec])]))
    x0, y0, x1, y1 = unary_union(secs).bounds
    zf = (levels - ANKLE_ROLL_MM[2]) / 1000
    out = []

    def column(b):
        parts = [[g for g in getattr(sec.intersection(box(*b)), 'geoms', [sec.intersection(box(*b))])
                  if g.geom_type == 'Polygon' and g.area > 1e-8] for sec in secs]
        dev = max([MultiPoint(np.concatenate([np.array(g.exterior.coords) for g in gs])).convex_hull.exterior
                   .hausdorff_distance(unary_union(gs).boundary) for gs in parts if gs] or [0.0])
        w, h = b[2] - b[0], b[3] - b[1]
        if dev > max_dev_mm / 1000 and max(w, h) > 2 * min_mm / 1000:
            mid = (b[0] + w / 2, b[1] + h / 2)
            halves = ((b[0], b[1], mid[0], b[3]), (mid[0], b[1], b[2], b[3])) if w >= h else \
                ((b[0], b[1], b[2], mid[1]), (b[0], mid[1], b[2], b[3]))
            for hb in halves:
                column(hb)
            return
        pts = [np.c_[np.array(g.exterior.coords[:-1]), np.full(len(g.exterior.coords) - 1, z)]
               for gs, z in zip(parts, zf) for g in gs]
        if pts and len(P := np.concatenate(pts)) >= 4 and np.ptp(P[:, 2]) > 1e-4:
            out.append(P[ConvexHull(P).vertices])

    for i in range(cells[0]):
        for j in range(cells[1]):
            column((x0 + (x1 - x0) * i / cells[0], y0 + (y1 - y0) * j / cells[1],
                    x0 + (x1 - x0) * (i + 1) / cells[0], y0 + (y1 - y0) * (j + 1) / cells[1]))
    return out, levels


def build(sole, out, cells=(4, 2), sole_top=None):
    import trimesh
    from shapely.geometry import Polygon, box
    from shapely.ops import unary_union
    mesh = trimesh.load(sole)
    if not mesh.is_watertight:
        raise ValueError(f'{sole} is not watertight')
    z = mesh.vertices[:, 2]
    if abs(z.min() - GROUND_MM) > 1e-3:
        raise ValueError(f'sole bottom at {z.min():.3f} mm, expected the ground plane {GROUND_MM}')
    top_mm = z.max() if sole_top is None else sole_top
    bottom = np.all(np.abs(mesh.triangles[:, :, 2] - z.min()) < 1e-4, axis=1)
    outline_mm = unary_union([Polygon(t[:, :2]) for t in mesh.triangles[bottom]]).simplify(0.05)
    outline = Polygon(to_foot(np.array(outline_mm.exterior.coords[:-1])))
    # Vertical prisms of the bottom face (the 0.8 mm edge chamfer above it is left out: a near-floor rim inside
    # plane_convex's 1 mm search band would take contact slots and never touch), cut into a grid of convex cells.
    z0, z1 = (GROUND_MM - ANKLE_ROLL_MM[2]) / 1000, (top_mm - ANKLE_ROLL_MM[2]) / 1000
    x0, y0, x1, y1 = outline.bounds
    sole_cells = []
    for i in range(cells[0]):
        for j in range(cells[1]):
            cell = outline.intersection(box(x0 + (x1 - x0) * i / cells[0], y0 + (y1 - y0) * j / cells[1],
                x0 + (x1 - x0) * (i + 1) / cells[0], y0 + (y1 - y0) * (j + 1) / cells[1]))
            if cell.is_empty or cell.area < 1e-6:
                continue
            xy = np.array(cell.exterior.coords[:-1])
            sole_cells.append(np.vstack([np.c_[xy, np.full(len(xy), z0)], np.c_[xy, np.full(len(xy), z1)]]))
    sites = {k: to_foot(v).tolist() for k, v in FSR_SITES_MM.items()}
    doc = dict(schema='ape0.wbc.feet.v1', sole=str(sole), sole_sha256=hashlib.sha256(Path(sole).read_bytes()).hexdigest(),
        frames=dict(ankle_roll_mm=ANKLE_ROLL_MM, ankle_pitch_mm=ANKLE_PITCH_MM, ground_mm=GROUND_MM, left_shift_m=L_SHIFT_M,
            map='R_foot (m) = (-(y + 13.5), x - 67, z - 19) / 1000 of the manifest (mm); L = mirror y, x - 0.0055'),
        base_scale=BASE_SCALE, sole_top_m=z1, cells=list(cells), fsr_actuator_d_mm=FSR_ACTUATOR_D_MM, sides={}, arms={})
    clip, boot = z1, []
    if sole_top is not None:  # a contact solid: the boot above the sole top, the baseline clipped at the solid's top
        boot, levels = boot_cells(mesh, (sole_top, z.max()), cells)
        clip = (z.max() - ANKLE_ROLL_MM[2]) / 1000
        doc.update(contact_top_m=clip, boot_levels_mm=levels.round(3).tolist())
    for side in 'RL':
        base = r3_foot_pieces(side)
        upper = [p for p in (clip_above(V, clip) for V in base) if p is not None]
        cells_side = sole_cells if side == 'R' else [mirror(c) for c in sole_cells]
        boot_side = boot if side == 'R' else [mirror(c) for c in boot]
        doc['sides'][side] = dict(upper=[p.round(7).tolist() for p in upper], sole=[c.round(7).tolist() for c in cells_side],
            fsr_sites={k: (v if side == 'R' else mirror(np.array(v)).tolist()) for k, v in sites.items()})
        if sole_top is not None:
            doc['sides'][side]['boot'] = [c.round(7).tolist() for c in boot_side]
        for arm, pieces in (('baseline', base), ('sole', upper + cells_side + boot_side)):
            foot, support, n, zmin = footprint(pieces)
            doc['arms'].setdefault(arm, {})[side] = dict(
                footprint=[list(c) for c in np.round(np.array(foot.convex_hull.exterior.coords[:-1]), 6)]
                    if foot.geom_type != 'Polygon' else [list(c) for c in np.round(np.array(foot.exterior.coords[:-1]), 6)],
                footprint_area_mm2=round(foot.area * 1e6), length_mm=round((foot.bounds[2] - foot.bounds[0]) * 1e3, 1),
                width_mm=round((foot.bounds[3] - foot.bounds[1]) * 1e3, 1), bottom_z_m=round(zmin, 5),
                flat_contacts=n, flat_support_area_mm2=round(support.area * 1e6),
                flat_support_share=round(support.area / foot.area, 3), pieces=len(pieces))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(doc) + '\n')
    return {a: {s: {k: v for k, v in d.items() if k != 'footprint'} for s, d in sides.items()} for a, sides in doc['arms'].items()}


def apply(spec, feet_json):
    """Replace both feet's collision pieces in an R3 spec (unscaled) by the variant's: the baseline pieces clipped at
    the sole top (a contact solid's top) plus the sole cells (and boot cells), with the R3 foot geoms' own contact
    parameters. Mass and inertia are untouched."""
    import mujoco
    doc = json.loads(Path(feet_json).read_text())
    for side in 'RL':
        body = spec.body(f'{side}_foot')
        old = [g for g in body.geoms if g.name.startswith(f'collision_{side}_foot_')]
        if not old:
            raise ValueError(f'no collision_{side}_foot_ geoms in the spec')
        ref = old[0]
        params = dict(friction=list(ref.friction), solref=list(ref.solref), solimp=list(ref.solimp), condim=ref.condim,
            contype=ref.contype, conaffinity=ref.conaffinity, group=ref.group, priority=ref.priority, margin=ref.margin,
            gap=ref.gap, solmix=ref.solmix, rgba=list(ref.rgba))
        for g in old:
            spec.delete(g)
        pieces = doc['sides'][side]['upper'] + doc['sides'][side]['sole'] + doc['sides'][side].get('boot', [])
        for i, verts in enumerate(pieces):
            mesh = spec.add_mesh(name=f'c_{side}_foot_variant_{i}', uservert=np.asarray(verts, float).ravel().tolist())
            body.add_geom(name=f'collision_{side}_foot_{i}', type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh.name,
                density=0, **params)
    return spec


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('--sole', type=Path, required=True, help='sole mesh (STL), right foot, manifest frame (mm)')
    b.add_argument('--out', type=Path, required=True)
    b.add_argument('--cells', type=int, nargs=2, default=(4, 2), help='sole cells along the length and across')
    b.add_argument('--sole-top', type=float, help='for a contact solid (sole and lower boot): the sole top face (manifest mm)')
    args = parser.parse_args()
    print(json.dumps(build(args.sole, args.out, tuple(args.cells), args.sole_top), indent=1))


if __name__ == '__main__':
    main()
