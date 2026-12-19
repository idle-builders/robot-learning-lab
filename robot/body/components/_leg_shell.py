"""leg.thigh-shell and leg.shin-cover: the blue thigh shell halves and the shin covers (robot/body/leg/thigh_shell.py
build / shin-cover, Manifold mesh booleans, the same at both levels) on the leg skeleton (robot/body/skeleton/leg-shell.json).

thigh_shell.py reads the roll-flip variant manifest as a whole body (kit.base) and imports the hip-shell kit and leg motion
through roll_flip_checks. Today's settings (TOP_RIM_Z, KNEE_SEAM, LEG_MASTER) make the skin and both edges the leg master's
(leg_shell.py, its own code); what the body still gives the geometry is:
  cell dent    the outer radius pressed in where the pelvis battery cells (hip section) come close over the leg poses
               (cell_dent): the skeleton holds the dent per skin ring and angle;
  arm slots    the squared slots the Stage 5 arms swing in, floored at the arms' lowest point in the wall (arm_slots): the
               skeleton holds the slot boxes;
  Stage 4      the post bores' bottoms and the inner-wall relief round the Stage 4 bracket: the leg's own roll-flip part,
               read from its generator's output.
shin-cover (KNEE_SEAM: both covers from the leg master) reads the body for the cut plane lowered clear of the thigh
hardware over the knee range, the knee wheel's holes (the cap screw), the ankle coupler near the side walls (foot section:
the boss lands stay clear of it), the leg's frame before the cover pilots, and the front-screw bounds.
Measurements against neighbours inside build() (the hip piece and core clearance, the green / yellow free space above the
rim, the skin's containment of the covered parts) and the post screws' hardware rows are checks or bought hardware: left out.
The hip-shell kit and leg motion modules are replaced by stand-ins with the four mesh helpers thigh_shell.py uses, so no
file under robot/body/hip-shell/ is read."""
from __future__ import annotations

import json
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

import _leg_common as LC

SKELETON = "leg-shell.json"
OWN_MESHES = ("R_thigh_roll_flip",)      # the leg's own parts the shell reads (roll-flip-cad's output)


def extract() -> dict:
    """The thigh shell's skeleton entries from today's body (thigh_shell.py's own functions on the roll-flip manifest)."""
    import trimesh
    import thigh_shell as TS
    kit, B = TS.kit, TS.B
    body = kit.base(TS.R.VARIANT)
    th, zz, ro0, _, _ = TS.stations(None)
    ro1, dent_info = TS.cell_dent(body, th, zz, ro0)
    dent = ro0 - ro1
    nz = np.argwhere(np.abs(dent) > 1e-9)   # below a nanometre: nothing
    # the arm slots as arm_slots makes them, on today's tube
    th, zs, ro, ri, _ = TS.stations(body)
    tube = kit.mf(TS.skin(th, zs, ro, ri))
    sw = TS.yellow_sweep(body)
    boxes, rep = [], []
    for y0, y1 in TS.arm_bands():
        for side, (xa, xb) in (("inboard", (-100.0, B.RF_AX)), ("outboard", (B.RF_AX, 250.0))):
            hit = kit.tm(sw ^ tube ^ kit.mf(trimesh.creation.box(bounds=[[xa, y0, 0], [xb, y1, 400]])))
            if len(hit.faces) == 0:
                continue
            z0 = float(hit.vertices[:, 2].min()) - TS.CLEAR
            boxes.append([[xa, y0, z0], [xb, y1, 400]])
            rep.append(dict(side=side, y_band=[round(y0, 2), round(y1, 2)], floor_z=round(z0, 2)))
    rows = {n: dict(mesh=body.parts[n]["mesh"], placement_offset_mm=body.parts[n].get("placement_offset_mm")) for n in OWN_MESHES}
    shin = _extract_shin_cover(TS, body)
    sk = LC.load(SKELETON) if (LC.SKELETONS / SKELETON).exists() else {}
    sk.update(cell_dent=dict(shape=list(dent.shape), z=[float(zz[0]), float(zz[-1])], n_theta=len(th),
                             cells=[[int(i), int(j), float(dent[i, j])] for i, j in nz], info=dent_info),
              arm_slots=dict(boxes=boxes, report=rep), own_meshes=rows, shin_cover=shin)
    for k in ("schema", "section", "note", "source_manifest"):
        sk.pop(k, None)
    return LC.save(SKELETON, TS.R.VARIANT, sk)


class _Stop(Exception):
    pass


def _extract_shin_cover(TS, body) -> dict:
    """The shin cover's entries: the cut plane (z = c + q y) after the thigh hardware swept over the knee range has pushed it
    down (shin_cover's own sweep, stopped where it cuts), the joints and standing pose for the knee poses, the registered
    knee wheel's holes (the cap screw), the ankle coupler's vertices near the side walls with its bounds (the boss lands
    stay clear of it over the ankle range), and the manifest rows of the leg's own parts it reads."""
    import interfaces as I
    man = json.loads(TS.R.VARIANT.read_text())
    got = {}
    cutter = TS.plane_cutter

    def stop(cqp, *a, **k):
        got["plane"] = [float(v) for v in cqp]
        raise _Stop()
    TS.plane_cutter = stop
    try:
        TS.shin_cover()
    except _Stop:
        pass
    finally:
        TS.plane_cutter = cutter
    cp = body.mesh(TS.COUPLER)
    V = np.asarray(cp.vertices, float)
    # cover_mounts reads the coupler's bounds and its vertices in the lands' angular sector about the ankle axis (MOUNT_YZ
    # and the ankle range, configured) near the side walls: only those are kept
    aj = body.joints[TS.ANKLE_PITCH]
    a_o, (lo, hi) = np.asarray(aj["origin_world_mm"], float), aj["range_deg"]
    sa = [float(np.degrees(np.arctan2(y - a_o[1], z - a_o[2]))) for y, z in TS.MOUNT_YZ]
    ang = np.degrees(np.arctan2(V[:, 1] - a_o[1], V[:, 2] - a_o[2]))
    near = (((V[:, 0] > 5.0) & (V[:, 0] < 40.0)) | ((V[:, 0] > 65.0) & (V[:, 0] < 100.0))) \
        & (ang > min(sa) - 31.0 - hi) & (ang < max(sa) + 31.0 - lo)
    by = {p["name"]: p for p in man["parts"]}
    frame = by[TS.FRAME]
    frame_mesh = frame["mesh"]
    frame_offset = frame.get("placement_offset_mm")
    if frame.get("pilot_source_step"):
        frame_mesh = str(Path(frame["pilot_source_step"]).with_suffix(".npz"))
        frame_offset = frame.get("pilot_source_offset_mm")
    fronts = [TS.FRONT_SCREWS.format(k=k) for k in (1, 2)]
    return dict(plane=got["plane"], joints=man["joints"], standing=man.get("standing_pose_deg", {}),
                iface=LC.iface_subset(I.instances(body, man), {"R_knee_ST3025_output", "L_knee_ST3025_output"}),
                coupler=dict(bounds=np.asarray(cp.bounds).tolist(), vertices=np.round(V[near], 6).tolist()),
                frame_mesh=dict(mesh=frame_mesh, placement_offset_mm=frame_offset),
                rows={n: dict(name=n, bounds_mm=by[n]["bounds_mm"]) for n in fronts}, thigh_side=list(TS.THIGH_SIDE))


def _stand_ins(sk):
    """sys.modules stand-ins for the hip-shell kit and leg motion (roll_flip_checks imports them): the mesh helpers
    thigh_shell.py uses, the body from the skeleton."""
    from checks import bodylib as F
    import trimesh

    def mirror_x(m):
        v = m.vertices.copy(); v[:, 0] *= -1
        return trimesh.Trimesh(v, m.faces[:, ::-1], process=True)

    def mf(m):
        import manifold3d as M
        return M.Manifold(M.Mesh(vert_properties=np.asarray(m.vertices, np.float32), tri_verts=np.asarray(m.faces, np.uint32)))

    def tm(x):
        r = x.to_mesh()
        return trimesh.Trimesh(np.asarray(r.vert_properties)[:, :3], np.asarray(r.tri_verts), process=True)

    def loader(row):
        def load():
            m = F.load_mesh(row["mesh"])
            if row.get("placement_offset_mm"):
                m.apply_translation(row["placement_offset_mm"])
            return m
        return load
    meshes = {n: loader(r) for n, r in sk["own_meshes"].items()}
    kit = types.ModuleType("kit")
    kit.F, kit.mirror_x, kit.mf, kit.tm = F, mirror_x, mf, tm
    kit.base = lambda path=None: LC.SkeletonBody({}, meshes)

    def no_motion(*a, **k):
        raise RuntimeError("leg component used the hip-shell leg motion: add what it needs to the leg skeleton")
    lm = types.ModuleType("leg_motion")
    lm.GRID, lm.J, lm.library_poses, lm.solid = None, (), no_motion, no_motion
    sys.modules["kit"], sys.modules["leg_motion"] = kit, lm


def install(out: Path, skeleton: bool = True):
    """Import thigh_shell.py on the stand-ins with its outputs in `out`; with skeleton, its body reads from the skeleton
    (without, only the stand-ins: for the shin frame's pilot holes, which read no body)."""
    sk = LC.load(SKELETON) if skeleton else dict(own_meshes={})
    _stand_ins(sk)
    import manifold3d as M
    import trimesh
    import thigh_shell as TS
    TS.OUT = out
    TS.R.OUT, TS.R.REPORT, TS.R.MOVED = out, out / "report.json", out / "moved"
    TS.R.merge = lambda section, data: None
    TS.R.SHELL_PASS = LC.no_manifest(TS.R.SHELL_PASS)
    TS.R.VARIANT = LC.no_manifest(TS.R.VARIANT, payload=json.dumps(dict(parts=[], roll_flip={})))
    TS.R.VARIANT.write_text = lambda *a, **k: None
    if not skeleton:
        return TS
    d = sk["cell_dent"]

    def cell_dent(body, th, zz, ro):
        assert list(ro.shape) == d["shape"] and abs(zz[0] - d["z"][0]) < 1e-9 and len(th) == d["n_theta"], \
            "thigh shell skin grid changed: re-extract the cell dent (leg.py extract _leg_shell)"
        dent = np.zeros(ro.shape)
        for i, j, v in d["cells"]:
            dent[i, j] = v
        return ro - dent, d["info"]
    TS.cell_dent = cell_dent
    slots = sk["arm_slots"]
    TS.arm_slots = lambda body, tube, sweep=None: ([TS.kit.mf(trimesh.creation.box(bounds=b)) for b in slots["boxes"]],
                                                   slots["report"])
    # checks inside build(), left out: the free space above the rim (green / yellow sweeps), the hip piece and core
    # clearance (pelvis_form), the skin's containment of the covered parts, the shin covers' knee edge (unused with KNEE_SEAM)
    TS.green_rim = lambda body: (M.Manifold(), {})
    TS.yellow_rest = lambda body: M.Manifold()
    TS.hip_clear_req = lambda body, tube: (np.full(TS.EDGE_NTH, np.nan), {})
    TS.requirement = lambda body, edges=None: np.zeros((1, 3))
    TS.containment = lambda Q, surf=None: (np.zeros(1), np.zeros(1))
    TS.cover_radial_plane = lambda body: (0.0, 0.0)
    TS.back_cover_source = lambda body: trimesh.creation.box(bounds=[[0, 0, 0], [1, 1, 1]])
    TS.post_screws = lambda posts, body: ([], {})          # bought hardware rows
    return TS


def _shin_cover_install(TS, e):
    """shin_cover on the skeleton: the stand-in body (joints, front-screw bounds, the frame mesh, the coupler's
    stand-in), the knee wheel's holes, the cut plane; the thigh hardware's sweep (it only lowers the plane, which the
    skeleton holds already lowered) is a box far off."""
    import types
    import trimesh
    import interfaces as I
    from checks import bodylib as F
    ifc = LC.iface(e["iface"])
    I.instances = lambda body, man: ifc
    cp = e["coupler"]

    def frame():
        row = e["frame_mesh"]
        m = F.load_mesh(row["mesh"])
        if row.get("placement_offset_mm"):
            m.apply_translation(row["placement_offset_mm"])
        return m

    meshes = {TS.FRAME: frame}
    meshes[TS.COUPLER] = lambda: types.SimpleNamespace(vertices=np.array(cp["vertices"], float), bounds=np.array(cp["bounds"], float))
    rows = dict(e["rows"], **{n: dict(name=n) for n in e["thigh_side"]})
    body = LC.SkeletonBody(dict(joints=e["joints"], standing=e["standing"], rows=rows), meshes)
    TS.kit.base = lambda path=None: body
    TS.R.VARIANT = LC.no_manifest(TS.R.VARIANT, payload=json.dumps(dict(parts=list(e["rows"].values()), joints=e["joints"])))
    TS.R.VARIANT.write_text = lambda *a, **k: None
    far = trimesh.creation.box(bounds=[[1000.0, 1000.0, 1000.0], [1001.0, 1001.0, 1001.0]])
    TS.R.closed = lambda body, n: far
    c, _, q = e["plane"]
    TS.cover_radial_plane = lambda body: (c, q)


def _front_cover_stub(TS):
    """body.mesh('R_shin_front_hard_cover') feeds only the knee edge, which KNEE_SEAM does not use."""
    import trimesh
    body_cls = type(TS.kit.base())
    mesh = body_cls.mesh

    def m(self, name):
        if name == "R_shin_front_hard_cover":
            return trimesh.creation.box(bounds=[[0, 0, 0], [1, 1, 1]])
        return mesh(self, name)
    body_cls.mesh = m


def build(stage: str, level: str) -> dict:
    import trimesh
    tmp = LC.ROOT / ".cache/tmp"                       # under the checkout: the builder names its files relative to it
    tmp.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp) as d:
        out = Path(d)
        TS = install(out)
        if stage == "thigh_shell":
            assert TS.KNEE_SEAM and TS.TOP_RIM_Z, "the thigh shell component assumes the knee seam and the level rim"
            _front_cover_stub(TS)
            TS.build()
            names = [s + n[1:] for n in TS.NAMES for s in ("R", "L")]
        else:
            _shin_cover_install(TS, LC.load(SKELETON)["shin_cover"])
            covers = TS.shin_cover(geometry_only=True)
            for name, mesh in covers.items():
                mesh.export(out / f"{name}.stl")
                TS.kit.mirror_x(mesh).export(out / f"L{name[1:]}.stl")
            names = [s + n[1:] for n in covers for s in ("R", "L")]
        return {n: trimesh.load(out / f"{n}.stl", force="mesh", process=True) for n in names}
