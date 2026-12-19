"""leg.shin-frame: the shin frame (robot/body/motor-refit/knee_shin_screws.py, then the pilot holes and front lips that
robot/body/leg/thigh_shell.py shin-cover drills into it: frame_pilots) on the leg skeleton (robot/body/skeleton/leg-shin.json,
leg-shin-neighbours.npz).

knee_shin_screws.build_right edits the motor refit's shin frame STEP (the refit original) and reads the shell-pass body
for: the registered knee wheel and ankle-pitch case and their defined holes (interfaces.instances), the knee and ankle
joints, the meshes of the knee wheel, the knee case and the refit frame (flange faces, hub radius, plate outline), and for
its edge jobs every body part within 2 mm of the frame (round_free_edges). The skeleton holds the interfaces, the joints,
the manifest rows the builder reads, and the neighbours' triangles within CROP_MM of today's frame (the builder crops them
to its box itself; its classifier's point cloud is resampled on the kept triangles). The refit frame's STEP, its sleeve STEP and the three motor
refit meshes stay the motor refit's outputs: the frame is an edit of them. The shin cover's mount sites and front-lip
sites (the cover's interface to the frame) are skeleton values too."""
from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path

import numpy as np

import _leg_common as LC

SKELETON = "leg-shin.json"
NEIGHBOURS = LC.SKELETONS / "leg-shin-neighbours.npz"
CROP_MM = 2.5                     # neighbour triangles kept: within this of today's edited frame (the classifier looks 0.8 mm out)
SHIN_COVER_REPORT = LC.ROOT / "artifacts/robot/body/leg/roll-flip/report.json"


def extract() -> dict:
    import interfaces as I
    import knee_shin_screws as KS
    from checks import bodylib as F
    man = json.loads(KS.SHELL_PASS.read_text())
    body = F.Body(man)
    iface = I.instances(body, man)
    by = {p["name"]: p for p in man["parts"]}
    parts = {s + n for s in ("R_", "L_") for n in (KS.WHEEL, KS.ANKLE_CASE)}
    import trimesh
    from scipy.spatial import cKDTree
    # today's edited frame (knee-shin-screws' output): its box grown CROP_MM, and its surface for the triangles near it
    frame = F.load_mesh("artifacts/robot/body/leg/knee-shin-screws/parts/R_shin_combined.npz")
    lo, hi = frame.bounds[0] - CROP_MM, frame.bounds[1] + CROP_MM
    near = cKDTree(np.vstack([frame.vertices, trimesh.sample.sample_surface_even(frame, 400000, seed=1)[0]]))
    skip = re.compile(KS.ROUND_SKIP)
    rows, arrays = [], {}
    for p in man["parts"]:
        n = p["name"]
        if n in ("R_" + KS.PART, "R_" + KS.SLEEVES) or skip.fullmatch(n) or re.fullmatch(KS.STALE_SCREWS, n):
            continue
        bd = p.get("bounds_mm")
        if not bd or np.any(np.asarray(bd[0]) > hi) or np.any(np.asarray(bd[1]) < lo):
            continue
        m = body.mesh(n)
        keep = np.all((m.triangles_center > lo) & (m.triangles_center < hi), axis=1)
        idx = np.nonzero(keep)[0]
        d = np.min([near.query(m.triangles[idx][:, k], distance_upper_bound=CROP_MM + 1.0)[0] for k in range(3)], axis=0)
        idx = idx[d < CROP_MM]
        if len(idx):
            c = m.submesh([idx], append=True)
            arrays[f"{n}|v"], arrays[f"{n}|f"] = np.asarray(c.vertices, np.float32), np.asarray(c.faces, np.int32)
            rows.append(dict(name=n, bounds_mm=bd))
    np.savez_compressed(NEIGHBOURS, **arrays)
    own = {}
    for n in ("R_" + KS.PART, "R_" + KS.SLEEVES, "R_" + KS.WHEEL, "R_" + KS.KNEE_CASE):
        p = by[n]
        step = p["native_step"]
        offset = p.get("native_step_offset_mm")
        own[n] = dict(name=n, mesh=str(Path(step).with_suffix(".npz")), placement_offset_mm=offset,
                      native_step=step, native_step_offset_mm=offset, bounds_mm=p["bounds_mm"])
    rep = json.loads(SHIN_COVER_REPORT.read_text())["shin_back_cover_trim"]
    sites = [{k: v for k, v in s.items() if k != "bed_chamfer_mm"} for s in rep["mounts"]["sites"]]
    fronts = [{k: v for k, v in s.items() if k != "nut_moved_y_mm"} for s in rep["front_cover"]["frame_lips"]]
    return LC.save(SKELETON, KS.SHELL_PASS, dict(
        iface=LC.iface_subset(iface, parts), joints=[j for j in man["joints"] if j["name"] in ("R_knee", "R_ankle_pitch")],
        own_rows=own, neighbours=dict(file=str(NEIGHBOURS.relative_to(LC.ROOT)), crop_mm=CROP_MM, rows=rows),
        cover_sites=sites, front_lips=fronts))


def install(level: str):
    import trimesh
    import interfaces as I
    import knee_shin_screws as KS
    from checks import bodylib as F
    e = LC.load(SKELETON)
    ifc = LC.iface(e["iface"])
    I.instances = lambda body, man: ifc

    def own(row):
        def load():
            m = F.load_mesh(row["mesh"])
            if row.get("placement_offset_mm"):
                m.apply_translation(row["placement_offset_mm"])
            return m
        return load

    meshes = {n: own(r) for n, r in e["own_rows"].items()}
    if level != "draft":
        with np.load(LC.ROOT / e["neighbours"]["file"]) as nb:
            for row in e["neighbours"]["rows"]:
                n = row["name"]
                if n not in meshes:
                    vertices, faces = nb[f"{n}|v"], nb[f"{n}|f"]
                    meshes[n] = lambda v=vertices, f=faces: trimesh.Trimesh(
                        np.asarray(v, float), np.asarray(f, np.int64), process=True)
    F.Body = lambda man: LC.SkeletonBody(dict(joints=e["joints"]), meshes)
    stand_in = dict(parts=list(e["own_rows"].values()) + e["neighbours"]["rows"], joints=e["joints"])
    KS.SHELL_PASS = LC.no_manifest(KS.SHELL_PASS, payload=json.dumps(stand_in))
    if level == "draft":
        KS.round_free_edges = lambda P, man, body, sleeves, hardware: (P, {})
    return KS


def _pilots(KS, part, sleeves_shape):
    """thigh_shell.py frame_pilots on the edited frame (R built, L mirrored), with the skeleton's cover sites and front lips."""
    import _leg_shell as SH
    from build123d import export_step, import_step, Compound, Solid
    sk = LC.load(SKELETON)
    tmp = LC.ROOT / ".cache/tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp) as d:
        out = Path(d)
        TS = SH.install(out, skeleton=False)
        rows = []
        for s, f in (("R", lambda x: x), ("L", KS.C.mirror_x)):
            p = out / f"src_{s}.step"
            export_step(Compound(children=[Solid(f(part))]), str(p))
            rows.append(dict(name=f"{s}_{KS.PART}", native_step=str(p.relative_to(LC.ROOT)), native_step_offset_mm=[0.0, 0.0, 0.0]))
        TS.frame_pilots(dict(parts=rows), json.loads(json.dumps(sk["cover_sites"])), json.loads(json.dumps(sk["front_lips"])))
        out_parts = {}
        for s, f in (("R", lambda x: x), ("L", KS.C.mirror_x)):
            n = f"{s}_{KS.PART}"
            out_parts[n] = import_step(str(out / f"{n}.step")).solids()
            out_parts[f"{s}_{KS.SLEEVES}"] = Compound(f(sleeves_shape)).solids()
        return out_parts


def build(stage: str, level: str) -> dict:
    KS = install(level)
    r = KS.build_right()
    return _pilots(KS, r["part"], r["sleeves"])
