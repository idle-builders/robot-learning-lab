"""Ankle-roll (foot-roll) servo: the Waveshare ST3215 12 V bought for it, its own vendor STEP members (owner 2026-12-09:
the ankle roll keeps the light tier; M-6xcapp: defined from Waveshare's official ST3215 STEP, standard-parts.json ST3215).

The body carried the servo as the 2026-10-21 foot-roll-v13-r1 / common-C047 STEPs (case, main horn, rear idler). They are
replaced here, as the hip roll was by the STS3250 (build_upper_hip_connectors.py swap_roll_servos), by the members of the
vendor STEP: case (solids 0-4: exterior and internals), horn (6), output shaft (5: the stub outside the case solids and the
placed horn, 58 mm3; it turns with the horn) and idler (7). The vendor's case solids are solid blocks with no bore for the
shaft (shaft x case solids 0 / 1: 618 / 367 mm3 in the STEP itself), so the whole shaft beside the case read as a 765 mm3
standing overlap between two links. Each is placed with the transform registered on the old shell-pass rows (robot/body/fastening/
interfaces.py): the case's on the body grid (rotation rounded, translation to 0.01 mm), horn and idler on the case transform
turned about the output axis to where their registered holes are (labels kept), the shaft on the case's. The left servo
is the same part, not a mirror: the x-mirrored placement composed with the STEP's own z mirror (the case is symmetric about
its z = 0 plane), so its holes swap .1 <-> .2, .3 <-> .4 (connector_screws.json holes_L).

  build     placed members as STEP + STL (OUT/parts) and OUT/records.json: one manifest row per member, the transforms, the
            registration of the old rows, and the mating faces of old and new members at every defined hole
  swap_parts  compose entry `foot-roll-servos` (foot_roll_servo.bom.yaml): the old rows replaced by the member rows

  recreate:  .venv/bin/python -B robot/body/leg/foot_roll_servo.py build
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "robot/body/bom"))
import bom_config as BOM_CONFIG  # noqa: E402
CFG = BOM_CONFIG.section("foot-roll-servo")   # configured values: robot/body/leg/foot_roll_servo.bom.yaml config:

OUT = ROOT / "artifacts/robot/body/leg/foot-roll-servo"
SHELL_PASS = ROOT / "artifacts/robot/body/ape-proportions/shell-pass/assembly-parts.json"
KEY = CFG["STANDARD_PART"]                 # standard-parts.json motors key (step, members, holes)
OLD = CFG["OLD_ROWS"]                      # {member: old row base name} the members replace (construction: they are registered)
MEMBERS = ("case", "horn", "shaft", "idler")
MOTOR = CFG["MOTOR"]
_T = {}


def name(side: str, member: str) -> str:
    return f"{side}_{CFG['NAME']}_{member}"


def defs() -> dict:
    return json.loads((ROOT / "robot/actuators/interfaces/standard-parts.json").read_text())["motors"][KEY]


def rel(p: Path) -> str:
    return str(Path(p).resolve().relative_to(ROOT))


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def axis_rot(o, a, deg: float) -> np.ndarray:
    """4x4 rotation by deg about the line through o along a."""
    a = np.asarray(a, float) / np.linalg.norm(a); t = math.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    R = np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = np.asarray(o, float) - R @ np.asarray(o, float)
    return M


def registration() -> list:
    """interfaces.instances rows of the old right and left rows in the shell-pass manifest (transform, fit rms, holes)."""
    for d in (ROOT / "robot/body/fastening", ROOT / "robot/body"):
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
    import interfaces as I
    from checks import bodylib as BL
    man = json.loads(SHELL_PASS.read_text())
    need = {f"{s}_{b}" for s in "RL" for b in OLD.values()}
    sub = dict(man, parts=[p for p in man["parts"] if p["name"] in need or p.get("motor")])
    return [r for r in I.instances(BL.Body(sub), sub)["instances"] if r["part"] in need]


def transforms() -> dict:
    """{(side, member): 4x4} STEP frame -> body frame at standing of each ST3215 member (side "R" / "L")."""
    if _T:
        return _T
    rows = registration()
    reg = {}
    for r in rows:
        if r["part"].startswith("R_"):
            T = np.array(r["transform"], float); U, _, Vt = np.linalg.svd(T[:3, :3]); T[:3, :3] = U @ Vt
            reg[next(m for m, b in OLD.items() if "R_" + b == r["part"])] = T
    Tc = reg["case"].copy()            # the case on the body grid (the registration carries a few um / 0.01 deg of fit noise)
    if np.abs(Tc[:3, :3] - np.round(Tc[:3, :3])).max() < 1e-3:
        Tc[:3, :3] = np.round(Tc[:3, :3])
    Tc[:3, 3] = np.round(Tc[:3, 3], 2)
    d = defs()
    o_c, a_c = (np.array(v, float) for v in d["output_axis"])
    out = {("R", "case"): Tc, ("R", "shaft"): Tc}
    for mem in ("horn", "idler"):
        hs = [np.array(h["opening_mm"], float) for h in d["mount_holes"] if h["member"] == mem and not h.get("centre")]
        want = [reg[mem][:3, :3] @ h + reg[mem][:3, 3] for h in hs]
        best = None
        for th in np.arange(0.0, 360.0, 0.05):      # the member on the case transform, turned about the output axis until each
            Tm = Tc @ axis_rot(o_c, a_c, th)         # hole is where the registered member has the same hole (labels kept)
            e = sum(float(np.linalg.norm(Tm[:3, :3] @ h + Tm[:3, 3] - w)) for h, w in zip(hs, want))
            if best is None or e < best[0] - 1e-9:
                best = (e, Tm, th)
        q = round(best[2] / 90.0) * 90.0              # a quarter turn of the case when it is one within the fit noise
        out[("R", mem)] = Tc @ axis_rot(o_c, a_c, q) if abs(best[2] - q) < 0.5 else best[1]
    Mx, Mz = np.diag([-1.0, 1.0, 1.0, 1.0]), np.diag([1.0, 1.0, -1.0, 1.0])
    for m in MEMBERS:
        out[("L", m)] = Mx @ out[("R", m)] @ Mz
    _T.update(out)
    _T["_registration"] = rows
    return _T


def _placed(sol, T):
    from build123d import Solid
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Trsf
    tr = gp_Trsf()
    tr.SetValues(*[float(T[i, j]) for i in range(3) for j in range(4)])
    return Solid(BRepBuilderAPI_Transform(sol.wrapped, tr, True).Shape())


def solids(side: str = "R") -> dict:
    """{member: [solids]} of the placed ST3215 (transforms()); the shaft less the placed horn and case, so they only touch."""
    from build123d import import_step
    d = defs()
    sol = import_step(str(ROOT / d["step"])).solids()
    T = transforms()
    idx = {"horn": d["members"]["horn"], "idler": d["members"]["idler"], "shaft": d["members"]["shaft"][:1]}
    idx["case"] = [i for i in range(len(sol)) if not any(i in v for v in d["members"].values())]
    out = {m: [_placed(sol[i], T[(side, m)]) for i in idx[m]] for m in MEMBERS}
    cut = out["shaft"][0].cut(*out["horn"], *out["case"])
    out["shaft"] = [max(cut.solids(), key=lambda s: s.volume)]
    out["_solid_index"] = idx
    return out


def _face(mesh, o, a, ring):
    """Distance along the hole axis a of the member's face around a hole opening o: median first hit of axial rays on a ring."""
    a = np.asarray(a, float); o = np.asarray(o, float)
    u = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 0.0, 1.0]); u /= np.linalg.norm(u); v = np.cross(a, u)
    hits = []
    for t in np.linspace(0, 2 * np.pi, 12, endpoint=False):
        p0 = o + ring * (np.cos(t) * u + np.sin(t) * v) + a * 10.0
        loc, _, _ = mesh.ray.intersects_location([p0], [-a])
        if len(loc):
            hits.append(float(max(loc @ a)))
    return round(float(np.median(hits)), 4) if hits else None


def faces(new_meshes: dict, old_meshes: dict, side: str) -> list:
    """Per defined hole of the case / horn / idler: the face (body frame, along the hole axis) of the old and the new member."""
    T = transforms()
    out = []
    for h in defs()["mount_holes"]:
        if h.get("centre"):
            continue
        m = h["member"]; Tm = T[(side, m)]
        o = Tm[:3, :3] @ np.array(h["opening_mm"], float) + Tm[:3, 3]; a = Tm[:3, :3] @ np.array(h["axis_out"], float)
        ring = 2.2 if m == "case" else 2.0
        fo, fn = _face(old_meshes[m], o, a, ring), _face(new_meshes[m], o, a, ring)
        out.append(dict(hole=h["hole_id"], member=m, opening_mm=np.round(o, 3).tolist(), axis_out=np.round(a, 3).tolist(),
                        face_old=fo, face_new=fn, moved_mm=None if fo is None or fn is None else round(fn - fo, 4),
                        modelled_depth_mm=h["modelled_depth_mm"]))
    return out


def build():
    import trimesh
    from build123d import Compound, export_step, export_stl
    for d in (ROOT / "robot/body",):
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
    from checks import bodylib as BL
    parts_dir = OUT / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    man = json.loads(SHELL_PASS.read_text())
    body = BL.Body(man)
    T = transforms()
    rows, face_rows = [], {}
    for side in ("R", "L"):
        sv = solids(side)
        new_m, old_m = {}, {}
        for m in MEMBERS:
            n = name(side, m)
            step_p, stl_p = parts_dir / f"{n}.step", parts_dir / f"{n}.stl"
            comp = Compound(children=sv[m])
            export_step(comp, step_p)
            export_stl(comp, stl_p, tolerance=0.02, angular_tolerance=0.1)
            new_m[m] = trimesh.load(stl_p)
            bb = comp.bounding_box()
            rows.append(dict(name=n, side=side, member=m, native_step=rel(step_p), native_step_sha256=sha(step_p), mesh=rel(stl_p),
                             mesh_sha256=sha(stl_p), solids=len(sv[m]), step_solids=list(sv["_solid_index"][m]),
                             volume_mm3=round(float(sum(x.volume for x in sv[m])), 2),
                             bounds_mm=[[round(bb.min.X, 3), round(bb.min.Y, 3), round(bb.min.Z, 3)],
                                        [round(bb.max.X, 3), round(bb.max.Y, 3), round(bb.max.Z, 3)]],
                             transform=np.round(T[(side, m)], 6).tolist()))
        for m, b in OLD.items():
            old_m[m] = body.mesh(f"{side}_{b}")
        face_rows[side] = faces(new_m, old_m, side)
        for f in face_rows[side]:
            print(side, f["hole"], "face old", f["face_old"], "new", f["face_new"], "moved", f["moved_mm"], flush=True)
    old_rows = {p["name"]: p for p in man["parts"] if p["name"][2:] in OLD.values()}
    rec = dict(standard_part=KEY, step=defs()["step"], step_sha256=defs()["step_sha256"], servos=rows, faces=face_rows,
               old_rows={n: dict(native_step=p.get("native_step"), bounds_mm=p.get("bounds_mm"), volume_mm3=p.get("volume_mm3"))
                         for n, p in old_rows.items()},
               registration=[{k: r[k] for k in ("part", "member", "fit_rms_mm", "fit_max_mm", "mirrored", "modelled_with", "transform")}
                             for r in T["_registration"]],
               source_code=dict(path=rel(Path(__file__)), sha256=sha(Path(__file__))))
    (OUT / "records.json").write_text(json.dumps(rec, indent=1) + "\n")
    print("wrote", rel(OUT / "records.json"), len(rows), "member rows", flush=True)


def snap_iface(iface: dict, tol_mm: float = 0.05) -> dict:
    """The defined holes of the ST3215 member rows in an interfaces.instances result moved onto the openings and axes this
    builder placed them at (records.json transforms), each to its nearest one within tol_mm, labels kept. Registering a
    vendor STEP member on itself carries a few um of fit noise (horn face y 18.0004); bores cut there beside the input
    part's exact bores left 0.01 mm2 crescent faces that no tessellation closes (ankle coupler, 2026-12-09)."""
    f = OUT / "records.json"
    if not f.exists():
        return iface
    exact = {}
    for r in json.loads(f.read_text())["servos"]:
        T = np.array(r["transform"], float)
        exact[r["name"]] = [(T[:3, :3] @ np.array(h["opening_mm"], float) + T[:3, 3], T[:3, :3] @ np.array(h["axis_out"], float))
                            for h in defs()["mount_holes"] if h["member"] == r["member"]]
    for h in iface["holes"]:
        cand = exact.get(h["part"])
        if not cand:
            continue
        o, a = min(cand, key=lambda c: float(np.linalg.norm(c[0] - np.asarray(h["opening"], float))))
        if float(np.linalg.norm(o - np.asarray(h["opening"], float))) <= tol_mm:
            h["opening"], h["axis_out"] = o, a / np.linalg.norm(a)
    return iface


def swap_parts(parts: list) -> list:
    """compose entry `foot-roll-servos` (foot_roll_servo.bom.yaml): the old foot-roll rows replaced by the ST3215 STEP members
    `build` placed. Each new row copies its old row (the shaft its horn's) for the display and identity fields; the case keeps
    the servo's catalogue mass and motor, the members turning with the horn carry none."""
    f = OUT / "records.json"
    if not f.exists():          # derived output not built here: keep the manifest buildable, say so loudly
        print(f"WARNING foot-roll-servos: {rel(f)} missing, the old C047 foot-roll rows stay; run "
              "`.venv/bin/python -B robot/body/leg/foot_roll_servo.py build` first")
        return parts
    servos = json.loads(f.read_text())["servos"]
    by = {p["name"]: p for p in parts}
    old = {f"{s}_{b}" for s in "RL" for b in OLD.values()}
    out = [p for p in parts if p["name"] not in old]
    for r in servos:
        src = by.get(f"{r['side']}_{OLD.get(r['member'], OLD['horn'])}")
        if src is None:
            print(f"WARNING foot-roll-servos: no old row for {r['name']}, not added")
            continue
        q = copy.deepcopy(src)
        for k in ("native_solid_count", "native_validity", "volume_mm3", "native_step_offset_mm", "placement_offset_mm", "source",
                  "mesh_native_bound_max_difference_mm", "mirrored_from", "native_step_unmodified"):
            q.pop(k, None)
        if r["member"] == "case":
            q["motor"] = MOTOR
        else:
            q.pop("motor", None); q.pop("mass_kg", None); q.pop("mass_basis", None)
        q.update(name=r["name"], physical_part_id=r["name"], bom_group=f"{r['side']}_{CFG['NAME']}",
                 native_step=r["native_step"], native_step_sha256=r["native_step_sha256"], mesh=r["mesh"], mesh_sha256=r["mesh_sha256"],
                 mesh_units="mm", bounds_mm=r["bounds_mm"], volume_mm3=r["volume_mm3"], native_solid_count=r["solids"],
                 material=f"Waveshare ST3215 STEP member {r['member']}",
                 foot_roll_servo=(f"Waveshare ST3215 STEP member {r['member']} (solids {r['step_solids']}) placed by "
                                  "foot_roll_servo.py transforms (registered on the old C047 shell-pass rows)"))
        if r["member"] == "shaft":
            q["role"] = "servo_output_shaft"
        out.append(q)
    return out


if __name__ == "__main__":
    if sys.argv[1:] != ["build"]:
        sys.exit("usage: foot_roll_servo.py build")
    build()
