"""Neck and head components on the skeleton (docs/research/build-and-landing.md "A different paradigm"; recipe: README.md here).

The neck core (robot/body/neck-head/neck_core.py, neck_core_parts.py) reads nothing of the rest of the body: its servos are
the supplier ST3215 STEP placed by its own constants, its parts are built from them. Only its pocket in the spine chassis
touches the torso, and that cut is the torso chassis component's (torso.py, cutters in the torso skeleton). The head carrier
(head_unit.py build_carrier, common.stage_interface_specs) measures the supplier boards, spacers and nuts it carries on the
shell-pass manifest (head_holes.py, defined_holes.py); `extract_head` records those measurements (each function's result for
the arguments it is called with) into robot/body/skeleton/neck-head.json and `install` replays them, so the manifest is never
read. held_parts.py reads the shell-pass manifest's rows of the fan stack and compute posts (their supplier meshes are
archived inputs); `extract_held` copies those rows into robot/body/skeleton/neck-held.json.

Components:
  neck.servos          neck yaw and pitch ST3215: case, horn, idler (supplier STEP members placed)
  neck.post            neck_post, its sleeves and horn screws
  neck.lifter          neck_lifter, its clip, the 61803 bearing envelope
  neck.collar          neck_collar_lift (sleeves, captive nuts), neck_collar_cap (sleeves, screws)
  neck.arms            the pitch servo's horn and idler arms, their sleeves and screws
  neck.head-link       push link, head U (sleeves) and the five dowel pins
  neck.mounts          the yaw and pitch servo mounts, their sleeves, washers and screws
  neck.head-carrier    the head carrier, its heat-set inserts and the two seat screws (head_unit.py)
  neck.heatsink-guard  the heatsink guard and its sleeve (head_unit.py)
  neck.head-skin       the head skin's front and back halves, their sleeves / inserts and screws (head_unit.py on the skin
                       head_skin_profile.py makes from its parameters; mesh parts)
  neck.held-parts      the fan bridge plate, the fan lead guide, the compute posts' set tubes, washers and the moved nuts
                       and screws of held_parts.py (robot/body/assembly)
The neck collar generator (robot/body/assembly/neck_collar.py) is gone: neck_core.py dropped head_neck_collar (T-v7bxz9).
Levels: draft (3D fillets skipped: OCC fillet calls return the part unrounded) and final (the builders unchanged)."""
from __future__ import annotations

import json
import math
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for p in ("robot/body", "robot/body/bom", "robot/body/fastening", "robot/body/standard-hardware", "robot/body/components"):
    if str(ROOT / p) not in sys.path:
        sys.path.insert(0, str(ROOT / p))

import _skel as S  # noqa: E402

SOURCES = ["robot/body/neck-head", "robot/body/assembly/held_parts.py", "robot/body/assembly/held_parts.bom.yaml"]
SKELETON = ROOT / "robot/body/skeleton/neck.json"
HEAD_SKELETON = SKELETON.with_name("neck-head.json")
HELD_SKELETON = SKELETON.with_name("neck-held.json")
NECK_HEAD = ROOT / "robot/body/neck-head"
COMPONENTS = {
    "neck.servos": "servos",
    "neck.post": "post",
    "neck.lifter": "lifter",
    "neck.collar": "collar",
    "neck.arms": "arms",
    "neck.head-link": "head-link",
    "neck.mounts": "mounts",
    "neck.head-carrier": "carrier",
    "neck.heatsink-guard": "guard",
    "neck.head-skin": "skin",
    "neck.held-parts": "held",
}
CORE = {"post": ("post",), "lifter": ("lifter", "lifter_clip", "bearing"), "collar": ("collar", "collar_cap"),
        "arms": ("arm:horn", "arm:idler"), "head-link": ("push_link", "head_u"), "mounts": ("yaw_mount", "pitch_mount")}
HH_FUNCS = ("posts", "plate_faces", "sites", "threaded_posts", "sleeve_lens", "pin_site", "sleeve_starts", "boss_ends",
            "column_profile", "compute_posts", "screw_plans")
DH_FUNCS = ("seat_sites",)


def skeleton_of(component: str) -> Path:
    stage = COMPONENTS[component]
    return HEAD_SKELETON if stage == "carrier" else HELD_SKELETON if stage == "held" else SKELETON


def _manifest() -> str:
    import bom_config
    return bom_config.body_manifest()


# ------------------------------------------------------------------------------------------------------------- the kit
def _extrude_xy_to_x(f_yz, x0: float, x1: float, sx: float = 1.0):
    """robot/body/leg/common.py extrude_xy_to_x (the one helper the neck core takes from it that design_kit/shape_helpers.py
    has no copy of; the same body)."""
    from build123d import Axis, Solid, Vector
    xa, xb = min(sx * float(x0), sx * float(x1)), max(sx * float(x0), sx * float(x1))
    s = Solid.extrude(f_yz, Vector(0, 0, xb - xa))
    return Solid(s.rotate(Axis.Y, 90).rotate(Axis.X, 90).translate((xa, 0.0, 0.0)).wrapped)


def _kit_helpers():
    """The design kit's 2D / extrusion helpers without the leg's configuration (as arm.py: design_kit/shape_helpers.py)."""
    from design_kit import shape_helpers as SH
    return types.SimpleNamespace(fillet_2d_face=SH.fillet_2d_face, bevel_3d_edges=SH.bevel_3d_edges, extrude_xy_to_y=SH.extrude_xy_to_y,
                                 extrude_xy_to_z=SH.extrude_xy_to_z, extrude_xy_to_x=_extrude_xy_to_x,
                                 _face_outward_normal_at=SH._face_outward_normal_at)


def _no_checks_core():
    """neck_core.py imports checks.core for its measure path (step_mesh), which pulls in the leg's and the hip's modules; the
    build path never calls it."""
    import checks
    m = types.ModuleType("checks.core")

    def step_mesh(*a, **k):
        raise RuntimeError("checks.core.step_mesh is not part of a component build")
    m.step_mesh = step_mesh
    m.DATA = ROOT / "robot/body/checks/data"           # checks.core's table folder and timing ledger, which the walls check's
    m.T = {}                                           # sampling (head_unit.face_walls) imports through checks.process

    def tick(name, t0):
        import time
        m.T[name] = round(m.T.get(name, 0.0) + time.time() - t0, 2)
    m.tick = tick
    sys.modules["checks.core"] = m
    checks.core = m


def _draft(K, NP=None):
    """3D rounds as no-ops: the design kit's one OCC fillet call, neck_core_parts' variable chain round, its round-everything
    pass (round_all: fillets tried at four radii in forked children, then chamfers) and its chamfers."""
    K.fillet_edges = lambda sh, items: sh
    if NP is not None:
        NP._chain_fillet = lambda sol, *a, **k: sol
        NP.round_all = lambda sol, *a, **k: (sol, [])
        NP._chamfer_edges = lambda sh, items: sh


# ------------------------------------------------------------------------------------------------------------- install
def install(level: str):
    """The neck core's builders (neck_core, neck_core_parts) on their own: no body read, the kit without the leg's settings.
    Returns (neck_core, neck_core_parts)."""
    json.loads(SKELETON.read_text())                   # the core's skeleton: nothing of the rest of the body
    if str(NECK_HEAD) not in sys.path:
        sys.path.insert(0, str(NECK_HEAD))
    _no_checks_core()
    from design_kit import connector as K
    K._common = _kit_helpers
    import neck_core as NC
    import neck_core_parts as NP
    if level == "draft":
        _draft(K, NP)
    return NC, NP


def _replayer(table, name):
    def fn(*a, **k):
        key = _call_key(name, a, k)
        if key not in table:
            raise KeyError(f"{name}{a}{k}: not in the head skeleton; rerun `neck.py extract-head`")
        row = table[key]
        if "raises" in row:
            raise KeyError(row["raises"])
        return S.decoded(row["value"])
    return fn


def _call_key(name, a, k):
    return name + json.dumps(S.encoded([list(a), dict(sorted(k.items()))]), sort_keys=True)


def install_head(level: str, mode: str = "replay", *, skin: bool = False):
    """The head builders (head_unit, common, head_holes, neck_core_parts): neck-head's common first (head_unit's `common` and the
    design kit's 2D helpers, as today). mode replay: head_holes / defined_holes measurements from the head skeleton (the head
    carrier); forbid: a measurement raises (the guard and the skin take none; they read the neck skeleton); record: the real
    functions (extract_head). In replay and forbid the shell-pass manifest is unreadable. Returns (head_unit, common,
    head_holes, the two defined_holes instances)."""
    if str(NECK_HEAD) in sys.path:
        sys.path.remove(str(NECK_HEAD))
    sys.path.insert(0, str(NECK_HEAD))
    import common as C                                   # neck-head/common.py (the kit's `_common` then finds it, as today)
    assert Path(C.__file__).parent == NECK_HEAD, C.__file__
    _no_checks_core()
    import head_holes as HH
    import defined_holes as DH1
    DH2 = HH.DH
    if mode != "record":
        calls = json.loads((HEAD_SKELETON if mode == "replay" else SKELETON).read_text()).get("calls", {})
        for f in HH_FUNCS:
            setattr(HH, f, _replayer(calls, "head_holes." + f))
        for D in (DH1, DH2):
            for f in DH_FUNCS:
                setattr(D, f, _replayer(calls, "defined_holes." + f))
            D.SHELL_PASS = S.NoManifest(str(D.SHELL_PASS))

            def registered(*a, **k):
                raise RuntimeError("defined_holes.registered: the head components read the head skeleton, not the manifest")
            D.registered = registered
        HH._body = lambda *a, **k: DH2.registered()
    import head_unit as H
    from design_kit import connector as K
    if level == "draft":
        if skin:
            _draft(K)
        else:
            import neck_core_parts as NP
            _draft(K, NP)
    return H, C, HH, (DH1, DH2)


# ------------------------------------------------------------------------------------------------------------- extract
def extract() -> dict:
    """The neck core's skeleton: it reads nothing of the rest of the body (a file of its own, so parts.py sees its input)."""
    sk = dict(schema="ape0-skeleton/0", section="neck", source_manifest=_manifest(),
              note="The neck core (neck_core.py, neck_core_parts.py), the heatsink guard and the head skin read nothing of the rest "
                   "of the body: the servos are the supplier ST3215 STEP placed by the core's constants, the skin is made from "
                   "its parameters (head_skin_profile.py). Their pocket in the spine chassis is the torso chassis component's (robot/body/skeleton/torso.json).")
    SKELETON.parent.mkdir(parents=True, exist_ok=True)
    SKELETON.write_text(json.dumps(sk, indent=1) + "\n")
    return sk


def extract_head() -> dict:
    """Run the head carrier's build path (rounds stubbed: the measurements do not depend on them) with every head_holes /
    defined_holes measurement recorded, call by call; write them to the head skeleton."""
    H, C, HH, DHs = install_head("draft", mode="record")
    calls = {}

    def recorder(mod, name, label):
        real = getattr(mod, name)

        def fn(*a, **k):
            key = _call_key(label, a, k)
            try:
                out = real(*a, **k)
            except KeyError as exc:
                calls[key] = dict(raises=str(exc))
                raise
            calls[key] = dict(value=S.encoded(out))
            return out
        setattr(mod, name, fn)
    for f in HH_FUNCS:
        recorder(HH, f, "head_holes." + f)
    for D in DHs:
        for f in DH_FUNCS:
            recorder(D, f, "defined_holes." + f)
    H.build_carrier()
    C.build_stage_sleeves("stage4_head_sensor_compute_carrier")
    H.seat_plans()
    sk = dict(schema="ape0-skeleton/0", section="neck-head", source_manifest=_manifest(),
              note="The head carrier's measurements of the supplier parts it carries (robot/body/neck-head/head_holes.py on "
                   "defined_holes.SHELL_PASS), one row per call: the function, its arguments and its result (or the KeyError it "
                   "raised: the XM335 neck's defined holes are gone). Written by robot/body/components/neck.py extract-head.",
              measured_on=str(DHs[1].SHELL_PASS.relative_to(ROOT)), calls=dict(sorted(calls.items())))
    HEAD_SKELETON.write_text(json.dumps(sk, indent=1) + "\n")
    return sk


def _held(level):
    sys.path.insert(0, str(ROOT / "robot/body/assembly"))
    saved: dict = {}
    S.install_module("motor_refit", S.capture_saves(saved))
    import held_parts as HP
    return HP, saved


def extract_held() -> dict:
    """The shell-pass manifest rows held_parts.py reads (by name), from one run of its build."""
    HP, _saved = _held("final")
    rows = HP._src()
    used = {}

    class Logged(dict):
        def __getitem__(self, k):
            used[k] = rows[k]
            return rows[k]
    HP._src = lambda: Logged(rows)
    HP.OUT = _scratch()
    try:
        HP.build()
    finally:
        import shutil
        shutil.rmtree(HP.OUT, ignore_errors=True)
    sk = dict(schema="ape0-skeleton/0", section="neck-held", source_manifest=_manifest(),
              note="The shell-pass manifest rows (supplier screws, nuts, washers, spacers and standoffs of the head's fan stack and "
                   "compute posts; their meshes are archived inputs) that robot/body/assembly/held_parts.py reads. Written by "
                   "robot/body/components/neck.py extract-held.",
              read_from=str(HP.SHELL_PASS.relative_to(ROOT)), rows=dict(sorted(used.items())))
    HELD_SKELETON.write_text(json.dumps(sk, indent=1) + "\n")
    return sk


def _scratch() -> Path:
    """A scratch folder for a builder's own file writes, under .cache (not an input; removed by the caller's process end)."""
    d = ROOT / ".cache/work/components-scratch"
    d.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="neck-", dir=d))


# ------------------------------------------------------------------------------------------------------------- build
def _mesh(m):
    import trimesh
    return trimesh.Trimesh(m.vertices.copy(), m.faces.copy(), process=False)


def _core(stage, level):
    NC, NP = install(level)
    import screw_plan as SPL
    from design_kit import connector as K
    sm = NC.servo_meshes()
    geo = NC.geometry(sm)
    out = {}
    if stage == "servos":
        from build123d import import_step
        with tempfile.TemporaryDirectory() as d:
            for nm, T in (("neck_yaw_ST3215", geo["Ty"]), ("neck_pitch_ST3215", geo["Tp"])):
                for mem, (f, _n, _v) in NC.servo_steps(T, nm, Path(d)).items():
                    out[f"{nm}_{mem}"] = list(import_step(str(f)).solids())
        return out
    if stage == "head-link":
        for nm, _link, a, b, _L, _why in NC.pins(geo):
            out[nm] = NC._cyl_mesh(a, b, 1.5)
    for fn in CORE[stage]:
        name, _, arg = fn.partition(":")
        p = getattr(NP, name)(geo, arg) if arg else getattr(NP, name)(geo)
        out[p.name] = [p.solid]
        if p.sleeves:
            out[f"{p.name}_steel_sleeves"] = [K.sleeve(a, b, od / 2, idd / 2) for a, b, od, idd in p.sleeves]
        for nm, c, ax_, af, t, fn_ in p.nuts:            # as neck_core.build_parts: ISO 4032 hex prisms in the part's slots
            import trimesh
            import numpy as np
            m = trimesh.creation.cylinder(radius=af / math.sqrt(3.0), height=t, sections=6)
            zax = np.asarray(ax_, float); xax = np.asarray(fn_, float)
            ang = math.atan2(float(np.cross([1.0, 0, 0], xax) @ zax), float(xax @ [1.0, 0, 0])) if abs(zax[2]) > 0.9 else 0.0
            m.apply_transform(NC.rot((0, 0, 1), math.degrees(ang) - 30.0, (0, 0, 0)))
            m.apply_transform(NC.Tmat(t=c))
            out[nm] = m
        for nm, a_, b_ in p.washers:
            w = NP.WASHER_M3
            out[nm] = NC._ring_mesh(a_, b_, w["outer_dia_mm"] / 2, w["inner_dia_mm"] / 2)
        for pl in p.screws:
            out[pl["name"]] = SPL.screw_mesh(pl)
    return out


def _head(stage, level):
    H, C, HH, _ = install_head(level, "replay" if stage == "carrier" else "forbid", skin=stage == "skin")
    import screw_plan as SPL
    out = {}
    if stage == "carrier":
        sol, _notes = H.build_carrier()
        out[H.CARRIER] = [sol]
        out[f"{H.CARRIER}_steel_sleeves"] = [s["solid"] for s in C.build_stage_sleeves("stage4_head_sensor_compute_carrier")]
        for pl in H.seat_plans():
            out[pl["name"]] = SPL.screw_mesh(pl)
    elif stage == "guard":
        gsol, grows = H.build_guard()
        out[H.GUARD] = [gsol]
        out[f"{H.GUARD}_steel_sleeves"] = H._tubes(grows)
    else:
        front, back, sleeves, inserts, plans, _notes = H.build_skin()
        out[H.FRONT], out[H.BACK] = H.tm(front), H.tm(back)
        out[f"{H.FRONT}_steel_sleeves"], out[f"{H.BACK}_steel_sleeves"] = H._tubes(sleeves), H._tubes(inserts)
        for pl in plans:
            out[pl["name"]] = SPL.screw_mesh(pl)
    return out


def _held_build(level):
    import shutil
    import numpy as np
    import trimesh
    HP, saved = _held(level)
    sk = json.loads(HELD_SKELETON.read_text())
    HP.SHELL_PASS = S.NoManifest(str(HP.SHELL_PASS))
    HP._src = lambda: {k: dict(v) for k, v in sk["rows"].items()}
    HP.OUT = _scratch()
    try:
        HP.build()
        doc = json.loads((HP.OUT / "records.json").read_text())
        rows = dict(doc["records"])
        rows.update({r["name"]: r for r in doc["new_rows"]})
        out = {}
        for name, r in rows.items():
            if name in saved:
                out[name] = saved[name]
                continue
            z = np.load(ROOT / r["mesh"])
            out[name] = trimesh.Trimesh(np.asarray(z["vertices"], float), np.asarray(z["faces"]), process=False)
        return out
    finally:
        shutil.rmtree(HP.OUT, ignore_errors=True)


def build(component: str, level: str) -> dict:
    """{part name: [solids] | trimesh} for the component."""
    stage = COMPONENTS[component]
    if stage in ("carrier", "guard", "skin"):
        return _head(stage, level)
    if stage == "held":
        return _held_build(level)
    return _core(stage, level)


if __name__ == "__main__":
    cmd = sys.argv[1:]
    if cmd == ["extract"]:
        extract()
    elif cmd == ["extract-head"]:
        extract_head()
    elif cmd == ["extract-held"]:
        extract_held()
    else:
        sys.exit("usage: neck.py extract|extract-head|extract-held")
