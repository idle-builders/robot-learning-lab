"""Torso components on the skeleton (docs/research/build-and-landing.md "A different paradigm"; recipe: README.md here).

The torso builders (robot/body/torso: spine_chassis.py, torso_carriers.py, torso_screws.py, pelvis_cradle.py) read the
rest of the body in three places: the pelvis core's post sites (artifacts/.../hip-section/core/mounts.json, made by the hip
section's pelvis-core generator), the neck anchor pad (robot/body/neck-head/neck_anchor.json and the insert thread in
head_carrier_posts.json) and, for the chassis as the body has it, the neck's pocket cut (neck_core.py cuts the neck's servo
cases and mounts out of the chassis STEP that torso_screws.py writes, owner M-hnkamg). `extract` writes the first two and
the pocket's cutters (boxes and cylinders) into the torso skeleton (robot/body/skeleton/torso.json); `install` gives the
builders the skeleton's values in place of those files.

Components, each a part of today's builders run with their file saves kept in memory (motor_refit.save captured):
  torso.chassis        spine chassis (spine_chassis.build via torso_screws.build) with the neck pocket cut
                       (design_kit.chassis_pocket on the skeleton's cutters), and its sleeve / insert set
  torso.front-carrier  stage 3 front power carrier and its sleeves (torso_carriers.front_carrier)
  torso.rear-carrier   stage 4 rear IMU / ADC carrier and its sleeves (torso_carriers.rear_carrier)
  torso.cradle         stage 2 pelvis battery cradle and its sleeves (pelvis_cradle.build)
  torso.hardware       torso_screws' screws, washers, spacers and the boards' heat-set inserts (from the hardware sites alone)
The bought parts torso_screws moves 1.5 mm back with the dorsal cells (4 cells, 4 fins, 4 insulators, IMU and ADC boards:
moved_parts) are placements of bought parts, not made parts: they stay in the body manifest.
Levels: draft (3D fillets and edge rounds skipped, the pocket's cut edges left sharp) and final (the builders unchanged)."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for p in ("robot/body/torso", "robot/body", "robot/body/bom", "robot/body/fastening", "robot/body/standard-hardware",
          "robot/body/components"):
    if str(ROOT / p) not in sys.path:
        sys.path.insert(0, str(ROOT / p))

import _skel as S  # noqa: E402

SOURCES = ["robot/body/torso"]
SKELETON = ROOT / "robot/body/skeleton/torso.json"
COMPONENTS = {
    "torso.chassis": "chassis",
    "torso.front-carrier": "front",
    "torso.rear-carrier": "rear",
    "torso.cradle": "cradle",
    "torso.hardware": "hardware",
}
CORE_MOUNTS = "artifacts/robot/body/hip-shell/hip-section/core/mounts.json"
NECK_ANCHOR = "robot/body/neck-head/neck_anchor.json"
HEAD_POSTS = "robot/body/neck-head/head_carrier_posts.json"


def skeleton_of(component: str) -> Path:
    return SKELETON


# ------------------------------------------------------------------------------------------------------------- extract
def _pocket_cutters():
    """The neck's pocket cutters as neck_core.build_parts makes them (neck_core_parts.chassis_cutters on the neck's servo cases
    and its two mounts), recorded as design-kit primitives: {box: [lo, hi], minus: [[lo, hi]]} or {cyl: [p0, p1, r]}."""
    import neck as N
    NC, NP = N.install("draft")                       # the mounts' envelopes and screws do not depend on their rounds
    K = NP.K
    geo = NC.geometry(NC.servo_meshes())
    mounts = [NP.yaw_mount(geo), NP.pitch_mount(geo)]
    spec = {}
    box0, cyl0, bool0, big0 = K.box, K.cyl, K.boolean, K.largest

    def box(x0, x1, y0, y1, z0, z1):
        s = box0(x0, x1, y0, y1, z0, z1)
        spec[id(s)] = dict(box=[[min(x0, x1), min(y0, y1), min(z0, z1)], [max(x0, x1), max(y0, y1), max(z0, z1)]])
        return s

    def cyl(p0, p1, r):
        s = cyl0(p0, p1, r)
        spec[id(s)] = dict(cyl=[[float(v) for v in p0], [float(v) for v in p1], float(r)])
        return s

    def boolean(op, a, bs):
        s = bool0(op, a, bs)
        if op == "cut" and id(a) in spec and "box" in spec[id(a)]:
            spec[id(s)] = dict(spec[id(a)], minus=[spec[id(b)]["box"] for b in bs])
        return s

    def largest(s):
        out = big0(s)
        if id(s) in spec:
            spec[id(out)] = spec[id(s)]
        return out
    with S.swapped(K, box=box, cyl=cyl, boolean=boolean, largest=largest):
        cutters = NP.chassis_cutters(geo, mounts)
    missing = [i for i, c in enumerate(cutters) if id(c) not in spec]
    if missing:
        raise RuntimeError(f"neck pocket cutters {missing}: not built from boxes and cylinders")
    return [spec[id(c)] for c in cutters]


def extract() -> dict:
    """The torso's skeleton, from today's files (the core's mount sites, the neck anchor) and the neck's pocket cutters."""
    import bom_config
    import common as C
    anchor = json.loads((ROOT / NECK_ANCHOR).read_text())
    threads = json.loads((ROOT / HEAD_POSTS).read_text())["threads"]
    sk = dict(schema="ape0-skeleton/0", section="torso",
              note="Frame: body frame (+x R side, -y face, +z up), mm. Extracted from today's body by robot/body/components/torso.py "
                   "extract; the torso components read only this of the rest of the body.",
              source_manifest=bom_config.body_manifest(),
              sources={"core_mounts": CORE_MOUNTS, "neck_anchor": NECK_ANCHOR, "head_carrier_threads": HEAD_POSTS,
                       "rear_board_holes": C.SOURCE_MANIFEST.relative_to(ROOT).as_posix(),
                       "neck_pocket": "robot/body/neck-head/neck_core_parts.py chassis_cutters on neck_core.py geometry"},
              core_mounts=json.loads((ROOT / CORE_MOUNTS).read_text()),
              neck_anchor=anchor,
              head_carrier_threads={anchor["insert"]["thread"]: threads[anchor["insert"]["thread"]]},
              neck_pocket=_pocket_cutters(),
              rear_board_holes={name: C._board_hole_faces(name) for name in C.STAGE4_BOARDS})
    SKELETON.parent.mkdir(parents=True, exist_ok=True)
    SKELETON.write_text(json.dumps(sk, indent=1) + "\n")
    return sk


# ------------------------------------------------------------------------------------------------------------- install
def install(level: str, cradle: bool = False):
    """Point the torso builders at the skeleton (draft: rounds stubbed); returns the builder modules."""
    sk = json.loads(SKELETON.read_text())
    saved: dict = {}
    S.install_module("motor_refit", S.capture_saves(saved))      # the builders' file saves, kept in memory
    from design_kit import connector as K
    import spine_chassis as SC
    import torso_carriers as TC
    SC.ROOT = S.Root(str(SC.ROOT), mapped={NECK_ANCHOR: sk["neck_anchor"]})
    SC.CORE_MOUNTS_FILE = S.Virtual(str(ROOT / CORE_MOUNTS), value=sk["core_mounts"])
    mods = dict(SC=SC, TC=TC, K=K, saved=saved, sk=sk)
    out = Path(tempfile.mkdtemp(prefix="torso-component-"))      # the builders' records.json; removed when the process ends
    import atexit
    import shutil
    atexit.register(shutil.rmtree, out, True)
    if cradle:
        import pelvis_cradle as PC
        PC.OUT = out
        mods["PC"] = PC
    else:
        import common as C
        import torso_screws as TS
        C.SOURCE_MANIFEST = S.NoManifest(str(C.SOURCE_MANIFEST))
        C._board_hole_faces = lambda part: sk["rear_board_holes"][part]
        TS.ROOT = S.Root(str(TS.ROOT), mapped={HEAD_POSTS: {"threads": sk["head_carrier_threads"]}})
        TS.NECK_ANCHOR = S.Virtual(str(ROOT / NECK_ANCHOR), value=sk["neck_anchor"])
        TS.OUT = out
        TS.moved_parts = lambda dy: {}                # bought parts moved with the dorsal cells: not a component's
        mods["TS"] = TS
    if level == "draft":
        for k, v in _draft(mods).items():
            mod, attr = k
            setattr(mod, attr, v)
    return mods


def _draft(m):
    """The 3D rounds of the torso builders, as no-ops (2D rounds stay)."""
    same = lambda s, *a, **k: s                          # noqa: E731
    return {(m["K"], "fillet_edges"): lambda sh, items: sh, (m["SC"], "_round_bottom"): lambda b: (b, None),
            (m["TC"], "_round_mouths"): same, (m["TC"], "_round_spot_rims"): same}


def _sites_only(m, fn):
    """fn (a carrier builder) run with its rounds stubbed: the hardware sites it returns do not depend on them."""
    def run(*a, **k):
        with S.swapped(m["K"], fillet_edges=lambda sh, items: sh), S.swapped(m["TC"], _round_mouths=lambda s, *x, **y: s,
                                                                               _round_spot_rims=lambda s, *x, **y: s):
            return fn(*a, **k)
    return run


def _chassis_sites_only(m):
    """spine_chassis.build's sites without the chassis (its last lines), for the components that need only the sites."""
    SC = m["SC"]

    def build(stage4_sites, cfg=None, log=print):
        from build123d import Box
        sites = SC.hardware_r()
        sites += [SC.mirror_site(q) for q in sites] + SC.back_joint_sites(stage4_sites) + SC.front_joint_sites()
        return dict(solid=Box(1, 1, 1), sites=sites, posts=[], post_sleeves=[], keep=[], refused=[])
    return build


def _pocket(m, chassis_solids, level):
    """The neck's pocket cut out of the chassis (neck_core.build_parts' step, on the skeleton's cutters)."""
    from design_kit.chassis_pocket import cut_chassis
    from build123d import export_step
    K = m["K"]
    cutters = []
    for c in m["sk"]["neck_pocket"]:
        if "cyl" in c:
            p0, p1, r = c["cyl"]
            cutters.append(K.cyl(tuple(p0), tuple(p1), r))
            continue
        (x0, y0, z0), (x1, y1, z1) = c["box"]
        b = K.box(x0, x1, y0, y1, z0, z1)
        if c.get("minus"):
            b = K.largest(K.boolean("cut", b, [K.box(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]) for lo, hi in c["minus"]]))
        cutters.append(b)
    with tempfile.TemporaryDirectory() as d:          # as today: the pocket is cut on the chassis read back from its STEP
        p = Path(d) / "chassis.step"
        export_step(chassis_solids[0], str(p))
        _ch0, ch = cut_chassis(p, cutters, round_cut=level == "final")
    return [ch]


def build(component: str, level: str) -> dict:
    """{part name: [solids]} for the component."""
    stage = COMPONENTS[component]
    m = install(level, cradle=stage == "cradle")
    saved = m["saved"]
    if stage == "cradle":
        PC = m["PC"]
        PC.build()
        return {PC.NAME: saved[PC.NAME], PC.SLEEVES: saved[PC.SLEEVES]}
    TS, TC, SC = m["TS"], m["TC"], m["SC"]
    if stage != "chassis":
        SC.build = _chassis_sites_only(m)
    if stage != "front":
        TC.front_carrier = _sites_only(m, TC.front_carrier)
    if stage != "rear":
        TC.rear_carrier = _sites_only(m, TC.rear_carrier)
    TS.build()
    own = {"chassis": [TS.PART1, TS.STAGE1_SLEEVES], "front": [TS.PART, TS.SLEEVES], "rear": [TS.PART4, TS.SLEEVES4]}
    if stage == "hardware":
        skip = {n for v in own.values() for n in v}
        return {n: s for n, s in saved.items() if n not in skip}
    out = {n: saved[n] for n in own[stage]}
    if stage == "chassis":
        out[TS.PART1] = _pocket(m, out[TS.PART1], level)
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["extract"]:
        extract()
    else:
        sys.exit("usage: torso.py extract")
