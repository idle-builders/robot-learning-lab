"""Arm components on the skeleton (pilot, docs/research/build-and-landing.md "A different paradigm").

The shoulder clevis builder (robot/body/arm/shoulder_clevis.py, stage4_y.py) reads the body in three places: the
registered roll-case transform and holes (registered), the servo transforms (servo_transforms) and the cover mounts on
the upper-arm hard cover (cover_mounts). `extract` writes those once into the arm skeleton (robot/body/skeleton/arm.json);
`install` makes the builder take them from the skeleton, so an arm component reads the skeleton and its own code, never
another section's outputs or the whole-body manifest (reading the manifest then fails loudly).

Components (R built, L mirrored), each one stage of today's builder:
  arm.blue-u       stage 1, R/L_shoulder_pitch_to_roll_combined
  arm.green-u      stage 2, R/L_shoulder_roll_to_yaw_combined
  arm.upper-arm    stage 3, R/L_upper_arm_yaw_to_elbow_combined
  arm.forearm      stage 4, R/L_forearm_elbow_to_wrist_combined
  arm.wrist        wrist block, R/L_forearm_wrist_block
Levels: draft (3D fillets and edge rounding skipped: the part's shape and interfaces, for layout and viewing; may be an
invalid solid) and final (today's builder unchanged)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for p in ("robot/body/arm", "robot/body", "robot/body/bom", "robot/body/fastening", "robot/body/design_kit"):
    if str(ROOT / p) not in sys.path:
        sys.path.insert(0, str(ROOT / p))

SKELETON = ROOT / "robot/body/skeleton/arm.json"
COMPONENTS = {
    "arm.blue-u": "stage1",
    "arm.green-u": "stage2",
    "arm.upper-arm": "stage3",
    "arm.forearm": "stage4",
    "arm.wrist": "wrist",
}


def _key(k):
    return "|".join(k)


def _arr(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, dict):
        return {str(k): _arr(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_arr(x) for x in v]
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    return v


def extract() -> dict:
    """The arm's skeleton entries, taken from today's body (the builder's own functions on the selected manifest)."""
    import shoulder_clevis as SC
    T, holes, fits = SC.registered()
    Ts = SC.servo_transforms()
    design, _ = SC.cover_mounts()
    sk = dict(schema="ape0-skeleton/0", section="arm",
              note="Frame: body frame of the selected manifest (+x R side, -y face, +z up), mm; L = mirror x. Extracted from "
                   "today's body by robot/body/components/arm.py extract; the arm components read only this.",
              source_manifest=str(SC.MANIFEST.relative_to(ROOT)),
              roll_case_transform=_arr(T), roll_holes=_arr(holes), registered_instances=_arr(fits),
              servo_transforms={_key(k): _arr(v) for k, v in Ts.items()},
              cover_mount_design=_arr(design))
    SKELETON.parent.mkdir(parents=True, exist_ok=True)
    SKELETON.write_text(json.dumps(sk, indent=1) + "\n")
    return sk


def _holes(raw):
    out = {}
    for k, h in raw.items():
        h = dict(h)
        for f in ("opening", "axis_out", "opening_mm"):
            if f in h and isinstance(h[f], list):
                h[f] = np.array(h[f], float)
        out[k] = h
    return out


def _design(raw):
    def conv(v):
        if isinstance(v, list) and v and all(isinstance(x, (int, float)) for x in v):
            return np.array(v, float)
        if isinstance(v, dict):
            return {k: conv(x) for k, x in v.items()}
        return v
    return {k: conv(v) for k, v in raw.items()}


def install(level: str):
    """Point the builder at the skeleton (and at draft rounding when level is draft); returns the builder modules."""
    import shoulder_clevis as SC
    import shoulder_shells as SS
    import stage4_y
    sk = json.loads(SKELETON.read_text())
    T = np.array(sk["roll_case_transform"], float)
    holes = _holes(sk["roll_holes"])
    Ts = {tuple(k.split("|")): np.array(v, float) for k, v in sk["servo_transforms"].items()}
    design = _design(sk["cover_mount_design"])
    SC.registered = lambda man=None: (T, holes, sk["registered_instances"])
    SC.servo_transforms = lambda: Ts
    SC.cover_mounts = lambda: (design, SS)
    import shape_helpers                              # the kit's 2D helpers without the leg's configuration (see that module)
    SC.KC._common = lambda: shape_helpers

    class _NoManifest(type(SC.MANIFEST)):
        def open(self, *a, **k):
            raise RuntimeError("arm component read the whole-body manifest: add what it needs to the arm skeleton")
    SC.MANIFEST = _NoManifest(str(SC.MANIFEST))
    if level == "draft":
        same = lambda sh, *a, **k: sh                 # noqa: E731
        pair = lambda sh, *a, **k: (sh, [])           # noqa: E731
        SC.KC.round_edges = same; SC.KC.fillet_edges = same; SC._fillet = same
        SC._round_each = pair; stage4_y._round_each = pair
        if hasattr(SC, "_round"):
            SC._round = same
        if hasattr(stage4_y, "_round"):
            stage4_y._round = same
    return SC, stage4_y, Ts, T, holes, design, SS


def build(component: str, level: str) -> dict:
    """{part name: [solids]} for the component, R and L."""
    SC, S4, Ts, T, holes, design, SS = install(level)
    stage = COMPONENTS[component]
    if stage == "stage1":
        base, (sol, slv, _sites) = SC.S1, SC.build_stage1(holes, SC.pitch_horn_holes(Ts))
    elif stage == "stage2":
        base, (sol, slv, _sites, _sp) = SC.S2, SC.build_stage2(T, holes, design, dict(SS.MOUNTS, NUT=SS.NUT))
    elif stage == "stage3":
        base, (sol, slv, _sites, _sp) = SC.S3, SC.build_stage3(Ts)
    elif stage == "stage4":
        base, (sol, slv) = SC.S4, S4.build_stage4(SC.STAGE4_REPORT, Ts)
    else:
        base, (sol, slv) = SC.S4W, S4.build_wrist_block(SC.STAGE4_REPORT)
    out = {}
    for side, f in (("R_", lambda s: s), ("L_", SC.mirror_x)):
        nm = base.replace("R_", side, 1)
        out[nm] = [f(sol)]
        if slv:
            out[nm + "_steel_sleeves"] = [f(s) for s in slv]
    return out


if __name__ == "__main__":
    if sys.argv[1:] != ["extract"]:
        sys.exit("usage: arm.py extract")
    extract()
