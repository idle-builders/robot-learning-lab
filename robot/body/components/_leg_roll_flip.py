"""leg.thigh and leg.pitch-roll: the roll-flip connectors (robot/body/leg/build_upper_hip_connectors.py) on the leg
skeleton (robot/body/skeleton/leg.json).

The builder reads the body in three places: the placed STS3250 roll servo (rf_servo_transforms), the defined holes of
the knee case and of the servo (rf_defined_holes), and for its edge jobs the knee ST3025 case and the hip-pitch ST3025
output as mates (rf_current_step_all). The skeleton holds the transforms, the holes, and the two ST3025 members as the
vendor STEP's solids with the rigid transform that places them (recovered from today's STEPs, residual about 1e-11 mm)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

import _leg_common as LC

SKELETON = "leg.json"
CONNECTORS = ("thigh_roll_flip", "hip_pitch_to_roll_roll_flip")
# the mates the edge classifier reads (rf_current_step_all): part -> which ST3025 solids (servo_placement's split)
MATES = {"R_knee_ST3025_case": "case", "R_hip_pitch_ST3025_output": "output"}


def extract() -> dict:
    import build_upper_hip_connectors as B
    import servo_placement as SP
    from build123d import import_step
    Ts = B.rf_servo_transforms()
    holes = {c: B.rf_defined_holes(c) for c in CONNECTORS}
    vendor = import_step(str(SP.ST3025_STEP)).solids()
    split = {"output": sorted(SP.ST3025_OUTPUT),
             "case": [i for i in range(len(vendor)) if i not in SP.ST3025_OUTPUT | SP.ST3025_REAR]}

    def verts(s):
        return np.array([[v.X, v.Y, v.Z] for v in s.vertices()])
    mates = {}
    for name, which in MATES.items():
        placed = B.rf_current_step_all(name).solids()
        idx = split[which]
        assert len(placed) == len(idx), f"{name}: {len(placed)} solids, the ST3025 {which} has {len(idx)}"
        T, err = LC.kabsch(np.vstack([verts(vendor[i]) for i in idx]), np.vstack([verts(p) for p in placed]))
        assert err < 1e-6, f"{name}: not the vendor STEP rigidly placed ({err:.2e} mm)"
        T[:3, :3] = np.where(np.abs(T[:3, :3] - np.round(T[:3, :3])) < 1e-9, np.round(T[:3, :3]), T[:3, :3])
        T[:3, 3] = np.round(T[:3, 3], 9)
        mates[name] = dict(step=str(Path(SP.ST3025_STEP).relative_to(LC.ROOT)), solids=idx, transform=T, fit_max_mm=err)
    ts = {f"{s}|{m}": v for (s, m), v in Ts.items() if s in ("R", "L")}
    return LC.save(SKELETON, B.RF_SHELL_PASS, dict(servo_transforms=ts, defined_holes=holes, mates=mates))


def _holes(rows):
    out = []
    for h in rows:
        h = dict(h)
        for f in ("opening", "axis_out"):
            h[f] = np.array(h[f], float)
        out.append(h)
    return out


def install(level: str):
    """Point the builder at the skeleton (and at draft rounding when level is draft); returns the builder module."""
    import build_upper_hip_connectors as B
    from build123d import Compound, import_step
    sk = LC.load(SKELETON)
    Ts = {tuple(k.split("|")): np.array(v, float) for k, v in sk["servo_transforms"].items()}
    holes = {c: {g: _holes(rows) for g, rows in gs.items()} for c, gs in sk["defined_holes"].items()}
    B.rf_servo_transforms = lambda: Ts
    B.rf_defined_holes = lambda connector="thigh_roll_flip": holes[connector]

    def mate(name):
        m = sk["mates"][name]
        sol = import_step(str(LC.ROOT / m["step"])).solids()
        T = np.array(m["transform"], float)
        return Compound(children=[B._rf_placed(sol[i], T) for i in m["solids"]])

    def no_step(name):
        raise RuntimeError(f"leg component read {name} from the whole-body manifest: add it to the leg skeleton")
    B.rf_current_step_all = mate
    B.rf_current_step = no_step
    B.RF_SHELL_PASS = LC.no_manifest(B.RF_SHELL_PASS)
    if level == "draft":
        same = lambda sh, *a, **k: sh                 # noqa: E731
        B.rf_round = same
        B.rf_round_once = same
        B.RF_RUNOUTS.update({"stage4 body": [], "stage5 body": []})
        B.rf_edge_classifier = lambda *a, **k: (lambda shape, reasons=None: [])
        B.rf_sharp_report = lambda *a, **k: {}
    return B


def build(stage: str, level: str) -> dict:
    B = install(level)
    fn, name = ((B.build_stage4_thigh_roll_flip, "thigh_roll_flip") if stage == "stage4"
                else (B.build_stage5_pitch_to_roll_roll_flip, "hip_pitch_to_roll_roll_flip"))
    out = {}
    for side in ("R", "L"):
        sol, sleeves = fn(side)
        nm = f"{side}_{name}"
        out[nm] = [B.largest_solid(sol)]
        out[nm + "_steel_sleeves"] = [B.largest_solid(s) for s in sleeves]
        shims = B._RF_BUILT.get("stage5_shims" if side == "R" else "stage5_shims_L", []) if stage == "stage5" else []
        if shims:
            out[nm + "_shims"] = [B.largest_solid(s) for s in shims]
    return out
