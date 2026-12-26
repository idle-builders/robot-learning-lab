"""leg.hip-yaw: the hip yaw-to-pitch connector (robot/body/motor-refit/hip_yaw_screws.py) on the leg skeleton
(robot/body/skeleton/leg-hip-yaw.json).

build_right reads the body for the defined holes of the yaw horn and the hip-pitch case (interfaces.instances), the hip
pitch joint, the hip-pitch case's bounds (the plate's relief) and the hip piece's mount values (pelvis_form.bom.yaml
MOUNT_*, the hip section's): the skeleton holds them, and a stand-in body and manifest serve them to the builder."""
from __future__ import annotations

import json

import _leg_common as LC

SKELETON = "leg-hip-yaw.json"
CASE = "R_hip_pitch_ST3025_case"


def extract() -> dict:
    import hip_yaw_screws as HY
    import interfaces as I
    import bom_config as BC
    from checks import bodylib as F
    man = json.loads(HY.SHELL_PASS.read_text())
    body = F.Body(man)
    iface = I.instances(body, man)
    return LC.save(SKELETON, HY.SHELL_PASS, dict(
        iface=LC.iface_subset(iface, {"R_yaw_upper_horn_reference", CASE}), joints=[body.joints["R_hip_pitch"]],
        bounds={CASE: body.mesh(CASE).bounds},
        hip_piece_mount={k: v for k, v in BC.values("pelvis-form").items() if k.startswith("MOUNT_")}))


def install(level: str):
    import hip_yaw_screws as HY
    import interfaces as I
    from checks import bodylib as F
    e = LC.load(SKELETON)
    ifc = LC.iface(e["iface"])
    I.instances = lambda body, man: ifc
    F.Body = lambda man: LC.SkeletonBody(e)
    HY.SHELL_PASS = LC.no_manifest(HY.SHELL_PASS, payload="{}")     # build_right parses it; the stand-ins above ignore it
    section, mount = HY.BOM_CONFIG.section, e["hip_piece_mount"]
    HY.BOM_CONFIG.section = lambda d, defs=None: HY.BOM_CONFIG.Section(d, mount) if d == "pelvis-form" else section(d, defs)
    if level == "draft":
        HY.round_edges = lambda s, *a, **k: (s, [])
        HY.fillet_loop = lambda P, *a, **k: P
    return HY


def build(stage: str, level: str) -> dict:
    from build123d import Compound, Solid
    HY = install(level)
    r = HY.build_right()
    out = {}
    for side, f in (("R", lambda s: s), ("L", HY.C.mirror_x)):
        out[f"{side}_{HY.PART}"] = [Solid(HY.C.largest_solid(f(r["part"])))]
        out[f"{side}_{HY.SLEEVES}"] = Compound(f(r["sleeves"])).solids()
    return out
