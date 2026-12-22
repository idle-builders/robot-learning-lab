"""Neck core: both ST3215-C047 servos in the torso core, a rigid lift linkage pitches the head (Idle T-v7bxz9).

Owner decisions: ST3215-C047 12 V on neck yaw and pitch (M-s2tdwt, M-qfdxba); both servos in the torso core, the head
holds no servo, head and torso outlines unchanged (M-z9djet); linkage design load = the ST3215 at a 40 % torque limit
(M-kzxmg6); the mechanism (M-frcwcr); the neck cuts its own pockets in the spine chassis (M-hnkamg). Restarted clean from
main on 2026-12-08 (M-eckxsd).

Mechanism (world frame of the body manifest: +x right, -y face side, +z up, mm):
  yaw servo     static in the torso, output on the neck yaw axis (0, 5), horn up; its case runs along +x
  post          neck_yaw link: bolted to the yaw horn, a square column up to the head cross pin at z 414
  lifter        slides on the column (keyed by its square section, turns with yaw), carries the 61803-2RS bearing; a clip in a
                groove under the inner race locks it (owner M-62tf9m)
  collar        holds the bearing's outer race: lifts with the lifter but never turns; two prongs hang down at +-y; a screwed cap
                over the outer race locks it (owner M-62tf9m)
  pitch servo   static in the torso beside the yaw servo (-x side), output axis along y; an arm on its horn and one on
                its idler reach the collar prongs and lift them through pins in short x slots (the arm tip's x drift); the idler
                arm is a passive guide (the idler spins free), its pin 1.5 mm further out on its own driven joint (owner M-cntx7v)
  push link     from the lifter's tongue up to the head crank pin (r_h in front of the pitch axis)
  head U        head link: two cheeks on the cross pin outside the column and on the crank pin, a top bar
The printed parts, the two servo mounts, their hardware and the chassis pocket are design-kit B-reps built by
neck_core_parts.py from the geometry computed here (servo frames, defined holes, kinematics).

  .venv/bin/python -B robot/body/neck-head/neck_core.py build            # generator: parts + records.json (ART)
  .venv/bin/python -B robot/body/neck-head/neck_core.py [--render] [--out DIR]   # measure the built parts over the pose grid

The measure path writes DIR/measurements.json (kinematics, torque, overlaps and gaps over the pose grid, in native units)
and DIR/views/*.png. Nothing here accepts or rejects."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import trimesh
import manifold3d as M

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "robot/body"))
sys.path.insert(0, str(ROOT / "robot/body/bom"))
sys.path.insert(0, str(ROOT / "robot/body/fastening"))
sys.path.insert(0, str(HERE))
from checks import bodylib as F  # noqa: E402
from checks.core import step_mesh  # noqa: E402
import bom_config as BOM_CONFIG  # noqa: E402

OUT = ROOT / ".cache/work/neck-head/core"
ART = ROOT / "artifacts/robot/body/neck-head/core"
ST3215 = json.loads((ROOT / "robot/actuators/interfaces/standard-parts.json").read_text())["motors"]["ST3215"]
STEP = ROOT / ST3215["step"]
CHASSIS = "combined__stage1_center_torso_spine_chassis"
CHASSIS_SRC = ROOT / "artifacts/robot/body/torso/torso-screws/parts/combined__stage1_center_torso_spine_chassis.step"

# ---------------------------------------------------------------------------------------------- configuration
P = dict(
    yaw_axis=(0.0, 5.0), pitch_z=414.0,
    yaw_floor_z=348.0,            # yaw case bottom (its idler-side centre nub 0.5 over the chassis deck)
    yaw_case_dir=+1.0,            # the yaw case runs from the output along +x
    pitch_x=-25.5, pitch_z_out=378.0,  # pitch servo output axis (along y) at (x, z); horn on +y
    pitch_horn_y=25.6,            # horn face y
    bearing=dict(name="61803-2RS", d=17.0, D=26.0, B=5.0),
    lifter_z0=397.6,              # lifter bottom = bearing bottom at neutral: at the lowest lift (-5.50) the inner-race clip
                                  # groove (1.05 under it) stays 1.59 over the post's horn screw heads (hub top 387.81 + head 1.65)
    prong_x=-9.0,                 # horn-side arm pin (and its collar prong) at x, level with the pitch output at head pitch 0
    prong_x_idler=-7.5,           # idler-side arm pin: 1.5 further out (R 18.0) so its prong clears the pitch case by 1.5 mm
                                  # (owner M-cntx7v); the idler arm is a passive guide on the free idler and follows the collar
    r_h=10.0,                     # head crank radius (crank pin in front of the pitch axis, owner M-frcwcr)
    link_len=7.0,                 # push link eye to eye; 13 in the concept put its lower pin inside the bearing's plan at the
                                  # bearing's height; 8 -> 7 (2026-12-10, M-62tf9m) lifts the lifter 1 mm for the inner-race clip
                                  # under the bearing (lift -5.53..+5.11 -> -5.50..+5.13 mm, head torque 0.50..0.66 -> 0.48..0.67 Nm)
    torque_limit=0.40,            # M-kzxmg6
    stall_Nm=2.72,                # ST3215 C047 at 11.1 V (head_torque basis, M-qfdxba)
    hold_Nm=0.072,                # worst head-holding torque about pitch (M-qfdxba)
)
PITCH_RANGE = BOM_CONFIG.joint_range("neck_pitch")
YAW_RANGE = BOM_CONFIG.joint_range("neck_yaw")


# ---------------------------------------------------------------------------------------------- small mesh helpers
def tm(x):
    r = x.to_mesh()
    return trimesh.Trimesh(np.asarray(r.vert_properties)[:, :3], np.asarray(r.tri_verts), process=True)


def mf(m):
    return M.Manifold(M.Mesh(vert_properties=np.asarray(m.vertices, np.float32), tri_verts=np.asarray(m.faces, np.uint32)))


def Tmat(R=np.eye(3), t=(0, 0, 0)):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def rot(axis, deg, origin):
    return trimesh.transformations.rotation_matrix(math.radians(deg), np.asarray(axis, float), np.asarray(origin, float))


# ---------------------------------------------------------------------------------------------- the ST3215 (supplier STEP)
def servo_frame(out_pt, ex, ey):
    """World transform of the ST3215 frame: its horn face centre (-25.5, 9.6, 0) at out_pt, servo +x along ex, +y along ey."""
    ex, ey = np.asarray(ex, float), np.asarray(ey, float)
    ez = np.cross(ex, ey)
    R = np.c_[ex, ey, ez]
    return Tmat(R, np.asarray(out_pt, float) - R @ np.array([-25.5, 9.6, 0.0]))


def servo_meshes():
    """{member: closed mesh in the servo frame}: case (solids 0-2 unioned with the internals), horn, idler."""
    from build123d import import_step
    from design_kit.mesh import tessellate as kit_tessellate   # build123d's tessellate read into numpy (design kit section 6, item 33)
    sols = list(import_step(str(STEP)).solids())
    out = {}
    for name, idx in (("case", ST3215["case_exterior"]), ("horn", ST3215["members"]["horn"]),
                      ("idler", ST3215["members"]["idler"])):
        ms = []
        for i in idx:
            v, f = kit_tessellate(sols[i], 0.05, 0.3)
            t = trimesh.Trimesh(v, f, process=True)
            if t.volume < 0:
                t.invert()
            ms.append(mf(t))
        out[name] = tm(M.Manifold.batch_boolean(ms, M.OpType.Add)) if len(ms) > 1 else tm(ms[0])
    return out


def servo_steps(T, prefix, parts_dir):
    """Write the supplier STEP solids of each member (the same solids servo_meshes() tessellates), placed by T, as
    parts_dir/<prefix>_<member>.step; {member: (path, solid count, volume mm3)}. The bought servo then carries a native
    STEP like the leg's ST3215 (foot_roll_servo.py), and the checks measure it exactly (T-ehaxks round 7)."""
    from build123d import Compound, Solid, export_step, import_step
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Trsf
    sols = list(import_step(str(STEP)).solids())
    tr = gp_Trsf()
    tr.SetValues(*[float(T[i, j]) for i in range(3) for j in range(4)])
    out = {}
    for name, idx in (("case", ST3215["case_exterior"]), ("horn", ST3215["members"]["horn"]),
                      ("idler", ST3215["members"]["idler"])):
        placed = [Solid(BRepBuilderAPI_Transform(sols[i].wrapped, tr, True).Shape()) for i in idx]
        f = parts_dir / f"{prefix}_{name}.step"
        export_step(Compound(children=placed), str(f))
        out[name] = (f, len(placed), round(float(sum(s.volume for s in placed)), 2))
    return out


def servo_transforms():
    ax, ay = P["yaw_axis"]
    z_h = P["yaw_floor_z"] + 37.81                    # case bottom (servo y -28.21) on the floor -> horn face (y 9.6)
    Ty = servo_frame((ax, ay, z_h), (P["yaw_case_dir"], 0, 0), (0, 0, 1))
    Tp = servo_frame((P["pitch_x"], P["pitch_horn_y"], P["pitch_z_out"]), (0, 0, -1), (0, 1, 0))
    return z_h, Ty, Tp


# ---------------------------------------------------------------------------------------------- kinematics of the lift linkage
def head_crank(theta_deg):
    """Crank pin (y, z) for head pitch theta (rotation about +x; + = chin down). Crank in front of the axis."""
    yc, zc, r = P["yaw_axis"][1], P["pitch_z"], P["r_h"]
    t = math.radians(theta_deg)
    return np.array([yc - r * math.cos(t), zc - r * math.sin(t)])


def lifter_pin_z(theta_deg):
    """Lifter pin height (it moves only along z at y = 5 - r_h) for head pitch theta."""
    cy, cz = head_crank(theta_deg)
    y0 = P["yaw_axis"][1] - P["r_h"]
    return cz - math.sqrt(P["link_len"] ** 2 - (cy - y0) ** 2)


def fork(dz, xc=None):
    """Pitch servo arm rotation (deg about +y, the manifest joint's axis) and pin x for a collar lift dz (0 at head pitch 0), for
    the arm whose pin sits at x xc at head pitch 0 (default the horn arm's). The concept returned the angle with the opposite
    sign, so its arms turned down while the collar went up."""
    xp, zp = P["pitch_x"], P["pitch_z_out"]
    xc = P["prong_x"] if xc is None else xc
    zc0 = P["pitch_z_out"]          # pins level with the output at head pitch 0
    R = math.hypot(xc - xp, zc0 - zp)
    a0 = math.atan2(zc0 - zp, xc - xp)
    s = (zc0 + dz - zp) / R
    a = math.asin(max(-1.0, min(1.0, s)))
    return -math.degrees(a - a0), xp + R * math.cos(a), R      # about +y: a positive turn lowers the +x tip, so the lift is -


def link_angle(th):
    """Push link direction (deg in the y-z plane, lifter pin to crank pin) at head pitch th."""
    cy, cz = head_crank(th)
    return math.degrees(math.atan2(cz - lifter_pin_z(th), cy - (P["yaw_axis"][1] - P["r_h"])))


def kinematics():
    rows = []
    z0 = lifter_pin_z(0.0)
    for th in np.linspace(PITCH_RANGE[0], PITCH_RANGE[1], 27):
        dz = lifter_pin_z(th) - z0
        phi, xpin, R = fork(dz)
        phi_i, xpin_i, _ = fork(dz, P["prong_x_idler"])
        rows.append(dict(head_pitch_deg=round(float(th), 2), lift_mm=round(dz, 3), servo_deg=round(phi, 3),
                         pin_x_drift_mm=round(xpin - P["prong_x"], 3), idler_arm_deg=round(phi_i, 3),
                         idler_pin_x_drift_mm=round(xpin_i - P["prong_x_idler"], 3)))
    for i in range(len(rows)):
        j0, j1 = max(0, i - 1), min(len(rows) - 1, i + 1)
        dth = rows[j1]["head_pitch_deg"] - rows[j0]["head_pitch_deg"]
        dph = rows[j1]["servo_deg"] - rows[j0]["servo_deg"]
        ratio = abs(dth / dph) if dph else float("inf")
        rows[i]["head_per_servo"] = round(ratio, 3)
        rows[i]["head_Nm_at_limit"] = round(P["torque_limit"] * P["stall_Nm"] / ratio, 3)
    return rows


# ---------------------------------------------------------------------------------------------- geometry for the part builder
def _hole_seat(case_mesh, h):
    """Seat of a case hole: how far the case surface stands out of the hole's opening along its axis, measured on rings of
    r 2.0 .. 2.6 round the axis (the face the sleeve's end and the boss sit on; the case's raised middle band starts
    about 3.5 mm off some holes)."""
    o, a = np.asarray(h["opening_mm"], float), np.asarray(h["axis_out"], float)
    u = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0]); u /= np.linalg.norm(u); v = np.cross(a, u)
    best = -9.0
    for r in (2.0, 2.3, 2.6):
        for t in np.linspace(0, 2 * math.pi, 16, endpoint=False):
            p = o + r * (math.cos(t) * u + math.sin(t) * v) + 15.0 * a
            loc, _, _ = case_mesh.ray.intersects_location(p[None], -a[None])
            if len(loc):
                best = max(best, float(((loc - o) @ a).max()))
    return round(best, 3)


def geometry(sm):
    """Everything neck_core_parts needs, in world mm at neutral."""
    import neck_core_parts as NPC
    z_h, Ty, Tp = servo_transforms()
    ax, ay = P["yaw_axis"]
    kin = kinematics()
    drift = [r["pin_x_drift_mm"] for r in kin]
    drift_i = [r["idler_pin_x_drift_mm"] for r in kin]
    holes = {}
    for servo, T in (("yaw", Ty), ("pitch", Tp)):
        R = T[:3, :3]
        rows = []
        for h in ST3215["mount_holes"]:
            o = (T @ np.r_[h["opening_mm"], 1.0])[:3]
            a = R @ np.asarray(h["axis_out"], float)
            seat = _hole_seat(sm["case"], h) if h["member"] == "case" else 0.0
            rows.append(dict(hole_id=f"{servo}:{h['hole_id']}", member=h["member"], thread=h["thread"], opening=o.round(4).tolist(),
                             axis_out=a.round(6).tolist(), depth_mm=h["modelled_depth_mm"],
                             reference_engagement_mm=h["reference_engagement_mm"], terminal_material=h["terminal_material"],
                             centre=bool(h.get("centre")), seat_mm=seat))
        holes[servo] = rows
    case_y = sm["case"].copy().apply_transform(Ty)
    case_p = sm["case"].copy().apply_transform(Tp)
    idler_y = sm["idler"].copy().apply_transform(Ty)
    idler_face_y = float((Tp @ np.array([-25.5, -27.65, 0, 1]))[1])
    return dict(
        ax=ax, ay=ay, z_h=z_h, Ty=Ty, Tp=Tp, pitch_z=P["pitch_z"], pitch_x=P["pitch_x"], pitch_z_out=P["pitch_z_out"],
        pitch_horn_y=P["pitch_horn_y"], pitch_idler_y=idler_face_y, prong_x=P["prong_x"], prong_x_idler=P["prong_x_idler"],
        pin_x_range=(P["prong_x"] + min(drift), P["prong_x"] + max(drift)),
        pin_x_range_idler=(P["prong_x_idler"] + min(drift_i), P["prong_x_idler"] + max(drift_i)),
        idler_arm_y=(idler_face_y - 0.1 - NPC.ARM_T_IDLER, idler_face_y - 0.1),
        lifter_z0=P["lifter_z0"], bearing=P["bearing"], ear_y=ay - P["r_h"], crank_y0=ay - P["r_h"],
        pin_z0=lifter_pin_z(0.0), holes=holes,
        yaw_case_box=case_y.bounds.tolist(), pitch_case_box=case_p.bounds.tolist(),
        yaw_top_band_z=float(case_y.bounds[1][2]), yaw_idler_z=(float(idler_y.bounds[0][2]), float(idler_y.bounds[1][2])),
        yaw_top_holes=["yaw:ST3215.case+y.3", "yaw:ST3215.case+y.4"],
        # the case's rear bottom hole (case-y.3, y 15.25) stays empty (T-ehaxks round 3): the chassis pad 2.25 mm behind it left its sleeve
        # 71 % press support and a 0.61 mm boss wall, and an arm tongue into a pad pocket cannot pass the pad as the unit goes down into the
        # torso; 2 top + 1 bottom screw give a p99 FEM strength ratio of 5.58 against 5.54 with 4
        yaw_bottom_holes=["yaw:ST3215.case-y.4"],
        pitch_horn_holes=["pitch:ST3215.case+y.3", "pitch:ST3215.case+y.4"],
        pitch_idler_hole="pitch:ST3215.case-y.3",
    )


# ---------------------------------------------------------------------------------------------- poses
# the linkage between the two neck joints rides on links of its own, driven by neck_pitch (manifest joints with driven_by
# tables, posed by the dashboard (infra/dashboard/ui/cad-motion.js) and the checks (checks.bodylib.Body.link_T))
LINK_KIND = {"torso": "static", "neck_yaw": "yaw", "neck_lift": "lift", "neck_lifter": "lift_yaw", "head": "head",
             "neck_pitch_arms": "fork", "neck_pitch_arm_idler": "fork_idler", "neck_push_link": "link"}


def pose_T(kind, yaw, theta, geo):
    """World transform of a part of motion kind at neck yaw / head pitch (deg)."""
    ax, ay = P["yaw_axis"]
    Ry = rot((0, 0, 1), yaw, (ax, ay, 0))
    dz = lifter_pin_z(theta) - geo["pin_z0"]
    L = Tmat(t=(0, 0, dz))
    if kind == "static":
        return np.eye(4)
    if kind == "yaw":
        return Ry
    if kind == "lift":
        return L
    if kind == "lift_yaw":
        return Ry @ L
    if kind == "head":
        return Ry @ rot((1, 0, 0), theta, (0, ay, P["pitch_z"]))
    if kind in ("fork", "fork_idler"):
        phi, _, _ = fork(dz, P["prong_x_idler"] if kind == "fork_idler" else None)
        return rot((0, 1, 0), phi, (P["pitch_x"], 0, P["pitch_z_out"]))
    if kind == "link":
        return Ry @ L @ rot((1, 0, 0), link_angle(theta) - link_angle(0.0), (0, geo["ear_y"], geo["pin_z0"]))
    raise KeyError(kind)


def linkage_joints(geo, step=1.0):
    """Manifest joints of the linkage links: each driven by neck_pitch through a table [head pitch deg, value] from the
    kinematics (value: deg for a revolute joint, mm along the axis for a prismatic one)."""
    ax, ay = P["yaw_axis"]
    lo, hi = PITCH_RANGE
    ths = sorted(set(np.round(np.arange(lo, hi + 1e-9, step), 6).tolist()) | {float(lo), float(hi)})
    z0 = lifter_pin_z(0.0)
    a0 = link_angle(0.0)
    lift = [[t, round(lifter_pin_z(t) - z0, 4)] for t in ths]
    arms = [[t, round(fork(lifter_pin_z(t) - z0)[0], 4)] for t in ths]
    idler = [[t, round(fork(lifter_pin_z(t) - z0, P["prong_x_idler"])[0], 4)] for t in ths]
    link = [[t, round(link_angle(t) - a0, 4)] for t in ths]
    note = "neck_core.py (T-v7bxz9): linkage driven by the head pitch"

    def J(name, parent, typ, origin, axis, table, units):
        return dict(name=name, parent=parent, child=name, type=typ, origin_world_mm=[round(float(v), 4) for v in origin],
                    axis_world_neutral=list(axis), driven_by=dict(dof="neck_pitch", table_deg=table, value_units=units),
                    neck_core=note)
    return [J("neck_pitch_arms", "torso", "revolute", (P["pitch_x"], 0.0, P["pitch_z_out"]), (0.0, 1.0, 0.0), arms, "deg"),
            J("neck_pitch_arm_idler", "torso", "revolute", (P["pitch_x"], 0.0, P["pitch_z_out"]), (0.0, 1.0, 0.0), idler, "deg"),
            J("neck_lift", "torso", "prismatic", (ax, ay, geo["pin_z0"]), (0.0, 0.0, 1.0), lift, "mm"),
            J("neck_lifter", "neck_yaw", "prismatic", (ax, ay, geo["pin_z0"]), (0.0, 0.0, 1.0), lift, "mm"),
            J("neck_push_link", "neck_lifter", "revolute", (ax, geo["ear_y"], geo["pin_z0"]), (1.0, 0.0, 0.0), link, "deg")]


# ---------------------------------------------------------------------------------------------- generator output
PRINTED = ("neck_post", "neck_lifter", "neck_lifter_clip", "neck_collar_lift", "neck_collar_cap", "neck_pitch_arm_horn",
           "neck_pitch_arm_idler", "neck_push_link", "neck_head_u", "neck_yaw_mount", "neck_pitch_mount")
COLORS = {"case": [64, 72, 82, 255], "horn": [230, 168, 52, 255], "printed_yaw": [28, 164, 142, 255],
          "printed_head": [212, 134, 52, 255], "mount": [86, 96, 160, 255],
          "steel": [170, 172, 176, 255], "screw": [195, 204, 214, 255]}


def pins(geo):
    """Dowel pins (ISO 2338 3 m6 x L): (name, link, end a, end b, L, why) at neutral."""
    ax, ay, pz, cy, py, pz0 = geo["ax"], geo["ay"], geo["pitch_z"], geo["crank_y0"], geo["ear_y"], geo["pin_z0"]
    hx, hy, xp, zo = 10.0, P["pitch_horn_y"], P["prong_x"], P["pitch_z_out"]
    xi = P["prong_x_idler"]
    ia = geo["idler_arm_y"]
    import neck_core_parts as NPm
    return [("neck_cross_pin", "head", (ax - hx, ay, pz), (ax + hx, ay, pz), 20.0,
             "pressed in both head U cheeks, turns in the post's bore"),
            ("neck_crank_pin", "head", (ax - hx, cy, pz), (ax + hx, cy, pz), 20.0,
             "pressed in both head U cheeks, the push link's upper eye turns on it"),
            ("neck_lifter_pin", "neck_push_link", (ax - 5.0, py, pz0), (ax + 5.0, py, pz0), 10.0,
             "pressed in the push link's fork cheeks, the lifter's tongue turns on it"),
            ("neck_arm_pin_horn", "neck_pitch_arms", (xp, hy + 0.1 + NPm.ARM_T - 0.5, zo), (xp, hy + 0.1 + NPm.ARM_T - 6.5, zo), 6.0,
             "pressed in the horn arm's tip 0.5 under its face, runs in the collar's horn-side slot"),
            ("neck_arm_pin_idler", "neck_pitch_arm_idler", (xi, ia[0] + 1.0, zo), (xi, ia[0] + 7.0, zo), 6.0,
             "pressed in the idler arm's tip 1.0 under its face, runs in the collar's idler-side slot")]


def _cyl_mesh(a, b, r):
    a, b = np.asarray(a, float), np.asarray(b, float)
    T = trimesh.geometry.align_vectors([0, 0, 1], (b - a) / np.linalg.norm(b - a))
    m = trimesh.creation.cylinder(radius=r, height=float(np.linalg.norm(b - a)), sections=48)
    T[:3, 3] = (a + b) / 2
    m.apply_transform(T)
    return m


def _ring_mesh(a, b, ro, ri):
    """A washer from face a to face b on its axis (outer / inner radius)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    T = trimesh.geometry.align_vectors([0, 0, 1], (b - a) / np.linalg.norm(b - a))
    m = trimesh.creation.annulus(r_min=ri, r_max=ro, height=float(np.linalg.norm(b - a)), sections=64)
    T[:3, 3] = (a + b) / 2
    m.apply_transform(T)
    if m.volume < 0:
        m.invert()
    return m


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return np.asarray(o).tolist()


def build_parts(out=ART, chassis=True):
    """Write every part (native STEP + closed mesh), sleeve set, screw, pin, the bearing, the servos and the pocketed spine
    chassis, plus records.json (manifest entries, the linkage joints and the chassis record update) to `out`."""
    import screw_plan as SPL
    import neck_core_parts as NP
    from build123d import Compound
    from design_kit import connector as K
    NP.PARTS = out / "parts"
    sm = servo_meshes()
    geo = geometry(sm)
    parts = NP.build_all(geo)
    NP.PARTS.mkdir(parents=True, exist_ok=True)
    for f in NP.PARTS.glob("*"):
        f.unlink()
    steel = BOM_CONFIG.density_g_mm3("Steel 304 sleeve")
    base = dict(display_group="mechanism", display_groups=["mechanism"], overlay_id="actuators_and_hardware",
                parent_assembly="complete_fdm_ape_body_assembly", inspection_reference=False)
    recs = []

    def npz(name, m):
        f = NP.PARTS / f"{name}.npz"
        np.savez_compressed(f, vertices=np.asarray(m.vertices), faces=np.asarray(m.faces))
        return f

    def rel(f):
        return str(Path(f).resolve().relative_to(ROOT))

    # servos (supplier STEP members placed; the horns and idlers turn with the linkage links)
    Ty, Tp = geo["Ty"], geo["Tp"]
    for nm, T, links in (("neck_yaw_ST3215", Ty, dict(case="torso", horn="neck_yaw", idler="neck_yaw")),
                         ("neck_pitch_ST3215", Tp, dict(case="torso", horn="neck_pitch_arms", idler="neck_pitch_arm_idler"))):
        steps = servo_steps(T, nm, NP.PARTS)
        for mem in ("case", "horn", "idler"):
            m = sm[mem].copy().apply_transform(T)
            f = npz(f"{nm}_{mem}", m)
            sp, n_sol, vol = steps[mem]
            role, col, mass = ("actuator", COLORS["case"], 0.055) if mem == "case" else ("output_horn", COLORS["horn"], 0.0)
            recs.append(dict(name=f"{nm}_{mem}", owning_link=links[mem], role=role, mesh=rel(f), mesh_units="mm",
                             native_step=rel(sp), native_step_sha256=NP._sha(sp), native_solid_count=n_sol, volume_mm3=vol,
                             bounds_mm=[np.round(m.bounds[0], 3).tolist(), np.round(m.bounds[1], 3).tolist()], color=col,
                             mass_kg=mass, neck_core="supplier STEP member placed by neck_core.py (T-v7bxz9)", **base))
    # printed parts (and the bearing envelope), their sleeve sets and screws
    for name, p in parts.items():
        facts = NP.save(name, p.solid)
        if name in PRINTED:
            role = "printed_structural_connector"
            col = COLORS["mount"] if p.link == "torso" else COLORS["printed_head"] if p.link == "head" else COLORS["printed_yaw"]
            try:
                mass = BOM_CONFIG.mass_record(name, facts["volume_mm3"], "neck-core")
            except Exception as exc:  # noqa: BLE001  (a part no definition claims yet: say so, mass from PAHT-CF)
                rho = BOM_CONFIG.material_row("Bambu PAHT-CF")["density_g_cm3"]
                mass = dict(mass_kg=round(facts["volume_mm3"] * rho * 1e-6, 6), mass_basis=f"UNDECLARED ({exc}); Bambu PAHT-CF {rho:g} g/cm3")
        else:
            role, col = "standard_nominal", COLORS["steel"]
            mass = dict(mass_kg=0.006, mass_basis="61803-2RS about 6 g (assumption: no supplier data in the repo)")
        recs.append(dict(name=name, owning_link=p.link, role=role, color=col, neck_core=f"{p.notes} (neck_core_parts.py, T-v7bxz9)",
                         **facts, **mass, **base))
        print(f"{name}: {facts['volume_mm3']:.0f} mm3, {mass['mass_kg'] * 1000:.1f} g", flush=True)
        if p.sleeves:
            sols = [K.sleeve(a, b, od / 2, idd / 2) for a, b, od, idd in p.sleeves]
            sf = NP.save(f"{name}_steel_sleeves", Compound(children=sols), closed=False)
            recs.append(dict(name=f"{name}_steel_sleeves", owning_link=p.link, role="compression_limit_sleeves", color=COLORS["steel"],
                             mass_kg=round(sf["volume_mm3"] * steel / 1000.0, 6),
                             mass_basis=f"native STEP volume x {steel * 1e3:g} g/cm3 (Steel 304 sleeve)",
                             sleeves=[dict(od=od, id=idd, length=round(float(np.linalg.norm(np.subtract(b, a))), 3))
                                      for a, b, od, idd in p.sleeves], **sf, **base))
        for nm, c, ax_, af, t, fn in p.nuts:                # ISO 4032 nuts in the part's open slots (hex prism)
            m = trimesh.creation.cylinder(radius=af / math.sqrt(3.0), height=t, sections=6)
            zax = np.asarray(ax_, float); xax = np.asarray(fn, float)
            ang = math.atan2(float(np.cross([1.0, 0, 0], xax) @ zax), float(xax @ [1.0, 0, 0])) if abs(zax[2]) > 0.9 else 0.0
            m.apply_transform(rot((0, 0, 1), math.degrees(ang) - 30.0, (0, 0, 0)))
            m.apply_transform(Tmat(t=c))
            f = npz(nm, m)
            recs.append(dict(name=nm, owning_link=p.link, role="standard_fastener_reference", mesh=rel(f), mesh_units="mm",
                             bounds_mm=[np.round(m.bounds[0], 3).tolist(), np.round(m.bounds[1], 3).tolist()],
                             volume_mm3=round(float(m.volume), 3), mass_kg=round(float(m.volume) * steel / 1000.0, 7), color=COLORS["screw"],
                             material=f"ISO 4032 M2 nut ({af:g} across flats x {t:g}) captive in {name}'s open slot", hardware_kind="nut",
                             mass_basis=f"mesh volume x {steel * 1e3:g} g/cm3 (Steel 304 sleeve)", **base))
        for nm, a_, b_ in p.washers:                         # ISO 7092 M3 washers (hardware set, T-nbjes7)
            w = NP.WASHER_M3
            m = _ring_mesh(a_, b_, w["outer_dia_mm"] / 2, w["inner_dia_mm"] / 2)
            f = npz(nm, m)
            recs.append(dict(name=nm, owning_link=p.link, role="standard_nominal", mesh=rel(f), mesh_units="mm",
                             bounds_mm=[np.round(m.bounds[0], 3).tolist(), np.round(m.bounds[1], 3).tolist()],
                             volume_mm3=round(float(m.volume), 3), mass_kg=round(float(m.volume) * steel / 1000.0, 7), color=COLORS["screw"],
                             material=f"ISO 7092 M3 washer ({w['inner_dia_mm']:g} / {w['outer_dia_mm']:g} x {w['thickness_mm']:g}) under "
                                      f"the head of {name}'s anchor screw, on its set tube in the boss's pocket", hardware_kind="washer",
                             mass_basis=f"mesh volume x {steel * 1e3:g} g/cm3 (Steel 304 sleeve)", **base))
        for pl in p.screws:
            m = SPL.screw_mesh(pl)
            f = npz(pl["name"], m)
            lbl = f"{pl['thread_label']}x{pl['length_mm']:g}"
            hole = pl["hole_id"].rsplit(":", 1)[0]
            recs.append(dict(
                name=pl["name"], physical_part_id=pl["name"], bom_group=f"{pl['group']}_{lbl}", owning_link=pl["owning_link"],
                role="fastener_proxy", mesh=rel(f), mesh_units="mm",
                bounds_mm=[np.round(m.bounds[0], 3).tolist(), np.round(m.bounds[1], 3).tolist()], volume_mm3=round(float(m.volume), 3),
                mass_kg=round(float(m.volume) * steel / 1000.0, 7), color=COLORS["screw"],
                material=f"{pl['head_standard']} {lbl} into {hole} ({pl['terminal_material']}); head dia {pl['head_dia_mm']} x "
                         f"{pl['head_height_mm']}, shank dia {pl['thread'].lstrip('M')}, {pl['point_mm']} mm point (envelope)",
                mass_basis=f"mesh volume x {steel * 1e3:g} g/cm3 (Steel 304 sleeve)",
                screw_plan={k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v) for k, v in pl.items()
                            if k in ("hole_id", "thread_label", "head_standard", "length_mm", "stack_mm", "head_gap_mm", "engagement_mm",
                                     "reference_engagement_mm", "hole_depth_mm", "tip_margin_mm", "shortfall_mm", "overrun_mm",
                                     "stack_change_to_fit_mm")},
                **base))
            print(f"  {pl['name']}: {lbl} stack {pl['stack_mm']:.2f}, engagement {pl['engagement_mm']} of "
                  f"{pl['reference_engagement_mm']}, tip margin {pl['tip_margin_mm']}", flush=True)
    for nm, link, a, b, L, why in pins(geo):
        m = _cyl_mesh(a, b, 1.5)
        f = npz(nm, m)
        recs.append(dict(name=nm, owning_link=link, role="standard_nominal", mesh=rel(f), mesh_units="mm",
                         bounds_mm=[np.round(m.bounds[0], 3).tolist(), np.round(m.bounds[1], 3).tolist()],
                         volume_mm3=round(float(m.volume), 3), mass_kg=round(float(m.volume) * steel / 1000.0, 7), color=COLORS["steel"],
                         material=f"ISO 2338 3 m6 x {L:g} steel dowel pin: {why}", hardware_kind="pin", **base))
    for r in recs:
        r.setdefault("physical_part_id", r["name"])
        r.setdefault("bom_group", r["name"])
    doc_chassis = None
    if chassis:                                            # the pocketed spine chassis (M-hnkamg)
        from design_kit.chassis_pocket import cut_chassis
        ch0, ch = cut_chassis(CHASSIS_SRC, NP.chassis_cutters(geo, [parts["neck_yaw_mount"], parts["neck_pitch_mount"]]))
        cf = NP.save(CHASSIS, ch)
        doc_chassis = dict(cf, **BOM_CONFIG.mass_record(CHASSIS, cf["volume_mm3"], "torso-screws"),
                           neck_core=f"pocket cut by robot/body/neck-head/neck_core.py (M-hnkamg): {ch0.volume - ch.volume:.1f} mm3 "
                                     f"removed from {rel(CHASSIS_SRC)}")
    kin = kinematics()
    doc = dict(source="robot/body/neck-head/neck_core.py build", parts=recs, joints=linkage_joints(geo), chassis=doc_chassis,
               kinematics=dict(link_len_mm=P["link_len"], pin_z0=geo["pin_z0"],
                               lift_mm=[min(r["lift_mm"] for r in kin), max(r["lift_mm"] for r in kin)],
                               servo_deg=[min(r["servo_deg"] for r in kin), max(r["servo_deg"] for r in kin)],
                               head_Nm_at_limit=[min(r["head_Nm_at_limit"] for r in kin), max(r["head_Nm_at_limit"] for r in kin)]),
               geometry={k: v for k, v in geo.items() if k not in ("Ty", "Tp")})
    (out / "records.json").write_text(json.dumps(doc, indent=1, default=_jsonable))
    print(f"neck core: {len(recs)} parts{' + the pocketed chassis' if chassis else ''} written to {rel(out)}")


# ---------------------------------------------------------------------------------------------- compose
REPLACED = ("upper__neck_yaw_case_XM335", "upper__neck_pitch_case_XM335", "upper__neck_yaw_front_horn",
            "upper__neck_pitch_front_horn", "combined__neck_root_cradle", "combined__neck_yaw_to_pitch_link",
            "combined__neck_pitch_to_head_cradle", "neck_anchor_", "upper__neck_root_M2", "upper__neck_yaw_horn_M2",
            "upper__neck_pitch_horn_M2", "upper__neck_head_M2", "head_root_M3x6", "head_neck_collar")
DROP_ON_APPLY = REPLACED      # head_neck_collar too (owner 2026-12-09: removed; it was screwed to the XM335 yaw-to-pitch link)


def apply(man: dict) -> list[str]:
    """Compose step (into roll-flip): drop the XM335 neck and its connectors / screws, add the core-neck parts of
    records.json, and point the spine chassis at its pocketed STEP (M-hnkamg)."""
    f = ART / "records.json"
    if not f.exists():
        print(f"WARNING neck core: {f.relative_to(ROOT)} missing; run neck_core.py build. The XM335 neck stays.")
        return ["neck core: not built, XM335 neck kept"]
    doc = json.loads(f.read_text())
    recs = doc["parts"]
    before = len(man["parts"])
    gone = [p["name"] for p in man["parts"] if p["name"].startswith(DROP_ON_APPLY)]
    man["parts"] = [p for p in man["parts"] if not p["name"].startswith(DROP_ON_APPLY)]
    have = {p["name"] for p in man["parts"]}
    man["parts"] += [r for r in recs if r["name"] not in have]
    joints = doc.get("joints", [])
    names = {j["name"] for j in joints}
    man["joints"] = [j for j in man["joints"] if j["name"] not in names] + joints
    log = [f"neck core: dropped {len(gone)} XM335-neck parts ({', '.join(sorted(gone)[:6])}...), added {len(recs)} parts "
           f"({before} -> {len(man['parts'])}) and {len(joints)} linkage joints driven by neck_pitch"]
    ch = doc.get("chassis")
    for p in man["parts"]:
        if ch and p["name"] == CHASSIS:
            p.update(ch)
            for k in ("native_step_offset_mm", "placement_offset_mm"):
                p.pop(k, None)
            log.append(f"neck core: {CHASSIS} -> its pocketed STEP {ch['native_step']} ({ch['neck_core']})")
    return log


# ---------------------------------------------------------------------------------------------- measure (built parts)
def built_parts(src=ART):
    """{name: (trimesh, link, kind)} of the built parts (records.json) and the document."""
    doc = json.loads((src / "records.json").read_text())
    out = {}
    for r in doc["parts"]:
        if r["role"] == "compression_limit_sleeves":
            continue
        out[r["name"]] = (F.load_mesh(r["mesh"]), r["owning_link"], LINK_KIND[r["owning_link"]])
    return out, doc


def environment(manifest, own, chassis_mesh=None):
    """{name: (manifold, link, kind)} of the body parts near the neck that stay (native STEP where there is one)."""
    box_lo, box_hi = np.array([-70, -60, 330.0]), np.array([70, 65, 440.0])
    env = {}
    for p in manifest["parts"]:
        if "bounds_mm" not in p:
            continue
        b = np.array(p["bounds_mm"])
        if (b[1] < box_lo).any() or (b[0] > box_hi).any() or p["name"].startswith(REPLACED) or p["name"] in own:
            continue
        if p["owning_link"] not in ("torso", "head") or p["role"] in ("cut_material", "authored_harness"):
            continue
        m = None
        if p["name"] == CHASSIS and chassis_mesh is not None:
            m = mf(chassis_mesh)
        elif p["name"] in STEP_ENV and p.get("native_step") and (ROOT / p["native_step"]).exists():
            try:
                m = mf(step_mesh(ROOT / p["native_step"], tol=0.05))
            except Exception:  # noqa: BLE001
                m = None
        if m is None or m.status() != M.Error.NoError or m.is_empty():
            t = F.load_mesh(p["mesh"])
            m = mf(t)
            if m.status() != M.Error.NoError or m.is_empty():
                m = mf(t.convex_hull)
                env_note.append(f"{p['name']}: convex hull (mesh not closed)")
        env[p["name"]] = (m, p["owning_link"], "static" if p["owning_link"] == "torso" else "head")
    return env


env_note: list = []
STEP_ENV = (CHASSIS,)   # mesh not closed: tessellate its native STEP (cached)


def measure(parts, geo, env, yaw_step=15.0, pitch_step=5.0):
    """Overlap (mm3) and the smallest gap (mm) of every new part against the environment and each other over the pose grid
    (yaw x pitch). Pairs that do not move against each other once."""
    yaws = list(np.arange(YAW_RANGE[0], YAW_RANGE[1] + 0.1, yaw_step))
    ths = list(np.arange(PITCH_RANGE[0], PITCH_RANGE[1] + 0.1, pitch_step)) + [PITCH_RANGE[1]]
    base = {n: (mf(m), link, kind) for n, (m, link, kind) in parts.items()}
    res = {}

    def near(ma, mb):
        a, b = ma.bounding_box(), mb.bounding_box()
        return all(a[i] - 3.0 <= b[i + 3] and b[i] - 3.0 <= a[i + 3] for i in range(3))

    def note(a, bname, ov, gap, pose):
        k = f"{a} x {bname}"
        r = res.setdefault(k, dict(max_overlap_mm3=0.0, min_gap_mm=99.0, worst_pose=None, poses_overlapping=0))
        if ov > 1e-3:
            r["poses_overlapping"] += 1
        if ov > r["max_overlap_mm3"]:
            r["max_overlap_mm3"], r["worst_pose"] = round(ov, 3), pose
        if gap < r["min_gap_mm"]:
            r["min_gap_mm"] = round(gap, 3)
            if ov <= 1e-3:
                r["min_gap_pose"] = pose
    names = list(base)
    first = True
    for yaw in yaws:
        for th in ths:
            posed = {n: (m.transform(pose_T(kind, yaw, th, geo)[:3].tolist()), kind) for n, (m, link, kind) in base.items()}
            envp = {n: (m.transform(pose_T(kind, yaw, th, geo)[:3].tolist()) if kind == "head" else m, kind)
                    for n, (m, link, kind) in env.items()}
            pose = dict(neck_yaw=float(yaw), neck_pitch=float(th))
            for i, a in enumerate(names):
                ma, ka = posed[a]
                pairs = [(b, mb, kb) for b, (mb, kb) in envp.items()] + [(b, posed[b][0], posed[b][1]) for b in names[i + 1:]]
                for bname, mb, kb in pairs:
                    if ka == kb and not first:
                        continue
                    if not near(ma, mb):
                        continue
                    gap = ma.min_gap(mb, 3.0)
                    if gap >= 3.0:
                        continue
                    ov = (ma ^ mb).volume() if gap <= 1e-6 else 0.0
                    note(a, bname, ov, gap, pose)
            first = False
    return res


# ---------------------------------------------------------------------------------------------- render (point splats, orthographic)
def render(parts, geo, env_meshes, out_png, yaw=0.0, theta=0.0, title=""):
    from PIL import Image, ImageDraw
    items = []
    for n, (m, link, kind) in parts.items():
        mm = m.copy().apply_transform(pose_T(kind, yaw, theta, geo))
        col = dict(static=(0.35, 0.38, 0.62), yaw=(0.85, 0.55, 0.2), lift=(0.3, 0.7, 0.9), lift_yaw=(0.9, 0.75, 0.3),
                   fork=(0.55, 0.35, 0.85), fork_idler=(0.6, 0.45, 0.9), head=(0.35, 0.8, 0.45), link=(0.9, 0.3, 0.3))[kind]
        if n.endswith("_case"):
            col = (0.18, 0.18, 0.2)
        items.append((mm, np.array(col), False))
    for n, (mm, col, ghost, on_head) in env_meshes.items():
        items.append((mm.copy().apply_transform(pose_T("head", yaw, theta, geo)) if on_head else mm, col, ghost))
    views = {"side +x": (np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0.]]), ((-60, 65), (335, 480))),
             "back +y": (np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0.]]), ((-75, 75), (335, 480))),
             "front -y": (np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0.]]), ((-75, 75), (335, 480))),
             "top": (np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1.]]), ((-75, 75), (-60, 65)))}
    ims = []
    L = np.array([0.3, 0.5, 0.8])
    L /= np.linalg.norm(L)
    for lab, (R, ((u0, u1), (v0, v1))) in views.items():
        px = 0.2
        W, H = int((u1 - u0) / px), int((v1 - v0) / px)
        img = np.ones((H * W, 3))
        zb = np.full(H * W, -1e9)
        ghost = np.zeros(H * W)
        for m, col, shell in items:
            n = int(min(500000, max(4000, m.area * 12)))
            pts, fi = m.sample(n, return_index=True)
            q = pts @ R.T
            u = ((q[:, 0] - u0) / px).astype(int)
            v = ((v1 - q[:, 1]) / px).astype(int)
            ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
            idx = v[ok] * W + u[ok]
            if shell:
                np.add.at(ghost, idx, 1)
                continue
            if idx.size == 0:
                continue
            d = q[ok, 2]
            sh = 0.35 + 0.65 * np.abs((m.face_normals[fi][ok] @ R.T) @ L)
            o = np.lexsort((d, idx))
            idx, d, sh = idx[o], d[o], sh[o]
            last = np.r_[idx[1:] != idx[:-1], True]
            idx, d, sh = idx[last], d[last], sh[last]
            upd = d > zb[idx]
            zb[idx[upd]] = d[upd]
            img[idx[upd]] = np.clip(col[None] * sh[upd, None], 0, 1)
        a = np.clip(ghost / 8, 0, 0.3)[:, None]
        img = img * (1 - a) + np.array([0.3, 0.45, 0.85]) * a
        im = Image.fromarray((img.reshape(H, W, 3) * 255).astype(np.uint8))
        ImageDraw.Draw(im).text((8, 8), lab, fill=(0, 0, 0))
        ims.append(im)
    Wt = sum(i.width for i in ims) + 10 * len(ims)
    out = Image.new("RGB", (Wt, max(i.height for i in ims) + 24), "white")
    ImageDraw.Draw(out).text((8, 4), title, fill=(0, 0, 0))
    x = 0
    for i in ims:
        out.paste(i, (x, 24))
        x += i.width + 10
    out.save(out_png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--src", default=str(ART), help="folder of a build (records.json + parts)")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--no-measure", action="store_true")
    ap.add_argument("--yaw-step", type=float, default=15.0)
    ap.add_argument("--pitch-step", type=float, default=5.0)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "views").mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / BOM_CONFIG.body_manifest()).read_text())
    parts, doc = built_parts(Path(a.src))
    geo = doc["geometry"]
    kin = kinematics()
    rep = dict(config=P, kinematics=kin,
               summary=dict(servo_deg_range=[min(r["servo_deg"] for r in kin), max(r["servo_deg"] for r in kin)],
                            lift_mm_range=[min(r["lift_mm"] for r in kin), max(r["lift_mm"] for r in kin)],
                            pin_x_drift_mm=[min(r["pin_x_drift_mm"] for r in kin), max(r["pin_x_drift_mm"] for r in kin)],
                            head_per_servo=[min(r["head_per_servo"] for r in kin), max(r["head_per_servo"] for r in kin)],
                            head_Nm_at_limit=[min(r["head_Nm_at_limit"] for r in kin), max(r["head_Nm_at_limit"] for r in kin)],
                            hold_Nm=P["hold_Nm"]),
               part_volumes_mm3={n: round(float(m.volume), 1) for n, (m, l, k) in parts.items()})
    ch = F.load_mesh(doc["chassis"]["mesh"]) if doc.get("chassis") else None
    env = environment(manifest, set(parts), ch)
    print(f"environment: {len(env)} parts", flush=True)
    if not a.no_measure:
        rep["pairs"] = dict(sorted(measure(parts, geo, env, a.yaw_step, a.pitch_step).items(),
                                   key=lambda kv: (-kv[1]["max_overlap_mm3"], kv[1]["min_gap_mm"])))
    rep["env_notes"] = env_note
    (out / "measurements.json").write_text(json.dumps(rep, indent=1, default=float))
    if a.render:
        envm = {}
        for p in manifest["parts"]:
            if p["name"] in env:
                m, link, kind = env[p["name"]]
                shell = p["role"] == "body_shell"
                col = np.array(p.get("color") or [180, 180, 180, 255])[:3] / 255
                envm[p["name"]] = (tm(m), col, shell, kind == "head")
        for lab, yaw, th in (("neutral", 0.0, 0.0), ("pitch+35_yaw+60", 60.0, PITCH_RANGE[1]),
                             ("pitch-30_yaw-60", -60.0, PITCH_RANGE[0])):
            render(parts, geo, envm, out / "views" / f"neck-core-{lab}.png", yaw, th, f"neck core, yaw {yaw:+.0f}, head pitch {th:+.0f}")
    print(json.dumps(rep["summary"], indent=1))
    if "pairs" in rep:
        for k, v in list(rep["pairs"].items())[:70]:
            print(k, v)


if __name__ == "__main__":
    if sys.argv[1:2] == ["build"]:
        build_parts(Path(sys.argv[2]) if len(sys.argv) > 2 else ART)
    else:
        main()
