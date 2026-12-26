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

  .venv/bin/python -B robot/body/components/parts.py build neck

Nothing here accepts or rejects."""
from __future__ import annotations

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
ST3215 = json.loads((ROOT / "robot/actuators/interfaces/standard-parts.json").read_text())["motors"]["ST3215"]
STEP = ROOT / ST3215["step"]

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


# ---------------------------------------------------------------------------------------------- pins and mesh helpers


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
            ("neck_arm_pin_horn", "neck_pitch_arms", (xp, hy + 0.1 + NPm.ARM_T + 3.5, zo), (xp, hy + 0.1 + NPm.ARM_T - 6.5, zo), 10.0,
             "pressed in the horn arm's tip, 3.5 out of its outer face, runs in the collar's horn-side slot"),
            ("neck_arm_pin_idler", "neck_pitch_arm_idler", (xi, ia[0] - 3.0, zo), (xi, ia[0] + 7.0, zo), 10.0,
             "pressed in the idler arm's tip, 3.0 out of its outer face, runs in the collar's idler-side slot")]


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
