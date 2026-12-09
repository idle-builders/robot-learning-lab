"""Neck concept: both ST3215-C047 servos in the torso core, a rigid lift linkage pitches the head (Idle T-v7bxz9).

Owner decisions: ST3215-C047 12 V on neck yaw and pitch (M-s2tdwt, M-qfdxba); both servos in the torso core, the head
holds no servo, head and torso outlines unchanged (M-z9djet); linkage design load = the ST3215 at a 40 % torque limit
(M-kzxmg6). Restarted clean from main on 2026-12-08 (M-eckxsd).

Mechanism (world frame of the body manifest: +x right, -y face side, +z up, mm):
  yaw servo     static in the torso, output on the neck yaw axis (0, 5), horn up; its case runs along +x
  post          neck_yaw link: bolted to the yaw horn, a straight upright post up to the pitch cross pin at z 414
  lifter        slides on the post (keyed by its rectangular section, turns with yaw), carries a thin-section bearing
  collar        holds the bearing's outer race: lifts with the lifter but never turns; two prongs hang down at +-y
  pitch servo   static in the torso beside the yaw servo (-x side), output axis along y; an arm on its horn and one on
                its idler reach the collar prongs and lift them through pins in short x slots (the arm tip's x drift)
  push link     from the lifter's front clevis up to the head crank pin (r_h in front of the pitch axis)
  head U        head link: two cheeks on the cross pin outside the post, a front bridge with the crank pin

  .venv/bin/python -B robot/body/neck-head/neck_core.py [--render] [--out DIR]

Writes DIR/measurements.json (kinematics, torque, overlaps and gaps over the pose grid, in native units) and
DIR/views/*.png. Nothing here accepts or rejects."""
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
sys.path.insert(0, str(ROOT / "robot/body"))
sys.path.insert(0, str(ROOT / "robot/body/bom"))
from checks import bodylib as F  # noqa: E402
from checks.core import step_mesh  # noqa: E402
import bom_config as BOM_CONFIG  # noqa: E402

OUT = ROOT / ".cache/work/neck-head/core"
ST3215 = json.loads((ROOT / "robot/actuators/interfaces/standard-parts.json").read_text())["motors"]["ST3215"]
STEP = ROOT / ST3215["step"]

# ---------------------------------------------------------------- configuration (to the definition's config: once settled)
P = dict(
    yaw_axis=(0.0, 5.0), pitch_z=414.0,
    yaw_floor_z=348.0,            # yaw case bottom (chassis floor top under it)
    yaw_case_dir=+1.0,            # the yaw case runs from the output along +x (+1) or -x (-1)
    pitch_x=-25.5, pitch_z_out=378.0,  # pitch servo output axis (along y) at (x, z); horn on +y
    pitch_horn_y=25.6,            # horn face y (screen: 0 mm3 with the shells, battery, carriers, shoulder screws)
    post_w=8.0, post_d=10.0,     # post section (x by y)
    post_top=422.0,
    flange_r=10.5, flange_t=3.0,
    lift_gap=1.0,                 # flange top to lifter bottom at the lowest lift
    bearing=dict(name="61803-2RS", d=17.0, D=26.0, B=5.0, g=8.0),
    lifter_h=9.0,                 # lifter body height (bearing + shoulders)
    collar_wall=2.5, collar_h=7.4,
    prong_t=3.0, prong_w=7.0, prong_x=-9.0,
    arm_t=4.0, arm_w=9.0, arm_hub_r=10.5,
    pin_d=3.0,
    r_h=10.0,                     # head crank radius (crank pin in front of the pitch axis)
    link_len=13.0, link_w=5.0, link_t=3.0,
    cheek_t=3.0, cheek_gap=1.5, cheek_h=(404.0, 424.0),
    torque_limit=0.40,            # M-kzxmg6
    stall_Nm=2.72,                # ST3215 C047 at 11.1 V (head_torque basis, M-qfdxba)
    hold_Nm=0.072,                # worst head-holding torque about pitch (M-qfdxba)
)
PITCH_RANGE = BOM_CONFIG.joint_range("neck_pitch")
YAW_RANGE = BOM_CONFIG.joint_range("neck_yaw")


# ---------------------------------------------------------------- small solid helpers (manifold3d, world mm)
def box(x0, x1, y0, y1, z0, z1):
    return M.Manifold.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])


def cyl_axis(p0, p1, r, n=48):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    L = float(np.linalg.norm(d))
    c = M.Manifold.cylinder(L, r, r, n)
    z = np.array([0, 0, 1.0])
    u = d / L
    v = np.cross(z, u)
    s, cth = np.linalg.norm(v), float(z @ u)
    if s < 1e-9:
        R = np.eye(3) if cth > 0 else np.diag([1, -1, -1.0])
    else:
        k = v / s
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        R = np.eye(3) + s * K + (1 - cth) * K @ K
    T = np.c_[R, p0]
    return c.transform(T.tolist())


def ring(c, r_in, r_out, z0, z1, n=64):
    o = M.Manifold.cylinder(z1 - z0, r_out, r_out, n).translate([c[0], c[1], z0])
    i = M.Manifold.cylinder(z1 - z0 + 2, r_in, r_in, n).translate([c[0], c[1], z0 - 1])
    return o - i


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


# ---------------------------------------------------------------- the ST3215 (supplier STEP, frame of standard-parts.json)
def servo_frame(out_pt, ex, ey):
    """World transform of the ST3215 frame: its horn face centre (-25.5, 9.6, 0) at out_pt, servo +x along ex, +y along ey."""
    ex, ey = np.asarray(ex, float), np.asarray(ey, float)
    ez = np.cross(ex, ey)
    R = np.c_[ex, ey, ez]
    return Tmat(R, np.asarray(out_pt, float) - R @ np.array([-25.5, 9.6, 0.0]))


def servo_meshes():
    """{member: closed mesh in the servo frame}: case (solids 0-2 unioned with the internals), horn, idler."""
    from build123d import import_step
    sols = list(import_step(str(STEP)).solids())
    out = {}
    for name, idx in (("case", ST3215["case_exterior"]), ("horn", ST3215["members"]["horn"]),
                      ("idler", ST3215["members"]["idler"])):
        ms = []
        for i in idx:
            v, f = sols[i].tessellate(0.05, 0.3)
            t = trimesh.Trimesh(np.array([(p.X, p.Y, p.Z) for p in v]), np.array(f), process=True)
            if t.volume < 0:
                t.invert()
            ms.append(mf(t))
        out[name] = tm(M.Manifold.batch_boolean(ms, M.OpType.Add)) if len(ms) > 1 else tm(ms[0])
    return out


# ---------------------------------------------------------------- kinematics of the lift linkage
def head_crank(theta_deg):
    """Crank pin (y, z) for head pitch theta (rotation about +x; + = chin down). Crank in front of the axis."""
    yc, zc, r = P["yaw_axis"][1], P["pitch_z"], P["r_h"]
    t = math.radians(theta_deg)
    return np.array([yc - r * math.cos(t), zc - r * math.sin(t)])


def lifter_pin_z(theta_deg):
    """Lifter clevis pin height (it moves only along z at y = 5 - r_h) for head pitch theta."""
    cy, cz = head_crank(theta_deg)
    y0 = P["yaw_axis"][1] - P["r_h"]
    return cz - math.sqrt(P["link_len"] ** 2 - (cy - y0) ** 2)


def fork(dz):
    """Pitch servo arm rotation (deg about +y) and pin x for a collar lift dz (0 at head pitch 0)."""
    xp, zp = P["pitch_x"], P["pitch_z_out"]
    xc, zc0 = P["prong_x"], P["pitch_z_out"]          # pins level with the output at head pitch 0
    R = math.hypot(xc - xp, zc0 - zp)
    a0 = math.atan2(zc0 - zp, xc - xp)
    s = (zc0 + dz - zp) / R
    a = math.asin(max(-1.0, min(1.0, s)))
    return math.degrees(a - a0), xp + R * math.cos(a), R


def kinematics():
    rows = []
    z0 = lifter_pin_z(0.0)
    for th in np.linspace(PITCH_RANGE[0], PITCH_RANGE[1], 27):
        dz = lifter_pin_z(th) - z0
        phi, xpin, R = fork(dz)
        rows.append(dict(head_pitch_deg=round(float(th), 2), lift_mm=round(dz, 3), servo_deg=round(phi, 3),
                         pin_x_drift_mm=round(xpin - P["prong_x"], 3)))
    # ratio d(head)/d(servo) and the head torque at the torque limit, by finite differences
    for i in range(len(rows)):
        j0, j1 = max(0, i - 1), min(len(rows) - 1, i + 1)
        dth = rows[j1]["head_pitch_deg"] - rows[j0]["head_pitch_deg"]
        dph = rows[j1]["servo_deg"] - rows[j0]["servo_deg"]
        ratio = abs(dth / dph) if dph else float("inf")
        rows[i]["head_per_servo"] = round(ratio, 3)
        rows[i]["head_Nm_at_limit"] = round(P["torque_limit"] * P["stall_Nm"] / ratio, 3)
    return rows


# ---------------------------------------------------------------- the parts (world neutral: yaw 0, pitch 0, lift 0)
def build(sm):
    ax, ay = P["yaw_axis"]
    parts = {}
    # servos
    s = P["yaw_case_dir"]
    z_h = P["yaw_floor_z"] + 37.81                    # case bottom (servo y -28.21) on the floor -> horn face (y 9.6)
    Ty = servo_frame((ax, ay, z_h), (s, 0, 0), (0, 0, 1))
    Tp = servo_frame((P["pitch_x"], P["pitch_horn_y"], P["pitch_z_out"]), (0, 0, -1), (0, 1, 0))
    for nm, T, link in (("neck_yaw_ST3215", Ty, "torso"), ("neck_pitch_ST3215", Tp, "torso")):
        parts[nm + "_case"] = (sm["case"].copy().apply_transform(T), link, "static")
    parts["neck_yaw_ST3215_horn"] = (sm["horn"].copy().apply_transform(Ty), "neck_yaw", "yaw")
    parts["neck_yaw_ST3215_idler"] = (sm["idler"].copy().apply_transform(Ty), "torso", "static")   # turns, inside the case
    parts["neck_pitch_ST3215_horn"] = (sm["horn"].copy().apply_transform(Tp), "torso", "fork")
    parts["neck_pitch_ST3215_idler"] = (sm["idler"].copy().apply_transform(Tp), "torso", "fork")
    idler_face_y = (Tp @ np.array([-25.5, -27.65, 0, 1]))[1]
    horn_face_y = P["pitch_horn_y"]

    # post (neck_yaw): flange on the horn, upright rectangular post, cross-pin bore at the pitch axis
    w, d = P["post_w"], P["post_d"]
    post = M.Manifold.cylinder(P["flange_t"], P["flange_r"], P["flange_r"], 64).translate([ax, ay, z_h])
    post += box(ax - w / 2, ax + w / 2, ay - d / 2, ay + d / 2, z_h + P["flange_t"] - 0.5, P["post_top"])
    post -= cyl_axis((ax - 20, ay, P["pitch_z"]), (ax + 20, ay, P["pitch_z"]), P["pin_d"] / 2 + 0.05)
    parts["neck_post"] = (tm(post), "neck_yaw", "yaw")

    # lifter (turns with yaw, lifts): bore = post + 0.2, bearing seat, front clevis ear to the push link
    b = P["bearing"]
    lift_min = min(lifter_pin_z(t) for t in np.linspace(PITCH_RANGE[0], PITCH_RANGE[1], 66)) - lifter_pin_z(0.0)
    zl0 = z_h + P["flange_t"] + P["lift_gap"] - lift_min      # lowest lift: lift_gap over the flange
    lif = M.Manifold.cylinder(P["lifter_h"], b["d"] / 2, b["d"] / 2, 64).translate([ax, ay, zl0])
    lif += M.Manifold.cylinder(1.2, b["d"] / 2 + 1.5, b["d"] / 2 + 1.5, 64).translate([ax, ay, zl0])  # shoulder under the bearing
    pin_z0 = lifter_pin_z(0.0)
    ear_y = ay - P["r_h"]
    lif += box(ax - P["link_t"] / 2 - 2.5, ax + P["link_t"] / 2 + 2.5, ear_y - 3.0, ay - d / 2, pin_z0 - 3.5, pin_z0 + 3.0)
    lif -= box(ax - w / 2 - 0.2, ax + w / 2 + 0.2, ay - d / 2 - 0.2, ay + d / 2 + 0.2, zl0 - 1, zl0 + P["lifter_h"] + 1)
    lif -= box(ax - P["link_t"] / 2 - 0.3, ax + P["link_t"] / 2 + 0.3, ear_y - 4, ay - d / 2 - 0.2, pin_z0 - 4, pin_z0 + 4)
    lif -= cyl_axis((ax - 10, ear_y, pin_z0), (ax + 10, ear_y, pin_z0), P["pin_d"] / 2 + 0.05)
    parts["neck_lifter"] = (tm(lif), "neck_yaw", "lift_yaw")
    zb = zl0 + 1.2
    parts["neck_lift_bearing"] = (tm(ring((ax, ay), b["d"] / 2, b["D"] / 2, zb, zb + b["B"])), "neck_yaw", "lift")

    # collar (never turns, lifts): ring round the bearing, two prongs down to the arm pins at +-y
    cr = b["D"] / 2 + P["collar_wall"]
    col = ring((ax, ay), b["D"] / 2 - 1.0, cr, zb - 1.2, zb + b["B"] + 1.2)
    col -= M.Manifold.cylinder(b["B"] + 0.01, b["D"] / 2, b["D"] / 2, 64).translate([ax, ay, zb])
    col = col + ring((ax, ay), b["D"] / 2, cr, zb, zb + b["B"]) if False else col
    pz = P["pitch_z_out"]
    for side, yf in ((+1, horn_face_y - 1.1), (-1, idler_face_y + 1.1)):
        y0, y1 = (yf - P["prong_t"], yf) if side > 0 else (yf, yf + P["prong_t"])
        px = P["prong_x"]
        col += box(px - P["prong_w"] / 2, px + P["prong_w"] / 2, y0, y1, pz - 5.0, zb + b["B"] + 1.2)
        # web from the ring to the prong top
        col += box(px - P["prong_w"] / 2, ax + 4.0, min(y0, ay), max(y1, ay), zb - 1.2, zb + b["B"] + 1.2) - \
            M.Manifold.cylinder(30, b["D"] / 2 - 1.0, b["D"] / 2 - 1.0, 64).translate([ax, ay, zb - 5])
        col -= box(px - 3.5 - P["pin_d"] / 2, px + 3.5 + P["pin_d"] / 2, y0 - 1, y1 + 1, pz - P["pin_d"] / 2 - 0.05,
                   pz + P["pin_d"] / 2 + 0.05)   # x slot for the arm pin's drift
    col -= M.Manifold.cylinder(b["B"] + 0.01, b["D"] / 2, b["D"] / 2, 64).translate([ax, ay, zb])
    parts["neck_collar_lift"] = (tm(col), "torso", "lift")

    # pitch arms (turn about the pitch servo axis): hub on the horn / idler face, out to the pin at the prong
    xp = P["pitch_x"]
    for nm, y0, y1 in (("horn", horn_face_y + 0.1, horn_face_y + 0.1 + P["arm_t"]),
                       ("idler", idler_face_y - 0.1 - P["arm_t"], idler_face_y - 0.1)):
        hub = cyl_axis((xp, y0, pz), (xp, y1, pz), P["arm_hub_r"])
        tip = cyl_axis((P["prong_x"], y0, pz), (P["prong_x"], y1, pz), P["arm_w"] / 2)
        arm = M.Manifold.batch_hull([hub, tip])
        pin_y = (y0 - 1.1 - P["prong_t"], y1) if nm == "horn" else (y0, y1 + 1.1 + P["prong_t"])
        arm += cyl_axis((P["prong_x"], pin_y[0], pz), (P["prong_x"], pin_y[1], pz), P["pin_d"] / 2)
        parts[f"neck_pitch_arm_{nm}"] = (tm(arm), "torso", "fork")

    # push link (planar in the yaw frame)
    parts["neck_push_link"] = (None, "neck_yaw", "link")

    # head U: cheeks on the cross pin outside the post, front bridge with the crank pin lug
    c0 = w / 2 + P["cheek_gap"]
    hu = None
    for sgn in (-1, 1):
        x0, x1 = sorted((ax + sgn * c0, ax + sgn * (c0 + P["cheek_t"])))
        ch = M.Manifold.batch_hull([cyl_axis((x0, ay, P["pitch_z"]), (x1, ay, P["pitch_z"]), 6.0),
                                    box(x0, x1, ay - P["r_h"] - 4.0, ay - P["r_h"] + 2.0, P["cheek_h"][0] + 4, P["cheek_h"][1])])
        hu = ch if hu is None else hu + ch
    hu += box(ax - c0 - P["cheek_t"], ax + c0 + P["cheek_t"], ay - P["r_h"] - 6.0, ay - P["r_h"] - 3.0,
              P["cheek_h"][0] + 4, P["cheek_h"][1])
    hu += cyl_axis((ax - c0, ay - P["r_h"], P["pitch_z"]), (ax + c0, ay - P["r_h"], P["pitch_z"]), P["pin_d"] / 2)
    hu -= cyl_axis((ax - 30, ay, P["pitch_z"]), (ax + 30, ay, P["pitch_z"]), P["pin_d"] / 2 + 0.05)
    parts["neck_head_u"] = (tm(hu), "head", "head")
    parts["neck_cross_pin"] = (tm(cyl_axis((ax - c0 - P["cheek_t"], ay, P["pitch_z"]),
                                           (ax + c0 + P["cheek_t"], ay, P["pitch_z"]), P["pin_d"] / 2)), "head", "head")
    geo = dict(z_h=z_h, zl0=zl0, pin_z0=pin_z0, ear_y=ear_y, Ty=Ty, Tp=Tp, horn_face_y=horn_face_y,
               idler_face_y=idler_face_y)
    return parts, geo


def push_link_mesh(geo, theta):
    ax, ay = P["yaw_axis"]
    cy, cz = head_crank(theta)
    zl = lifter_pin_z(theta)
    a = np.array([ax, geo["ear_y"], zl])
    bpt = np.array([ax, cy, cz])
    t = P["link_t"] / 2
    l = M.Manifold.batch_hull([cyl_axis(a - [t, 0, 0], a + [t, 0, 0], P["link_w"] / 2),
                               cyl_axis(bpt - [t, 0, 0], bpt + [t, 0, 0], P["link_w"] / 2)])
    for p in (a, bpt):
        l -= cyl_axis(p - [5, 0, 0], p + [5, 0, 0], P["pin_d"] / 2 + 0.05)
    return tm(l)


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
    if kind == "fork":
        phi, _, _ = fork(dz)
        return rot((0, 1, 0), phi, (P["pitch_x"], 0, P["pitch_z_out"]))
    if kind == "link":
        return Ry
    raise KeyError(kind)


# ---------------------------------------------------------------- the environment (body parts that stay)
REPLACED = ("upper__neck_yaw_case_XM335", "upper__neck_pitch_case_XM335", "upper__neck_yaw_front_horn",
            "upper__neck_pitch_front_horn", "combined__neck_root_cradle", "combined__neck_yaw_to_pitch_link",
            "combined__neck_pitch_to_head_cradle", "neck_anchor_M3x8", "upper__neck_root_M2", "upper__neck_yaw_horn_M2",
            "upper__neck_pitch_horn_M2", "upper__neck_head_M2", "head_root_M3x6", "head_neck_collar")


def environment(manifest):
    """{name: (manifold, link, kind)} of the body parts near the neck that stay (native STEP where there is one)."""
    box_lo, box_hi = np.array([-70, -60, 330.0]), np.array([70, 65, 440.0])
    env = {}
    for p in manifest["parts"]:
        b = np.array(p["bounds_mm"])
        if (b[1] < box_lo).any() or (b[0] > box_hi).any() or p["name"].startswith(REPLACED):
            continue
        if p["owning_link"] not in ("torso", "head") or p["role"] in ("cut_material", "authored_harness"):
            continue
        m = None
        if p["name"] in STEP_ENV and p.get("native_step") and (ROOT / p["native_step"]).exists():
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
STEP_ENV = ("combined__stage1_center_torso_spine_chassis",)   # mesh not closed: tessellate its native STEP (cached)


def measure(parts, geo, env):
    """Overlap (mm3) and the smallest gap (mm) of every moving / new part against the environment and each other over the
    pose grid (yaw x pitch). Static-vs-static pairs once."""
    yaws = list(np.arange(YAW_RANGE[0], YAW_RANGE[1] + 0.1, 15.0))
    ths = list(np.arange(PITCH_RANGE[0], PITCH_RANGE[1] + 0.1, 5.0)) + [PITCH_RANGE[1]]
    base = {n: (mf(m) if m is not None else None, link, kind) for n, (m, link, kind) in parts.items()}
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
    for yaw in yaws:
        for th in ths:
            posed = {}
            for n, (m, link, kind) in base.items():
                if n == "neck_push_link":
                    m = mf(push_link_mesh(geo, th))
                posed[n] = (m.transform(pose_T(kind, yaw, th, geo)[:3].tolist()), kind)
            envp = {n: (m.transform(pose_T(kind, yaw, th, geo)[:3].tolist()) if kind == "head" else m, kind)
                    for n, (m, link, kind) in env.items()}
            pose = dict(neck_yaw=float(yaw), neck_pitch=float(th))
            for i, a in enumerate(names):
                ma, ka = posed[a]
                for bname, (mb, kb) in envp.items():
                    if ka == "static" and (yaw, th) != (yaws[0], ths[0]):
                        continue
                    if kb == "head" and ka == "head":
                        continue
                    if not near(ma, mb):
                        continue
                    gap = ma.min_gap(mb, 3.0)
                    if gap >= 3.0:
                        continue
                    ov = (ma ^ mb).volume() if gap <= 1e-6 else 0.0
                    note(a, bname, ov, gap, pose)
                for bname in names[i + 1:]:
                    mb, kb = posed[bname]
                    if ka == kb and ka in ("static",):
                        if (yaw, th) != (yaws[0], ths[0]):
                            continue
                    if not near(ma, mb):
                        continue
                    gap = ma.min_gap(mb, 3.0)
                    if gap >= 3.0:
                        continue
                    ov = (ma ^ mb).volume() if gap <= 1e-6 else 0.0
                    note(a, bname, ov, gap, pose)
    return res


# ---------------------------------------------------------------- render (point splats, orthographic)
def render(parts, geo, env_meshes, out_png, yaw=0.0, theta=0.0, title=""):
    from PIL import Image, ImageDraw
    items = []
    for n, (m, link, kind) in parts.items():
        if n == "neck_push_link":
            m = push_link_mesh(geo, theta)
        mm = m.copy().apply_transform(pose_T(kind, yaw, theta, geo))
        col = dict(static=(0.25, 0.27, 0.32), yaw=(0.85, 0.55, 0.2), lift=(0.3, 0.7, 0.9), lift_yaw=(0.9, 0.75, 0.3),
                   fork=(0.55, 0.35, 0.85), head=(0.35, 0.8, 0.45), link=(0.9, 0.3, 0.3))[kind]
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
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--no-measure", action="store_true")
    ap.add_argument("--screen", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "views").mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / BOM_CONFIG.body_manifest()).read_text())
    sm = servo_meshes()
    parts, geo = build(sm)
    kin = kinematics()
    rep = dict(config=P, kinematics=kin,
               summary=dict(servo_deg_range=[min(r["servo_deg"] for r in kin), max(r["servo_deg"] for r in kin)],
                            lift_mm_range=[min(r["lift_mm"] for r in kin), max(r["lift_mm"] for r in kin)],
                            pin_x_drift_mm=[min(r["pin_x_drift_mm"] for r in kin), max(r["pin_x_drift_mm"] for r in kin)],
                            head_per_servo=[min(r["head_per_servo"] for r in kin), max(r["head_per_servo"] for r in kin)],
                            head_Nm_at_limit=[min(r["head_Nm_at_limit"] for r in kin), max(r["head_Nm_at_limit"] for r in kin)],
                            hold_Nm=P["hold_Nm"]),
               part_volumes_mm3={n: round(float(m.volume), 1) for n, (m, l, k) in parts.items() if m is not None},
               geometry={k: (v if not isinstance(v, np.ndarray) else None) for k, v in geo.items()})
    import time
    t0 = time.time()
    env = environment(manifest)
    print(f"environment: {len(env)} parts, {time.time() - t0:.0f} s", flush=True)
    if a.screen:
        screen_pitch(sm, env, out)
        return
    if not a.no_measure:
        rep["pairs"] = dict(sorted(measure(parts, geo, env).items(), key=lambda kv: (-kv[1]["max_overlap_mm3"], kv[1]["min_gap_mm"])))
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
        envm2 = envm
        for lab, yaw, th in (("neutral", 0.0, 0.0), ("pitch+35_yaw+60", 60.0, PITCH_RANGE[1]),
                             ("pitch-30_yaw-60", -60.0, PITCH_RANGE[0])):
            render(parts, geo, {n: v for n, v in envm2.items()}, out / "views" / f"neck-core-{lab}.png", yaw, th,
                   f"neck core concept, yaw {yaw:+.0f}, head pitch {th:+.0f}")
    print(json.dumps(rep["summary"], indent=1))
    if "pairs" in rep:
        for k, v in list(rep["pairs"].items())[:40]:
            print(k, v)



# ---------------------------------------------------------------- layout screen of the pitch servo (internal ranking)
def screen_pitch(sm, env, out):
    """Pitch servo case + horn + idler + both arms (at the servo-angle extremes and 0) against the static environment
    for a grid of placements. Hard: everything but the spine chassis (its pocket is a Torso change, reported apart)."""
    import itertools
    rows = []
    kin = kinematics()
    phis = (min(r["servo_deg"] for r in kin), 0.0, max(r["servo_deg"] for r in kin))
    stat = {n: m for n, (m, link, kind) in env.items() if kind == "static"}
    for orient, xp, zp, yh in itertools.product((-1, +1), (-28.5, -27.0, -25.5), (350.0, 352.5, 355.0, 374.0, 376.0, 378.0),
                                                 (21.6, 23.6, 25.6)):
        if (orient < 0) != (zp > 365):
            continue                     # output on top (case below): z 374-378; output at the bottom: z 350-355
        P.update(pitch_x=xp, pitch_z_out=zp, pitch_horn_y=yh)
        ex = (0, 0, orient)
        Tp = servo_frame((xp, yh, zp), ex, (0, 1, 0))
        solids = [mf(sm["case"].copy().apply_transform(Tp))]
        rotating = [mf(sm["horn"].copy().apply_transform(Tp)), mf(sm["idler"].copy().apply_transform(Tp))]
        idler_face_y = (Tp @ np.array([-25.5, -27.65, 0, 1]))[1]
        for y0, y1 in ((yh + 0.1, yh + 4.1), (idler_face_y - 4.1, idler_face_y - 0.1)):
            hub = cyl_axis((xp, y0, zp), (xp, y1, zp), 10.5)
            tip = cyl_axis((P["prong_x"], y0, zp), (P["prong_x"], y1, zp), 4.5)
            rotating.append(M.Manifold.batch_hull([hub, tip]))
        for phi in phis:
            T = rot((0, 1, 0), phi, (xp, 0, zp))[:3].tolist()
            solids += [r.transform(T) for r in rotating]
        hard, chassis, worst = 0.0, 0.0, {}
        for n, em in stat.items():
            for s_ in solids:
                if s_.min_gap(em, 0.5) > 0.4:
                    continue
                v = (s_ ^ em).volume()
                if v <= 1e-6:
                    continue
                if n.startswith("combined__stage1_center_torso_spine_chassis"):
                    chassis += v
                else:
                    hard += v
                    worst[n] = max(worst.get(n, 0.0), v)
        rows.append(dict(output="top" if orient < 0 else "bottom", x=xp, z=zp, horn_y=yh, hard_overlap_mm3=round(hard, 1),
                         chassis_overlap_mm3=round(chassis, 1),
                         worst=sorted(((round(v, 1), n) for n, v in worst.items()), reverse=True)[:4]))
        print(rows[-1], flush=True)
    rows.sort(key=lambda r: (r["hard_overlap_mm3"], r["chassis_overlap_mm3"]))
    (out / "pitch_screen.json").write_text(json.dumps(rows, indent=1))
    return rows


# ---------------------------------------------------------------- generator output and manifest compose (concept parts)
ART = ROOT / "artifacts/robot/body/neck-head/core"
PRINTED = {"neck_post", "neck_lifter", "neck_collar_lift", "neck_pitch_arm_horn", "neck_pitch_arm_idler", "neck_push_link",
           "neck_head_u"}
COLORS = {"case": [64, 72, 82, 255], "horn": [230, 168, 52, 255], "printed_yaw": [28, 164, 142, 255],
          "printed_head": [212, 134, 52, 255], "printed_torso": [110, 120, 200, 255], "steel": [170, 172, 176, 255]}


# the linkage between the two neck joints rides on links of its own, driven by neck_pitch (manifest joints with driven_by
# tables, posed by the dashboard (infra/dashboard/ui/cad-motion.js) and the checks (checks.bodylib.Body.link_T))
LINKAGE_LINK = {"neck_pitch_ST3215_horn": "neck_pitch_arms", "neck_pitch_ST3215_idler": "neck_pitch_arms",
                "neck_pitch_arm_horn": "neck_pitch_arms", "neck_pitch_arm_idler": "neck_pitch_arms",
                "neck_collar_lift": "neck_lift", "neck_lifter": "neck_lifter", "neck_lift_bearing": "neck_lifter",
                "neck_push_link": "neck_push_link"}


def linkage_joints(geo, step=1.0):
    """Manifest joints of the linkage links: each driven by neck_pitch through a table [head pitch deg, value] from the
    kinematics (value: deg for a revolute joint, mm along the axis for a prismatic one)."""
    ax, ay = P["yaw_axis"]
    lo, hi = PITCH_RANGE
    ths = sorted(set(np.round(np.arange(lo, hi + 1e-9, step), 6).tolist()) | {float(lo), float(hi)})
    z0 = lifter_pin_z(0.0)

    def link_angle(th):
        cy, cz = head_crank(th)
        return math.degrees(math.atan2(cz - lifter_pin_z(th), cy - geo["ear_y"]))
    a0 = link_angle(0.0)
    lift = [[t, round(lifter_pin_z(t) - z0, 4)] for t in ths]
    arms = [[t, round(fork(lifter_pin_z(t) - z0)[0], 4)] for t in ths]
    link = [[t, round(link_angle(t) - a0, 4)] for t in ths]
    note = "neck_core.py (T-v7bxz9): linkage driven by the head pitch"

    def J(name, parent, typ, origin, axis, table, units):
        return dict(name=name, parent=parent, child=name, type=typ, origin_world_mm=[round(float(v), 4) for v in origin],
                    axis_world_neutral=list(axis), driven_by=dict(dof="neck_pitch", table_deg=table, value_units=units),
                    neck_core=note)
    return [J("neck_pitch_arms", "torso", "revolute", (P["pitch_x"], 0.0, P["pitch_z_out"]), (0.0, 1.0, 0.0), arms, "deg"),
            J("neck_lift", "torso", "prismatic", (ax, ay, geo["pin_z0"]), (0.0, 0.0, 1.0), lift, "mm"),
            J("neck_lifter", "neck_yaw", "prismatic", (ax, ay, geo["pin_z0"]), (0.0, 0.0, 1.0), lift, "mm"),
            J("neck_push_link", "neck_lifter", "revolute", (ax, geo["ear_y"], geo["pin_z0"]), (1.0, 0.0, 0.0), link, "deg")]


def build_parts():
    """Write every concept part as a closed mesh (npz) + records.json (manifest entries and the linkage joints) to ART."""
    sm = servo_meshes()
    parts, geo = build(sm)
    (ART / "parts").mkdir(parents=True, exist_ok=True)
    rho = BOM_CONFIG.density_g_mm3("Bambu PAHT-CF")
    steel = BOM_CONFIG.density_g_mm3("Steel 304 sleeve")
    recs = []
    for n, (m, link, kind) in parts.items():
        if n == "neck_push_link":
            m = push_link_mesh(geo, 0.0)
        f = ART / "parts" / f"{n}.npz"
        np.savez_compressed(f, vertices=np.asarray(m.vertices), faces=np.asarray(m.faces))
        if n.endswith("_case"):
            role, col, mass = "actuator", COLORS["case"], 0.055
        elif n.endswith(("_horn", "_idler")) and "ST3215" in n:
            role, col, mass = "output_horn", COLORS["horn"], 0.0
        elif n in PRINTED:
            role = "printed_structural_connector"
            col = COLORS["printed_head"] if link == "head" else COLORS["printed_yaw"] if link == "neck_yaw" else COLORS["printed_torso"]
            mass = abs(m.volume) * rho / 1000.0            # g -> kg
        else:
            role, col, mass = "standard_nominal", COLORS["steel"], abs(m.volume) * steel / 1000.0
        link = LINKAGE_LINK.get(n, link)
        recs.append(dict(name=n, owning_link=link, role=role, mesh=str(f.relative_to(ROOT)), mesh_units="mm",
                         bounds_mm=[np.round(m.bounds[0], 3).tolist(), np.round(m.bounds[1], 3).tolist()], color=col,
                         mass_kg=round(float(mass), 6), display_group="mechanism", display_groups=["mechanism"],
                         overlay_id="actuators_and_hardware", parent_assembly="complete_fdm_ape_body_assembly",
                         inspection_reference=False, neck_core=f"concept part, motion {kind} (neck_core.py, T-v7bxz9)"))
    (ART / "records.json").write_text(json.dumps(dict(source="robot/body/neck-head/neck_core.py build", parts=recs,
                                                      joints=linkage_joints(geo)), indent=1))
    print(f"neck core: {len(recs)} parts written to {ART.relative_to(ROOT)}")


DROP_ON_APPLY = REPLACED      # head_neck_collar too (owner 2026-12-09: removed; it was screwed to the XM335 yaw-to-pitch link)


def apply(man: dict) -> list[str]:
    """Compose step (into roll-flip): drop the XM335 neck and its connectors / screws, add the concept parts of records.json."""
    f = ART / "records.json"
    if not f.exists():
        print(f"WARNING neck core: {f.relative_to(ROOT)} missing; run neck_core.py build. The XM335 neck stays.")
        return ["neck core: not built, XM335 neck kept"]
    recs = json.loads(f.read_text())["parts"]
    before = len(man["parts"])
    gone = [p["name"] for p in man["parts"] if p["name"].startswith(DROP_ON_APPLY)]
    man["parts"] = [p for p in man["parts"] if not p["name"].startswith(DROP_ON_APPLY)]
    have = {p["name"] for p in man["parts"]}
    man["parts"] += [r for r in recs if r["name"] not in have]
    joints = json.loads(f.read_text()).get("joints", [])
    names = {j["name"] for j in joints}
    man["joints"] = [j for j in man["joints"] if j["name"] not in names] + joints
    return [f"neck core: dropped {len(gone)} XM335-neck parts ({', '.join(sorted(gone)[:6])}...), added {len(recs)} concept parts "
            f"({before} -> {len(man['parts'])}) and {len(joints)} linkage joints driven by neck_pitch"]


if __name__ == "__main__":
    if sys.argv[1:2] == ["build"]:
        build_parts()
    else:
        main()
