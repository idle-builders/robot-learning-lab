"""Hand concepts for APE0 (T-zv3tby, owner 2026-12-07): a round three-finger hand (two fingers + an opposing thumb) closed by
ONE servo, in three drive variants, at concept fidelity (outer form, servo, the mechanism's main members; no screws, no
clearances, no print detail). Built to compare look, size, mass and the load path before one is designed in detail.

Look (all three, design kit section 2):
  palm     one superellipse sweep (design_kit.shell.Sweep) from the arm-shell's wrist station (arm_shell.STATIONS "wrist",
           inset 0.8 mm, 0.3 under the forearm covers) down to a domed knuckle end; the palm faces medially (-x) like a
           hanging ape hand; wall PALM_WALL, a deck at the top carries today's 4 wrist bores (stage4_y.PALM_HOLES)
  fingers  two fingers on the lateral knuckle line (y +-FINGER_Y), one thumb on the medial side, each two phalanges;
           every phalanx is the hull of two ellipsoids of revolution about its hinge axis (y), so each joint end is a
           surface of revolution about its own axis (kit: design about the joint axes); fingers curl to -x, the thumb to +x
  fist     fingers MCP 90 / PIP 95 deg; the backs of the proximal phalanges are the knuckle-walking pad, and flexion
           loads end on a hard stop (fingertips on the palm), not on the drive

Drives (one servo each, Feetech STS3032 micro serial-bus, 6 V, on the Feetech bus through a 6 V buck; servo survey
2026-12-07, dimensions from shop pages, ears and shaft offset ASSUMED until a Feetech drawing is read):
  A palm-gear     servo lies in the palm; a spur train (output gear -> finger shaft; output -> idler -> thumb shaft)
                  turns all three together, rigidly coupled; distal phalanges coupled to the proximal ones
  B fore-tendon   servo stands in the forearm; a spool pulls one Dyneema tendon down past the wrist deck into the palm,
                  where a whiffletree (seesaw bars) splits it to the thumb and the two fingers; return by torsion springs;
                  adaptive (each finger stops on its own contact, the others keep closing)
  C fore-rod      servo stands in the forearm; a horn arm pushes a rod down past the wrist deck to a crosshead in the
                  palm, which drives the three MCP cranks through short links (thumb through a reversing bellcrank);
                  rigidly coupled

Run: .venv/bin/python -B robot/body/hand/concepts.py [views|report]  (writes .cache/work/hand-concepts/)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import trimesh
import manifold3d as m3d

ROOT = Path(__file__).resolve().parents[3]
for p in ("robot/body", "robot/body/bom", "robot/body/arm", "robot/body/fastening"):
    sys.path.insert(0, str(ROOT / p))
from design_kit import shell as K  # noqa: E402

OUT = ROOT / ".cache/work/hand-concepts"
MANIFEST = ROOT / "artifacts/robot/body/hip-shell/hip-section/assembly-parts-pelvis-core.json"
DENSITY = 1.06e-3                       # g/mm3, Bambu PAHT-CF (robot/body/checks/data/materials.json)
ELBOW = np.array([138.0, -3.0, 219.7638])   # elbow axis point (axis along x), for the arm inertia figure

# ---------------------------------------------------------------------------------------------- servo (concept)
# Feetech STS3032: 23.2 x 12.1 x 28.5 mm (L x W x H incl. the output spline), 20 g, 6 V, stall 4.5 kg cm (0.44 N m),
# rated 1.5 kg cm (0.147 N m), 0.09 s / 60 deg, 12-bit magnetic encoder (shop pages, 2026-12-07). ASSUMED: ears 32 mm over
# L, 2.5 thick, 17 mm up H; shaft 5.9 mm from one L end; body H 24.6 + spline 3.9.
SERVO = dict(L=23.2, W=12.1, H=24.6, spline=3.9, ears=32.0, ear_t=2.5, ear_h=17.0, shaft_from_end=5.9, mass=20.0,
             stall_Nm=0.44, rated_Nm=0.147, name="Feetech STS3032 (6 V, via a 6 V buck on the Feetech bus)")

# ---------------------------------------------------------------------------------------------- palm
WRIST_Z = 138.71                        # palm top face that meets stage 4's floor (stage4_y.PALM_Z - 0.05)
PALM_TOP_Z = 141.0                      # the skin rises around stage 4's floor to 0.3 under the forearm covers (141.3)
PALM_WALL = 1.8
DECK_T = 4.0                            # wrist deck under stage 4: carries the 4 wrist sleeves
PALM_HOLES = [(128.0, -3.0), (128.0, 5.0), (135.0, -3.0), (135.0, 5.0)]
# stations bottom -> top; up = -z so the dome cap sits below the first station. Frame: U = +x (lateral), V = +y (back).
#                name         centre                     tilt  +x     -x     +y     -y     n
PALM_ST = (("knuckle",  (132.5, -1.5, 114.0),     0.0, 13.0,  13.0,  21.5,  21.5,  2.6),
           ("palm",     (132.6, -1.6, 124.0),     0.0, 14.6,  15.4,  23.0,  23.0,  2.6),
           ("flare",    (132.8, -2.0, 133.0),     0.0, 16.4,  19.6,  25.6,  24.6,  2.7),
           ("wrist",    (133.0, -2.5, PALM_TOP_Z), 0.0, 18.48, 24.63, 28.61, 26.38, 2.77))   # arm wrist station - 0.8
PALM_CAP = dict(z_top=-104.0, p=2.2, p_y=2.6)   # the paw end: a dome to z 104 around the finger pins; the fingers fold into it
KNUCKLE_TOP = 125.0
GROOVE_X, GROOVE_TOP = 124.0, 133.0      # the medial wall stays solid higher up: the curled fingertips rest in grooves there                     # below this the paw end is solid (fins + pin bosses), the slots cut from it

# ---------------------------------------------------------------------------------------------- fingers
# Two fingers on the lateral knuckle line, the thumb on the medial one, all hinged about y and curling under the palm toward
# each other: the thumb closes between the two fingers (it runs in its own y band), so each finger and the thumb sits in a
# fork of the knuckle block (4 fins: outer front, inner front, inner back, outer back), each on its own steel pin.
THUMB_HALF_W = 4.0
SLOT_GAP = 0.6                          # moving part to fin, per side (concept; kit: 0.1 seated / 1.5-2 moving bodies)
FIN_T = 1.6
_ty = -1.5                              # thumb band centre
_in = _ty - THUMB_HALF_W - SLOT_GAP     # inner front fin's back face
FINGER_HALF_W = 6.0
FINGER_YS = (_in - FIN_T - SLOT_GAP - FINGER_HALF_W, -_in + 2 * _ty + FIN_T + SLOT_GAP + FINGER_HALF_W)
FINS = ((FINGER_YS[0] - FINGER_HALF_W - SLOT_GAP - FIN_T, FINGER_YS[0] - FINGER_HALF_W - SLOT_GAP),
        (_in - FIN_T, _in), (2 * _ty - _in, 2 * _ty - _in + FIN_T),
        (FINGER_YS[1] + FINGER_HALF_W + SLOT_GAP, FINGER_YS[1] + FINGER_HALF_W + SLOT_GAP + FIN_T))
FINGER = dict(mcp=(139.0, 110.0), seg=(20.0, 14.0), half_w=(FINGER_HALF_W, 5.6), half_t=(6.2, 5.6), sense=-1.0)  # to -x
THUMB = dict(mcp=(125.0, 112.0), seg=(11.0, 8.5), half_w=(THUMB_HALF_W, 3.6), half_t=(5.0, 4.5), sense=+1.0)    # to +x
POSES = {"open": dict(finger=(8.0, 14.0), thumb=(12.0, 10.0)),
         "fist": dict(finger=(90.0, 90.0), thumb=(90.0, 65.0))}   # fist: the fingers wrap the paw end, the thumb tucks in
FLEX_ARM = 4.5                          # tendon / flexor offset from the hinge axis (mm), on the flexor side


# ---------------------------------------------------------------------------------------------- mesh helpers
def mf(t: trimesh.Trimesh) -> m3d.Manifold:
    return K.to_manifold(t)


def tm(m: m3d.Manifold) -> trimesh.Trimesh:
    return K.to_trimesh(m)


def ellipsoid(c, r, seg=40):
    return m3d.Manifold.sphere(1.0, seg).scale(tuple(float(x) for x in r)).translate(tuple(float(x) for x in c))


def hull(*ms):
    return m3d.Manifold.batch_hull(list(ms))


def cyl(p0, p1, r, seg=32):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0; L = float(np.linalg.norm(d))
    c = m3d.Manifold.cylinder(L, r, r, seg)
    z = np.array([0.0, 0.0, 1.0]); a = d / L
    v = np.cross(z, a); s = np.linalg.norm(v); cth = float(z @ a)
    if s < 1e-9:
        R = np.eye(3) if cth > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + vx + vx @ vx * ((1 - cth) / s ** 2)
    M = np.c_[R, p0]
    return c.transform(M.tolist())


def box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return m3d.Manifold.cube(tuple(hi - lo)).translate(tuple(lo))


def vol(m: m3d.Manifold) -> float:
    return float(m.volume())


# ---------------------------------------------------------------------------------------------- the parts
def palm_sweep():
    return K.Sweep(PALM_ST, tilt_axis=(0.0, 0.0, -1.0), up=(0.0, 0.0, -1.0), u_ref=(1.0, 0.0, 0.0), cap=PALM_CAP,
                   wall=PALM_WALL)


def knuckle_block(outer):
    """The paw end below KNUCKLE_TOP, solid: the slots cut from it by the finger motion leave the fins that carry the pins."""
    return outer ^ (box((0, -100, 0), (300, 100, KNUCKLE_TOP)) + box((0, -100, 0), (GROOVE_X, 100, GROOVE_TOP)))


def swept(pose_from="open", pose_to="fist", n=14, grow=SLOT_GAP):
    """Union of every phalanx (grown by `grow`) over the close motion: what the palm and the knuckle block must leave free."""
    A, B = POSES[pose_from], POSES[pose_to]
    acc = None
    for t in np.linspace(0.0, 1.0, n):
        ang = {k: tuple((1 - t) * np.array(A[k]) + t * np.array(B[k])) for k in A}
        for tag, y, spec, a in (("f0", FINGER_YS[0], FINGER, ang["finger"]), ("f1", FINGER_YS[1], FINGER, ang["finger"]),
                                ("t", _ty, THUMB, ang["thumb"])):
            sol, _, _ = chain(None, spec, a, y, grow=grow)
            for m in sol:
                acc = m if acc is None else acc + m
    return acc


def palm():
    """Palm skin + wrist deck with the 4 wrist bores + the knuckle block; the top is open above the deck (stage 4's floor
    sits in it). Returns (palm solid, palm outer form, volume the finger motion cut from skin + block, mm3)."""
    outer, inner = palm_sweep().master()
    o, i = mf(outer), mf(inner)
    o = o - box((0, -100, PALM_TOP_Z), (300, 100, 400))          # open top at the wrist station
    skin = o - i
    deck = o ^ box((0, -100, WRIST_Z - DECK_T), (300, 100, WRIST_Z))
    kb = knuckle_block(o)
    p = skin + deck + kb
    sw = swept()
    cut = vol((skin + deck) ^ sw)                                  # the palm skin itself is not cut when this is 0
    p = p - sw
    for x, y in PALM_HOLES:
        p = p - cyl((x, y, WRIST_Z - DECK_T - 1), (x, y, WRIST_Z + 1), 2.25, 24)
    for (x, z) in (FINGER["mcp"], THUMB["mcp"]):                 # steel pins (3 mm), through the paw end
        p = p - cyl((x, -40, z), (x, 40, z), 1.55, 20)
    return p, o, cut


def chain(base, spec, angles, y, grow=0.0):
    """Phalanx solids, hinge centres and flexor-path points for one finger at the given joint angles (deg)."""
    x0, z0 = spec["mcp"]; s = spec["sense"]
    P = [np.array([x0, y, z0])]; th = 0.0; dirs = []
    for L, a in zip(spec["seg"], angles):
        th += np.radians(a)
        d = np.array([s * np.sin(th), 0.0, -np.cos(th)]); dirs.append(d)
        P.append(P[-1] + L * d)
    solids = []
    for k in range(2):
        w, t = spec["half_w"][k], spec["half_t"][k]
        w0 = w if k == 0 else w - 0.6
        t1 = spec["half_t"][k + 1] if k == 0 else t * 0.85
        w1 = spec["half_w"][k + 1] if k == 0 else w * 0.85
        g = grow
        solids.append(hull(ellipsoid(P[k], (t + g, w0 + g, t + g)), ellipsoid(P[k + 1], (t1 + g, w1 + g, t1 + g))))
    flex = []                                                     # flexor-side points (tendon / tip path)
    for k, d in enumerate(dirs):
        nrm = np.array([s * np.cos(np.radians(sum(angles[:k + 1]))), 0.0, np.sin(np.radians(sum(angles[:k + 1])))])
        nrm = -nrm if (nrm[0] * s) < 0 else nrm                  # toward the side the finger curls to
        for f in (0.15, 0.85):
            flex.append(P[k] + f * (P[k + 1] - P[k]) + FLEX_ARM * nrm * (1 if k == 0 else 0.9))
    return solids, P, flex


def hand_fingers(pose):
    a = POSES[pose]
    out = {}
    for tag, y in (("finger_front", FINGER_YS[0]), ("finger_back", FINGER_YS[1])):
        out[tag] = chain(None, FINGER, a["finger"], y)
    out["thumb"] = chain(None, THUMB, a["thumb"], _ty)
    return out


def servo_solid(centre, ax_L, ax_W, ax_H, shaft_end=+1):
    """Servo case + ears + output spline; returns (solid, shaft point on the spline top, shaft axis)."""
    c = np.asarray(centre, float); eL, eW, eH = (np.asarray(v, float) for v in (ax_L, ax_W, ax_H))
    S = SERVO
    R = np.c_[eL, eW, eH]

    def blk(lo, hi):
        b = box(lo, hi)
        M = np.c_[R, c]
        return b.transform(M.tolist())
    body = blk((-S["L"] / 2, -S["W"] / 2, -S["H"] / 2), (S["L"] / 2, S["W"] / 2, S["H"] / 2))
    eh = -S["H"] / 2 + S["ear_h"]
    ears = blk((-S["ears"] / 2, -S["W"] / 2, eh - S["ear_t"]), (S["ears"] / 2, S["W"] / 2, eh))
    sx = shaft_end * (S["L"] / 2 - S["shaft_from_end"])
    p_top = c + sx * eL + (S["H"] / 2) * eH
    spl = cyl(p_top, p_top + S["spline"] * eH, 2.9, 24)
    return body + ears + spl, p_top + S["spline"] * eH, eH


def poly_tube(pts, r=0.55):
    m = None
    for a, b in zip(pts[:-1], pts[1:]):
        if np.linalg.norm(np.asarray(b) - np.asarray(a)) < 1e-6:
            continue
        c = cyl(a, b, r, 12) + m3d.Manifold.sphere(r, 12).translate(tuple(float(v) for v in b))
        m = c if m is None else m + c
    return m


# ---------------------------------------------------------------------------------------------- the three drives
FORE_SERVO_C = np.array([130.0, -3.0, 166.0])   # stands in the forearm: L along z, W along y, output +x, shaft at the top
CRANK_R = 5.0                                    # crank pins on the knuckles, on the dorsal side at open
PLATE_X = (120.5, 143.0)                         # the push plate spans all three bands; links at x 141.5 (fingers), 122 (thumb)
PLATE_T = 3.0
LINK_X = dict(finger=141.5, thumb=122.0)
PLATE_Z_OPEN = 130.0                             # plate underside at open; the links are sized here


CRANK_PHASE = -40.0                              # crank pin direction at open: 40 deg up from dorsal, inside the paw end


def crank_pin(spec, y, phi):
    x0, z0 = spec["mcp"]; s = spec["sense"]; f = np.radians(phi + CRANK_PHASE)
    return np.array([x0 - s * CRANK_R * np.cos(f), y, z0 - CRANK_R * np.sin(f)])


def linkage(pose, fingers, dz=0.0):
    """Push plate + 3 links to the knuckle cranks: the plate moving down closes all three (both crank pins swing from the
    dorsal side to below). Returns plate z (underside), the solids, the link lengths and the plate travel."""
    out, zs = None, []
    for spec, ys, key in ((FINGER, FINGER_YS, "finger"), (THUMB, (_ty,), "thumb")):
        for y in ys:
            po = crank_pin(spec, y, POSES["open"][key][0])
            L = float(np.hypot(LINK_X[key] - po[0], PLATE_Z_OPEN - dz - po[2]))
            pf = crank_pin(spec, y, POSES[pose][key][0])
            zs.append(pf[2] + np.sqrt(max(L ** 2 - (LINK_X[key] - pf[0]) ** 2, 0.0)))
    zp = float(np.mean(zs))
    zo, zf = [], []
    for spec, ys, key in ((FINGER, FINGER_YS, "finger"), (THUMB, (_ty,), "thumb")):
        for y in ys:
            po = crank_pin(spec, y, POSES["open"][key][0]); pf = crank_pin(spec, y, POSES["fist"][key][0])
            L = float(np.hypot(LINK_X[key] - po[0], PLATE_Z_OPEN - dz - po[2]))
            zf.append(pf[2] + np.sqrt(max(L ** 2 - (LINK_X[key] - pf[0]) ** 2, 0.0)))
    k = 0
    for spec, ys, key in ((FINGER, FINGER_YS, "finger"), (THUMB, (_ty,), "thumb")):
        for y in ys:
            pf = crank_pin(spec, y, POSES[pose][key][0])
            x0, z0 = spec["mcp"]
            m = cyl((LINK_X[key], y, zp), pf, 1.0, 12) + cyl((x0, y, z0), pf, 1.4, 12)
            out = m if out is None else out + m
            k += 1
    plate = box((PLATE_X[0], FINS[0][0] + 1.0, zp), (PLATE_X[1], FINS[-1][1] - 1.0, zp + PLATE_T))
    travel = PLATE_Z_OPEN - dz - float(np.mean(zf))
    spread = float(np.ptp(zf))                                   # links disagree on the fist plate height by this much
    return zp, plate + out, (travel, spread)


SERVO_CLOSE_DEG = 100.0                          # the linkage horns are sized so the servo turns this much over the close


def horn_r(travel):
    """Horn pin radius that turns the servo SERVO_CLOSE_DEG over the plate travel (min 3 mm: an eccentric pin on the hub)."""
    return max(travel / np.radians(SERVO_CLOSE_DEG), 3.0)


def _horn(shaft, axis, r_h, ang, plane_u, plane_v):
    hub = shaft + 1.5 * axis
    tip = hub + r_h * (np.cos(ang) * plane_u + np.sin(ang) * plane_v)
    horn = cyl(hub - 1.0 * axis, hub + 1.5 * axis, 3.5) + hull(m3d.Manifold.sphere(3.0, 20).translate(tuple(hub)),
                                                             m3d.Manifold.sphere(2.0, 20).translate(tuple(tip)))
    return horn, tip


def _link_grip(travel, r_h, eff):
    """Finger force at 25 mm per N m of servo torque, from virtual work over the full close: servo turns about
    travel / r_h rad while each knuckle turns ~90 deg; three knuckles share the work."""
    turn_servo = travel / r_h
    turn_knuckle = np.radians(90.0)
    return (turn_servo / turn_knuckle) * eff / 3.0


def drive_A(pose, fingers, dz=16.0):
    """Palm servo: L along x, W along z, H along +y, horn in the x-z plane at the back, short rod to the push plate."""
    c = np.array([132.0, -4.5, WRIST_Z - DECK_T - 0.5 - SERVO["W"] / 2])
    sv, shaft, ax = servo_solid(c, (1, 0, 0), (0, 0, 1), (0, 1, 0), shaft_end=+1)
    zp, mech, (travel, spread) = linkage(pose, fingers, dz)
    r_h = horn_r(travel)
    ang = -np.pi / 2 + (0.0 if pose == "open" else -np.radians(SERVO_CLOSE_DEG))
    horn, tip = _horn(shaft, ax, r_h, ang, np.array([1.0, 0, 0]), np.array([0, 0, 1.0]))
    rod = cyl(tip, (tip[0], tip[1], zp + PLATE_T), 1.2, 12)
    k = _link_grip(travel, r_h, 0.8)
    return dict(servo=sv, mech=mech + horn, red=rod, servo_c=c,
                notes=dict(horn_r_mm=round(r_h, 2), plate_travel_mm=round(travel, 1), link_spread_mm=round(spread, 1), palm_longer_by_mm=dz, eff=0.8,
                           knuckle_Nm_per_servo_Nm=round(k, 3)))


def drive_C(pose, fingers, dz=0.0):
    c = FORE_SERVO_C
    sv, shaft, ax = servo_solid(c, (0, 0, 1), (0, 1, 0), (1, 0, 0), shaft_end=+1)
    zp, mech, (travel, spread) = linkage(pose, fingers)
    r_h = horn_r(travel)
    # the horn swings in the y-z plane; the rod hangs from its tip down to the plate's lateral end
    ang = np.radians(-100.0 if pose == "open" else -100.0 + SERVO_CLOSE_DEG)
    horn, tip = _horn(shaft, ax, r_h, ang, np.array([0, 1.0, 0]), np.array([0, 0, 1.0]))
    tip = tip + np.array([0.5, 0, 0])
    rod = cyl(tip, (PLATE_X[1] - 1.5, -1.5, zp + PLATE_T), 1.2, 12)
    k = _link_grip(travel, r_h, 0.8)
    return dict(servo=sv, mech=mech + horn, red=rod, servo_c=c,
                notes=dict(horn_r_mm=round(r_h, 2), plate_travel_mm=round(travel, 1), link_spread_mm=round(spread, 1), eff=0.8,
                           knuckle_Nm_per_servo_Nm=round(k, 3)))


def drive_B(pose, fingers, dz=0.0):
    c = FORE_SERVO_C
    sv, shaft, ax = servo_solid(c, (0, 0, 1), (0, 1, 0), (1, 0, 0), shaft_end=+1)
    r_s = 5.0
    spool = cyl(shaft - [0.5, 0, 0], shaft + [4.0, 0, 0], r_s) + cyl(shaft - [0.5, 0, 0], shaft + [0.6, 0, 0], r_s + 1.6) + \
        cyl(shaft + [3.0, 0, 0], shaft + [4.0, 0, 0], r_s + 1.6)
    xs = shaft[0] + 1.75
    top = np.array([xs, shaft[1] - r_s, shaft[2]])
    entry = np.array([xs, shaft[1] - r_s, PALM_TOP_Z - 3.0])
    A0, A1 = np.array([131.0, -1.5, 132.5]), np.array([141.0, -1.5, 132.5])    # whiffletree bar A (equal arms)
    Ac = 0.5 * (A0 + A1)
    Bc = np.array([141.0, -1.5, 128.0]); B0, B1 = Bc + [0, FINGER_YS[0] + 1.5, 0], Bc + [0, FINGER_YS[1] + 1.5, 0]
    f0, f1, th = fingers["finger_front"], fingers["finger_back"], fingers["thumb"]

    def into(f, sgn):
        P = f[1][0]
        return [P + np.array([sgn * FLEX_ARM, 0.0, 6.0])] + f[2]
    tendons = [[top, entry, Ac + [0, 0, 1.5]], [A1, Bc + [0, 0, 1.0]], [B0] + into(f0, -1), [B1] + into(f1, -1),
               [A0] + into(th, +1)]
    red = None
    for t in tendons:
        q = poly_tube([np.asarray(v, float) for v in t])
        red = q if red is None else red + q
    mech = spool + cyl(A0, A1, 1.4) + cyl(B0, B1, 1.4)
    for f in (f0, f1, th):                                          # torsion springs on the pins
        for P in f[1][:2]:
            mech = mech + cyl(P - [0, 2.0, 0], P + [0, 2.0, 0], 2.6)
    eff = 0.75                                                      # Dyneema over pins / guides, capstan losses (survey)
    # knuckle torque per N m: tension 1 / r_s, finger share 1/4 (thumb 1/2), flexor arm FLEX_ARM
    k = (1.0 / (r_s * 1e-3)) * 0.25 * FLEX_ARM * 1e-3
    return dict(servo=sv, mech=mech, red=red, servo_c=c,
                notes=dict(spool_r_mm=r_s, tendon_eff=eff, eff=eff, finger_tendon_share=0.25, thumb_tendon_share=0.5,
                           knuckle_Nm_per_servo_Nm=round(k, 3)))


DRIVES = {"A palm-linkage": drive_A, "B fore-tendon": drive_B, "C fore-linkage": drive_C}
DZ = {"A palm-linkage": 16.0}


# ---------------------------------------------------------------------------------------------- build + measure
class shifted:
    """Lower the palm's knuckle end, the knuckle block and the finger pins by dz (concept A: room for the servo in the
    palm above the push plate); the wrist end stays."""
    def __init__(self, dz):
        self.dz = dz

    def __enter__(self):
        g = globals(); self.saved = {k: g[k] for k in ("PALM_ST", "PALM_CAP", "FINGER", "THUMB", "KNUCKLE_TOP", "GROOVE_TOP")}
        g["KNUCKLE_TOP"] -= self.dz; g["GROOVE_TOP"] -= self.dz
        dz = self.dz
        st = list(g["PALM_ST"])
        for i in (0, 1):
            n, c, *rest = st[i]; st[i] = (n, (c[0], c[1], c[2] - dz), *rest)
        g["PALM_ST"] = tuple(st)
        g["PALM_CAP"] = dict(g["PALM_CAP"], z_top=g["PALM_CAP"]["z_top"] + dz)
        for k in ("FINGER", "THUMB"):
            g[k] = dict(g[k], mcp=(g[k]["mcp"][0], g[k]["mcp"][1] - dz))
        return self

    def __exit__(self, *a):
        globals().update(self.saved)


def build(name, pose):
    dz = DZ.get(name, 0.0)
    with shifted(dz):
        p, palm_outer, cut = palm()
        fingers = hand_fingers(pose)
        d = DRIVES[name](pose, fingers, dz)
    phal = {f"{k}_{i}": s for k, (sol, _, _) in fingers.items() for i, s in enumerate(sol)}
    return dict(palm=p, palm_outer=palm_outer, palm_cut=cut, phalanges=phal, **d)


def _bounds(ms):
    B = np.array([[m.bounding_box()[:3], m.bounding_box()[3:]] for m in ms])
    return B[:, 0].min(0), B[:, 1].max(0)


def measure(name):
    o, f = build(name, "open"), build(name, "fist")
    ph_solid = sum(vol(s) for s in o["phalanges"].values())
    # concept mass: palm as modelled (skin 1.8 + deck + knuckle block); phalanges modelled solid, printed with 3 walls and
    # 25 % infill at ~55 % of solid; mechanism members at 80 %; + 6 g of pins, springs, line, links' hardware
    palm_g = vol(o["palm"]) * DENSITY
    ph_g = ph_solid * DENSITY * 0.55
    mech_g = vol(o["mech"]) * DENSITY * 0.8
    in_palm = name.startswith("A")
    hand_g = palm_g + ph_g + mech_g + 6.0 + (SERVO["mass"] if in_palm else 0.0)
    lo, hi = _bounds([o["palm_outer"]] + list(o["phalanges"].values()))
    flo, fhi = _bounds([f["palm_outer"]] + list(f["phalanges"].values()))
    sc = o["servo_c"]
    r = lambda P: float(np.hypot(P[1] - ELBOW[1], P[2] - ELBOW[2])) * 1e-3   # noqa: E731
    hand_c = np.array([132.5, -1.5, 0.5 * (lo[2] + WRIST_Z)])
    I = hand_g * 1e-3 * r(hand_c) ** 2 + (0.0 if in_palm else SERVO["mass"] * 1e-3 * r(sc) ** 2)
    k = o["notes"]["knuckle_Nm_per_servo_Nm"] * o["notes"]["eff"]
    grip = lambda T: round(T * k / 0.025, 1)                      # N at 25 mm from the knuckle, per finger  # noqa: E731
    # fist: what touches what (concept): phalanx in the palm (after the cut-outs), phalanx in phalanx
    ph = list(f["phalanges"].values())
    in_palm_mm3 = sum(vol(s ^ f["palm"]) for s in ph)
    keys = list(f["phalanges"])
    pp = sum(vol(f["phalanges"][a] ^ f["phalanges"][b]) for i, a in enumerate(keys) for b in keys[i + 1:]
             if a.rsplit("_", 1)[0] != b.rsplit("_", 1)[0])
    low = {k2: round(float(v.bounding_box()[2]), 1) for k2, v in f["phalanges"].items()}
    return {"concept": name,
            "servo in": "palm" if in_palm else "forearm",
            "open size x / y / z mm": [round(float(v), 1) for v in hi - lo],
            "fist size x / y / z mm": [round(float(v), 1) for v in fhi - flo],
            "wrist face to open fingertip mm": round(WRIST_Z - float(lo[2]), 1),
            "wrist face to fist bottom mm": round(WRIST_Z - float(flo[2]), 1),
            "fist: lowest point per phalanx z mm": low,
            "hand mass g (concept estimate)": round(hand_g, 1),
            "hand + hand-servo inertia about the elbow g m2": round(I * 1e3, 3),
            "finger force at 25 mm, rated / stall N (statics estimate)": [grip(SERVO["rated_Nm"]), grip(SERVO["stall_Nm"])],
            "fist: phalanx inside palm mm3": round(in_palm_mm3, 1),
            "fist: phalanx inside another finger mm3": round(pp, 1),
            "slots and grooves cut into the paw end mm3": round(o["palm_cut"], 0),
            "drive": o["notes"]}


# ---------------------------------------------------------------------------------------------- renders
COL = dict(cover=(0.93, 0.90, 0.82), palm=(0.93, 0.90, 0.82), finger=(0.88, 0.84, 0.74), servo=(0.15, 0.30, 0.65),
           mech=(0.36, 0.36, 0.40), stage4=(0.36, 0.36, 0.40), spring=(0.7, 0.72, 0.75))
CAMS = (("owner camera", (-0.55, 0.50, -0.67), (0.0, 0.0, 1.0)), ("front (-y)", (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        ("side (+x, outside)", (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)))


def context():
    from checks import bodylib as F
    body = F.Body(json.loads(MANIFEST.read_text()))
    out = {}
    for n, prt in body.parts.items():
        if not prt.get("mesh") or prt["owning_link"] not in ("R_forearm", "R_upper_arm"):
            continue
        if any(k in n for k in ("palm", "finger", "_hand_", "wrist_M3")):
            continue
        m = body.mesh(n).copy(); m.apply_transform(body.link_T(prt["owning_link"], {}))
        kind = "cover" if n in ("R_fore_front_hard_cover", "R_fore_back_hard_cover") else \
            ("stage4" if prt["owning_link"] == "R_forearm" else ("upper_cover" if prt.get("role") == "body_shell" else "upper"))
        out[n] = (m, kind)
    return out


def scene(name, pose, ctx, cut=None, upper=False):
    b = build(name, pose)
    items = [(b["palm"], COL["palm"])] + [(s, COL["finger"]) for s in b["phalanges"].values()]
    inner = [(b["servo"], COL["servo"]), (b["mech"], COL["mech"])]
    sc = []
    half = box((0, cut, 0), (300, 200, 400)) if cut is not None else None
    for m, c in items:
        if half is not None:
            m = m ^ half
        if not m.is_empty():
            sc.append((tm(m), c))
    if cut is not None:
        sc += [(tm(m), c) for m, c in inner if not m.is_empty()]
    for n, (m, kind) in ctx.items():
        if kind in ("upper", "upper_cover") and not upper:
            continue
        if kind == "stage4" and (cut is not None or not name.startswith("A")) and "combined" in n:
            continue                                               # stage 4's column is redesigned for a forearm servo
        if kind == "stage4" and cut is not None:
            continue
        if cut is not None:
            m = tm(mf(m) ^ half)
            if m.is_empty:
                continue
        sc.append((m, COL["cover"] if "cover" in kind else COL["stage4"]))
    red = tm(b["red"]) if b["red"] is not None and cut is not None else None
    return sc, red


def views():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(ROOT / "robot/body/arm"))
    import shoulder_clevis as SC
    OUT.mkdir(parents=True, exist_ok=True)
    ctx = context()
    lo, hi = np.array([100.0, -40.0, 50.0]), np.array([165.0, 35.0, 185.0])
    hi_up = np.array([175.0, 35.0, 300.0])
    files = []
    for name in DRIVES:
        fig, axs = plt.subplots(2, 4, figsize=(26, 17), dpi=72)
        for r, pose in enumerate(("open", "fist")):
            sc, _ = scene(name, pose, ctx)
            scu, _ = scene(name, pose, ctx, upper=True)
            for c, (t, d, up) in enumerate(CAMS):
                if c == 0:                                         # whole forearm + elbow in the scene (no cut tube seen
                    img, ext = SC._render(scu, d, up, lo, hi_up, px_mm=0.16)   # from inside), the image cropped to the hand
                    k = int(img.shape[0] * 0.42); img = img[k:]; ext = (ext[0], ext[1], ext[2], ext[3] - (ext[3] - ext[2]) * 0.42)
                else:
                    img, ext = SC._render(sc, d, up, lo, hi, px_mm=0.16)
                axs[r, c].imshow(img, extent=ext); axs[r, c].set_title(f"{pose}: {t}", fontsize=15); axs[r, c].axis("off")
            sc, red = scene(name, pose, ctx, cut=-1.5)
            img, ext = SC._render(sc, (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), lo, hi, px_mm=0.16, red=red)
            axs[r, 3].imshow(img, extent=ext); axs[r, 3].set_title(f"{pose}: cut at y -1.5, from the front (drive in red / blue)", fontsize=13)
            axs[r, 3].axis("off")
        fig.suptitle(f"Hand concept {name}", fontsize=20)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        f = OUT / f"hand-concept-{name.split()[0]}.png"; fig.savefig(f, facecolor="white"); plt.close(fig); files.append(f)
        print("wrote", f.relative_to(ROOT))
    return files


def sheet():
    """One page: the three concepts side by side (owner camera open / fist, front fist, cut open), with the key numbers."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(ROOT / "robot/body/arm"))
    import shoulder_clevis as SC
    OUT.mkdir(parents=True, exist_ok=True)
    rows = {r["concept"]: r for r in json.loads((OUT / "report.json").read_text())}
    ctx = context()
    lo, hi = np.array([100.0, -40.0, 50.0]), np.array([165.0, 35.0, 185.0])
    hi_up = np.array([175.0, 35.0, 300.0])
    fig, axs = plt.subplots(len(DRIVES), 4, figsize=(26, 9.5 * len(DRIVES)), dpi=70)
    for r, name in enumerate(DRIVES):
        for c, pose in enumerate(("open", "fist")):
            scu, _ = scene(name, pose, ctx, upper=True)
            t, d, up = CAMS[0]
            img, ext = SC._render(scu, d, up, lo, hi_up, px_mm=0.16)
            k = int(img.shape[0] * 0.42); img = img[k:]
            axs[r, c].imshow(img); axs[r, c].set_title(f"{name}, {pose}: owner camera", fontsize=15); axs[r, c].axis("off")
        sc, _ = scene(name, "fist", ctx)
        img, ext = SC._render(sc, CAMS[1][1], CAMS[1][2], lo, hi, px_mm=0.16)
        axs[r, 2].imshow(img); axs[r, 2].set_title(f"{name}, fist: front", fontsize=15); axs[r, 2].axis("off")
        sc, red = scene(name, "open", ctx, cut=-1.5)
        img, ext = SC._render(sc, (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), lo, hi, px_mm=0.16, red=red)
        axs[r, 3].imshow(img); axs[r, 3].set_title(f"{name}, open: cut (servo blue, drive red)", fontsize=15); axs[r, 3].axis("off")
        q = rows[name]
        txt = (f"servo in the {q['servo in']}   |   wrist to fingertip {q['wrist face to open fingertip mm']} mm, to fist bottom "
               f"{q['wrist face to fist bottom mm']} mm   |   hand {q['hand mass g (concept estimate)']} g   |   inertia about the elbow "
               f"{q['hand + hand-servo inertia about the elbow g m2']} g m2   |   finger force rated / stall "
               f"{q['finger force at 25 mm, rated / stall N (statics estimate)']} N")
        axs[r, 0].text(0.0, -0.04, txt, transform=axs[r, 0].transAxes, fontsize=14, va="top")
    fig.tight_layout(h_pad=4.0)
    f = OUT / "hand-concepts-sheet.png"; fig.savefig(f, facecolor="white"); plt.close(fig)
    print("wrote", f.relative_to(ROOT))


def report():
    rows = [measure(n) for n in DRIVES]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    {"views": views, "report": report, "sheet": sheet}[sys.argv[1] if len(sys.argv) > 1 else "report"]()
