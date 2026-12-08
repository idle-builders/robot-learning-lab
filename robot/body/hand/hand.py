"""APE0 hand (T-zv3tby, owner 2026-12-07, decision M-w37qdv: concept B of robot/body/hand/concepts.py).

Two fingers and an opposing thumb, closed together by ONE Feetech STS3032 in the forearm through a Dyneema line and a
floating whiffletree; return by torsion springs on every pin; a round paw-end palm that the curled fingers wrap. Generated
as closed meshes (owner M-kfjnn7). Body frame, mm; built for the right hand, the left is the x mirror.

Kit pattern (docs/design/design-kit.md):
  palm      one superellipse sweep (design_kit.shell.Sweep) from the arm-shell's wrist station (inset 0.8, 0.3 under the
            forearm covers) down to a domed paw end; static split at SPLIT_Z (kit: a plane) into
              R_palm_lower  the wrist piece: skin above SPLIT_Z, the wrist deck under stage 4 with today's 4 wrist sleeves
                            (stage4_y.PALM_HOLES, 4.5 x 3.1 x 5.5, the M3x10 wrist screws from below as before), the main
                            line's steel eyelet, and a lip that reaches down inside the paw
              R_palm_paw    the paw: skin below SPLIT_Z, solid below KNUCKLE_TOP, cut by the swept fingers into slots and
                            grooves, which leaves the fins that carry the knuckle pins; the whiffletree cavity above
            the paw goes on the lip and is held by two M2 screws (front, back) into nuts in the lip's pads
  fingers   each phalanx is the hull of two ellipsoids of revolution about its hinge axis (y), so every joint end is a
            surface of revolution about its own pin (kit: design about the joint axes); each finger and the thumb runs in
            its own y band: the thumb closes between the two fingers. Pins: MCP ISO 2338 3 m6 pressed into the fins (finger
            pins from outside, the thumb pin through a clearance bore and the front finger's slot before the fingers go in), PIP ISO 2338 2 m6
            pressed into the proximal's fork cheeks; every phalanx turns on its pin with a clearance bore
  stops     open: the uncut paw at the open pose (the slots are the swept volume from OPEN to FIST, grown SLOT_GAP); fist:
            the slot roofs and the palm-face grooves. Knuckle-walking load on the backs of the proximal phalanges presses
            them into the roofs: the line goes slack and the servo carries nothing (tendons only pull)
  drive     main line (Dyneema) -> steel eyelet in the deck -> whiffletree bar (equal arms): one end -> thumb line, the
            other end a steel pin the finger-pair line loops over (thumb T/2, each finger T/4, Yale OpenHand Model T split)
            -> each line leaves the paw through a pressed steel sleeve at the slot roof (Model T: the line cuts printed
            plastic), runs in a flexor channel `arm` off the pins on the palmar side, and is knotted in the fingertip
  servo     Feetech STS3032 (Feetech spec sheet A/0 2020-06-08: 23 x 12 x 27.5 mm, ears 32 mm, 20.6 g, 4-7.4 V, stall
            4.5 kg cm at 6 V) on a 6 V Waveshare serial-bus buck (data passes through) in the forearm; its cradle is
            stage 4's column (robot/body/arm/stage4_y.py), redesigned once T-rvhrzk lands. Until then the servo is a BOM
            row without geometry in the body and appears only in this script's renders.

Commands: build (parts + records.json + report.json in OUT), views (renders), report (print the report)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import trimesh
import manifold3d as m3d

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in ("robot/body", "robot/body/bom"):
    sys.path.insert(0, str(ROOT / p))
from design_kit import shell as K  # noqa: E402
import bom_config as BOM_CONFIG  # noqa: E402

OUT = Path(os.environ["HAND_OUT"]).resolve() if os.environ.get("HAND_OUT") else ROOT / "artifacts/robot/body/hand"   # HAND_OUT: iterate outside make's outputs
PARTS = OUT / "parts"
VIEWS = ROOT / ".cache/work/hand/renders"
DEF = "robot/body/hand/hand.bom.yaml"

# ---------------------------------------------------------------------------------------------- palm form
WRIST_Z = 138.71                        # palm top face that meets stage 4's floor (stage4_y.PALM_Z - 0.05)
PALM_TOP_Z = 141.0                      # the skin rises around stage 4's floor to 0.3 under the forearm covers (141.3)
WALL = 1.8                              # skin (3 lines of a 0.6 nozzle)
DECK_T = 5.5                            # wrist deck = the wrist sleeve length (4.5 x 3.1 x 5.5 shop size): heads seat on its underside
DECK_Z0 = WRIST_Z - DECK_T
PALM_HOLES = [(128.0, -3.0), (128.0, 5.0), (135.0, -3.0), (135.0, 5.0)]   # stage4_y.PALM_HOLES (kept)
EYELET = (140.6, 1.0)                   # main line through the deck, past stage 4's wrist nut slots; the press tip (r 4) 0.2 inside stage 4's pocket wall
SLEEVE_M3 = (2.25, 1.55)                # 4.5 x 3.1 shop sleeves (robot/body/checks/data/shop_sleeves.json)
SPLIT_Z = 129.5                         # static split palm_lower / paw (kit: a plane, PLANE_GAP)
PLANE_GAP = 0.3
KNUCKLE_TOP = 119.0                     # the paw is solid below this (fins, pin bores, line exits); 2.2 over the finger slot roofs
GROOVE_X, GROOVE_TOP = 125.4, SPLIT_Z - PLANE_GAP   # ... and on the medial side up to the split (the fingertips' grooves: 1.3 wall)
#                name         centre                       tilt  +x     -x     +y     -y     n   (U = +x, V = +y; up = -z)
PALM_ST = (("knuckle",  (132.5, -1.5, 113.0),       0.0, 14.3,  13.0,  23.8,  23.8,  2.6),   # +x 14.3: >= 1.3 around the finger pins
           ("palm",     (132.6, -1.6, 124.0),       0.0, 14.6,  15.4,  23.6,  23.6,  2.6),
           ("flare",    (132.8, -2.0, 133.0),       0.0, 16.4,  19.6,  25.8,  24.8,  2.7),
           ("wrist",    (133.0, -2.5, PALM_TOP_Z),  0.0, 18.48, 24.63, 28.61, 26.38, 2.77))  # arm_shell wrist station - 0.8
PALM_CAP = dict(z_top=-104.0, p=2.2, p_y=4.0)       # the paw end: a dome down to z 104, boxier in y (holds the outer fins)
STAGE4_MESH = "artifacts/robot/body/arm/shoulder-clevis/parts/R_forearm_elbow_to_wrist_combined.stl"   # its floor sits in a pocket
STAGE4_POCKET_GAP, BED_RELIEF = 0.3, 0.4
FINGER_BACK_Z = 115.0                   # the finger knuckles' windows in the back of the paw (>= 1.3 wall above, every y)
THUMB_BACK_Z = 113.0                    # ... through a window in the back of the paw up to here (>= 1.3 wall above)
PAW_FLOOR_Z = 104.15                    # the dome's pole flattened (its tessellation folds there)
FIN_BOTTOM_Z = 106.8                    # the outer fins end here (the dome would thin them to a crescent below)
TOP_CUT_Z = 140.6                       # the wrist piece's print bed: one flat ring through the skin, 0.7 under the forearm covers

# ---------------------------------------------------------------------------------------------- fingers
TY = -1.5                               # thumb band centre (y); the bands are symmetric about it
GAP = 0.6                               # moving phalanx to fin / roof (kit: 1.5-2 between moving bodies; here 0.6, see report)
IN_FIN = 3.0                            # inner fins (between thumb and fingers): carry the thumb pin
THUMB_W2, FINGER_W2 = 4.0, 5.0          # half widths (y)
_thumb_slot = (TY - THUMB_W2 - GAP, TY + THUMB_W2 + GAP)
_fin_in = ((_thumb_slot[0] - IN_FIN, _thumb_slot[0]), (_thumb_slot[1], _thumb_slot[1] + IN_FIN))
FINGER_Y = (_fin_in[0][0] - GAP - FINGER_W2, _fin_in[1][1] + GAP + FINGER_W2)
FINGER_SLOTS = ((FINGER_Y[0] - FINGER_W2 - GAP, _fin_in[0][0]), (_fin_in[1][1], FINGER_Y[1] + FINGER_W2 + GAP))
PIN_CLEAR = 0.05                        # radial: 3.1 / 2.1 bores on m6 dowels (turning fit)
PIN_END_CLEAR = 0.25                    # axial clearance past the seated end of each blind MCP pin
# chain: hinge (x, z), segment lengths, half thickness (x at open) at the root / end of each phalanx, half widths, sense
# (-1 curls to -x: the fingers; +1 to +x: the thumb), the PIP fork cheek
# spring pockets (width, radius) per joint: 3 mm spring OD 4.4 / 2 mm spring OD 3.2, coil 2.8 / 2.2 long; arm: the flexor channel's
# offset from each pin on the palmar side (y 0, radially outside the pocket: >= 0.9 to the pocket and to the skin); pin_d: dowels
FINGER = dict(mcp=(139.0, 110.0), seg=(20.0, 13.0), t=((6.2, 5.6), (5.3, 4.2)), w=(FINGER_W2, 3.2), sense=-1.0,
              pocket=((3.0, 2.4), (2.4, 1.8)), arm=(3.9, 3.3), pin_d=(3.0, 2.0), knot=(1.4, 2.5))
THUMB = dict(mcp=(125.0, 112.0), seg=(10.0, 7.5), t=((5.0, 4.8), (4.9, 3.8)), w=(THUMB_W2, 2.4), sense=+1.0,
             pocket=((2.4, 1.8), (2.4, 1.8)), arm=(3.3, 3.3), pin_d=(2.0, 2.0), knot=(1.0, 2.0))
OPEN = dict(finger=(5.0, 10.0), thumb=(10.0, 8.0))      # neutral pose of the joints (built here; joint value 0)
FIST = dict(finger=(90.0, 90.0), thumb=(90.0, 65.0))    # the fingers wrap the paw end, the thumb tucks in
LINE_HOLE = 1.2                         # flexor channel bore (Dyneema 0.5-0.6)
FLAT_IN = 0.3                           # each phalanx has flat sides this far inside its half width (print bed, flat fork cheeks)
WY = 1.2                                # phalanx section: the ellipsoid's y radius / half width (flats clip it: a rounded box section)
CHEEK_MIN = 0.9                         # fork cheeks and channel walls: >= 2 lines of the 0.4 nozzle

# ---------------------------------------------------------------------------------------------- whiffletree + paw joint
WT_X = (131.0, 141.0)                   # bar ends: thumb line (medial) / finger-pair pin (lateral); equal arms about the middle
WT_Z_OPEN = KNUCKLE_TOP + 0.3 + 1.5    # bar centre at open, 0.3 over the paw (it rises the mean line travel when the hand closes)
WT_SIZE = (2.8, 6.0)                    # bar height (z), width (y): 0.9 walls around the 1 mm pin
WT_CHAMFER, WT_KNOT = 1.0, (1.0, 1.2)  # 45 deg chamfer on the bar ends' top edges (tilt at fist); knot recess radius, depth
WT_PIN = (1.0, 6.0)                     # ISO 2338 1 x 6 at the lateral end (1.0 mm walls in the 3 mm bar)
PAW_SCREWS = [(134.0, "front"), (134.0, "back")]   # M2 along y through the paw skin into the lip pads, at z SCREW_Z
SCREW_Z = 123.3                         # the boss (r 5.5) stays under the paw's print bed; the pad sleeve's press tip clears the collar
LIP_T, LIP_DEPTH = 1.4, 4.5            # its lower edge clear of the nut slots' ceilings
TIE_STEP = 0.3                          # the 45 deg collar / gussets that tie the lip and pads into the skin: one layer per step
EXIT_PROUD = 0.3                        # a line-exit sleeve may stand this far below its slot roof
PRESS_POCKET_R = 4.5                    # recess over each line-exit sleeve: the 8 mm heated press tip (press_tools.json) + 0.5
M2 = dict(head_k=1.3, head_r=1.75, well_r=4.3, well_depth=1.4, sleeve=(1.5, 1.05, 1.5), boss_r=5.6, gap=0.0, pad_t=5.4,
          pad_half_x=6.0, nut_af=4.0, nut_t=1.6, nut_at=2.0, len=6.0)   # ISO 7380 M2 head, 3.0 x 2.1 x 1.5 sleeve, ISO 4032 M2

COLOURS = dict(palm=[231, 222, 201, 255], finger=[214, 204, 180, 255], whiffle=[64, 156, 212, 255], sleeve=[215, 222, 230, 255],
               fastener=[205, 212, 220, 255], servo=[40, 60, 120, 255])


# ---------------------------------------------------------------------------------------------- mesh helpers
def mf(t):
    return K.to_manifold(t)


def tm(m):
    return K.to_trimesh(m)


def ellipsoid(c, r, seg=48):
    return m3d.Manifold.sphere(1.0, seg).scale(tuple(float(x) for x in r)).translate(tuple(float(x) for x in c))


def hull(*ms):
    return m3d.Manifold.batch_hull(list(ms))


def cyl(p0, p1, r, seg=40, r1=None):
    """Cylinder p0 -> p1 of radius r (a cone to radius r1 at p1 when given)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0; L = float(np.linalg.norm(d)); a = d / L
    z = np.array([0.0, 0.0, 1.0]); v = np.cross(z, a); s = float(np.linalg.norm(v)); c = float(z @ a)
    if s < 1e-9:
        R = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + vx + vx @ vx * ((1 - c) / s ** 2)
    return m3d.Manifold.cylinder(L, r, r if r1 is None else r1, seg).transform(np.c_[R, p0].tolist())


def ycyl(x, z, y0, y1, r, seg=40):
    return cyl((x, y0, z), (x, y1, z), r, seg)


def box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return m3d.Manifold.cube(tuple(hi - lo)).translate(tuple(lo))


def vol(m):
    return float(m.volume())


def rot(sense, deg):
    a = np.radians(deg)
    # direction (0, 0, -1) -> (sense sin a, 0, -cos a): a rotation about y by -sense * a
    b = -sense * a
    return np.array([[np.cos(b), 0.0, np.sin(b)], [0.0, 1.0, 0.0], [-np.sin(b), 0.0, np.cos(b)]])


def place(m, R, t):
    return m.transform(np.c_[R, np.asarray(t, float)].tolist())


# ---------------------------------------------------------------------------------------------- phalanges (local frame)
# Local frame of a phalanx: hinge at the origin, axis y, the phalanx hangs along -z, it curls toward sense * x (palmar side).
def phalanx_local(spec, k, grow=0.0, detail=True):
    s = spec["sense"]; L = spec["seg"][k]
    (t0, t1), w = spec["t"][k], spec["w"][k]
    w_end = w if k == 0 else w * 0.95
    g = grow
    body = hull(ellipsoid((0, 0, 0), (t0 + g, w * WY + g, t0 + g)), ellipsoid((0, 0, -L), (t1 + g, w_end * WY + g, t1 + g)))
    wf = w - FLAT_IN                                                                   # flats from the knuckle's width (>= 0.9 beside the pocket)
    body = body ^ box((-30, -wf - g, -60), (30, wf + g, 30))                          # flat sides (print bed, flat fork cheeks)
    if not detail:
        return body
    r = LINE_HOLE / 2
    body = body - ycyl(0, 0, -20, 20, spec["pin_d"][k] / 2 + PIN_CLEAR, 32)           # turns on its pin
    sw, sr = spec["pocket"][k]
    body = body - (ycyl(0, 0, -sw / 2, sw / 2, sr, 32))                                # torsion spring pocket, open to the back:
    body = body - box(tuple(sorted((0.0, -s * (t0 + 3.0)))[0:1]) + (-sw / 2, -sr),          # the coil drops in from the back and its
                      tuple(sorted((0.0, -s * (t0 + 3.0)))[1:2]) + (sw / 2, sr))            # fixed leg leaves through the slot
    # flexor channel: down through the knuckle at the moment arm (y 0, radially outside the pocket); above z1, where the rounded
    # knuckle would leave less than CHEEK_MIN outside the bore, it is an open groove to the palmar side (no thin skin over the line)
    xa = s * spec["arm"][k]
    z1 = float(np.sqrt(max(t0 ** 2 - (spec["arm"][k] + r + CHEEK_MIN + 0.1) ** 2, 0.0)))
    gx = sorted((xa, xa + s * 12.0))
    body = body - (cyl((xa, 0, z1 - 0.5), (xa, 0, t0 + 2.0), r, 24) + box((gx[0], -r, z1), (gx[1], r, t0 + 2.0)))
    if k == 0:                                                                         # PIP fork: slot for the distal knuckle
        dk_w = spec["w"][1] + 0.3
        dk_r = max(spec["t"][1][0] + GAP, t1 + 1.2)                                    # clears the end: no sliver beside the fork
        xs = 0.8 * t1                                                                  # past xs the slot roof turns flat: no grazing edge
        zs = -L + np.sqrt(dk_r ** 2 - xs ** 2)
        foot = (ycyl(0, -L, -30, 30, dk_r, 48) + box((-dk_r, -30, -L - 30), (dk_r, 30, -L)) +   # the slot seen from the side
                box((xs, -30, -L - 30), (30, 30, zs)) + box((-30, -30, -L - 30), (-xs, 30, zs)))
        body = body - (foot ^ box((-30, -dk_w, -90), (30, dk_w, 30)))
        # the cheeks keep CHEEK_MIN where the rounded end thins them: a disc about the PIP pin + a strip up into the phalanx
        rc = t1 * np.sqrt(1.0 - ((dk_w + CHEEK_MIN) / (w_end * WY)) ** 2)
        keep = ycyl(0, -L, -30, 30, rc, 40) + box((-rc, -30, -L), (rc, 30, 30))
        body = body - (foot - keep)
        body = body - ycyl(0, -L, -20, 20, spec["pin_d"][1] / 2, 24)                   # PIP pin, pressed in the cheeks
        body = body - cyl((xa, 0, z1), (xa, 0, -L - 2.0), r, 16)                       # on into the fork gap
    else:
        tipz = -L - t1
        kr, kd = spec["knot"]
        zb = -1.0                                                                      # straight to just past the pin line, then to the tip
        body = body - (cyl((xa, 0, z1), (xa, 0, zb), r, 16) + m3d.Manifold.sphere(r, 16).translate((xa, 0.0, zb)) +
                       cyl((xa, 0, zb), (0.0, 0, tipz + kd - 1.0), r, 16))
        body = body - (cyl((0.0, 0, tipz + kd), (0.0, 0, tipz + 0.5), kr, 20) +          # knot pocket, its mouth countersunk
                       cyl((0.0, 0, tipz + 0.5), (0.0, 0, tipz - 1.5), kr, 20, kr + 2.0))
    return body


def chain_frames(spec, angles):
    """World rotation and hinge point of each phalanx at joint angles (deg, cumulative from hanging straight down)."""
    s = spec["sense"]
    P = np.array([spec["mcp"][0], 0.0, spec["mcp"][1]])
    out = []; th = 0.0
    for k, a in enumerate(angles):
        th += a
        R = rot(s, th)
        out.append((R, P.copy()))
        P = P + R @ np.array([0.0, 0.0, -spec["seg"][k]])
    return out


def fingers(angles=None, grow=0.0, detail=True):
    """{name: solid} of all six phalanges at the given pose (default OPEN)."""
    angles = angles or OPEN
    out = {}
    for name, spec, y, key in (("finger_front", FINGER, FINGER_Y[0], "finger"), ("finger_back", FINGER, FINGER_Y[1], "finger"),
                               ("thumb", THUMB, TY, "thumb")):
        for k, (R, P) in enumerate(chain_frames(spec, angles[key])):
            out[f"{name}_{('proximal', 'distal')[k]}"] = place(phalanx_local(spec, k, grow, detail), R, P + [0, y, 0])
    return out


def swept(n=18):
    """Union of every phalanx grown by GAP over the close (OPEN -> FIST): what the paw must leave free."""
    acc = None
    for t in np.linspace(0.0, 1.0, n):
        ang = {k: tuple((1 - t) * np.array(OPEN[k]) + t * np.array(FIST[k])) for k in OPEN}
        for m in fingers(ang, grow=GAP, detail=False).values():
            acc = m if acc is None else acc + m
    return acc


# ---------------------------------------------------------------------------------------------- palm parts
def palm_sweep():
    return K.Sweep(PALM_ST, tilt_axis=(0.0, 0.0, -1.0), up=(0.0, 0.0, -1.0), u_ref=(1.0, 0.0, 0.0), cap=PALM_CAP, wall=WALL)


def flexor_exits():
    """Where each line leaves the paw into its slot: (name, x, y) on the palmar side of each MCP pin."""
    fa, ta = FINGER["arm"][0], THUMB["arm"][0]
    return [("finger_front", FINGER["mcp"][0] - fa, FINGER_Y[0]), ("finger_back", FINGER["mcp"][0] - fa, FINGER_Y[1]),
            ("thumb", THUMB["mcp"][0] + ta, TY)]


def stage4_pocket():
    """Stage 4's floor outline (its mesh cut between the wrist face and the hand's top) grown by STAGE4_POCKET_GAP, extruded from the
    wrist face up through the top; the pocket's mouth is relieved BED_RELIEF on the wrist piece's print bed (elephant foot)."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    from shapely.geometry.polygon import orient
    m = trimesh.load(ROOT / STAGE4_MESH, force="mesh")
    polys = []
    for z in np.linspace(WRIST_Z + 0.1, TOP_CUT_Z - 0.05, 6):
        sec = m.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
        if sec is None:
            continue
        p2, T = sec.to_2D()
        for pg in p2.polygons_full:
            xy = trimesh.transform_points(np.c_[np.asarray(pg.exterior.coords), np.zeros(len(pg.exterior.coords))], T)[:, :2]
            polys.append(Polygon(xy))
    out = unary_union(polys)

    def ext(geom, z0, z1):
        geoms = getattr(geom, "geoms", [geom])
        acc = None
        for g in geoms:
            g = orient(g, 1.0)                                                          # counter-clockwise outline
            cs = m3d.CrossSection([np.asarray(g.exterior.coords)[:-1].tolist()], m3d.FillRule.Positive)
            e = m3d.Manifold.extrude(cs, z1 - z0).translate((0.0, 0.0, z0))
            acc = e if acc is None else acc + e
        return acc
    pocket = ext(out.buffer(STAGE4_POCKET_GAP, join_style=2), WRIST_Z, TOP_CUT_Z + 1.0)
    mouth = ext(out.buffer(STAGE4_POCKET_GAP + BED_RELIEF, join_style=2), TOP_CUT_Z - BED_RELIEF, TOP_CUT_Z + 1.0)
    return pocket + mouth


def build_palm():
    outer, inner = palm_sweep().master()
    o, i = mf(outer), mf(inner)
    o = o - box((0, -100, TOP_CUT_Z), (300, 100, 400)) - box((0, -100, 0), (300, 100, PAW_FLOOR_Z))
    sw = swept()
    solid_low = o ^ (box((0, -100, 0), (300, 100, KNUCKLE_TOP)) + box((0, -100, 0), (GROOVE_X, 100, GROOVE_TOP)))
    skin = o - i
    deck = (o ^ box((0, -100, DECK_Z0), (300, 100, TOP_CUT_Z))) - stage4_pocket()     # deck + flat top ring, stage 4's floor in a pocket
    body = skin + deck + solid_low
    cut_skin = vol((skin - solid_low) ^ sw)
    body = body - sw
    # ---- knuckle pins: finger pins from outside through the outer wall, the finger and into the inner fin (blind);
    # thumb pin through a clearance hole in the outer front fin, then through the thumb into the inner back fin (blind)
    fx, fz = FINGER["mcp"]; tx, tz = THUMB["mcp"]
    pins = {}
    y_out = (-60.0, 60.0)
    front_y = _skin_y(outer, fx, fz, -1.0) + 0.3
    back_y = _skin_y(outer, fx, fz, 1.0) - 0.3
    thumb_y = _fin_in[0][0] + 0.2
    pins["finger_front_mcp"] = ((fx, fz), (front_y, front_y + 16.0), FINGER["pin_d"][0])
    pins["finger_back_mcp"] = ((fx, fz), (back_y - 16.0, back_y), FINGER["pin_d"][0])
    pins["thumb_mcp"] = ((tx, tz), (thumb_y, thumb_y + 14.0), THUMB["pin_d"][0])
    for name, ((x, z), (y0, y1), d) in pins.items():
        if name == "finger_back_mcp":
            start, end = y0 - PIN_END_CLEAR, y_out[1]
        elif name == "thumb_mcp":                                                     # through the inner back fin (no thin blind end)
            start, end = _fin_in[0][0] - 1.0, _fin_in[1][1] + 1.0
        else:
            start, end = y_out[0], y1 + PIN_END_CLEAR
        body = body - ycyl(x, z, start, end, d / 2, 32)
    body = body - ycyl(tx, tz, y_out[0], _fin_in[0][0] - 0.7, THUMB["pin_d"][0] / 2 + 0.2, 32)
    rt = THUMB["pin_d"][0] / 2 + 0.2                                                   # ... open to the palm face through the outer fin
    body = body - box((tx - 20.0, y_out[0], tz - rt), (tx, FINGER_Y[0] - (FINGER_W2 - FLAT_IN + GAP), tz + rt))   # (no sliver at its corner)
    # ---- line exits: a pressed 4.5 x 3.1 sleeve through the slot roof, flush with the paw's top (pressed from the cavity) and at most
    # EXIT_PROUD below the roof; the press tool's path is cleared up through the medial groove block
    exits = []
    probe = tm(body)
    for name, x, y in flexor_exits():
        loc, _, _ = probe.ray.intersects_location([[x, y, 60.0]], [[0.0, 0.0, 1.0]])
        zs = sorted(float(p[2]) for p in loc)
        roof = zs[0]                                                                  # first solid from below: the slot roof
        avail = KNUCKLE_TOP - roof
        L = float(np.ceil(avail / 0.5 - 1e-9) * 0.5)                                    # shortest shop length through the roof
        assert L - avail <= EXIT_PROUD, (name, avail)
        z0 = KNUCKLE_TOP - L
        exits.append(dict(name=name, x=x, y=y, roof_z=round(roof, 3), z0=round(z0, 3), sleeve_len=L))
        body = body - cyl((x, y, min(z0, roof) - 1.0), (x, y, KNUCKLE_TOP + 1.0), SLEEVE_M3[0], 32)
        body = body - cyl((x, y, KNUCKLE_TOP), (x, y, GROOVE_TOP + 0.1), PRESS_POCKET_R, 48)   # the press tool's path
    # ---- the main line's eyelet through the deck (4.5 x 3.1 x 5.5, as the wrist sleeves)
    for x, y in PALM_HOLES + [EYELET]:
        body = body - cyl((x, y, DECK_Z0 - 1.0), (x, y, WRIST_Z + 1.0), SLEEVE_M3[0], 32)
    # ---- split: palm_lower above SPLIT_Z (+ a lip inside the paw), paw below SPLIT_Z - PLANE_GAP
    lip_out = mf(trimesh.Trimesh(*_offset(inner, -0.15)))
    lip_in = mf(trimesh.Trimesh(*_offset(inner, -0.15 - LIP_T)))
    lip = (lip_out - lip_in) ^ box((GROOVE_X + GAP, -100, SPLIT_Z - LIP_DEPTH), (300, 100, SPLIT_Z))
    lower = body ^ box((0, -100, SPLIT_Z), (300, 100, 400))
    paw = body ^ box((0, -100, 0), (300, 100, SPLIT_Z - PLANE_GAP))
    hf, ht = FINGER_W2 - FLAT_IN + GAP, THUMB_W2 - FLAT_IN + GAP                        # the slot faces the sweep cut (flats + GAP)
    paw = paw - box((0, TY - ht, 0), (THUMB["mcp"][0] - 3.5, TY + ht, THUMB["mcp"][1] + 4.0))   # thumb root open on the palm face
    for y in FINGER_Y:                                                                 # finger knuckles open on the back (no sheet where
        paw = paw - box((FINGER["mcp"][0] + 2.0, y - hf, 0), (300, y + hf, FINGER_BACK_Z))   # the knuckle grazes the skin)
    paw = paw - box((FINGER["mcp"][0] + 2.0, TY - ht, 0), (300, TY + ht, THUMB_BACK_Z))   # the thumb tip passes the back mid-close
    paw = paw - box((0, -60, 0), (300, FINGER_Y[0] + hf, FIN_BOTTOM_Z)) - box((0, FINGER_Y[1] - hf, 0), (300, 60, FIN_BOTTOM_Z))
    zb = SPLIT_Z - PLANE_GAP                                                             # print bed of the paw: relieve the inner edge
    paw = paw - (mf(trimesh.Trimesh(*_offset(inner, BED_RELIEF))) ^ box((GROOVE_X, -100, zb - BED_RELIEF), (300, 100, zb + 1.0)))
    # ---- M2 paw screws (front -y, back +y): head flush in a well of an inward boss on the paw skin, a 3.0 x 2.1 x 1.5 sleeve under the
    # head, the boss rises through a slot in the lip (open at the lip's lower edge), the nut sits in a pad on the lip behind the boss
    # (slot open toward +x: the nut slides in sideways and the screw captures it)
    # ---- the lip and the pads hang from palm_lower's skin (they sit 0.15 inside the paw's): a 45 deg collar in TIE_STEP rings from the
    # lip up into the skin, and a 45 deg gusset over each pad (below); no floating ring, no flat ceiling over the wrist piece's cavity
    tie_out = mf(trimesh.Trimesh(*_offset(inner, 0.5)))
    d0 = 0.15 + LIP_T
    n = max(1, round(d0 / TIE_STEP)); st = d0 / n
    for k in range(n):                                                                 # only where the lip hangs below it
        ring = tie_out - mf(trimesh.Trimesh(*_offset(inner, -(d0 - k * st))))
        lower = lower + (ring ^ box((GROOVE_X + GAP, -100, SPLIT_Z + k * st - (0.01 if k else 0.0)), (300, 100, SPLIT_Z + (k + 1) * st)))
    screws, nut_slots = [], []
    for x, side in PAW_SCREWS:
        sgn = -1.0 if side == "front" else 1.0
        ys = _skin_y(outer, x, SCREW_Z, sgn)
        wf = ys - sgn * M2["well_depth"]                                               # well floor = head seat = sleeve outer end
        yb = wf - sgn * M2["sleeve"][2]                                                # boss inner face = the sleeve's end (bears on the pad)
        yp = yb - sgn * M2["gap"]                                                       # pad face
        yn0 = yp - sgn * M2["nut_at"]                                                   # nut seat (near face)
        lo_y, hi_y = sorted((ys + sgn * 2.0, yb))
        boss = ycyl(x, SCREW_Z, lo_y, hi_y, M2["boss_r"], 48) ^ o
        paw = paw + (boss ^ box((0, -100, 0), (300, 100, SPLIT_Z - PLANE_GAP)))
        rb_lo, rb_hi = sorted((yb, yb + sgn * BED_RELIEF))
        paw = paw - box((x - M2["boss_r"] - 1, rb_lo, SPLIT_Z - PLANE_GAP - BED_RELIEF), (x + M2["boss_r"] + 1, rb_hi, SPLIT_Z))   # bed-edge relief
        paw = paw - ycyl(x, SCREW_Z, ys + sgn * 5.0, wf, M2["well_r"], 40)              # head well
        paw = paw - ycyl(x, SCREW_Z, wf + sgn * 0.01, yb - sgn * 0.5, M2["sleeve"][0] + 0.0, 32)   # sleeve bore 3.0 (press), through the boss
        paw = paw - ycyl(x, SCREW_Z, wf, yb - sgn * 1.0, 1.15, 24)                      # M2 clearance through the boss
        win = box((x - M2["boss_r"] - 0.4, min(ys, yp) - 1, SPLIT_Z - LIP_DEPTH - 1.0), (x + M2["boss_r"] + 0.4, max(ys, yp) + 1, SPLIT_Z + 0.01))
        lip = lip - win
        p_lo, p_hi = sorted((yp, yp - sgn * M2["pad_t"]))
        pad = box((x - M2["pad_half_x"], p_lo, max(SCREW_Z - M2["boss_r"], KNUCKLE_TOP + 0.6)), (x + M2["pad_half_x"], p_hi, SPLIT_Z)) ^ \
            mf(trimesh.Trimesh(*_offset(inner, -0.15)))                                 # stays 0.6 above the paw's solid floor
        pad = pad - ycyl(x, SCREW_Z, yp + sgn, yp - sgn * (M2["pad_t"] + 1.0), 1.15, 24)   # M2 clearance
        pad = pad - ycyl(x, SCREW_Z, yp + sgn * 0.01, yp - sgn * M2["nut_at"], M2["sleeve"][0], 32)   # 3.0 x 2.1 x 2.0 sleeve (press from the pad face)
        n_lo, n_hi = sorted((yn0, yn0 - sgn * (M2["nut_t"] + 0.2)))
        nut_r = M2["nut_af"] / np.sqrt(3.0) + 0.12
        nut_slots.append(box((x - M2["nut_af"] / 2 - 0.12, n_lo - 0.02, SCREW_Z - nut_r),
                             (x + 30.0, n_hi + 0.02, SCREW_Z + nut_r)))               # clear the approach through the lip and skin
        lower = lower + pad
        y_in = yp - sgn * M2["pad_t"]                                                  # 45 deg gusset over the pad up into the skin
        n = max(1, round((DECK_Z0 - SPLIT_Z) / TIE_STEP)); st = (DECK_Z0 - SPLIT_Z) / n  # equal steps up to the deck's underside
        for k in range(n):
            g_lo, g_hi = sorted((y_in + sgn * min(k, n - 5) * st, yp + sgn * 6.0))     # the last 5 steps one wall up to the deck (no air film under it)
            lower = lower + (box((x - M2["pad_half_x"], g_lo, SPLIT_Z + k * st - (0.01 if k else 0.0)),
                                 (x + M2["pad_half_x"], g_hi, SPLIT_Z + (k + 1) * st + (0.01 if k == n - 1 else 0.0))) ^ tie_out)
        screws.append(dict(side=side, x=x, z=SCREW_Z, y_skin=round(ys, 3), sgn=sgn, well_floor_y=round(wf, 3), nut_y=round(yn0, 3), pad_y=round(yp, 3)))
    lower = lower + lip
    for slot in nut_slots:
        lower = lower - slot
    return dict(palm_lower=lower, paw=paw, outer=o, inner=i, swept=sw, exits=exits, pins=pins, screws=screws,
                skin_cut_mm3=cut_skin)


def _offset(mesh, d):
    """Vertices moved d along the vertex normals (inner skin of the sweep, d < 0 inward)."""
    m = mesh.copy()
    return m.vertices + d * m.vertex_normals, m.faces


def _skin_y(outer, x, z, sgn):
    loc, _, _ = outer.ray.intersects_location([[x, 0.0, z]], [[0.0, sgn, 0.0]])
    return float(loc[np.argmax(sgn * loc[:, 1])][1])


def line_travel(key):
    """Line taken up open -> fist by one digit (mm): each joint's arm x its travel."""
    spec = THUMB if key == "thumb" else FINGER
    return float(sum(a * np.radians(f - o) for a, f, o in zip(spec["arm"], FIST[key], OPEN[key])))


def whiffletree(close=0.0):
    """The floating bar for the nominal vertical-line travel estimate (0 open, 1 fist)."""
    finger_rise = close * line_travel("finger")
    thumb_rise = close * line_travel("thumb")
    zc = WT_Z_OPEN
    h, w = WT_SIZE
    x0, x1, rc = WT_X[0] - 2.2, WT_X[1] + 2.2, 1.0                                         # rounded corners (bed outline)
    bar = hull(*[cyl((x, y, zc - h / 2), (x, y, zc + h / 2), rc, 24) for x in (x0 + rc, x1 - rc) for y in (TY - w / 2 + rc, TY + w / 2 - rc)])
    bar = bar - hull(cyl((WT_X[1] - 0.3, TY, zc - h), (WT_X[1] - 0.3, TY, zc + h), 0.9, 24),     # oblong hole for the looping line
                     cyl((WT_X[1] + 0.3, TY, zc - h), (WT_X[1] + 0.3, TY, zc + h), 0.9, 24))
    bar = bar - ycyl(WT_X[1], zc, -40, 40, WT_PIN[0] / 2, 20)                                # pin bore (press)
    for x in (WT_X[0], 0.5 * sum(WT_X)):
        bar = bar - cyl((x, TY, zc - h), (x, TY, zc + h), LINE_HOLE / 2, 16)
    kr, kd = WT_KNOT                                                                       # knots: the main line's under the bar (it
    bar = bar - cyl((0.5 * sum(WT_X), TY, zc - h), (0.5 * sum(WT_X), TY, zc - h / 2 + kd), kr, 20)   # pulls up), the thumb line's on top
    bar = bar - cyl((WT_X[0], TY, zc + h / 2 - kd), (WT_X[0], TY, zc + h), kr, 20)
    top = zc + h / 2
    for xe, sx in ((x1, 1.0), (x0, -1.0)):                                                  # 45 deg chamfers on the ends' top edges
        n = np.array([sx, 0.0, 1.0]) / np.sqrt(2.0)
        c = np.array([xe - sx * WT_CHAMFER, TY, top]) + 10.0 * n
        bar = bar - m3d.Manifold.cube((20.0, 20.0, 20.0), True).rotate((0.0, 45.0, 0.0)).translate(tuple(c))
    pin = ycyl(WT_X[1], zc, TY - WT_PIN[1] / 2, TY + WT_PIN[1] / 2, WT_PIN[0] / 2, 20)
    pivot = np.array([0.5 * sum(WT_X), TY, zc])
    rise = 0.5 * (finger_rise + thumb_rise)
    tilt = np.degrees(np.arcsin((finger_rise - thumb_rise) / (WT_X[1] - WT_X[0])))
    rotation = rot(1.0, tilt)
    translation = pivot + [0.0, 0.0, rise] - rotation @ pivot
    return place(bar, rotation, translation), place(pin, rotation, translation), zc + rise


# ---------------------------------------------------------------------------------------------- hardware geometry
def sleeves(palm):
    s = None
    for x, y in PALM_HOLES + [EYELET]:
        c = cyl((x, y, DECK_Z0), (x, y, WRIST_Z), SLEEVE_M3[0], 32) - cyl((x, y, DECK_Z0 - 1), (x, y, WRIST_Z + 1), SLEEVE_M3[1], 24)
        s = c if s is None else s + c
    for sc in palm["screws"]:                                                           # the pad sleeves (3.0 x 2.1 x 2.0)
        x, z, yp, sgn = sc["x"], sc["z"], sc["pad_y"], sc["sgn"]
        s = s + (ycyl(x, z, yp, yp - sgn * M2["nut_at"], M2["sleeve"][0], 24) - ycyl(x, z, yp + sgn, yp - sgn * 2.0, M2["sleeve"][1], 20))
    lower = s
    s = None
    for e in palm["exits"]:
        z0 = e["z0"]
        c = cyl((e["x"], e["y"], z0), (e["x"], e["y"], z0 + e["sleeve_len"]), SLEEVE_M3[0], 32) - \
            cyl((e["x"], e["y"], z0 - 1), (e["x"], e["y"], z0 + e["sleeve_len"] + 1), SLEEVE_M3[1], 24)
        s = c if s is None else s + c
    for sc in palm["screws"]:
        x, z, wf, sgn = sc["x"], sc["z"], sc["well_floor_y"], sc["sgn"]
        c = ycyl(x, z, wf, wf - sgn * M2["sleeve"][2], M2["sleeve"][0], 24) - ycyl(x, z, wf + sgn, wf - sgn * 2.5, M2["sleeve"][1], 20)
        s = c + s
    return lower, s


def pin_solids(palm):
    out = {}
    for k, ((x, z), (y0, y1), d) in palm["pins"].items():
        out[f"pin_{k}"] = (ycyl(x, z, y0, y1, d / 2, 32), f"ISO 2338 {d:g} m6 x {y1 - y0:g}", (y0, y1))
    return out


def screw_solids(palm):
    out = {}
    for sc in palm["screws"]:
        x, z, wf, sgn, yn = sc["x"], sc["z"], sc["well_floor_y"], sc["sgn"], sc["nut_y"]
        head = ycyl(x, z, wf, wf + sgn * M2["head_k"], M2["head_r"], 24)
        shank = ycyl(x, z, wf, wf - sgn * M2["len"], 1.0, 16)
        out[f"paw_M2x6_{sc['side']}"] = head + shank
        y0, y1 = sorted((yn, yn - sgn * M2["nut_t"]))
        nut = m3d.Manifold.cylinder(y1 - y0, M2["nut_af"] / np.sqrt(3.0), M2["nut_af"] / np.sqrt(3.0), 6).rotate((-90.0, 0.0, 0.0)).rotate((0.0, 30.0, 0.0))
        nb = nut.bounding_box()
        nut = nut.translate((x - 0.5 * (nb[0] + nb[3]), y0 - nb[1], z - 0.5 * (nb[2] + nb[5])))
        out[f"paw_M2_nut_{sc['side']}"] = nut - ycyl(x, z, y0 - 1, y1 + 1, 1.0, 16)
    return out


def pip_pins(angles=None):
    out = {}
    for name, spec, y in (("finger_front", FINGER, FINGER_Y[0]), ("finger_back", FINGER, FINGER_Y[1]), ("thumb", THUMB, TY)):
        key = "thumb" if name == "thumb" else "finger"
        R, P = chain_frames(spec, (angles or OPEN)[key])[1]
        L = 10.0 if name != "thumb" else 8.0
        d = (THUMB if name == "thumb" else FINGER)["pin_d"][1]
        out[f"pin_{name}_pip"] = (ycyl(P[0], P[2], y - L / 2, y + L / 2, d / 2, 20), f"ISO 2338 {d:g} m6 x {L:g}")
    return out


# ---------------------------------------------------------------------------------------------- servo (renders only)
SERVO = dict(L=23.0, W=12.0, H=27.5, spline=3.4, boss=1.0, ears=32.0, ear_t=1.5, ear_z=20.5, shaft_from_end=5.71)
SERVO_C = np.array([128.0, -3.0, 166.0])   # provisional: stands in the forearm, output to +x; the cradle is stage 4's (later)


def servo_solid():
    S = SERVO; c = SERVO_C
    R = np.c_[[0, 0, 1.0], [0, 1.0, 0], [1.0, 0, 0]]          # local L -> z, W -> y, H -> x (columns)
    def blk(lo, hi):
        return box(lo, hi).transform(np.c_[R, c - R @ np.array([0, 0, S["H"] / 2])].tolist())
    body = blk((-S["L"] / 2, -S["W"] / 2, 0), (S["L"] / 2, S["W"] / 2, S["H"]))
    ears = blk((-S["ears"] / 2, -S["W"] / 2, S["ear_z"]), (S["ears"] / 2, S["W"] / 2, S["ear_z"] + S["ear_t"]))
    shaft = c - R @ np.array([0, 0, S["H"] / 2]) + R @ np.array([S["L"] / 2 - S["shaft_from_end"], 0, S["H"] + S["boss"]])
    spl = cyl(shaft - [S["boss"], 0, 0], shaft + [S["spline"], 0, 0], 2.475, 25)
    spool = cyl(shaft + [S["spline"] - 2.5, 0, 0], shaft + [S["spline"] + 2.5, 0, 0], 5.0) + \
        cyl(shaft + [S["spline"] - 2.5, 0, 0], shaft + [S["spline"] - 1.8, 0, 0], 6.6) + cyl(shaft + [S["spline"] + 1.8, 0, 0], shaft + [S["spline"] + 2.5, 0, 0], 6.6)
    return body + ears + spl, spool, shaft + [S["spline"], 0, 0]


# ---------------------------------------------------------------------------------------------- build + records
def mirror_x(m):
    return m.mirror((1.0, 0.0, 0.0))


def _save(name, m):
    PARTS.mkdir(parents=True, exist_ok=True)
    t = tm(m)
    f = PARTS / f"{name}.npz"
    np.savez_compressed(f, vertices=np.asarray(t.vertices, np.float64), faces=np.asarray(t.faces, np.int64))
    return f, t


def _sha(f):
    import hashlib
    return hashlib.sha256(f.read_bytes()).hexdigest()


ROLES = {"palm_lower": ("printed_structural_connector", "palm"), "palm_paw": ("printed_structural_connector", "palm"),
         "hand_whiffletree": ("printed_structural_connector", "whiffle")}


def build():
    palm = build_palm()
    ph = fingers()
    bar, bar_pin, _ = whiffletree(0.0)
    lower_sl, paw_sl = sleeves(palm)
    pins = pin_solids(palm)
    pips = pip_pins()
    scr = screw_solids(palm)
    R = {}   # name -> (solid, owning_link, role, colour, spec)
    R["R_palm_lower"] = (palm["palm_lower"], "R_forearm", "printed_structural_connector", COLOURS["palm"], None)
    R["R_palm_lower_steel_sleeves"] = (lower_sl, "R_forearm", "compression_limit_sleeves", COLOURS["sleeve"], "4 wrist + 1 eyelet, 4.5 x 3.1 x 5.5")
    R["R_palm_paw"] = (palm["paw"], "R_forearm", "printed_structural_connector", COLOURS["palm"], None)
    R["R_palm_paw_steel_sleeves"] = (paw_sl, "R_forearm", "compression_limit_sleeves", COLOURS["sleeve"], "3 line exits 4.5 x 3.1, 2 M2 2.1 x 3.0 x 1.5")
    for n, m in ph.items():
        R[f"R_{n}"] = (m, f"R_{n}", "printed_structural_connector", COLOURS["finger"], None)
    R["R_hand_whiffletree"] = (bar, "R_forearm", "printed_structural_connector", COLOURS["whiffle"], None)
    R["R_hand_whiffletree_pin"] = (bar_pin, "R_forearm", "fastener", COLOURS["fastener"], f"ISO 2338 {WT_PIN[0]:g} m6 x {WT_PIN[1]:g}")
    for n, (m, spec, _) in pins.items():
        R[f"R_hand_{n}"] = (m, "R_forearm", "fastener", COLOURS["fastener"], spec)
    for n, (m, spec) in pips.items():
        link = "R_thumb_proximal" if "thumb" in n else ("R_finger_front_proximal" if "front" in n else "R_finger_back_proximal")
        R[f"R_hand_{n}"] = (m, link, "fastener", COLOURS["fastener"], spec)
    for n, m in scr.items():
        R[f"R_hand_{n}"] = (m, "R_forearm", "fastener", COLOURS["fastener"], "ISO 7380-1 M2x6" if "x6" in n else "ISO 4032 M2")
    # left = x mirror
    for n in list(R):
        m, link, role, col, spec = R[n]
        R["L_" + n[2:]] = (mirror_x(m), "L_" + link[2:], role, col, spec)
    records = {}
    for n, (m, link, role, col, spec) in R.items():
        f, t = _save(n, m)
        rec = dict(name=n, owning_link=link, role=role, mesh=os.path.relpath(f, ROOT), mesh_sha256=_sha(f), mesh_units="mm",
                   bounds_mm=np.round(t.bounds, 3).tolist(), volume_mm3=round(float(t.volume), 2), color=col,
                   display_group="mechanism", display_groups=["mechanism"], watertight=bool(t.is_watertight),
                   triangles=int(len(t.faces)), hand="robot/body/hand/hand.py build (T-zv3tby)")
        if role.startswith("printed"):
            try:
                rec.update(BOM_CONFIG.mass_record(n, t.volume, basis="closed mesh volume"))
            except Exception as e:  # noqa: BLE001  (a part not declared yet: the bom check names it)
                rec["mass_note"] = f"no declared material: {e}"
        if spec:
            rec["spec"] = spec
        records[n] = rec
    # parts without geometry: the servo (its geometry comes with stage 4's cradle), its 6 V buck, the six torsion springs, the line
    for side in ("R", "L"):
        for n, role, note in (("hand_STS3032_case", "motor", "geometry with stage 4's cradle (stage4_y.py, after T-rvhrzk)"),
                              ("hand_buck_6V", "purchased_module", "on the forearm harness; no geometry yet"),
                              ("hand_line", "cut_material", "Dyneema main line + thumb line + finger-pair line")):
            records[f"{side}_{n}"] = dict(name=f"{side}_{n}", owning_link=f"{side}_forearm", role=role, mesh_units="mm", note=note)
        for jn in JOINTS:                                                           # one torsion spring per joint, in its knuckle pocket
            records[f"{side}_hand_spring_{jn}"] = dict(name=f"{side}_hand_spring_{jn}", owning_link=f"{side}_forearm", role="nominal_hardware",
                                                     mesh_units="mm", note=f"torsion spring on the {jn} pin, in the knuckle pocket")
    joints, controls = joint_records()
    rep = report(palm, ph, records)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "records.json").write_text(json.dumps(dict(records=records, joints=joints, controls=controls), indent=1) + "\n")
    (OUT / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))


JOINTS = {   # name: (spec, band y, phalanx index, parent link, child link)
    "finger_front_mcp": (FINGER, "finger", 0, "forearm", "finger_front_proximal", FINGER_Y[0]),
    "finger_front_pip": (FINGER, "finger", 1, "finger_front_proximal", "finger_front_distal", FINGER_Y[0]),
    "finger_back_mcp": (FINGER, "finger", 0, "forearm", "finger_back_proximal", FINGER_Y[1]),
    "finger_back_pip": (FINGER, "finger", 1, "finger_back_proximal", "finger_back_distal", FINGER_Y[1]),
    "thumb_mcp": (THUMB, "thumb", 0, "forearm", "thumb_proximal", TY),
    "thumb_ip": (THUMB, "thumb", 1, "thumb_proximal", "thumb_distal", TY),
}
CONTROL = "hand_close"


def joint_records():
    """Manifest joints and the control: every joint linearly driven by `hand_close` (0 open .. its range = fist); geometry is
    built at OPEN (joint value 0). Ranges, origins and axes come from hand.bom.yaml joints: (the single source)."""
    joints, controls = [], []
    span = {k: (np.array(FIST[k]) - np.array(OPEN[k])) for k in OPEN}
    c_hi = float(span["finger"][0])
    for side in ("R", "L"):
        controls.append(dict(name=f"{side}_{CONTROL}", range_deg=BOM_CONFIG.joint_range(f"{side}_{CONTROL}")))
        for jn, (spec, key, k, par, ch, y) in JOINTS.items():
            name = f"{side}_{jn}"
            joints.append(dict(name=name, parent=f"{side}_{par}", child=f"{side}_{ch}",
                               origin_world_mm=list(BOM_CONFIG.joint_origin(name)), axis_world_neutral=list(BOM_CONFIG.joint_axis(name)),
                               range_deg=list(BOM_CONFIG.joint_range(name)),
                               driven_by={"linear": {f"{side}_{CONTROL}": round(float(span[key][k]) / c_hi, 6)}}))
    return joints, controls


def joint_geometry():
    """Origins and axes the definition declares (printed by `joints` to paste into hand.bom.yaml)."""
    out = {}
    for jn, (spec, key, k, par, ch, y) in JOINTS.items():
        R, P = chain_frames(spec, OPEN[key])[k]
        ax = [0.0, 1.0, 0.0] if spec["sense"] < 0 else [0.0, -1.0, 0.0]
        o = [round(float(P[0]), 4), round(float(y), 4), round(float(P[2]), 4)]
        out[f"R_{jn}"] = (o, ax)
        out[f"L_{jn}"] = ([-o[0], o[1], o[2]], [ax[0], -ax[1], -ax[2]])
        out[f"{jn}_range"] = [0.0, round(float(sum(FIST[key][:k + 1]) - sum(OPEN[key][:k + 1]) - (sum(FIST[key][:k]) - sum(OPEN[key][:k]))), 3)]
    print(json.dumps(out, indent=1))


def report(palm, ph, records):
    """Measurements (native units)."""
    fist = fingers(FIST)
    paw, lower = palm["paw"], palm["palm_lower"]
    over = {n: round(vol(m ^ (paw + lower)), 2) for n, m in fist.items()}
    over_open = {n: round(vol(m ^ (paw + lower)), 2) for n, m in ph.items()}
    names = list(fist)
    inter = {f"{a} x {b}": round(vol(fist[a] ^ fist[b]), 2) for i, a in enumerate(names) for b in names[i + 1:]
             if a.rsplit("_", 1)[0] != b.rsplit("_", 1)[0] and vol(fist[a] ^ fist[b]) > 0.01}
    lowest = {n: round(float(m.bounding_box()[2]), 2) for n, m in fist.items()}
    walls = {}
    t = tm(palm["outer"])
    for k, ((x, z), _, _) in palm["pins"].items():
        for sgn in (-1.0, 1.0):
            ys = _skin_y(t, x, z, sgn)
            walls[f"{k} skin y {'front' if sgn < 0 else 'back'}"] = round(ys, 2)
    mass = {n: r.get("mass_kg") for n, r in records.items() if n.startswith("R_") and r.get("mass_kg")}
    tr = {k: round(line_travel(k), 2) for k in OPEN}
    closed_bar, _, _ = whiffletree(1.0)
    bar_top = float(closed_bar.bounding_box()[5])
    return {"hand": "robot/body/hand/hand.py (T-zv3tby, concept B)",
            "printed mass per hand g": round(sum(mass.values()) * 1e3, 1), "printed parts g": {k: round(v * 1e3, 2) for k, v in mass.items()},
            "fist: phalanx in palm / paw mm3": over, "open: phalanx in palm / paw mm3": over_open, "fist: phalanx in phalanx mm3": inter,
            "fist: lowest point per phalanx z mm": lowest, "fist bottom below the wrist face mm": round(WRIST_Z - min(lowest.values()), 2),
            "palm skin cut by the finger motion mm3 (above the solid paw)": round(palm["skin_cut_mm3"], 1),
            "line exits": palm["exits"], "pin skin y (outer skin at each pin axis)": walls,
            "line travel open -> fist mm": tr, "whiffletree travel mm": round(float(np.mean(list(tr.values()))), 2),
            "nominal tilted whiffletree at fist (bar only) top z mm": round(bar_top, 3),
            "nominal tilted whiffletree at fist (bar only) deck clearance mm": round(DECK_Z0 - bar_top, 3),
            "watertight": {n: r["watertight"] for n, r in records.items() if n.startswith("R_") and "watertight" in r}}


# ---------------------------------------------------------------------------------------------- compose entry
OLD_HAND = ("palm_lower", "palm_upper", "right_finger", "left_finger", "hand_OEM_case", "hand_OEM_horn", "hand_driven_front_bush",
            "hand_right_rear_bush", "hand_left_rear_bush", "hand_left_front_bush", "palm_lower_steel_sleeves")
OLD_JOINTS = ("finger_opening", "right_finger_opening", "left_finger_opening")


def add_hand(man):
    """compose entry `hand` (hand.bom.yaml, stage pelvis-core): the old geared gripper's parts, joints and control out, this
    hand's parts, joints and control in (records.json of the generator `hand`). -> log lines."""
    f = OUT / "records.json"
    if not f.exists():
        msg = f"WARNING hand: {f.relative_to(ROOT)} missing, the hand is NOT in the manifest; run `.venv/bin/python -B robot/body/bom/make.py hand` first"
        print(msg)
        return [msg]
    d = json.loads(f.read_text())
    old = {f"{s}_{n}" for s in "RL" for n in OLD_HAND}
    oldj = {f"{s}_{n}" for s in "RL" for n in OLD_JOINTS}
    gone = [p["name"] for p in man["parts"] if p["name"] in old]
    man["parts"] = [p for p in man["parts"] if p["name"] not in old and p["name"] not in d["records"]] + \
        [{k: v for k, v in r.items() if k not in ("watertight", "triangles")} for r in d["records"].values()]
    man["joints"] = [j for j in man["joints"] if j["name"] not in oldj and j["name"] not in {x["name"] for x in d["joints"]}] + d["joints"]
    man["controls"] = [c for c in man.get("controls", []) if c["name"] not in oldj and c["name"] not in {x["name"] for x in d["controls"]}] + d["controls"]
    return [f"hand: removed {len(gone)} parts of the geared gripper and its joints, added {len(d['records'])} parts, "
            f"{len(d['joints'])} joints and {len(d['controls'])} controls ({f.relative_to(ROOT)})"]


# ---------------------------------------------------------------------------------------------- renders
def views():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(ROOT / "robot/body/arm"))
    import shoulder_clevis as SC
    from checks import bodylib as F
    VIEWS.mkdir(parents=True, exist_ok=True)
    body = F.Body(json.loads((ROOT / BOM_CONFIG.body_manifest()).read_text()))
    ctx = []
    for n, p in body.parts.items():
        if p.get("mesh") and p["owning_link"] in ("R_forearm", "R_upper_arm") and not any(k in n for k in ("palm", "finger", "thumb", "hand_", "_hand")):
            m = body.mesh(n).copy(); m.apply_transform(body.link_T(p["owning_link"], {}))
            kind = "cover" if p.get("role") == "body_shell" else "mech"
            if "forearm_elbow_to_wrist" in n:
                continue                                                   # stage 4's column becomes the servo cradle (later)
            ctx.append((m, kind))
    palm = build_palm()
    col = lambda c: tuple(np.array(c[:3]) / 255.0)  # noqa: E731
    sv, spool, sh = servo_solid()

    def scene(pose, cut=None):
        sc = []
        half = box((0, cut, 0), (300, 200, 400)) if cut is not None else None
        parts = [(palm["palm_lower"], COLOURS["palm"]), (palm["paw"], COLOURS["palm"])] + \
            [(m, COLOURS["finger"]) for m in fingers(pose).values()]
        if cut is not None:
            bar, pin, _ = whiffletree(0.0 if pose is OPEN else 1.0)
            parts += [(bar, COLOURS["whiffle"]), (sv, COLOURS["servo"]), (spool, COLOURS["whiffle"])]
        for m, c in parts:
            m2 = m ^ half if half is not None else m
            if not m2.is_empty():
                sc.append((tm(m2), col(c)))
        for m, kind in ctx:
            if cut is not None:
                m = tm(mf(m) ^ half)
                if m.is_empty:
                    continue
            sc.append((m, (0.93, 0.90, 0.82) if kind == "cover" else (0.36, 0.36, 0.40)))
        return sc
    cams = (("owner camera", (-0.55, 0.50, -0.67), (0, 0, 1)), ("front (-y)", (0, 1.0, 0), (0, 0, 1)),
            ("side (+x, outside)", (-1.0, 0, 0), (0, 0, 1)), ("from below", (0, 0, 1.0), (0, 1.0, 0)))
    lo, hi, hi_up = np.array([100.0, -40.0, 60.0]), np.array([165.0, 35.0, 185.0]), np.array([175.0, 35.0, 300.0])
    fig, axs = plt.subplots(2, 5, figsize=(32, 16), dpi=70)
    for r, (pl, pose) in enumerate((("open", OPEN), ("fist", FIST))):
        sc = scene(pose)
        for c, (t, d, up) in enumerate(cams):
            img, ext = SC._render(sc, d, up, lo, hi_up if c == 0 else hi, px_mm=0.15)
            if c == 0:
                k = int(img.shape[0] * 0.42); img = img[k:]
            axs[r, c].imshow(img); axs[r, c].set_title(f"{pl}: {t}", fontsize=15); axs[r, c].axis("off")
        img, ext = SC._render(scene(pose, cut=TY), (0, 1.0, 0), (0, 0, 1), lo, hi, px_mm=0.15)
        axs[r, 4].imshow(img); axs[r, 4].set_title(f"{pl}: cut at the thumb band (y {TY}) from the front", fontsize=13); axs[r, 4].axis("off")
    fig.tight_layout()
    f = VIEWS / "hand.png"; fig.savefig(f, facecolor="white"); plt.close(fig)
    print("wrote", f.relative_to(ROOT))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    {"build": build, "views": views, "joints": joint_geometry,
     "report": lambda: print((OUT / "report.json").read_text())}[cmd]()
