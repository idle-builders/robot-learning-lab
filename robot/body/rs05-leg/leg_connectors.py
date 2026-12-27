"""The RS05 leg's five printed connectors, round by design (design_kit/rounding.py), on the places of leg_layout.py.

Kit shapes (docs/design/design-kit.md section 3; what the RS05 changes: design-kit-rs05.md). Main's leg shells leave 10 mm beside each
drum, so every grip on a drum is one flat plate lying in that room, thick enough to take a side fall in bending, instead of
the thin rimmed plates and cups of the first RS05 leg. Nothing wraps a drum's round side where its cable plug goes in.
  hip_yaw     yaw horn -> hip drum's back face: a hub on the horn, a saddle over the drum under the pelvis floor, a medial disc
  pitch_roll  Y: hip drum's output -> the roll servo's horn and idler: a lateral plate, two arms
  thigh       U round the roll servo's case (its lower M2 pairs, front and back) -> knee drum's back face: a medial plate
  shin        I: knee output -> ankle drum's back face: one lateral plate
  ankle       Y: ankle output -> the foot-roll servo's horn and idler: a medial plate, two arms
Every member is a 2D profile with rounded corners, extruded; the body's edges are rounded in one call; bores, head pockets and
dowel pockets are cut last. A clamped hole carries steel tubes of the hardware set (M4: hardware-set.json, RS05 output only).

Each builder returns dict(body=Solid, screws=[row]), R side, body frame, mm; a row: name, thread, opening (on the terminal's face),
axis (out, toward the head), tubes (lengths end to end), washers, length, seat (terminal face to head), hole_depth, terminal."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (HERE, ROOT / "robot/body"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import leg_layout as L  # noqa: E402

# ------------------------------------------------------------------------------------------------ hardware
TUBE = {"M2": (1.75, 1.05), "M3": (2.25, 1.55), "M4": (3.0, 2.05)}     # outer, inner radius (hardware set)
HEAD = {"M2": (1.9, 1.3), "M3": (2.85, 1.65), "M4": (3.8, 2.2)}        # ISO 7380-1 head radius, height
POCKET = {"M2": 2.3, "M3": 3.3, "M4": 4.2}                             # head pocket radius
WASHER_T = {"M3": 0.5}
ROCKER_R = 3.35                                                        # over a horn's centre screw
BOSS_CLEAR = 0.4                                                       # round and over an idler's centre boss
RUN = 1.5                                                              # to a part that moves against this one
# ------------------------------------------------------------------------------------------------ the plates
PLATE_T = 5.5                  # a drum plate beyond the 1.5 mm it stands off a turning face
OUT_T = RUN + PLATE_T          # output face to a hub plate's outer face
Y_OUT_T = dict(hip_pitch=RUN + 8.0, ankle_pitch=RUN + 6.5)     # the Ys': a roll servo's stall twists the plate's end where its horn arm stands
BACK_T = 6.5                   # back face to a disc's outer face
HIP_BACK_T = 9.0               # the hip's; its plate stands PAD_H off the drum outside a pad, so the corner under the saddle has room for a round
PAD_H, HIP_PAD_R, HIP_ROOT_R = 1.2, 22.4, 5.0
HUB_R = 19.0                   # a hub plate's end round the output: M4 circle 12 + tube 3 + 4 mm
PAD_R = 16.2                   # the pad on the flange (r 15) and out over the groove: 1.2 mm round the M4 tubes, 1.3 to the housing ring (r 17.5)
DISC_R = 24.0                  # a back disc: M3 circle 19.25 + tube 2.25 + 2.5 mm
ARM_T, ARM_R = 4.0, 11.0       # a servo arm: thickness, end round its axis (bolt circle 7 + tube 2.25 + 1.75)
SADDLE_HALF = 27.0             # half width of the hip saddle: its sides run down in front of and behind the drum; flat, the front one is the bed (up +y)
SADDLE_END = 62.0              # its lateral end, under the neck: the hip Y's arm roots turn past beyond it
SLOT_HALF, SLOT_X = 12.0, 41.0  # the slot over the drum's crown: half width, its lateral end
SADDLE_LOW = 6.0               # down to this far over the drum's axis (the cable socket looks down, below them)
NECK_R, NECK_TOP = L.CAP_RIB["neck_r"], 264.8          # the neck round the yaw screws' pockets, up under the chassis' yaw mount
YAW_HUB_R, YAW_POCKET_R = 11.0, 3.1     # head pockets and centre hole alike: 0.8-0.9 mm between and outside them
YAW_SWING_R = 46.8             # nothing of the yaw link further from its axis: the pelvis wall starts at r 48
SHELL_R = 5.0                  # the upright outer corners a leg shell passes: the thigh's plate at its cheeks
BEVEL = 2.5                    # the shin plate's outer rim; 2.8 mm stay to the M4 heads' pockets
ROOT_R = 3.0                   # inner corners that carry a twist: a Y's arm roots, the hip saddle's underside at its plate (1 mm: local ratio 1.24, 0.88)
EDGE_R = (0.4, 1.0)            # rounds of the bodies' edges (convex, concave)
CORNER_R = (2.0, 2.0)          # 2D corner rounds (convex, concave)


# ------------------------------------------------------------------------------------------------ helpers
def hull(circles):
    """The tangent hull of circles [(u, v, r)] (r 0: a corner) as a 2D sketch."""
    from design_kit import rounding as R
    pts = []
    for i, (u, v, r) in enumerate(circles):
        for k, (a, b, q) in enumerate(circles):
            if k == i:
                continue
            d = np.array([a - u, b - v], float); D = np.linalg.norm(d)
            if D <= abs(r - q):
                continue
            t, e = np.arctan2(d[1], d[0]), np.arccos((r - q) / D)
            for g in (t + e, t - e):
                n = np.array([np.cos(g), np.sin(g)])
                if all(np.dot(n, [c[0], c[1]]) + c[2] <= np.dot(n, [u, v]) + r + 1e-7 for c in circles):
                    pts.append((u + r * n[0], v + r * n[1]))
    c = np.mean(pts, 0)
    pts = sorted(pts, key=lambda q: np.arctan2(q[1] - c[1], q[0] - c[0]))
    keep = [p for i, p in enumerate(pts) if np.hypot(*np.subtract(p, pts[i - 1])) > 1e-6]
    sk = R.polygon(keep)
    for u, v, r in circles:
        if r > 0:
            sk = sk + R.circle((u, v), r)
    return sk.clean()


def cyl(p, axis, r, a0, a1):
    """A cylinder of radius r about the line p + t axis, t a0..a1."""
    from design_kit import connector as KC
    p, a = np.asarray(p, float), np.asarray(axis, float)
    return KC.cyl(tuple(p + a * a0), tuple(p + a * a1), r)


class Screws:
    """The screws of one connector and the holes they need: tube bores, head pockets."""

    def __init__(self, name):
        self.name, self.rows, self.cuts = name, [], []

    def add(self, group, thread, openings, axis, tubes, length, terminal, depth, washers=0, pocket=40.0, start=0.0, pocket_r=None):
        """openings on the terminal's face; start: the tubes stand this far over it (0 on the face)."""
        seat = start + sum(tubes) + washers * WASHER_T.get(thread, 0.0)
        for i, o in enumerate(openings):
            o, a = np.asarray(o, float), np.asarray(axis, float)
            self.cuts += [cyl(o, a, TUBE[thread][0], start - 1.0, start + sum(tubes) + 0.01), cyl(o, a, pocket_r or POCKET[thread], start + sum(tubes), pocket)]
            self.rows.append(dict(name=f"{self.name}_{group}_{i}", thread=thread, opening=o.tolist(), axis=a.tolist(), tubes=list(tubes), start=start,
                                  washers=washers, length=length, seat=seat, engagement=round(length - seat, 3), hole_depth=depth, terminal=terminal))


def solids_of(rows):
    """The screws' own solids: {screw name: Solid} and the tubes [Solid], [washer Solid]."""
    from design_kit import connector as KC
    screws, tubes, washers = {}, [], []
    for r in rows:
        o, a, t = np.array(r["opening"]), np.array(r["axis"]), r["thread"]
        d = int(t[1:]) / 2.0
        hr, hh = HEAD[t]
        shank = cyl(o, a, d, r["seat"] - r["length"], r["seat"] + 0.2)
        screws[f"{r['name']}_{t}x{r['length']:g}"] = KC.boolean("fuse", cyl(o, a, hr, r["seat"], r["seat"] + hh), [shank])
        at = r["start"]
        for q in r["tubes"]:
            tubes.append(KC.boolean("cut", cyl(o, a, TUBE[t][0], at, at + q), [cyl(o, a, TUBE[t][1], at - 1, at + q + 1)]))
            at += q
        for _ in range(r["washers"]):
            washers.append(KC.boolean("cut", cyl(o, a, 3.0, at, at + WASHER_T[t]), [cyl(o, a, 1.6, at - 1, at + 1)]))
            at += WASHER_T[t]
    return screws, tubes, washers


def drum_output(S, joint):
    """A hub's holes on a drum's output: 6 x M4 x 8 on 4.5 mm tubes (3.5 mm of thread, the maker's depth), dowel pockets."""
    x = L.faces(joint)[0]
    a = (float(L.DRUMS[joint]["out"]), 0.0, 0.0)
    S.add("output", "M4", [(x, *p) for p in L.terminals(joint, "output")], a, (4.5,), 8.0, f"{joint} RS05 output", 3.5)
    S.cuts += [cyl((x, *p), a, 2.15, -1.0, 3.4) for p in L.terminals(joint, "dowel")]


def drum_back(S, joint):
    """A disc's holes on a drum's back face: 4 x M3 x 12 on 4 mm tubes (6.1 mm of thread under the 1.9 mm counterbore)."""
    x = L.faces(joint)[1]
    S.add("case", "M3", [(x, *p) for p in L.terminals(joint, "back")], (-float(L.DRUMS[joint]["out"]), 0.0, 0.0), (4.0,), 12.0, f"{joint} RS05 case", 10.0)


def insert_holes(stage):
    """The holes for a stage's shell inserts (leg_layout.SHELL_SITES): M2 x 3 brass, hole 3.2 x 3.3, a 2.4 tip bore 1.5 on."""
    through = lambda d: stage == "thigh" and d[1] > 0                     # the back cheek is 3.8 thick: 3.3 deep would leave a skin  # noqa: E731
    return [h for p, d in L.shell_sites(stage) for h in (cyl(p, d, 1.6, -4.8 if through(d) else -3.3, 1.0), cyl(p, d, 1.2, -4.8, -3.0))]


def inserts(stage):
    """The brass inserts themselves, flush with the face: the 3.2 hole with the M2 minor diameter as bore, as main's."""
    from design_kit import connector as KC
    return [KC.boolean("cut", cyl(p, d, 1.6, -3.0, 0.0), [cyl(p, d, 1.567 / 2, -4.0, 1.0)]) for p, d in L.shell_sites(stage)]


def finish(body, S, level, extra=(), concave=EDGE_R[1]):
    from design_kit import connector as KC, rounding as R
    if level != "draft":
        body = R.round_body(body, EDGE_R[0], concave, what=S.name)
    return KC.largest(KC.cut_all(body, [*S.cuts, *extra, *insert_holes(S.name)]))


def side_plate(grip, y0, y1, z0, z1, r=6.0):
    """A drum plate's outline (y, z) that ends in a straight foot or head: the grip circle's tangent hull into upright sides y0 and y1, which
    run from z1 (nearer the grip) to a level end at z0. Members standing on it share those sides and that end and stop 2 mm short of z1, so
    no two faces lie close and no edge meets the arc's start."""
    from design_kit import rounding as R
    return (hull([grip, (y0 + r, z1, r), (y1 - r, z1, r)]) + R.rect(y0, y1, *sorted((z0, z1)))).clean()


def bevel(body, where):
    """The edges picked by where(midpoint) beveled BEVEL at 45 deg."""
    from build123d import Solid
    from design_kit import connector as KC
    es = [e for e in body.edges() if where((e.center().X, e.center().Y, e.center().Z)) or where(tuple(e @ 0.5))]
    return KC.largest(Solid.chamfer(body, BEVEL, None, es))


def corner_rounds(body, where, what):
    """The upright outer edges picked by where(midpoint), rounded SHELL_R before the body's own rounds."""
    from design_kit import connector as KC
    es = [(e, SHELL_R) for e, convex in KC.sharp_edges(body, where=where) if convex]
    out = KC.fillet_edges(body, es) if es else None
    if out is None:
        raise RuntimeError(f"{what}: {len(es)} outer corners not rounded")
    return out


def servo_y(joint, servo, plate_x, edge, head, foot):
    """The two Y connectors: a plate in the slab plate_x from the hub on a drum's output down to a level foot at z `edge` (over the servo's
    sweep), and an arm from each end to the servo's horn and idler, lying on their faces. In the slab an arm runs from z `foot` (below the
    plate, beside the servo's case) to `head`; the plate's ends stand upright 8 mm further. Arms and plate share the slab's outer face and
    the ends. Returns the unrounded body."""
    from design_kit import rounding as R
    d = L.DRUMS[joint]
    (ax, az_), hy, iy = servo["axis"], servo["horn_y"], servo["idler_y"]
    (x0, x1), xf = sorted(plate_x), L.faces(joint)[0]
    far = x1 if abs(x1 - xf) > abs(x0 - xf) else x0                           # the slab's outer face
    plate = R.extrude(side_plate((*d["axis"], HUB_R), hy - ARM_T, iy + ARM_T, edge, head + 8.0).faces()[0], "x", x0, x1)
    pad = R.extrude(R.circle(d["axis"], PAD_R).faces()[0], "x", *sorted((xf, 0.5 * (x0 + x1))))
    arm = hull([(ax, az_, ARM_R), (far, foot, 0.0), (far, head, 0.0)]).faces()[0]
    return R.fuse(plate, pad, R.extrude(arm, "y", hy - ARM_T, hy), R.extrude(arm, "y", iy, iy + ARM_T))


def y_roots(joint):
    """Concave radii of a Y: 1 mm round the hub's pad (it stands 1.5 mm), ROOT_R at the arms."""
    zc = L.DRUMS[joint]["axis"][1]
    return lambda m: EDGE_R[1] if abs(m[2] - zc) < 1.0 else ROOT_R


def servo_holes(S, servo, group):
    """An arm pair's holes on 4 mm tubes: horn 4 x M3 x 8 on two washers (through its 2.5 mm flange and no
    further: the case turns behind it), idler 3 x M3 x 6 on 3 mm."""
    from design_kit import rounding as R
    c = servo["axis"]
    S.add(f"{group}_horn", "M3", [(x, servo["horn_y"], z) for x, z in L.bolt4(c)], (0, -1, 0), (4.0,), 8.0, f"{group} servo horn", 2.5, washers=2)
    S.add(f"{group}_idler", "M3", [(x, servo["idler_y"], z) for x, z in L.bolt4(c) if z > c[1] - 1.0], (0, 1, 0), (3.0,), 6.0, f"{group} servo idler", 2.1)
    br, by = servo["boss"]
    r, iy = br + BOSS_CLEAR, servo["idler_y"]
    # the idler's centre boss stands 0.8 mm proud: the servo comes up from below, the boss along a groove over the lower screw's
    # place, which stays empty (owner 2026-12-09: leave the one hole in the hub's path empty; two tubes at 90 deg leave 5.4 for its 6 mm)
    groove = R.extrude(max(R.stadium(c, (0.0, -1.0), r, 40.0).clean().faces(), key=lambda f: f.area), "y", iy - 1.0, by + BOSS_CLEAR)
    # the idler arm's end 3 mm thick, as its tubes (single pockets left 0.3 mm walls to the centre hole)
    face = cyl((c[0], iy, c[1]), (0, 1, 0), ARM_R + 1.5, 3.0, 40)
    return [cyl((c[0], servo["horn_y"], c[1]), (0, -1, 0), ROCKER_R, -1, 40), cyl((c[0], iy, c[1]), (0, 1, 0), r, -1, 40), groove, face]


# ------------------------------------------------------------------------------------------------ the parts
def pitch_roll(level="final"):
    """Y on the hip drum's lateral output down to the roll servo. The plate's lower edge clears the roll case's top corners (r 16
    about the roll axis) where the case turns under it."""
    S = Screws("pitch_roll")
    x = L.faces("hip_pitch")[0]
    edge = L.ROLL["axis"][1] + np.sqrt((L.ROLL["corner_r"] + RUN) ** 2 - (x + RUN - L.ROLL["axis"][0]) ** 2)
    body = servo_y("hip_pitch", L.ROLL, (x + RUN, x + Y_OUT_T["hip_pitch"]), edge, edge + 12.0, edge - 9.0)
    drum_output(S, "hip_pitch")
    return dict(body=finish(body, S, level, concave=y_roots("hip_pitch"), extra=servo_holes(S, L.ROLL, "roll")), screws=S.rows)


def ankle(level="final"):
    """Y on the ankle drum's medial output down to the foot-roll servo, whose medial corner turns under the plate's lower edge."""
    S = Screws("ankle")
    x = L.faces("ankle_pitch")[0]
    ax, z = L.FOOT["axis"]
    r = np.hypot(ax - L.FOOT["case_x"][0], L.FOOT["case_z"][1] - z)
    edge = z + r + RUN
    body = servo_y("ankle_pitch", L.FOOT, (x - RUN, x - Y_OUT_T["ankle_pitch"]), edge, edge + 12.0, edge - 6.0)
    drum_output(S, "ankle_pitch")
    return dict(body=finish(body, S, level, concave=y_roots("ankle_pitch"), extra=servo_holes(S, L.FOOT, "roll")), screws=S.rows)


def shin(level="final"):
    """I: one flat lateral plate from the knee's output to the ankle drum's back face, the tangent hull of the two grips. It
    stands 1.5 mm off the knee's housing ring; pads fill that on the flange and on the ankle's back face."""
    from design_kit import rounding as R
    S = Screws("shin")
    x = L.faces("knee")[0]
    k, a = L.DRUMS["knee"]["axis"], L.DRUMS["ankle_pitch"]["axis"]
    plate = R.extrude(hull([(*k, HUB_R), (*a, DISC_R + 1.0)]).faces()[0], "x", x + RUN, x + OUT_T)
    plate = bevel(plate, lambda m: abs(m[0] - x - OUT_T) < 0.1)                      # its outer rim, toward the leg shell
    pads = [R.extrude(R.circle(c, r).faces()[0], "x", x, x + 3.0) for c, r in ((k, PAD_R), (a, L.CASE_R))]
    drum_output(S, "knee")
    drum_back(S, "ankle_pitch")
    # the cover's front posts: a bar between the drums, clear of the knee drum and the thigh's plate turning over it
    y, z = L.SHELL_SITES["shin"]["front"][0][1:]
    bar = R.extrude(R.rounded(R.rect(y, y + 8.0, z - 4.2, z + 4.2), 1.0, 1.0), "x", 36.0, x + RUN + 1.0)
    return dict(body=finish(R.fuse(plate, *pads, bar), S, level), screws=S.rows)


def thigh(level="final"):
    """U round the roll servo's case, open to the side: a medial plate up from the knee drum's back face, a cheek forward and one
    behind the case on its lower M2 pairs. The cheeks stop under the hip Y's arms (they turn about the roll axis on the same faces)
    and over the knee drum."""
    from design_kit import rounding as R
    S = Screws("thigh")
    x = L.faces("knee")[1]
    x0 = x - BACK_T
    k, V = L.DRUMS["knee"]["axis"], L.ROLL
    # the cheeks stand off the case: its lands are 0.19 (front) and 0.21 mm (back) proud of the openings, ribs beside them 1.3 and 1.9 mm higher
    land = 0.21
    fy, by = V["front_y"] - land, V["back_y"] + land
    fi, bi = fy - 1.3, by + 2.2                                          # the cheeks' inner faces
    y0, y1 = fy - 6.0, by + 6.0                                          # their outer faces: flush with the tubes' ends (3 + 3 mm from the lands)
    z0 = k[1] + L.CASE_CLEAR_R + 0.8                                     # the cheeks' lower edge, over the drum
    ztop = V["axis"][1] - ARM_R - RUN                                    # the hip Y's arms turn above
    zp = V["front"][0][1] + 5.0                                          # the plate ends with the front cheek (the pelvis passes it)
    zb = 167.0                                                           # the back cheek goes higher: the shell's back inserts, over that shell's lower edge
    x1 = V["front"][0][0] + 4.75
    zt = min(ztop, zp)
    plate = R.extrude(side_plate((*k, DISC_R), y0, y1, zt, z0 - 2.0).faces()[0], "x", x0, x)
    cheeks = [R.extrude(R.rounded(R.rect(x, x1, z0, zt), 3.0, 2.0, skip=[(x, z0), (x, zt)]), "y", y0, fi),
              R.extrude(R.rounded(R.rect(x, x1, z0, zb), 3.0, 2.0, skip=[(x, z0)]), "y", bi, y1)]
    pads = [cyl((px, V["back_y"], pz), (0, 1, 0), 3.0, land, bi - V["back_y"] + 1.0) for px, pz in V["back"]]
    pads += [cyl((px, V["front_y"], pz), (0, -1, 0), 3.0, land, V["front_y"] - fi + 1.0) for px, pz in V["front"]]
    S.add("roll_case_front", "M2", [(px, V["front_y"], pz) for px, pz in V["front"]], (0, -1, 0), (3.0, 3.0), 10.0, "roll servo case", 3.9, start=land)
    S.add("roll_case_back", "M2", [(px, V["back_y"], pz) for px, pz in V["back"]], (0, 1, 0), (3.0, 3.0), 10.0, "roll servo case", 4.8, start=land)
    drum_back(S, "knee")
    from design_kit import connector as KC
    body = corner_rounds(R.fuse(plate, *cheeks), lambda m: abs(m[0] - x0) < 0.1 and z0 < m[2] < zt, "thigh")
    if level != "draft":
        body = R.round_body(body, EDGE_R[0], 0.75, what="thigh", convex_first=True)
    body = KC.largest(KC.boolean("fuse", body, pads))
    # the drum's own round under the cheeks, and the case with its lugs
    return dict(body=finish(body, S, "draft"), screws=S.rows)


def hip_yaw(level="final"):
    """The yaw horn's hub, a saddle over the hip drum under the pelvis floor, and a medial disc on the drum's back face. The saddle
    fills what the torso leaves: its underside is the drum's round, its top the floor's cone about the yaw axis less 1.5 mm. It ends
    with the drum: the hip Y turns beyond its output face, only the neck reaches over that, above the Y's front arm."""
    from design_kit import connector as KC, rounding as R
    S = Screws("hip_yaw")
    xf, x = L.faces("hip_pitch")
    c, (yx, yy), hz = L.DRUMS["hip_pitch"]["axis"], L.YAW["axis"], L.YAW["horn_z"]
    x0 = x - HIP_BACK_T
    # the top (x, z): level under the floor round the neck, then down to the disc's outer face; every corner (y +-SADDLE_HALF) 1.5 mm
    # under the floor there
    floor = lambda px: float(np.interp(np.hypot(px - yx, SADDLE_HALF), *np.transpose([q for q in L.YAW_FLOOR if q[1] < 260]))) - RUN  # noqa: E731
    xs = 39.0
    top, low = floor(xs), floor(x0) - 0.1
    prism = R.extrude(R.polygon([(x0 - 5.0, 190.0), (xf + 5.0, 190.0), (xf + 5.0, top), (xs, top), (x0, low), (x0 - 5.0, low)]).faces()[0], "y", c[0] - 40.0, c[0] + 40.0)
    block = R.rect(c[0] - SADDLE_HALF, c[0] + SADDLE_HALF, c[1] + SADDLE_LOW, 262.0)
    sec = max((block - R.circle(c, L.CASE_CLEAR_R)).faces(), key=lambda f: f.area)
    end = (R.circle(c, SADDLE_HALF) + R.rect(c[0] - SADDLE_HALF, c[0] + SADDLE_HALF, c[1], 262.0)).clean()       # disc and saddle end as one plate, its sides upright
    body = KC.boolean("common", KC.unify(KC.boolean("fuse", R.extrude(sec, "x", x - PAD_H, SADDLE_END), [R.extrude(end.faces()[0], "x", x0, x - PAD_H)])), [prism])
    # over the drum's crown the torso leaves under a millimetre toward the disc: open there, the two sides carry
    slot = R.rounded(R.rect(x - PAD_H, SLOT_X, c[0] - SLOT_HALF, c[0] + SLOT_HALF), 5.0, 1.0, skip=[(x - PAD_H, c[0] + s_ * SLOT_HALF) for s_ in (-1, 1)])
    body = KC.boolean("cut", body, [R.extrude(slot, "z", c[1] + 5.0, 270.0)])
    # the neck stands on the saddle's level top, up to under the chassis' yaw mount
    neck = KC.cyl((yx, yy, top), (yx, yy, NECK_TOP), NECK_R)
    hub = KC.cyl((yx, yy, NECK_TOP - 4.0), (yx, yy, hz), YAW_HUB_R)
    body = KC.boolean("common", KC.largest(KC.boolean("fuse", KC.largest(body), [neck, hub])), [KC.cyl((yx, yy, 150.0), (yx, yy, 300.0), YAW_SWING_R)])
    body = KC.unify(KC.largest(body))
    S.add("yaw_horn", "M3", [(px, py, hz) for px, py in L.bolt4((yx, yy))], (0, 0, -1), (4.0, 4.0), 12.0, "yaw servo horn", 2.5, pocket=hz - NECK_TOP + 1.0, pocket_r=YAW_POCKET_R)
    drum_back(S, "hip_pitch")
    if level != "draft":
        under = lambda m: HIP_ROOT_R if abs(m[2] - c[1] - SADDLE_LOW) < 0.1 else 1.0 if abs(m[0] - x + PAD_H) < 0.1 else 0.5  # noqa: E731
        body = R.round_body(body, EDGE_R[0], under, what="hip_yaw")
    pad = R.extrude(R.circle(c, HIP_PAD_R).faces()[0], "x", x - PAD_H - 0.5, x)
    body = KC.largest(KC.boolean("fuse", body, [pad]))
    # the heads in close pockets inside the hub, below it one round room for all four (single ones left 0.35 mm walls to the centre hole)
    room = [cyl((yx, yy, hz), (0, 0, -1), YAW_POCKET_R, -1, 40), cyl((yx, yy, hz), (0, 0, -1), L.BOLT_R + POCKET["M3"] + 0.1, hz - NECK_TOP + 0.5, 40)]
    return dict(body=finish(body, S, "draft", extra=room), screws=S.rows)


PARTS = {"hip_yaw": hip_yaw, "pitch_roll": pitch_roll, "thigh": thigh, "shin": shin, "ankle": ankle}

if __name__ == "__main__":
    import time
    level = "draft" if "--draft" in sys.argv else "final"
    for n in [a for a in sys.argv[1:] if not a.startswith("-")] or PARTS:
        t0 = time.time()
        out = PARTS[n](level)
        b = out["body"]; bb = b.bounding_box()
        print(f"{n}: {b.volume * 1.06e-3:.1f} g PAHT-CF, {len(b.solids())} solid, valid {b.is_valid if isinstance(b.is_valid, bool) else b.is_valid()}, "
              f"x {bb.min.X:.1f}..{bb.max.X:.1f} y {bb.min.Y:.1f}..{bb.max.Y:.1f} z {bb.min.Z:.1f}..{bb.max.Z:.1f}, {len(out['screws'])} screws, {time.time() - t0:.1f} s", flush=True)
