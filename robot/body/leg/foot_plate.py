"""Foot plate, round by design (owner 2026-12-19: redesign the slow legacy parts as new parts; Idle T-d55sfd).

The printed body of R_foot_monocoque_combined, built from the design kit instead of editing the TopOpt foot STEP: a U
round the ankle-roll ST3215 case (design-kit section 3), the sole slab as its bar and two flat side walls that carry the
four case sleeves, a block across the case's -x end, and the two boot retention bosses. Every profile is rounded in 2D
before it is extruded; the fused body has its concave edges rounded in one fillet call and its convex edges in one more,
before any cut; every cutter is a solid of revolution whose mouth flares out in its own profile. No search afterwards.

R side, body frame (+x R side, -y face, +z up), mm; the left plate is the x mirror. The interfaces are today's:
  sole      the old plate's plan outline (its r 22 lobes; the TopOpt chain's spline steps and fins replaced by lines,
            the corners rounded in 2D), bed z SOLE_Z, top SLAB_TOP (the boot's slide strip and the pads' seats)
  walls     contact layers on the case's flat faces (y CASE_FACE), stepped back past its raised panels (PANEL_*), outer
            layers to the head seats; both stay out of the roll output's circle (OUT_R about ROLL_AXIS, the old cut) but
            for a rim round each sleeve next to the horn / idler (RIM_R)
  sleeves   the hardware set's M2 tubes slip into SLIP_D bores from the case face; heads seat on the +y wall's face, the -y
            heads on two washers in a counterbore (CBORE_R) whose floor is the tube's end
  bosses    the boot halves' retention bosses at the shell pass's sites, a brass M2 x 3 heat-set insert flush with each face
The jobs that keep an edge sharp: the bed and its first layers, the case contact faces, the sleeve and insert bores'
ends (press lands, head seats, bore floors)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "robot/body") not in sys.path:
    sys.path.insert(0, str(ROOT / "robot/body"))

# ------------------------------------------------------------------------------------------------ parameters
SOLE_Z, SLAB_TOP = 2.0, 5.4          # bed and slab top (the old plate's; the boot pads and the slide strip sit on them)
TOP_Z = 13.8                         # wall and end-block top (the old plate's; the coupler sweeps above z 25 there)
OUTLINE_CORNER_R = (2.0, 2.0)        # 2D rounds of the outline's corners (convex, concave)
# the plan outline: lines and r 22 arcs (centre) of the old plate; spline steps and fins of the TopOpt chain made lines
OUTLINE = [((17.6, 9.0), None), ((17.6, -45.45), (39.6, -45.45)), ((18.8, -52.617), None), ((30.5, -53.434), (51.0, -45.45)),
           ((51.0, -67.45), None), ((67.0, -67.45), (67.0, -45.45)), ((83.0, -60.55), None), ((89.6, -60.55), (73.6, -45.45)),
           ((95.6, -45.45), None), ((95.6, 9.0), (73.6, 9.0)), ((89.693, 24.0), None), ((83.0, 24.0), None),
           ((83.0, 37.45), (67.0, 22.35)), ((67.0, 44.35), None), ((45.5, 44.35), None), ((40.635, 41.755), (51.0, 22.35)),
           ((34.907, 37.35), None),
           ((34.907, 24.0), (51.0, 9.0)), ((30.5, 16.984), None), ((18.8, 16.167), (39.6, 9.0))]
# (point, arc centre or None): the segment from this point to the next is an arc about the centre, else a line. The heel's
# rear edge runs on straight to x 45.5 and meets the medial corner arc on its tangent (the heel boss's face, y 44.35, stays
# flat over its insert hole: the old arc fell 0.47 mm short of it at x 46.5; up to 0.7 mm more plate there)

ROLL_AXIS = (67.0, 19.0)             # the foot-roll output axis (x, z), along y
OUT_R = 11.2                         # the walls stay out of this circle about the output (the old plate's cut: horn and
                                     # idler dia 19.2, the coupler's rings r 10.5 and its hub turn on it)
RIM_R = 2.65                         # printed rim round a sleeve bore inside OUT_R (the old RIM: 0.85 round the 3.6 bore,
                                     # 0.95 to the horn / idler disc)
CASE_FACE = (14.8, -17.2)            # the case's flat +y / -y faces where the walls bear (contact)
PY_TOP = 11.7                        # +y wall top: 0.3 under the case's raised panel (proud to 15.9 above z 12 over x
                                     # 32.7..58); 1.15 over the sleeve bores
PY_TOP_SLOPE = (54.5, 10.6)          # from x 54.5 the top slopes to z 11.2 at the wall's end, so it runs onto the x 58.7
                                     # rim (top z 11.4) before it meets the OUT_R circle (a step there, or the top meeting
                                     # the circle 0.4 mm from the rim, left edges OCC could not round)
PANEL_NY = (-19.8, 37.31, 49.7, 9.77) # -y raised panel: proud to -19.8 over x 37.31..49.7 above z 9.77
NY_PANEL_GAP = 0.25                  # -y: the wall dips round the panel, its sides and floor this far off it (1.0 mm left
                                     # to the x 34.25 bore)
X_IN = 31.6                          # the end block's face toward the case's -x end (case at 31.89)
BLOCK_Y1 = 8.0                       # the end block's +y face: its corner on the outline's straight medial edge (to the +y
                                     # case face it met the outline's corner arc and left edges OCC could not round); the
                                     # +y wall stands on its own, under the panel's height
WALL_X0 = 25.6                       # the walls start here (inside the end block on -y)
WALL_X1 = 63.8                       # where the walls end beyond the outer sleeves (the old ears' reach)
PY_OUT = 18.8                        # +y wall face = the tubes' end = head seat (tube 4.0 from the case face)
NY_OUT = -21.2                       # -y wall face = the tubes' end; two ISO 7092 washers on it, head seat -21.8
SLIP_D = 3.6                         # sleeve bore: the set's dia 3.5 tube + 0.05 a side (pushed in by hand)
PROFILE_R = (1.0, 0.6)               # 2D rounds of the wall and boss profiles (convex, concave)
EDGE_R = (0.5, 1.0)                  # 3D rounds of the body's edges (convex, concave)
FIRST_LAYERS = 1.05                  # above the bed: edges kept sharp (a round there leaves the ceilings unsupported)
MOUTH_R = 0.5                        # flare of a cutter's mouth
POCKETS = [((46.5, 7.5), 5.0), ((58.0, -1.5), 5.5), ((73.5, -13.0), 7.5), ((44.5, -49.0), 4.0)]   # weight pockets in the
POCKET_DEPTH, POCKET_FLOOR_R = 2.0, 1.0                    # slab top (the old four, moved and shrunk 1.2+ mm off the walls' and the toe boss's roots)
END_BORE = (-1.2, 9.9, 2.7)          # (y, z, r) the bore along x through the end block (the old r 3.0 at z 8.3: raised and
END_FLARE = 0.4                      # narrowed so its flared mouths clear the root and top rounds of the block's faces)
BOSS_R = 1.5                         # 2D rounds of the boss profiles
INSERT_FLARE = 0.4                   # flare of the insert holes' mouths


# ------------------------------------------------------------------------------------------------ 2D
def _outline():
    """The plan outline as a face in (x, y), corners rounded in 2D."""
    from build123d import Face, Line, ThreePointArc, Vector, Wire
    from design_kit.shape_helpers import fillet_2d_face
    edges = []
    for i, (p, c) in enumerate(OUTLINE):
        q = OUTLINE[(i + 1) % len(OUTLINE)][0]
        if c is None:
            edges.append(Line(Vector(*p, 0), Vector(*q, 0)))
        else:
            a0, a1 = np.arctan2(p[1] - c[1], p[0] - c[0]), np.arctan2(q[1] - c[1], q[0] - c[0])
            d = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi          # the short way round
            r = float(np.hypot(p[0] - c[0], p[1] - c[1]))
            m = (c[0] + r * np.cos(a0 + d / 2), c[1] + r * np.sin(a0 + d / 2))
            edges.append(ThreePointArc(Vector(*p, 0), Vector(*m, 0), Vector(*q, 0)))
    f = Face(Wire(edges))
    return fillet_2d_face(f, OUTLINE_CORNER_R[0], r_inner=OUTLINE_CORNER_R[1])


def _rect(x0, x1, z0, z1):
    from build123d import Pos, Rectangle
    return Pos((x0 + x1) / 2, (z0 + z1) / 2) * Rectangle(x1 - x0, z1 - z0)


def _circle(c, r):
    from build123d import Circle, Pos
    return Pos(*c) * Circle(r)


def _rounded(sk):
    """Every corner of a 2D sketch rounded (PROFILE_R)."""
    from design_kit.shape_helpers import fillet_2d_face
    f = max(sk.faces(), key=lambda q: q.area)
    return fillet_2d_face(f, PROFILE_R[0], r_inner=PROFILE_R[1])


def _wall_profile(x0, x1, top, rims, notch=None):
    """A wall in (x, z): x0..x1 from inside the slab up to the polyline `top` [(x, z)] (left to right), out of the OUT_R
    circle, plus a RIM_R disc round each sleeve in `rims`, minus `notch` (x0, x1, z0) (a dip over a raised case panel),
    corners rounded in 2D."""
    from build123d import Polygon
    z0 = SOLE_Z + 0.5
    sk = Polygon(*([(x0, z0), (x1, z0)] + [(x1, top[-1][1])] + list(reversed(top)) + [(x0, top[0][1])]), align=None)
    sk = sk - _circle(ROLL_AXIS, OUT_R)
    for c in rims:
        sk = sk + _circle(c, RIM_R)
    if notch is not None:
        nx0, nx1, nz0 = notch
        sk = sk - _rect(nx0, nx1, nz0, TOP_Z + 5.0)
    return _rounded(sk.clean())


# ------------------------------------------------------------------------------------------------ 3D
def _ext_y(face, y0, y1):
    from design_kit.shape_helpers import extrude_xy_to_y
    return extrude_xy_to_y(face, y0, y1)


def _ext_z(face, z0, z1):
    from design_kit.shape_helpers import extrude_xy_to_z
    return extrude_xy_to_z(face, z0, z1)


def _fuse(a, *bs):
    from design_kit import connector as KC
    return KC.largest(KC.boolean("fuse", a, list(bs)))


def _round_body(sh, what):
    """The body's sharp edges, all but the bed's first layers: concave ones EDGE_R[1] in one call, then convex ones EDGE_R[0]
    in one call. Raises when OCC cannot build either (change the construction, never leave the part sharp)."""
    from design_kit import connector as KC
    keep = lambda m: m[2] > SOLE_Z + FIRST_LAYERS  # noqa: E731
    for convex, r in ((False, EDGE_R[1]), (True, EDGE_R[0])):
        es = [e for e, cv in KC.sharp_edges(sh, where=keep) if cv == convex]
        if not es:
            continue
        out = KC.fillet_edges(sh, [(e, r) for e in es])
        if out is None or not (0.95 * sh.volume < out.volume < 1.05 * sh.volume):
            raise RuntimeError(f"{what}: rounding {len(es)} {'convex' if convex else 'concave'} edges failed")
        sh = out
    return sh


def _bore_cutter(p_floor, axis, r, length, mouth_at=None, floor_r=None, flare=MOUTH_R):
    """A cutter of revolution from p_floor along axis: radius r for `length`; with mouth_at (a distance along the axis) the
    profile widens there with a `flare` round (the mouth on that face comes out rounded); floor_r rounds the floor's corner."""
    from design_kit import connector as KC
    if mouth_at is None:
        prof, rounds = [(0, -0.01), (r, -0.01), (r, length), (0, length)], {}
    else:
        w = r + flare + 0.3                            # the flare's width: nothing beyond it is cut
        prof = [(0, -0.01), (r, -0.01), (r, mouth_at), (w, mouth_at), (w, mouth_at + 1.0), (0, mouth_at + 1.0)]
        rounds = {2: flare}
    if floor_r:
        rounds[1] = floor_r
    return KC.revolved(p_floor, axis, prof, rounds=rounds)


def build(holes, boot_sites, level="final"):
    """The printed plate (a build123d Solid, R side). holes: [(x, z, a)] of the case sleeves (a = +1 on the +y face, -1 on
    the -y face); boot_sites: the shell pass's boss sites (x, z, dir, face_y, boss_lo, boss_hi, pilot_depth_mm), with
    INSERT_HOLE (d, depth) and TIP_BORE_D given by the caller through the sites' insert_hole_d / insert_hole_depth /
    tip_bore_d keys. level draft: no 3D rounds (the cutters' own rounds stay)."""
    from design_kit import connector as KC
    outline = _outline()
    py = [(x, z) for x, z, a in holes if a > 0]
    ny = [(x, z) for x, z, a in holes if a < 0]
    near = lambda pts: [c for c in pts if np.hypot(c[0] - ROLL_AXIS[0], c[1] - ROLL_AXIS[1]) - SLIP_D / 2 < OUT_R + 0.5]  # noqa: E731
    x0 = WALL_X0
    # +y: one layer from the case face to the head seat, under the panel; its top slopes down onto the outer sleeve's rim
    xs, zs = PY_TOP_SLOPE
    walls = [_ext_y(_wall_profile(x0, WALL_X1, [(x0, PY_TOP), (xs, PY_TOP), (WALL_X1, zs)], near(py)), CASE_FACE[0], PY_OUT)]
    # -y: one layer from the case face to the tubes' end, dipping round the panel
    notch = (PANEL_NY[1] - NY_PANEL_GAP, PANEL_NY[2] + NY_PANEL_GAP, PANEL_NY[3] - NY_PANEL_GAP)
    walls.append(_ext_y(_wall_profile(x0, WALL_X1, [(x0, TOP_Z), (WALL_X1, TOP_Z)], near(ny), notch), CASE_FACE[1], NY_OUT))
    # end block across the case's -x end, from the bed to the top, from the -y wall face to BLOCK_Y1
    block = KC.box(OUTLINE[0][0][0] - 1.0, X_IN, NY_OUT, BLOCK_Y1, SOLE_Z, TOP_Z)
    # bosses: a rounded (x, z) profile through the boss's y span
    bosses = []
    for st in boot_sites:
        (bx0, by0, _), (bx1, by1, bz1) = st["boss_lo"], st["boss_hi"]
        prof = KC._sketch([(bx0, SOLE_Z), (bx1, SOLE_Z), (bx1, bz1), (bx0, bz1)], {2: BOSS_R, 3: BOSS_R})
        bosses.append(_ext_y(prof, by0, by1))
    slab = _ext_z(outline, SOLE_Z, SLAB_TOP)
    upper = KC.boolean("common", KC.boolean("fuse", block, walls), [_ext_z(outline, SOLE_Z - 1.0, TOP_Z + 1.0)])
    # the pieces stand apart above the slab (one solid only with it); the bosses are not clipped by the outline: the heel
    # boss's face stands up to 0.47 mm past the outline's corner arc, flat over its insert hole (as the old boss did)
    body = KC.unify(_fuse(slab, upper, *bosses))
    if level != "draft":
        body = _round_body(body, "foot plate body")
    # cutters
    cut = []
    for (cx, cy), r in POCKETS:
        cut.append(_bore_cutter((cx, cy, SLAB_TOP - POCKET_DEPTH), (0, 0, 1), r, POCKET_DEPTH + 3.0, mouth_at=POCKET_DEPTH,
                                floor_r=POCKET_FLOOR_R))
    by, bz, br = END_BORE
    xa, L, w = OUTLINE[0][0][0], X_IN - OUTLINE[0][0][0], END_BORE[2] + END_FLARE + 0.3
    cut.append(KC.revolved((xa - 1.0, by, bz), (1, 0, 0), [(0, 0), (w, 0), (w, 1.0), (br, 1.0), (br, 1.0 + L), (w, 1.0 + L),
                                                          (w, 2.0 + L), (0, 2.0 + L)], rounds={3: END_FLARE, 4: END_FLARE}))
    for x, z, a in holes:
        yc = CASE_FACE[0] if a > 0 else CASE_FACE[1]
        cut.append(KC.cyl((x, yc - a * 0.5, z), (x, yc + a * 6.5, z), SLIP_D / 2))
    for st in boot_sites:
        x, z, d, fy = st["x"], st["z"], st["dir"], st["face_y"]
        dep = st["insert_hole_depth"]
        cut.append(_bore_cutter((x, fy + d * dep, z), (0, -d, 0), st["insert_hole_d"] / 2, dep + 3.0, mouth_at=dep,
                                flare=INSERT_FLARE))
        cut.append(KC.cyl((x, fy + d * (dep - 0.1), z), (x, fy + d * st["pilot_depth_mm"], z), st["tip_bore_d"] / 2))
    return KC.largest(KC.boolean("cut", body, cut))
