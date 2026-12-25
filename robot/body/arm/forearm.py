"""Forearm (stage 4), round by design (owner 2026-12-20: redesign the arm parts whose final build was a fillet search; Idle
T-nskj2e under T-d55sfd).

The printed body of R_forearm_elbow_to_wrist_combined before its hardware holes, on the design kit (design_kit/rounding.py),
from the members of stage4_y.py (its old build rounded each step with a search: 15-18 min). Rounded in a fixed sequence,
no search:
  fork   the two cheeks (hub + fan about the elbow axis, 2D-rounded) and the arc bar between them (the fan's outer band, so
         cheek and bar share their outline), rounded in one call (the cheek-bar roots FORK_ROOT_R, the bed kept)
  frames one per case face: one (y, z) profile (the tines on the upper M2 holes either side of the window round the output
         axis, joined over it up into the bar), 2D-rounded, extruded across the tines, rounded alone
  beam   the front beam across the front tines (one (x, y) plan: main bar, medial link, pin A's end) and pin B's lug, each a
         2D-rounded prism, rounded alone
then fused and the joins rounded, followed by pin A's bore and mouth. Then the recesses over the tube heads and the two centre holes are cut and
their rims, floors and mouths rounded in one more. stage4_y.py cuts the hardware holes (horn / idler tubes, the upper case M2
sleeves and head pockets, pin B's hole, flared).
Printed on the horn cheek's outer face (up +x). Body frame (+x R side, -y face, +z up), mm; the left part is the x mirror."""
from __future__ import annotations

import numpy as np

LEVEL = "final"                  # arm.py install sets "draft": the 3D rounds are skipped
EDGE_R = 0.4                     # every convex edge
ROOT_R = 1.2                     # members' own concave edges
JOIN_R = 0.8                     # the joins of fork, frames and beam (1.2 failed with the beam)
MOUTH_R = 0.3                    # recess rims and floors, the centre holes' and line pins' mouths (as SC.S1_SPOT_R / G_MOUTH_R)
PIN_A_MOUTH_R = 0.2              # pin A's mouth (in the joins' rounds of the lateral front tine and the beam)
IDLER_RECESS_R = 0.2             # the idler recess's rim and floor rounds (it is 0.49 deep: 0.3 + 0.3 did not fit)
RECESS_WAIST_R = 0.5             # the recess outline's waists where a lobe meets the disc (2D)
FAN_R = (2.0, 2.0)               # the cheeks' 2D rounds: fan corners, fan-hub waist (4.0 before: its round met the bar root's)
BAR_IN_R = 1.0                   # the bar's inner corners (2D)
FRAME_TOP = 201.5                # the frames' top, into the bar: 2 mm over the cheeks' front fan corner (z 199.48; 200 passed
                                 # it at 0.5)
GUSSET = dict(med=[(0.0, 200.0), (-2.0, 203.4), (-6.3, 204.29), (-13.5, 201.5), (-13.5, 200.0)], lat=[])   # medial frame's top up to
                                 # the bar's front flank: (dy from the elbow axis, z), outside BAR_R and inside r 25.3 about the elbow, where
                                 # stage 3 leaves room (T-8xkzgx: the join in that corner was the stage's weak spot, local strength ratio 1.12)
FRAME_PAD_R = 3.35               # the tines' pads round the upper M2 holes (3.0: the servo disc's clearance cut 0.11 into them;
                                 # 3.5 reached the hand case's bulge, 6.75 off the output axis); the tines' outer edges are tangent to them)
LUG_ROOT_R = 0.4                 # pin B's lug's root under the beam (pin B's flared mouth reaches near it)
BEAM_INTO = 1.5                  # the beam runs this far into the tines and frames


def _round(sh, convex_r, concave_r, keep=lambda m: False, what="solid", convex_first=False):
    from design_kit import rounding as R
    return sh if LEVEL == "draft" else R.round_body(sh, convex_r, concave_r, keep=keep, what=what, convex_first=convex_first)


def fork(S4, SC, E, hx, ix, holes):
    """Rounded cheeks and bar before cutting recesses and centre holes."""
    from build123d import Circle, Face, Pos
    from design_kit import connector as KC
    from design_kit.shape_helpers import fillet_2d_face
    ey, ez = float(E[1]), float(E[2])
    (hx0, hx1), (ix0, ix1) = hx, ix
    hf, if_ = hx1 - S4.HORN_SLEEVE[2], ix0 + S4.IDLER_SLEEVE[2]
    YZ = S4._yz()
    psi0, psi1 = 180.0 - S4.BAR_PHI[1], 180.0 - S4.BAR_PHI[0]
    ro = S4.BAR_R + S4.BAR_T
    cheek = KC.hub_fan(ey, ez, S4.HUB_R, ro, psi0, psi1, r=FAN_R[0], r_inner=FAN_R[1])
    band = max((cheek - Pos(ey, ez) * Circle(S4.BAR_R)).clean().faces(), key=lambda q: q.area)
    band = fillet_2d_face(Face(band.wrapped), BAR_IN_R, r_inner=BAR_IN_R)
    ch_h = KC.transformed(KC.extrude_z(cheek, hx0, hx1), YZ)
    ch_i = KC.transformed(KC.extrude_z(cheek, ix0, ix1), YZ)
    bar = KC.transformed(KC.extrude_z(band, hx0, ix1), YZ)
    b = KC.largest(KC.boolean("fuse", bar, [ch_h, ch_i]))

    rad = lambda m: float(np.hypot(m[1] - ey, m[2] - ez))  # noqa: E731
    mid = 0.5 * (hx1 + ix0)

    def concave_r(m):
        if (abs(m[0] - hx1) < 0.6 or abs(m[0] - ix0) < 0.6) and 14.5 < rad(m) < 22.0:      # the cheek-bar roots
            return S4.FORK_ROOT_R[0] if m[0] < mid else S4.FORK_ROOT_R[1]
        return ROOT_R
    keep = lambda m: m[0] < hx0 + 0.05                   # noqa: E731  (the bed: the horn cheek's outer face)
    return _round(b, EDGE_R, concave_r, keep=keep, what="stage 4 fork"), keep


def recesses(S4, SC, E, hx, ix, holes):
    """Plain cutters: the recesses over the tube heads (a disc and four lobes) and the two centre holes, cut after the joins'
    rounds and rounded in a call of their own (recess_r). In the fork's rounds they failed at any radii, in the joins' call
    its convex pass failed, and flared cutters did not fit the 0.49 mm idler recess."""
    from design_kit import connector as KC
    ey, ez = float(E[1]), float(E[2])
    (hx0, hx1), (ix0, ix1) = hx, ix
    hf, if_ = hx1 - S4.HORN_SLEEVE[2], ix0 + S4.IDLER_SLEEVE[2]
    YZ = S4._yz()
    out = []
    for x0_, x1_, hs_ in ((hx0 - 1.0, hf, holes["horn"]), (if_, ix1 + 1.0, holes["idler"])):
        out.append(KC.cyl((x0_, ey, ez), (x1_, ey, ez), SC.RECESS_DISC_R))
        out += [KC.cyl((x0_, p[1], p[2]), (x1_, p[1], p[2]), SC.RECESS_LOBE_R) for _, p in hs_]
    for r, (a0, a1) in ((S4.ROCKER_R, (hx0 - 1.0, hx1 + 0.5)), (S4.IDLER_CENTRE_R, (ix0 - 0.5, ix1 + 1.0))):
        out.append(KC.transformed(KC.extrude_z(KC.teardrop(ey, ez, r, up=S4.UP, top=S4.CENTRE_TOP, tip_r=SC.TEAR_TIP_R), a0, a1), YZ))
    return out


def recess_r(S4, E, hx, ix):
    """The radius of an edge of the recesses or centre holes (None elsewhere)."""
    ey, ez = float(E[1]), float(E[2])
    (hx0, hx1), (ix0, ix1) = hx, ix
    hf, if_ = hx1 - S4.HORN_SLEEVE[2], ix0 + S4.IDLER_SLEEVE[2]

    def r(m):
        if float(np.hypot(m[1] - ey, m[2] - ez)) > 11.5:
            return None
        if hx0 - 0.05 < m[0] < hf + 0.05:
            return MOUTH_R
        if if_ - 0.05 < m[0] < ix1 + 0.05:
            return IDLER_RECESS_R
        return None
    return r


def frames(S4, E, ix0):
    """One rounded prism per case face (see the module doc)."""
    from design_kit import rounding as R
    DL = S4.DL
    ey, ez = float(E[1]), float(E[2])
    y0, zc = DL.SERVO_Y0, float(DL.AXIS[2])
    yf, yb = y0 - S4.TINE_OUT[0], y0 + DL.HOLE_DY + FRAME_PAD_R   # front edge as before (the beam laps it), back on the pad
    pf = (y0 - DL.HOLE_DY, DL.UPPER_Z)                   # the front pad's centre: the front edge runs down to its height,
    a = np.arccos(FRAME_PAD_R / (pf[0] - yf))            # then tangent into it
    tf = (pf[0] - FRAME_PAD_R * np.cos(a), pf[1] - FRAME_PAD_R * np.sin(a))
    res = []
    for face, ((x0, x1), _, _) in S4._faces_x().items():
        sk = R.rect(yf, yb, DL.UPPER_Z, FRAME_TOP) + R.polygon([(yf, DL.UPPER_Z), tf, pf])
        sk = sk - R.rect(y0 - DL.DISC_CLEAR, y0 + DL.DISC_CLEAR, DL.UPPER_Z - 5.0, zc) - R.circle((y0, zc), DL.DISC_CLEAR)
        sk = sk + R.circle((y0 - DL.HOLE_DY, DL.UPPER_Z), FRAME_PAD_R) + R.circle((y0 + DL.HOLE_DY, DL.UPPER_Z), FRAME_PAD_R)
        if GUSSET[face]:
            sk = sk + R.polygon([(ey + dy, z) for dy, z in GUSSET[face]])
        sk = sk - R.circle((y0, zc), DL.DISC_CLEAR) - R.circle((ey, ez), S4.BAR_R)
        fr = R.extrude(R.rounded(sk, 1.0, 1.0), "x", x0, x1)   # (the lateral one runs 0.32 into the idler cheek's x span:
                                                         # there it lies in the bar, which spans the cheeks)
        res.append(_round(fr, EDGE_R, ROOT_R, what=f"stage 4 {face} frame"))
    return res


def beam(S4, ix0):
    """The front beam and pin B's lug (see the module doc), fused and rounded."""
    from design_kit import rounding as R
    DL = S4.DL
    fx = S4._faces_x()
    mx0, lx0 = fx["med"][0][0], fx["lat"][0][0]
    y0 = DL.SERVO_Y0
    by0 = DL.BEAM_Y[0]
    by1 = DL.BEAM_Y[1]                                   # 0.5 off the hand servo's case; laps the front tines 1.64
    bz0, bz1 = DL.BEAM_Z
    sk = (R.rect(S4.BEAM_MAIN_X[0], lx0 + BEAM_INTO, by0, by1)
          + R.rect(mx0 + BEAM_INTO, S4.BEAM_MAIN_X[0] + 1.0, S4.BEAM_MED_Y0, by1)            # medial link into the medial frame
          + R.rect(S4.BEAM_MAIN_X[1] - 0.5, DL.PIN_A[0] + DL.PIN_R + S4.PIN_WALL, S4.BEAM_LAT_Y[0],
                   y0 - DL.DISC_CLEAR + BEAM_INTO))      # pin A's end (the case's top end is at x <= 149.5 there)
    bm = R.extrude(R.rounded(sk, 1.0, 1.0), "z", bz0, bz1)
    lx = (DL.PIN_B[0] - S4.LUG_HALF, DL.PIN_B[0] + S4.LUG_HALF)
    lug = R.rect(lx[0], lx[1], DL.PIN_B[1] - DL.PIN_R - S4.PIN_WALL, bz0 + 1.5)        # (x, z); its top 1.5 into the beam
    lug = R.extrude(R.rounded(lug, 1.0, 1.0, skip=[(lx[0], bz0 + 1.5), (lx[1], bz0 + 1.5)]), "y", by0, DL.BAR2_Y - S4.LUG_LINE_GAP)
    from design_kit import connector as KC
    yl = DL.BAR2_Y - S4.LUG_LINE_GAP
    at_lug = lambda m: lx[0] - 0.6 < m[0] < lx[1] + 0.6 and m[2] < bz0 + 0.1  # noqa: E731  (the lug's root under the beam)
    return _round(KC.largest(KC.boolean("fuse", bm, [lug])), EDGE_R, lambda m: LUG_ROOT_R if at_lug(m) else ROOT_R,
                  what="stage 4 beam and lug")


def build(S4, SC, E, hx, ix, holes):
    """The printed forearm before its hardware holes (a build123d Solid, R side)."""
    from design_kit import connector as KC
    fk, keep = fork(S4, SC, E, hx, ix, holes)
    parts = frames(S4, E, ix[0]) + [beam(S4, ix[0])]
    body = KC.largest(KC.boolean("fuse", fk, parts))     # (unify here left an invalid solid)
    body = _round(body, EDGE_R, JOIN_R, keep=keep, what="stage 4 joins")
    DL = S4.DL                                           # pin A: vertical, pressed up into the beam (blind, from below); its bore
    (ax, ay), pr = DL.PIN_A, DL.PIN_R - S4.PIN_PRESS     # runs 0.53 into the lateral front tine, its mouth into the joins' rounds:
    body = KC.largest(KC.boolean("cut", body, [KC.cyl((ax, ay, DL.PIN_A_Z[0] - 1.0), (ax, ay, DL.PIN_A_Z[1]), pr)]))
    near_a = lambda m: np.hypot(m[0] - ax, m[1] - ay) < pr + 1.0 and m[2] < DL.BEAM_Z[0] + 1.0  # noqa: E731
    body = _round(body, PIN_A_MOUTH_R, PIN_A_MOUTH_R, keep=lambda m: not near_a(m), what="stage 4 pin A mouth")   # a call of its own
    for c in recesses(S4, SC, E, hx, ix, holes):         # one at a time (with unify OCC left an invalid solid)
        body = KC.largest(KC.boolean("cut", body, [c]))
    ey, ez = float(E[1]), float(E[2])
    rr = recess_r(S4, E, hx, ix)
    seat = lambda m: (abs(m[0] - hx[1]) < 0.05 or abs(m[0] - ix[0]) < 0.05) and float(np.hypot(m[1] - ey, m[2] - ez)) < 10.0  # noqa: E731
    # the recesses' rims and floors and the centre holes' mouths (on the horn / idler faces they are seats, kept)
    return _round(body, rr, rr, keep=lambda m: keep(m) or seat(m) or rr(m) is None, what="stage 4 recesses and centre holes",
                  convex_first=True)                     # (together, or concave first, OCC failed)
