"""Design kit, round by design: the pieces a printed part is built from so that it needs no fillet search afterwards
(owner 2026-12-19, T-d55sfd; first used by robot/body/leg/foot_plate.py and robot/body/motor-refit/ankle_coupler.py).

The recipe:
  1. every member is a 2D profile, its corners rounded in 2D (`rounded`), extruded along a body axis (`extrude`);
  2. the members are fused into one body; its concave edges are rounded in one fillet call, then its convex edges in one
     more (`round_body`), skipping the edges a predicate keeps (the bed and its first layers, seats);
  3. holes and recesses are cut afterwards with cutters of revolution whose mouth flares in their own profile
     (`flared_bore`), so the cut leaves a rounded mouth; ends with a job (press lands, head seats, bore floors) stay plain.
What makes the two fillet calls succeed: no profile corner within about a fillet radius of another feature (a step, a
clearance circle, an outline arc, a cutter's flare). Move the construction; do not shrink the radii.
Nothing here knows a part: positions and axes come in as arguments."""
from __future__ import annotations

import numpy as np


def circle(c, r):
    from build123d import Circle, Pos
    return Pos(*c) * Circle(r)


def rect(u0, u1, v0, v1):
    from build123d import Pos, Rectangle
    return Pos((u0 + u1) / 2, (v0 + v1) / 2) * Rectangle(u1 - u0, v1 - v0)


def polygon(pts):
    from build123d import Polygon
    return Polygon(*[tuple(map(float, p)) for p in pts], align=None)


def stadium(c, d, half_w, length):
    """A slot from the point c along the unit direction d (2D) by length, half_w either side, its start end round."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    n = np.array([-d[1], d[0]])
    c = np.asarray(c, float)
    e = c + d * length
    return circle(c, half_w) + polygon([c + n * half_w, e + n * half_w, e - n * half_w, c - n * half_w])


def rounded(sk, r=1.0, r_inner=0.6, skip=()):
    """The largest face of a 2D sketch with every corner rounded (convex r, concave r_inner) but those at the points in skip:
    corners that lie on another member's face stay sharp there (rounded, they leave edges OCC cannot fuse or fillet; the
    body's 3D rounds take them)."""
    from build123d import Face
    from design_kit.shape_helpers import fillet_2d_face
    f = Face(max(sk.clean().faces(), key=lambda q: q.area).wrapped)      # detached: build123d's fillet acts on the vertices'
    return fillet_2d_face(f, r, r_inner=r_inner, skip_xy=[tuple(map(float, q)) for q in skip])   # parent shape otherwise


def extrude(face, axis, a0, a1):
    """Extrude a face sketched in the plane normal to `axis` ('x', 'y' or 'z') across a0..a1 along it. The sketch's (X, Y) are
    the body's (y, z) for 'x', (x, z) for 'y', (x, y) for 'z'."""
    from build123d import Solid, Vector
    from design_kit import connector as KC
    lo, hi = sorted((float(a0), float(a1)))
    s = Solid.extrude(face, Vector(0, 0, hi - lo))
    M = np.eye(4)
    cols = {"x": ((0, 1, 0), (0, 0, 1), (1, 0, 0)), "y": ((1, 0, 0), (0, 0, 1), (0, -1, 0)), "z": ((1, 0, 0), (0, 1, 0), (0, 0, 1))}[axis]
    M[:3, 0], M[:3, 1], M[:3, 2] = cols
    M[:3, 3] = np.asarray(cols[2], float) * lo
    if axis == "y":                                  # (x, z) sketch, extruded toward -y from lo: start at hi
        M[:3, 3] = (0.0, hi, 0.0)
    return KC.transformed(s, M)


def fuse(a, *bs):
    from design_kit import connector as KC
    return KC.unify(KC.largest(KC.boolean("fuse", a, list(bs))))


def round_body(sh, convex_r, concave_r, keep=lambda m: False, what="solid", convex_first=False):
    """Every sharp edge of sh whose midpoint m has not keep(m) rounded: convex_r and concave_r in one fillet call, or where OCC
    does not build that, the concave ones in one call and then the convex ones in one. Raises when OCC cannot build either (change the construction, never leave the part sharp).
    A radius may also be a function of the edge's midpoint (a member that stands less than the radius proud of another).
    convex_first: the two calls the other way round (a shallow recess cut into a rounded face rounds only so)."""
    from design_kit import connector as KC
    at = lambda r, e: float(r(KC.edge_mid(e)) if callable(r) else r)  # noqa: E731

    def fillet(items):                                   # OCC can also throw (no parameter on edge, ...): not built
        try:
            return KC.fillet_edges(sh, items)
        except Exception:  # noqa: BLE001
            return None
    es = KC.sharp_edges(sh, where=lambda m: not keep(m))
    out = fillet([(e, at(convex_r if cv else concave_r, e)) for e, cv in es])     # one call where OCC builds it
    if out is not None and 0.95 * sh.volume < out.volume < 1.05 * sh.volume:
        return out
    order = ((True, convex_r), (False, concave_r)) if convex_first else ((False, concave_r), (True, convex_r))
    for convex, r in order:
        es = [e for e, cv in KC.sharp_edges(sh, where=lambda m: not keep(m)) if cv == convex]
        if not es:
            continue
        out = fillet([(e, at(r, e)) for e in es])
        if out is None or not (0.95 * sh.volume < out.volume < 1.05 * sh.volume):
            raise RuntimeError(f"{what}: rounding {len(es)} {'convex' if convex else 'concave'} edges failed")
        sh = out
    return sh


def flared_bore(p_floor, axis, r, mouth_at=None, length=None, floor_r=None, flare=0.5):
    """A cutter of revolution from p_floor along axis (unit), radius r. With mouth_at (distance along the axis to the face the
    bore opens on) the profile widens there with a `flare` round, so the mouth comes out rounded, and ends 1 mm beyond;
    without it the bore runs `length`. floor_r rounds the floor's corner."""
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


def recess(face, axis, floor, mouth, floor_r=0.15, flare=0.3):
    """A cutter for a recess of any outline: the 2D face (sketched as for `extrude`, its corners already rounded) from the
    recess floor at `floor` along the body axis to the part's face at `mouth` and 1 mm beyond, a slab across the outline
    outside that face; the floor's edges rounded floor_r and the mouth's flared `flare` in the cutter itself, so the cut
    leaves both rounded (floor_r + flare under the recess's depth). The slab lies outside the part: `mouth` is the part's
    outer face there."""
    from design_kit import connector as KC
    s = 1.0 if mouth > floor else -1.0
    bb = face.bounding_box()
    g = flare + 1.0
    slab_face = rect(bb.min.X - g, bb.max.X + g, bb.min.Y - g, bb.max.Y + g).faces()[0]
    cut = fuse(extrude(face, axis, floor, mouth + s * 1.0), extrude(slab_face, axis, mouth, mouth + s * 1.0))
    ax = {"x": 0, "y": 1, "z": 2}[axis]
    items = []
    for e in cut.edges():
        c = e.center()
        a = (c.X, c.Y, c.Z)[ax]
        if abs(a - floor) < 1e-6 and floor_r:
            items.append((e.wrapped, floor_r))
        elif abs(a - mouth) < 1e-6 and flare:
            lo, hi = (bb.min.X, bb.min.Y), (bb.max.X, bb.max.Y)      # the mouth's loop: inside the outline's box, not the slab's rim
            uv = {"x": (c.Y, c.Z), "y": (c.X, c.Z), "z": (c.X, c.Y)}[axis]
            if lo[0] - 1e-6 <= uv[0] <= hi[0] + 1e-6 and lo[1] - 1e-6 <= uv[1] <= hi[1] + 1e-6:
                items.append((e.wrapped, flare))
    out = KC.fillet_edges(cut, items)
    if out is None:
        raise RuntimeError("recess cutter: rounding its floor and mouth failed")
    return out


def through_bore(p0, axis, r, mouth0, mouth1, flare=0.5):
    """A cutter of revolution along axis from p0 (outside the part) through two faces at distances mouth0 < mouth1 from p0,
    radius r between them, both mouths flared."""
    from design_kit import connector as KC
    w = r + flare + 0.3
    a, b = float(mouth0), float(mouth1)
    prof = [(0, a - 1.0), (w, a - 1.0), (w, a), (r, a), (r, b), (w, b), (w, b + 1.0), (0, b + 1.0)]
    return KC.revolved(p0, axis, prof, rounds={3: flare, 4: flare})


def flared_prism(face, axis, a0, a1, mouths=(), flare=0.5, floor=None, floor_r=None):
    """A cutter of any 2D outline (`face`, sketched as for `extrude`) across a0..a1 along axis. At each mouth position m (where
    the cut opens on a face of the part; the cutter runs on past it toward its nearer end) the outline widens by flare + 0.3
    for 1 mm beyond m, the step rounded `flare`, so the cut leaves a rounded mouth, as `flared_bore` does for round holes.
    With floor (a0 or a1, the end that stays inside the part) its rim is rounded floor_r (a rounded floor corner)."""
    from build123d import offset
    from design_kit import connector as KC
    lo, hi = sorted((float(a0), float(a1)))
    k = {"x": 0, "y": 1, "z": 2}[axis]
    c = extrude(face, axis, lo, hi)
    big = offset(face, flare + 0.3)
    big = max(big.faces(), key=lambda q: q.area) if hasattr(big, "faces") else big
    for m in mouths:
        d = 1.0 if hi - m < m - lo else -1.0
        c = KC.largest(KC.boolean("fuse", c, [extrude(big, axis, m, m + d * 1.0)]))
    items = [(e, flare) for e, cv in KC.sharp_edges(c) if not cv and any(abs(KC.edge_mid(e)[k] - m) < 1e-3 for m in mouths)]
    if floor is not None and floor_r:
        items += [(e, floor_r) for e, cv in KC.sharp_edges(c) if cv and abs(KC.edge_mid(e)[k] - floor) < 1e-3]
    if not items:
        return c
    out = KC.fillet_edges(c, items)
    if out is None:
        raise RuntimeError(f"flared_prism: rounding {len(items)} mouth / floor edges failed")
    return out
