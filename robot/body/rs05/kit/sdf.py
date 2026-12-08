"""Signed-distance modelling for the RS05 design kit: calm printed connectors from a few analytic pieces (discs, rings,
round cones, arcs about an axis) joined by smooth blends, meshed by marching cubes.

A shape is a function P (N x 3, mm) -> signed distance (negative inside). Pieces are exact or bounded distances, so a
blend radius k is a real fillet radius (about k / 2 at a right-angle corner for `blend`) and every edge is rounded by
construction. Mating faces and sleeve bores are cut sharp with `cut` (they stay flat and true).

    part = blend(disc(...), rcone(...), k=6)
    part = cut(part, bore(...))
    mesh = mesh_of(part, lo, hi, h=0.4)

Measurements only; nothing accepts or rejects.
"""
from __future__ import annotations

import numpy as np


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _frame(axis, ref=None):
    """Orthonormal (u, v, a) with a = axis and u the part of ref normal to it."""
    a = _unit(axis)
    if ref is None:
        ref = [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 0, 1.0]
    u = np.asarray(ref, float) - (np.asarray(ref, float) @ a) * a
    u = u / np.linalg.norm(u)
    return u, np.cross(a, u), a


def _box2(x, y, hx, hy, e):
    """2D rounded rectangle distance, half sizes hx, hy (outer), corner radius e."""
    dx, dy = np.abs(x) - (hx - e), np.abs(y) - (hy - e)
    return np.minimum(np.maximum(dx, dy), 0) + np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) - e


# ---------------------------------------------------------------------------------------------- pieces
def disc(c, axis, r, h0, h1, e=1.0):
    """Cylinder about the line c + t axis, radius r, from t = h0 to h1, edges rounded e."""
    c, a = np.asarray(c, float), _unit(axis)
    hm, hh = 0.5 * (h0 + h1), 0.5 * (h1 - h0)

    def f(P):
        d = P - c
        t = d @ a
        q = np.linalg.norm(d - t[:, None] * a, axis=1)
        return _rcyl(q, t - hm, r, hh, e)
    return f


def _rcyl(q, t, r, hh, e):
    dx, dy = q - (r - e), np.abs(t) - (hh - e)
    return np.minimum(np.maximum(dx, dy), 0) + np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) - e


def ring(c, axis, ri, ro, h0, h1, e=1.0):
    """Annulus ri..ro about c + t axis, from t = h0 to h1, edges rounded e (a skirt, a collar, a hood)."""
    c, a = np.asarray(c, float), _unit(axis)
    rm, rh = 0.5 * (ri + ro), 0.5 * (ro - ri)
    hm, hh = 0.5 * (h0 + h1), 0.5 * (h1 - h0)

    def f(P):
        d = P - c
        t = d @ a
        q = np.linalg.norm(d - t[:, None] * a, axis=1)
        return _box2(q - rm, t - hm, rh, hh, e)
    return f


def wedge(c, axis, ref, a0, a1):
    """The angular sector a0..a1 (deg, about axis, from ref turning right-handed toward axis x ref) between two
    half-planes through the axis, as a bounded distance."""
    c = np.asarray(c, float)
    u, v, _ = _frame(axis, ref)
    t0, t1 = np.radians(a0), np.radians(a1)
    m0 = -np.sin(t0) * u + np.cos(t0) * v          # inward normal at the a0 plane
    m1 = np.sin(t1) * u - np.cos(t1) * v           # inward normal at the a1 plane
    small = (a1 - a0) <= 180.0

    def f(P):
        d = P - c
        x0, x1 = d @ m0, d @ m1
        return np.maximum(-x0, -x1) if small else np.minimum(-x0, -x1)
    return f


def rcone(p0, p1, r0, r1):
    """Round cone (capsule with different end radii) from p0 (radius r0) to p1 (radius r1): a tapered bone."""
    a, b = np.asarray(p0, float), np.asarray(p1, float)
    ba = b - a
    l2 = ba @ ba
    rr = r0 - r1
    a2 = l2 - rr * rr
    il2 = 1.0 / l2

    def f(P):
        pa = P - a
        y = pa @ ba
        z = y - l2
        xv = pa * l2 - y[:, None] * ba
        x2 = np.einsum("ij,ij->i", xv, xv)
        y2 = y * y * l2
        z2 = z * z * l2
        k = np.sign(rr) * rr * rr * x2
        out = np.where(np.sign(z) * a2 * z2 > k, np.sqrt(x2 + z2) * il2 - r1,
                       np.where(np.sign(y) * a2 * y2 < k, np.sqrt(x2 + y2) * il2 - r0,
                                (np.sqrt(x2 * a2 * il2) + y * rr) * il2 - r0))
        return out
    return f


def capsule(p0, p1, r):
    return rcone(p0, p1, r, r)


def rbox(c, axes, half, e=1.0):
    """Box centred c with columns of `axes` (3 x 3) as its directions, half sizes `half`, edges rounded e."""
    c, R, h = np.asarray(c, float), np.asarray(axes, float), np.asarray(half, float)

    def f(P):
        q = np.abs((P - c) @ R) - (h - e)
        return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - e
    return f


def slab(c, n, h0, h1):
    """The layer h0 <= (P - c) . n <= h1."""
    c, n = np.asarray(c, float), _unit(n)
    hm, hh = 0.5 * (h0 + h1), 0.5 * (h1 - h0)
    return lambda P: np.abs((P - c) @ n - hm) - hh


def half(c, n):
    """Half-space (P - c) . n <= 0."""
    c, n = np.asarray(c, float), _unit(n)
    return lambda P: (P - c) @ n


def bore(p, axis, r, t0=-50.0, t1=50.0):
    """A straight hole (sharp) of radius r along axis through p, from t0 to t1."""
    return disc(p, axis, r, t0, t1, e=0.0)


def hull2d(c, u, v, circles):
    """Convex hull of circles [(a, b, r), ...] (centres in counter-clockwise order, every circle on the hull) in the plane
    through c spanned by u, v: tangent lines between circles, the circles' arcs at the corners. A 2D distance of the
    in-plane coordinates (P - c) . u, (P - c) . v; give it thickness with `inter(.., slab(..))`."""
    c, u, v = np.asarray(c, float), _unit(u), _unit(v)
    C = np.array([(a, b) for a, b, _ in circles], float)
    R = np.array([r for _, _, r in circles], float)
    pts = []
    n_ = len(C)
    for i in range(n_):
        j = (i + 1) % n_
        d = C[j] - C[i]
        L = np.linalg.norm(d)
        dh = d / L
        right = np.array([dh[1], -dh[0]])                  # outside of a counter-clockwise loop
        k = (R[i] - R[j]) / L
        nrm = k * dh + np.sqrt(max(0.0, 1 - k * k)) * right
        pts += [C[i] + R[i] * nrm, C[j] + R[j] * nrm]
    poly = np.array(pts)

    def f(P):
        d = P - c
        q = np.column_stack([d @ u, d @ v])
        # polygon distance (exact, even-odd sign)
        dist = np.full(len(q), np.inf)
        sgn = np.ones(len(q))
        m = len(poly)
        for i in range(m):
            a, b = poly[i], poly[(i + 1) % m]
            e, w = b - a, q - a
            t = np.clip((w @ e) / (e @ e), 0, 1)
            dist = np.minimum(dist, np.linalg.norm(w - t[:, None] * e, axis=1))
            c1 = q[:, 1] >= a[1]
            c2 = q[:, 1] < b[1]
            c3 = e[0] * w[:, 1] > e[1] * w[:, 0]
            flip = (c1 & c2 & c3) | (~c1 & ~c2 & ~c3)
            sgn = np.where(flip, -sgn, sgn)
        dpoly = sgn * dist
        dcirc = np.min([np.hypot(q[:, 0] - a, q[:, 1] - b) - r for a, b, r in circles], axis=0)
        return np.minimum(dpoly, dcirc)
    return f


def plate(c, u, v, circles, t0, t1, e=1.0):
    """A flat plate t0..t1 along u x v whose outline is the convex hull of circles (hull2d), edges rounded e."""
    w = np.cross(_unit(u), _unit(v))
    return inter(hull2d(c, u, v, circles), slab(c, w, t0, t1), k=2 * e)


# ---------------------------------------------------------------------------------------------- operations
def union(*fs):
    return lambda P: np.min([f(P) for f in fs], axis=0)


def blend(*fs, k=4.0):
    """Smooth union (polynomial smooth minimum): the pieces merge with a fillet of about k / 2."""
    def f(P):
        d = fs[0](P)
        for g in fs[1:]:
            e = g(P)
            hh = np.maximum(k - np.abs(d - e), 0.0) / k
            d = np.minimum(d, e) - hh * hh * k * 0.25
        return d
    return f


def inter(a, b, k=0.0):
    """Intersection; smooth (rounded) with k > 0."""
    if k <= 0:
        return lambda P: np.maximum(a(P), b(P))

    def f(P):
        x, y = a(P), b(P)
        hh = np.maximum(k - np.abs(x - y), 0.0) / k
        return np.maximum(x, y) + hh * hh * k * 0.25
    return f


def cut(a, *bs, k=0.0):
    """a minus each b; sharp (k 0, mating faces and bores) or rounded."""
    def f(P):
        d = a(P)
        for b in bs:
            e = -b(P)
            if k <= 0:
                d = np.maximum(d, e)
            else:
                hh = np.maximum(k - np.abs(d - e), 0.0) / k
                d = np.maximum(d, e) + hh * hh * k * 0.25
        return d
    return f


def shell_of(a, t):
    """The layer of thickness t inside the surface of a."""
    return lambda P: np.maximum(a(P), -a(P) - t)


# ---------------------------------------------------------------------------------------------- meshing
def grid_eval(f, lo, hi, h, chunk=2_000_000):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    n = np.ceil((hi - lo) / h).astype(int) + 1
    xs = [lo[i] + h * np.arange(n[i]) for i in range(3)]
    out = np.empty(int(np.prod(n)), np.float32)
    X, Y = np.meshgrid(xs[0], xs[1], indexing="ij")
    XY = np.stack([X.ravel(), Y.ravel()], 1)
    per = len(XY)
    zs = xs[2]
    step = max(1, chunk // per)
    for k0 in range(0, len(zs), step):
        zz = zs[k0:k0 + step]
        P = np.concatenate([np.column_stack([XY, np.full(per, z)]) for z in zz])
        out_k = f(P).astype(np.float32)
        # P is ordered z-major blocks of (x, y); write into (x, y, z) order
        out.reshape(n[0] * n[1], n[2])[:, k0:k0 + len(zz)] = out_k.reshape(len(zz), per).T
    return out.reshape(n), lo


def mesh_of(f, lo, hi, h=0.4):
    """Marching-cubes mesh (trimesh, mm) of the zero set of f inside lo..hi at spacing h."""
    import trimesh
    from skimage.measure import marching_cubes
    V, lo = grid_eval(f, lo, hi, h)
    V[0], V[-1], V[:, 0], V[:, -1], V[:, :, 0], V[:, :, -1] = 1, 1, 1, 1, 1, 1      # closed at the box
    verts, faces, _, _ = marching_cubes(V, 1e-4, spacing=(h, h, h))     # off zero: exact-zero plateaus give slivers
    m = trimesh.Trimesh(verts + lo, faces[:, ::-1], process=True)
    m.update_faces(m.nondegenerate_faces(height=1e-6))
    m.remove_unreferenced_vertices()
    m.merge_vertices()
    parts = [b for b in m.split(only_watertight=False) if len(b.faces) > 50]
    m = trimesh.util.concatenate(parts) if len(parts) > 1 else parts[0]
    if m.volume < 0:
        m.invert()
    return m
