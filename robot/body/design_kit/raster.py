"""Design kit, rasters: exact and fast operations on 2D / 3D boolean rasters for builders that make a shape from a raster
or a field (docs/design/design-kit.md section 6; first used by robot/body/hip-shell/hip_section/pelvis_form.py).

Binary morphology with a large disk (closing / opening to round an outline's corners) costs pixels x disk pixels in
scipy.ndimage: a 61 x 61 disk on a 1600 x 1200 raster took 9 s per closing + opening. A disk erosion is a threshold on
the exact squared Euclidean distance to the nearest pixel outside the set, which the distance transform gives in
well under a second, pixel for pixel the same as ndimage (checked 2026-12-20 on the hip cavity rasters and on
synthetic shapes). Nothing here knows a part."""
from __future__ import annotations

import numpy as np


def disk_erode(m, c, border):
    """ndimage.binary_erosion(m, disk, border_value=border) for the disk of integer offsets within c pixels
    (hypot(i, j) <= c): a pixel stays when no pixel outside m lies within c of it. Pixels beyond the raster count as
    `border`. Any number of dimensions (the ball in 3D)."""
    from scipy import ndimage as nd
    w = int(c) + 1
    pad = np.pad(np.asarray(m, bool), w, constant_values=bool(border))
    d2 = np.rint(nd.distance_transform_edt(pad) ** 2)
    core = tuple(slice(w, -w) for _ in range(pad.ndim))
    return (d2 > c * c)[core]


def disk_dilate(m, c, border):
    """ndimage.binary_dilation(m, disk, border_value=border): the complement's erosion, complemented (the disk is
    symmetric)."""
    return ~disk_erode(~np.asarray(m, bool), c, not border)


def disk_close(m, c, border=True):
    """ndimage.binary_closing(m, disk c, border_value=border): concave corners filled to radius c."""
    return disk_erode(disk_dilate(m, c, border), c, border)


def disk_open(m, c, border=True):
    """ndimage.binary_opening(m, disk c, border_value=border): convex corners rounded to radius c."""
    return disk_dilate(disk_erode(m, c, border), c, border)



def sqdist_small(m, c, border=True):
    """Squared distance (pixels squared, uint8) from each pixel of m to the nearest pixel outside m, exact wherever it is at
    most c * c and floor(c * c) + 1 wherever it is more (0 outside m), in any number of dimensions, for a small c (up to about
    4): such a pixel differs by at most floor(c) in each axis, so the capped squared distance is one min-plus pass of
    +-floor(c) per axis, without the full distance transform. Pixels beyond the raster count as `border`."""
    w = int(np.floor(c))
    cap = int(np.floor(c * c)) + 1
    assert cap + w * w < 256, "sqdist_small: c too large for uint8 (use disk_erode)"
    m = np.asarray(m, bool)
    g = np.pad(np.where(m, np.uint8(cap), np.uint8(0)), w, constant_values=np.uint8(cap if border else 0))
    for ax in range(g.ndim):
        f = g.copy()
        n = g.shape[ax]
        for k in range(1, w + 1):
            add = np.uint8(k * k)
            lo = [slice(None)] * g.ndim
            hi = [slice(None)] * g.ndim
            lo[ax], hi[ax] = slice(0, n - k), slice(k, n)
            lo, hi = tuple(lo), tuple(hi)
            np.minimum(g[lo], np.minimum(f[hi] + add, cap).astype(np.uint8), out=g[lo])     # from +k
            np.minimum(g[hi], np.minimum(f[lo] + add, cap).astype(np.uint8), out=g[hi])     # from -k
    return g[tuple(slice(w, -w) if w else slice(None) for _ in range(g.ndim))]


def ball_erode_small(m, c, border=True):
    """disk_erode(m, c, border) for a small ball (c up to about 4 pixels): a threshold on sqdist_small. On the shin cover's
    0.15 mm grid (c 2.67) it gives the same voxels as ndimage.distance_transform_edt in a tenth of its time (design kit
    section 6, item 34)."""
    # Compare in pixels at the boundary. Squaring sqrt(3) rounds down and would miss a cube diagonal.
    limit = int(np.floor(c * c))
    if np.sqrt(limit + 1) <= c:
        limit += 1
    return sqdist_small(m, np.sqrt(limit + 0.5), border) > limit


def polygon_evenodd(poly, xs, ys):
    """matplotlib.path.Path(poly).contains_points on the grid xs x ys (both ascending), as bool (len(xs), len(ys)), by rows:
    its crossing rule edge by edge (the closing edge last -> first), (y1 - ty) (x0 - x1) >= (x1 - tx) (y0 - y1) == (y1 >= ty)
    for every edge with (y0 >= ty) != (y1 >= ty), the same float operations, evaluated only on the rows each edge crosses.
    The same pixels as matplotlib on the shin cover's 616 sections and on 3000 random polygons (vertices on grid points
    included), 16x faster (design kit section 6, item 35)."""
    poly = np.asarray(poly, float)
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    x0, y0 = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    out = np.zeros((len(xs), len(ys)), bool)
    j0 = np.searchsorted(ys, np.minimum(y0, y1), side="right")      # rows with min(y0, y1) < ty <= max(y0, y1)
    j1 = np.searchsorted(ys, np.maximum(y0, y1), side="right")
    n = j1 - j0
    if not n.sum():
        return out
    e = np.repeat(np.arange(len(x0)), n)
    j = np.concatenate([np.arange(a, b) for a, b in zip(j0[n > 0], j1[n > 0])])
    ty = ys[j][:, None]
    X0, Y0, X1, Y1 = x0[e][:, None], y0[e][:, None], x1[e][:, None], y1[e][:, None]
    cond = (((Y1 - ty) * (X0 - X1)) >= ((X1 - xs[None, :]) * (Y0 - Y1))) == (Y1 >= ty)
    order = np.argsort(j, kind="stable")
    js, cs = j[order], cond[order]
    starts = np.flatnonzero(np.r_[True, js[1:] != js[:-1]])
    out[:, js[starts]] = np.logical_xor.reduceat(cs, starts, axis=0).T
    return out
