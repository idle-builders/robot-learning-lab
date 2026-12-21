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
