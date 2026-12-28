"""Shared hip-shell helpers (Idle T-czv2d8): the base body, mesh converters, the hip region's parts and their cached meshes.

Geometry facts (right side; the left mirrors x):
  hip yaw axis   vertical through (59, 2), range in assembly -30..30 (target -40..40)
  hip pitch axis along x through (y 2, z 219); negative = flexion (thigh forward/up); target -90..+40
  hip roll axis  along y through (x 56, z 190), 29 mm below the pitch axis; negative = abduction; target -45..+25
  yaw and pitch axes meet at C = (59, 2, 219). Links: torso -> R_yaw_link -> R_pitch_link -> R_roll_link (thigh)
  -> R_shin. Standing pose: hip roll -2.68, ankle roll +2.68 (splay).
Run everything under memguard with at most 4 GB: the kit decimates and only loads the hip region.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "robot/body/motor-refit"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "robot/body"))
from checks import bodylib as F  # noqa: E402  (body model: Body, load_mesh, src, ...)

BASE = ROOT / "artifacts/robot/body/ape-proportions/assembly-parts.json"  # uncut shells, reviewed (T-gqwdrn, T-xdcjn9)
SKIP = {"cut_material", "adhesive_allocation", "authored_harness"}
HIP_REGION_Z = (110.0, 330.0)


def base(path=BASE):
    man = json.load(open(path))
    b = F.Body(man)
    b.standing = man.get("standing_pose_deg", {})
    return b


def mirror_x(m):
    v = m.vertices.copy(); v[:, 0] *= -1
    return trimesh.Trimesh(v, m.faces[:, ::-1], process=True)


def mf(m):
    import manifold3d as M
    return M.Manifold(M.Mesh(vert_properties=np.asarray(m.vertices, np.float32), tri_verts=np.asarray(m.faces, np.uint32)))


def tm(x):
    r = x.to_mesh()
    return trimesh.Trimesh(np.asarray(r.vert_properties)[:, :3], np.asarray(r.tri_verts), process=True)


def _hip_parts(body, hide=()):
    out = {}
    for n, p in body.parts.items():
        if n in hide or p.get("role") in SKIP or F.is_fastener(n, p):
            continue
        b = np.array(p["bounds_mm"])
        if b[1][2] < HIP_REGION_Z[0] - 60 or b[0][2] > HIP_REGION_Z[1] + 80:
            continue
        out[n] = p
    return out


_MESH = {}


CACHE = ROOT / ".cache/work/hip-shell/meshes"


_TAGS: dict = {}


def mesh_tag(p):
    """First 12 hex of the sha256 of the part's mesh file as it is on disk (by path, size, mtime in this process). The
    manifest's recorded mesh_sha256 goes stale when a mesh is rebuilt in place, and a cache keyed by it then serves the old
    geometry (found 2026-11-22: the owner six-side drawing drew a moved part where it had been)."""
    import hashlib
    try:
        f = F.src(p["mesh"])
        st = f.stat()
        k = (str(f), st.st_size, st.st_mtime_ns)
        if k not in _TAGS:
            _TAGS[k] = hashlib.sha256(f.read_bytes()).hexdigest()[:12]
        return _TAGS[k]
    except (OSError, KeyError, TypeError):
        return (p.get("mesh_sha256") or p.get("native_step_sha256") or "nohash")[:12]


def _mesh(body, n, faces=2500):
    """Decimated part mesh, cached on disk by the sha256 of the part's mesh file (decimating the big shells costs GBs)."""
    key = (n, faces)
    if key not in _MESH:
        p = body.parts[n]
        tag = mesh_tag(p)
        f = CACHE / f"{n}-{faces}-{tag}.npz"
        if f.exists():
            d = np.load(f); m = trimesh.Trimesh(d["v"], d["f"], process=False)
        else:
            m = body.mesh(n)
            if len(m.faces) > faces:
                m = m.simplify_quadric_decimation(face_count=faces)
            CACHE.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(f, v=np.asarray(m.vertices), f=np.asarray(m.faces))
        _MESH[key] = m
    return _MESH[key]
