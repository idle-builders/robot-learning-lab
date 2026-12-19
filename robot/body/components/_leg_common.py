"""Shared helpers of the leg components (robot/body/components/leg.py): skeleton files, JSON conversion, the stand-ins
that take a builder's body reads from the skeleton (registered interfaces, a skeleton body, a manifest path that raises)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for p in ("robot/body/leg", "robot/body/motor-refit", "robot/body", "robot/body/bom", "robot/body/fastening"):
    if str(ROOT / p) not in sys.path:
        sys.path.insert(0, str(ROOT / p))
SKELETONS = ROOT / "robot/body/skeleton"
NOTE = ("Frame: body frame of the selected manifest (+x R side, -y face, +z up), mm; L = mirror x. Extracted from today's "
        "body by robot/body/components/leg.py extract; the leg components read only this.")


def arr(v):
    """JSON-ready copy (numpy arrays and scalars as lists and numbers)."""
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, dict):
        return {str(k): arr(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [arr(x) for x in v]
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        return v.item()
    return v


def kabsch(A, B):
    """Rigid 4x4 taking points A onto B (row-matched) and its largest residual (mm)."""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = cb - R @ ca
    return T, float(np.abs(A @ R.T + T[:3, 3] - B).max())


def load(name: str) -> dict:
    return json.loads((SKELETONS / name).read_text())


def save(name: str, source_manifest: Path, entries: dict) -> dict:
    sk = dict(schema="ape0-skeleton/0", section="leg", note=NOTE, source_manifest=str(Path(source_manifest).relative_to(ROOT)),
              **entries)
    SKELETONS.mkdir(parents=True, exist_ok=True)
    (SKELETONS / name).write_text(json.dumps(arr(sk), indent=1) + "\n")
    return sk


def iface_subset(iface: dict, parts) -> dict:
    """The registered instances and defined holes of these parts (interfaces.instances rows)."""
    return dict(instances=[i for i in iface["instances"] if i["part"] in parts],
                holes=[h for h in iface["holes"] if h["part"] in parts])


def iface(raw: dict) -> dict:
    """interfaces.instances' result from its skeleton copy (hole openings and axes as arrays, as the builders get them)."""
    holes = []
    for h in raw["holes"]:
        h = dict(h)
        for f in ("opening", "axis_out"):
            if isinstance(h.get(f), list):
                h[f] = np.array(h[f], float)
        holes.append(h)
    return dict(instances=[dict(i) for i in raw["instances"]], holes=holes)


class SkeletonBody:
    """Stands in for checks.bodylib.Body inside a builder: the skeleton's joints and standing pose; for the parts whose
    bounds alone the builder reads, a box of those bounds; for the parts given as meshes (meshes: {name: loader}), that
    mesh. Any other mesh raises."""

    def __init__(self, entry: dict, meshes: dict | None = None):
        self.joints = {j["name"]: j for j in entry.get("joints", [])}
        self.child_joint = {j["child"]: j for j in self.joints.values()}
        self.standing = entry.get("standing", {})
        self.parts = {n: dict(r) for n, r in entry.get("rows", {}).items()}
        self._bounds = entry.get("bounds", {})
        self._loaders = meshes or {}
        self._mesh = {}

    def mesh(self, name):
        import trimesh
        if name not in self._mesh:
            if name in self._loaders:
                self._mesh[name] = self._loaders[name]()
            elif name in self._bounds:
                self._mesh[name] = trimesh.creation.box(bounds=np.array(self._bounds[name], float))
            else:
                raise RuntimeError(f"leg component read the mesh of {name}: add what it needs to the leg skeleton")
        return self._mesh[name]

    def link_T(self, link, q):
        from checks import bodylib as F
        return F.Body.link_T(self, link, q)


def no_manifest(path, payload: str | None = None):
    """A Path whose read raises (the builder's whole-body manifest), or, with payload, returns that stand-in JSON."""
    class _P(type(path)):
        def read_text(self, *a, **k):
            if payload is None:
                raise RuntimeError("leg component read the whole-body manifest: add what it needs to the leg skeleton")
            return payload

        def open(self, *a, **k):
            raise RuntimeError("leg component opened the whole-body manifest: add what it needs to the leg skeleton")
    return _P(str(path))


def mirror_mesh(m):
    """The L twin of a closed R mesh: x mirrored, winding reversed, connectivity kept."""
    v = m.vertices.copy()
    v[:, 0] *= -1
    return type(m)(v, m.faces[:, ::-1], process=False)
