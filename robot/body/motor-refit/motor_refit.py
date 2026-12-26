"""Part export the body builders share: STEP, closed mesh and the record of a solid (save), compounds of sleeves.
The refit of the r1 body to the three-tier motor set (T-jrnxfn, M-44khpr, M-jrrxya, M-jxjse2) this file made is in Git
history before 2026-12-25; its configured values stay in motor_refit.bom.yaml.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import trimesh
from OCP.gp import gp_Dir, gp_Pnt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import cad_ops as C  # noqa: E402
sys.path.insert(0, str(ROOT / "robot/body"))
sys.path.insert(0, str(ROOT / "robot/body/bom"))
import bom_config as BOM_CONFIG  # noqa: E402  (joint ranges from the body definitions)
from checks import bodylib as F  # noqa: E402

OUT = ROOT / "artifacts/robot/body/motor-refit"
PARTS = OUT / "parts"


def load_step(path):
    from build123d import import_step
    return import_step(str(F.src(path))).wrapped


def save(name, shape, kind="printed"):
    from build123d import Solid, Compound, export_step
    PARTS.mkdir(parents=True, exist_ok=True)
    sols = C.solids(shape)
    obj = Solid(sols[0]) if len(sols) == 1 else Compound(shape)
    step = PARTS / f"{name}.step"
    export_step(obj, str(step))
    tm = None
    try:  # closed, conforming surface (exact mesh booleans in the checks need it)
        from surface_mesh import step_to_closed_mesh
        tm = step_to_closed_mesh(step, 1.2 if kind == "printed" else 1.6)
        if F.to_mf(tm) is None:
            tm = None
    except Exception as exc:
        print(f"{name}: gmsh surface mesh failed ({str(exc)[:60]}); OCC tessellation used", flush=True)
    if tm is None:
        from build123d import export_stl
        stl = PARTS / f"{name}.stl"
        export_stl(obj, str(stl), tolerance=0.04, angular_tolerance=0.25)
        tm = trimesh.load(stl, force="mesh", process=True); stl.unlink()
    v = np.asarray(tm.vertices, float); f = np.asarray(tm.faces, np.int64)
    npz = PARTS / f"{name}.npz"
    np.savez_compressed(npz, vertices=v, faces=f)
    vol = C.volume(shape)
    return dict(native_step=str(step.relative_to(ROOT)), mesh=str(npz.relative_to(ROOT)), mesh_units="mm",
                native_step_sha256=hashlib.sha256(step.read_bytes()).hexdigest(),
                mesh_sha256=hashlib.sha256(npz.read_bytes()).hexdigest(),
                bounds_mm=[v.min(0).round(3).tolist(), v.max(0).round(3).tolist()],
                native_solid_count=len(sols), native_validity=[bool(C.valid(s)) for s in sols],
                volume_mm3=round(vol, 2), **(BOM_CONFIG.mass_record(name, vol, builder="motor-refit") if kind == "printed" else {}))


def compound(shapes):
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound
    c = TopoDS_Compound(); b = BRep_Builder(); b.MakeCompound(c)
    for s in shapes:
        b.Add(c, s)
    return c
