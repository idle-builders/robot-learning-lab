"""Child process of parts.py: build one component at one level into OUT (a fresh folder). Runs under the read recorder
(robot/body/bom/gensite) so the version knows every file it read.

  python -B robot/body/components/run.py COMPONENT LEVEL OUT"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "robot/body/components"))


def mesh_of(shapes, level):
    """One trimesh of the shapes (mm): coarse tessellation for draft, the builder's for final."""
    import tempfile
    import trimesh
    from build123d import Compound, export_stl
    comp = Compound(children=list(shapes))
    tol, ang = (0.08, 0.3) if level == "draft" else (0.02, 0.08)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "m.stl"
        export_stl(comp, str(p), tolerance=tol, angular_tolerance=ang)
        return trimesh.load(str(p), force="mesh", process=True), comp


def main():
    component, level, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    import arm
    t0 = time.time()
    parts = arm.build(component, level)
    t_geo = time.time() - t0
    import numpy as np
    import trimesh
    rows = {}
    for name, shapes in parts.items():
        m, comp = mesh_of(shapes, level)
        m.apply_scale(0.001)                              # display GLB convention (robot/body/bom/display_glb.py): metres
        sc = trimesh.Scene()
        sc.add_geometry(m, node_name=name, geom_name=name)
        sc.export(str(out / f"{name}.glb"))
        if level == "final":
            from build123d import export_step
            export_step(comp, str(out / f"{name}.step"))
        bb = comp.bounding_box()
        rows[name] = dict(volume_mm3=round(float(sum(s.volume for s in shapes)), 1), solids=len(shapes),
                          valid=bool(all(s.is_valid for s in shapes)), faces=int(len(m.faces)),
                          bounds_mm=[[round(bb.min.X, 2), round(bb.min.Y, 2), round(bb.min.Z, 2)],
                                     [round(bb.max.X, 2), round(bb.max.Y, 2), round(bb.max.Z, 2)]])
    (out / "build.json").write_text(json.dumps(dict(component=component, level=level, parts=rows,
                                                    geometry_s=round(t_geo, 1), total_s=round(time.time() - t0, 1)), indent=1))


if __name__ == "__main__":
    main()
