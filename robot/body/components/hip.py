"""Hip components on the skeleton (docs/research/build-and-landing.md "A different paradigm").

The pelvis form builder (robot/body/hip-shell/hip_section/pelvis_form.py) makes every surface from its own configured
values (pelvis_form.bom.yaml): it reads no body manifest and no other generator's output. Its one input from another
section is the place of the lower pelvis battery cells 08 / 09, read from the motor-refit definition's config (`_cells`)
and cut from the core as their clearance envelope. `extract` writes that into the hip skeleton (robot/body/skeleton/hip.json);
`install` makes the builder take it from there. The moving hip pieces need nothing from the rest of the body
(robot/body/skeleton/hip-pieces.json holds only the manifest they must never read).

Components (each one generator of today's builder, run unchanged with its output folder in the build's own scratch):
  hip.pieces   generator hip-pieces: R/L_hip_cheek_shell (L the builder's own x mirror of R), their mount screws, nuts and
               steel sleeve sets
  hip.core     generator pelvis-core: pelvis_core_front / _back (each half meshed in its own spawned process), the chest
               accent, their mount screws, nuts and steel sleeve sets
Not a component: generator pelvis-core-body only composes the body manifest (the arm-shell body plus the core), which the
dashboard's composition of pinned components replaces. The core's mounts.json (the torso chassis posts' input) is not a part.

Levels: the shells are signed distance fields meshed by marching cubes (rounds and fillets are in the field, there is no
fillet pass to skip). draft meshes the same fields on a DRAFT_GRID times coarser grid and evaluates the field in the forked
pool from fewer points on (shape and interfaces: bounds within 0.1 mm, walls thinner, volume up to 7 % low); final is the
builder unchanged. Field evaluation dominates both levels (the grid, then the vertex projection)."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HIP = ROOT / "robot/body/hip-shell/hip_section"
for p in (HIP, ROOT / "robot/body", ROOT / "robot/body/bom"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

SOURCES = ["robot/body/hip-shell"]
SKELETON = ROOT / "robot/body/skeleton/hip.json"
PIECES_SKELETON = SKELETON.with_name("hip-pieces.json")
COMPONENTS = {
    "hip.pieces": "pieces",
    "hip.core": "core",
}
DRAFT_GRID = 4.0          # draft: grid spacing x this (GRID_H 0.3 -> 1.2 mm, GRID_H_CORE 0.35 -> 1.4 mm)
DRAFT_POOL_MIN = 20000    # draft: points from which a field evaluation goes to the forked pool (the builder: 300000)
CELL_KEYS =("CELL_Z", "CELL_R", "CELL_Y", "CELL_L")
_ORIG = {}


def skeleton_of(component: str) -> Path:
    return PIECES_SKELETON if component == "hip.pieces" else SKELETON


def extract() -> dict:
    """The hip skeletons, from today's body: the battery cells' place (motor-refit config, as pelvis_form._cells reads it)."""
    import bom_config as config
    manifest = config.body_manifest()
    mr = config.section("motor-refit")
    note = ("Frame: body frame of the selected manifest (+x R side, -y face, +z up), mm. Extracted from today's body by "
            "robot/body/components/hip.py extract; the hip components read only this.")
    sk = dict(schema="ape0-skeleton/0", section="hip", note=note, source_manifest=manifest,
              battery_cells=dict(doc="lower pelvis cells 08 / 09 (motor-refit config): axis heights CELL_Z, radius CELL_R, "
                                     "centre y CELL_Y, length CELL_L; the core cuts their clearance envelope",
                                 **{k: config.unfrozen(mr[k]) for k in CELL_KEYS}))
    SKELETON.parent.mkdir(parents=True, exist_ok=True)
    SKELETON.write_text(json.dumps(sk, indent=1) + "\n")
    PIECES_SKELETON.write_text(json.dumps(dict(schema="ape0-skeleton/0", section="hip", note=note + " The moving hip pieces "
                                               "need nothing from the rest of the body.", source_manifest=manifest), indent=1) + "\n")
    return sk


def install(level: str | None, core: bool):
    """Point the builder at the skeleton, make any body read raise, coarsen the grid at draft; returns the builder module."""
    import pelvis_form as PF
    sk = json.loads((SKELETON if core else PIECES_SKELETON).read_text())

    def no_body(*a, **k):
        raise RuntimeError("hip component read the body manifest: add what it needs to the hip skeleton")
    PF.selected_manifest = PF.load_body = no_body
    if core:
        c = sk["battery_cells"]
        PF._cells = lambda q: (c["CELL_Z"], c["CELL_R"], c["CELL_Y"] - c["CELL_L"] / 2, c["CELL_Y"] + c["CELL_L"] / 2)
        if "mesh_half" not in _ORIG:
            _ORIG["mesh_half"] = PF._mesh_half_job
        PF._mesh_half_job = _mesh_half_job         # each core half meshes in a spawned process: install the skeleton there too
    if level == "draft":
        PF.P["GRID_H"] = PF.P["GRID_H"] * DRAFT_GRID
        PF.P["GRID_H_CORE"] = PF.P["GRID_H_CORE"] * DRAFT_GRID
        PF.P["_COMPONENT_DRAFT"] = True
        _draft_eval(PF)
    return PF


def _draft_eval(PF):
    """Draft: evaluate the field in the forked pool from DRAFT_POOL_MIN points on. The builder pools only from 300000
    points, so on the coarse grid the vertex projection (3 Newton steps, 7 field evaluations each, about 0.2 M vertices
    per core half) ran in one process: 300 of a half's 390 s (2026-12-19)."""
    import multiprocessing as mp

    def eval_field(fname, q, P, workers=8):
        f = getattr(PF, fname)
        f(q, P[:64])
        if len(P) < DRAFT_POOL_MIN:
            return PF._eval_chunks(lambda X: f(q, X), P)
        k = int(np.ceil(len(P) / workers))
        with mp.get_context("fork").Pool(workers) as pool:
            parts = pool.map(PF._eval_job, [(fname, q, P[i:i + k]) for i in range(0, len(P), k)])
        return np.concatenate(parts)
    PF.eval_field = eval_field


def _mesh_half_job(half, q, out):
    """pelvis_form._mesh_half_job in its spawned process, on the skeleton (the draft grid comes in q)."""
    PF = install(None, core=True)
    if q.get("_COMPONENT_DRAFT"):
        _draft_eval(PF)
    _ORIG["mesh_half"](half, q, out)


def build(component: str, level: str) -> dict:
    """{part name: trimesh (mm, body frame)} of the component, R and L."""
    import trimesh
    stage = COMPONENTS[component]
    PF = install(level, core=stage == "core")
    with tempfile.TemporaryDirectory(prefix=f"hip-{stage}-") as d:
        tmp = Path(d)
        if stage == "pieces":
            PF.PIECES_OUT = tmp
            PF.step_hip_pieces(None)
        else:
            PF.CORE_OUT = tmp
            PF.step_pelvis_core(None)
        out = {}
        for f in sorted(tmp.glob("*.npz")):
            z = np.load(f)
            out[f.stem] = trimesh.Trimesh(np.asarray(z["vertices"], float), np.asarray(z["faces"]), process=False)
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["extract"]:
        extract()
    else:
        sys.exit("usage: hip.py extract")
