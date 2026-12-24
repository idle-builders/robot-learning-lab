"""Helpers of the roll-flip hip (owner D-12 / D-13) that the hip-shell and thigh-shell builders import: kit, closed(), library_poses(),
merge(), save_npz(), STEEL, VARIANT, OUT, F, fit_poses(), brep()."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
HIP = ROOT / "robot/body/hip-shell"
sys.path.insert(0, str(HIP)); sys.path.insert(0, str(HIP / "sections"))
import kit  # noqa: E402  (the hip-shell kit: leg motion helpers, kit.F = checks/bodylib)
from leg_motion import GRID, J, library_poses, solid  # noqa: E402

sys.path.append(str(HERE))
import build_upper_hip_connectors as B  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sys.path.insert(0, str(ROOT / "robot/body"))
from checks import brep as LFIT  # noqa: E402                    # B-rep helpers (common volume, distance, transform, boxes)
F = kit.F                                                       # checks/bodylib (Body, load_mesh, src)

OUT = B.RF_ART
REPORT = OUT / "report.json"
SHELL_PASS = B.RF_SHELL_PASS
VARIANT = SHELL_PASS.with_name("assembly-parts-roll-flip.json")
MOVED = OUT / "parts" / "moved"
NEW4, NEW5 = "thigh_roll_flip", "hip_pitch_to_roll_roll_flip"
OLD4, OLD5 = "thigh_combined", "hip_pitch_to_roll_combined"
COVERS = ("thigh_front_hard_cover", "thigh_back_hard_cover")


def merge(section, data):
    rep = json.loads(REPORT.read_text()) if REPORT.exists() else {}
    rep[section] = data
    rep["source_code"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__), Path(B.__file__))}
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(rep, indent=1) + "\n")


def turn_T(side):
    """Case turn about its own shaft (= the roll axis): Ry(RF_TURN_DEG) about (56, 190) on the right, mirrored left."""
    a = np.radians(B.RF_TURN_DEG)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    p = np.array([B.RF_AX, 0.0, B.RF_AZ])
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = p - R @ p
    if side == "L":
        M = np.diag([-1.0, 1.0, 1.0, 1.0]); T = M @ T @ M
    return T


def turn_T_at(x_mm):
    """turn_T for a case whose box centre is at x_mm: the right-side turn on RF_AX's side of the mirror plane (geometry
    mirror_plane_x_mm, checks/data/roles.json), its mirror on the other side. The side comes from where the part is, not its name."""
    from checks.relations import GEO
    x0 = GEO["mirror_plane_x_mm"]
    return turn_T("R" if (x_mm - x0) * (B.RF_AX - x0) > 0 else "L")


# ------------------------------------------------------------------------------------------------ manifest variant
def save_npz(name, mesh):
    MOVED.mkdir(parents=True, exist_ok=True)
    f = MOVED / f"{name}.npz"
    np.savez_compressed(f, vertices=np.asarray(mesh.vertices, float), faces=np.asarray(mesh.faces, np.int64))
    return dict(mesh=str(f.relative_to(ROOT)), mesh_sha256=hashlib.sha256(f.read_bytes()).hexdigest(), mesh_units="mm",
                bounds_mm=[np.round(mesh.bounds[0], 3).tolist(), np.round(mesh.bounds[1], 3).tolist()])


OLD_KNEE_SCREWS = "A9_BPA2x3_proposal_"     # the old C047 knee's 4 PA2x3 per leg (shell-pass manifest)
sys.path.insert(0, str(ROOT / "robot/body/standard-hardware"))
import hardware_set as HS  # noqa: E402  the body's hardware set (T-nbjes7)
SET_SCREWS = HS.load()["screws"]          # every generated screw: the set's head (ISO 7380-1 button) and one of its lengths
def _screw_steel_g_mm3():
    """g/mm3 of the generated screws: the materials.json entry data/hardware.json screw_standards names (screw_plan.standards())."""
    sys.path.insert(0, str(ROOT / "robot/body/fastening"))
    import screw_plan as SP
    return SP.standards()["density_g_cm3"] * 1e-3


STEEL = _screw_steel_g_mm3()                # g/mm3 (7.85e-3 for Steel 304 sleeve, 2026-11-24)


def brep(name, man_parts, turned=False, min_solid_mm3=0.0):
    """The part's native STEP solids in the manifest frame; min_solid_mm3: only solids of at least this volume (a servo's
    external housing without its internal gears: the part's exact_fit.min_solid_mm3 setting); turned: the roll-flip turn of
    the case's side (turn_T_at its box centre)."""
    from build123d import Compound, import_step, Location
    p = man_parts[name]
    path = p.get("native_step") or p.get("native_step_unmodified")
    sh = import_step(str(F.src(path)))
    off = p.get("native_step_offset_mm") or [0.0, 0.0, 0.0]
    sh = sh.moved(Location(tuple(float(v) for v in off)))
    sols = sh.solids()
    if min_solid_mm3:
        sols = [s for s in sols if s.volume >= min_solid_mm3]
    c = Compound(children=list(sols))
    return LFIT.transform_shape(c, turn_T_at(0.5 * sum(float(b[0]) for b in p["bounds_mm"]))) if turned else c


def fit_poses():
    """The exact-fit pose list [(name, {joint: deg})]: checks/data/pose_sets.json fit_poses (fit_check_upper_hip.py's list on the
    current joint names, plus the hip-shell target extremes), read by checks.core; the sweep angles inside a joint's range and its
    ends come from the range the body definitions declare, the stress angles beyond it from the table."""
    from checks import core
    return core.fit_poses()


# ------------------------------------------------------------------------------------------------ closed solids
sys.path.insert(0, str(ROOT / "robot/body"))
from checks import cachefs  # noqa: E402
from checks.relations import ROLES as _ROLES  # noqa: E402   (role classes: which roles are a servo case)
SOLIDS = cachefs.work() / "roll-flip/solids"    # keyed by what the solid is made from (_closed_key), shared with the worktrees
VOX = 0.4
CLOSED_VERSION = "c2"   # 2026-11-24: content key (no part name) and seeded surface samples. c1 entries ({name}-{mesh sha}.npz) were
                        # keyed by the part name and filled from unseeded random samples: the same open mesh (SameSky_4010_fan)
                        # filled to 6996-7002 mm3 and came out trimesh-watertight on one run and not on another, real vs renamed body.
_SEED = 0               # surface samples of the voxel fills: fixed, so one mesh always gives one solid. The fill still depends on
                        # the samples: on the fan, 11 of 14 seeds 6994-6998 mm3, 3 seeds 6440-6465 (a pocket seals or not); 0 is typical


def _file_sha(path):
    import hashlib
    try:
        return hashlib.sha256(F.src(path).read_bytes()).hexdigest()[:16]
    except (OSError, TypeError, KeyError):
        return None


def _lm_vox():
    """leg_motion's voxel size (the _lm_solid fill), part of the closed() cache key."""
    from leg_motion import VOX as LVOX
    return LVOX


def _closed_key(p):
    """What closed() builds a part's solid from, never its name: the mesh file's content, the role (servo case: hull; printed
    connector: gmsh surface of the STEP), the STEP's content, offset and volume for the gmsh path, the voxel size."""
    import hashlib
    step = p.get("native_step") if p.get("role") == "printed_structural_connector" else None
    made = dict(v=CLOSED_VERSION, mesh=kit.mesh_tag(p), role=p.get("role"), servo=p.get("role") in _ROLES["classes"]["servo_case"]["roles"],
                step=_file_sha(step) if step else None, offset=p.get("native_step_offset_mm") if step else None,
                volume=p.get("volume_mm3") if step else None, vox=VOX, lm_vox=_lm_vox())
    return hashlib.sha256(json.dumps(made, sort_keys=True, default=str).encode()).hexdigest()[:24]


def _samples(full, count):
    """Surface samples of a mesh plus its vertices, from a fixed seed (trimesh's Trimesh.sample draws fresh entropy)."""
    import trimesh
    return np.vstack([trimesh.sample.sample_surface(full, int(count), seed=_SEED)[0], full.vertices])


def _lm_solid(body, n):
    """leg_motion.solid() (robot/body/hip-shell/sections/leg_motion.py) with seeded samples and no cache of its own (closed()
    caches the result by content): the decimated CAD mesh when watertight, else its voxel fill (0.75 mm), else the hull."""
    import trimesh
    from leg_motion import VOX as LVOX
    m = kit._mesh(body, n, 6000)
    if not m.is_watertight:
        from scipy.ndimage import binary_closing, binary_fill_holes
        from skimage.measure import marching_cubes
        full = body.mesh(n)
        lo = full.bounds[0] - 2 * LVOX; shape = np.ceil((full.bounds[1] - lo) / LVOX).astype(int) + 3
        pts = _samples(full, min(3e6, max(5e4, full.area / (0.35 * LVOX) ** 2)))
        idx = np.clip(np.round((pts - lo) / LVOX).astype(int), 0, shape - 1)
        g = np.zeros(shape, bool); g[tuple(idx.T)] = True
        g = binary_fill_holes(binary_closing(g, iterations=1))
        v, fc, _, _ = marching_cubes(np.pad(g, 1).astype(np.float32), 0.5)
        m = trimesh.Trimesh((v - 1) * LVOX + lo, fc, process=True)
        if len(m.faces) > 8000:
            m = m.simplify_quadric_decimation(face_count=8000)
        if not m.is_watertight:
            m = m.convex_hull
    return m


def closed(body, n):
    """Closed mesh of a part for volume overlaps. leg_motion.solid() falls back to the convex hull when its voxel fill
    does not come out watertight; that happens for the shin, the battery cradle, the selected Stage 5 and the new
    parts (hull / true volume up to 7x). Here the voxel field is smoothed before marching cubes so the surface comes
    out manifold; genuinely convex parts (motor boxes, cells) keep leg_motion's solid. Deterministic and keyed by content
    (_closed_key): a renamed part reads the same solid."""
    import trimesh
    p = body.parts[n]
    f = SOLIDS / f"{_closed_key(p)}.npz"
    d = cachefs.load_npz(f) if f.exists() else None
    if d is not None:
        return trimesh.Trimesh(d["v"], d["f"], process=False)
    s = _lm_solid(body, n)
    if p.get("role") in _ROLES["classes"]["servo_case"]["roles"]:   # a servo case (role class, checks/data/roles.json) is box-like:
        cachefs.savez(f, v=np.asarray(s.vertices), f=np.asarray(s.faces))
        return s                                                      # leg_motion's solid (its hull), as in F-03
    hull = s.convex_hull
    m = s
    if s.is_watertight and s.volume < 0.98 * hull.volume:   # leg_motion's solid is already a real (non-hull) closed mesh
        cachefs.savez(f, v=np.asarray(s.vertices), f=np.asarray(s.faces))
        return s
    step = p.get("native_step")
    g = None
    if p.get("role") == "printed_structural_connector" and step:   # gmsh conforming surface of the native STEP,
        import subprocess                                           # in a subprocess under a hard 300 s limit
        tmp = SOLIDS / f"gmsh-{os.getpid()}-{f.stem}.npz"; SOLIDS.mkdir(parents=True, exist_ok=True)
        code = ("import sys, numpy as np; sys.path.insert(0, %r); from surface_mesh import step_to_closed_mesh; "
                "from build123d import import_step; "
                "g = step_to_closed_mesh(%r, 1.0); vs = sum(s.volume for s in import_step(%r).solids()); "
                "np.savez(%r, v=g.vertices, f=g.faces, vs=vs)"
                % (str(ROOT / "robot/body/motor-refit"), str(F.src(step)), str(F.src(step)), str(tmp)))
        try:
            subprocess.run([sys.executable, "-B", "-c", code], timeout=300, check=True, capture_output=True)
            d = np.load(tmp); g = trimesh.Trimesh(d["v"], d["f"], process=True); v_step = float(d["vs"]); tmp.unlink()
        except Exception as exc:  # noqa: BLE001
            print(f"  {n}: gmsh surface not used ({type(exc).__name__}); voxel fill instead", flush=True)
    if g is not None:
        g.apply_translation(p.get("native_step_offset_mm") or [0.0, 0.0, 0.0])
        v_ref = p.get("volume_mm3") or v_step      # the manifest's volume, else the STEP's own (sum of its solids)
        if g.volume < 0:
            g.invert()
        ok = kit.mf(g).status().name == "NoError"   # manifold3d accepts the few 4-face edges where faces touch
        if ok and abs(g.volume - v_ref) < 0.02 * v_ref:
            g = slim(g)
            cachefs.savez(f, v=np.asarray(g.vertices), f=np.asarray(g.faces))
            return g
    if s.volume > 0.98 * hull.volume or not s.is_watertight:
        from scipy.ndimage import binary_closing, binary_fill_holes, gaussian_filter
        from skimage.measure import marching_cubes
        full = body.mesh(n)
        lo = full.bounds[0] - 3 * VOX; shape = np.ceil((full.bounds[1] - lo) / VOX).astype(int) + 4
        pts = _samples(full, min(4e6, max(5e4, full.area / (0.3 * VOX) ** 2)))
        idx = np.clip(np.round((pts - lo) / VOX).astype(int), 0, shape - 1)
        g = np.zeros(shape, bool); g[tuple(idx.T)] = True
        g = binary_fill_holes(binary_closing(g, iterations=1))
        v, fc, _, _ = marching_cubes(gaussian_filter(np.pad(g, 2).astype(np.float32), 0.7), 0.5)
        mv = trimesh.Trimesh((v - 2) * VOX + lo, fc, process=True)
        if mv.is_watertight and mv.volume < 0:
            mv.invert()
        if mv.is_watertight and mv.volume < 0.97 * hull.volume:
            if len(mv.faces) > 30000:
                md = mv.simplify_quadric_decimation(face_count=30000)
                mv = md if md.is_watertight else mv
            m = mv
        else:
            m = hull
    m = slim(m)
    cachefs.savez(f, v=np.asarray(m.vertices), f=np.asarray(m.faces))
    return m


def slim(m, faces=40000):
    """Decimate a closed mesh to at most `faces` while it stays a valid manifold within 1.5 % of its volume."""
    if len(m.faces) <= faces:
        return m
    v0 = abs(m.volume)
    for target in (faces, 2 * faces):
        try:
            d = m.simplify_quadric_decimation(face_count=target)
        except Exception:  # noqa: BLE001
            continue
        if kit.mf(d).status().name == "NoError" and abs(abs(d.volume) - v0) < 0.015 * v0:
            return d
    return m


# ------------------------------------------------------------------------------------------------ mass / COM
# ------------------------------------------------------------------------------------------------ wrappers on robot/body/checks
REFIT_MAN = ROOT / "artifacts/robot/body/motor-refit/assembly-parts.json"
FEM_KEYS = {"stage4_roll_flip": (f"R_{NEW4}", VARIANT), "stage5_roll_flip": (f"R_{NEW5}", VARIANT),      # report key -> (part with the FEM setup, manifest)
            "stage4_selected": ("R_thigh_combined", REFIT_MAN), "stage5_selected": ("R_hip_pitch_to_roll_combined", REFIT_MAN)}  # selected = motor-refit parts
PRINTED_ROLES = "printed_structural_connector,printed_structural_carrier"
