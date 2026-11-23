"""Hip-section shell CAD (Idle T-5hh75w): the owner's D-12 nesting as B-rep, two options.

  nested     fixed core lower section with a socket about each hip yaw axis and a near-cylindrical keel bore;
             one moving piece per leg on the yaw link (collar in the socket, drum about the pitch axis, inboard end
             about the yaw axis sliding in the keel bore, slits for the yellow pitch-to-roll connector)
  nested-v   the same, the keel below the cells narrowed to the owner's V: the bore is a cone about the yaw axis there

Frame: +X right, -Y front, +Z up, mm (manifest frame). Right side built, the left is the mirror (x -> -x).
Axes (right): yaw vertical through (59, 2); pitch along x at (y 2, z 219); roll along y at (x 56, z 190).

  .venv/bin/python -B robot/body/hip-shell/hip_section/hip_section_cad.py base            # body manifest (main's, read-only)
  .venv/bin/python -B robot/body/hip-shell/hip_section/hip_section_cad.py sweep           # leg / core occupancy over the library
  .venv/bin/python -B robot/body/hip-shell/hip_section/hip_section_cad.py build --option nested
  .venv/bin/python -B robot/body/hip-shell/hip_section/hip_section_cad.py measure --option nested
  .venv/bin/python -B robot/body/hip-shell/hip_section/hip_section_cad.py package --option nested
  .venv/bin/python -B robot/body/hip-shell/hip_section/hip_section_cad.py record --option nested
Run the heavy steps (sweep, build, measure, package) under infra/tools/memguard.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
ART = ROOT / "artifacts/robot/body/hip-shell/hip-section"
sys.path.insert(0, str(ROOT / "robot/body"))
SELECTED_MANIFEST = "artifacts/robot/body/arm/shoulder-clevis/shells/assembly-parts-shoulder-u-shells.json"


def main_checkout() -> Path:
    """The main checkout (this may be a worktree): the parent of git's common dir."""
    out = subprocess.run(["git", "rev-parse", "--git-common-dir"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return (ROOT / out).resolve().parent


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------------------ base body
def base():
    """The selected body as main has it, read-only: main's manifest with every file main holds named by its absolute path
    in main's checkout (the worktree's copies of the torso / thigh parts are older); files main has evicted stay relative and
    are restored from the bucket by their recorded path. -> ART/base-body.json"""
    main = main_checkout()
    src = main / SELECTED_MANIFEST
    man = json.loads(src.read_text())
    n_abs = 0
    for p in man["parts"]:
        for k in ("mesh", "native_step"):
            f = p.get(k)
            if f and not os.path.isabs(f) and (main / f).is_file():
                p[k] = str(main / f)
                n_abs += 1
    man["hip_section_base"] = dict(source=str(src), source_sha256=sha256(src), files_named_in_main=n_abs,
                                   note="main's selected manifest, files read from main's checkout (read-only)")
    ART.mkdir(parents=True, exist_ok=True)
    out = ART / "base-body.json"
    out.write_text(json.dumps(man, indent=1))
    print(out, "parts", len(man["parts"]), "files from main", n_abs)
    return out


def load_body(path=None):
    from checks import core
    return core.load_body(Path(path or ART / "base-body.json"))


# ------------------------------------------------------------------------------------------------------------ geometry
YAW_C = np.array([59.0, 2.0])
PITCH_O = np.array([0.0, 2.0, 219.0])           # pitch axis line: through here along x
LEG_LINKS = ("R_pitch_link", "R_roll_link", "R_shin", "R_ankle_pitch", "R_foot")
SKIP_ROLES = {"cut_material", "adhesive_allocation", "authored_harness"}


def pitch_polar(P):
    """(x, r, theta) about the pitch axis line; theta in degrees from the top (+z), + toward the front (-y)."""
    d = P - PITCH_O
    return d[:, 0], np.hypot(d[:, 1], d[:, 2]), np.degrees(np.arctan2(-d[:, 1], d[:, 2]))


def sample_part(body, n, spacing=1.0, cap=40000):
    import trimesh
    m = body.mesh(n)
    k = int(min(cap, max(800, m.area / spacing ** 2)))
    pts, _ = trimesh.sample.sample_surface(m, k, seed=3)
    return np.vstack([pts, m.vertices[:: max(1, len(m.vertices) // 3000)]])


def group_of(n):
    if "thigh_shell" in n:
        return "thigh shell"
    if "pitch_to_roll" in n or "roll_upper_horn" in n or "roll_passive_idler" in n or n.startswith("R_hip_pitch_ST3025_output"):
        return "yellow connector"
    if "shin" in n or "knee" in n:
        return "knee / shin"
    if "roll_servo" in n or "thigh_roll_flip" in n:
        return "roll case / thigh frame"
    return "other leg"


def sweep():
    """Leg occupancy around the hip over the library poses (A-11, 151), in two frames:
      yaw-link frame (what the moving piece sees: pitch, roll, knee), as (x, r, theta) about the pitch axis;
      torso frame (what the static keel sees: + yaw), the same coordinates.
    For each frame and leg part group, every sampled surface point is binned on x (1 mm) x theta (2 deg) keeping the
    smallest and largest r per bin over all poses -> ART/sweep.npz. Static parts near the hip in the yaw-link frame
    (turned by -yaw) are kept the same way."""
    from checks import core
    body = load_body()
    poses = core.pose_set(body, "library")
    names = [n for n, p in body.parts.items() if p["owning_link"] in LEG_LINKS and p.get("role") not in SKIP_ROLES]
    groups = sorted({group_of(n) for n in names})
    xs = np.arange(-20.0, 121.0, 1.0)
    ths = np.arange(-180.0, 180.1, 2.0)
    nx, nt = len(xs) - 1, len(ths) - 1
    # band occupancy: for r bins of 1 mm (0..90) keep a bool per (frame, group, x, theta, r)
    rs = np.arange(0.0, 91.0, 1.0)
    nr = len(rs) - 1
    occ = {f: {g: np.zeros((nx, nt, nr), bool) for g in groups} for f in ("yaw", "torso")}
    pts = {n: sample_part(body, n) for n in names}
    t0 = time.time()
    for i, (label, fam, q) in enumerate(poses):
        Ty = body.link_T("R_yaw_link", q)
        iTy = np.linalg.inv(Ty)
        for n, P in pts.items():
            T = body.link_T(body.parts[n]["owning_link"], q)
            for f, M in (("torso", T), ("yaw", iTy @ T)):
                W = P @ M[:3, :3].T + M[:3, 3]
                x, r, th = pitch_polar(W)
                ix = np.searchsorted(xs, x) - 1
                it = np.clip(np.searchsorted(ths, th) - 1, 0, nt - 1)
                ir = np.searchsorted(rs, r) - 1
                ok = (ix >= 0) & (ix < nx) & (ir >= 0) & (ir < nr)
                occ[f][group_of(n)][ix[ok], it[ok], ir[ok]] = True
        if i % 30 == 0:
            print(f"  pose {i}/{len(poses)} {time.time() - t0:.0f}s", flush=True)
    # static parts in the yaw-link frame over the yaw angles of the library (what the moving piece sweeps past)
    stat_names = [n for n, p in body.parts.items() if p["owning_link"] == "torso" and p.get("role") not in SKIP_ROLES
                  and np.array(p["bounds_mm"])[0][2] < 290 and np.array(p["bounds_mm"])[1][0] > -15
                  and not core.BL.is_fastener(n, p)]
    socc = {}
    yaws = sorted({round(q.get("R_hip_yaw", 0.0), 1) for _, _, q in poses})
    for n in stat_names:
        P = sample_part(body, n, 1.0, 30000)
        o = np.zeros((nx, nt, nr), bool)
        for y in yaws:
            iTy = np.linalg.inv(body.link_T("R_yaw_link", {"R_hip_yaw": y}))
            W = P @ iTy[:3, :3].T + iTy[:3, 3]
            x, r, th = pitch_polar(W)
            ix = np.searchsorted(xs, x) - 1
            it = np.clip(np.searchsorted(ths, th) - 1, 0, nt - 1)
            ir = np.searchsorted(rs, r) - 1
            ok = (ix >= 0) & (ix < nx) & (ir >= 0) & (ir < nr)
            o[ix[ok], it[ok], ir[ok]] = True
        if o.any():
            socc[n] = o
    np.savez_compressed(ART / "sweep.npz", xs=xs, ths=ths, rs=rs, groups=np.array(groups), static=np.array(list(socc)),
                        **{f"yaw__{g}": occ["yaw"][g] for g in groups}, **{f"torso__{g}": occ["torso"][g] for g in groups},
                        **{f"static__{n}": o for n, o in socc.items()})
    print("sweep", len(poses), "poses", len(names), "leg parts", len(socc), "static parts", f"{time.time() - t0:.0f}s")


# ------------------------------------------------------------------------------------------------------------ parameters
# Every surface is one simple parametric curve swept, revolved or extruded; these are all the numbers that define them.
COMMON = dict(
    # hip barrel: surface of revolution about the pitch axis line (y 2, z 219), outer radius R(x) = R0 - (R0 - R1)(|x| / X_T)^N
    R0=48.0, R1=36.0, X_T=80.0, N=1.5,
    WALL=2.0,                 # every printed shell wall (the core shells and today's covers are 2.0-2.1 mm)
    Z_D=252.0,                # flat deck: top of the moving piece (plane); the motor case top is at z 249
    # moving piece lower edge: one plane parallel to the pitch axis (a chord in side view), its normal THETA_N from the top
    # (+ toward the front), D_C from the axis; on the barrel the edges sit at THETA_N +- acos(D_C / R(x))
    THETA_N=-18.0, D_C=18.4,
    X_E=79.0, R_E=5.0,        # outboard end: plane x = X_E (outer face), rounded into the barrel with radius R_E
    RK=49.0,                  # inboard end: cylinder about the yaw axis (outer face radius), slides in the keel bore
    R_H=18.3,                 # top seam: hole in the core floor and in the deck about the yaw axis (yaw-to-pitch connector: 17.3)
    Z_F=254.0,                # core floor underside (plane), 2 mm over the deck
    Z_CUT=266.0,              # today's centre shells end here (plane); the new lower section starts here
    RB=50.0,                  # keel bore: cylinder about each yaw axis (keel edge radius)
    # keel lower edge, front and back: z(x) = Z_BOT + (Z_S - Z_BOT)(1 - cos(pi |x| / X_S)) / 2 for |x| < X_S, else Z_S
    KF_Z_BOT=195.0, KF_Z_S=249.5, KF_X_S=12.0,
    KB_Z_BOT=180.0, KB_Z_S=224.0, KB_X_S=32.0,
    BORE_ZV=209.0, BORE_M=0.0,   # keel bore below BORE_ZV widens as a cone about the yaw axis: rho = RB + BORE_M (BORE_ZV - z)
)
OPTIONS = {
    "nested": dict(COMMON),
    "nested-v": dict(COMMON, BORE_M=1.0),
}
TITLES = {
    "nested": "Hip section, nested collar: yaw-link hood in the core floor, cylindrical keel bore",
    "nested-v": "Hip section, nested collar with V keel: yaw-link hood, keel narrowing to a V below the cells",
}
STUDY_IDS = {"nested": "hip-section-nested-collar", "nested-v": "hip-section-nested-collar-v-keel"}
PARAM_DOC = {
    "R0": ("barrel outer radius at the centre line x 0", "mm"), "R1": ("barrel outer radius at x = X_T", "mm"),
    "X_T": ("x where the barrel radius reaches R1", "mm"), "N": ("barrel taper exponent", "-"),
    "WALL": ("shell wall", "mm"), "Z_D": ("deck height (top of the moving piece)", "mm (z)"),
    "THETA_N": ("moving piece lower edge plane: normal angle from the top (+ front)", "deg"),
    "D_C": ("moving piece lower edge plane: distance from the pitch axis", "mm"),
    "X_E": ("outboard end face", "mm (x)"), "R_E": ("outboard end round", "mm"), "RK": ("inboard end radius about the yaw axis", "mm"),
    "R_H": ("top-seam hole radius about the yaw axis (floor and deck)", "mm"), "Z_F": ("core floor underside", "mm (z)"),
    "Z_CUT": ("today's centre shells kept above this plane", "mm (z)"), "RB": ("keel bore radius about the yaw axis", "mm"),
    "KF_Z_BOT": ("keel front lower edge at the centre line", "mm (z)"), "KF_Z_S": ("keel front lower edge at the bore", "mm (z)"),
    "KF_X_S": ("keel front lower edge: half width of the curve", "mm"), "KB_Z_BOT": ("keel back lower edge at the centre line", "mm (z)"),
    "KB_Z_S": ("keel back lower edge at the bore", "mm (z)"), "KB_X_S": ("keel back lower edge: half width", "mm"),
    "BORE_ZV": ("keel bore cone starts below", "mm (z)"), "BORE_M": ("keel bore cone slope (0 = cylinder)", "mm/mm"),
}


def R_out(x, p):
    return p["R0"] - (p["R0"] - p["R1"]) * (np.clip(np.abs(np.asarray(x, float)), 0, p["X_T"]) / p["X_T"]) ** p["N"]


def R_in(x, p):
    """Inner face: the outer radius minus the wall measured along the surface normal."""
    h = 0.25
    s = (R_out(np.asarray(x) + h, p) - R_out(np.asarray(x) - h, p)) / (2 * h)
    return R_out(x, p) - p["WALL"] * np.sqrt(1 + s ** 2)


# ------------------------------------------------------------------------------------------------------------ B-rep
def _bd():
    import build123d as bd
    return bd


def _bool(kind, a, tools, fuzzy=1e-4):
    """OCC boolean with a fuzzy tolerance (the revolved spline barrels and the cylinders share tangent edges and seams that the
    exact algorithm mishandles); returns one Solid, or a Compound when the result splits."""
    bd = _bd()
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
    from OCP.TopTools import TopTools_ListOfShape
    alg = {"cut": BRepAlgoAPI_Cut, "common": BRepAlgoAPI_Common, "fuse": BRepAlgoAPI_Fuse}[kind]()
    la, lb = TopTools_ListOfShape(), TopTools_ListOfShape()
    la.Append(a.wrapped)
    for t in tools:
        lb.Append(t.wrapped)
    alg.SetArguments(la); alg.SetTools(lb); alg.SetFuzzyValue(fuzzy); alg.SetNonDestructive(True)
    alg.Build()
    if not alg.IsDone():
        raise RuntimeError(f"boolean {kind} failed")
    sh = bd.Compound(alg.Shape())
    sols = sh.solids()
    return sols[0] if len(sols) == 1 else bd.Compound(children=list(sols))


def cut(a, *tools):
    return _bool("cut", a, tools)


def common(a, *tools):
    for t in tools:
        a = _bool("common", a, [t])
    return a


def fuse(a, *tools):
    return _bool("fuse", a, tools)


SEAM_DEG = 137.0


def barrel(p, x0, x1, inner=False, end_round=None, n=33):
    """The barrel about the pitch axis line under R(x) (outer or inner face), x0..x1, as a loft through n circles (one smooth
    B-spline face, no degenerate edge on the axis); end_round rounds the x1 end."""
    bd = _bd()
    rf = R_in if inner else R_out
    a = np.radians(SEAM_DEG)                     # the surface seam sits where no cut or seam of the design runs
    xd = (0.0, -np.sin(a), np.cos(a))
    ws = [bd.Wire([bd.Edge.make_circle(float(rf(x, p)), bd.Plane((float(x), 2.0, 219.0), x_dir=xd, z_dir=(1, 0, 0)))])
          for x in np.linspace(x0, x1, n)]
    s = bd.Solid.make_loft(ws)
    if end_round:
        e = [ed for ed in s.edges() if abs(ed.center().X - x1) < 1e-2 and ed.length > 50]
        s = s.fillet(end_round, e)
    return s


YAW_SEAM_DEG = 233.0


def yaw_cyl(r, side=+1, z0=120.0, z1=320.0):
    bd = _bd()
    a = np.radians(YAW_SEAM_DEG)                 # cylinder seam away from the y = 2 and x = const planes the design cuts on
    return bd.Solid.make_cylinder(r, z1 - z0, bd.Plane((side * 59.0, 2.0, z0), x_dir=(np.cos(a), np.sin(a), 0), z_dir=(0, 0, 1)))


def bore_solid(p, side, grow=0.0):
    """The region about one yaw axis inside the keel bore: rho < RB (+ BORE_M (BORE_ZV - z) below BORE_ZV), + grow."""
    bd = _bd()
    rb, zv, m = p["RB"] + grow, p["BORE_ZV"], p["BORE_M"]
    if m <= 0:
        return yaw_cyl(rb, side)
    z0 = 140.0
    prof = [(0, 320), (rb, 320), (rb, zv), (rb + m * (zv - z0), z0), (0, z0)]
    a = np.radians(YAW_SEAM_DEG)
    w = bd.Wire.make_polygon([bd.Vector(side * 59.0 + r * np.cos(a), 2.0 + r * np.sin(a), z) for r, z in prof])
    return bd.Solid.revolve(bd.Face(w), 360, bd.Axis((side * 59.0, 2.0, 0), (0, 0, 1)))


def half_space_z(z, below=True):
    bd = _bd()
    return bd.Solid.make_box(400, 400, 300, bd.Plane((-200, -200, z - 300 if below else z)))


def chord_region(theta_n, d):
    """Half-space {(P - pitch axis) . u >= d}, u at theta_n from the top (+ toward the front), parallel to the pitch axis."""
    bd = _bd()
    a = np.radians(theta_n)
    u = np.array([0.0, -np.sin(a), np.cos(a)])
    xd = np.array([1.0, 0, 0])
    yd = np.cross(u, xd)
    o = PITCH_O + u * d - xd * 200 - yd * 200
    return bd.Solid.make_box(400, 400, 300, bd.Plane(tuple(o), x_dir=tuple(xd), z_dir=tuple(u)))


def edge_angles(x, p):
    """(front, back) lower-edge angles of the moving piece on the barrel at x (deg from the top)."""
    a = np.degrees(np.arccos(np.clip(p["D_C"] / R_out(x, p), -1, 1)))
    return p["THETA_N"] + a, p["THETA_N"] - a


KEEL_Y_FRONT, KEEL_Y_BACK = -26.0, 36.0   # the front curve holds for y < -26, the back curve for y > 36 (ruled between: open bottom)


def _keel_curve_wire(p, front, y0, z0=120.0):
    bd = _bd()
    zb, zs, xs = (p["KF_Z_BOT"], p["KF_Z_S"], p["KF_X_S"]) if front else (p["KB_Z_BOT"], p["KB_Z_S"], p["KB_X_S"])
    X = np.linspace(-xs, xs, 41)
    Z = zb + (zs - zb) * (1 - np.cos(np.pi * X / xs)) / 2
    pts = [bd.Vector(float(x), y0, float(z)) for x, z in zip(X, Z)]
    curve = bd.Edge.make_spline(pts, tangents=[bd.Vector(1, 0, 0), bd.Vector(1, 0, 0)])
    return bd.Wire([bd.Edge.make_line(bd.Vector(-120, y0, zs), pts[0]), curve, bd.Edge.make_line(pts[-1], bd.Vector(120, y0, zs)),
                    bd.Edge.make_line(bd.Vector(120, y0, zs), bd.Vector(120, y0, z0)), bd.Edge.make_line(bd.Vector(120, y0, z0), bd.Vector(-120, y0, z0)),
                    bd.Edge.make_line(bd.Vector(-120, y0, z0), bd.Vector(-120, y0, zs))])


def keel_edge_cutter(p):
    """Region below the keel's lower edge: the front curve (cosine in x) for y < KEEL_Y_FRONT, the back curve for
    y > KEEL_Y_BACK, ruled between them (that stretch is the open bottom between the legs). One solid, no split plane."""
    bd = _bd()
    ws = [_keel_curve_wire(p, True, -130.0), _keel_curve_wire(p, True, KEEL_Y_FRONT),
          _keel_curve_wire(p, False, KEEL_Y_BACK), _keel_curve_wire(p, False, 130.0)]
    return bd.Solid.make_loft(ws, ruled=True)


def extrude_oriented(face, d):
    """Extrude a planar face along d with the face turned so the solid is not inside-out (OCC booleans ignore inverted solids)."""
    bd = _bd()
    if face.normal_at().dot(d) < 0:
        face = bd.Face(face.wrapped.Reversed())
    return bd.Solid.extrude(face, d)


def moving_piece(p):
    """Right moving piece on R_yaw_link: hood about the pitch axis with a flat deck, rounded outboard end, inboard end on
    the yaw cylinder RK, lower edge on one plane parallel to the pitch axis, deck hole about the yaw axis."""
    t = p["WALL"]
    outer = barrel(p, -5.0, p["X_E"], end_round=p["R_E"])
    outer = common(outer, yaw_cyl(p["RK"]), half_space_z(p["Z_D"]), chord_region(p["THETA_N"], p["D_C"]))
    inner = barrel(p, -6.0, p["X_E"] - t, inner=True, end_round=p["R_E"] - t)
    inner = common(inner, yaw_cyl(p["RK"] - t), half_space_z(p["Z_D"] - t))
    hole = yaw_cyl(p["R_H"], z0=p["Z_D"] - t - 1.0)
    return cut(outer, inner, hole)


def core_section(body, z):
    """Outer boundary of today's two centre shells at height z (union of both sections): (n, 2) xy, closed, counter-clockwise."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    polys = []
    for n in ("center_front_shell", "center_back_shell"):
        s = body.mesh(n).section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
        for e in (s.discrete if s is not None else []):
            if len(e) > 3:
                polys.append(Polygon(e[:, :2]).buffer(0))
    u = unary_union(polys).buffer(0.6).buffer(-0.6)            # close the hairline between the two shells at y 5.7
    g = max(getattr(u, "geoms", [u]), key=lambda q: q.area)
    ext = np.asarray(g.exterior.coords)[:-1]
    if Polygon(ext).exterior.is_ccw is False:
        ext = ext[::-1]
    return ext


def smooth_closed(xy, n=240, sigma=0.6):
    """Resample a closed outline to n points by arc length and smooth it (periodic Gaussian over +-3 sigma samples)."""
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([xy, xy[:1]]), axis=0), axis=1))]
    L = seg[-1]
    s = np.linspace(0, L, n, endpoint=False)
    P = np.c_[np.interp(s, seg, np.r_[xy[:, 0], xy[0, 0]]), np.interp(s, seg, np.r_[xy[:, 1], xy[0, 1]])]
    h = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-h, h + 1) / sigma) ** 2)
    k /= k.sum()
    return np.c_[[np.convolve(np.r_[P[-h:, i], P[:, i], P[:h, i]], k, "valid") for i in (0, 1)]].T


def fixed_piece(p, body):
    """Fixed lower section on the torso: skirt (today's core section at Z_CUT continued straight down) closed by a floor
    (Z_F .. Z_F + WALL) with a hole about each yaw axis; keel between the bores on the same barrel as the moving pieces."""
    bd = _bd()
    t = p["WALL"]
    sec = smooth_closed(core_section(body, p["Z_CUT"]))
    def prism(xy, z0, z1):
        e = bd.Edge.make_spline([bd.Vector(float(x), float(y), z0) for x, y in xy], periodic=True)
        return bd.Solid.extrude(bd.Face(bd.Wire([e])), bd.Vector(0, 0, z1 - z0))
    from shapely.geometry import Polygon
    inner_xy = np.asarray(Polygon(sec).buffer(-t, join_style=1).exterior.coords)[:-1]
    inner_xy = smooth_closed(inner_xy[::-1] if not Polygon(inner_xy).exterior.is_ccw else inner_xy)
    skirt = cut(prism(sec, p["Z_F"], p["Z_CUT"]), prism(inner_xy, p["Z_F"] + t, p["Z_CUT"] + 1.0))
    bores = [bore_solid(p, +1), bore_solid(p, -1)]
    keel_out = common(barrel(p, -p["X_T"], p["X_T"]), half_space_z(p["Z_F"] + t))
    for tool in (*bores, keel_edge_cutter(p)):
        keel_out = cut(keel_out, tool)
    keel_cut = cut(common(barrel(p, -p["X_T"] - 1, p["X_T"] + 1, inner=True), half_space_z(p["Z_F"] + t + 1.0)), *bores)
    holes = [yaw_cyl(p["R_H"], s, z0=p["Z_F"] - 1, z1=p["Z_F"] + t + 1) for s in (+1, -1)]
    return cut(fuse(skirt, keel_out), keel_cut, *holes), sec


# ------------------------------------------------------------------------------------------------------------ build
MOVING = {"R": "R_hip_section_moving_shell", "L": "L_hip_section_moving_shell"}
FIXED = "pelvis_lower_shell"
CUT_SHELLS = ("center_front_shell", "center_back_shell")
COL_FIXED, COL_MOVING = [231, 222, 201, 255], [214, 206, 186, 255]    # the core's shell colour; moving pieces a shade darker


def odir(option):
    return ART / option


def tess(shape, tol=0.02, ang=0.15):
    """Closed triangle mesh of a B-rep solid (manifold3d union of its solids)."""
    import trimesh
    ms = []
    for s in shape.solids():
        v, f = s.tessellate(tol, ang)
        m = trimesh.Trimesh(np.array([(q.X, q.Y, q.Z) for q in v]), np.array(f), process=True)
        if m.volume < 0:
            m.invert()
        ms.append(m)
    return trimesh.util.concatenate(ms) if len(ms) > 1 else ms[0]


def save_npz(path, m):
    np.savez_compressed(path, vertices=np.asarray(m.vertices, np.float64), faces=np.asarray(m.faces, np.int64))


def cut_shell(body, n, z):
    """Today's centre shell n kept above the plane z (closed: manifold3d plane trim) -> trimesh."""
    import trimesh
    import manifold3d as mf
    from checks import bodylib as BL
    m = body.mesh(n)
    M = BL.to_mf(m)
    if M is None:
        sl = m.slice_plane([0, 0, z], [0, 0, 1], cap=False)
        return sl, "open mesh sliced"
    T = M.trim_by_plane((0.0, 0.0, 1.0), float(z))
    r = T.to_mesh()
    return trimesh.Trimesh(np.asarray(r.vert_properties)[:, :3], np.asarray(r.tri_verts), process=True), "closed, trimmed by the plane"


def rel(p):
    p = Path(p)
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def build(option):
    """B-rep parts -> STEP + mesh; body manifest of this option (the base body with the centre shells cut at Z_CUT and the
    new parts added) -> ART/<option>/body.json."""
    bd = _bd()
    p = OPTIONS[option]
    out = odir(option)
    (out / "parts").mkdir(parents=True, exist_ok=True)
    body = load_body()
    t0 = time.time()
    M = moving_piece(p)
    ML = bd.mirror(M, bd.Plane.YZ)
    F, sec = fixed_piece(p, body)
    shapes = {MOVING["R"]: (M, "R_yaw_link", COL_MOVING), MOVING["L"]: (ML, "L_yaw_link", COL_MOVING), FIXED: (F, "torso", COL_FIXED)}
    info = {}
    man = json.loads((ART / "base-body.json").read_text())
    for n, (s, link, col) in shapes.items():
        st = out / "parts" / f"{n}.step"
        bd.export_step(s, str(st))
        m = tess(s)
        mp = out / "parts" / f"{n}.npz"
        save_npz(mp, m)
        info[n] = dict(valid=bool(s.is_valid), solids=len(s.solids()), volume_mm3=round(float(s.volume), 1),
                       mesh_watertight=bool(m.is_watertight), faces=len(m.faces))
        man["parts"].append(dict(
            name=n, owning_link=link, role="body_shell", display_group="ape_body_shell", display_groups=["ape_body_shell"],
            native_step=rel(st), native_step_sha256=sha256(st), mesh=rel(mp), mesh_sha256=sha256(mp), mesh_units="mm",
            bounds_mm=np.round(m.bounds, 3).tolist(), volume_mm3=round(float(s.volume), 1), color=col,
            hip_section=f"{option} (hip_section_cad.py)"))
    for n in CUT_SHELLS:
        part = next(q for q in man["parts"] if q["name"] == n)
        m, how = cut_shell(body, n, p["Z_CUT"])
        mp = out / "parts" / f"{n}.npz"
        save_npz(mp, m)
        part.update(mesh=rel(mp), mesh_sha256=sha256(mp), bounds_mm=np.round(m.bounds, 3).tolist(),
                    hip_section=f"today's shell kept above z {p['Z_CUT']} ({how}); the lower section is {FIXED}")
        part.pop("volume_mm3", None)
        info[n] = dict(how=how, watertight=bool(m.is_watertight), faces=len(m.faces))
    man["hip_section"] = dict(option=option, params=p, title=TITLES[option], built=time.strftime("%Y-%m-%d %H:%M"),
                              base=man.pop("hip_section_base", None))
    (out / "body.json").write_text(json.dumps(man, indent=1))
    (out / "build.json").write_text(json.dumps(dict(option=option, params=p, parts=info, core_section_points=len(sec),
                                                    seconds=round(time.time() - t0, 1)), indent=1))
    print(json.dumps(info, indent=1), f"{time.time() - t0:.0f}s")


# ------------------------------------------------------------------------------------------------------------ measure
SEARCH = 8.0


def _mfT(M, T):
    return M.transform(np.asarray(T, float)[:3, :4])


def _bb(M):
    lo, hi = M.bounding_box()[:3], M.bounding_box()[3:]
    return np.array(lo), np.array(hi)


def measure(option):
    """Over the library poses (A-11, 151): exact-mesh (manifold3d) minimum gap and overlap of each new piece against its
    neighbours, on the checks' own screening solids (core.screen_solid: native STEP tessellation, else closed mesh);
    seams, deck lap over the floor hole, outward excess -> ART/<option>/measure.json."""
    import manifold3d as mf
    from checks import core
    p = OPTIONS[option]
    body = load_body(odir(option) / "body.json")
    poses = core.pose_set(body, "library")
    new = {MOVING["R"], MOVING["L"], FIXED}
    t0 = time.time()

    def solid(n):
        s, how = core.screen_solid(body, n, new)
        M = mf.Manifold(mf.Mesh(vert_properties=np.asarray(s.vertices, np.float32), tri_verts=np.asarray(s.faces, np.uint32)))
        return M, how
    skip = lambda n, q: q.get("role") in SKIP_ROLES or not q.get("mesh") or core.BL.is_fastener(n, q)  # noqa: E731
    near = lambda q: np.array(q["bounds_mm"])[0][2] < 300 and np.array(q["bounds_mm"])[1][2] > 120 and abs(np.array(q["bounds_mm"])).min() < 1e9  # noqa: E731
    cands = {n: q for n, q in body.parts.items() if not skip(n, q) and near(q) and n not in new}
    leg_R = [n for n, q in cands.items() if q["owning_link"] in LEG_LINKS]
    yaw_R = [n for n, q in cands.items() if q["owning_link"] == "R_yaw_link"]
    static = [n for n, q in cands.items() if q["owning_link"] == "torso"]
    sol, how = {}, {}
    for n in [*new, *leg_R, *yaw_R, *static]:
        sol[n], how[n] = solid(n)
    print("solids", len(sol), f"{time.time() - t0:.0f}s", flush=True)

    def group(n):
        q = body.parts[n]
        if q["owning_link"] == "torso":
            return "static: " + ("core shells" if n in CUT_SHELLS else "cells 08/09" if "Lower_Pelvis" in n else
                                 "cradle" if "stage2" in n else "chassis" if "stage1" in n else "yaw servo" if "yaw_servo" in n else "other static")
        if q["owning_link"] == "R_yaw_link":
            return "same link (yaw)"
        return "leg: " + group_of(n)

    def pair_rows(A, linkA, others, posesel):
        rows = {}
        for i, (lab, fam, q) in enumerate(posesel):
            TA = body.link_T(linkA, q)
            WA = _mfT(sol[A], TA)
            loA, hiA = _bb(WA)
            for n in others:
                TB = body.link_T(body.parts[n]["owning_link"], q)
                WB = _mfT(sol[n], TB)
                loB, hiB = _bb(WB)
                if np.any(loA > hiB + SEARCH) or np.any(hiA < loB - SEARCH):
                    continue
                g = WA.min_gap(WB, SEARCH)
                ov = (WA ^ WB).volume() if g <= 0.0 else 0.0
                r = rows.setdefault(n, dict(part=n, group=group(n), min_gap_mm=SEARCH, worst_pose=None, max_overlap_mm3=0.0,
                                            overlap_pose=None, poses_in_contact=0))
                if g < r["min_gap_mm"]:
                    r["min_gap_mm"], r["worst_pose"] = round(float(g), 3), lab
                if ov > r["max_overlap_mm3"]:
                    r["max_overlap_mm3"], r["overlap_pose"] = round(float(ov), 2), lab
                if g <= 0.0:
                    r["poses_in_contact"] += 1
        return sorted(rows.values(), key=lambda r: (r["min_gap_mm"], -r["max_overlap_mm3"]))

    res = dict(option=option, params=p, poses=len(poses), search_mm=SEARCH,
               solids={n: how[n] for n in new}, method="manifold3d min_gap / boolean volume on core.screen_solid solids, library poses (A-11)")
    # moving piece (right) vs everything near it over the library; same-link parts are fixed relative to it
    res["moving_R"] = pair_rows(MOVING["R"], "R_yaw_link", [FIXED, *leg_R, *static], poses)
    stand = [("standing", "standing", dict(body.standing))]
    res["moving_R_same_link_standing"] = pair_rows(MOVING["R"], "R_yaw_link", yaw_R, stand)
    print("moving", f"{time.time() - t0:.0f}s", flush=True)
    # fixed piece vs the right leg (+ its moving piece) over the library; vs static parts at standing (the left side mirrors)
    res["fixed_vs_leg_R"] = pair_rows(FIXED, "torso", [MOVING["R"], *leg_R, *yaw_R], poses)
    res["fixed_vs_static"] = pair_rows(FIXED, "torso", [n for n in static if n not in CUT_SHELLS] + list(CUT_SHELLS), stand)
    print("fixed", f"{time.time() - t0:.0f}s", flush=True)
    # the two moving pieces: right posed, left standing or at the mirrored pose
    mir = []
    for lab, fam, q in poses:
        qq = dict(q)
        for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee"):
            if f"R_{j}" in q:
                qq[f"L_{j}"] = q[f"R_{j}"] - (body.standing.get(f"R_{j}", 0.0) - body.standing.get(f"L_{j}", 0.0))
        mir.append((lab + " / left mirrored", fam, qq))
    res["moving_R_vs_L"] = pair_rows(MOVING["R"], "R_yaw_link", [MOVING["L"]], poses + mir)
    res.update(seams(option, body, poses))
    res["excess"] = excess(option, body, poses)
    res["seconds"] = round(time.time() - t0, 1)
    (odir(option) / "measure.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k in ("seams", "excess")}, indent=1)[:3000])
    for k in ("moving_R", "fixed_vs_leg_R", "moving_R_vs_L", "fixed_vs_static", "moving_R_same_link_standing"):
        print(k)
        for r in res[k][:10]:
            print(f"   {r['part'][:48]:48s} {r['group'][:26]:26s} gap {r['min_gap_mm']:7.2f}  ov {r['max_overlap_mm3']:9.1f}  n {r['poses_in_contact']:3d}  {r['worst_pose']}")
    print(f"{time.time() - t0:.0f}s")


def seams(option, body, poses):
    """Top seam (deck under the floor hole) and keel seam (inboard end on the yaw cylinder RK in the bore RB)."""
    p = OPTIONS[option]
    yaws = sorted({round(q.get("R_hip_yaw", 0.0), 2) for _, _, q in poses})
    # deck lap over the floor hole: the deck is the moving piece's face at z = Z_D; its boundary distance from the yaw axis
    import trimesh
    m = body.mesh(MOVING["R"])
    sec = m.section(plane_origin=[0, 0, p["Z_D"] - 0.3], plane_normal=[0, 0, 1])
    pts = np.vstack(sec.discrete) if sec is not None else np.zeros((0, 3))
    rho = np.hypot(pts[:, 0] - 59.0, pts[:, 1] - 2.0)
    outer = rho[rho > p["R_H"] + 0.5]
    lap = float(outer.min() - p["R_H"]) if len(outer) else None
    # keel seam jog: points on the keel's outer edge along the bore, measured against the drum's outer surface turned by yaw
    F = body.mesh(FIXED)
    V = F.vertices
    rhoF = np.hypot(V[:, 0] - 59.0, V[:, 1] - 2.0)
    x, r, th = pitch_polar(V)
    rb = p["RB"] + p["BORE_M"] * np.maximum(p["BORE_ZV"] - V[:, 2], 0)
    edge = V[(np.abs(rhoF - rb) < 0.3) & (np.abs(r - R_out(x, p)) < 0.3) & (V[:, 2] < p["Z_F"])]
    jog = {}
    for y in yaws:
        if not len(edge):
            break
        t = np.radians(-y)                                      # keel point in the moving piece's frame (turned back by yaw)
        d = edge[:, :2] - YAW_C
        P = edge.copy()
        P[:, 0] = YAW_C[0] + np.cos(t) * d[:, 0] - np.sin(t) * d[:, 1]
        P[:, 1] = YAW_C[1] + np.sin(t) * d[:, 0] + np.cos(t) * d[:, 1]
        xx, rr, tt = pitch_polar(P)
        fa, ba = edge_angles(xx, p)
        on = (tt <= fa) & (tt >= ba) & (P[:, 2] <= p["Z_D"])
        if on.any():
            jog[y] = round(float(np.abs(rr[on] - R_out(xx[on], p)).max()), 2)
    return dict(seams=dict(
        top_seam="flat: the deck (z %.0f) turns under the core floor (z %.0f) about the yaw axis; gap %.1f mm, no travel, no step"
                 % (p["Z_D"], p["Z_F"], p["Z_F"] - p["Z_D"]),
        top_seam_deck_lap_over_floor_hole_mm=None if lap is None else round(lap, 2),
        keel_seam="inboard end (cylinder RK %.0f about the yaw axis) slides in the keel bore (RB %.0f): radial gap %.1f mm"
                  % (p["RK"], p["RB"], p["RB"] - p["RK"]),
        keel_seam_slide_mm_at_max_yaw=round(float(np.radians(max(abs(min(yaws)), abs(max(yaws)))) * p["RK"]), 1),
        keel_seam_skin_jog_mm_by_yaw={str(k): v for k, v in jog.items()},
        keel_seam_skin_jog_max_mm=max(jog.values()) if jog else None,
        keel_seam_edge_points=int(len(edge)),
        slits="none: the lower edges are set above the yellow connector's sweep (its min gap to the piece is in moving_R)"))


def excess(option, body, poses):
    """Outward reach of the new parts against today's silhouette: core section at Z_CUT (plan), the chest / back extremes, the
    thigh shells; standing and the worst library pose (the moving piece turns with yaw)."""
    from shapely.geometry import Point, Polygon
    p = OPTIONS[option]
    core = Polygon(core_section(body, p["Z_CUT"]))
    sil = dict(x_max=85.6, y_front=-49.5, y_back=59.8)
    out = {}
    for n, link in ((MOVING["R"], "R_yaw_link"), (FIXED, "torso")):
        V = body.mesh(n).vertices[:: 3]
        best = dict(outside_waist_outline_mm=-1e9, pose=None)
        ext = None
        stand = [("standing", "standing", dict(body.standing))]
        for lab, fam, q in stand + (poses if link != "torso" else []):
            T = body.link_T(link, q)
            W = V @ T[:3, :3].T + T[:3, 3]
            d = max(core.exterior.distance(Point(*w[:2])) * (0 if core.contains(Point(*w[:2])) else 1) for w in W[:: 7])
            if d > best["outside_waist_outline_mm"]:
                best = dict(outside_waist_outline_mm=round(float(d), 1), pose=lab)
            if lab == "standing":
                ext = dict(x_max=round(float(W[:, 0].max()), 1), y_min=round(float(W[:, 1].min()), 1), y_max=round(float(W[:, 1].max()), 1),
                           z_min=round(float(W[:, 2].min()), 1), outside_waist_outline_standing_mm=best["outside_waist_outline_mm"])
        out[n] = dict(standing=ext, worst=best,
                      vs_silhouette=dict(x=round(ext["x_max"] - sil["x_max"], 1), front=round(sil["y_front"] - ext["y_min"], 1),
                                         back=round(ext["y_max"] - sil["y_back"], 1)))
    th = [body.mesh(n).bounds for n in ("R_thigh_shell_front", "R_thigh_shell_back")]
    out["thigh_shells_standing"] = dict(y_min=round(float(min(b[0][1] for b in th)), 1), y_max=round(float(max(b[1][1] for b in th)), 1),
                                        x_max=round(float(max(b[1][0] for b in th)), 1))
    out["silhouette_reference"] = sil
    return out


# ------------------------------------------------------------------------------------------------------------ renders
LOOK_POSES =(("standing", {}),
              ("climb step (-85, -30, 30, 95)", {"R_hip_pitch": -85.0, "R_hip_roll": -30.0, "R_hip_yaw": 30.0, "R_knee": 95.0}),
              ("deep squat (-85, 0, 0, 95)", {"R_hip_pitch": -85.0, "R_hip_roll": 0.0, "R_hip_yaw": 0.0, "R_knee": 95.0,
                                              "L_hip_pitch": -85.0, "L_knee": 95.0}),
              ("turn in place, yaw 40", {"R_hip_yaw": 40.0}))
VIEWS = (("front", (0, -1, 0.08)), ("3/4 front", (0.7, -1, 0.3)), ("side", (1, 0, 0.05)), ("back", (0, 1, 0.1)),
         ("from below-front", (0.25, -1, -0.6)))
NEW_COLOURS = {MOVING["R"]: (0.86, 0.55, 0.28), MOVING["L"]: (0.86, 0.55, 0.28), FIXED: (0.36, 0.62, 0.66)}


def _scene_meshes(body, faces=3000, box=None):
    """Display meshes: no fasteners, decimated (the new parts and the cut shells are kept as built); box = ((lo), (hi)) keeps
    the torso parts within it and every part of the legs."""
    from checks import bodylib as BL
    out = {}
    keep = set(NEW_COLOURS) | set(CUT_SHELLS)
    for n, p in body.parts.items():
        if p.get("role") in SKIP_ROLES or not p.get("mesh") or (BL.is_fastener(n, p) and n not in keep):
            continue
        b = np.array(p["bounds_mm"], float)
        if box is not None and any(k in p["owning_link"] for k in ("shoulder", "arm", "finger", "head", "neck")):
            continue                                    # hip close-ups: the arms hang in front of the side view
        if box is not None and not p["owning_link"][2:] in ("yaw_link", "pitch_link", "roll_link", "shin") and (
                np.any(b[0] > box[1]) or np.any(b[1] < box[0])):
            continue
        try:
            m = body.mesh(n)
        except Exception:  # noqa: BLE001
            continue
        if len(m.faces) > faces and n not in keep:
            m = m.simplify_quadric_decimation(face_count=faces)
        elif n in CUT_SHELLS and len(m.faces) > 40000:
            m = m.simplify_quadric_decimation(face_count=40000)
        out[n] = m
    return out


def ray_image(body, meshes, q, w, light=None, px=700, crop=None, natural=False):
    """Orthographic ray-cast image looking along -w: smooth vertex-normal Lambert + a little specular (as
    sections/thigh_shell_views.py). New parts coloured (fixed teal, moving orange) unless natural; the rest their manifest colour."""
    import trimesh
    w = np.asarray(w, float); w /= np.linalg.norm(w)
    up = np.array([0.0, 0.0, 1.0]) if abs(w[2]) < 0.95 else np.array([0.0, 1.0, 0.0])
    right = np.cross(up, w); right /= np.linalg.norm(right); up = np.cross(w, right)
    light = (0.75 * w + 0.55 * up - 0.35 * right) if light is None else np.asarray(light, float)   # key light from the viewer, above-left
    light = light / np.linalg.norm(light)
    ms, cols = [], []
    for n, m in meshes.items():
        T = body.link_T(body.parts[n]["owning_link"], q)
        mm = m.copy(); mm.apply_transform(T); ms.append(mm)
        c = (np.array(body.parts[n].get("color") or [180, 180, 180, 255], float)[:3] / 255) if (natural or n not in NEW_COLOURS) \
            else np.array(NEW_COLOURS[n])
        cols.append(np.tile(c, (len(mm.faces), 1)))
    M = trimesh.util.concatenate(ms)
    C = np.vstack(cols)
    assert len(C) == len(M.faces), "face colours out of step with the concatenated mesh"
    V = M.vertices if crop is None else np.asarray(crop, float)
    S = V @ np.c_[right, up]; lo, hi = S.min(0) - 3, S.max(0) + 3
    s = max(hi - lo) / px
    gx, gy = np.arange(lo[0], hi[0], s), np.arange(lo[1], hi[1], s)
    X, Y = np.meshgrid(gx, gy)
    o = X.ravel()[:, None] * right + Y.ravel()[:, None] * up + w * (np.abs(M.vertices @ w).max() + 50.0)
    tri, ray, loc = M.ray.intersects_id(o, np.tile(-w, (len(o), 1)), multiple_hits=False, return_locations=True)
    img = np.ones((len(o), 3))
    bc = trimesh.triangles.points_to_barycentric(M.triangles[tri], loc)
    nv = M.vertex_normals[M.faces[tri]]
    nrm = np.einsum("ij,ijk->ik", bc, nv); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    fn = M.face_normals[tri] * np.where(M.face_normals[tri] @ w < 0, -1.0, 1.0)[:, None]
    nrm *= np.sign(np.einsum("ij,ij->i", nrm, fn))[:, None]
    bad = nrm @ w < 0.05
    nrm[bad] = fn[bad]
    h = light + w; h /= np.linalg.norm(h)
    sh = 0.3 + 0.7 * np.clip(nrm @ light, 0, 1)
    sp = 0.22 * np.clip(nrm @ h, 0, 1) ** 40
    img[ray] = np.clip(C[tri] * sh[:, None] + sp[:, None], 0, 1)
    return img.reshape(len(gy), len(gx), 3)[::-1], (gx[0], gx[-1], gy[0], gy[-1])


def render(option, which="look", natural=False):
    """Look sheets from the CAD: rows = poses, columns = views; whole body ('look') or hip close-up ('hip')."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    body = load_body(odir(option) / "body.json")
    meshes = _scene_meshes(body, 4000 if which == "hip" else 2500,
                           box=(np.array([-110, -80, 120]), np.array([110, 80, 330])) if which == "hip" else None)
    out = odir(option) / "renders"
    out.mkdir(exist_ok=True)
    poses = LOOK_POSES
    views = VIEWS if which == "hip" else VIEWS[:4]
    fig, axs = plt.subplots(len(poses), len(views), figsize=(4.6 * len(views), 5.0 * len(poses)), squeeze=False)
    for r, (lab, dq) in enumerate(poses):
        q = {**body.standing, **dq}
        crop = None
        if which == "hip":
            crop = np.array([[x, y, z] for x in (-95, 95) for y in (-60, 65) for z in (150, 290)], float)
        for c, (vl, w) in enumerate(views):
            img, ext = ray_image(body, meshes, q, w, crop=crop, natural=natural, px=520 if which == "hip" else 420)
            ax = axs[r, c]
            ax.imshow(img, extent=ext); ax.axis("off")
            ax.set_title(f"{lab} - {vl}", fontsize=9)
    fig.suptitle(f"{TITLES[option]}  ({'natural colours' if natural else 'fixed lower section teal, moving pieces orange'}; CAD, ray-cast)", fontsize=11)
    plt.tight_layout()
    f = out / f"{which}{'-natural' if natural else ''}.png"
    plt.savefig(f, dpi=80); plt.close(fig)
    print(f)


# ------------------------------------------------------------------------------------------------------------ package
POSED_VIEWS = (("Climb step (R hip -85 / -30 / 30, knee 95), static export", "climb-step",
                {"R_hip_pitch": -85.0, "R_hip_roll": -30.0, "R_hip_yaw": 30.0, "R_knee": 95.0}),
               ("Deep squat (both hips -85, knees 95), static export", "deep-squat",
                {"R_hip_pitch": -85.0, "R_knee": 95.0, "L_hip_pitch": -85.0, "L_knee": 95.0}),
               ("Turn in place (R hip yaw 40), static export", "yaw-40", {"R_hip_yaw": 40.0}))


def posed_scene(body, man, q, faces=6000):
    import trimesh
    sc = trimesh.Scene()
    for p in man["parts"]:
        if not p.get("mesh") or p.get("role") in SKIP_ROLES:
            continue
        m = body.mesh(p["name"]).copy()
        if len(m.faces) > faces and p["name"] not in NEW_COLOURS:
            m = m.simplify_quadric_decimation(face_count=faces)
        m.apply_transform(body.link_T(p["owning_link"], q))
        m.apply_scale(0.001)
        m.visual.face_colors = np.array(p.get("color") or [180, 180, 180, 255], np.uint8)
        sc.add_geometry(m, node_name=p["name"], geom_name=p["name"])
    return sc


def package(option):
    """Neutral full-body GLB (one named node per part, metres; motor-refit package.scene), posed static GLBs, STEP of the new
    parts (both moving pieces + the fixed lower section), parts.json (the option's body manifest: parts + joints)."""
    bd = _bd()
    sys.path.insert(0, str(ROOT / "robot/body/motor-refit"))
    from package import scene
    out = odir(option)
    man = json.loads((out / "body.json").read_text())
    scene(man).export(str(out / "assembly.glb"))
    body = load_body(out / "body.json")
    for label, slug, dq in POSED_VIEWS:
        posed_scene(body, man, {**body.standing, **dq}).export(str(out / f"posed-{slug}.glb"))
    shapes = [bd.import_step(str(out / "parts" / f"{n}.step")) for n in (MOVING["R"], MOVING["L"], FIXED)]
    bd.export_step(bd.Compound(children=shapes), str(out / "hip-section-parts.step"))
    print("packaged", out)


# ------------------------------------------------------------------------------------------------------------ look review
_COMMON_UNRESOLVED = [
    "pitch motors' front faces exposed below the hood at standing (z about 209-246): the thigh shell's top sweeps to 49 deg from "
    "the top over the library squats (-85 / knee 95), so no shell on the yaw link can reach lower at the front",
    "pelvis cradle inside the hood (about 560 mm3, every pose) and through the keel's back (about 970 mm3, standing); re-cut planned",
    "cell 09: the inboard end (RK 49) is 0.8 mm into its end face (about 37 mm3) and its top-back edge is outside the keel barrel "
    "(about 420 mm3): the barrel would need R0 54 (a belly bulge past the chest) to hold it",
    "yaw-to-pitch connector touches the core skirt's side wall at hip yaw beyond about 10 deg (today's centre shells above z 266 "
    "touch it beyond 30 deg): it reaches 19.5 mm from the yaw axis, the core side wall is 18-20 mm away",
    "knife edges (walls under one line) where the keel bore and the lower-edge plane meet the skin at a grazing angle; the floor "
    "needs support or a print split",
]
LOOK_REVIEW = {
    "nested": dict(
        one_line="The yaw-link hood can only cap the pitch motor: its front is about 10 mm tall because the thigh sweeps up to it in "
                 "the deep squat, so the motor fronts stay visible; back and keel read as one barrel at standing.",
        summary="Built as B-rep from 23 parameters. At standing the core continues straight down into a flat floor; under it each "
                "hood (yaw link) and the keel share one barrel about the pitch axes, flush at the keel seam. The hood's lower edge has "
                "to sit at 46-49 deg from the top at the front (the thigh shell's top swings up to 49 deg in the library squats) and "
                "-80 deg at the back, so from the front it is a 10 mm strip over black pitch motors; from the back the hoods and the "
                "keel read as one smooth brief-like shell down to z 224 with a U between the legs. The keel front is a narrow tongue "
                "to z 195 (cross step limits its width). Turning the hip (yaw 40) slides the hood 34 mm along the keel bore and opens "
                "a skin jog of up to 28 mm at the seam. Clearances to the leg are 1.2-4 mm over the 151 library poses.",
        grades={"covers the hip actuators (front / side / back)": 1, "one calm continuous shell at standing": 2,
                "no bulges, peaks, valleys": 2, "seams in motion (yaw jog, travel)": 1, "few simple parametric curves": 4,
                "printability as drawn": 2},
        unresolved=_COMMON_UNRESOLVED,
        limits="Self-review against the owner's rules (clean continuous shell, no bulges / peaks / valleys / steps, simple curves): "
               "this option does NOT reach it. Visible: the black pitch motors below a thin hood at the front; the waist reads as a "
               "belt (skirt band and the floor ledge, 10-15 mm under the core's front); the keel front is a narrow tongue; from the "
               "side the keel's front and back plates show as thin arcs beyond the hood; at yaw 40 the hood's inboard end steps up "
               "to 28 mm out of the keel. Form only: no mounts, screws or print split."),
    "nested-v": dict(
        one_line="Same yaw-link hood (motor fronts visible); below the cells the keel narrows to a V, which reads as a pointed "
                 "pouch from the back.",
        summary="Same hoods, floor and barrel as the nested collar; below z 209 the keel bore is a cone about each yaw axis widening "
                "1 mm per mm, so the keel's front tongue and back U narrow into a V toward the crotch. The hood's front is still a "
                "10 mm strip over the pitch motors (thigh squat sweep); from the back the V keel reads as a rounded pouch with a "
                "point. Turning the hip (yaw 40) gives the same 34 mm slide and skin jog at the seam above z 209.",
        grades={"covers the hip actuators (front / side / back)": 1, "one calm continuous shell at standing": 2,
                "no bulges, peaks, valleys": 1, "seams in motion (yaw jog, travel)": 1, "few simple parametric curves": 4,
                "printability as drawn": 2},
        unresolved=_COMMON_UNRESOLVED + ["below z 209 the cone opens a gap between the hood's inboard end (RK 49) and the keel "
                                         "(not seen at standing: the hood ends above z 224)"],
        limits="Self-review against the owner's rules: this option does NOT reach a clean continuous shell. Everything listed for "
               "the nested collar applies; in addition the V turns the keel's back into a pointed pouch (a peak at the crotch). "
               "Form only: no mounts, screws or print split."),
}


# ------------------------------------------------------------------------------------------------------------ checks
CHECK_PROCESS = ("printer=Bambu X2D", "material=Bambu ABS", "up=-z")   # body-shell material of the thigh shells; deck / rim on the bed


def checks(option):
    """robot/body/checks/run.py (geometry, walls, overhang, bed) on the new parts in this option's manifest, under memguard;
    then the summary rows -> ART/<option>/checks-summary.json."""
    label = f"hipsec-{option}"
    cmd = ["-B", "robot/body/checks/run.py", "--manifest", rel(odir(option) / "body.json"),
           "--parts", f"{MOVING['R']},{FIXED}", "--checks", "geometry,walls,overhang,bed", "--label", label]
    for kv in CHECK_PROCESS:
        cmd += ["--process", kv]
    full = ["python3", "infra/tools/memguard.py", "--limit-gb", "4", "--timeout-s", "1500", "--", ".venv/bin/python"] + cmd
    subprocess.run(full, cwd=ROOT, check=True)
    rep_path = ROOT / ".cache/work/cad-speed/checks" / label / "report.json"
    rep = json.loads(rep_path.read_text())
    c = rep["checks"]
    rows = {}
    for n, short in ((MOVING["R"], "moving piece"), (FIXED, "fixed lower section")):
        w, o, bd_, g = (c[k]["per_part"][n] for k in ("walls", "overhang", "bed", "geometry"))
        rows[f"{short}: wall median"] = (w["wall_median_mm"], "mm", f"p5 {w['wall_p5_mm']} mm, min {w['wall_min_mm']} mm at {w['thinnest_walls'][0]['location_mm'] if w['thinnest_walls'] else '-'}")
        rows[f"{short}: wall under 1 line (0.42 mm)"] = (w["wall_under_1_line_mm2"], "mm2", "knife edges where a cut meets the skin at a grazing angle")
        rows[f"{short}: downward area beyond 70 deg"] = (o["beyond_limit_mm2"], "mm2", f"printed {o['up']} ({o['up_source']}); widest bridge {o['longest_bridge_span_mm']} mm")
        rows[f"{short}: bed contact"] = (bd_["contact_mm2"], "mm2", f"{round(100 * bd_['contact_share_of_footprint'])} % of the footprint, centre of mass "
                                         f"{bd_['com_inside_contact_hull_mm']} mm inside the contact hull")
        rows[f"{short}: STEP solids / invalid"] = (f"{g['solids']} / {g['invalid_solids']}", "count", f"{g['total_faces']} faces")
        if g.get("mirror_volume_diff_pct") is not None:
            rows[f"{short}: L/R volume difference"] = (g["mirror_volume_diff_pct"], "%", "OCC volume of the mirrored STEP; the two "
                                                       "tessellated meshes have the same volume (11353.5 mm3): an OCC volume reading")
    out = dict(command=" ".join(full), report=rel(rep_path), rows=rows, complete=rep.get("complete"),
               observation="Printed as ABS shells on the X2D, deck / top rim on the bed (run override: the new parts have no print "
                           "setting yet). The moving piece prints without support; the fixed lower section in one piece needs a "
                           "support under its floor and has knife edges where the keel bore cuts the barrel at a grazing angle.",
               limits="Run override of the print setup (not stored); no slicer run; a print split of the fixed section is not designed yet.")
    (odir(option) / "checks-summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(rows, indent=1))


# ------------------------------------------------------------------------------------------------------------ record
CURVES = {   # every curve of the design and the parameters that define it (shown in the study and report.json)
    "barrel (moving drums and keel, one surface)": ("surface of revolution about the pitch axis line: R(x) = R0 - (R0 - R1)(|x| / X_T)^N, "
                                                    "lofted through circles", ("R0", "R1", "X_T", "N")),
    "moving piece deck (top)": ("plane z = Z_D", ("Z_D",)),
    "moving piece lower edge": ("one plane parallel to the pitch axis: normal THETA_N from the top, D_C from the axis "
                                "(edges at THETA_N +- acos(D_C / R(x)) on the barrel, a straight chord on the end)", ("THETA_N", "D_C")),
    "moving piece outboard end": ("plane x = X_E rounded into the barrel with radius R_E", ("X_E", "R_E")),
    "moving piece inboard end": ("cylinder about the yaw axis, radius RK", ("RK",)),
    "top seam": ("hole about the yaw axis, radius R_H, in the core floor (plane z = Z_F) and in the deck", ("R_H", "Z_F")),
    "core skirt": ("today's core section at Z_CUT (from the centre shell meshes, smoothed) continued straight down to the floor",
                   ("Z_CUT", "Z_F")),
    "keel bore": ("cylinder about each yaw axis, radius RB; below BORE_ZV a cone widening by BORE_M per mm", ("RB", "BORE_ZV", "BORE_M")),
    "keel front lower edge": ("z(x) = Z_BOT + (Z_S - Z_BOT)(1 - cos(pi |x| / X_S)) / 2, constant Z_S beyond X_S",
                              ("KF_Z_BOT", "KF_Z_S", "KF_X_S")),
    "keel back lower edge": ("same cosine curve", ("KB_Z_BOT", "KB_Z_S", "KB_X_S")),
    "walls": ("constant wall inward of every outer surface", ("WALL",)),
}


def m_(name, value, unit, condition=None):
    out = {"name": name, "value": value, "unit": unit}
    if condition:
        out["condition"] = condition
    return out


def _worst(rows, pred):
    rs = [r for r in rows if pred(r)]
    return min(rs, key=lambda r: (r["min_gap_mm"], -r["max_overlap_mm3"])) if rs else None


def record(option):
    """report.json + publication.json for the option's study (publish with results_hub.py publish)."""
    out = odir(option)
    p = OPTIONS[option]
    b = json.loads((out / "build.json").read_text())
    ms = json.loads((out / "measure.json").read_text())
    ck = json.loads((out / "checks-summary.json").read_text()) if (out / "checks-summary.json").exists() else None
    review = LOOK_REVIEW[option]
    params = [dict(name=k, value=v, unit=PARAM_DOC[k][1], meaning=PARAM_DOC[k][0]) for k, v in p.items()]
    curves = [dict(piece=k, curve=v[0], parameters={q: p[q] for q in v[1]}) for k, v in CURVES.items()]
    report = dict(option=option, title=TITLES[option], parameters=params, curves=curves, build=b, measure=ms, checks=ck,
                  look_review=review, base_manifest=json.loads((ART / "base-body.json").read_text()).get("hip_section_base"),
                  source="robot/body/hip-shell/hip_section/hip_section_cad.py")
    (out / "report.json").write_text(json.dumps(report, indent=1))
    sid = STUDY_IDS[option]
    R = ms["moving_R"]
    def row(rows, pred, label, cond=""):
        w = _worst(rows, pred)
        if not w or w["worst_pose"] is None:
            return m_(label, None, "mm", "not within %g mm in any library pose" % SEARCH)
        return m_(label, w["min_gap_mm"], "mm", f"min gap; overlap {w['max_overlap_mm3']} mm3 in {w['poses_in_contact']} poses; "
                  f"worst {w['worst_pose']}{cond}")
    moving_rows = [
        row(R, lambda r: r["part"] == FIXED, "Moving piece to the fixed lower section"),
        row(R, lambda r: "cradle" in r["group"], "Moving piece to the pelvis cradle"),
        row(R, lambda r: "cells" in r["group"], "Moving piece to cells 08 / 09"),
        row(R, lambda r: "chassis" in r["group"], "Moving piece to the spine chassis"),
        row(R, lambda r: "core shells" in r["group"], "Moving piece to today's centre shells (cut at Z_CUT)"),
        row(R, lambda r: r["group"] == "leg: thigh shell", "Moving piece to the thigh shell (same leg)"),
        row(R, lambda r: r["group"] == "leg: yellow connector", "Moving piece to the yellow pitch-to-roll connector"),
        row(R, lambda r: r["group"] == "leg: roll case / thigh frame", "Moving piece to the roll case / thigh frame"),
        row(R, lambda r: r["group"] == "leg: knee / shin", "Moving piece to knee / shin"),
        row(ms["moving_R_vs_L"], lambda r: True, "Moving piece to the other leg's piece", " (left standing or mirrored)"),
        row(ms["moving_R_same_link_standing"], lambda r: True, "Moving piece to its own link's parts (motor, connector), standing"),
    ]
    F_rows = [
        row(ms["fixed_vs_leg_R"], lambda r: r["group"].startswith("leg"), "Fixed section to the leg (right; the left mirrors)"),
        row(ms["fixed_vs_leg_R"], lambda r: r["part"] == "R_hip_yaw_to_pitch_combined",
            "Fixed section (skirt side wall) to the yaw-to-pitch connector"),
        row(ms["fixed_vs_static"], lambda r: "cells" in r["group"], "Fixed section to cells 08 / 09, standing"),
        row(ms["fixed_vs_static"], lambda r: "cradle" in r["group"], "Fixed section to the pelvis cradle, standing"),
        row(ms["fixed_vs_static"], lambda r: "chassis" in r["group"], "Fixed section to the spine chassis, standing"),
    ]
    se = ms["seams"]
    ex = ms["excess"]
    seam_rows = [
        m_("Top seam travel", 0.0, "mm", "deck turns under the floor about the yaw axis (flat on flat)"),
        m_("Top seam gap (floor over deck)", p["Z_F"] - p["Z_D"], "mm"),
        m_("Deck lap beyond the floor hole", se["top_seam_deck_lap_over_floor_hole_mm"], "mm", "smallest, rotation invariant"),
        m_("Keel seam slide at the library's largest yaw", se["keel_seam_slide_mm_at_max_yaw"], "mm", "arc along the bore"),
        m_("Keel seam radial gap", p["RB"] - p["RK"], "mm"),
        m_("Keel seam visible skin jog, worst", se["keel_seam_skin_jog_max_mm"], "mm",
           "barrel of the turned hood vs the keel at the seam, hip yaw %s deg; 0 at standing" %
           max(se["keel_seam_skin_jog_mm_by_yaw"], key=lambda k: se["keel_seam_skin_jog_mm_by_yaw"][k])),
        m_("Slit openings", 0.0, "mm", "no slits: the lower edge sits above the yellow connector's sweep"),
    ]
    mx = ex[MOVING["R"]]
    fx = ex[FIXED]
    excess_rows = [
        m_("Moving piece outside the waist outline (plan), standing", mx["standing"]["outside_waist_outline_standing_mm"], "mm",
           f"waist = today's core section at z {p['Z_CUT']:g}"),
        m_("Moving piece outside the waist outline, worst library pose", mx["worst"]["outside_waist_outline_mm"], "mm", mx["worst"]["pose"]),
        m_("Moving piece x max vs today's silhouette (85.6)", mx["vs_silhouette"]["x"], "mm", "standing; < 0 inside"),
        m_("Fixed section front / back vs chest 49.5 / back 59.8", f"{fx['vs_silhouette']['front']} / {fx['vs_silhouette']['back']}", "mm", "< 0 inside"),
        m_("Fixed section lowest point (keel tip)", fx["standing"]["z_min"], "mm (z)"),
    ]
    wall_rows = []
    if ck:
        wall_rows = [m_(k, v[0], v[1], v[2] if len(v) > 2 else None) for k, v in ck["rows"].items()]
    shared_assets = [ART / "base-body.json", ART / "sweep.npz"]
    renders = sorted((out / "renders").glob("*.png"))
    posed = [(lab, out / f"posed-{slug}.glb") for lab, slug, _ in POSED_VIEWS]
    data_files = [out / "report.json", out / "body.json", out / "hip-section-parts.step"] + \
        sorted((out / "parts").glob("*.step")) + sorted((out / "parts").glob("*.npz"))
    slug = lambda f: rel(f).replace("/", "-").replace(".", "-").replace("_", "-").lower()  # noqa: E731
    assets = ([{"id": "neutral", "title": "Complete body with the hip section (neutral)", "kind": "model", "path": rel(out / "assembly.glb")}]
              + [{"id": slug(f), "title": lab, "kind": "model", "path": rel(f)} for lab, f in posed]
              + [{"id": slug(f), "title": f.stem.replace("-", " "), "kind": "image", "path": rel(f)} for f in renders]
              + [{"id": slug(f), "title": f.name, "kind": "data", "path": rel(f)} for f in data_files + shared_assets])
    report_ref = {"label": "Native report (parameters, curves, clearances, seams, excess, checks, look review)", "path": rel(out / "report.json")}
    img = lambda names: [{"path": rel(out / "renders" / n), "caption": c} for n, c in names if (out / "renders" / n).exists()]  # noqa: E731
    evidence = [
        dict(id="parameters", title="Curves and parameters", kind="measurement",
             observation=f"{len(params)} parameters define every surface: one barrel about the pitch axis shared by the moving "
                         "pieces and the keel, three planes (deck, lower edge, end), two cylinders about the yaw axis (inboard end, "
                         "keel bore), the floor hole, two cosine keel edges and today's core section continued down.",
             measurements=[m_(q["name"], q["value"], q["unit"], q["meaning"]) for q in params],
             conditions={"curves": {c["piece"]: c["curve"] for c in curves}},
             limitations="Form only: no screws, bosses, ribs or print splits yet (owner: form first).", source_refs=[report_ref]),
        dict(id="moving-clearance", title="Moving piece clearances over the library", kind="analysis",
             observation=f"Exact mesh minimum gap and overlap of the right moving piece over the {ms['poses']} library poses (A-11); "
                         "the left mirrors.", measurements=moving_rows,
             conditions={"method": ms["method"], "solids": ms["solids"], "search_mm": SEARCH},
             limitations="Kinematic sweep, no loads or compliance; screening solids from the native STEP / closed meshes.",
             source_refs=[report_ref]),
        dict(id="fixed-clearance", title="Fixed lower section clearances", kind="analysis",
             observation="The keel and floor against the right leg over the library (the left mirrors) and against the static "
                         "parts at standing.", measurements=F_rows, conditions={"method": ms["method"]},
             limitations="The pelvis cradle is not changed here (a re-cut is planned separately); its overlaps are reported.",
             source_refs=[report_ref]),
        dict(id="seams", title="Seams: top seam, keel seam, slits", kind="analysis", observation=se["top_seam"] + "; " + se["keel_seam"] + ".",
             measurements=seam_rows, conditions={"jog_by_yaw_mm": se["keel_seam_skin_jog_mm_by_yaw"]},
             limitations="Skin jog measured on the keel's seam edge against the turned barrel surface.", source_refs=[report_ref]),
        dict(id="excess", title="Outward reach against today's silhouette", kind="measurement",
             observation="How far the new pieces reach beyond the waist outline and the body silhouette.", measurements=excess_rows,
             conditions={"silhouette": ex["silhouette_reference"], "thigh_shells_standing": ex["thigh_shells_standing"]},
             limitations="The waist outline is today's core section at the cut plane.", source_refs=[report_ref]),
        dict(id="look", title="Look self-review (renders from the CAD)", kind="analysis", observation=review["summary"],
             measurements=[m_(k, v, "grade 0-5", None) for k, v in review["grades"].items()],
             conditions={"rules": "owner: clean continuous shell, simple parametric curves, no bulges / peaks / valleys / steps"},
             limitations=review["limits"], source_refs=[report_ref],
             image_groups=[{"title": "Hip close-ups: standing, climb step, deep squat, yaw 40",
                            "images": img([("hip.png", "teal = fixed lower section, orange = moving pieces"),
                                           ("hip-natural.png", "shell colours")])},
                           {"title": "Whole body", "images": img([("look.png", "teal / orange"), ("look-natural.png", "shell colours")])}]),
    ]
    if wall_rows:
        evidence.append(dict(id="checks", title="Shared design checks on the new parts (geometry, walls, overhang, bed)",
                             kind="analysis", observation=ck["observation"], measurements=wall_rows,
                             conditions={"command": ck["command"], "report": ck["report"]}, limitations=ck["limits"],
                             source_refs=[report_ref]))
    unresolved = "; ".join(review["unresolved"])
    rec = {
        "id": sid, "study_id": sid, "title": TITLES[option],
        "source": ["robot/body/hip-shell/hip_section/hip_section_cad.py"],
        "dashboard": "design", "workspace": "Body", "robot_sections": ["Hip", "Waist / pelvis"],
        "observation": review["summary"],
        "measurements": "; ".join(f"{x['name']}: {x['value']} {x['unit']}" for x in moving_rows[:3] + seam_rows[5:6] + excess_rows[1:2]),
        "limitations": review["limits"] + " Unresolved: " + unresolved,
        "assets": assets, "clips": [],
        "design": {
            "id": sid, "title": TITLES[option],
            "summary": review["one_line"],
            "description": ("Owner's D-12 shell as B-rep (build123d / OCC): the core ends in a skirt and floor at z %g with a hole about "
                            "each hip yaw axis; one piece per leg on the yaw link (deck under the floor, barrel about the pitch axis "
                            "over the pitch motor, inboard end on a yaw cylinder in the keel bore); the keel between the legs on the "
                            "same barrel. %s" % (p["Z_F"], "Keel bore cylindrical." if p["BORE_M"] == 0 else
                                                  "Below z %g the keel bore is a cone, so the keel narrows to a V." % p["BORE_ZV"])),
            "visual_kind": "native_CAD_assembly",
            "maturity": "Form study: B-rep shells with clearance sweeps and renders; no mounts, no print test, look not accepted.",
            "image_path": rel(out / "renders" / "hip.png"),
            "cad": {
                "model_units": "m",
                "views": [{"label": "Complete body, hip section (neutral; sliders move the joints)", "model_path": rel(out / "assembly.glb")}]
                + [{"label": lab, "model_path": rel(f)} for lab, f in posed],
                "parts_path": rel(out / "body.json"),
                "step_path": rel(out / "hip-section-parts.step"),
                "report_path": rel(out / "report.json"),
                "show_shells": True,
                "motion_controls": ["R_hip_yaw", "R_hip_pitch", "R_hip_roll", "R_knee", "L_hip_yaw", "L_hip_pitch", "L_hip_roll", "L_knee"],
                "motion_note": "Slider ranges are inspection commands (the manifest's ranges), not qualified travel; the design basis is "
                               "the A-11 library of 151 whole-leg poses, combinations outside it are controller limits (D-15). "
                               "Parts: R_/L_hip_section_moving_shell (moving, yaw links), "
                               "pelvis_lower_shell (fixed lower section).",
                "scope": "The selected body (main's manifest, read-only) with today's centre shells cut at z %g and the three new "
                         "parts added; posed views are static exports." % p["Z_CUT"],
            },
            "source_refs": [report_ref, {"label": "Decisions register (hip shell)", "path": "robot/body/hip-shell/DECISIONS.md"}],
            "evidence": evidence,
        },
    }
    (out / "publication.json").write_text(json.dumps(rec, indent=1))
    print(out / "publication.json")


def cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("step")
    ap.add_argument("--option", default="nested", choices=("nested", "nested-v"))
    ap.add_argument("--which", default="hip")
    ap.add_argument("--natural", action="store_true")
    a = ap.parse_args()
    if a.step == "base":
        base()
    elif a.step == "sweep":
        sweep()
    elif a.step == "build":
        build(a.option)
    elif a.step == "checks":
        checks(a.option)
    elif a.step == "record":
        record(a.option)
    elif a.step == "package":
        package(a.option)
    elif a.step == "measure":
        measure(a.option)
    elif a.step == "render":
        render(a.option, a.which, a.natural)
    else:
        raise SystemExit(f"unknown step {a.step}")


if __name__ == "__main__":
    cli()
