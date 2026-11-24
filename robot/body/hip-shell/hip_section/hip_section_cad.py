"""Hip-section shell CAD, round 3 (Idle T-5hh75w): the owner's hugging, slotted hip shell with a calm analytic core, as B-rep.

Every surface comes from a few named closed-form curves (hipsec_form.py), interpolated as B-spline surfaces through exact
samples of those curves (no mesh fit, no implicit field):
  center_front_shell / _back_shell  on the torso: one lofted surface from the crotch between the legs, through a flat
                                    underside over the hips (rolled edges), up the torso (superellipse sections whose sizes
                                    are smooth cubic functions of z) to the rolled top; cut by a cylindrical socket about each
                                    hip yaw axis (the hip shell turns inside it at a constant gap), with today's neck,
                                    shoulder, vent and mount openings; split at y 5.7 like today
  R_ / L_hip_section_moving_shell   on R_ / L_yaw_link: a superellipse tube about the hip pitch axis hugging the pitch motor,
                                    widening outboard round the yellow connector's plate and the yaw-to-pitch connector, its
                                    top just under the core's underside, its inboard end closed by a wall on a cylinder about
                                    the yaw axis, one arc slot about the pitch axis where the yellow connector's arms sweep

Frame: +X right, -Y front, +Z up, mm (manifest frame). Right side built, the left is the mirror (x -> -x).

  .venv/bin/python -B robot/body/hip-shell/hip_section/hip_section_cad.py base       # body manifest (main's, read-only)
  .venv/bin/python -B robot/body/hip-shell/hip_section/hip_section_cad.py sweep      # leg occupancy over the library
  .venv/bin/python -B robot/body/hip-shell/hip_section/hip_section_cad.py openings   # today's core openings -> openings.json
  .venv/bin/python -B robot/body/hip-shell/hip_section/hip_section_cad.py build      # B-rep parts, slots, body.json
  .venv/bin/python -B robot/body/hip-shell/hip_section/hip_section_cad.py measure | smooth | render | package | checks | record
Run the heavy steps under infra/tools/memguard.py.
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
OUT = ART / "hugging"
sys.path.insert(0, str(ROOT / "robot/body"))
sys.path.insert(0, str(HERE))
import hipsec_form as HF  # noqa: E402

SELECTED_MANIFEST = "artifacts/robot/body/arm/shoulder-clevis/shells/assembly-parts-shoulder-u-shells.json"
STUDY_ID = "hip-section-hugging-slotted-shell"
TITLE = "Hip section: hugging yaw-link hip shells with connector slots in one continuous core form"


def main_checkout() -> Path:
    out = subprocess.run(["git", "rev-parse", "--git-common-dir"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return (ROOT / out).resolve().parent


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rel(p):
    p = Path(p)
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


# ------------------------------------------------------------------------------------------------------------ base body
def base():
    """The selected body as main has it, read-only: main's manifest, files named by their absolute path in main's checkout."""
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
    (ART / "base-body.json").write_text(json.dumps(man, indent=1))
    print(ART / "base-body.json", "parts", len(man["parts"]), "files from main", n_abs)


def load_body(path=None):
    from checks import core
    return core.load_body(Path(path or ART / "base-body.json"))


# ------------------------------------------------------------------------------------------------------------ sweep
PITCH_O = np.array([0.0, 2.0, 219.0])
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
    """Leg occupancy about the pitch axis over the library poses (A-11, 151) in the yaw-link frame (what the moving shell sees:
    pitch, roll, knee): every sampled surface point of the right leg's parts below the yaw link, binned on x (1 mm) x theta
    (2 deg) x r (1 mm) -> ART/sweep.npz (yaw__<group>)."""
    from checks import core
    body = load_body()
    poses = core.pose_set(body, "library")
    names = [n for n, p in body.parts.items() if p["owning_link"] in LEG_LINKS and p.get("role") not in SKIP_ROLES]
    groups = sorted({group_of(n) for n in names})
    xs, ths, rs = np.arange(-20.0, 121.0, 1.0), np.arange(-180.0, 180.1, 2.0), np.arange(0.0, 91.0, 1.0)
    nx, nt, nr = len(xs) - 1, len(ths) - 1, len(rs) - 1
    occ = {g: np.zeros((nx, nt, nr), bool) for g in groups}
    pts = {n: sample_part(body, n) for n in names}
    t0 = time.time()
    for i, (label, fam, q) in enumerate(poses):
        iTy = np.linalg.inv(body.link_T("R_yaw_link", q))
        for n, P in pts.items():
            M = iTy @ body.link_T(body.parts[n]["owning_link"], q)
            x, r, th = pitch_polar(P @ M[:3, :3].T + M[:3, 3])
            ix = np.searchsorted(xs, x) - 1
            it = np.clip(np.searchsorted(ths, th) - 1, 0, nt - 1)
            ir = np.searchsorted(rs, r) - 1
            ok = (ix >= 0) & (ix < nx) & (ir >= 0) & (ir < nr)
            occ[group_of(n)][ix[ok], it[ok], ir[ok]] = True
    np.savez_compressed(ART / "sweep.npz", xs=xs, ths=ths, rs=rs, groups=np.array(groups), **{f"yaw__{g}": occ[g] for g in groups})
    print("sweep", len(poses), "poses", len(names), "leg parts", f"{time.time() - t0:.0f}s")


# ------------------------------------------------------------------------------------------------------------ openings
CORE_OLD = ("center_front_shell", "center_back_shell")


def openings():
    """Today's centre-shell openings, found by casting rays from the body's middle planes outward through today's shells
    (0.5 mm grid): where the origin is inside the shells (the rays along the two other axes hit both ways) and the ray
    outward meets nothing, the wall has an opening. Each opening -> an ellipse (moments) or a stadium (aspect > 3) on the
    plane, cut outward from the middle plane -> ART/openings.json. Mount holes: screws on the torso that pass through
    today's shells (shank within 0.3 mm of the shell) -> centre, axis, clearance diameter."""
    import trimesh
    from scipy import ndimage
    from checks import bodylib as BL
    body = load_body()
    M = trimesh.util.concatenate([body.mesh(n) for n in CORE_OLD])
    h = 0.5
    mids = {0: 0.0, 1: 5.7, 2: 300.0}     # ray origins: x +-30, y -20 / +25 (clear of the openings across), z 300
    ranges = {0: (-95, 95), 1: (-62, 72), 2: (228, 396)}
    out = []
    for ax in (0, 1, 2):
        for sgn in (1.0, -1.0):
            if ax == 2 and sgn < 0:
                continue
            i, j = [k for k in range(3) if k != ax]
            U, V = np.meshgrid(np.arange(*ranges[i], h), np.arange(*ranges[j], h), indexing="ij")
            O = np.zeros((U.size, 3))
            mid = mids[ax] if ax == 2 else (sgn * 30.0 if ax == 0 else (-20.0 if sgn < 0 else 25.0))
            O[:, i], O[:, j], O[:, ax] = U.ravel(), V.ravel(), mid
            def hits(d):
                D = np.tile(d, (len(O), 1))
                return M.ray.intersects_any(O, D)
            e = np.eye(3)
            # inside today's shells: the rays across hit both ways (today's shells are open at the bottom: no ray down)
            tests = [e[k] * sg for k in (i, j) for sg in (1, -1) if k != 2]
            inside = np.logical_and.reduce([hits(d) for d in tests])
            open_ = inside & ~hits(sgn * e[ax])
            open_ = ndimage.binary_closing(open_.reshape(U.shape), iterations=2)   # bridge the front / back seam hairline
            lab, n = ndimage.label(open_)
            for k in range(1, n + 1):
                m = lab == k
                uu, vv = U[m], V[m]
                if m.sum() * h * h < 4.0 or min(np.ptp(uu), np.ptp(vv)) < 1.0:
                    continue
                cu, cv = uu.mean(), vv.mean()
                C = np.cov(np.c_[uu - cu, vv - cv].T)
                w, E = np.linalg.eigh(C)
                ext = [float(np.ptp(np.c_[uu - cu, vv - cv] @ E[:, q]) + h) for q in (0, 1)]
                kind = "stadium" if ext[1] / max(ext[0], 1e-6) > 3 else "ellipse"
                semi = [float(2 * np.sqrt(max(w[q], 1e-9))) for q in (0, 1)] if kind == "ellipse" else [x / 2 for x in ext]
                out.append(dict(axis=ax, sign=sgn, plane_axes=[i, j], mid=mid, centre=[round(float(cu), 2), round(float(cv), 2)],
                                kind=kind, semi_axes=[round(x, 2) for x in semi], major_dir=[round(float(c), 4) for c in E[:, 1]],
                                area_mm2=round(float(m.sum() * h * h), 1)))
    mounts = []
    for n, q in body.parts.items():
        if q["owning_link"] != "torso" or not BL.is_fastener(n, q) or not q.get("mesh") or "nut" in n or "washer" in n:
            continue
        b = np.array(q["bounds_mm"], float)
        if not any(np.all(b[0] < np.array(body.parts[c]["bounds_mm"])[1]) and np.all(b[1] > np.array(body.parts[c]["bounds_mm"])[0])
                   for c in CORE_OLD):
            continue
        V = body.mesh(n).vertices
        d = np.abs(trimesh.proximity.signed_distance(M, V[:: max(1, len(V) // 400)]))
        if d.min() > 0.3:
            continue
        ext = b[1] - b[0]
        ax = int(np.argmax(ext))
        mounts.append(dict(part=n, centre=np.round((b[0] + b[1]) / 2, 2).tolist(), axis=ax,
                           clearance_hole_mm=3.4 if float(np.sort(ext)[1]) > 4.5 else 2.4, length_mm=round(float(ext[ax]), 1)))
    res = dict(openings=out, mounts=mounts, source=[str(body.parts[c]["mesh"]) for c in CORE_OLD], grid_mm=h)
    (ART / "openings.json").write_text(json.dumps(res, indent=1))
    for o in out:
        print("axis", o["axis"], o["sign"], o["kind"], o["centre"], o["semi_axes"], o["area_mm2"])
    for m in mounts:
        print("mount", m)


# ------------------------------------------------------------------------------------------------------------ B-rep
def _bd():
    import build123d as bd
    return bd


cut = lambda a, *tools: HF._bool("cut", a, tools)  # noqa: E731
largest = HF.largest


def opening_tool(o, length=200.0):
    """Cutting solid of one opening: its ellipse or stadium on the middle plane, extruded outward (sign) through that wall."""
    bd = _bd()
    ax, (i, j) = o["axis"], o["plane_axes"]
    ez = np.zeros(3)
    ez[ax] = o["sign"]
    ey = np.zeros(3)
    ey[i], ey[j] = o["major_dir"]
    ey /= np.linalg.norm(ey)
    ex = np.cross(ey, ez)
    c = np.zeros(3)
    c[i], c[j], c[ax] = o["centre"][0], o["centre"][1], o["mid"]
    a, b = o["semi_axes"]                                   # along ex (minor), along ey (major)
    if o["kind"] == "ellipse":
        if a >= b:
            e = bd.Edge.make_ellipse(a, b, bd.Plane(tuple(c), x_dir=tuple(ex), z_dir=tuple(ez)))
        else:
            e = bd.Edge.make_ellipse(b, a, bd.Plane(tuple(c), x_dir=tuple(ey), z_dir=tuple(ez)))
        f = bd.Face(bd.Wire([e]))
    else:
        r, hl = a, max(b - a, 0.01)
        P = lambda u, v: bd.Vector(*(c + u * ex + v * ey))  # noqa: E731
        f = bd.Face(bd.Wire([bd.Edge.make_line(P(r, -hl), P(r, hl)), bd.Edge.make_three_point_arc(P(r, hl), P(0, hl + r), P(-r, hl)),
                             bd.Edge.make_line(P(-r, hl), P(-r, -hl)), bd.Edge.make_three_point_arc(P(-r, -hl), P(0, -hl - r), P(r, -hl))]))
    return bd.Solid.extrude(f, bd.Vector(*(ez * length)))


def mount_tool(m, length=16.0):
    bd = _bd()
    ez = np.zeros(3)
    ez[m["axis"]] = 1.0
    c = np.array(m["centre"], float)
    xd = np.array([0, 0, 1.0]) if m["axis"] != 2 else np.array([1.0, 0, 0])
    return bd.Solid.make_cylinder(m["clearance_hole_mm"] / 2, length, bd.Plane(tuple(c - ez * length / 2), x_dir=tuple(xd), z_dir=tuple(ez)))


def tess(shape, tol=0.02, ang=0.15):
    """Closed triangle mesh of a shape (for the checks and measurements)."""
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


# ------------------------------------------------------------------------------------------------------------ slots
SLOT_C = 1.2        # running clearance of the slot edges to the connector over the library (mm)


def slot_hits(p):
    """Where the right leg's parts below the yaw link (yaw-link frame, library sweep; the thigh shell excluded: it meets the
    hip shell shell to shell) enter the hip tube's wall band [r_in - SLOT_C, r_out + SLOT_C] about the pitch axis ->
    hit (x, theta) mask and the grids."""
    d = np.load(ART / "sweep.npz")
    xs, ths, rs = d["xs"], d["ths"], d["rs"]
    xc, tc, rc = (xs[:-1] + xs[1:]) / 2, (ths[:-1] + ths[1:]) / 2, (rs[:-1] + rs[1:]) / 2
    occ = np.zeros((len(xc), len(tc), len(rc)), bool)
    for g in d["groups"]:
        if g != "thigh shell":
            occ |= d[f"yaw__{g}"]
    X, T = np.meshgrid(xc, tc, indexing="ij")
    ro, ri = HF.tube_r(X, T, p), HF.tube_r(X, T, p, off=p["WALL"])
    yy = PITCH_O[1] - ro * np.sin(np.radians(T))
    ok = (ro > 0) & (np.hypot(X - HF.YAW[0], yy - HF.YAW[1]) <= p["R_E"])
    band = (rc[None, None, :] >= (ri - SLOT_C)[..., None]) & (rc[None, None, :] <= (ro + SLOT_C)[..., None])
    hit = (occ & band).any(2) & ok
    # the yaw-to-pitch connector's ears stand next to the yellow arms' sweep (within about 1 mm, where no wall fits): where
    # the connector reaches past the shell's inner skin minus 0.5 mm, the slot takes it in (it shows in the slot instead of
    # poking through the wall)
    body = load_body()
    Q = sample_part(body, "R_hip_yaw_to_pitch_combined", 0.5)
    qx, qr, qt = pitch_polar(Q)
    i = np.clip(np.searchsorted(xs, qx) - 1, 0, len(xc) - 1)
    j = np.clip(np.searchsorted(ths, qt) - 1, 0, len(tc) - 1)
    in_hole = (np.hypot(Q[:, 0] - HF.YAW[0], Q[:, 1] - HF.YAW[1]) <= p["R_H"]) & (Q[:, 2] > PITCH_O[2] + p["B_TU"] - p["WALL"] - 2.5)
    out = (qr > ri[i, j] - 0.5) & (qr < ro[i, j] + 1.0) & ok[i, j] & ~in_hole
    ears = np.zeros_like(hit)
    ears[i[out], j[out]] = True
    return hit | ears, dict(xc=xc, tc=tc, ro=ro, ri=ri, ok=ok, xs=xs, ths=ths, ear_bins=int(ears.sum()))


SLOT_RC = 4.0       # corner round of the slot (mm on the shell)


def slot_regions(p):
    """One arc slot about the pitch axis covering every hit (x, theta) bin plus SLOT_C: x0..x1, theta th0..th1 through the
    bottom (theta from the top, + front; th1 > 180), radially r0..r1, corners rounded SLOT_RC (padded so the rounds stay
    clear of the hits)."""
    hit, g = slot_hits(p)
    ix, it = np.nonzero(hit)
    if not len(ix):
        return [], g
    t360 = np.mod(g["tc"][it], 360.0)
    xa, xb = g["xs"][ix.min()], g["xs"][ix.max() + 1]
    ro, ri = g["ro"][hit], g["ri"][hit]
    r_mid = float(np.median(ro))
    pad = SLOT_RC * (1 - np.sqrt(0.5))                  # the corner round cuts at most this far into the hit box's corner
    dth = np.degrees((SLOT_C + pad) / r_mid)
    s = dict(x0=round(float(xa - SLOT_C - pad), 2), x1=round(float(xb + SLOT_C + pad), 2),
             th0=round(float(t360.min()) - 1.0 - dth, 1), th1=round(float(t360.max()) + 1.0 + dth, 1),
             r0=round(float(ri.min()) - 3.0, 1), r1=round(float(g["ro"][ix.min():ix.max() + 1].max()) + 3.0, 1), corner_radius=SLOT_RC,
             corner_angle_deg=round(float(np.degrees(SLOT_RC / r_mid)), 2), bins=int(hit.sum()), ear_bins=g["ear_bins"])
    return [s], g


def slot_tool(s):
    """Arc slot about the pitch axis: x0..x1, theta th0..th1 (deg from the top, + front), radially r0..r1, its four corners
    rounded (radial cylinders of radius corner_radius)."""
    bd = _bd()
    rc = s["corner_radius"]
    axis = bd.Axis((0, PITCH_O[1], PITCH_O[2]), (1, 0, 0))

    def wedge(x0, x1, t0, t1):
        prof = bd.Face(bd.Wire.make_polygon([bd.Vector(x0, 0, s["r0"]), bd.Vector(x1, 0, s["r0"]),
                                             bd.Vector(x1, 0, s["r1"]), bd.Vector(x0, 0, s["r1"])], close=True))
        prof = prof.translate((0, PITCH_O[1], PITCH_O[2]))
        # rotating by +theta about +x moves the top toward -y (the front): theta + front, as everywhere here (round 2's tool
        # rotated the other way, which mirrored its slots front / back)
        return bd.Solid.revolve(prof.rotate(axis, t0), t1 - t0, axis)
    # the corner angle is the corner radius at the shell's outer skin there (the tool is radial)
    ang = {(xc, k): float(np.degrees(rc / max(float(HF.tube_r(xc, s["th0"] if k == 0 else s["th1"])), 5.0)))
           for xc in (s["x0"] + rc, s["x1"] - rc) for k in (0, 1)}
    a0, a1 = max(v for (x_, k), v in ang.items() if k == 0), max(v for (x_, k), v in ang.items() if k == 1)
    parts = [wedge(s["x0"] + rc, s["x1"] - rc, s["th0"], s["th1"]), wedge(s["x0"], s["x1"], s["th0"] + a0, s["th1"] - a1)]
    for xc in (s["x0"] + rc, s["x1"] - rc):
        for k, t in ((0, s["th0"] + a0), (1, s["th1"] - a1)):
            tr = np.radians(t)
            dvec = np.array([0.0, -np.sin(tr), np.cos(tr)])
            c = np.array([xc, PITCH_O[1], PITCH_O[2]]) + dvec * s["r0"]
            parts.append(bd.Solid.make_cylinder(rc, s["r1"] - s["r0"], bd.Plane(tuple(c), x_dir=(1, 0, 0), z_dir=tuple(dvec))))
    return parts                                     # cut one after the other (a fused tool cut badly)


# ------------------------------------------------------------------------------------------------------------ build
MOVING = {"R": "R_hip_section_moving_shell", "L": "L_hip_section_moving_shell"}
COL_CORE, COL_MOVING = [231, 222, 201, 255], [214, 206, 186, 255]


def build():
    """Core shell (sockets, windows, underside holes, today's openings and mount holes, split front / back at Y0) and the
    hip shells (tube, end wall, top hole, slot; left = mirror); STEP + mesh per part; the body manifest with today's centre
    shells replaced and the two hip shells added -> OUT/body.json, OUT/build.json."""
    bd = _bd()
    p = HF.P
    t0 = time.time()
    (OUT / "parts").mkdir(parents=True, exist_ok=True)
    for f in (OUT / "parts").glob("*"):
        f.unlink()
    op = json.loads((ART / "openings.json").read_text())
    slots, _ = slot_regions(p)
    mov, end_round = HF.hip_body(p, [t for s in slots for t in slot_tool(s)])
    movL = bd.mirror(mov, bd.Plane.YZ)
    core = HF.core_body(p)
    tools = [opening_tool(o) for o in op["openings"]] + [mount_tool(m) for m in op["mounts"]]
    for tl in tools:                                     # one at a time: one boolean with all tools failed (round 2)
        core = largest(cut(core, tl))
    print("core openings", core.is_valid, f"{time.time() - t0:.0f}s", flush=True)
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Splitter
    from OCP.TopTools import TopTools_ListOfShape
    sp = BRepAlgoAPI_Splitter()                          # front / back at y Y0 (today's split plane)
    la, lt = TopTools_ListOfShape(), TopTools_ListOfShape()
    la.Append(core.wrapped)
    lt.Append(bd.Face.make_rect(400, 400, bd.Plane((0, p["Y0"], 250), x_dir=(1, 0, 0), z_dir=(0, 1, 0))).wrapped)
    sp.SetArguments(la)
    sp.SetTools(lt)
    sp.Build()
    halves = bd.Compound(sp.Shape()).solids()
    front = max([h for h in halves if h.center().Y < p["Y0"]], key=lambda h: h.volume)
    back = max([h for h in halves if h.center().Y > p["Y0"]], key=lambda h: h.volume)
    shapes = {MOVING["R"]: (mov, "R_yaw_link", COL_MOVING), MOVING["L"]: (movL, "L_yaw_link", COL_MOVING),
              "center_front_shell": (front, "torso", COL_CORE), "center_back_shell": (back, "torso", COL_CORE)}
    man = json.loads((ART / "base-body.json").read_text())
    info = {}
    for n, (s, link, col) in shapes.items():
        st = OUT / "parts" / f"{n}.step"
        bd.export_step(s, str(st))
        bd.export_brep(s, str(OUT / "parts" / f"{n}.brep"))
        m = tess(s)
        mp = OUT / "parts" / f"{n}.npz"
        save_npz(mp, m)
        info[n] = dict(valid=bool(s.is_valid), solids=len(s.solids()), faces=len(s.faces()), mesh_volume_mm3=round(float(m.volume), 1),
                       mesh_watertight=bool(m.is_watertight), mesh_faces=len(m.faces))
        entry = next((q for q in man["parts"] if q["name"] == n), None)
        if entry is None:
            entry = dict(name=n, owning_link=link, role="body_shell", display_group="ape_body_shell", display_groups=["ape_body_shell"])
            man["parts"].append(entry)
        entry.update(native_step=rel(st), native_step_sha256=sha256(st), mesh=rel(mp), mesh_sha256=sha256(mp), mesh_units="mm",
                     bounds_mm=np.round(m.bounds, 3).tolist(), volume_mm3=round(float(m.volume), 1), color=col,
                     hip_section="round 3 (hip_section_cad.py, hipsec_form.py)")
    man["hip_section"] = dict(design="round 3 analytic", params=p, torso=HF.TORSO, slots=slots, end_wall_round=end_round,
                              built=time.strftime("%Y-%m-%d %H:%M"), base=man.pop("hip_section_base", None))
    (OUT / "body.json").write_text(json.dumps(man, indent=1))
    (OUT / "build.json").write_text(json.dumps(dict(params=p, torso=HF.TORSO, slots=slots, end_wall_round=end_round, parts=info,
                                                    seconds=round(time.time() - t0, 1)), indent=1))
    print(json.dumps(info, indent=1), json.dumps(slots, indent=1), f"{time.time() - t0:.0f}s")


# ------------------------------------------------------------------------------------------------------------ measure
SEARCH = 8.0
CORE = ("center_front_shell", "center_back_shell")
NEW = {MOVING["R"], MOVING["L"], *CORE}


def _mfT(M, T):
    return M.transform(np.asarray(T, float)[:3, :4])


def _bb(M):
    b = M.bounding_box()
    return np.array(b[:3]), np.array(b[3:])


def _solids(body, names):
    import manifold3d as mf
    from checks import core
    out, how = {}, {}
    for n in names:
        s, h = core.screen_solid(body, n, NEW)
        out[n] = mf.Manifold(mf.Mesh(vert_properties=np.asarray(s.vertices, np.float32), tri_verts=np.asarray(s.faces, np.uint32)))
        how[n] = h
    return out, how


def group(body, n):
    q = body.parts[n]
    L = q["owning_link"]
    if n in CORE:
        return "core shell"
    if n in MOVING.values():
        return "moving hip shell"
    if L == "torso":
        return ("cells" if "Cell" in n or "Fin" in n or "insulator" in n else "cradle" if "stage2" in n else "chassis" if "stage1" in n
                else "front carrier" if "stage3" in n else "yaw servo" if "yaw_servo" in n else "electronics" if "Power" in n or "board" in n.lower()
                else "other torso")
    if any(k in L for k in ("shoulder", "arm", "elbow", "wrist", "hand", "finger", "neck", "head")):
        return "arm / neck / head"
    if L.endswith("yaw_link"):
        return "same link (yaw)" if L.startswith("R_") else "left yaw link"
    if L.startswith("R_"):
        return "leg: " + group_of(n)
    if L.startswith("L_") and any(k in L for k in ("pitch_link", "roll_link", "shin", "ankle", "foot")):
        return "left leg"
    return "arm / neck / head"


def pair_rows(body, sol, A, others, poses):
    rows = {}
    for lab, fam, q in poses:
        WA = _mfT(sol[A], body.link_T(body.parts[A]["owning_link"], q))
        loA, hiA = _bb(WA)
        for n in others:
            WB = _mfT(sol[n], body.link_T(body.parts[n]["owning_link"], q))
            loB, hiB = _bb(WB)
            if np.any(loA > hiB + SEARCH) or np.any(hiA < loB - SEARCH):
                continue
            g = WA.min_gap(WB, SEARCH)
            ov = (WA ^ WB).volume() if g <= 0.0 else 0.0
            r = rows.setdefault(n, dict(part=n, group=group(body, n), min_gap_mm=SEARCH, worst_pose=None, max_overlap_mm3=0.0,
                                        overlap_pose=None, poses_in_contact=0))
            if g < r["min_gap_mm"]:
                r["min_gap_mm"], r["worst_pose"] = round(float(g), 3), lab
            if ov > r["max_overlap_mm3"]:
                r["max_overlap_mm3"], r["overlap_pose"] = round(float(ov), 2), lab
            r["poses_in_contact"] += int(g <= 0.0)
    return sorted(rows.values(), key=lambda r: (r["min_gap_mm"], -r["max_overlap_mm3"]))


def mirrored(body, poses):
    out = []
    for lab, fam, q in poses:
        qq = dict(q)
        for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee"):
            if f"R_{j}" in q:
                qq[f"L_{j}"] = q[f"R_{j}"] - (body.standing.get(f"R_{j}", 0.0) - body.standing.get(f"L_{j}", 0.0))
        out.append((lab + " / left mirrored", fam, qq))
    return out


def legs_in(body, poses):
    """Library poses that bring the right leg in (adduction: hip roll > 0, or toes in: hip yaw != 0), left standing and
    mirrored."""
    sel = [(l, f, q) for l, f, q in poses if q.get("R_hip_roll", 0) > 0.5 or abs(q.get("R_hip_yaw", 0)) > 0.5]
    return sel + mirrored(body, sel)


def first_contact(body, sol, poses):
    """Per pose: the closest pair between the right leg's outside (its hip shell and the parts below the yaw link) and the
    core shells, the left hip shell and the left leg, with its gap -> rows and counts by pair category."""
    # what can meet from outside: the right hip shell and the right leg below the yaw link against the core shells, the
    # left hip shell and the left leg (the yaw-link internals sit inside the shells and only meet the torso internals)
    R = [n for n in sol if n == MOVING["R"] or body.parts[n]["owning_link"] in LEG_LINKS]
    O = [n for n in sol if n in CORE or n == MOVING["L"] or body.parts[n]["owning_link"] in tuple(L.replace("R_", "L_") for L in LEG_LINKS)]
    # pairs already touching at standing (mating parts such as the yaw horn on the yaw servo, and the cradle the hip shell
    # stands in until its re-cut) are left out: they say nothing about which part meets first when the legs come in
    qs = dict(body.standing)
    W0 = {n: _mfT(sol[n], body.link_T(body.parts[n]["owning_link"], qs)) for n in sol}
    B0 = {n: _bb(W0[n]) for n in W0}
    touching = {(a, b) for a in R for b in O if not (np.any(B0[a][0] > B0[b][1] + 0.1) or np.any(B0[a][1] < B0[b][0] - 0.1))
                and W0[a].min_gap(W0[b], 0.1) <= 0.0}
    rows = []
    for lab, fam, q in poses:
        W = {n: _mfT(sol[n], body.link_T(body.parts[n]["owning_link"], q)) for n in sol}
        B = {n: _bb(W[n]) for n in W}
        best = (SEARCH * 4, None, None)
        for a in R:
            for b in O:
                if (a, b) in touching:
                    continue
                if np.any(B[a][0] > B[b][1] + best[0]) or np.any(B[a][1] < B[b][0] - best[0]):
                    continue
                g = W[a].min_gap(W[b], best[0])
                if g < best[0]:
                    best = (g, a, b)
        cat = None
        if best[1]:
            ga, gb = group(body, best[1]), group(body, best[2])
            shell = lambda g: g in ("core shell", "moving hip shell") or "thigh shell" in g  # noqa: E731
            cat = "shell to shell" if shell(ga) and shell(gb) else "shell to part" if shell(ga) or shell(gb) else "part to part"
        rows.append(dict(pose=lab, gap_mm=round(float(best[0]), 2), right=best[1], other=best[2], category=cat))
    return dict(rows=rows, left_out_touching_at_standing=sorted(f"{a} / {b}" for a, b in touching))


def seam_jog(body, p, poses):
    """Seams of the hip shell: points of its outer skin along the top (within 1.5 mm of the top under the core's underside)
    and the inboard end wall (within 1 mm of the end wall cylinder), turned by each library hip yaw; per yaw the distance
    from those points to the core's skin (min / median / max): the gap at the seam. Both seams are surfaces of revolution
    about the yaw axis (the underside plane, the socket cylinder), so the gap does not change with yaw by construction; the
    numbers check it."""
    import trimesh
    V = body.mesh(MOVING["R"]).vertices
    rho = np.hypot(V[:, 0] - HF.YAW[0], V[:, 1] - HF.YAW[1])
    top = V[V[:, 2] > p["Z_U"] - p["G"] - 1.5]
    endw = V[(rho > p["R_E"] - 1.0) & (np.abs(V[:, 1] - HF.YAW[1]) < 30)]
    core = trimesh.util.concatenate([body.mesh(n) for n in CORE])
    pq = trimesh.proximity.ProximityQuery(core)
    yaws = sorted({0.0} | {round(q.get("R_hip_yaw", 0.0), 1) for _, _, q in poses})
    out = {}
    for y in yaws:
        t = np.radians(y)
        row = {}
        for nm, S in (("top", top), ("end_wall", endw)):
            d = S[:, :2] - HF.YAW
            P = S.copy()
            P[:, 0] = HF.YAW[0] + np.cos(t) * d[:, 0] - np.sin(t) * d[:, 1]
            P[:, 1] = HF.YAW[1] + np.sin(t) * d[:, 0] + np.cos(t) * d[:, 1]
            _, dist, _ = pq.on_surface(P[:: max(1, len(P) // 1500)])
            row[nm] = dict(min=round(float(dist.min()), 2), p50=round(float(np.median(dist)), 2), max=round(float(dist.max()), 2))
        out[str(y)] = row
    return dict(points_top=int(len(top)), points_end_wall=int(len(endw)), gap_by_yaw=out, seam_gap_mm=p["G"],
                note="distance from the hip shell's seam points to the core skin, by hip yaw; top = under the underside, "
                     "end_wall = inboard end in the crotch socket (it also faces the socket window, where the cells are)")


def coverage(body, poses, n_pts=6000, case="R_hip_pitch_ST3025_case"):
    """Visible share of a part's outer surface (default the hip pitch case; also cells 08 / 09): area-weighted surface
    samples, visible when a ray from the sample along one of 26 directions (cube faces, edges, corners) with a positive
    normal component leaves the scene of all posed parts (no fasteners) -> mm2 per pose (standing first)."""
    import trimesh
    from checks import bodylib as BL
    cm = body.mesh(case)
    P, fi = trimesh.sample.sample_surface(cm, n_pts, seed=5)
    N = cm.face_normals[fi]
    a_pt = cm.area / n_pts
    dirs = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)], float)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    near = [n for n, q in body.parts.items() if n != case and q.get("mesh") and q.get("role") not in SKIP_ROLES
            and not BL.is_fastener(n, q) and np.array(q["bounds_mm"])[0][2] < 330 and np.array(q["bounds_mm"])[1][2] > 60
            and np.array(q["bounds_mm"])[0][0] < 160 and np.array(q["bounds_mm"])[1][0] > -40]
    meshes = {}
    for n in near:
        m = body.mesh(n)
        meshes[n] = m.simplify_quadric_decimation(face_count=20000) if len(m.faces) > 20000 and n not in NEW else m
    out = []
    for lab, fam, q in poses:
        Tc = body.link_T(body.parts[case]["owning_link"], q)
        W = P @ Tc[:3, :3].T + Tc[:3, 3]
        Wn = N @ Tc[:3, :3].T
        parts = []
        for n, m in meshes.items():
            mm = m.copy()
            mm.apply_transform(body.link_T(body.parts[n]["owning_link"], q))
            parts.append(mm)
        S = trimesh.util.concatenate(parts)
        del parts
        vis = np.zeros(len(W), bool)
        for d in dirs:
            c = (Wn @ d) > 0.05
            idx = np.nonzero(c & ~vis)[0]
            if not len(idx):
                continue
            O = W[idx] + Wn[idx] * 0.05
            hit = S.ray.intersects_any(O, np.tile(d, (len(idx), 1)))
            vis[idx[~hit]] = True
        out.append(dict(pose=lab, visible_mm2=round(float(vis.sum() * a_pt), 1), visible_pct=round(float(100 * vis.mean()), 2)))
    return dict(case_area_mm2=round(float(cm.area), 1), samples=n_pts, directions=26, rows=out)


def reach(body, p):
    """New core vs today's centre shells along rays from (0, 5, 320) (the outermost hit of each): radial distance of the
    new outer skin minus today's (+ = the new core reaches further out), for rays whose hit on today's shells lies above
    z 240 (today's shells end there in front) -> stats overall and by height band."""
    import trimesh
    base = load_body()
    old = trimesh.util.concatenate([base.mesh(n) for n in CORE_OLD])
    new = trimesh.util.concatenate([body.mesh(n) for n in CORE])
    c = np.array([0.0, 5.0, 320.0])
    th, ph = np.meshgrid(np.linspace(0, 2 * np.pi, 240, endpoint=False), np.linspace(0.15, 2.4, 120))
    U = np.c_[(np.sin(ph) * np.cos(th)).ravel(), (np.sin(ph) * np.sin(th)).ravel(), np.cos(ph).ravel()]
    O = c + U * 400.0

    def outer(M):
        loc, ri, _ = M.ray.intersects_location(O, -U, multiple_hits=False)
        t = np.full(len(U), np.nan)
        t[ri] = 400.0 - np.linalg.norm(loc - O[ri], axis=1)
        return t
    t_new, t_old = outer(new), outer(old)
    Pn, Po = c + U * t_new[:, None], c + U * t_old[:, None]
    ok = ~np.isnan(t_new) & ~np.isnan(t_old) & (Po[:, 2] > 240.0)
    d = t_new - t_old
    res = dict(rays=int(ok.sum()), outside_max_mm=round(float(np.nanmax(d[ok])), 1), outside_max_at=np.round(Pn[ok][np.nanargmax(d[ok])], 1).tolist(),
               inside_max_mm=round(float(-np.nanmin(d[ok])), 1), inside_max_at=np.round(Pn[ok][np.nanargmin(d[ok])], 1).tolist(),
               p5_p50_p95_mm=np.round(np.nanpercentile(d[ok], [5, 50, 95]), 1).tolist())
    for nm, sel in (("above z 280", Po[:, 2] > 280), ("z 240..280", (Po[:, 2] > 240) & (Po[:, 2] <= 280))):
        dd = d[sel & ok]
        if len(dd):
            res[nm] = dict(outside_max_mm=round(float(dd.max()), 1), inside_max_mm=round(float(-dd.min()), 1),
                           p50_mm=round(float(np.median(dd)), 1), p5_p95_mm=np.round(np.percentile(dd, [5, 95]), 1).tolist())
    return res


def cradle_give_up(body, sol, p):
    """What the pelvis cradle (combined__stage2_lower_pelvis_battery_cradle, re-cut pending) must give up for this hip
    section: its volume inside each hip shell's yaw sweep (rho <= R_E + 0.5 about the yaw axis, from the shell's bottom
    to the underside), its volume in the core shell's wall, and its volume outside the core's skin (it would show) ->
    mm3 and the extents of each region (mm)."""
    import manifold3d as mf
    cr = "combined__stage2_lower_pelvis_battery_cradle"
    C = sol[cr]
    out = {}
    zb = PITCH_O[2] - p["B_TL"] - 1.0
    for side in (+1, -1):
        cyl = mf.Manifold.cylinder(p["Z_U"] - zb, p["R_E"] + 0.5, p["R_E"] + 0.5, 128).translate([side * HF.YAW[0], HF.YAW[1], zb])
        I = C ^ cyl
        if I.volume() > 0:
            lo, hi = _bb(I)
            out[f"in the {'right' if side > 0 else 'left'} hip shell's yaw sweep"] = dict(volume_mm3=round(I.volume(), 1),
                                                                                       x=[round(lo[0], 1), round(hi[0], 1)],
                                                                                       y=[round(lo[1], 1), round(hi[1], 1)],
                                                                                       z=[round(lo[2], 1), round(hi[2], 1)])
    for c in CORE:
        I = C ^ sol[c]
        if I.volume() > 0:
            lo, hi = _bb(I)
            out[f"in the {c} wall"] = dict(volume_mm3=round(I.volume(), 1), x=[round(lo[0], 1), round(hi[0], 1)],
                                           y=[round(lo[1], 1), round(hi[1], 1)], z=[round(lo[2], 1), round(hi[2], 1)])
    # outside the core's skin: the cradle minus the closed outer form (outer loft, sockets cut)
    bd = _bd()
    so = HF.largest(HF._bool("cut", HF.grid_solid(HF.core_grid(p, 0.0)), [HF.yaw_cyl(p["R_E"] + p["G"], 150.0, p["Z_U"] - 0.3, +1),
                                                                            HF.yaw_cyl(p["R_E"] + p["G"], 150.0, p["Z_U"] - 0.3, -1)]))
    m = tess(so, 0.05, 0.2)
    O = mf.Manifold(mf.Mesh(vert_properties=np.asarray(m.vertices, np.float32), tri_verts=np.asarray(m.faces, np.uint32)))
    I = C - O
    if I.volume() > 0:
        lo, hi = _bb(I)
        out["outside the core's skin"] = dict(volume_mm3=round(I.volume(), 1), x=[round(lo[0], 1), round(hi[0], 1)],
                                             y=[round(lo[1], 1), round(hi[1], 1)], z=[round(lo[2], 1), round(hi[2], 1)])
    out["rule"] = (f"the cradle stays at rho >= {p['R_E'] + 0.5:.1f} mm from each hip yaw axis (x 59, y 2) between z {zb:.1f} and "
                   f"{p['Z_U']:.1f}, inside the core's inner skin (wall {p['WALL']} mm) and clear of the socket windows")
    return out


def moving_extent(body, poses):
    """The moving shell's extents in the torso frame at standing and over the library hip yaws."""
    V = body.mesh(MOVING["R"]).vertices
    rows = {}
    for lab, fam, q in [("standing", "standing", dict(body.standing))] + poses:
        y = round(q.get("R_hip_yaw", 0.0), 1)
        if str(y) in rows:
            continue
        T = body.link_T("R_yaw_link", q)
        W = V @ T[:3, :3].T + T[:3, 3]
        rows[str(y)] = dict(x_max=round(float(W[:, 0].max()), 1), y_min=round(float(W[:, 1].min()), 1), y_max=round(float(W[:, 1].max()), 1),
                            z_min=round(float(W[:, 2].min()), 1))
    return rows


def measure():
    """Over the library poses (A-11, 151): exact-mesh (manifold3d) minimum gap and overlap of the new parts against their
    neighbours on the checks' screening solids; first contact in the legs-in poses; seams; actuator coverage; core reach vs
    today -> OUT/measure.json."""
    from checks import core
    p = HF.P
    body = load_body(OUT / "body.json")
    poses = core.pose_set(body, "library")
    t0 = time.time()
    skip = lambda n, q: q.get("role") in SKIP_ROLES or not q.get("mesh") or core.BL.is_fastener(n, q)  # noqa: E731
    near = lambda q: np.array(q["bounds_mm"])[0][2] < 400 and np.array(q["bounds_mm"])[1][2] > 120  # noqa: E731
    cands = {n: q for n, q in body.parts.items() if not skip(n, q) and near(q) and n not in NEW}
    leg_R = [n for n, q in cands.items() if q["owning_link"] in LEG_LINKS]
    yaw_R = [n for n, q in cands.items() if q["owning_link"] == "R_yaw_link"]
    static = [n for n, q in cands.items() if q["owning_link"] == "torso"]
    leg_L = [n for n, q in cands.items() if q["owning_link"] in tuple(L.replace("R_", "L_") for L in LEG_LINKS) + ("L_yaw_link",)]
    upper = [n for n, q in cands.items() if any(k in q["owning_link"] for k in ("shoulder", "arm", "elbow", "wrist", "neck", "head"))]
    sol, how = _solids(body, [*NEW, *leg_R, *yaw_R, *static, *leg_L, *upper])
    print("solids", len(sol), f"{time.time() - t0:.0f}s", flush=True)
    stand = [("standing", "standing", dict(body.standing))]
    part = OUT / "measure-partial.json"        # stages already measured for this build (resume after a stop)
    res = json.loads(part.read_text()) if part.exists() else {}
    if res.get("build_sha") != sha256(OUT / "body.json"):
        res = {}
    res.update(build_sha=sha256(OUT / "body.json"), poses=len(poses), search_mm=SEARCH, solids={n: how[n] for n in NEW},
               method="manifold3d min_gap / boolean volume on core.screen_solid solids (native STEP), library poses (A-11)")

    def stage(key, fn):
        if key not in res:
            res[key] = fn()
            part.write_text(json.dumps(res, indent=1))
        print(key, f"{time.time() - t0:.0f}s", flush=True)

    stage("moving_R", lambda: pair_rows(body, sol, MOVING["R"], [*CORE, *leg_R, *static], poses))
    stage("moving_R_same_link_standing", lambda: pair_rows(body, sol, MOVING["R"], yaw_R, stand))
    stage("moving_R_vs_L", lambda: pair_rows(body, sol, MOVING["R"], [MOVING["L"], *leg_L], poses + mirrored(body, poses)))
    stage("core_vs_leg_R", lambda: sum((pair_rows(body, sol, c, [MOVING["R"], *leg_R, *yaw_R], poses) for c in CORE), []))
    stage("core_vs_static", lambda: sum((pair_rows(body, sol, c, [n for n in static + upper if n not in CORE], stand) for c in CORE), []))
    arm_links = sorted({body.parts[n]["owning_link"] for n in upper})
    arm_poses = core.pose_set(body, "library", links=tuple(arm_links))
    res["arm_neck_poses"] = len(arm_poses)
    stage("core_vs_arms_neck", lambda: sum((pair_rows(body, sol, c, upper, arm_poses) for c in CORE), []))
    fc_sol = {n: sol[n] for n in [*NEW, *leg_R, *yaw_R, *leg_L, *static] if n in sol}
    stage("first_contact", lambda: first_contact(body, fc_sol, legs_in(body, poses)))
    # stress test outside the library (D-15: controller self-collision limits, not a requirement): legs together, both hips
    # adducted with toes in
    stress = []
    for roll in (10.0, 20.0, 25.0, 30.0, 40.0):
        for yaw in (0.0, 20.0, 40.0):
            q = dict(body.standing, R_hip_roll=roll, L_hip_roll=roll, R_hip_yaw=yaw, L_hip_yaw=yaw)
            stress.append((f"legs together: both hips roll {roll:g}, yaw {yaw:g}", "stress", q))
    stage("first_contact_stress", lambda: first_contact(body, fc_sol, stress))
    stage("seams", lambda: seam_jog(body, p, poses))
    stage("coverage", lambda: coverage(body, stand + poses))
    stage("coverage_cells", lambda: {c: coverage(body, stand + poses, 3000, c) for c in ("Honeycomb_Cell_08_Lower_Pelvis_L", "Honeycomb_Cell_09_Lower_Pelvis_R")})
    stage("reach_vs_today", lambda: reach(body, p))
    stage("cradle_give_up", lambda: cradle_give_up(body, sol, p))
    stage("moving_extent_by_yaw", lambda: moving_extent(body, poses))
    for k in ("moving_R", "moving_R_same_link_standing", "moving_R_vs_L", "core_vs_leg_R", "core_vs_static", "core_vs_arms_neck"):
        for r in res[k]:
            r["group"] = group(body, r["part"])          # labels by the current grouping (stages may come from a resume)
    res["seconds"] = round(time.time() - t0, 1)
    (OUT / "measure.json").write_text(json.dumps(res, indent=1))
    for k in ("moving_R", "moving_R_vs_L", "core_vs_leg_R", "core_vs_static", "core_vs_arms_neck", "moving_R_same_link_standing"):
        print(k)
        for r in res[k][:8]:
            print(f"   {r['part'][:46]:46s} {r['group'][:24]:24s} gap {r['min_gap_mm']:7.2f}  ov {r['max_overlap_mm3']:9.1f}  n {r['poses_in_contact']:3d}  {r['worst_pose']}")
    cats = {}
    for r in res["first_contact"]["rows"]:
        cats[r["category"]] = cats.get(r["category"], 0) + 1
    print("first contact", cats)
    print(json.dumps({k: res[k] for k in ("seams", "reach_vs_today")}, indent=1)[:2500])
    cv = res["coverage"]["rows"]
    print("coverage standing", cv[0], "worst", max(cv, key=lambda r: r["visible_mm2"]))
    print(f"{time.time() - t0:.0f}s")


# ------------------------------------------------------------------------------------------------------------ renders
LOOK_POSES = (("standing", {}),
              ("climb step (R -85 / -30 / 30, knee 95)", {"R_hip_pitch": -85.0, "R_hip_roll": -30.0, "R_hip_yaw": 30.0, "R_knee": 95.0}),
              ("deep squat (both -85, knees 95)", {"R_hip_pitch": -85.0, "R_knee": 95.0, "L_hip_pitch": -85.0, "L_knee": 95.0}),
              ("turn in place (R yaw 40)", {"R_hip_yaw": 40.0}),
              ("legs together (both roll 25)", {"R_hip_roll": 25.0, "L_hip_roll": 25.0}))
VIEWS = (("front", (0, -1, 0.08)), ("3/4 front", (0.7, -1, 0.3)), ("side", (1, 0, 0.05)), ("back", (0, 1, 0.1)),
         ("from below-front", (0.25, -1, -0.6)))
# the owner's annotated views of round 2 (dashboard snapshots 2026-11-24), same joints and camera directions
OWNER_VIEWS = (
    ("1 front, R hip yaw 30", {"R_hip_yaw": 30.0}, (0, -1, 0.0)),
    ("2 R hip pitch -58 (front / +X side, 23 deg above)", {"R_hip_yaw": 1.4, "R_hip_pitch": -58.0}, (0.62, -0.78, 0.42)),
    ("3 R pitch -58, roll 25 (front / +X side, 27 deg above)", {"R_hip_yaw": 1.5, "R_hip_pitch": -58.0, "R_hip_roll": 25.0}, (0.45, -0.89, 0.5)),
    ("4 back, R pitch 45, roll 23.6 (back / +X side)", {"R_hip_yaw": 1.5, "R_hip_pitch": 45.0, "R_hip_roll": 23.6}, (0.3, 1, 0.05)),
    ("standing, front", {}, (0, -1, 0.05)),
    ("standing, side", {}, (1, 0, 0.05)),
    ("standing, back", {}, (0, 1, 0.05)),
    ("climb step (R -85 / -30 / 30, knee 95), 3/4 front", LOOK_POSES[1][1], (0.7, -1, 0.3)),
    ("deep squat (-85, knees 95), 3/4 front", LOOK_POSES[2][1], (0.7, -1, 0.3)),
)
NEW_COLOURS = {MOVING["R"]: (0.86, 0.55, 0.28), MOVING["L"]: (0.86, 0.55, 0.28), CORE[0]: (0.36, 0.62, 0.66), CORE[1]: (0.30, 0.55, 0.60)}


def display_mesh(n, lin=0.05, ang=0.1):
    """Display mesh of a new part from its B-rep: OCC triangulation with the surface normals (metadata 'nrm')."""
    import trimesh
    bd = _bd()
    V, F, N = HF.display_mesh(bd.import_brep(str(OUT / "parts" / f"{n}.brep")), lin, ang)
    m = trimesh.Trimesh(V, F, process=False)
    m.metadata["nrm"] = N
    return m


def _nrm(m):
    """Vertex normals of a display mesh: the surface normals where known, else trimesh's."""
    return m.metadata["nrm"] if "nrm" in m.metadata else m.vertex_normals


def _scene_meshes(body, faces=3000, box=None):
    """Display meshes: no fasteners, decimated (the new parts and the cut shells are kept as built); box = ((lo), (hi)) keeps
    the torso parts within it and every part of the legs."""
    from checks import bodylib as BL
    out = {}
    keep = set(NEW)
    for n, p in body.parts.items():
        if p.get("role") in SKIP_ROLES or not p.get("mesh") or (BL.is_fastener(n, p) and n not in keep):
            continue
        b = np.array(p["bounds_mm"], float)
        if box is not None and any(k in p["owning_link"] for k in ("shoulder", "arm", "finger", "head", "neck")):
            continue                                    # hip close-ups: the arms hang in front of the side view
        if box is not None and not p["owning_link"][2:] in ("yaw_link", "pitch_link", "roll_link", "shin") and (
                np.any(b[0] > box[1]) or np.any(b[1] < box[0])):
            continue
        if n in keep:
            m = display_mesh(n)
            out[n] = m
            continue
        try:
            m = body.mesh(n)
        except Exception:  # noqa: BLE001
            continue
        if len(m.faces) > faces and n not in keep:
            m = m.simplify_quadric_decimation(face_count=faces)
        elif n in CORE and len(m.faces) > 60000:
            m = m.simplify_quadric_decimation(face_count=60000)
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
    ms, cols, nrms = [], [], []
    for n, m in meshes.items():
        T = body.link_T(body.parts[n]["owning_link"], q)
        nrms.append(_nrm(m) @ T[:3, :3].T)
        mm = trimesh.Trimesh(m.vertices @ T[:3, :3].T + T[:3, 3], m.faces, process=False); ms.append(mm)
        c = (np.array(body.parts[n].get("color") or [180, 180, 180, 255], float)[:3] / 255) if (natural or n not in NEW_COLOURS) \
            else np.array(NEW_COLOURS[n])
        cols.append(np.tile(c, (len(mm.faces), 1)))
    M = trimesh.util.concatenate(ms)
    C = np.vstack(cols)
    NV = np.vstack(nrms)
    assert len(C) == len(M.faces) and len(NV) == len(M.vertices), "colours / normals out of step with the concatenated mesh"
    V = M.vertices if crop is None else np.asarray(crop, float)
    S = V @ np.c_[right, up]; lo, hi = S.min(0) - 3, S.max(0) + 3
    s = max(hi - lo) / px
    gx, gy = np.arange(lo[0], hi[0], s), np.arange(lo[1], hi[1], s)
    X, Y = np.meshgrid(gx, gy)
    o = X.ravel()[:, None] * right + Y.ravel()[:, None] * up + w * (np.abs(M.vertices @ w).max() + 50.0)
    tri, ray, loc = M.ray.intersects_id(o, np.tile(-w, (len(o), 1)), multiple_hits=False, return_locations=True)
    img = np.ones((len(o), 3))
    bc = trimesh.triangles.points_to_barycentric(M.triangles[tri], loc)
    nv = NV[M.faces[tri]]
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


def render(which="hip", natural=False):
    """Look sheets from the CAD: 'hip' (poses x views, hip close-up), 'look' (whole body), 'owner' (the owner's four
    annotated views of round 2 plus standing, climb step and deep squat, whole body); natural = shell colours, else core
    teal / hip shells orange; 'grey' = every part viewer grey."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    body = load_body(OUT / "body.json")
    meshes = _scene_meshes(body, 4000 if which == "hip" else 2500,
                           box=(np.array([-110, -80, 120]), np.array([110, 80, 330])) if which == "hip" else None)
    (OUT / "renders").mkdir(exist_ok=True)
    grey = natural == "grey"
    if grey:
        for n in body.parts:
            body.parts[n] = dict(body.parts[n], color=[150, 150, 148, 255])
    if which == "owner":
        jobs = [(lab, dq, w) for lab, dq, w in OWNER_VIEWS]
        nc = 3
        fig, axs = plt.subplots(int(np.ceil(len(jobs) / nc)), nc, figsize=(7.5 * nc, 8.2 * int(np.ceil(len(jobs) / nc))), squeeze=False)
        crop = np.array([[x, y, z] for x in (-120, 120) for y in (-75, 75) for z in (150, 400)], float)
        for k, (lab, dq, w) in enumerate(jobs):
            q = {**body.standing, **dq}
            img, ext = ray_image(body, meshes, q, w, crop=crop, natural=bool(natural), px=640)
            ax = axs.flat[k]
            ax.imshow(img, extent=ext)
            ax.axis("off")
            ax.set_title(lab, fontsize=11)
        for ax in list(axs.flat)[len(jobs):]:
            ax.axis("off")
    else:
        views = VIEWS if which == "hip" else VIEWS[:4]
        fig, axs = plt.subplots(len(LOOK_POSES), len(views), figsize=(4.6 * len(views), 5.0 * len(LOOK_POSES)), squeeze=False)
        for r, (lab, dq) in enumerate(LOOK_POSES):
            q = {**body.standing, **dq}
            crop = np.array([[x, y, z] for x in (-95, 95) for y in (-62, 66) for z in (150, 300)], float) if which == "hip" else None
            for c, (vl, w) in enumerate(views):
                img, ext = ray_image(body, meshes, q, w, crop=crop, natural=bool(natural), px=520 if which == "hip" else 420)
                axs[r, c].imshow(img, extent=ext)
                axs[r, c].axis("off")
                axs[r, c].set_title(f"{lab} - {vl}", fontsize=9)
    tag = "grey" if grey else "natural" if natural else "colours"
    fig.suptitle(f"{TITLE}  ({'viewer grey' if grey else 'shell colours' if natural else 'core teal, hip shells orange'}; CAD, ray-cast)", fontsize=12)
    plt.tight_layout()
    f = OUT / "renders" / f"{which}-{tag}.png"
    plt.savefig(f, dpi=70 if which == "owner" else 80)
    plt.close(fig)
    print(f)


# ------------------------------------------------------------------------------------------------------------ smoothness
def smooth():
    """Surface smoothness of the new parts, from their B-rep -> OUT/smooth.json:
    (1) per face, principal curvatures on a 41 x 41 (u, v) grid of its surface (BRepLProp_SLProps): largest |k| (1/mm),
        smallest radius (mm), and the curvature roughness: the largest change of the larger |principal curvature| between
        neighbouring grid points per mm of surface (1/mm2; waves and dents show as large values);
    (2) per edge shared by two faces, the angle between the two faces' normals at 16 points along it (0 = tangent, G1):
        counts and lengths by class (< 0.5 deg tangent, 0.5..10, > 10 deg sharp: cut edges of openings, slot, sockets);
    (3) the display tessellation (linear 0.05 mm, angular 0.1 rad): angle between neighbouring triangles' normals inside
        each face (max, p99.9), i.e. how faceted the GLB would look with flat shading (it carries the surface normals)."""
    import trimesh
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepLProp import BRepLProp_SLProps
    from OCP.BRepTools import BRepTools
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp
    from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
    bd = _bd()
    res = {}
    for n in (MOVING["R"], *CORE):
        shape = bd.import_brep(str(OUT / "parts" / f"{n}.brep"))
        faces = []
        for f in shape.faces():
            ad = BRepAdaptor_Surface(f.wrapped)
            u0, u1, v0, v1 = BRepTools.UVBounds_s(f.wrapped)
            # the outermost 1.5 % of each parameter range is left out: a lofted face's first / last section (where a roll
            # ends tangent to a cap) has a degenerate parametrisation over a fraction of a millimetre
            eu, ev = 0.015 * (u1 - u0), 0.015 * (v1 - v0)
            U, V = np.linspace(u0 + eu, u1 - eu, 41), np.linspace(v0 + ev, v1 - ev, 41)
            K = np.full((41, 41), np.nan)
            Pg = np.zeros((41, 41, 3))
            for i, u in enumerate(U):
                for j, v in enumerate(V):
                    pr = BRepLProp_SLProps(ad, u, v, 2, 1e-6)
                    if pr.IsCurvatureDefined():
                        K[i, j] = max(abs(pr.MaxCurvature()), abs(pr.MinCurvature()))
                    q = pr.Value()
                    Pg[i, j] = (q.X(), q.Y(), q.Z())
            du = np.linalg.norm(np.diff(Pg, axis=0), axis=2)
            dv = np.linalg.norm(np.diff(Pg, axis=1), axis=2)
            with np.errstate(invalid="ignore", divide="ignore"):
                ru = np.abs(np.diff(K, axis=0)) / np.where(du > 1e-6, du, np.nan)
                rv = np.abs(np.diff(K, axis=1)) / np.where(dv > 1e-6, dv, np.nan)
            faces.append(dict(type=f.geom_type.name, area_mm2=round(f.area, 1), k_max=round(float(np.nanmax(K)), 4),
                              r_min_mm=round(float(1 / max(np.nanmax(K), 1e-9)), 2),
                              roughness_max=round(float(np.nanmax([np.nanmax(ru), np.nanmax(rv)])), 5),
                              roughness_p99=round(float(np.nanpercentile(np.r_[ru[np.isfinite(ru)], rv[np.isfinite(rv)]], 99)), 5)))
        mp = TopTools_IndexedDataMapOfShapeListOfShape()
        TopExp.MapShapesAndAncestors_s(shape.wrapped, TopAbs_EDGE, TopAbs_FACE, mp)
        edges = []
        for i in range(1, mp.Extent() + 1):
            fl = list(mp.FindFromIndex(i))
            if len(fl) != 2 or fl[0].IsSame(fl[1]):
                continue
            e = bd.Edge(mp.FindKey(i))
            angs = []
            for t in np.linspace(0.03, 0.97, 16):
                p0 = e.position_at(t)
                nn = []
                for fw in fl:
                    fc = bd.Face(fw)
                    srf = BRep_Tool.Surface_s(fc.wrapped)
                    pj = GeomAPI_ProjectPointOnSurf(p0.to_pnt(), srf)
                    if pj.NbPoints() == 0:
                        break
                    uu, vv = pj.LowerDistanceParameters()
                    pr = BRepLProp_SLProps(BRepAdaptor_Surface(fc.wrapped), uu, vv, 1, 1e-6)
                    if not pr.IsNormalDefined():
                        break
                    nv = np.array(pr.Normal().Coord()) * (-1 if fc.wrapped.Orientation() == TopAbs_REVERSED else 1)
                    nn.append(nv)
                if len(nn) == 2:
                    angs.append(np.degrees(np.arccos(np.clip(abs(nn[0] @ nn[1]), -1, 1))) if False else
                                np.degrees(np.arccos(np.clip(nn[0] @ nn[1], -1, 1))))
            if angs:
                edges.append((float(max(angs)), float(e.length)))
        E = np.array(edges) if edges else np.zeros((0, 2))
        cls = {"tangent (< 0.5 deg)": E[:, 0] < 0.5, "0.5..10 deg": (E[:, 0] >= 0.5) & (E[:, 0] <= 10), "sharp (> 10 deg)": E[:, 0] > 10}
        HF.display_mesh(shape, 0.05, 0.1)                 # triangulate the solid once (faces keep it)
        angs, ntri = [], 0
        for fc in shape.faces():                          # neighbouring triangles inside one B-rep face
            V_, F_, N_ = HF.display_mesh(fc, 0.05, 0.1)
            if len(F_) < 2:
                continue
            m = trimesh.Trimesh(V_, F_, process=False)
            m.merge_vertices(merge_norm=True)
            ntri += len(F_)
            angs.append(np.degrees(m.face_adjacency_angles))
        mesh_ang = np.concatenate(angs)
        big = [x for x in faces if x["area_mm2"] > 500]
        res[n] = dict(faces=len(faces), edges=len(E),
                      edge_classes={k: dict(count=int(v.sum()), length_mm=round(float(E[v, 1].sum()), 1)) for k, v in cls.items()},
                      skin_faces=sorted(big, key=lambda x: -x["area_mm2"])[:8],
                      tess=dict(triangles=int(ntri), neighbour_normal_deg_max=round(float(mesh_ang.max()), 2),
                                p999=round(float(np.percentile(mesh_ang, 99.9)), 2), p99=round(float(np.percentile(mesh_ang, 99)), 2),
                                p50=round(float(np.median(mesh_ang)), 2)))
        print(n, json.dumps(res[n]["edge_classes"]), res[n]["tess"], flush=True)
    (OUT / "smooth.json").write_text(json.dumps(res, indent=1))


# ------------------------------------------------------------------------------------------------------------ package
POSED_VIEWS = (("Climb step (R hip -85 / -30 / 30, knee 95), static export", "climb-step", LOOK_POSES[1][1]),
               ("Deep squat (both hips -85, knees 95), static export", "deep-squat", LOOK_POSES[2][1]),
               ("R hip yaw 30 (owner view 1), static export", "yaw-30", OWNER_VIEWS[0][1]),
               ("R hip pitch -58, roll 25 (owner view 3), static export", "pitch-58-roll-25", OWNER_VIEWS[2][1]),
               ("R hip pitch 45, roll 23.6 (owner view 4), static export", "pitch-45-roll-24", OWNER_VIEWS[3][1]))


def _glb_mesh(body, n, p, q=None, faces=30000):
    """One display mesh in metres: the new parts from their B-rep with the surface normals (linear 0.05 mm, angular
    0.1 rad, no decimation), the others from their mesh (decimated above `faces`, as motor-refit package.scene)."""
    import trimesh
    if n in NEW:
        V, F, N = HF.display_mesh(_bd().import_brep(str(OUT / "parts" / f"{n}.brep")), 0.05, 0.1)
        m = trimesh.Trimesh(V, F, vertex_normals=N, process=False)
    else:
        m = body.mesh(n).copy()
        if p.get("placement_offset_mm"):
            m.apply_translation(p["placement_offset_mm"])
        if len(m.faces) > faces:
            m = m.simplify_quadric_decimation(face_count=faces)
    if q is not None:
        T = body.link_T(p["owning_link"], q)
        N = m.vertex_normals @ T[:3, :3].T if n in NEW else None
        m = trimesh.Trimesh(m.vertices @ T[:3, :3].T + T[:3, 3], m.faces, vertex_normals=N, process=False) if n in NEW else m
        if n not in NEW:
            m.apply_transform(T)
    m.apply_scale(0.001)
    m.visual.face_colors = np.array(p.get("color") or [180, 180, 180, 255], np.uint8)
    return m


def package():
    """Neutral full-body GLB (one named node per part, metres; the new parts from their B-rep with surface normals), posed
    static GLBs, STEP of the four new parts."""
    import trimesh
    bd = _bd()
    man = json.loads((OUT / "body.json").read_text())
    body = load_body(OUT / "body.json")
    for label, slug, dq in [(None, None, None)] + list(POSED_VIEWS):
        sc = trimesh.Scene()
        q = None if dq is None else {**body.standing, **dq}
        for p in man["parts"]:
            if not p.get("mesh") or p.get("role") in SKIP_ROLES:
                continue
            m = _glb_mesh(body, p["name"], p, q, 30000 if q is None else 6000)
            sc.add_geometry(m, node_name=p["name"], geom_name=p["name"])
        f = OUT / ("assembly.glb" if slug is None else f"posed-{slug}.glb")
        f.write_bytes(trimesh.exchange.gltf.export_glb(sc, include_normals=True))
        print(f, f.stat().st_size // 1024, "kB", flush=True)
    for f in OUT.glob("posed-*.glb"):
        if f.stem[6:] not in {sl for _, sl, _ in POSED_VIEWS}:
            f.unlink()
    shapes = [bd.import_step(str(OUT / "parts" / f"{n}.step")) for n in (MOVING["R"], MOVING["L"], *CORE)]
    bd.export_step(bd.Compound(children=shapes), str(OUT / "hip-section-parts.step"))
    print("packaged", OUT)


# ------------------------------------------------------------------------------------------------------------ checks
CHECK_PROCESS = ("printer=Bambu X2D", "material=Bambu ABS")


def checks():
    """robot/body/checks/run.py (geometry, walls, overhang, bed) on the new parts under memguard (print setup by run override:
    ABS on the X2D, moving shell printed top down, core halves on their split face) -> OUT/checks-summary.json."""
    rows, cmds, reps = {}, [], {}
    for parts, up, label in (([MOVING["R"]], "-z", "hipsec-hug-moving"), (["center_front_shell"], "-y", "hipsec-hug-front"),
                             (["center_back_shell"], "+y", "hipsec-hug-back")):
        cmd = [".venv/bin/python", "-B", "robot/body/checks/run.py", "--manifest", rel(OUT / "body.json"), "--parts", ",".join(parts),
               "--checks", "geometry,walls,overhang,bed", "--label", label] + sum((["--process", kv] for kv in CHECK_PROCESS + (f"up={up}",)), [])
        full = ["python3", "infra/tools/memguard.py", "--limit-gb", "5", "--timeout-s", "1500", "--"] + cmd
        cmds.append(" ".join(full))
        subprocess.run(full, cwd=ROOT, check=True)
        rp = ROOT / ".cache/work/cad-speed/checks" / label / "report.json"
        rep = json.loads(rp.read_text())
        reps[label] = rel(rp)
        c = rep["checks"]
        for n in parts:
            w, o, b, g = (c[k]["per_part"].get(n, {}) for k in ("walls", "overhang", "bed", "geometry"))
            rows[n] = dict(up=up, wall_median_mm=w.get("wall_median_mm"), wall_p5_mm=w.get("wall_p5_mm"), wall_min_mm=w.get("wall_min_mm"),
                           wall_under_1_line_mm2=w.get("wall_under_1_line_mm2"), overhang_beyond_limit_mm2=o.get("beyond_limit_mm2"),
                           longest_bridge_mm=o.get("longest_bridge_span_mm"), bed_contact_mm2=b.get("contact_mm2"),
                           bed_share=b.get("contact_share_of_footprint"), com_inside_contact_hull_mm=b.get("com_inside_contact_hull_mm"),
                           step_solids=g.get("solids"), invalid_solids=g.get("invalid_solids"), faces=g.get("total_faces"),
                           extents_vs_build_volume=g.get("build_volume_fit") or g.get("extents_mm"), complete=rep.get("complete"))
    out = dict(commands=cmds, reports=reps, rows=rows,
               limits="Print setup by run override (not stored); no slicer run; no print split or supports designed (form first).")
    (OUT / "checks-summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(rows, indent=1))


# ------------------------------------------------------------------------------------------------------------ record
CURVES = {
    "torso": ("plan superellipse |x / A|^n + |(y - Yc) / B|^n = 1; A = A_M - A2 dz^2 - A3 dz^3, B = B_M - B2 dz^2 - B3 dz^3, "
              "Yc = Y_M + Y1 dz + Y2 dz^2 (dz = z - Z_M), n blends N_LO -> N_HI between Z_N0 and Z_N1 (smootherstep); the side "
              "rolls over into the top plane Z_TOP (quarter circle R_TOP)", ()),
    "crotch": ("rounded rectangle plan (corners R_KC): front Y_KF, half width A_KF; behind the hips (from Y_S) the seat, half "
               "width growing with height A_KF -> A_KB between Z_SW0 and Z_SW1 (smootherstep); back = torso back - D_B; flat "
               "bottom Z_KB rolled R_KB", ("Y_KF", "A_KF", "A_KB", "Y_S", "R_KC", "D_B", "Z_KB", "Z_SW0", "Z_SW1", "R_KB")),
    "underside band": ("per plan ray from (0, 30): crotch wall -> concave quarter circle R_F -> flat underside plane Z_U -> convex "
                       "quarter circle R_U -> torso wall; where the two walls are closer than R_F + R_U the arcs form an S of "
                       "the same radii", ("Z_U", "R_F", "R_U")),
    "hip shell tube (about the pitch axis y 2, z 219)": ("section superellipse |dy / a|^N_T + |dz / B|^N_T = 1, B = B_TU above / B_TL "
                                                         "below the axis; a = A_T0 + (A_T1 - A_T0) S((x - X_F0) / (X_F1 - X_F0)) "
                                                         "S((dz - DZ0) / (DZ1 - DZ0)), S = smootherstep; outboard end plane X_TO "
                                                         "rolled R_TO", ("A_T0", "A_T1", "X_F0", "X_F1", "DZ0", "DZ1", "B_TU", "B_TL",
                                                                         "N_T", "X_TO", "R_TO")),
    "seams (surfaces of revolution about the yaw axis)": ("hip shell inboard end = cylinder rho = R_E (wall W_E); core socket = "
                                                          "cylinder rho = R_E + G below the underside; hip shell top under the "
                                                          "underside plane at gap G; underside hole rho <= R_H",
                                                          ("R_E", "W_E", "G", "R_H")),
    "socket window": ("rounded rectangle |y - 2| <= WIN_Y, WIN_Z0..WIN_Z1, corners WIN_R, through the socket wall where it would "
                      "run through cells 08 / 09", ("WIN_Y", "WIN_Z0", "WIN_Z1", "WIN_R")),
    "wall": ("inner skin = the same construction with every size reduced by WALL (end wall W_E)", ("WALL",)),
    "slot": ("one arc slot about the pitch axis: x0..x1, theta th0..th1 (deg from the top, + front), corners rounded "
             "(radius 4 mm on the shell); sized from the library sweep of the leg parts below the yaw link (thigh shell excluded: it meets the hip "
             "shell shell to shell) plus SLOT_C running clearance, and the yaw-to-pitch connector's ears", ()),
}


def m_(name, value, unit, condition=None):
    out = {"name": name, "value": value, "unit": unit}
    if condition:
        out["condition"] = condition
    return out


def _worst(rows, pred):
    rs = [r for r in rows if pred(r)]
    return min(rs, key=lambda r: (r["min_gap_mm"], -r["max_overlap_mm3"])) if rs else None


def _row(rows, pred, label, cond=""):
    w = _worst(rows, pred)
    if not w or w["worst_pose"] is None:
        return m_(label, None, "mm", "not within %g mm in any pose" % SEARCH)
    return m_(label, w["min_gap_mm"], "mm", f"min gap ({w['part']}); overlap {w['max_overlap_mm3']} mm3 in {w['poses_in_contact']} poses; "
              f"worst {w['worst_pose']}{cond}")


# Look self-review from the renders (hip.png, look.png), against the owner's rules
LOOK_REVIEW = {
 "one_line": "Round 3: a calm analytic core (smooth superellipse torso straight down to a flat, rolled underside over both hips, a crotch / seat between the legs) and per leg a hip shell that hugs the pitch motor, widens smoothly outboard round the connectors, has a closed inboard end turning in a cylindrical socket, and one arc slot below the equator for the yellow connector.",
 "summary": "Every surface comes from named closed-form curves: the torso's plan superellipses have half width, depth and centre as cubic / quadratic functions of height (nothing fitted to today's mesh), the side rolls under (R 10) into one flat underside plane over both hips, and the crotch between the legs rises into it through quarter circles (an S where it meets the back), widening behind the hips into a seat that fills the space no leg part reaches. The hip shell is a superellipse tube about the pitch axis that hugs the ST3025 case (2.5..5 mm), widens upward and outboard (smootherstep) round the yaw-to-pitch connector's ears and the yellow plate, sits 0.6 mm under the underside and turns in a cylindrical socket of the crotch: both seams are surfaces of revolution about the yaw axis, so nothing steps out when the hip turns. Its inboard end is closed by a 1 mm wall on a cylinder about the yaw axis. One arc slot (x 42.6..74.4, theta 40.5..305.5 about the pitch axis, corners rounded 4 mm) is where the yellow connector's arms, the roll case corners and the connector's ears need it over the library.",
 "grades": {
  "1 inboard end closed at hip yaw (actuator does not show)": 4,
  "2a slot only where the connector sweeps (height)": 2,
  "2b yaw-to-pitch connector covered (no poke-through)": 3,
  "3 no never-reached indent in front; one smooth connected body": 3,
  "4 back filled, calm continuous curves": 3,
  "core free of artifacts (facets, dents, waves)": 4,
  "hugs the hip pitch actuator": 3,
  "simple parametric curves": 4
 },
 "limits": "Self-review against the owner's round-2 annotations. Reached: (1) the hip shell's inboard end is closed by a 1 mm wall on a cylinder about the yaw axis; at R yaw 30 the end wall shows next to the crotch instead of the motor; (3) the front waist taper is gone: the torso comes straight down to a flat underside (rolled R 10) that the hip shells sit 0.6 mm under, so there is no pocket above the hip shells; (4) behind the hips the crotch widens into a seat that continues the torso's back down to z 206..234 (U-shaped lower edge); the core is one lofted B-spline face per half from analytic curves, no facets or dents (display mesh carries the surface normals). Not reached: (2a) the slot's top edge is about as high on the front face as in round 2 (theta 40.5 at the flared outboard face, z about 240): the yellow front arm at hip pitch -85 passes the face there, and widening the face to enclose the plate disc raises the crossing; the slot now spans x 42.6..74.4, so the pitch motor's outboard 15 mm (black) and the yaw-to-pitch connector's ears (green) show inside it from the front and below - visible case area 38 % at standing (round 2: 13 %) and 42 % at worst (round 2: 66 % at yaw 40; 26 view directions, from below included); (2b) the ears no longer poke through the wall (0.3 mm static gap), they sit next to the arms' sweep (within about 1 mm), so they show in the slot; (3) the hip shells read as two rounded boxes under the torso with the crotch as a column between them (front 'trunks' look), not as one flowing surface: a fixed core and a yaw-turning hip shell cannot share one skin in front, where the thigh flexes up to z 248; the seams are flush planes / cylinders, not one surface; (5) the end wall's edge is not rounded (OpenCascade fillets fail on the lofted tube); (6) the socket window shows cells 08 / 09 when the hip turns (worst 298 mm2 at yaw 40); the crotch front (y -35, moved 3 mm forward to clear the cells' front corners) touches the thigh shell in 2 wide-squat toes-in poses (196 mm3); (7) the pelvis cradle stands through the crotch walls and the hip shells' yaw sweep (its re-cut, step 2b); (8) the arm covers touch the lower torso at shoulder roll -15 (the torso is 4..5 mm wider than today below z 285 to clear the yaw-to-pitch connector's sweep); (9) form only: no screws, bosses or print split for the new parts.",
}


def record():
    """report.json + publication.json (publish with results_hub.py publish)."""
    p = HF.P
    b = json.loads((OUT / "build.json").read_text())
    ms = json.loads((OUT / "measure.json").read_text())
    ck = json.loads((OUT / "checks-summary.json").read_text()) if (OUT / "checks-summary.json").exists() else None
    sm = json.loads((OUT / "smooth.json").read_text())
    rv = LOOK_REVIEW
    params = ([dict(name=k, value=v, unit=HF.DOC[k][1], meaning=HF.DOC[k][0]) for k, v in p.items()]
              + [dict(name=k, value=v, unit="mm, 1/mm, 1/mm2 or -", meaning="torso: " + HF.TORSO_DOC[k]) for k, v in HF.TORSO.items()])
    curves = [dict(piece=k, curve=v[0], parameters={q: p[q] for q in v[1]}) for k, v in CURVES.items()]
    curves[0]["parameters"] = dict(HF.TORSO, Z_TOP=p["Z_TOP"], R_TOP=p["R_TOP"])
    report = dict(title=TITLE, parameters=params, torso=HF.TORSO,
                  curves=curves, slots=b["slots"], build=b, measure=ms, smoothness=sm, checks=ck, look_review=rv,
                  base_manifest=json.loads((ART / "base-body.json").read_text()).get("hip_section_base"),
                  openings=json.loads((ART / "openings.json").read_text()),
                  source=["robot/body/hip-shell/hip_section/hip_section_cad.py", "robot/body/hip-shell/hip_section/hipsec_form.py"])
    (OUT / "report.json").write_text(json.dumps(report, indent=1))
    R = ms["moving_R"]
    is_g = lambda g: (lambda r: r["group"] == g)  # noqa: E731
    moving_rows = [
        _row(ms["moving_R_same_link_standing"], lambda r: r["part"] == "R_hip_pitch_ST3025_case", "Hip shell to its pitch motor case (hug), standing"),
        _row(ms["moving_R_same_link_standing"], lambda r: r["part"] == "R_hip_yaw_to_pitch_combined", "Hip shell to the yaw-to-pitch connector (poke-through = overlap), standing"),
        _row(R, is_g("leg: yellow connector"), "Hip shell (slot edges) to the yellow pitch-to-roll connector / horn"),
        _row(R, is_g("leg: roll case / thigh frame"), "Hip shell to the roll case / thigh frame"),
        _row(R, is_g("leg: thigh shell"), "Hip shell to the thigh shell (same leg)"),
        _row(R, is_g("leg: knee / shin"), "Hip shell to knee / shin"),
        _row(R, is_g("leg: other leg"), "Hip shell to other right-leg parts (screws, sleeves)"),
        _row(R, lambda r: r["part"] in CORE, "Hip shell to the core (seams)"),
        _row(R, is_g("cradle"), "Hip shell to the pelvis cradle"),
        _row(R, is_g("cells"), "Hip shell to cells 08 / 09"),
        _row(R, is_g("chassis"), "Hip shell to the spine chassis"),
        _row(ms["moving_R_vs_L"], lambda r: r["part"] == MOVING["L"], "Right hip shell to the left hip shell", " (left standing or mirrored)"),
    ]
    core_rows = [
        _row(ms["core_vs_leg_R"], lambda r: r["group"].startswith("leg"), "Core to the right leg (library; the left mirrors)"),
        _row(ms["core_vs_leg_R"], lambda r: r["group"] == "same link (yaw)", "Core to the yaw-link parts (yaw-to-pitch connector, motor)"),
    ] + [_row(ms["core_vs_static"], is_g(g), f"Core to the {g}, standing") for g in
         ("chassis", "cradle", "cells", "front carrier", "electronics", "yaw servo", "other torso", "arm / neck / head")] + [
        _row(ms["core_vs_arms_neck"], lambda r: True, "Core to the arms / neck over their region poses (%d)" % ms["arm_neck_poses"])]
    fc = ms["first_contact"]["rows"]
    cats = {}
    for r in fc:
        cats[r["category"]] = cats.get(r["category"], 0) + 1
    pairs = {}
    for r in fc:
        k = f"{r['right']} / {r['other']}"
        pairs[k] = pairs.get(k, 0) + 1
    fc_rows = [m_(f"First contact: {k}", v, "poses", f"of {len(fc)} legs-in poses (adduction or toes in; right moving, left standing "
                  "or mirrored)") for k, v in sorted(cats.items(), key=lambda kv: -kv[1])]
    fc_rows += [m_(f"Closest pair: {k}", v, "poses") for k, v in sorted(pairs.items(), key=lambda kv: -kv[1])[:6]]
    fc_rows.append(m_("Smallest first-contact gap in the legs-in poses", min(r["gap_mm"] for r in fc), "mm",
                      min(fc, key=lambda r: r["gap_mm"])["pose"]))
    st = ms["first_contact_stress"]["rows"]
    stress_rows = [m_(r["pose"], r["gap_mm"], "mm", f"closest {r['right']} / {r['other']} ({r['category']})") for r in st]
    se = ms["seams"]
    gy = se["gap_by_yaw"]
    seam_rows = [m_("Seam gap (design)", p["G"], "mm", "hip shell top under the underside plane; end wall cylinder R_E in the socket R_E + G")]
    for y in ("0.0", "10.0", "20.0", "40.0", "-40.0"):
        if y in gy:
            seam_rows.append(m_(f"Seam gap at hip yaw {y}: top min / median, end wall min / median",
                                f"{gy[y]['top']['min']} / {gy[y]['top']['p50']}, {gy[y]['end_wall']['min']} / {gy[y]['end_wall']['p50']}", "mm",
                                "distance of the hip shell's seam points to the core skin"))
    slot_rows = []
    for i, sl in enumerate(b["slots"]):
        slot_rows += [m_(f"Slot {i + 1} width (x)", round(sl["x1"] - sl["x0"], 1), "mm", f"x {sl['x0']}..{sl['x1']}"),
                      m_(f"Slot {i + 1} arc", round(sl["th1"] - sl["th0"], 1), "deg", f"theta {sl['th0']}..{sl['th1']} from the top, + front")]
    cv = ms["coverage"]
    worst = max(cv["rows"], key=lambda r: r["visible_mm2"])
    cov_rows = [m_("Pitch motor case outer area", cv["case_area_mm2"], "mm2"),
                m_("Visible case area, standing", cv["rows"][0]["visible_mm2"], "mm2", f"{cv['rows'][0]['visible_pct']} % (26 view directions)"),
                m_("Visible case area, worst library pose", worst["visible_mm2"], "mm2", f"{worst['visible_pct']} %, {worst['pose']}"),
                m_("Visible case area, median over the library", float(np.median([r["visible_mm2"] for r in cv["rows"][1:]])), "mm2")]
    for c, cc in ms.get("coverage_cells", {}).items():
        w = max(cc["rows"], key=lambda r: r["visible_mm2"])
        cov_rows += [m_(f"{c}: visible area standing / median / worst", f"{cc['rows'][0]['visible_mm2']} / "
                        f"{float(np.median([r['visible_mm2'] for r in cc['rows'][1:]])):.1f} / {w['visible_mm2']}", "mm2",
                        f"of {cc['case_area_mm2']} mm2; worst {w['pose']} (through the socket window when the hip turns)")]
    cg = ms.get("cradle_give_up", {})
    cradle_rows = [m_(f"Cradle {k}", v["volume_mm3"], "mm3", f"x {v['x']}, y {v['y']}, z {v['z']}") for k, v in cg.items() if k != "rule"]
    sm_rows = []
    for n, r in sm.items():
        ec = r["edge_classes"]
        sm_rows += [m_(f"{n}: B-rep faces / edges", f"{r['faces']} / {r['edges']}", "count",
                       "edges tangent (<0.5 deg) / 0.5..10 / sharp (>10 deg, cut edges): " +
                       " / ".join(f"{v['count']} ({v['length_mm']} mm)" for v in ec.values())),
                    m_(f"{n}: display mesh neighbour-normal angle p50 / p99 / p99.9 / max", f"{r['tess']['p50']} / {r['tess']['p99']} / {r['tess']['p999']} / {r['tess']['neighbour_normal_deg_max']}",
                       "deg", f"{r['tess']['triangles']} triangles (linear 0.05 mm, angular 0.1 rad; the GLB carries the surface normals)")]
        for fc in r["skin_faces"][:3]:
            sm_rows.append(m_(f"{n}: {fc['type']} face {fc['area_mm2']} mm2: smallest radius / curvature roughness max / p99",
                              f"{fc['r_min_mm']} / {fc['roughness_max']} / {fc['roughness_p99']}", "mm / 1/mm2"))
    rc = ms["reach_vs_today"]
    ext = ms["moving_extent_by_yaw"]
    reach_rows = [m_("Core outside today's centre shells, max", rc["outside_max_mm"], "mm", f"at {rc['outside_max_at']}"),
                  m_("Core inside today's centre shells, max", rc["inside_max_mm"], "mm", f"at {rc['inside_max_at']}"),
                  m_("Core vs today, p5 / p50 / p95", " / ".join(str(v) for v in rc["p5_p50_p95_mm"]), "mm", "+ = further out; rays from (0, 5, 320)")]
    for k in ("above z 280", "z 240..280"):
        if k in rc:
            reach_rows.append(m_(f"Core vs today {k}: out / in / median", f"{rc[k]['outside_max_mm']} / {rc[k]['inside_max_mm']} / {rc[k]['p50_mm']}", "mm"))
    reach_rows += [m_("Hip shell x max / y min / y max, standing", f"{ext['0.0']['x_max']} / {ext['0.0']['y_min']} / {ext['0.0']['y_max']}", "mm",
                      "core underside at z %.1f" % p["Z_U"])]
    yk = max(ext, key=lambda k: abs(float(k)))
    reach_rows.append(m_(f"Hip shell x max / y min / y max at yaw {yk}", f"{ext[yk]['x_max']} / {ext[yk]['y_min']} / {ext[yk]['y_max']}", "mm"))
    wall_rows = []
    if ck:
        for n, r in ck["rows"].items():
            wall_rows += [m_(f"{n}: wall median / p5 / min", f"{r['wall_median_mm']} / {r['wall_p5_mm']} / {r['wall_min_mm']}", "mm", f"printed up {r['up']}"),
                          m_(f"{n}: wall under one line", r["wall_under_1_line_mm2"], "mm2"),
                          m_(f"{n}: downward area beyond the overhang limit", r["overhang_beyond_limit_mm2"], "mm2", f"longest bridge {r['longest_bridge_mm']} mm"),
                          m_(f"{n}: bed contact", r["bed_contact_mm2"], "mm2", f"share {r['bed_share']}, CoM {r['com_inside_contact_hull_mm']} mm inside"),
                          m_(f"{n}: STEP solids / invalid", f"{r['step_solids']} / {r['invalid_solids']}", "count", f"{r['faces']} faces")]
    renders = sorted((OUT / "renders").glob("*.png"))
    posed = [(lab, OUT / f"posed-{slug}.glb") for lab, slug, _ in POSED_VIEWS]
    data_files = [OUT / "report.json", OUT / "body.json", OUT / "hip-section-parts.step", ART / "openings.json", ART / "sweep.npz",
                  ART / "base-body.json", OUT / "smooth.json"] + sorted((OUT / "parts").glob("*.step")) + sorted((OUT / "parts").glob("*.npz"))
    slug = lambda f: rel(f).replace("/", "-").replace(".", "-").replace("_", "-").lower()  # noqa: E731
    assets = ([{"id": "neutral", "title": "Complete body with the new core and hip shells (neutral)", "kind": "model", "path": rel(OUT / "assembly.glb")}]
              + [{"id": slug(f), "title": lab, "kind": "model", "path": rel(f)} for lab, f in posed]
              + [{"id": slug(f), "title": f.stem.replace("-", " "), "kind": "image", "path": rel(f)} for f in renders]
              + [{"id": slug(f), "title": f.name, "kind": "data", "path": rel(f)} for f in data_files])
    ref = {"label": "Native report (parameters, curves, slots, clearances, contacts, seams, coverage, reach, checks, look review)",
           "path": rel(OUT / "report.json")}
    img = lambda names: [{"path": rel(OUT / "renders" / n), "caption": c} for n, c in names if (OUT / "renders" / n).exists()]  # noqa: E731
    ev = [
        dict(id="curves", title="Curves and parameters", kind="measurement",
             observation=f"{len(params)} named parameters define every surface; nothing is fitted to a mesh. Torso: superellipse plan sections "
                         "whose half width, half depth and centre are cubic / quadratic functions of height about the chest (3 coefficients "
                         "each). Crotch: rounded-rectangle plan sections widening into a seat behind the hips. Underside: one flat plane over "
                         "both hips, joined to the crotch and the torso by quarter circles. Hip shell: a superellipse tube about the pitch "
                         "axis whose half width grows smoothly outboard and upward. Seams: cylinders and the underside plane, all surfaces of "
                         "revolution about the yaw axis. Each piece is one lofted B-spline surface through exact samples of these curves.",
             measurements=[m_(q["name"], q["value"], q["unit"], q["meaning"]) for q in params],
             conditions={"curves": {c["piece"]: c["curve"] for c in curves}, "slots": b["slots"],
                         "surfaces": "OpenCascade ThruSections (smooth, not ruled) through closed periodic B-spline sections with one common "
                                     "parametrisation; booleans for the sockets, windows, holes, slot and today's openings"},
             limitations="Form only: no screws, bosses, ribs or print split for the new parts (today's shell mount holes are kept).",
             source_refs=[ref]),
        dict(id="moving-clearance", title="Hip shell: hug, slots and clearances over the library", kind="analysis",
             observation=f"Exact mesh minimum gap and overlap of the right hip shell over the {ms['poses']} library poses (A-11); the left mirrors.",
             measurements=moving_rows + slot_rows, conditions={"method": ms["method"], "search_mm": SEARCH, "slot_clearance_mm": SLOT_C},
             limitations="Kinematic sweep, no loads or compliance; screening solids from the native STEP.", source_refs=[ref]),
        dict(id="smoothness", title="Surface smoothness (B-rep curvature, edge tangency, display facets)", kind="measurement",
             observation="Every skin is one lofted B-spline face per piece; the only non-tangent edges are the cuts (openings, sockets, "
                         "windows, holes, slot, split plane, wall edges). Curvature sampled on a 41 x 41 grid per face.",
             measurements=sm_rows, conditions={"method": "BRepLProp_SLProps curvature; normals of both faces at 16 points per edge; OCC "
                                                         "triangulation per face"},
             limitations="Roughness is a finite difference on the sampling grid (41 x 41 per face).", source_refs=[ref]),
        dict(id="cradle", title="What the pelvis cradle must give up (for its re-cut, step 2b)", kind="analysis",
             observation=cg.get("rule", ""), measurements=cradle_rows, conditions={},
             limitations="Manifold booleans on the screening solids at standing; the cradle is not changed here.", source_refs=[ref]),
        dict(id="coverage", title="Pitch motor and cell coverage", kind="measurement",
             observation="How much of the hip pitch case's (and cells 08 / 09's) outer surface can be seen from outside the body.", measurements=cov_rows,
             conditions={"method": "area-weighted samples on the case; visible if a ray along one of 26 directions leaves the posed scene"},
             limitations="Fasteners left out of the occluders.", source_refs=[ref]),
        dict(id="contact", title="Legs in: which shells touch first", kind="analysis",
             observation="For every library pose that brings the right leg in (adduction or toes in; left standing or mirrored): the "
                         "closest pair between the right leg's outside (hip shell, parts below the yaw link) and the core shells, the "
                         "left hip shell and the left leg.",
             measurements=fc_rows, conditions={"poses": len(fc)}, limitations="Gap search to %g mm." % (SEARCH * 4), source_refs=[ref]),
        dict(id="stress", title="Stress test outside the library: legs together", kind="analysis",
             observation="Both hips adducted together with toes in, beyond the library (D-15: these are controller self-collision limits, "
                         "not requirements).", measurements=stress_rows, conditions={}, limitations="Stress test only.", source_refs=[ref]),
        dict(id="core", title="Core: interfaces, clearances and reach vs today", kind="analysis",
             observation="The rebuilt core (centre front / back shells) against everything it encloses at standing, against the arms and "
                         "neck over their poses, and its skin against today's centre shells.", measurements=core_rows + reach_rows,
             conditions={"openings": "today's neck, shoulder, front, vent and mount openings, measured by ray casting (openings.json)"},
             limitations="The cradle is not changed here (its re-cut is planned separately): overlaps with it are reported.", source_refs=[ref]),
        dict(id="seams", title="Seams about the yaw axis", kind="analysis",
             observation="The hip shell's top runs under the core's flat underside and its inboard end wall (a cylinder about the yaw "
                         "axis) turns inside the crotch's cylindrical socket: both seams are surfaces of revolution about the yaw axis, "
                         "so the gap is the same at every yaw and nothing steps out of the core when the hip turns. What does show when "
                         "the hip turns is the hip shell's own outline moving under the underside.", measurements=seam_rows,
             conditions={"gap_by_yaw": gy}, limitations="Distances from the hip shell's mesh vertices near the seams to the core mesh.",
             source_refs=[ref]),
        dict(id="look", title="Look self-review (renders from the CAD)", kind="analysis", observation=rv["summary"],
             measurements=[m_(k, v, "grade 0-5") for k, v in rv["grades"].items()],
             conditions={"rules": "owner: hug the actuator, motors covered, clean slots, shells close to the body, one continuous calm form "
                                  "with the core, no bulbs / flanges / peaks / valleys / ledges, simple parametric curves"},
             limitations=rv["limits"], source_refs=[ref],
             image_groups=[{"title": "The owner's annotated views of round 2, same joints and cameras (plus standing, climb step, deep squat)",
                            "images": img([("owner-natural.png", "shell colours"), ("owner-grey.png", "viewer grey")])},
                           {"title": "Hip close-ups: standing, climb step, deep squat, yaw 40, legs together",
                            "images": img([("hip-natural.png", "shell colours"), ("hip-colours.png", "core teal, hip shells orange")])}]),
    ]
    if wall_rows:
        ev.append(dict(id="checks", title="Shared design checks on the new parts (geometry, walls, overhang, bed)", kind="analysis",
                       observation="run.py on the right hip shell and both core halves (print setup by run override).", measurements=wall_rows,
                       conditions={"commands": ck["commands"], "reports": ck["reports"]}, limitations=ck["limits"], source_refs=[ref]))
    rec = {
        "id": STUDY_ID, "study_id": STUDY_ID, "title": TITLE,
        "source": ["robot/body/hip-shell/hip_section/hip_section_cad.py", "robot/body/hip-shell/hip_section/hipsec_form.py"],
        "dashboard": "design", "workspace": "Body", "robot_sections": ["Hip", "Waist / pelvis", "Torso / shell"],
        "observation": rv["summary"],
        "measurements": "; ".join(f"{x['name']}: {x['value']} {x['unit']}" for x in [moving_rows[0], moving_rows[1], cov_rows[1], cov_rows[2], seam_rows[-1], fc_rows[0]]),
        "limitations": rv["limits"],
        "assets": assets, "clips": [],
        "design": {
            "id": STUDY_ID, "title": TITLE, "summary": rv["one_line"],
            "description": ("Round 3 of the owner's hip section: an analytic core (torso of superellipse sections with smooth "
                            "functions of height, a flat underside over both hips, a crotch / seat between the legs) and per leg a hip "
                            "shell on the yaw link (superellipse tube about the pitch axis hugging the pitch motor, widening smoothly "
                            "outboard, inboard end closed by a wall on a cylinder about the yaw axis, one arc slot for the yellow "
                            "connector). Seams are surfaces of revolution about the yaw axis."),
            "visual_kind": "native_CAD_assembly",
            "maturity": "Form study: B-rep shells with library clearance sweeps, contact, seam, coverage and print checks; no mounts for the "
                        "new parts, no print test, look not accepted by the owner.",
            "image_path": rel(OUT / "renders" / "owner-natural.png"),
            "cad": {
                "model_units": "m",
                "views": [{"label": "Complete body, new core and hip shells (neutral; sliders move the hip and knee joints)", "model_path": rel(OUT / "assembly.glb")}]
                + [{"label": lab, "model_path": rel(f)} for lab, f in posed],
                "parts_path": rel(OUT / "body.json"), "step_path": rel(OUT / "hip-section-parts.step"), "report_path": rel(OUT / "report.json"),
                "show_shells": True,
                "motion_controls": ["R_hip_yaw", "R_hip_pitch", "R_hip_roll", "R_knee", "L_hip_yaw", "L_hip_pitch", "L_hip_roll", "L_knee"],
                "motion_note": "Slider ranges are inspection commands (the manifest's ranges), not qualified travel; the design basis is the A-11 "
                               "library of 151 leg poses, combinations outside it are controller limits (D-15). Parts: R_ / L_hip_section_moving_shell "
                               "(yaw links), center_front_shell / center_back_shell (rebuilt core).",
                "scope": "The selected body (main's manifest, read-only) with the centre shells replaced by the rebuilt core and the two hip "
                         "shells added; posed views are static exports.",
            },
            "source_refs": [ref, {"label": "Decisions register (hip shell)", "path": "robot/body/hip-shell/DECISIONS.md"}],
            "evidence": ev,
        },
    }
    (OUT / "publication.json").write_text(json.dumps(rec, indent=1))
    print(OUT / "publication.json")


def cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("step")
    ap.add_argument("--which", default="hip")
    ap.add_argument("--natural", default="")
    a = ap.parse_args()
    if a.step == "render":
        return render(a.which, a.natural)
    {"base": base, "sweep": sweep, "openings": openings, "build": build, "measure": measure, "package": package, "smooth": smooth,
     "checks": checks, "record": record}[a.step]()


if __name__ == "__main__":
    cli()
