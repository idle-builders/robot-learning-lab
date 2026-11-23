"""Hip-section shell CAD, round 2 (Idle T-5hh75w): the owner's hugging, slotted hip shell with a redesigned core, as B-rep.

One continuous outer form (hipsec_form.py: torso, keel, two tubes about the hip pitch axes, two columns about the hip yaw
axes, joined by circular round unions) is fitted as one B-spline surface, shelled, and split by a revolution region about
each hip yaw axis:
  R_ / L_hip_section_moving_shell   on R_ / L_yaw_link: the form inside {rho <= R_K, z <= Z_S} about the yaw axis; it hugs
                                    the hip pitch ST3025 case and the yaw-to-pitch connector, with arc slots about the pitch
                                    axis where the pitch-link parts pass through it over the library poses
  center_front_shell / _back_shell  on the torso: the rest of the form (the redesigned core: torso, waist taper, keel), split
                                    at y 5.7 like today, with today's neck, shoulder, front, vent and mount openings

Frame: +X right, -Y front, +Z up, mm (manifest frame). Right side built, the left is the mirror (x -> -x).

  .venv/bin/python -B robot/body/hip-shell/hip_section/hip_section_cad.py base       # body manifest (main's, read-only)
  .venv/bin/python -B robot/body/hip-shell/hip_section/hip_section_cad.py sweep      # leg occupancy over the library
  .venv/bin/python -B robot/body/hip-shell/hip_section/hip_section_cad.py openings   # today's core openings -> openings.json
  .venv/bin/python -B robot/body/hip-shell/hip_section/hip_section_cad.py build      # B-rep parts, slots, body.json
  .venv/bin/python -B robot/body/hip-shell/hip_section/hip_section_cad.py measure | render | package | checks | record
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


def _bool(kind, a, tools, fuzzy=1e-4):
    """OCC boolean with a fuzzy tolerance; returns one Solid, or a Compound when the result splits."""
    bd = _bd()
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
    from OCP.TopTools import TopTools_ListOfShape
    alg = {"cut": BRepAlgoAPI_Cut, "common": BRepAlgoAPI_Common, "fuse": BRepAlgoAPI_Fuse}[kind]()
    la, lb = TopTools_ListOfShape(), TopTools_ListOfShape()
    la.Append(a.wrapped)
    for t in tools:
        lb.Append(t.wrapped)
    alg.SetArguments(la)
    alg.SetTools(lb)
    alg.SetFuzzyValue(fuzzy)
    alg.SetNonDestructive(True)
    alg.Build()
    if not alg.IsDone():
        raise RuntimeError(f"boolean {kind} failed")
    sols = bd.Compound(alg.Shape()).solids()
    return sols[0] if len(sols) == 1 else bd.Compound(children=list(sols))


def cut(a, *tools):
    return _bool("cut", a, tools)


def common(a, *tools):
    for t in tools:
        a = _bool("common", a, [t])
    return a


def largest(shape):
    """The largest solid of a shape (booleans may leave slivers where a cut grazes the skin)."""
    sols = shape.solids()
    return max(sols, key=lambda s: s.volume)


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


def shell_band(p, xs, ths):
    """Inner and outer radius of the form about the pitch axis at (x, theta) (outermost crossing of 0 and -WALL along the
    ray from the pitch axis) -> (r_in, r_out) arrays (nx, nt)."""
    X, T = np.meshgrid(xs, ths, indexing="ij")
    rr = np.arange(0.5, 60.0, 0.25)
    out = {}
    for lvl in (0.0, -p["WALL"]):
        last = np.full(X.shape, np.nan)
        for r in rr:
            P = np.c_[X.ravel(), PITCH_O[1] - r * np.sin(np.radians(T.ravel())), PITCH_O[2] + r * np.cos(np.radians(T.ravel()))]
            ins = (HF.form(P, p) < lvl).reshape(X.shape)
            last = np.where(ins, r, last)
        out[lvl] = last
    return out[-p["WALL"]], out[0.0]


def slot_regions(p):
    """Where the right leg's parts below the yaw link (yaw-link frame, library sweep) enter the moving shell's wall band
    [r_in - SLOT_C, r_out + SLOT_C]: connected (x, theta) regions -> arc slots about the pitch axis, round ends."""
    from scipy import ndimage
    d = np.load(ART / "sweep.npz")
    xs, ths, rs = d["xs"], d["ths"], d["rs"]
    xc, tc = (xs[:-1] + xs[1:]) / 2, (ths[:-1] + ths[1:]) / 2
    occ = np.zeros((len(xc), len(tc), len(rs) - 1), bool)
    for g in d["groups"]:
        if g != "thigh shell":           # the thigh shell meets the hip shell shell-to-shell: measured, not slotted
            occ |= d[f"yaw__{g}"]
    r_in, r_out = shell_band(p, xc, tc)
    rc = (rs[:-1] + rs[1:]) / 2
    band = (rc[None, None, :] >= (r_in - SLOT_C)[..., None]) & (rc[None, None, :] <= (r_out + SLOT_C)[..., None])
    # only the moving region: points of the band inside Omega (rho <= R_K, z <= Z_S) at standing
    X, T = np.meshgrid(xc, tc, indexing="ij")
    yy = PITCH_O[1] - r_out * np.sin(np.radians(T))
    zz = PITCH_O[2] + r_out * np.cos(np.radians(T))
    inside = (np.hypot(X - HF.YAW[0], yy - HF.YAW[1]) <= p["R_K"]) & (zz <= p["Z_S"]) & ~np.isnan(r_out)
    hit = (occ & band).any(2) & inside
    hit = ndimage.binary_closing(hit, iterations=1)
    # theta from 0 at the top round to 360: the top (where no slot may reach) is the cut of the periodic axis
    order = np.argsort(np.mod(tc, 360.0))
    t360 = np.mod(tc, 360.0)[order]
    H = hit[:, order]
    lab, n = ndimage.label(H)
    slots = []
    for k in range(1, n + 1):
        m = lab == k
        if m.sum() < 6:
            continue
        cols = np.nonzero(m.any(1))[0]
        span = np.array([np.ptp(t360[m[c]]) for c in cols])
        # columns that need (nearly) the whole sweep vs. the rest: one arc slot per group, each with round ends
        big = cols[span >= 0.6 * span.max()]
        rest = cols[span < 0.6 * span.max()]
        # small-span columns next to the big group's outboard side widen it (the end round); inboard ones are their own slot
        big = np.r_[big, rest[(rest > big.max()) & (rest <= big.max() + 4)]]
        rest = rest[rest < big.min()]
        for grp in (big, rest):
            if len(grp) == 0:
                continue
            mm = np.zeros_like(m)
            mm[grp] = m[grp]
            ix, it = np.nonzero(mm)
            xa, xb = float(xs[ix.min()]), float(xs[ix.max() + 1])
            t1, t2 = float(t360[it].min()), float(t360[it].max())
            rr = r_out[:, order][mm]
            ri = r_in[:, order][mm]
            slots.append(dict(x0=round(xa - SLOT_C, 2), x1=round(xb + SLOT_C, 2), th0=round(t1 - 1.0 - SLOT_C * 4, 1),
                              th1=round(t2 + 1.0 + SLOT_C * 4, 1), r0=round(float(np.nanmin(ri)) - 3.0, 1),
                              r1=round(float(np.nanmax(rr)) + 3.0, 1), bins=int(mm.sum())))
    # pieces of one opening split at the bottom (theta 180) by the bin grid: merge slots whose x ranges coincide and whose
    # arcs touch
    merged = True
    while merged:
        merged = False
        for a in range(len(slots)):
            for b in range(a + 1, len(slots)):
                A, B = slots[a], slots[b]
                ox = min(A["x1"], B["x1"]) - max(A["x0"], B["x0"])
                if ox > 0.6 * min(A["x1"] - A["x0"], B["x1"] - B["x0"]) and max(A["th0"], B["th0"]) <= min(A["th1"], B["th1"]) + 6:
                    slots[a] = dict(x0=min(A["x0"], B["x0"]), x1=max(A["x1"], B["x1"]), th0=min(A["th0"], B["th0"]),
                                    th1=max(A["th1"], B["th1"]), r0=min(A["r0"], B["r0"]), r1=max(A["r1"], B["r1"]),
                                    bins=A["bins"] + B["bins"])
                    slots.pop(b)
                    merged = True
                    break
            if merged:
                break
    return slots, dict(r_in=r_in, r_out=r_out, hit=hit, xc=xc, tc=tc)


def slot_tool(s):
    """Arc slot about the pitch axis: x in [x0, x1], theta in [th0, th1] (deg from the top, + front), radially r0..r1; the
    ends are round (half circles of the slot width on the shell)."""
    bd = _bd()
    w = s["x1"] - s["x0"]
    xm = (s["x0"] + s["x1"]) / 2
    rr = w / 2
    # angular length minus the round ends (measured at the outer radius)
    a0, a1 = s["th0"], s["th1"]
    ang = a1 - a0
    prof = bd.Face(bd.Wire.make_polygon([bd.Vector(s["x0"], 0, s["r0"]), bd.Vector(s["x1"], 0, s["r0"]),
                                         bd.Vector(s["x1"], 0, s["r1"]), bd.Vector(s["x0"], 0, s["r1"])], close=True))
    # the profile is in the x-z plane at y 0 (theta 0 = +z); place it at the pitch axis and revolve about the axis line
    prof = prof.translate((0, PITCH_O[1], PITCH_O[2]))
    axis = bd.Axis((0, PITCH_O[1], PITCH_O[2]), (1, 0, 0))
    # theta + toward the front (-y): a rotation about +x by -theta
    body_ = bd.Solid.revolve(prof.rotate(axis, -a0), -ang, axis) if ang > 0 else None
    ends = []
    for a in (a0, a1):
        t = np.radians(a)
        dvec = np.array([0.0, -np.sin(t), np.cos(t)])
        c = np.array([xm, PITCH_O[1], PITCH_O[2]]) + dvec * s["r0"]
        ends.append(bd.Solid.make_cylinder(rr, s["r1"] - s["r0"], bd.Plane(tuple(c), x_dir=(1, 0, 0), z_dir=tuple(dvec))))
    parts = [q for q in [body_, *ends] if q is not None]
    out = parts[0]
    for q in parts[1:]:
        out = _bool("fuse", out, [q])
    return out


# ------------------------------------------------------------------------------------------------------------ build
MOVING = {"R": "R_hip_section_moving_shell", "L": "L_hip_section_moving_shell"}
COL_CORE, COL_MOVING = [231, 222, 201, 255], [214, 206, 186, 255]


def build(n_th=432, n_ph=264):
    """Outer and inner surface -> shell; openings; split into the moving shells (inside Omega about each yaw axis, slots cut)
    and the core (front / back at y Y0); STEP + mesh per part; the body manifest with today's centre shells replaced and the
    two moving shells added -> OUT/body.json, OUT/build.json."""
    bd = _bd()
    p = HF.P
    t0 = time.time()
    (OUT / "parts").mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps([p, HF.TORSO_TABLE, HF.N_F, HF.N_B, n_th, n_ph, float(HF.TH0), HF.C0.tolist()]).encode()).hexdigest()[:16]
    cache = ROOT / ".cache/work/hip-section" / f"shell-{key}.brep"     # derived: the shell of these parameters
    if cache.exists():
        shell = bd.import_brep(str(cache)).solids()[0]
    else:
        Go = HF.ray_grid(0.0, p, n_th, n_ph)
        Gi = HF.ray_grid(-p["WALL"], p, n_th, n_ph)
        So, Si = HF.grid_solid(Go), HF.grid_solid(Gi)
        print("surfaces", So.is_valid, Si.is_valid, f"{time.time() - t0:.0f}s", flush=True)
        shell = cut(So, Si)
        cache.parent.mkdir(parents=True, exist_ok=True)
        bd.export_brep(shell, str(cache))
    print("shell", shell.is_valid, round(shell.volume), f"{time.time() - t0:.0f}s", flush=True)
    op = json.loads((ART / "openings.json").read_text())
    g = p["G"] / 2
    # moving shell (right): inside Omega, minus the slots
    mov = common(shell, HF.omega(p, +1, -g))
    mov = largest(mov)
    slots, _ = slot_regions(p)
    for s in slots:
        mov = cut(mov, slot_tool(s))
    mov = largest(mov)
    print("moving", mov.is_valid, round(mov.volume), len(slots), "slots", f"{time.time() - t0:.0f}s", flush=True)
    movL = bd.mirror(mov, bd.Plane.YZ)
    # core: outside both Omegas, today's openings
    core = cut(shell, HF.omega(p, +1, +g), HF.omega(p, -1, +g))
    tools = [opening_tool(o) for o in op["openings"]] + [mount_tool(m) for m in op["mounts"]]
    for tl in tools:                                     # one at a time: one boolean with all tools failed
        core = largest(cut(core, tl))
    print("core", core.is_valid, round(core.volume), f"{time.time() - t0:.0f}s", flush=True)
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
        m = tess(s)
        mp = OUT / "parts" / f"{n}.npz"
        save_npz(mp, m)
        info[n] = dict(valid=bool(s.is_valid), solids=len(s.solids()), volume_mm3=round(float(s.volume), 1),
                       mesh_watertight=bool(m.is_watertight), faces=len(m.faces))
        entry = next((q for q in man["parts"] if q["name"] == n), None)
        if entry is None:
            entry = dict(name=n, owning_link=link, role="body_shell", display_group="ape_body_shell", display_groups=["ape_body_shell"])
            man["parts"].append(entry)
        entry.update(native_step=rel(st), native_step_sha256=sha256(st), mesh=rel(mp), mesh_sha256=sha256(mp), mesh_units="mm",
                     bounds_mm=np.round(m.bounds, 3).tolist(), volume_mm3=round(float(s.volume), 1), color=col,
                     hip_section="hugging (hip_section_cad.py, hipsec_form.py)")
    man["hip_section"] = dict(design="hugging", params=p, torso_table=HF.TORSO_TABLE, torso_exponents=[HF.N_F, HF.N_B], slots=slots,
                              built=time.strftime("%Y-%m-%d %H:%M"), base=man.pop("hip_section_base", None))
    (OUT / "body.json").write_text(json.dumps(man, indent=1))
    (OUT / "build.json").write_text(json.dumps(dict(params=p, torso_table=HF.TORSO_TABLE, slots=slots, parts=info,
                                                    grid=[n_ph, n_th], seconds=round(time.time() - t0, 1)), indent=1))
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
    """Seams of the moving shell about its yaw axis: points of its outer skin within 1.5 mm of the seam (top plane Z_S,
    cylinder R_K) turned by each library hip yaw; the unified form's signed distance at the turned point is the step
    between the moving skin and the fixed skin beside the seam (0 at standing by construction)."""
    m = body.mesh(MOVING["R"])
    V = m.vertices
    f = HF.form(V, p)
    rho = np.hypot(V[:, 0] - HF.YAW[0], V[:, 1] - HF.YAW[1])
    on = (np.abs(f) < 0.15) & (((p["Z_S"] - p["G"] / 2 - V[:, 2]) < 1.5) | ((p["R_K"] - p["G"] / 2 - rho) < 1.5))
    S = V[on]
    yaws = sorted({round(q.get("R_hip_yaw", 0.0), 1) for _, _, q in poses})
    jog = {}
    for y in yaws:
        t = np.radians(y)
        d = S[:, :2] - HF.YAW
        P = S.copy()
        P[:, 0] = HF.YAW[0] + np.cos(t) * d[:, 0] - np.sin(t) * d[:, 1]
        P[:, 1] = HF.YAW[1] + np.sin(t) * d[:, 0] + np.cos(t) * d[:, 1]
        F = HF.form(P, p)
        jog[str(y)] = dict(max_out=round(float(F.max()), 2), max_in=round(float(-F.min()), 2), p95_abs=round(float(np.percentile(np.abs(F), 95)), 2))
    top = S[(p["Z_S"] - p["G"] / 2 - S[:, 2]) < 1.5]
    rho_s = np.hypot(S[:, 0] - HF.YAW[0], S[:, 1] - HF.YAW[1])
    ymax = max(abs(y) for y in yaws)
    return dict(points=int(len(S)), top_seam_points=int(len(top)), jog_by_yaw=jog,
                worst_step_mm=max(max(v["max_out"], v["max_in"]) for v in jog.values()),
                travel_mm_at_max_yaw=round(float(np.radians(ymax) * rho_s.max()), 1), max_yaw_deg=ymax,
                seam_gap_mm=p["G"], seam_radius_max_mm=round(float(rho_s.max()), 1))


def coverage(body, poses, n_pts=6000):
    """Visible share of the hip pitch case's outer surface: area-weighted surface samples, visible when a ray from the
    sample along one of 26 directions (cube faces, edges, corners) with a positive normal component leaves the scene of
    all posed parts (no fasteners) -> mm2 per pose (standing first) and the worst pose."""
    import trimesh
    from checks import bodylib as BL
    case = "R_hip_pitch_ST3025_case"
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
    """New core vs today's centre shells along rays from the form centre (where today's shells are hit on the same side):
    radial distance of the new outer skin minus today's outermost skin (+ = the new core reaches further out) -> stats."""
    import trimesh
    base = load_body()
    old = trimesh.util.concatenate([base.mesh(n) for n in CORE_OLD])
    G = HF.ray_grid(0.0, p, 180, 100)
    D = G - HF.C0
    t_new = np.linalg.norm(D, axis=-1).ravel()
    U = (D / t_new.reshape(D.shape[:2])[..., None]).reshape(-1, 3)
    O = np.tile(HF.C0 + 0.0, (len(U), 1)) + U * 400.0
    loc, ri, _ = old.ray.intersects_location(O, -U, multiple_hits=False)
    t_old = np.full(len(U), np.nan)
    t_old[ri] = 400.0 - np.linalg.norm(loc - O[ri], axis=1)
    t_old[t_old <= 0] = np.nan          # today's shells are open at the bottom: a ray that meets them only beyond the centre
    d = t_new - t_old                   # (the far side) has nothing to compare with
    Pn = HF.C0 + U * t_new[:, None]
    ok = ~np.isnan(d)
    res = dict(rays=int(ok.sum()), outside_max_mm=round(float(np.nanmax(d)), 1), outside_max_at=np.round(Pn[np.nanargmax(d)], 1).tolist(),
               inside_max_mm=round(float(-np.nanmin(d)), 1), inside_max_at=np.round(Pn[np.nanargmin(d)], 1).tolist(),
               p5_p50_p95_mm=np.round(np.nanpercentile(d, [5, 50, 95]), 1).tolist())
    for nm, sel in (("above z 280", Pn[:, 2] > 280), ("z 240..280", (Pn[:, 2] > 240) & (Pn[:, 2] <= 280))):
        dd = d[sel & ok]
        if len(dd):
            res[nm] = dict(outside_max_mm=round(float(dd.max()), 1), inside_max_mm=round(float(-dd.min()), 1),
                           p50_mm=round(float(np.median(dd)), 1))
    return res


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
    stage("reach_vs_today", lambda: reach(body, p))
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
NEW_COLOURS = {MOVING["R"]: (0.86, 0.55, 0.28), MOVING["L"]: (0.86, 0.55, 0.28), CORE[0]: (0.36, 0.62, 0.66), CORE[1]: (0.30, 0.55, 0.60)}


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


def render(which="hip", natural=False):
    """Look sheets from the CAD: rows = poses, columns = views; whole body ('look') or hip close-up ('hip')."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    body = load_body(OUT / "body.json")
    meshes = _scene_meshes(body, 4000 if which == "hip" else 2500,
                           box=(np.array([-110, -80, 120]), np.array([110, 80, 330])) if which == "hip" else None)
    (OUT / "renders").mkdir(exist_ok=True)
    views = VIEWS if which == "hip" else VIEWS[:4]
    fig, axs = plt.subplots(len(LOOK_POSES), len(views), figsize=(4.6 * len(views), 5.0 * len(LOOK_POSES)), squeeze=False)
    for r, (lab, dq) in enumerate(LOOK_POSES):
        q = {**body.standing, **dq}
        crop = np.array([[x, y, z] for x in (-95, 95) for y in (-62, 66) for z in (150, 300)], float) if which == "hip" else None
        for c, (vl, w) in enumerate(views):
            img, ext = ray_image(body, meshes, q, w, crop=crop, natural=natural, px=520 if which == "hip" else 420)
            axs[r, c].imshow(img, extent=ext)
            axs[r, c].axis("off")
            axs[r, c].set_title(f"{lab} - {vl}", fontsize=9)
    fig.suptitle(f"{TITLE}  ({'shell colours' if natural else 'core teal, moving hip shells orange'}; CAD, ray-cast)", fontsize=11)
    plt.tight_layout()
    f = OUT / "renders" / f"{which}{'-natural' if natural else ''}.png"
    plt.savefig(f, dpi=80)
    plt.close(fig)
    print(f)


# ------------------------------------------------------------------------------------------------------------ package
POSED_VIEWS = (("Climb step (R hip -85 / -30 / 30, knee 95), static export", "climb-step", LOOK_POSES[1][1]),
               ("Deep squat (both hips -85, knees 95), static export", "deep-squat", LOOK_POSES[2][1]),
               ("Turn in place (R hip yaw 40), static export", "yaw-40", LOOK_POSES[3][1]),
               ("Legs together (both hip roll 25), static export", "legs-together", LOOK_POSES[4][1]))


def posed_scene(body, man, q, faces=6000):
    import trimesh
    sc = trimesh.Scene()
    for p in man["parts"]:
        if not p.get("mesh") or p.get("role") in SKIP_ROLES:
            continue
        m = body.mesh(p["name"]).copy()
        if len(m.faces) > faces and p["name"] not in NEW:
            m = m.simplify_quadric_decimation(face_count=faces)
        m.apply_transform(body.link_T(p["owning_link"], q))
        m.apply_scale(0.001)
        m.visual.face_colors = np.array(p.get("color") or [180, 180, 180, 255], np.uint8)
        sc.add_geometry(m, node_name=p["name"], geom_name=p["name"])
    return sc


def package():
    """Neutral full-body GLB (one named node per part, metres; motor-refit package.scene), posed static GLBs, STEP of the four
    new parts."""
    bd = _bd()
    sys.path.insert(0, str(ROOT / "robot/body/motor-refit"))
    from package import scene
    man = json.loads((OUT / "body.json").read_text())
    scene(man).export(str(OUT / "assembly.glb"))
    body = load_body(OUT / "body.json")
    for label, slug, dq in POSED_VIEWS:
        posed_scene(body, man, {**body.standing, **dq}).export(str(OUT / f"posed-{slug}.glb"))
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
    "torso": ("plan superellipse |x / A|^n + |(y - Y0) / B|^n = 1 (B = BF front, BB back; nF / nB), A, BF, BB, nF, nB PCHIP in z "
              "through the torso table; top plane Z_TOP round R_TOP; bottom plane Z_BT round R_BT", ("Y0", "Z_TOP", "R_TOP", "Z_BT", "R_BT")),
    "keel": ("plan superellipse about (0, Y_K): half width A_K, back B_KB, front B_KF0 -> B_KF1 (cosine ramp Z_K0..Z_K1), exponent N_K; "
             "bottom plane Z_KB round R_KB", ("Y_K", "A_K", "B_KB", "N_K", "B_KF0", "B_KF1", "Z_K0", "Z_K1", "Z_KB", "R_KB")),
    "tube (hip shell, about the pitch axis)": ("section superellipse |dy / A_T|^N_T + |dz / B|^N_T = 1 about (y 2, z 219), B = B_TU "
                                               "above / B_TL below the axis; ends: planes X_TI (round R_TI), X_TO (round R_TO)",
                                               ("A_T", "B_TU", "B_TL", "N_T", "X_TI", "R_TI", "X_TO", "R_TO")),
    "column (about the yaw axis)": ("cylinder rho = R_C about (x 59, y 2); bottom plane Z_CB round R_CB; top plane Z_CT",
                                    ("R_C", "Z_CB", "R_CB", "Z_CT")),
    "blends": ("circular round unions (fillet arcs) torso / keel K_KEEL, + tubes K_TUBE, + columns K_COL", ("K_KEEL", "K_TUBE", "K_COL")),
    "wall": ("inner skin at signed distance -WALL from the outer skin", ("WALL",)),
    "split": ("moving shell = shell inside the cylinder rho <= R_K about the yaw axis below the plane z = Z_S; seam gap G "
              "(the cylinder and the plane are surfaces of revolution about the yaw axis)", ("R_K", "Z_S", "G")),
    "slots": ("arc slots about the pitch axis: x0..x1, theta th0..th1 (deg from the top, + front), round ends of the slot width; "
              "sized from the library sweep plus SLOT_C running clearance", ()),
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
 "one_line": "One continuous form at standing (core, waist taper, keel and two hip shells share one B-spline skin); each hip shell hugs its pitch motor at about 2 mm and turns with the yaw link, with an arc slot round the outboard end for the yellow connector and a bottom slot for the roll case; the shells step apart visibly when the hip turns.",
 "summary": "The core and both hip shells are one outer form, built from superellipse sections (torso, keel, a tube about each hip pitch axis), a cylinder about each yaw axis and circular round unions, fitted as one B-spline surface and shelled at 2 mm. Each hip shell is the part of that form inside a cylinder about its yaw axis (R 47.4) below the plane z 257, so it rides on the yaw link; the rest is the rebuilt core with today's neck, shoulder, front, vent and mount openings. At standing the skins coincide across a 0.6 mm seam. The tube hugs the ST3025 case at about 2 mm (front, back, bottom, top); the yellow Stage 5 wraps the motor's output end so closely that the shell cannot pass between them: an arc slot (x 58.8..73.2, 284 deg about the pitch axis, round ends) lets the connector's plate in and out, and a bottom slot (x 44.8..63.2, 132 deg) clears the roll case's corners in hip roll. Below the waist the torso tapers into the hip shells and the keel, which wraps cells 08 / 09 between the legs.",
 "grades": {
  "hugs the hip pitch actuator": 4,
  "motors covered (front, back, bottom, outboard end)": 3,
  "slots clean and intentional": 2,
  "shells close to the body (shell-to-shell contact when legs come in)": 3,
  "one continuous calm form with the core at standing": 4,
  "continuity in motion (hip yaw)": 1,
  "no bulbs, flanges, peaks, valleys, ledges": 3,
  "simple parametric curves": 4
 },
 "limits": "Self-review against the owner's rules. Reached: one continuous skin at standing (no step, 0.6 mm seam), the hip shell hugs the case at about 2 mm, the slots are arcs about the pitch axis sized from the library sweep, every surface comes from a superellipse, cylinder, plane or circular round. Not reached: (1) the outboard slot is broad (284 deg of arc over 14 mm of x) because the yellow Stage 5 plate is a wide plate below the axis right at the motor's output end, so from the front and side the outboard lower corner reads as an opening with the yellow plate, the horn and the yaw-to-pitch connector's ears in it; (2) the yaw-to-pitch connector's ear corners (x 55.8..58.8, z 224..237, |y - 2| 14..17) stand 2.7 mm through the hip shell's side walls (126 mm3) - covering them needs the column lower, which merges the slots into one 264 deg opening over x 44..73 (measured), so the ears are left for a connector trim; (3) when the hip turns, the moving shell's waist part steps out of the core skin (up to 24.6 mm at yaw 40) and the tube's open inboard end (it faces the keel at standing; there is no room for an end wall: the case corner is 46.5 mm from the yaw axis, cells 08 / 09 48.2 mm, with the cradle wall between) swings out from behind the keel, so the visible case area grows from 2.2k mm2 (13 %) at yaw 0 to 10.7k mm2 (66 %) at yaw 40; (4) the battery keel between the legs stands about 19 mm proud of the hip shells at the front and 27 mm at the back (cells 08 / 09 are 70 mm long), so from the front it reads as a central band; (5) the pelvis cradle stands through the core and the hip shells in places (its re-cut is planned separately); (6) the wall is 2 mm by a first-order distance offset: 1.3 mm at p5 in the blends, knife edges where the seam cylinder and the slots cut the skin at a grazing angle; (7) faint horizontal shading bands on the torso front in the renders; (8) legs together beyond the library (both hips roll 20 or more, stress test) the shins meet first, part to part. Form only: no screws, bosses, ribs or print split for the new parts."
}


def record():
    """report.json + publication.json (publish with results_hub.py publish)."""
    p = HF.P
    b = json.loads((OUT / "build.json").read_text())
    ms = json.loads((OUT / "measure.json").read_text())
    ck = json.loads((OUT / "checks-summary.json").read_text()) if (OUT / "checks-summary.json").exists() else None
    rv = LOOK_REVIEW
    params = [dict(name=k, value=v, unit=HF.DOC[k][1], meaning=HF.DOC[k][0]) for k, v in p.items()]
    curves = [dict(piece=k, curve=v[0], parameters={q: p[q] for q in v[1]}) for k, v in CURVES.items()]
    report = dict(title=TITLE, parameters=params, torso_table=dict(columns=["z", "A", "BF", "BB", "nF", "nB"], rows=HF.TORSO_TABLE),
                  curves=curves, slots=b["slots"], build=b, measure=ms, checks=ck, look_review=rv,
                  base_manifest=json.loads((ART / "base-body.json").read_text()).get("hip_section_base"),
                  openings=json.loads((ART / "openings.json").read_text()),
                  source=["robot/body/hip-shell/hip_section/hip_section_cad.py", "robot/body/hip-shell/hip_section/hipsec_form.py"])
    (OUT / "report.json").write_text(json.dumps(report, indent=1))
    R = ms["moving_R"]
    is_g = lambda g: (lambda r: r["group"] == g)  # noqa: E731
    moving_rows = [
        _row(ms["moving_R_same_link_standing"], lambda r: r["part"] == "R_hip_pitch_ST3025_case", "Hip shell to its pitch motor case (hug), standing"),
        _row(ms["moving_R_same_link_standing"], lambda r: r["part"] == "R_hip_yaw_to_pitch_combined", "Hip shell to the yaw-to-pitch connector, standing"),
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
    seam_rows = [m_("Seam gap", p["G"], "mm", "moving shell to core, at the cylinder R_K and the plane Z_S about the yaw axis"),
                 m_("Seam step at standing", 0.0, "mm", "one form split: the skins coincide"),
                 m_("Seam step, worst library hip yaw", se["worst_step_mm"], "mm",
                    "largest |distance| of the turned moving skin from the core skin at the seam; by yaw: " +
                    ", ".join(f"{k}: {v['max_out']}/{v['max_in']}" for k, v in se["jog_by_yaw"].items() if abs(float(k)) in (10.0, 20.0, 40.0))),
                 m_("Seam travel at the largest library yaw", se["travel_mm_at_max_yaw"], "mm", f"arc at the seam's largest radius, yaw {se['max_yaw_deg']}")]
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
    rc = ms["reach_vs_today"]
    ext = ms["moving_extent_by_yaw"]
    reach_rows = [m_("Core outside today's centre shells, max", rc["outside_max_mm"], "mm", f"at {rc['outside_max_at']}"),
                  m_("Core inside today's centre shells, max", rc["inside_max_mm"], "mm", f"at {rc['inside_max_at']}"),
                  m_("Core vs today, p5 / p50 / p95", " / ".join(str(v) for v in rc["p5_p50_p95_mm"]), "mm", "+ = further out")]
    for k in ("above z 280", "z 240..280"):
        if k in rc:
            reach_rows.append(m_(f"Core vs today {k}: out / in / median", f"{rc[k]['outside_max_mm']} / {rc[k]['inside_max_mm']} / {rc[k]['p50_mm']}", "mm"))
    reach_rows += [m_("Hip shell x max / y min / y max, standing", f"{ext['0.0']['x_max']} / {ext['0.0']['y_min']} / {ext['0.0']['y_max']}", "mm",
                      "core: x 85.0, y -49.3..59.8")]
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
                  ART / "base-body.json"] + sorted((OUT / "parts").glob("*.step")) + sorted((OUT / "parts").glob("*.npz"))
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
             observation=f"{len(params)} parameters and a 13-row torso table define every surface: superellipse plan sections for the torso "
                         "and keel, a superellipse section about each hip pitch axis for the hip shell (tube), a cylinder about each hip yaw "
                         "axis (column), planes with circular rounds, and circular round unions between them. One B-spline surface is "
                         "fitted to the joined form; the moving shells are the part inside a cylinder about each yaw axis below a plane.",
             measurements=[m_(q["name"], q["value"], q["unit"], q["meaning"]) for q in params],
             conditions={"curves": {c["piece"]: c["curve"] for c in curves}, "torso_table [z, A, BF, BB, nF, nB]": HF.TORSO_TABLE,
                         "slots": b["slots"], "fit": f"B-spline surface interpolating {b['grid'][0]} x {b['grid'][1]} ray points"},
             limitations="Form only: no screws, bosses, ribs or print split for the new parts (today's shell mount holes are kept).",
             source_refs=[ref]),
        dict(id="moving-clearance", title="Hip shell: hug, slots and clearances over the library", kind="analysis",
             observation=f"Exact mesh minimum gap and overlap of the right hip shell over the {ms['poses']} library poses (A-11); the left mirrors.",
             measurements=moving_rows + slot_rows, conditions={"method": ms["method"], "search_mm": SEARCH, "slot_clearance_mm": SLOT_C},
             limitations="Kinematic sweep, no loads or compliance; screening solids from the native STEP.", source_refs=[ref]),
        dict(id="coverage", title="Pitch motor coverage", kind="measurement",
             observation="How much of the hip pitch case's outer surface can be seen from outside the body.", measurements=cov_rows,
             conditions={"method": "area-weighted samples on the case; visible if a ray along one of 26 directions leaves the posed scene"},
             limitations="Fasteners left out of the occluders.", source_refs=[ref]),
        dict(id="contact", title="Legs in: which shells touch first", kind="analysis",
             observation="For every library pose that brings the right leg in (adduction or toes in; left standing or mirrored): the "
                         "closest pair between the right leg's outside (hip shell, parts below the yaw link) and the core shells, the "
                         "left hip shell and the left leg. Shell to shell in most poses: the hip shell's nearest neighbour is the core "
                         "across the constant 0.6 mm seam; the thigh shell meets the keel in the deep wide squats; the shins meet "
                         "when the left leg mirrors the adduction.",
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
             observation="The moving shell is the form inside a cylinder about the hip yaw axis below a plane: the seam gap is the same at "
                         "every yaw; the skins coincide at standing and step apart as the hip turns.", measurements=seam_rows,
             conditions={"jog_by_yaw": se["jog_by_yaw"]}, limitations="Step measured as the unified form's signed distance at the turned seam points.",
             source_refs=[ref]),
        dict(id="look", title="Look self-review (renders from the CAD)", kind="analysis", observation=rv["summary"],
             measurements=[m_(k, v, "grade 0-5") for k, v in rv["grades"].items()],
             conditions={"rules": "owner: hug the actuator, motors covered, clean slots, shells close to the body, one continuous calm form "
                                  "with the core, no bulbs / flanges / peaks / valleys / ledges, simple parametric curves"},
             limitations=rv["limits"], source_refs=[ref],
             image_groups=[{"title": "Hip close-ups: standing, climb step, deep squat, yaw 40, legs together",
                            "images": img([("hip.png", "core teal, moving hip shells orange"), ("hip-natural.png", "shell colours")])},
                           {"title": "Whole body", "images": img([("look.png", "core teal, hip shells orange"), ("look-natural.png", "shell colours")])}]),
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
        "measurements": "; ".join(f"{x['name']}: {x['value']} {x['unit']}" for x in [moving_rows[0], cov_rows[1], cov_rows[2], seam_rows[2], fc_rows[0]]),
        "limitations": rv["limits"],
        "assets": assets, "clips": [],
        "design": {
            "id": STUDY_ID, "title": TITLE, "summary": rv["one_line"],
            "description": ("Owner's round-2 hip section as B-rep: one continuous outer form (torso, waist taper, keel between the legs, a "
                            "superellipse tube hugging each hip pitch motor, a column about each yaw axis), fitted as one B-spline surface and "
                            "shelled; each hip shell is the part of the form inside a cylinder about its yaw axis below a plane (yaw link), "
                            "with arc slots about the pitch axis where the yellow connector and the roll case pass; the rest is the rebuilt "
                            "core (centre front / back shells) with today's openings."),
            "visual_kind": "native_CAD_assembly",
            "maturity": "Form study: B-rep shells with library clearance sweeps, contact, seam, coverage and print checks; no mounts for the "
                        "new parts, no print test, look not accepted by the owner.",
            "image_path": rel(OUT / "renders" / "hip-natural.png"),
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
    ap.add_argument("--natural", action="store_true")
    a = ap.parse_args()
    if a.step == "render":
        return render(a.which, a.natural)
    {"base": base, "sweep": sweep, "openings": openings, "build": build, "measure": measure, "package": package,
     "checks": checks, "record": record}[a.step]()


if __name__ == "__main__":
    cli()
