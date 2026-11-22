"""Option sheets for the hip-section split (T-5hh75w step 1): one mechanics sheet per option (front y=2, side x=59 and x=36,
plan z=220, a pose strip), plus one comparison sheet. Needs numbers.json (hipsec_measure.py) and envelopes.pkl
(hipsec_envelopes.py). Run from the main checkout under memguard:
  .venv/bin/python -B <worktree>/robot/body/hip-shell/hip_section/hipsec_sheets.py [O1 O2 ...]
PNGs go to sheets/.
"""
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hipsec_lib as C  # noqa: E402
import hipsec_measure as MS  # noqa: E402
import hipsec_options as O  # noqa: E402
import hipsec_nested as N  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon as MPoly  # noqa: E402

OUT = HERE / "sheets"
COL = {"static": "#c9c9c9", "yaw": "#6fae6d", "pitch": "#e3c43a", "thigh": "#5b8fd0", "shin": "#d98c8c"}
F_COL, M_COL, SEAM_COL = "#12305c", "#e8590c", "#d0021b"
POSES = [("standing", (0, 0, 0, 0), "k"), ("deep squat -85", (-85, 0, 0, 95), "#d62728"),
         ("climb step", (-85, -30, -30, 95), "#c2188f"), ("wide squat toes out", (-85, -20, 25, 95), "#2ca02c"),
         ("leg out -45", (0, -45, 0, 0), "#17becf"), ("rear lunge +40", (40, 0, 0, 40), "#8c564b"),
         ("turn yaw +40", (0, -10, 40, 0), "#ff7f0e")]
POSES_X = POSES + [("turn yaw -40", (-20, 0, -40, 20), "#bcbd22"), ("wide squat toes in", (-85, -20, -25, 95), "#7f7f7f")]
VIEWS = {  # cut -> (xlim, ylim, xlabel)
    "front y=2": ((-100, 100), (150, 290)), "side x=59": ((-75, 75), (150, 300)),
    "side x=36": ((-75, 75), (150, 300)), "plan z=220": ((-100, 100), (-65, 65)),
}


def pose_index(names):
    idx = {}
    for i, n in enumerate(names):
        m = re.search(r"\[(.*)\]", n)
        if m:
            idx[tuple(float(v) for v in m.group(1).split(","))] = i
        else:
            idx[(0.0, 0.0, 0.0, 0.0)] = i
    return idx


def proj(cut, P):
    o, _, (a, b), _ = C.CUTS[cut]
    P = np.atleast_2d(P)
    return np.c_[(P - o) @ a, (P - o) @ b]


def skin_mesh(skin, outer=True):
    g = skin.grid()
    S, A, R, M = g["S"], g["A"], g["Rfull"], g["mask"]
    r = R + (skin.t if outer else 0.0)
    P = skin.point(S.ravel(), A.ravel(), r.ravel())
    ns, na = S.shape
    idx = np.arange(ns * na).reshape(ns, na)
    ok = M & np.roll(M, -1, 1) & np.vstack([M[1:], np.zeros((1, na), bool)]) & np.roll(np.vstack([M[1:], np.zeros((1, na), bool)]), -1, 1)
    a = idx[ok]
    b = np.roll(idx, -1, 1)[ok]
    c = np.roll(np.roll(idx, -1, 1), -1, 0)[ok]
    d = np.roll(idx, -1, 0)[ok]
    ok2 = ok.copy()
    ok2[-1] = False
    f = np.vstack([np.c_[a, b, c], np.c_[a, c, d]])
    f = f[(f < ns * na).all(1)]
    m = trimesh.Trimesh(P, f, process=False)
    return m


def mesh_lines(mesh, cut, T=None):
    """Polylines of a mesh in a cut (mesh posed by T first)."""
    m = mesh.copy()
    if T is not None:
        m.apply_transform(T)
    o, nrm, (a, b), _ = C.CUTS[cut]
    s = m.section(plane_origin=o, plane_normal=nrm)
    if s is None:
        return []
    return [np.c_[(c - o) @ a, (c - o) @ b] for c in (s.vertices[e.points] for e in s.entities)]


def axes_lines(ax, cut):
    """The real rotation axes on a view: pitch (blue), yaw (green), roll (purple), C (red +)."""
    Cw = C.HIP_C["R"]
    if cut == "front y=2":
        ax.axhline(219, color="#1f77b4", ls="-.", lw=1.4); ax.text(-98, 220.5, "pitch axis (along x, z 219)", color="#1f77b4", fontsize=8)
        ax.axvline(59, color="#2ca02c", ls="-.", lw=1.4); ax.text(60, 152, "yaw axis (vertical, x 59)", color="#2ca02c", fontsize=8)
        ax.plot(56, 190, "x", color="#7b3fa0", ms=10, mew=2); ax.text(58, 187, "roll axis (along y, z 190)", color="#7b3fa0", fontsize=8)
        ax.plot(59, 219, "+", color="r", ms=14, mew=2); ax.text(61, 221, "C", color="r", fontsize=10)
    elif cut.startswith("side"):
        ax.plot(-2, 219, "o", mfc="none", mec="#1f77b4", ms=14, mew=2); ax.plot(-2, 219, ".", color="#1f77b4")
        ax.text(2, 221, "pitch axis (out of page)", color="#1f77b4", fontsize=8)
        ax.axvline(-2, color="#2ca02c", ls="-.", lw=1.4); ax.text(-1, 152, "yaw axis (vertical)", color="#2ca02c", fontsize=8)
        ax.axhline(190, color="#7b3fa0", ls="-.", lw=1.0); ax.text(-72, 191.5, "roll axis (along y, z 190)", color="#7b3fa0", fontsize=8)
        ax.plot(-2, 219, "+", color="r", ms=14, mew=2)
    else:
        ax.axhline(-2, color="#1f77b4", ls="-.", lw=1.4); ax.text(-98, -0.5, "pitch axis (along x)", color="#1f77b4", fontsize=8)
        ax.plot(59, -2, "o", mfc="none", mec="#2ca02c", ms=14, mew=2); ax.plot(59, -2, ".", color="#2ca02c")
        ax.text(62, 1, "yaw axis (vertical, out of page)", color="#2ca02c", fontsize=8)
        ax.axvline(56, color="#7b3fa0", ls="-.", lw=1.0); ax.text(57, -62, "roll axis (along y)", color="#7b3fa0", fontsize=8)
        ax.plot(59, -2, "+", color="r", ms=14, mew=2)


class Ctx:
    def __init__(self):
        self.body, self.parts = C.load()
        self.P = C.poses(self.body)
        self.names = [p[0] for p in self.P]
        self.Q = [p[2] for p in self.P]
        self.idx = pose_index(self.names)
        self.env = pickle.load(open(C.SCRATCH / "envelopes.pkl", "rb"))
        self.nums = json.load(open(HERE / "numbers.json"))
        self.links = sorted({p["link"] for p in self.parts.values()} - {"torso"})
        self.ang_rr = MS.core_outline(self.parts)
        self.base_cache = {}

    def T(self, link, i):
        return self.body.link_T(link, self.Q[i]) if link != "torso" else np.eye(4)

    def static_lines(self, cut):
        if cut not in self.base_cache:
            L = {}
            for n, p in self.parts.items():
                if p["group"] == "static" or p["side"] == "L":
                    L[n] = (p["group"], p["side"], C.section_polys(p["mesh"], cut))
            self.base_cache[cut] = L
        return self.base_cache[cut]


def draw_base(ax, cx, cut):
    for g in ("shin", "thigh", "pitch", "yaw"):
        e = cx.env[cut][g]
        if e is None:
            continue
        for geom in getattr(e, "geoms", [e]):
            if geom.geom_type == "Polygon":
                ax.add_patch(MPoly(np.array(geom.exterior.coords), closed=True, fc=COL[g], ec="none", alpha=0.30, zorder=1))
    for n, (g, side, polys) in cx.static_lines(cut).items():
        shell = n.startswith("center_")
        for poly in polys:
            xy = np.array(poly.exterior.coords)
            if shell:
                ax.plot(xy[:, 0], xy[:, 1], color="k", ls="--", lw=1.1, zorder=6)
            else:
                ax.add_patch(MPoly(xy, closed=True, fc=COL["static"] if side != "L" else "#e4e4e4", ec="#555", lw=0.5, alpha=0.9, zorder=2))
    for n, p in cx.parts.items():
        if p["side"] == "R" and p["group"] in ("yaw", "pitch", "thigh", "shin"):
            for poly in C.section_polys(p["mesh"], cut):
                xy = np.array(poly.exterior.coords)
                ax.add_patch(MPoly(xy, closed=True, fc="none", ec=COL[p["group"]], lw=0.8, zorder=3))


def plist(x):
    return x.pieces if hasattr(x, "pieces") else [x]


def build_option(cx, opt):
    if opt in N.NESTED:
        return N.build(opt, [tuple(v) for v in cx.nums[opt]["slits"]["list"]])
    return O.build(opt, cx.ang_rr)


def draw_skin(ax, cut, skin, color, T=None, lw=2.2, z=7, mirror=False):
    if hasattr(skin, "pieces"):
        for pc in skin.pieces:
            draw_skin(ax, cut, pc, color, T, lw, z, mirror)
        return
    for outer in (True, False):
        m = skin_mesh(skin, outer)
        if mirror:
            m = m.copy(); m.vertices = m.vertices * [-1, 1, 1]; m.invert()
        for ln in mesh_lines(m, cut, T):
            ax.plot(ln[:, 0], ln[:, 1], color=color, lw=lw if outer else lw * 0.5, zorder=z, solid_capstyle="round")


def option_sheet(cx, opt):
    d = build_option(cx, opt)
    F, M = d["F"], d["M"]
    res = cx.nums[opt]
    nested = opt in N.NESTED
    eM, eF = N.seam_edges_concat(d) if nested else MS.seam_edges(d)[:2]
    gF, gM = F.grid(), M.grid()
    PX = POSES_X if nested else POSES
    swallow = res["seam"]["swallow_depth_mm"]
    fig = plt.figure(figsize=(26, 25 if nested else 19))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.05 if not nested else 1.5, 0.75], hspace=0.42, wspace=0.12)
    # ---- the owner's sketch beside the front view
    ax = fig.add_subplot(gs[0, 0])
    img = plt.imread(HERE / "owner-sketch-front.png")
    ax.imshow(img[330:1000, 650:1600]); ax.axis("off")
    ax.set_title("Owner's sketch (inspiration): 1 fixed (V), 2 rotating", fontsize=12)
    views = [("front y=2", gs[0, 1]), ("side x=59", gs[0, 2]), ("plan z=220", gs[1, 0]), ("side x=36", gs[1, 1])]
    tF = cKDTree(eF)
    for cut, spec in views:
        ax = fig.add_subplot(spec)
        draw_base(ax, cx, cut)
        if cut == "front y=2":      # a view, not a cut: the front half of each skin (y < 2), edges as dots
            for sk, col, g in ((F, F_COL, gF), (M, M_COL, gM)):
                for mir in (False, True) if sk is F else (False,):
                    pts = g["P"][g["P"][:, 1] < 2.0] * ([-1, 1, 1] if mir else [1, 1, 1])
                    ax.scatter(pts[:, 0], pts[:, 2], s=1.6, c=col, alpha=0.18 if not mir else 0.08, zorder=4)
                    e = g["edge"][g["edge"][:, 1] < 2.0] * ([-1, 1, 1] if mir else [1, 1, 1])
                    ax.scatter(e[:, 0], e[:, 2], s=3, c=col, zorder=7)
            near = gF["P"][(tF.query(gF["P"])[0] <= swallow) & (gF["P"][:, 1] < 2.0)]
            if len(near):
                ax.scatter(near[:, 0], near[:, 2], s=1.0, c="#4aa3ff", alpha=0.25, zorder=3)
        else:
            near = gF["P"][tF.query(gF["P"])[0] <= swallow]
            o_, nrm_, _, _ = C.CUTS[cut]
            near = near[np.abs((near - o_) @ nrm_) < 3.0]
            if len(near):
                p2 = proj(cut, near)
                ax.scatter(p2[:, 0], p2[:, 1], s=3, c="#4aa3ff", zorder=4, alpha=0.5)
            draw_skin(ax, cut, F, F_COL)
            draw_skin(ax, cut, M, M_COL)
        # seam edge: standing and at extreme poses, plus the arcs it travels on over all library poses
        sel = np.linspace(0, len(eM) - 1, min(len(eM), 5)).astype(int)
        for i in range(len(cx.P)):
            W = eM[sel] @ cx.T(M.link, i)[:3, :3].T + cx.T(M.link, i)[:3, 3]
            p2 = proj(cut, W)
            ax.scatter(p2[:, 0], p2[:, 1], s=1.5, c="#999", zorder=5)
        for lab, key, col in PX:
            i = cx.idx.get(tuple(float(v) for v in key))
            if i is None:
                continue
            W = eM @ cx.T(M.link, i)[:3, :3].T + cx.T(M.link, i)[:3, 3]
            p2 = proj(cut, W)
            ax.scatter(p2[:, 0], p2[:, 1], s=9 if lab == "standing" else 6, c=col, zorder=9, label=lab if cut == "front y=2" else None)
        p2 = proj(cut, eF)
        ax.plot(p2[:, 0], p2[:, 1], ".", color=SEAM_COL, ms=2.5, zorder=8)
        axes_lines(ax, cut)
        if nested:
            nested_overlay(ax, cut, d, res)
        ax.set_xlim(*VIEWS[cut][0]); ax.set_ylim(*VIEWS[cut][1]); ax.set_aspect("equal"); ax.grid(alpha=0.25)
        ax.set_xlabel(C.CUTS[cut][3]); ax.set_ylabel("z mm" if cut != "plan z=220" else "")
        ax.set_title(cut + ("  (plan: up = forward)" if cut.startswith("plan") else ""), fontsize=12)
        if cut == "front y=2":
            ax.legend(loc="lower left", fontsize=7, ncol=2, title="seam edge of the moving piece at", title_fontsize=7)
    # ---- numbers
    sub2 = gs[1, 2].subgridspec(2, 1, height_ratios=[0.42, 0.58], hspace=0.08)
    ax = fig.add_subplot(sub2[0])
    by = {tuple(float(v) for v in re.search(r"\[(.*)\]", r[0]).group(1).split(",")) if "[" in r[0] else (0.0, 0.0, 0.0, 0.0): r
          for r in res["seam"]["by_pose"]}
    for k, (lab, key, col) in enumerate(PX):
        r = by.get(tuple(float(v) for v in key))
        if r is None:
            continue
        ax.barh(k, r[2] - r[1], left=r[1], color=col, height=0.6)
        ax.text(min(r[1], 0) - 1, k, f"{r[1]:+.0f}", ha="right", va="center", fontsize=8)
        ax.text(max(r[2], 0) + 1, k, f"{r[2]:+.0f}", ha="left", va="center", fontsize=8)
    ax.axvline(0, color="k", lw=1)
    ax.set_yticks(range(len(PX))); ax.set_yticklabels([p[0] for p in PX], fontsize=8); ax.invert_yaxis()
    ax.set_xlim(-75, 75)
    ax.set_xlabel("edge shift vs standing, mm along the skin (- opens the seam, + tucks under the fixed piece)", fontsize=7.5)
    ax.set_title(f"seam travel over the library: retract {res['seam']['retract_max_mm']}, slide in {res['seam']['slide_in_max_mm']} (worst over all 151 poses)", fontsize=9)
    ax = fig.add_subplot(sub2[1]); ax.axis("off")
    ax.text(0, 1, numbers_text(res), va="top", ha="left", fontsize=6.8, family="monospace")
    # ---- pose strip (side cut x = 59): the moving piece and the leg at each pose
    sub = gs[2, :].subgridspec(1, len(POSES), wspace=0.06)
    Fms = [skin_mesh(pc, True) for pc in plist(F)]
    Mms = [skin_mesh(pc, True) for pc in plist(M)]
    for k, (lab, key, col) in enumerate(POSES):
        ax = fig.add_subplot(sub[0, k])
        i = cx.idx.get(tuple(float(v) for v in key))
        for n, (g, side, polys) in cx.static_lines("side x=59").items():
            if side == "L":
                continue
            for poly in polys:
                ax.add_patch(MPoly(np.array(poly.exterior.coords), closed=True, fc="#dddddd", ec="#888", lw=0.4, zorder=1))
        for n, p in cx.parts.items():
            if p["side"] == "R" and p["group"] in ("yaw", "pitch", "thigh"):
                for ln in mesh_lines(p["mesh"], "side x=59", cx.T(p["link"], i)):
                    if len(ln) > 3:
                        ax.add_patch(MPoly(ln, closed=True, fc=COL[p["group"]], ec="none", alpha=0.55, zorder=2))
        for Fm in Fms:
            for ln in mesh_lines(Fm, "side x=59"):
                ax.plot(ln[:, 0], ln[:, 1], color=F_COL, lw=2, zorder=5)
        for Mm in Mms:
            for ln in mesh_lines(Mm, "side x=59", cx.T(M.link, i)):
                ax.plot(ln[:, 0], ln[:, 1], color=M_COL, lw=2, zorder=6)
        if nested:
            nested_overlay(ax, "side x=59", d, res, T=cx.T(M.link, i), slim=True)
        W = eM @ cx.T(M.link, i)[:3, :3].T + cx.T(M.link, i)[:3, 3]
        p2 = proj("side x=59", W)
        ax.scatter(p2[:, 0], p2[:, 1], s=4, c=SEAM_COL, zorder=8)
        ax.plot(-2, 219, "+", color="r", ms=10, mew=1.6)
        by = {r[0]: r for r in res["seam"]["by_pose"]}
        row = by.get(cx.names[i])
        ax.set_title(lab + (f"\nedge {row[1]:+.0f} .. {row[2]:+.0f} mm along the skin" if row else ""), fontsize=8.5)
        ax.set_xlim(-75, 75); ax.set_ylim(140, 300); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"{opt}: {O.OPTIONS[opt]}.   navy = fixed piece, orange = moving piece, red = the seam edge; light blue = fixed skin "
                 f"within the swallow depth of its edge ({swallow} mm); dashed black = today's core shell; grey dots = where the seam edge goes over the 151 library poses",
                 fontsize=13, y=0.93)
    OUT.mkdir(exist_ok=True)
    out = OUT / f"option-{opt}.png"
    fig.savefig(out, dpi=75, bbox_inches="tight")
    plt.close(fig)
    print(out, flush=True)


def numbers_text(r):
    s = r["seam"]
    f = lambda v: "n/a" if v is None else f"{v}"
    rows = [f"{r['title']}   (moving piece on {r['link']})",
            "",
            "SEAM over the 151 library poses (mm)",
            f"  overlap needed to stay closed   {s['overlap_needed_mm']}",
            f"  swallow depth (room behind the fixed edge) {s['swallow_depth_mm']}",
            f"  edge retracts {s['retract_max_mm']} / slides in {s['slide_in_max_mm']}  (worst: {s['worst_pose_overlap'][:34]})",
            f"  opening, butt joint  max {s['opening_butt_max_mm']}  p95 {s['opening_butt_p95_mm']}",
            f"  step off the surface (not coaxial) max {s['normal_step_max_mm']}  p95 {s['normal_step_p95_mm']}",
            f"  no-yaw poses: travel {s['no_yaw_travel_mm']}  step {s['no_yaw_step_max_mm']};  yaw poses: travel {s['yaw_poses_travel_max_mm']}  step {s['yaw_poses_step_max_mm']}",
            f"  lower edge vs thigh, travel max {f(r.get('lower_edge_vs_thigh_travel_max_mm'))}",
            "",
            "FIXED PIECE: clearance / pierce depth to moving parts (mm)"]
    for x in r["F_clear_moving"][:3]:
        rows.append(f"  {x['part'][:30]:30s} {x['clearance_mm']:6} / {x['pierce_mm']}")
    rows += ["MOVING PIECE: to moving parts (other link) and static parts"]
    for x in (r["M_clear_moving"][:3] + r["M_clear_static"][:3]):
        rows.append(f"  {x['part'][:30]:30s} {x['clearance_mm']:6} / {x['pierce_mm']}")
    rows += [f"  to the other leg's piece: {r['M_vs_other_M_min_mm']} ({r['M_vs_other_M_pose'][:30]})",
             f"  to the core shell: {r['M_vs_core_shell_min_mm']} at {r['M_vs_core_at']}, {r['M_vs_core_pts_within_1p5']} pts < 1.5",
             "", "OUTWARD (outer face vs current silhouette x 85.6 / sketch x 81 / core front, back)"]
    for k in "FM":
        e = r["excess"][k]
        rows.append(f"  {k}: x {e['x_vs_silhouette']:+} / {e['x_vs_sketch']:+}   front {e['front_vs_core']:+}  back {e['back_vs_core']:+}   lowest z {e['z_min']}")
    rows += ["", "CRADLE ROOM inside the fixed piece (mm to its inner face)"]
    for n, v in r["cradle_room"].items():
        rows.append(f"  {n.replace('combined__', '').replace('Honeycomb_', '')[:34]:34s} {f(v.get('room_min_mm', v.get('room_mm')))}")
    if "pairs" in s:
        rows += ["", "SEAMS (both slide along themselves; mm)"]
        for p in s["pairs"]:
            rows.append(f"  {p['name'][:56]}")
            rows.append(f"    tuck at standing {p['nominal_overlap_standing_mm']}  travel retract {p['travel_retract_mm']} / in {p['travel_slide_in_mm']}  swallow {p['swallow_depth_mm']}")
            rows.append(f"    step on the seam surface {p['step_seam_surface_max_mm']}  step of the skin beside it {p['step_skin_max_mm']} (p95 {p['step_skin_p95_mm']})")
    if "slits" in r:
        for q in r["slits"]["info"]:
            rows.append(f"  SLIT {q['side']}: arc {q['arc_deg']} deg ({q['a_from_deg']}..{q['a_to_deg']} from the top about the pitch axis), width {q['width_mm']} mm (x {q['x_from']}..{q['x_to']})")
    return "\n".join(rows)


def nested_overlay(ax, cut, d, res, T=None, slim=False):
    """The mechanics of O6 / O7 on a view: seams as the circles / arcs about their axes, the pitch drum circle and the slits."""
    p = d["params"]
    z = np.linspace(N.Z_LOW, N.Z_B - 2, 40)
    if cut == "front y=2":
        for sgn in (-1, 1):   # cap / bore wall (vertical cylinder or cone about the yaw axis): its outline at y = 2
            ax.plot(59 + sgn * N.rcap(z, p), z, color="#2ca02c", lw=1.6, ls="-", zorder=9)
        for R_, c in ((N.RT + 2, "#2ca02c"), (N.RT + 5, "#2ca02c")):
            ax.plot([59 - R_, 59 + R_], [N.Z_B, N.Z_B], color=c, lw=1.0, ls=":", zorder=9)
        ax.text(59 + N.RT + 6, N.Z_B + 3, "collar / socket (yaw cylinder) seam circle", color="#2ca02c", fontsize=7)
        for (s1, s2, a1, a2) in d["slits"]:
            for sgn in (1,):
                aa = np.linspace(a1, a2, 30)
                R1 = pitch_R_(s1)
                ax.fill(np.r_[s1 + 0 * aa, s2 + 0 * aa[::-1]], np.r_[219 + R1 * np.cos(aa), 219 + pitch_R_(s2) * np.cos(aa[::-1])], color="#ffd400", alpha=0.7, zorder=9)
    elif cut.startswith("side"):
        x0 = C.CUTS[cut][0][0]
        Rp = float(O.pitch_R(x0))
        aa = np.linspace(0, 2 * np.pi, 200)
        pts = np.c_[-2 + Rp * np.sin(aa), 219 + Rp * np.cos(aa)]
        if T is not None:     # the pitch axis is on the yaw link: it does not move with pitch; yaw only turns it (not drawn)
            pass
        ax.plot(pts[:, 0], pts[:, 1], color="#1f77b4", lw=0.9, ls="--", zorder=9)
        for (s1, s2, a1, a2) in d["slits"]:
            if s1 <= x0 <= s2:
                a = np.linspace(a1, a2, 30)
                ax.plot(-2 + Rp * np.sin(a), 219 + Rp * np.cos(a), color="#ffd400", lw=5, zorder=9, solid_capstyle="butt")
    else:
        t = np.linspace(0, 2 * np.pi, 300)
        for R_, c, ls, lab in ((float(N.rcap(220, p)), "#2ca02c", "-", "keel seam: circle about yaw axis"),
                               (N.RT + 2, "#2ca02c", ":", "collar circle (z 252..266)"), (N.RT + 5, "#2ca02c", ":", None)):
            ax.plot(59 + R_ * np.cos(t), -2 + R_ * np.sin(t), color=c, ls=ls, lw=1.4, zorder=9, label=lab)


def pitch_R_(s):
    return float(O.pitch_R(s))


SHORT = {"O6": "D-12 nested, yaw-cylinder seams", "O7": "same, keel edge a cone about yaw","O1": "diagonal V, M on pitch link", "O2": "diagonal V, M on yaw link", "O3": "hem band, M on yaw link",
         "O4": "ring seam x 20, M on pitch link", "O5": "sphere about C, M on pitch link",
         "S1": "sketch-shallow V, M on pitch link", "S2": "sketch-shallow V, M on yaw link"}


def compare_sheet(cx):
    fig, ax = plt.subplots(figsize=(24, 9)); ax.axis("off")
    cols = ["option", "moves on", "pieces", "seam: overlap\nneeded", "swallow\ndepth", "opening butt\nmax / p95", "step off\nsurface max",
            "no-yaw travel /\nyaw travel", "V pierce\n(fixed)", "M pierce\n(moving)", "M vs other\nleg's M", "outward vs\nsilhouette (M)", "floor under\ncell 08"]
    rows = []
    for o in O.OPTIONS:
        r = cx.nums[o]; s = r["seam"]
        fl = r["cradle_room"]["floor_under_cell_08"]
        rows.append([f"{o}  {SHORT[o]}", r["link"].replace("R_", ""), "1 fixed + 2 moving",
                     s["overlap_needed_mm"], s["swallow_depth_mm"], f"{s['opening_butt_max_mm']} / {s['opening_butt_p95_mm']}", s["normal_step_max_mm"],
                     f"{s['no_yaw_travel_mm']} / {s['yaw_poses_travel_max_mm']}", r["F_pierce_max_mm"], r["M_pierce_max_mm"],
                     r["M_vs_other_M_min_mm"], f"{r['excess']['M']['x_vs_silhouette']:+}",
                     "open" if fl.get("room_mm") is None else fl["room_mm"]])
    t = ax.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center")
    t.auto_set_font_size(False); t.set_fontsize(9); t.scale(1, 3.2)
    for (i, j), c in t.get_celld().items():
        if j == 0:
            c.set_width(0.2)
    ax.set_title("Hip-section options, same measurements (mm; library poses; no ranking). Pierce = how far a part reaches through the skin.", fontsize=13)
    fig.savefig(OUT / "comparison.png", dpi=60, bbox_inches="tight")
    print(OUT / "comparison.png")


def main():
    cx = Ctx()
    if "compare" in sys.argv:
        compare_sheet(cx)
        return
    opts = [a for a in sys.argv[1:] if a in O.OPTIONS] or [o for o in O.OPTIONS if o.startswith("O")]
    for o in opts:
        option_sheet(cx, o)
    compare_sheet(cx)


if __name__ == "__main__":
    main()
