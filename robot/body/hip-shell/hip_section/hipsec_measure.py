"""Numbers for the hip-section options (T-5hh75w step 1). Same measurements for every option, native units, no pass/fail.

Run from the main checkout:
  caffeinate -i python3 infra/tools/memguard.py --limit-gb 6 --timeout-s 900 -- .venv/bin/python -B \
    <worktree>/robot/body/hip-shell/hip_section/hipsec_measure.py
Writes numbers.json next to this file.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hipsec_lib as C  # noqa: E402
import hipsec_options as O  # noqa: E402
import hipsec_nested as N  # noqa: E402

SIL_X, SIL_FRONT, SIL_BACK, SKETCH_X = 85.6, -49.5, 59.8, 81.0     # current silhouette; sketch outer line (read off its image)
LEGS = ("yaw", "pitch", "thigh", "shin")


def core_outline(parts):
    V = np.vstack([parts[n]["mesh"].section(plane_origin=[0, 0, 271], plane_normal=[0, 0, 1]).vertices[:, :2]
                   for n in ("center_front_shell", "center_back_shell")])
    a = np.arctan2(-(V[:, 1] - 2), V[:, 0])
    r = np.hypot(V[:, 0], V[:, 1] - 2)
    ang = np.radians(np.arange(-90, 91, 1.5))
    rr = np.array([r[abs(a - x) < np.radians(1.5)].max() if (abs(a - x) < np.radians(1.5)).any() else np.nan for x in ang])
    return ang, np.where(np.isnan(rr), np.nanmean(rr), rr)


def slab(skin, P):
    """Clearance of points P (skin frame) to the skin slab inside its region: min distance (mm, < 0 = inside the wall),
    protrusion beyond the outer face for a part that is inside and outside the region at once, and the point count."""
    s, a, rho = skin.coords(P)
    m = skin.mask(P, s, a)
    if not m.any():
        return np.inf, 0.0, 0
    R = skin.Rfun(s[m], a[m])
    k = np.sqrt(1 + skin.slope(s[m], a[m]) ** 2)
    inner = (R - rho[m]) / k
    outer = (rho[m] - R - skin.t) / k
    c = np.where(inner >= 0, inner, np.where(outer >= 0, outer, -np.minimum(-inner, -outer)))
    # pierce depth: a part on both sides of the skin reaches this far through (the smaller of its two extents)
    prot = float(min(inner.max(), outer.max())) if (inner >= 0).any() and (outer >= 0).any() else 0.0
    return float(c.min()), prot, int(m.sum())


def to_frame(P, T):
    return (P - T[:3, 3]) @ T[:3, :3]


def seam_edges(d):
    """-> (M seam edge points in its own standing frame, F seam edge points, inside-F test) of one built option."""
    F, M = d["F"], d["M"]
    gF, gM = F.grid(), M.grid()
    eM = gM["edge"][cKDTree(gF["P"]).query(gM["edge"])[0] < 2.0]
    inF_fn = F.mask
    if "ring" in d:      # the seam is the whole circle at s = s0 (the core closes the top part of it)
        s0 = d["ring"][1]
        aa = np.linspace(-np.pi, np.pi, 600, endpoint=False)
        eF = F.point(np.full_like(aa, s0), aa, F.Rfun(np.full_like(aa, s0), aa))
        inF_fn = lambda P, s, a: s <= s0
        eM = gM["edge"][np.abs(gM["edge_s"] - gM["edge_s"].min()) < 0.6]
    elif "fseam" in d:   # the whole lower edge of the V, also where no moving piece touches it (the crotch)
        eF = gF["edge"][d["fseam"](gF)]
    else:
        eF = gF["edge"][cKDTree(gM["P"]).query(gF["edge"])[0] < 2.0]
    return eM, eF, inF_fn


def main():
    body, parts = C.load()
    P = C.poses(body)
    names = [p[0] for p in P]
    Q = [p[2] for p in P]
    q0 = Q[0]
    links = sorted({p["link"] for p in parts.values()} - {"torso"})
    TT = [{lk: body.link_T(lk, q) for lk in links} for q in Q]
    ang_rr = core_outline(parts)

    def lq(q, sr, sy):
        d = dict(q)
        d["L_hip_pitch"] = q["R_hip_pitch"]; d["L_knee"] = q["R_knee"]
        d["L_hip_roll"] = sr * q["R_hip_roll"] + (-2.68 if sr else 0); d["L_hip_yaw"] = sy * q["R_hip_yaw"]
        return d
    # mirror pose of the left leg: sign of roll / yaw found by matching the mirrored shin
    test = dict(q0); test.update({"R_hip_pitch": -20.0, "R_hip_roll": -30.0, "R_hip_yaw": 25.0, "R_knee": 20.0})
    Tr = body.link_T("R_shin", test); pr = parts["R_shin_front_hard_cover"]["pts"] @ Tr[:3, :3].T + Tr[:3, 3]
    best = None
    for sr in (1, -1):
        for sy in (1, -1):
            Tl = body.link_T("L_shin", lq(test, sr, sy)); pl = parts["L_shin_front_hard_cover"]["pts"] @ Tl[:3, :3].T + Tl[:3, 3]
            e = np.linalg.norm(pr.mean(0) * [-1, 1, 1] - pl.mean(0))
            if best is None or e < best[0]:
                best = (e, sr, sy)
    print("left-leg mirror (error, roll sign, yaw sign):", best, flush=True)
    _, SR, SY = best
    TL = [{lk: body.link_T(lk, lq(q, SR, SY)) for lk in links if lk.startswith("L_")} for q in Q]
    TL0 = {lk: body.link_T(lk, q0) for lk in links if lk.startswith("L_")}

    def world(name, T):
        p = parts[name]
        return p["pts"] @ T[p["link"]][:3, :3].T + T[p["link"]][:3, 3] if p["link"] in T else p["pts"]

    moving_R = [n for n, p in parts.items() if p["side"] == "R" and p["group"] in LEGS]
    static = [n for n, p in parts.items() if p["group"] == "static"]
    left = [n for n, p in parts.items() if p["side"] == "L"]
    out = {"poses": len(P), "left_mirror_signs": [SR, SY]}
    only = [a for a in sys.argv[1:] if a in O.OPTIONS]
    if only and (HERE / "numbers.json").exists():     # measure only these options, keep the others
        old = json.load(open(HERE / "numbers.json"))
        out = {k: v for k, v in old.items() if k not in only}
    ctx = dict(body=body, parts=parts, TT=TT, TL=TL, TL0=TL0, Q=Q, names=names, q0=q0, world=world, moving_R=moving_R,
               static=static, left=left, links=links)
    for opt, title in O.OPTIONS.items():
        if only and opt not in only:
            continue
        print(opt, title, flush=True)
        if opt in N.NESTED:
            out[opt] = N.measure(opt, ctx)
            continue
        d = O.build(opt, ang_rr)
        F, M = d["F"], d["M"]
        gF, gM = F.grid(), M.grid()
        res = dict(title=title, link=M.link)
        treeF, treeM = cKDTree(gF["P"]), cKDTree(gM["P"])
        eM, eF, inF_fn = seam_edges(d)
        res["seam_points"] = [len(eM), len(eF)]

        def piece_clear(skin, own_link):
            worst = {}
            for i, T in enumerate(TT):
                Tm = T[own_link] if own_link in T else np.eye(4)
                for n in moving_R + static + left:
                    p = parts[n]
                    if p["link"] == own_link:
                        continue
                    W = world(n, TL0 if p["side"] == "L" else T)
                    c, pr, cnt = slab(skin, to_frame(W, Tm))
                    if cnt == 0:
                        continue
                    key = "static" if n in static else ("other leg" if p["side"] == "L" else p["group"])
                    w = worst.setdefault(n, dict(c=np.inf, prot=0.0, pose=None, group=key))
                    if c < w["c"]:
                        w["c"], w["pose"] = c, names[i]
                    w["prot"] = max(w["prot"], pr)
            return worst
        for tag, skin in (("F", F), ("M", M)):
            w = piece_clear(skin, skin.link)
            moving = {n: v for n, v in w.items() if v["group"] != "static"}
            stat = {n: v for n, v in w.items() if v["group"] == "static"}

            def top(dct, k=4):
                return [dict(part=n, clearance_mm=round(v["c"], 1), pierce_mm=round(v["prot"], 1), pose=v["pose"])
                        for n, v in sorted(dct.items(), key=lambda kv: kv[1]["c"])[:k]]
            res[tag + "_clear_moving"] = top(moving)
            res[tag + "_clear_static"] = top(stat)
            res[tag + "_pierce_max_mm"] = round(max([v["prot"] for v in w.values()] + [0]), 1)
        # ---- seam over the library
        Fe = cKDTree(eF)

        def overlap(Ew):
            s, a, rho = F.coords(Ew)
            inF = inF_fn(Ew, s, a)
            dd = Fe.query(Ew)[0]
            R = F.Rfun(s, a); k = np.sqrt(1 + F.slope(s, a) ** 2)
            return np.where(inF, dd, -dd), (rho - R) / k
        ov0, off0 = overlap(eM)
        rows, ov_all, dn_all = [], [], []
        for i, T in enumerate(TT):
            Ew = eM @ T[M.link][:3, :3].T + T[M.link][:3, 3]
            ov, off = overlap(Ew)
            ovr, dn = ov - ov0, off - off0
            ov_all.append(ovr); dn_all.append(dn)
            rows.append((names[i], float(ovr.min()), float(ovr.max()), float(np.abs(dn).max())))
        ov_all, dn_all = np.array(ov_all), np.array(dn_all)
        need = max(0.0, -float(ov_all.min()))
        butt = np.maximum(0, -ov_all) + np.abs(dn_all)
        seam = dict(
            overlap_needed_mm=round(need, 1), swallow_depth_mm=round(float(max(ov_all.max(), 0) + need), 1),
            retract_max_mm=round(float(-ov_all.min()), 1), slide_in_max_mm=round(float(ov_all.max()), 1),
            normal_step_max_mm=round(float(np.abs(dn_all).max()), 1), normal_step_p95_mm=round(float(np.percentile(np.abs(dn_all), 95)), 1),
            opening_butt_max_mm=round(float(butt.max()), 1), opening_butt_p95_mm=round(float(np.percentile(butt, 95)), 1),
            worst_pose_overlap=min(rows, key=lambda r: r[1])[0], worst_pose_step=max(rows, key=lambda r: r[3])[0])
        yaw_idx = [i for i, q in enumerate(Q) if abs(q["R_hip_yaw"]) > 1]
        pit_idx = [i for i, q in enumerate(Q) if abs(q["R_hip_yaw"]) < 1e-6]
        seam["yaw_poses"] = len(yaw_idx)
        if yaw_idx:
            seam["yaw_poses_step_max_mm"] = round(float(np.abs(dn_all[yaw_idx]).max()), 1)
            seam["yaw_poses_travel_max_mm"] = round(float(np.abs(ov_all[yaw_idx]).max()), 1)
        seam["no_yaw_step_max_mm"] = round(float(np.abs(dn_all[pit_idx]).max()), 1)
        seam["no_yaw_travel_mm"] = round(float(np.abs(ov_all[pit_idx]).max()), 1)
        seam["by_pose"] = [[r[0], round(r[1], 1), round(r[2], 1), round(r[3], 1)] for r in rows]   # name, min / max overlap change, max normal step
        res["seam"] = seam
        # ---- lower edge of M against the thigh frame
        low = gM["edge"][(gM["edge"][:, 2] < 205) & (treeF.query(gM["edge"])[0] > 4.0)]
        if len(low):
            disp = []
            for T in TT:
                rel = np.linalg.inv(T["R_roll_link"]) @ T[M.link]
                disp.append(np.linalg.norm(low @ rel[:3, :3].T + rel[:3, 3] - low, axis=1).max())
            res["lower_edge_vs_thigh_travel_max_mm"] = round(float(max(disp)), 1)
        # ---- M against the other leg's piece and the core shell
        Ml = gM["P"] * [-1, 1, 1]
        dmin, dpose = np.inf, None
        Lk = M.link.replace("R_", "L_")
        for i, T in enumerate(TT):
            Wr = gM["P"][::3] @ T[M.link][:3, :3].T + T[M.link][:3, 3]
            for tag, TLk in (("standing", TL0), ("mirrored", TL[i])):
                Wl = Ml[::3] @ TLk[Lk][:3, :3].T + TLk[Lk][:3, 3]
                dd = cKDTree(Wl).query(Wr)[0].min()
                if dd < dmin:
                    dmin, dpose = dd, f"{names[i]} / left {tag}"
        res["M_vs_other_M_min_mm"] = round(float(dmin), 1); res["M_vs_other_M_pose"] = dpose
        core = np.vstack([parts[n]["mesh"].sample(40000) for n in ("center_front_shell", "center_back_shell")])
        ct = cKDTree(core)
        dm, dp, loc, cnt = np.inf, None, None, 0
        for i, T in enumerate(TT):
            W = gM["P"][::2] @ T[M.link][:3, :3].T + T[M.link][:3, 3]
            dd, _ = ct.query(W)
            if dd.min() < dm:
                dm, dp, loc, cnt = float(dd.min()), names[i], W[dd.argmin()].round(0).tolist(), int((dd < 1.5).sum())
        res["M_vs_core_shell_min_mm"] = round(dm, 1); res["M_vs_core_pose"] = dp; res["M_vs_core_at"] = loc; res["M_vs_core_pts_within_1p5"] = cnt
        # ---- outward excess of the outer face against the current silhouette and the sketch's outer line
        ex = {}
        for tag, skin in (("F", F), ("M", M)):
            g = skin.grid()
            Po = skin.point(g["s"], g["a"], g["R"] + skin.t)
            ex[tag] = dict(x_vs_silhouette=round(float(Po[:, 0].max() - SIL_X), 1), x_vs_sketch=round(float(Po[:, 0].max() - SKETCH_X), 1),
                           front_vs_core=round(float(-Po[:, 1].min() + SIL_FRONT), 1), back_vs_core=round(float(Po[:, 1].max() - SIL_BACK), 1),
                           z_min=round(float(Po[:, 2].min()), 1))
        res["excess"] = ex
        # ---- wall room: standing gap of each piece to what it covers
        room = {}
        Tst = {lk: body.link_T(lk, q0) for lk in links}
        for tag, skin in (("F", F), ("M", M)):
            r = []
            for n in static + moving_R + left:
                c, pr, cnt = slab(skin, to_frame(world(n, TL0 if parts[n]["side"] == "L" else Tst), np.eye(4)))
                if cnt and not (skin.link == parts[n]["link"]):
                    r.append((c, n))
            r.sort()
            room[tag] = [dict(part=n, mm=round(c, 1)) for c, n in r[:5]]
        res["wall_room_standing"] = room
        # ---- what the cradle needs: room inside the fixed piece around the cradle, cells and pitch motor (standing)
        need_rows = {}
        for n in ("combined__stage2_lower_pelvis_battery_cradle", "Honeycomb_Cell_08_Lower_Pelvis_L", "Honeycomb_Cell_09_Lower_Pelvis_R", "R_hip_pitch_ST3025_case"):
            W = parts[n]["pts"]
            s, a, rho = F.coords(W)
            m = F.mask(W, s, a)
            if m.any():
                R = F.Rfun(s[m], a[m]); k = np.sqrt(1 + F.slope(s[m], a[m]) ** 2)
                need_rows[n] = dict(room_min_mm=round(float(((R - rho[m]) / k).min()), 1), pts_in_region=int(m.sum()), pts=len(W))
        cell = parts["Honeycomb_Cell_08_Lower_Pelvis_L"]["mesh"].bounds
        pts = gF["P"]
        sel = (np.abs(pts[:, 0]) <= 11) & (pts[:, 1] >= -29) & (pts[:, 1] <= 41) & (pts[:, 2] < cell[0][2])
        need_rows["floor_under_cell_08"] = (dict(room_mm=round(float(cell[0][2] - pts[sel][:, 2].max()), 1), footprint_covered_pts=int(sel.sum()))
                                            if sel.any() else dict(room_mm=None, note="no skin below the cell footprint (open)"))
        res["cradle_room"] = need_rows
        out[opt] = res
    out = {k: out[k] for k in ["poses", "left_mirror_signs"] + list(O.OPTIONS) if k in out}
    (HERE / "numbers.json").write_text(json.dumps(out, indent=1))
    print("written", HERE / "numbers.json")


if __name__ == "__main__":
    main()
