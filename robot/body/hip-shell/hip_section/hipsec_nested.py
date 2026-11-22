"""Nested options O6 / O7 of the hip-section split (T-5hh75w step 1b, drawings and numbers only): the owner's D-12 done with
the seam as a surface of revolution about the YAW axis.

Right side; the left is the mirror. Axes: yaw = vertical through (59, 2); pitch = along x at z 219; C = (59, 2, 219).
The moving piece M rides on the yaw link (turns with yaw only) and holds the pitch motor:
  collar  (yaw surface)   vertical cylinder R = RT about the yaw axis, z Z_B-2 .. Z_B+12; slides in the core's socket
  drum    (pitch surface) the hip drum R(x) = 46 -> 34 about the pitch axis around the motor, z Z_LOW .. Z_B-2,
                          clipped by the yaw surface rho <= Rk(z) (+ wall); slits for the yellow connector cut from the library
  cap     (yaw surface)   the drum's inboard end wall, rho = Rk(z) about the yaw axis (closes the drum against the keel)
The fixed piece F (static):
  socket  (yaw surface)   the core's lower edge: vertical cylinder R = RT + wall + gap about the yaw axis, z Z_B .. Z_B+16
  V / keel (pitch skin)   the V of the sketch, inboard of the yaw surface rho >= Rk(z) + wall + gap
  bore    (yaw surface)   the keel's matching wall rho = Rk + wall + gap, over the angle the cap reaches at yaw +-40
Parameters (5): RT 21, Z_B 254, Rk0 47, cone slope MK (0 / 1.0 per mm below z 209, Z_REF), plus the drum and V of O1 / O2
(R0 46, R1 34, psi_c 160, p 3.4). O6: the keel's edge is a cylinder about the yaw axis. O7: below the cells (z < 209) it is a cone
about the yaw axis that widens toward the crotch (a steeper cone would cut into the cells: the pitch motor end needs 46 from the
yaw axis at z 249 and the cells end at x 11, i.e. 48 from the yaw axis).
"""
import numpy as np

import hipsec_options as O
from hipsec_options import Skin, T_WALL, Z_LOW, X_O, pitch_R, psi

YAW_C = np.array([59.0, 2.0])
YAW = dict(o=np.array([59.0, 2.0, 0.0]), es=np.array([0, 0, 1.0]), e1=np.array([1.0, 0, 0]), e2=np.array([0, -1.0, 0]))
PITCH = O._frame_pitch()
Z_B = 254.0           # the core's lower edge about the yaw axis (belly)
RT = 21.0             # collar radius (yaw-to-pitch link reaches 18.8 from the yaw axis)
GAP = 1.0             # running gap between the sliding walls
Z_REF = 209.0         # the cap is a cylinder of radius RK0 above this height (the cells end at z 209), a cone below it
SLIT_CLEAR = 1.0      # the connector counts as through the skin when it comes within this of the inner face
SLIT_PAD_MM, SLIT_PAD_DEG = 1.5, 3.0
YAW_MAX = 40.0        # library hip yaw
NESTED = ("O6", "O7")
PARAMS = {"O6": dict(RK0=47.0, MK=0.0), "O7": dict(RK0=47.0, MK=1.0)}
TITLES = {
    "O6": "D-12 nested: collar + drum on the yaw link slide in the core's socket and the keel; seams about the YAW axis (cylinder), lower skin about the pitch axis",
    "O7": "Same nesting, V look kept: below the cells (z < 209) the keel's outboard edge is a cone about the YAW axis, widening toward the crotch",
}


def rcap(z, p):
    return p["RK0"] + p["MK"] * np.maximum(Z_REF - np.asarray(z, float), 0.0)


def a_top(R):
    return np.arccos(np.clip((Z_B - 2.0 - 219.0) / R, -1, 1))


def rho_y(P):
    return np.hypot(P[:, 0] - YAW_C[0], P[:, 1] - YAW_C[1])


def rot_yaw(P, deg):
    """P rotated about the vertical yaw axis by deg."""
    t = np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    d = P[:, :2] - YAW_C
    out = P.copy()
    out[:, 0] = YAW_C[0] + c * d[:, 0] - s * d[:, 1]
    out[:, 1] = YAW_C[1] + s * d[:, 0] + c * d[:, 1]
    return out


def const(v):
    return lambda s, a: v + 0.0 * np.asarray(s, float) + 0.0 * np.asarray(a, float)


class Comp:
    """Several Skins (own frame each) that act as one piece."""

    def __init__(self, name, link, pieces):
        self.name, self.link, self.pieces = name, link, pieces

    def grid(self):
        gs = [p.grid() for p in self.pieces]
        return dict(P=np.vstack([g["P"] for g in gs]), edge=np.vstack([g["edge"] for g in gs]))

    def piece(self, name):
        return next(p for p in self.pieces if p.name == name)


def _cross_ok(P, x_min=0.5):
    """inside the hip drum cross-section (the pitch skin's radius at this x), inboard of the outer end."""
    x = P[:, 0]
    R = pitch_R(np.clip(x, 0, X_O))
    return (x >= x_min) & (x <= X_O) & (np.hypot(P[:, 1] - 2.0, P[:, 2] - 219.0) <= R + 0.5)


def build(option, slits=None):
    """-> dict(F=Comp, M=Comp, pairs=[seam pairs], params, slits)."""
    p = PARAMS[option]
    slits = slits or []
    Rk = lambda s, a: rcap(s, p)                     # cap radius as a function of the axial coordinate (z)

    def drum_core(P, s, a):                          # drum region before the slits
        R = pitch_R(s)
        return ((np.abs(a) >= a_top(R)) & (np.abs(a) <= O.a_bot(R)) & (s >= 0) & (s <= X_O)
                & (rho_y(P) <= rcap(P[:, 2], p) + T_WALL))

    def drum_mask(P, s, a):
        m = drum_core(P, s, a)
        for (s1, s2, a1, a2) in slits:
            m &= ~((s >= s1) & (s <= s2) & (a >= a1) & (a <= a2))
        return m

    collar = Skin("collar", "R_yaw_link", Rfun=const(RT), mask=lambda P, s, a: np.ones(len(s), bool), srange=(Z_B - 2.0, Z_B + 12.0), **YAW)
    drum = Skin("drum", "R_yaw_link", Rfun=lambda s, a: pitch_R(s), mask=drum_mask, srange=(0.0, X_O), **PITCH)
    cap = Skin("cap", "R_yaw_link", Rfun=Rk, mask=lambda P, s, a: _cross_ok(P) & (s >= Z_LOW) & (s <= Z_B - 2.0),
               srange=(Z_LOW, Z_B - 2.0), **YAW)
    socket = Skin("socket", "torso", Rfun=const(RT + T_WALL + GAP), mask=lambda P, s, a: np.ones(len(s), bool), srange=(Z_B, Z_B + 16.0), **YAW)

    def keel_mask(P, s, a):
        R = pitch_R(s)
        return ((np.abs(a) >= a_top(R)) & (np.abs(a) <= psi(s)) & (s >= 0) & (s <= X_O)
                & (rho_y(P) >= rcap(P[:, 2], p) + 2 * T_WALL + GAP))

    keel = Skin("V keel", "torso", Rfun=lambda s, a: pitch_R(s), mask=keel_mask, srange=(0.0, X_O), **PITCH)

    def bore_mask(P, s, a):                          # the wall the cap reaches over the yaw range
        ok = np.zeros(len(s), bool)
        for th in np.linspace(-YAW_MAX - 3, YAW_MAX + 3, 13):
            ok |= _cross_ok(rot_yaw(P, th))
        return ok & (s >= Z_LOW) & (s <= Z_B - 2.0)

    bore = Skin("bore", "torso", Rfun=lambda s, a: rcap(s, p) + T_WALL + GAP, mask=bore_mask, srange=(Z_LOW, Z_B - 2.0), **YAW)
    F = Comp("fixed (core socket + V keel + bore)", "torso", [socket, keel, bore])
    M = Comp("moving piece (collar + drum + cap)", "R_yaw_link", [collar, drum, cap])
    return dict(F=F, M=M, params=p, slits=slits, drum_core=drum_core, pairs=None)


# ---------------------------------------------------------------------------------------------------------- seams
def seam_pairs(d):
    """The two sliding seams: [dict(name, F, M, eM, eF, inF)]. The collar tucks into the socket (a ring at the core's lower edge);
    the cap runs along the bore (the curve where the drum's skin meets the yaw wall)."""
    F, M = d["F"], d["M"]
    out = []
    sock, col = F.piece("socket"), M.piece("collar")
    gc, gs = col.grid(), sock.grid()
    aa = np.linspace(-np.pi, np.pi, 720, endpoint=False)
    eF = sock.point(np.full_like(aa, Z_B), aa, sock.Rfun(np.full_like(aa, Z_B), aa))
    eM = gc["edge"][np.abs(gc["edge_s"] - col.srange[1]) < 0.6]
    out.append(dict(name="top seam: collar in core socket (yaw cylinder)", F=sock, M=col, eM=eM, eF=eF,
                    inF=lambda P, s, a: s >= Z_B))
    bore, cap = F.piece("bore"), M.piece("cap")
    gb, gp = bore.grid(), cap.grid()
    eMk = gp["edge"][(gp["edge_s"] > cap.srange[0] + 0.7) & (gp["edge_s"] < cap.srange[1] - 0.7)]
    eFk = gb["edge"][(gb["edge_s"] > bore.srange[0] + 0.7) & (gb["edge_s"] < bore.srange[1] - 0.7)]
    out.append(dict(name="keel seam: cap in keel bore (yaw " + ("cone)" if d["params"]["MK"] else "cylinder)"), F=bore, M=cap, eM=eMk, eF=eFk,
                    inF=lambda P, s, a: bore.mask(P, s, a)))
    return out


def seam_edges_concat(d):
    ps = seam_pairs(d)
    return np.vstack([q["eM"] for q in ps]), np.vstack([q["eF"] for q in ps])


# ---------------------------------------------------------------------------------------------------------- slits
def compute_slits(parts, TT, option):
    """Slits for the yellow pitch-to-roll connector (group 'pitch'): where, over the library poses, it comes within SLIT_CLEAR of
    the drum's inner face inside the drum's region. -> list of (s1, s2, a1, a2) (x range mm, signed angle rad about the pitch axis,
    + = front) and a summary per slit (arc deg, width mm)."""
    drum = build(option)["drum_core"]
    pts = np.vstack([p["pts"] for p in parts.values() if p["side"] == "R" and p["group"] == "pitch"])
    es, e1, e2, o = PITCH["es"], PITCH["e1"], PITCH["e2"], PITCH["o"]
    hs, ha = [], []
    for T in TT:
        rel = np.linalg.inv(T["R_yaw_link"]) @ T["R_pitch_link"]
        W = pts @ rel[:3, :3].T + rel[:3, 3]
        d = W - o
        s, v1, v2 = d @ es, d @ e1, d @ e2
        a, r = np.arctan2(v2, v1), np.hypot(v1, v2)
        # the drum region without the slits, with the radius test: within SLIT_CLEAR of the inner face or beyond
        R = pitch_R(np.clip(s, 0, X_O))
        m = drum(W, s, a) & (r >= R - SLIT_CLEAR)
        hs.append(s[m]); ha.append(a[m])
    s_all, a_all = np.concatenate(hs), np.concatenate(ha)
    slits, info = [], []
    for sign, nm in ((1, "front"), (-1, "back")):
        m = a_all * sign > 0
        if not m.any():
            continue
        s1, s2 = s_all[m].min() - SLIT_PAD_MM, s_all[m].max() + SLIT_PAD_MM
        al = np.sort(a_all[m] * sign)
        a1, a2 = al.min() - np.radians(SLIT_PAD_DEG), al.max() + np.radians(SLIT_PAD_DEG)
        R_mid = float(pitch_R(0.5 * (s1 + s2)))
        a2 = min(a2, float(O.a_bot(R_mid)) + 0.02)         # opens through the drum's lower edge when it reaches it
        slits.append((s1, s2, a1, a2) if sign > 0 else (s1, s2, -a2, -a1))
        info.append(dict(side=nm, x_from=round(float(s1), 1), x_to=round(float(s2), 1), width_mm=round(float(s2 - s1), 1),
                         a_from_deg=round(float(np.degrees(a1)), 1), a_to_deg=round(float(np.degrees(a2)), 1),
                         arc_deg=round(float(np.degrees(a2 - a1)), 1), arc_mm_at_inner_face=round(float((a2 - a1) * R_mid), 1),
                         points_through=int(m.sum())))
    return slits, info


# ---------------------------------------------------------------------------------------------------------- numbers
def comp_slab(comp, P):
    """min clearance, pierce depth (max over the pieces) and point count of P (frame of the piece) against all pieces of comp."""
    import hipsec_measure as MS
    c, pr, n = np.inf, 0.0, 0
    for sk in comp.pieces:
        ci, pi, ni = MS.slab(sk, P)
        if ni:
            c, pr, n = min(c, ci), max(pr, pi), n + ni
    return c, pr, n


def measure(opt, ctx):
    from scipy.spatial import cKDTree
    import hipsec_measure as MS
    parts, TT, TL, TL0, Q, names = ctx["parts"], ctx["TT"], ctx["TL"], ctx["TL0"], ctx["Q"], ctx["names"]
    world, moving_R, static, left = ctx["world"], ctx["moving_R"], ctx["static"], ctx["left"]
    slits, slit_info = compute_slits(parts, TT, opt)
    d = build(opt, slits)
    F, M = d["F"], d["M"]
    res = dict(title=O.OPTIONS[opt], link=M.link, params=d["params"], slits=dict(list=[list(map(float, s)) for s in slits], info=slit_info,
               clearance_mm=SLIT_CLEAR, pad_mm=SLIT_PAD_MM, pad_deg=SLIT_PAD_DEG))
    gF, gM = F.grid(), M.grid()
    # ---- clearance of each piece to the moving and static parts over the library (same rules as O1-O5)
    for tag, comp in (("F", F), ("M", M)):
        worst = {}
        for i, T in enumerate(TT):
            Tm = T[comp.link] if comp.link in T else np.eye(4)
            for n in moving_R + static + left:
                p = parts[n]
                if p["link"] == comp.link:
                    continue
                W = world(n, TL0 if p["side"] == "L" else T)
                c, pr, cnt = comp_slab(comp, MS.to_frame(W, Tm))
                if cnt == 0:
                    continue
                key = "static" if n in static else ("other leg" if p["side"] == "L" else p["group"])
                w = worst.setdefault(n, dict(c=np.inf, prot=0.0, pose=None, group=key))
                if c < w["c"]:
                    w["c"], w["pose"] = c, names[i]
                w["prot"] = max(w["prot"], pr)
        moving = {n: v for n, v in worst.items() if v["group"] != "static"}
        stat = {n: v for n, v in worst.items() if v["group"] == "static"}
        top = lambda dct, k=4: [dict(part=n, clearance_mm=round(v["c"], 1), pierce_mm=round(v["prot"], 1), pose=v["pose"])
                                for n, v in sorted(dct.items(), key=lambda kv: kv[1]["c"])[:k]]
        res[tag + "_clear_moving"], res[tag + "_clear_static"] = top(moving), top(stat)
        res[tag + "_pierce_max_mm"] = round(max([v["prot"] for v in worst.values()] + [0]), 1)
    # ---- seams
    pairs = seam_pairs(d)
    keelV = F.piece("V keel")
    rows_all = {n: [np.inf, -np.inf, 0.0] for n in names}
    seam_out, per_pair = {}, []
    Fe_trees = []
    for pr_ in pairs:
        Fp, Mp, eM, eF, inF = pr_["F"], pr_["M"], pr_["eM"], pr_["eF"], pr_["inF"]
        Fe = cKDTree(eF)

        def overlap(Ew, Fp=Fp, Fe=Fe, inF=inF):
            s, a, rho = Fp.coords(Ew)
            dd = Fe.query(Ew)[0]
            R = Fp.Rfun(s, a)
            k = np.sqrt(1 + Fp.slope(s, a) ** 2)
            return np.where(inF(Ew, s, a), dd, -dd), (rho - R) / k

        def skin_off(Ew):                         # offset from the adjacent V skin (what is seen), pitch-skin frame
            s, a, rho = keelV.coords(Ew)
            return (rho - keelV.Rfun(s, a)) / np.sqrt(1 + keelV.slope(s, a) ** 2)
        ov0, off0 = overlap(eM)
        sk0 = skin_off(eM) if Mp.name == "cap" else np.zeros(len(eM))
        ovs, dns, sks = [], [], []
        for i, T in enumerate(TT):
            Ew = eM @ T[M.link][:3, :3].T + T[M.link][:3, 3]
            ov, off = overlap(Ew)
            sk = (skin_off(Ew) - sk0) if Mp.name == "cap" else np.zeros(len(Ew))
            ovs.append(ov - ov0); dns.append(off - off0); sks.append(sk)
        ovs, dns, sks = np.array(ovs), np.array(dns), np.array(sks)
        need = max(0.0, -float(ovs.min()))
        butt = np.maximum(0, -ovs) + np.abs(dns)
        yaw = [i for i, q in enumerate(Q) if abs(q["R_hip_yaw"]) > 1]
        nyaw = [i for i, q in enumerate(Q) if abs(q["R_hip_yaw"]) < 1e-6]
        nominal = float(ov0.min())
        sd = dict(name=pr_["name"], travel_retract_mm=round(need, 1), travel_slide_in_mm=round(float(max(ovs.max(), 0)), 1),
                  swallow_depth_mm=round(float(max(ovs.max(), 0) + need), 1), nominal_overlap_standing_mm=round(nominal, 1),
                  opening_butt_max_mm=round(float(butt.max()), 1), opening_butt_p95_mm=round(float(np.percentile(butt, 95)), 1),
                  step_seam_surface_max_mm=round(float(np.abs(dns).max()), 2), step_skin_max_mm=round(float(np.abs(sks).max()), 1),
                  step_skin_p95_mm=round(float(np.percentile(np.abs(sks), 95)), 1),
                  no_yaw_travel_mm=round(float(np.abs(ovs[nyaw]).max()), 1), yaw_travel_max_mm=round(float(np.abs(ovs[yaw]).max()), 1),
                  worst_pose_travel=names[int(np.abs(ovs).max(1).argmax())], worst_pose_skin_step=names[int(np.abs(sks).max(1).argmax())])
        per_pair.append(sd)
        for i, n in enumerate(names):
            r = rows_all[n]
            r[0], r[1] = min(r[0], float(ovs[i].min())), max(r[1], float(ovs[i].max()))
            r[2] = max(r[2], float(np.abs(sks[i]).max()))
        seam_out.setdefault("_arrays", []).append((ovs, dns, sks, butt))
    arrs = seam_out.pop("_arrays")
    ovs = np.concatenate([a[0] for a in arrs], 1); sks = np.concatenate([a[2] for a in arrs], 1); butt = np.concatenate([a[3] for a in arrs], 1)
    dns = np.concatenate([a[1] for a in arrs], 1)
    yaw = [i for i, q in enumerate(Q) if abs(q["R_hip_yaw"]) > 1]
    nyaw = [i for i, q in enumerate(Q) if abs(q["R_hip_yaw"]) < 1e-6]
    need = max(0.0, -float(ovs.min()))
    seam = dict(overlap_needed_mm=max(p["travel_retract_mm"] for p in per_pair), swallow_depth_mm=max(p["swallow_depth_mm"] for p in per_pair),
                retract_max_mm=round(need, 1), slide_in_max_mm=round(float(ovs.max()), 1),
                normal_step_max_mm=round(float(np.abs(sks).max()), 1), normal_step_p95_mm=round(float(np.percentile(np.abs(sks), 95)), 1),
                step_seam_surface_max_mm=round(float(np.abs(dns).max()), 2),
                opening_butt_max_mm=round(float(butt.max()), 1), opening_butt_p95_mm=round(float(np.percentile(butt, 95)), 1),
                worst_pose_overlap=names[int(ovs.min(1).argmin())], worst_pose_step=names[int(np.abs(sks).max(1).argmax())],
                yaw_poses=len(yaw), yaw_poses_step_max_mm=round(float(np.abs(sks[yaw]).max()), 1),
                yaw_poses_travel_max_mm=round(float(np.abs(ovs[yaw]).max()), 1),
                no_yaw_step_max_mm=round(float(np.abs(sks[nyaw]).max()), 1), no_yaw_travel_mm=round(float(np.abs(ovs[nyaw]).max()), 1),
                by_pose=[[n, round(rows_all[n][0], 1), round(rows_all[n][1], 1), round(rows_all[n][2], 1)] for n in names],
                pairs=per_pair, nominal_overlap_standing_mm=min(p["nominal_overlap_standing_mm"] for p in per_pair))
    res["seam"] = seam
    res["seam_points"] = [len(seam_edges_concat(d)[0]), len(seam_edges_concat(d)[1])]
    # ---- the drum's lower edge against the thigh frame (travel of the lower edge when the thigh pitches / rolls under it)
    dr = M.piece("drum").grid()
    low = dr["edge"][(dr["edge"][:, 2] < Z_LOW + 7)]
    if len(low):
        disp = []
        for T in TT:
            rel = np.linalg.inv(T["R_roll_link"]) @ T[M.link]
            disp.append(np.linalg.norm(low @ rel[:3, :3].T + rel[:3, 3] - low, axis=1).max())
        res["lower_edge_vs_thigh_travel_max_mm"] = round(float(max(disp)), 1)
    # ---- M against the other leg's piece and the core shell
    Ml = gM["P"] * [-1, 1, 1]
    dmin, dpose, Lk = np.inf, None, M.link.replace("R_", "L_")
    for i, T in enumerate(TT):
        Wr = gM["P"][::3] @ T[M.link][:3, :3].T + T[M.link][:3, 3]
        for tag, TLk in (("standing", TL0), ("mirrored", TL[i])):
            Wl = Ml[::3] @ TLk[Lk][:3, :3].T + TLk[Lk][:3, 3]
            dd = cKDTree(Wl).query(Wr)[0].min()
            if dd < dmin:
                dmin, dpose = dd, f"{names[i]} / left {tag}"
    res["M_vs_other_M_min_mm"], res["M_vs_other_M_pose"] = round(float(dmin), 1), dpose
    core = np.vstack([parts[n]["mesh"].sample(40000) for n in ("center_front_shell", "center_back_shell")])
    ct = cKDTree(core)
    dm, dp, loc, cnt = np.inf, None, None, 0
    for i, T in enumerate(TT):
        W = gM["P"][::2] @ T[M.link][:3, :3].T + T[M.link][:3, 3]
        dd, _ = ct.query(W)
        if dd.min() < dm:
            dm, dp, loc, cnt = float(dd.min()), names[i], W[dd.argmin()].round(0).tolist(), int((dd < 1.5).sum())
    res.update(M_vs_core_shell_min_mm=round(dm, 1), M_vs_core_pose=dp, M_vs_core_at=loc, M_vs_core_pts_within_1p5=cnt)
    # the same against the core re-cut to its new lower edge (only the shell above Z_B stays; today's shells reach down to z 204 / 238)
    ct2 = cKDTree(core[core[:, 2] >= Z_B])
    dm2, dp2 = np.inf, None
    for i, T in enumerate(TT):
        W = gM["P"][::2] @ T[M.link][:3, :3].T + T[M.link][:3, 3]
        dd, _ = ct2.query(W)
        if dd.min() < dm2:
            dm2, dp2 = float(dd.min()), names[i]
    res.update(M_vs_core_above_Z_B_min_mm=round(dm2, 1), M_vs_core_above_Z_B_pose=dp2)
    # ---- outward excess
    ex = {}
    for tag, comp in (("F", F), ("M", M)):
        Pos = np.vstack([sk.point(g["s"], g["a"], g["R"] + sk.t) for sk in comp.pieces for g in [sk.grid()]])
        ex[tag] = dict(x_vs_silhouette=round(float(Pos[:, 0].max() - MS.SIL_X), 1), x_vs_sketch=round(float(Pos[:, 0].max() - MS.SKETCH_X), 1),
                       front_vs_core=round(float(-Pos[:, 1].min() + MS.SIL_FRONT), 1), back_vs_core=round(float(Pos[:, 1].max() - MS.SIL_BACK), 1),
                       z_min=round(float(Pos[:, 2].min()), 1))
    res["excess"] = ex
    # ---- wall room, standing
    q0 = ctx["q0"]
    Tst = {lk: ctx["body"].link_T(lk, q0) for lk in ctx["links"]}
    room = {}
    for tag, comp in (("F", F), ("M", M)):
        r = []
        for n in static + moving_R + left:
            c, pr, cnt = comp_slab(comp, MS.to_frame(world(n, TL0 if parts[n]["side"] == "L" else Tst), np.eye(4)))
            if cnt and comp.link != parts[n]["link"]:
                r.append((c, n))
        r.sort()
        room[tag] = [dict(part=n, mm=round(c, 1)) for c, n in r[:5]]
    res["wall_room_standing"] = room
    # ---- cradle room inside the fixed piece
    need_rows = {}
    for n in ("combined__stage2_lower_pelvis_battery_cradle", "Honeycomb_Cell_08_Lower_Pelvis_L", "Honeycomb_Cell_09_Lower_Pelvis_R", "R_hip_pitch_ST3025_case"):
        W = parts[n]["pts"]
        best, cnt = np.inf, 0
        for sk in [keelV]:
            s, a, rho = sk.coords(W)
            m = sk.mask(W, s, a)
            if m.any():
                R = sk.Rfun(s[m], a[m]); k = np.sqrt(1 + sk.slope(s[m], a[m]) ** 2)
                best, cnt = min(best, float(((R - rho[m]) / k).min())), cnt + int(m.sum())
        if cnt:
            need_rows[n] = dict(room_min_mm=round(best, 1), pts_in_region=cnt, pts=len(W))
    cell = parts["Honeycomb_Cell_08_Lower_Pelvis_L"]["mesh"].bounds
    pts = keelV.grid()["P"]
    sel = (np.abs(pts[:, 0]) <= 11) & (pts[:, 1] >= -29) & (pts[:, 1] <= 41) & (pts[:, 2] < cell[0][2])
    need_rows["floor_under_cell_08"] = (dict(room_mm=round(float(cell[0][2] - pts[sel][:, 2].max()), 1), footprint_covered_pts=int(sel.sum()))
                                        if sel.any() else dict(room_mm=None, note="no skin below the cell footprint (open)"))
    # end room per cell: the cell's right end to the keel's bore wall (it must stay outside the wall: rho_y - R_bore, < 0 = cuts in)
    bore = F.piece("bore")
    for n in ("Honeycomb_Cell_08_Lower_Pelvis_L", "Honeycomb_Cell_09_Lower_Pelvis_R"):
        W = parts[n]["pts"]
        zz = W[:, 2]
        need_rows.setdefault(n, {})["end_room_mm"] = round(float((rho_y(W) - (rcap(zz, d["params"]) + T_WALL + GAP)).min()), 1)
    res["cradle_room"] = need_rows
    return res
