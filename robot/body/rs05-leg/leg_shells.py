"""The RS05 leg's shells: thigh and shin on main's leg surface (robot/body/leg/leg_shell.py: one sweep from hip to foot, the knee seam about
the knee axis; owner 2026-12-04 / 05), refitted to the drums, and main's hip cap (hip-shell, pelvis_form) without its inner tongue.

  surface   leg_shell's sections with STATIONS below (fitted: every own part 0.3 mm + wall inside, the ankle's moving Y 1.5 + wall, the cable
            plugs' allowance + wall), its rim and bottom edges, its knee seam
  motion    what turns past a shell is grown RUN and swept over its range, then cut: the hip Y (hip roll) from the thigh, (hip pitch) from the
            cap, the shin's plate and drum screws (knee) from the thigh, the ankle Y (ankle pitch) from the shin
  halves    split front / back at SPLIT_Y; screwed into M2 x 3 inserts in the connectors (leg_layout.SHELL_SITES):
            a boss from the skin to the connector, a set tube in it, the M2 x 6 head down a well. The shin's back half goes onto the
            plate from outside with one, and onto a tab of the front half on the inner side (TAB)
Booleans are Manifold's on the connectors' own meshes, built here. Built on the right with the cable plugs of both sides kept clear (the left's
lie 16 deg off); the left is the mirror.

    .venv/bin/python -B robot/body/rs05-leg/leg_shells.py [--save DIR]"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import manifold3d as M
import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(p) for p in (HERE, ROOT / "robot/body", ROOT / "robot/body/leg", ROOT / "robot/body/bom", ROOT / "robot/body/components", ROOT / "robot/body/fastening") if str(p) not in sys.path]
import leg_layout as L  # noqa: E402
import leg_sweep as W  # noqa: E402
from design_kit import shell as K  # noqa: E402

WALL, RUN, STATIC = 2.1, 1.5, 0.3
SPLIT_Y, SPLIT_GAP = dict(thigh=6.0, shin=5.0), 0.3
RANGE = dict(hip_roll=(-45, 25), hip_pitch=(-85, 45), knee=(0, 105), ankle_pitch=(-35, 25))      # knee and ankle past main's stops: the leg is built to reach them
BOSS_R, TUBE_R, WELL_R, HEAD_R, HEAD_H = 4.0, 1.75, 2.3, 1.9, 1.3                                # M2: boss, tube outside, head well, ISO 7380-1 head
TUBE, SCREW = L.SHELL_TUBE, L.SHELL_SCREW
# the shin halves' joint on the inner side: a tab on the front half behind the back half's wall, its outer face at x, screw axis at (y, z)
TAB = dict(x=19.3, t=3.5, y=9.0, z=97.0, r=3.4, tube=2.0)
#            name         centre x, y, z       tilt a_out  a_in   b_fr   b_bk   n
STATIONS = (("rim",       (55.0, 6.0, 200.0), 0.0, 17.00, 15.00, 28.60, 30.50, 4.00),
            ("hip",       (55.0, 6.0, 190.0), 0.0, 18.00, 15.00, 28.70, 31.00, 4.00),
            ("S top",     (54.5, 6.0, 178.0), 0.0, 20.16, 21.12, 29.80, 31.99, 2.54),
            ("thigh",     (54.0, 6.0, 160.0), 0.0, 24.72, 33.68, 32.71, 32.31, 3.70),
            ("knee top",  (53.5, 5.0, 140.0), 0.0, 30.60, 38.30, 36.95, 30.53, 2.99),
            ("knee",      (53.3, 4.5, 122.0), 0.0, 33.37, 37.39, 38.10, 29.53, 2.92),
            ("calf",      (53.0, 6.0, 96.0),  0.0, 34.52, 37.30, 36.15, 30.57, 2.82),
            ("ankle",     (53.0, 6.0, 70.0),  0.0, 34.67, 37.74, 34.57, 29.80, 3.68),
            ("ankle low", (53.0, 5.0, 48.0),  0.0, 34.28, 38.30, 32.14, 26.90, 2.49))
# the rim dips at the inner front (-150..-90) where the pelvis comes over it with the hip bent and out (climb step, 2 mm clear)
SEAM = dict(phi_sf=83.5, phi_tf=90.0, phi_sb=-39.0, R_d=20.5, R_s=22.0)
RIM = ((-180, 187), (-150, 180), (-120, 179), (-90, 179), (-60, 181), (-35, 174), (0, 168), (35, 174), (60, 186), (90, 192), (120, 193), (150, 192))
# level at the front, for the bed; the boot's toe part comes up to z 58.3 there at the ankle's corner (-25, -20)
FRONT_Z = 60.6
BOTTOM = ((-180, 66), (-150, 61.5), (-135, 60), (-100, 60), (-50, 60), (0, 60), (15, 60), (60, 61.5), (90, 64), (120, 66), (150, 67))
# ribs behind the thigh's front skin that rest on the knee drum's case in a fall (design kit section 2 rule 7), beside the plug: curved to the drum + L.RIB["gap"]
THIN = 0.42                                                    # half of what `opened` leaves standing: two lines of a 0.4 nozzle
CAP_DRUM_R, HEAD_WAY_R = 24.2, 3.2                              # the cap's opening round the hip drum; room for an M3 head and its key
CAP_TONGUE = ((-50.0, -80.0, 150.0), (35.0, 80.0, 238.0))      # main's cap reaches down the inner thigh here; the hip Y swings through


def surface():
    """leg_shell with this leg's numbers."""
    import leg_shell as LS
    LS.STATIONS, LS.KNEE, LS.WALL, LS.KNEE_SEAM = STATIONS, np.array(L.JOINTS["knee"]), WALL, SEAM
    LS.MEDIAL_SLIM = dict(LS.MEDIAL_SLIM, depth=0.0)
    LS.RIM_C, LS.RIM_Z, LS.BOTTOM_C, LS.BOTTOM_Z = (55.0, 6.0), RIM, (53.0, 5.0), BOTTOM
    return LS


def man(m, faces=None):
    if faces and len(m.faces) > faces:
        m = m.simplify_quadric_decimation(face_count=faces)
    return K.to_manifold(m)


def union(ms):
    return M.Manifold.batch_boolean(list(ms), M.OpType.Add)


def grown(m, by, faces=6000):
    """m grown by `by` all round (a 42-point ball drawn 5 % over, so its flats lie outside)."""
    return man(m, faces).minkowski_sum(K.to_manifold(trimesh.creation.icosphere(subdivisions=1, radius=by * 1.05)))


def swept(m, joint, inverse=False, step=5.0, faces=6000):
    """m grown RUN and turned over the joint's range; inverse: as the joint's own link sees it."""
    g, (lo, hi) = grown(m, RUN, faces), RANGE[joint]
    a = np.linspace(lo, hi, int(np.ceil((hi - lo) / step)) + 1)
    return union(g.transform(W.rot(joint, -q if inverse else q)[:3]) for q in a)


def cyl(p, d, r, a, b, n=48):
    p, d = np.asarray(p, float), np.asarray(d, float)
    return K.to_manifold(trimesh.creation.cylinder(radius=r, segment=[p + d * a, p + d * b], sections=n))


def box(lo, hi):
    return K.to_manifold(trimesh.creation.box(bounds=[lo, hi]))


def halves(m, y):
    b = 400.0
    return m ^ box([-b] * 3, [b, y - 0.5 * SPLIT_GAP, b]), m ^ box([-b, y + 0.5 * SPLIT_GAP, -b], [b] * 3)


def largest(m):
    return max(m.decompose(), key=lambda q: q.volume())


def opened(m, r=THIN):
    """m without what is thinner than 2 r: slivers the cuts leave. Eroded by r, grown back a little further, cut to m, so its surfaces stay."""
    ball = lambda q: K.to_manifold(trimesh.creation.icosphere(subdivisions=1, radius=q))  # noqa: E731
    e = m.simplify(0.02).minkowski_difference(ball(r)).simplify(0.02)
    return clean(largest(m ^ e.minkowski_sum(ball(1.05 * r + 0.1))))


def clean(m):
    """m with its closed cavities filled and without the sliver facets that cross once written in single precision (foot_shell.print_clean)."""
    import foot_shell as FS
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    t = K.to_trimesh(m)
    f, n = np.asarray(t.faces), len(t.vertices)
    lab = connected_components(coo_matrix((np.ones(2 * len(f)), (np.r_[f[:, 0], f[:, 1]], np.r_[f[:, 1], f[:, 2]])), shape=(n, n)), directed=False)[1][f[:, 0]]
    outer = max(np.unique(lab), key=lambda k: trimesh.Trimesh(t.vertices, f[lab == k], process=False).volume)
    t = trimesh.Trimesh(t.vertices, f[lab == outer], process=False)
    t.remove_unreferenced_vertices()
    return largest(K.to_manifold(FS.print_clean(t)))


@lru_cache(None)
def scene(level="final"):
    """{name: mesh} of the leg's own parts (leg_sweep.scene), and the left drums' plugs mirrored to this side."""
    out = {n: m for n, _, m in W.scene(level)}
    for j in L.DRUMS:
        a = out[f"{j} plug"]
        d = L.DRUMS[j]["socket_deg"]
        T = trimesh.transformations.rotation_matrix(np.radians(d["L"] - d["R"]), [1, 0, 0], [0.0, *L.DRUMS[j]["axis"]])
        out[f"{j} plug L"] = a.copy().apply_transform(T)
    return out


def hardware(p, d, tube):
    """(screw, tube) as meshes: the tube stands on the face at p, the head on it."""
    import screw_plan as SP
    p, d = np.asarray(p, float), np.asarray(d, float)
    t = cyl(p, d, TUBE_R, 0.0, tube) - cyl(p, d, 1.05, -1.0, tube + 1.0)
    s = SP.screw_mesh(dict(thread="M2", head_dia_mm=2 * HEAD_R, head_height_mm=HEAD_H, length_mm=SCREW, point_mm=0.5, axis_out=d, opening=p, stack_mm=tube))
    return s, K.to_trimesh(t)


def mounted(half, skin, stage, face, keep_out, boss=BOSS_R):
    """The half with a boss per site from the connector's face to the skin; [(screw, tube)]."""
    sites = L.shell_sites(stage, face)
    for p, d in sites:
        half = half + ((cyl(p, d, boss, 0.0, 60.0) ^ skin) - keep_out)
    for p, d in sites:
        half = half - cyl(p, d, TUBE_R, -1.0, TUBE + 0.01) - cyl(p, d, WELL_R, TUBE, 60.0)
    return half, [hardware(p, d, TUBE) for p, d in sites]


def thigh(level="final"):
    P, LS = scene(level), surface()
    away = union([swept(P["pitch_roll"], "hip_roll", inverse=True), swept(P["pitch_roll screws"], "hip_roll", inverse=True, faces=4000),
                  swept(P["shin"], "knee"), swept(P["shin screws"], "knee", faces=4000)])
    region = LS.thigh_region()
    skin, wall = LS.skin() ^ region, (LS.skin(wall=True) ^ region) - away - grown(P["thigh"], STATIC)
    fr, bk = halves(wall, SPLIT_Y["thigh"])
    drum_stop = cyl((0.0, *L.DRUMS["knee"]["axis"]), (1.0, 0.0, 0.0), L.CASE_R + L.RIB["gap"], 30.0, 80.0, n=96)
    for x in L.RIB["x"]:
        fr = fr + ((box([x - L.RIB["t"] / 2, -60.0, L.RIB["z"][0]], [x + L.RIB["t"] / 2, L.RIB["y"], L.RIB["z"][1]]) - drum_stop) ^ skin)
    fr, hf = mounted(fr, skin, "thigh", "front", away)
    bk, hb = mounted(bk, skin, "thigh", "back", away)
    return dict(front=(opened(fr), hf), back=(opened(bk), hb))


def shin(level="final"):
    P, LS = scene(level), surface()
    away = union([swept(P["ankle"], "ankle_pitch"), swept(P["ankle screws"], "ankle_pitch", faces=4000)])
    region = LS.shin_region()
    skin, wall = (LS.skin() ^ region) - LS.floor_cutter(), ((LS.skin(wall=True) ^ region) - LS.floor_cutter()) - away - grown(P["shin"], STATIC)
    fr, bk = halves(wall, SPLIT_Y["shin"])
    fr = fr.trim_by_plane([0.0, 0.0, 1.0], FRONT_Z)
    fr, hf = mounted(fr, skin, "shin", "front", away)
    bk, hb = mounted(bk, skin, "shin", "out", away)
    # the inner joint: tab on the front half, a boss on the back half standing on it
    t, d = TAB, np.array([-1.0, 0.0, 0.0])
    c = np.array([t["x"], t["y"], t["z"]])
    root = SPLIT_Y["shin"] - 12.0
    tab = cyl(c, d, t["r"], -t["t"], 0.0) + box([t["x"], root, t["z"] - t["r"]], [t["x"] + t["t"], t["y"], t["z"] + t["r"]])
    foot = box([t["x"] - 6.0, root, t["z"] - t["r"]], [t["x"] + 0.5, SPLIT_Y["shin"] - 0.5 * SPLIT_GAP, t["z"] + t["r"]])     # from the front half's wall to the tab
    fr = fr + (tab ^ skin) + (foot ^ skin)
    fr = fr - cyl(c, d, 1.6, -t["t"] - 1.0, 1.0)
    bk = bk + (cyl(c, d, BOSS_R, 0.1, 60.0) ^ skin ^ box([0, SPLIT_Y["shin"] + 0.5 * SPLIT_GAP, 0], [60, 60, 200]))
    bk = bk - cyl(c, d, TUBE_R, -1.0, t["tube"] + 0.01) - cyl(c, d, WELL_R, t["tube"], 60.0)
    hb.append(hardware(c, d, t["tube"]))
    return dict(front=(opened(fr), hf), back=(opened(bk), hb))


def cap_blank(level):
    """main's hip cap (robot/body/hip-shell pelvis_form, the right piece) without its mounts and fins for main's yaw link: (shell, its outer solid)."""
    import hip
    PF = hip.install(level, core=False)
    PF.rs05_cap_field = PF._field_base
    q = PF.pv()
    return tuple(K.to_manifold(PF.mesh_field(f, q, PF.PIECE_BOX, q["GRID_H"], q["PIECE_FACES"])) for f in ("rs05_cap_field", "piece_solid"))


def cap(level="final"):
    """main's hip cap cut to the drum, the grown yaw link and the hip Y's swing; two bosses onto the yaw link's saddle."""
    P = scene(level)
    y, z = L.DRUMS["hip_pitch"]["axis"]
    blank, solid = cap_blank(level)
    yaw, Y = grown(P["hip_yaw"], STATIC, 20000), grown(P["pitch_roll"], STATIC)
    shift = lambda m, d, n, s: [m.translate([float(v) * k * s for v in d]) for k in range(1, n)]  # noqa: E731
    away = union([swept(P["pitch_roll"], "hip_pitch"), swept(P["pitch_roll screws"], "hip_pitch", faces=4000),
                  K.to_manifold(trimesh.creation.cylinder(radius=CAP_DRUM_R, segment=[[20, y, z], [100, y, z]], sections=96)),
                  # the way in: the yaw link comes up through the cap, the drum and the hip Y from outside, the drum's screws and key from inside
                  *shift(yaw, (0, 0, -1), 60, 1.0), *shift(Y, (1, 0, 0), 30, 1.5),
                  *[cyl((L.faces("hip_pitch")[1], *p), (-1, 0, 0), HEAD_WAY_R, 0.0, 60.0) for p in L.terminals("hip_pitch", "back")]])
    c = largest(blank - yaw - grown(P["hip_yaw screws"], STATIC, 4000) - box(*CAP_TONGUE) - away)
    q = L.CAP_RIB
    yx, yy = L.YAW["axis"]
    c = c + (box([yx + q["neck_r"] + q["gap"], yy - q["t"] / 2, q["z"][0]], [90.0, yy + q["t"] / 2, q["z"][1]]) ^ solid)
    solid, hw = solid - away - yaw, []
    for face in ("front", "back"):
        c, h = mounted(c, solid, "hip_yaw", face, away, boss=5.0)
        hw += h
    return opened(c), hw


BUILDS = {"hip-cap": lambda lv: {"hip_cheek_shell": cap(lv)}, "thigh-shell": lambda lv: {f"thigh_shell_{k}": v for k, v in thigh(lv).items()},
          "shin-cover": lambda lv: {f"shin_{k}_hard_cover": v for k, v in shin(lv).items()} | {"insert": shin_insert()}}


def shin_insert():
    """The brass insert of the shin halves' inner joint, in the front half's tab."""
    d, c = np.array([-1.0, 0.0, 0.0]), np.array([TAB["x"], TAB["y"], TAB["z"]])
    return cyl(c, d, 1.6, -3.0, 0.0) - cyl(c, d, 1.567 / 2, -4.0, 1.0)


def mirrored(m):
    m = m.copy(); m.vertices = m.vertices * [-1.0, 1.0, 1.0]; m.invert()
    return m


def build(component, level="final"):
    """{part name: trimesh} of one shell component, R and L: the shells, their tubes and screws, the shin's inner insert."""
    right = {}
    for n, v in BUILDS[component](level).items():
        if n == "insert":
            right["shin_front_hard_cover_insert"] = K.to_trimesh(v); continue
        right[n] = K.to_trimesh(v[0])
        assert len(v[1]) == len(L.shell_screws(n)), n
        right[f"{n}_steel_sleeves"] = trimesh.util.concatenate([t for _, t in v[1]])
        for i, (sc, _) in enumerate(v[1]):
            right[f"{n}_{i}_M2x{SCREW:g}"] = sc
    out = {}
    for n, m in right.items():
        out[f"R_{n}"], out[f"L_{n}"] = m, mirrored(m)
    return out


def check(parts, log=print):
    """Overlaps of the shells (name -> manifold, link) with the leg's parts, standing and over each joint between them."""
    P = scene()
    link = {n: l for n, l, _ in W.scene("draft")}
    link |= {f"{j} plug L": link[f"{j} plug"] for j in L.DRUMS}
    rows = [(n, l, m) for n, (l, m) in parts.items()]
    worst = {}
    for (n1, l1, a) in rows:
        for n2, l2, b in [(n, link[n], K.to_manifold(m)) for n, m in P.items() if n in link] + [r for r in rows if r[0] > n1]:
            i, k = W.CHAIN.index(l1), W.CHAIN.index(l2)
            lo, hi, A, B = (i, k, a, b) if i <= k else (k, i, b, a)
            if hi - lo > 2:
                continue
            js = W.JOINT[lo:hi]
            import itertools
            for q in itertools.product(*[np.unique(np.r_[W.steps(j, dict(W.RANGES["declared"])), 0.0]) for j in js]):
                T = np.eye(4)
                for j, x in zip(js, q):
                    T = T @ W.rot(j, x)
                v = float((A ^ B.transform(T[:3])).volume())
                if v > 0.05 and v > worst.get((n1, n2), (0.0,))[0]:
                    worst[(n1, n2)] = (round(v, 2), dict(zip(js, np.round(q, 0).tolist())))
    for k, v in sorted(worst.items(), key=lambda r: -r[1][0]):
        log(f"  {v[0]:8.1f} mm3  {k[0]} x {k[1]}  at {v[1]}")
    return worst


def main():
    import argparse
    import time
    ap = argparse.ArgumentParser(); ap.add_argument("--save"); ap.add_argument("--no-cap", action="store_true"); a = ap.parse_args()
    t = time.time()
    th, sh = thigh(), shin()
    parts = {"thigh shell front": ("roll", th["front"][0]), "thigh shell back": ("roll", th["back"][0]), "shin cover front": ("shin", sh["front"][0]), "shin cover back": ("shin", sh["back"][0])}
    if not a.no_cap:
        parts["hip cap"] = ("yaw", cap()[0])
    for n, (_, m) in parts.items():
        b = m.bounding_box()
        print(f"{n}: {m.volume() * 1.05e-3:.1f} g ABS, {len(m.decompose())} body, x {b[0]:.1f}..{b[3]:.1f} y {b[1]:.1f}..{b[4]:.1f} z {b[2]:.1f}..{b[5]:.1f}")
        if a.save:
            Path(a.save).mkdir(parents=True, exist_ok=True)
            K.to_trimesh(m).export(Path(a.save) / f"{parts[n][0]}__z{n.replace(' ', '_')}.stl")
    print("overlaps:"); check(parts)
    print(f"{time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
