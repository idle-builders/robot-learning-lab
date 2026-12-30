"""The RS05 leg's foot: main's foot plate and boot (robot/body/leg/foot_plate.py, foot_screws.py, foot_shell.py) round the foot-roll servo as
the RS05 leg has it, turned 180 deg about the vertical through its case (leg_layout.FOOT_TURN).

  plate   the servo's cradle (end block, two walls, sleeves) is main's, turned with the servo; the sole slab, its outline and the two boot bosses
          stay where main has them. Built in the turned frame (main's builder keeps its servo), with the outline and the bosses turned the other
          way, then turned as a whole.
  screws  the four case screws, turned
  boot    main's surface, split, retention and sole; its opening refitted to the ankle Y (MOUTH)"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(p) for p in (HERE, ROOT / "robot/body", ROOT / "robot/body/leg", ROOT / "robot/body/components") if str(p) not in sys.path]
import leg_layout as L  # noqa: E402

C2 = 2.0 * L.FOOT_TURN                                         # p -> C2 - p in (x, y)
# weight pockets in the slab, body frame: main's in the cradle turned with it, one off the end block's root, the toe's as it is
POCKETS = [((62.5, -10.8), 5.0), ((51.0, -1.8), 5.5), ((35.5, 9.7), 7.5), ((44.5, -49.0), 4.0)]


# the boot's opening for the ankle Y (foot_shell.fit_mouth on this leg's ankle link over pitch -25..25 x roll +-20 and the shin's plate and
# drum over pitch -40..30, 2026-12-27; the relief widened to join the main opening)
MOUTH = dict(main=dict(phi_c=110.33, phi_h=68.07, y_c=-4.08, y_h=27.59, m=8.0), relief=dict(phi_c=32.4, phi_h=20.0, y_c=2.75, y_h=15.2, m=4.0), k=12.0, r0=4.0, r1=80.0)
ARM_WAY_R = 12.0                                               # the arms' ends are round, r 11, about the roll axis
CASE_SCREWS = ("B13_front_PA2x6_0", "B13_front_PA2x6_1", "B13_rear_PA2x6_0", "B13_rear_PA2x6_1")     # main's names; turned, `front` is at the back


def turn_T():
    T = np.eye(4)
    T[:2, :2] = -np.eye(2)
    T[:2, 3] = C2
    return T


def _turned_site(s):
    s = copy.deepcopy(s)
    s["x"] = float(C2[0] - s["x"]); s["dir"] = -s["dir"]; s["face_y"] = float(C2[1] - s["face_y"])
    lo, hi = np.array(s["boss_lo"]), np.array(s["boss_hi"])
    a, b = lo.copy(), hi.copy()
    a[:2], b[:2] = C2 - hi[:2], C2 - lo[:2]
    s["boss_lo"], s["boss_hi"] = a.tolist(), b.tolist()
    return s


def plate(level="final"):
    """main's foot.plate parts {name: [solids]} with the cradle turned, R and L."""
    import foot as F
    import foot_plate as FP
    import foot_screws as FSC
    from design_kit import connector as KC
    sk = F._sk("foot.plate")
    turned = lambda p: None if p is None else tuple(float(v) for v in C2 - np.array(p))  # noqa: E731
    keep = FP.OUTLINE, FP.POCKETS
    o = [(turned(p), turned(c)) for p, c in FP.OUTLINE]
    i = next(k for k, (p, c) in enumerate(o) if c is None and abs(p[0] - min(q[0][0] for q in o)) < 1e-6)      # the block starts at the first point's x
    FP.OUTLINE, FP.POCKETS = o[i:] + o[:i], [(turned(c), r) for c, r in POCKETS]
    try:
        r = FSC.build_plate(dict(holes=F._holes(sk["holes"])), sk["sleeve_bounds_mm"], [_turned_site(s) for s in sk["boot_screws"]], level=level)
    finally:
        FP.OUTLINE, FP.POCKETS = keep
    parts = [(FSC.PART, r["part"]), (FSC.SLEEVES, r["sleeves"])] + [(f"{FSC.WASHER_PART}_{k}", w) for k, w in enumerate(r["washers"])]
    parts += [(f"{FSC.INSERT_PART}_{h}", w) for h, w in sorted(r["inserts"].items())]
    # room for the ankle Y's arms and their screw heads round the roll axis
    (ax, az), y0, y1 = L.FOOT["axis"], L.FOOT["horn_y"], L.FOOT["idler_y"]
    way = [KC.cyl((ax, a, az), (ax, b, az), ARM_WAY_R) for a, b in ((y0 - 8.0, y0 + 0.6), (y1 - 0.6, y1 + 8.0))]
    out = {}
    for n, s in F._occ_parts(parts).items():
        T = turn_T()
        if n.startswith("L_"):
            T[0, 3] = -T[0, 3]
        out[n] = [KC.transformed(q, T) for q in s]
        if n[2:] == FSC.PART:
            out[n] = [KC.largest(KC.cut_all(q, way if n[0] == "R" else [KC.mirror_x(w) for w in way])) for q in out[n]]
    return out


def turned(point, side, vector=False):
    """A point (or direction) of main's foot cradle, turned with the servo."""
    c = C2 * [1.0 if side == "R" else -1.0, 1.0]
    return [float(v) + 0.0 for v in np.r_[(0.0 if vector else c) - np.asarray(point[:2], float), point[2]]]


def case_screws():
    """The servo's four case screws a side: main's, placed by hand in its layout, turned with the servo."""
    import trimesh
    out = {}
    for s in "RL":
        T = turn_T()
        T[0, 3] *= 1.0 if s == "R" else -1.0
        for n in CASE_SCREWS:
            z = np.load(ROOT / f"artifacts/robot/body/inputs/parts/{s}_{n}.npz")
            m = trimesh.Trimesh(np.asarray(z["vertices"], float), np.asarray(z["faces"]), process=False)
            out[f"{s}_{n}"] = m.apply_transform(T)
    return out


def boot(level="final"):
    """main's foot.shell parts with the opening for this leg's ankle, the toe part's slide channel cut for this plate."""
    import foot as F
    import foot_shell as FS
    import leg_sweep as W
    FS.ROLL_O, FS.MOUTH = np.array(L.JOINTS["ankle_roll"]), MOUTH
    own = W.mesh(plate(level)[f"R_{FS.PLATE_PART[2:]}"][0])
    install = F._install_shell

    def installed():
        fs = install()
        given = fs.mesh
        fs.mesh = lambda n: own if n == fs.PLATE_PART else given(n)
        return fs
    F._install_shell = installed
    try:
        out = F._build_shell(level)
        import leg_shells as S
        toe = S.K.to_trimesh(S.opened(S.K.to_manifold(out["R_foot_boot_toe"]) - S.box([94.2, 21.5, 12.0], [95.9, 23.5, 14.8])))   # the channel's rear corner ends in a knife edge
        out["R_foot_boot_toe"], out["L_foot_boot_toe"] = toe, S.mirrored(toe)
        return out
    finally:
        F._install_shell = install
