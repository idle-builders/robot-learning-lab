"""Shoulder roll clevis (owner M-j7z6f9 as scoped 2026-11-20: roll servo only): room for the stage 1 U-yoke.

Stage 1 (R_shoulder_pitch_to_roll_combined, pitch link) should become a U around the roll servo: bar on the inner (-x)
end of the roll case between the pitch main horn (x 82.6) and the case (x 92), arms on both case faces gripping the
roll main horn (+y) and a new roll idler (-y). Before any B-rep is built, this measures the space such a part can use.

  space   free space in the pitch-link frame: torso parts (centre shells, pitch case) swept over R_shoulder_pitch
          (-60..150) and roll-link parts (roll case, upper-arm cover, yaw case + its hardware, cover screws) swept over
          R_shoulder_roll (-15..95), 1 deg steps, 0.5 mm voxels; distances to the swept sets, connectivity between the
          horn side and the idler side, occupancy of the owner's bar box, the material of the torso shells and the cover
          that the U would need, and a labelled figure (.cache/work/shoulder-views/shoulder-clevis-space.png).
          Numbers -> .cache/work/shoulder-clevis/space.json.

  python3 infra/tools/memguard.py --limit-gb 5 --timeout-s 900 -- .venv/bin/python -B robot/body/arm/shoulder_clevis.py space
Every result is a measurement (mm, mm3, %); nothing accepts or rejects.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "robot/body"))
sys.path.insert(0, str(ROOT / "robot/body/bom"))
sys.path.insert(0, str(ROOT / "robot/body/standard-hardware"))
import bom_config as BOM_CONFIG  # noqa: E402
import hardware_set as HS  # noqa: E402  (the body's hardware set: set tube lengths, screw lengths, the M3 washer)
from checks import bodylib as F  # noqa: E402
from design_kit import connector as KC  # noqa: E402

sys.modules.setdefault("shoulder_clevis", sys.modules[__name__])   # stage4_y.py imports this module by name: one copy when run as a script

MANIFEST = ROOT / "artifacts/robot/body/ape-proportions/shell-pass/assembly-parts-roll-flip.json"
WORK = ROOT / ".cache/work/shoulder-clevis"
VIEWS = ROOT / ".cache/work/shoulder-views"
V = 0.5                                             # voxel (mm)
LO, HI = np.array([78.0, -26.0, 328.0]), np.array([122.0, 34.0, 390.0])
ROLL_O = np.array([106.0, 5.05, 360.0])
PITCH_YZ = (9.0, 352.0)
SOCKET_R = 18.8                                      # torso shell cut about the pitch axis (assemble_complete_fdm_body sh_cut)
BAR_BOX = dict(x=(86.0, 90.0), y=(-14.0, -10.0), z=(345.0, 368.0))   # owner sketch: bar between pitch horn and roll case
HORN_SEED, IDLER_SEED = (86.0, 18.0, 352.0), (106.0, -16.0, 352.0)

GROUPS = {   # name: (parts, joint, seen from the pitch link: torso inverse-rotated, roll link forward-rotated)
    "shells": (["center_front_shell", "center_back_shell"], "R_shoulder_pitch", True),
    "pitch_case": (["upper__R_pitch_C047_case"], "R_shoulder_pitch", True),
    "roll_case": (["upper__R_roll_C047_case"], "R_shoulder_roll", False),
    "cover": (["R_upper_arm_hard_cover"], "R_shoulder_roll", False),
    "yaw_and_hardware": (None, "R_shoulder_roll", False),
}


def rotm(axis, deg):
    a = np.asarray(axis, float); a = a / np.linalg.norm(a); t = np.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def part_points(m, solid, crop):
    """Points of a part: a filled voxel cloud for the servo cases, dense surface samples (cropped) for thin shells."""
    if solid:
        from scipy.ndimage import binary_closing, binary_fill_holes
        S = m.sample(800000); l0 = S.min(0) - 1; shp = np.ceil((S.max(0) + 1 - l0) / 0.4).astype(int)
        g = np.zeros(shp, bool); i = np.floor((S - l0) / 0.4).astype(int); g[i[:, 0], i[:, 1], i[:, 2]] = True
        g = binary_fill_holes(binary_closing(g, iterations=1))
        return np.vstack([np.argwhere(g) * 0.4 + l0 + 0.2, S[::4]])
    keep, n = [], int(max(5000, m.area / 0.02))
    while n > 0:
        k = min(n, 500000); n -= k
        P = m.sample(k); keep.append(P[crop(P)])
    return np.vstack(keep)


def swept_grids(man):
    body = F.Body(man)
    J = {j["name"]: j for j in man["joints"]}
    shape = np.ceil((HI - LO) / V).astype(int)
    hw = ["R_upper_arm_shell_front_M3_nut", "R_upper_arm_shell_front_M3x8", "R_upper_arm_shell_rear_M3_nut",
          "R_upper_arm_shell_rear_M3x8", "upper__R_yaw_C047_case"]
    hw += [p["name"] for p in man["parts"] if p["name"].startswith(("upper__R_yaw_case_", "R_yawcase_", "R_shoulder_u_yaw_case_"))]
    out = {}
    for g, (names, jn, inv) in GROUPS.items():
        names = names or hw
        j = J[jn]; o = np.array(j["origin_world_mm"], float); ax = np.array(j["axis_world_neutral"], float)
        k = 0 if inv else 1   # crop along the rotation axis (x for pitch, y for roll)
        crop = lambda P, k=k: (P[:, k] > LO[k] - 1) & (P[:, k] < HI[k] + 1)
        P = np.vstack([part_points(body.mesh(n), "C047_case" in n, crop) for n in names])
        grid = np.zeros(shape, bool)
        for q in np.arange(j["range_deg"][0], j["range_deg"][1] + 0.01, 1.0):
            Q = (P - o) @ rotm(ax, -q if inv else q).T + o
            i = np.floor((Q - LO) / V).astype(int); ok = np.all((i >= 0) & (i < shape), 1); i = i[ok]
            grid[i[:, 0], i[:, 1], i[:, 2]] = True
        out[g] = grid
        print(f"  {g}: {len(P)} points swept over {jn} {j['range_deg']}", flush=True)
    return out


def axes(shape):
    return [LO[i] + V * (np.arange(shape[i]) + 0.5) for i in range(3)]


def vox(p):
    return tuple(np.floor((np.asarray(p) - LO) / V).astype(int))


def space():
    from scipy.ndimage import distance_transform_edt, label
    man = json.loads(MANIFEST.read_text())
    WORK.mkdir(parents=True, exist_ok=True); VIEWS.mkdir(parents=True, exist_ok=True)
    G = swept_grids(man)
    X, Y, Z = axes(G["shells"].shape)
    torso = G["shells"] | G["pitch_case"]
    roll = G["roll_case"] | G["cover"] | G["yaw_and_hardware"]
    rep = dict(manifest=str(MANIFEST.relative_to(ROOT)), voxel_mm=V, step_deg=1.0,
               note="pitch-link frame; torso swept over R_shoulder_pitch -60..150, roll link over R_shoulder_roll -15..95")

    # 1. occupancy of the owner's bar box
    m = np.ix_((X >= BAR_BOX["x"][0]) & (X <= BAR_BOX["x"][1]), (Y >= BAR_BOX["y"][0]) & (Y <= BAR_BOX["y"][1]),
               (Z >= BAR_BOX["z"][0]) & (Z <= BAR_BOX["z"][1]))
    rep["bar_box"] = dict(box_mm=BAR_BOX, occupied_pct={k: round(100 * float(G[k][m].mean()), 1) for k in G})

    # 2. x-extent of the sweeps by y band, z 340..375
    bands = []
    for y0, y1 in ((-14.1, -11.3), (-11.3, -9.8), (-9.8, 0), (0, 10), (10, 22.2), (22.2, 28)):
        mm = np.ix_(X < 104, (Y >= y0) & (Y < y1), (Z >= 340) & (Z <= 375)); Xs = X[X < 104]
        ws, wc = np.argwhere(G["shells"][mm]), np.argwhere(G["roll_case"][mm])
        bands.append(dict(y_mm=[y0, y1], shell_sweep_max_x=round(float(Xs[ws[:, 0]].max()), 1) if len(ws) else None,
                          roll_case_sweep_min_x=round(float(Xs[wc[:, 0]].min()), 1) if len(wc) else None))
    rep["x_extent_by_y"] = bands

    # 3. idler face: free radius about the roll axis before the swept roll-link parts, and which part
    rows = []
    for yv in (-14.5, -15.5, -16.5, -17.5, -18.5):
        j = int(np.argmin(abs(Y - yv))); row = {}
        for ang in range(60, 300, 15):
            a = np.radians(ang)
            for r in np.arange(2, 40, 0.25):
                i, k = vox((ROLL_O[0] + r * np.cos(a), 0, ROLL_O[2] + r * np.sin(a)))[0::2]
                if roll[i, j, k]:
                    row[ang] = (round(float(r), 2), "cover" if G["cover"][i, j, k] else "roll_case" if G["roll_case"][i, j, k] else "yaw/hardware")
                    break
        rows.append(dict(y_mm=yv, first_obstacle_r_mm_by_angle_deg=row))
    rep["idler_face_enclosure"] = rows

    # 4. connectivity horn side <-> idler side, by required free distance, with obstacle sets removed
    conn = {}
    for nm, O in (("all", torso | roll), ("without_cover", torso | G["roll_case"] | G["yaw_and_hardware"]),
                  ("without_torso_shells", G["pitch_case"] | roll),
                  ("without_cover_and_shells", G["pitch_case"] | G["roll_case"] | G["yaw_and_hardware"])):
        d = distance_transform_edt(~O) * V
        res = {}
        for need in (1.0, 1.5, 2.0, 2.5):
            lab, _ = label(d >= need)
            a, b = lab[vox(HORN_SEED)], lab[vox(IDLER_SEED)]
            res[str(need)] = bool(a and a == b)
        conn[nm] = res
        if nm == "without_cover":
            lab, _ = label(d >= 2.0); comp = lab == lab[vox(HORN_SEED)]
            cross = []
            for yv in (-11.0, -10.0):
                j = int(np.argmin(abs(Y - yv)))
                for z0, z1 in ((335, 350), (350, 365), (365, 380), (380, 390)):
                    w = np.argwhere(comp[:, j, (Z >= z0) & (Z < z1)])
                    cross.append(dict(y=yv, z=[z0, z1], x=[round(float(X[w[:, 0]].min()), 1), round(float(X[w[:, 0]].max()), 1)] if len(w) else None,
                                      voxels=int(len(w))))
            rep["crossing_without_cover_free_2mm"] = cross
    rep["horn_to_idler_connected"] = dict(seeds=dict(horn=HORN_SEED, idler=IDLER_SEED), by_free_distance_mm=conn)

    # 5. material the U would need from parts outside the brief (exact mesh containment on a 0.25 mm grid)
    body = F.Body(man); g = 0.25
    gx = np.arange(85, 91, g) + g / 2; gy = np.arange(-25, 45, g) + g / 2; gz = np.arange(320, 390, g) + g / 2
    P = np.stack(np.meshgrid(gx, gy, gz, indexing="ij"), -1).reshape(-1, 3)
    r = np.hypot(P[:, 1] - PITCH_YZ[0], P[:, 2] - PITCH_YZ[1])
    sh = body.mesh("center_front_shell") + body.mesh("center_back_shell")
    rep["torso_shell_socket_relief_mm3"] = {f"r_{SOCKET_R}_to_{ro}": round(float(sh.contains(P[(r > SOCKET_R) & (r < ro) & (P[:, 0] >= 86)]).sum() * g ** 3), 0)
                                            for ro in (24, 26, 28)}
    cv = body.mesh("R_upper_arm_hard_cover")
    gx = np.arange(80, 125, g) + g / 2; gy = np.arange(-19, -12.9, g) + g / 2; gz = np.arange(335, 385, g) + g / 2
    P = np.stack(np.meshgrid(gx, gy, gz, indexing="ij"), -1).reshape(-1, 3)
    dx, dz = P[:, 0] - ROLL_O[0], P[:, 2] - ROLL_O[2]; rr = np.hypot(dx, dz); th = np.degrees(np.arctan2(dz, dx)) % 360
    rep["cover_idler_arm_relief_mm3"] = dict(region="y -19..-13, r 8..21 about the roll axis, cover-frame angles 65..215 deg "
                                                    "(arm at 180 deg +-20 deg, roll -15..95)",
                                             volume=round(float(cv.contains(P[(rr > 8) & (rr < 21) & (th >= 65) & (th <= 215)]).sum() * g ** 3), 0),
                                             cover_volume=round(float(cv.volume), 0))
    (WORK / "space.json").write_text(json.dumps(rep, indent=1) + "\n")
    figure(G, X, Y, Z)
    print(json.dumps({k: rep[k] for k in ("bar_box", "x_extent_by_y", "horn_to_idler_connected", "torso_shell_socket_relief_mm3",
                                          "cover_idler_arm_relief_mm3", "crossing_without_cover_free_2mm")}, indent=1))


def figure(G, X, Y, Z):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle
    col = dict(shells=(0.85, 0.2, 0.2), roll_case=(0.2, 0.35, 0.9), cover=(0.3, 0.8, 0.85), yaw_and_hardware=(0.6, 0.6, 0.6),
               pitch_case=(0.5, 0.2, 0.2))
    lbl = dict(shells="torso shells, swept by pitch -60..150", roll_case="roll case, swept by roll -15..95",
               cover="upper-arm cover, swept by roll", yaw_and_hardware="yaw case + hardware, swept by roll",
               pitch_case="pitch case")
    fig, axs = plt.subplots(1, 4, figsize=(26, 7.5))

    def paint(ax, sl, ext):
        img = np.ones(sl["shells"].shape + (3,))
        for k in ("yaw_and_hardware", "cover", "roll_case", "pitch_case", "shells"):
            img[sl[k]] = col[k]
        ax.imshow(np.transpose(img, (1, 0, 2)), origin="lower", extent=ext, interpolation="nearest")

    for ax, yv, title in ((axs[0], -16.0, "y -16: idler-arm plane (idler face at y -13.3)"),
                          (axs[1], -12.0, "y -12: between roll-case face (y -11.3) and idler arm"),
                          (axs[2], -10.5, "y -10.5: the band the bar must cross")):
        j = int(np.argmin(abs(Y - yv)))
        paint(ax, {k: G[k][:, j, :] for k in G}, [X[0], X[-1], Z[0], Z[-1]])
        ax.add_patch(Rectangle((BAR_BOX["x"][0], BAR_BOX["z"][0]), 4, BAR_BOX["z"][1] - BAR_BOX["z"][0], fill=False, ec="k", lw=2, ls="--"))
        ax.text(BAR_BOX["x"][0] - 1, BAR_BOX["z"][1] + 1.5, "owner bar\nx 86-90", fontsize=9)
        ax.plot(ROLL_O[0], ROLL_O[2], "k+", ms=12); ax.add_patch(Circle((ROLL_O[0], ROLL_O[2]), 9.6, fill=False, ec="k", lw=1))
        ax.text(ROLL_O[0] + 1, ROLL_O[2] + 1, "roll axis\n(idler r 9.6)", fontsize=8)
        ax.set_title(title); ax.set_xlabel("x (mm, +R side)"); ax.set_ylabel("z (mm)"); ax.grid(alpha=0.3)
    ax = axs[3]; i = int(np.argmin(abs(X - 88.0)))
    paint(ax, {k: G[k][i, :, :] for k in G}, [Y[0], Y[-1], Z[0], Z[-1]])
    ax.add_patch(Circle(PITCH_YZ, SOCKET_R, fill=False, ec="y", lw=2)); ax.text(PITCH_YZ[0] - 8, PITCH_YZ[1] + SOCKET_R + 1, "torso socket r 18.8", fontsize=9)
    ax.add_patch(Rectangle((-18.0, BAR_BOX["z"][0]), 45.5, BAR_BOX["z"][1] - BAR_BOX["z"][0], fill=False, ec="k", lw=2, ls="--"))
    ax.text(-18, BAR_BOX["z"][0] - 3.5, "owner bar y -18..27.5 (idler arm .. horn arm)", fontsize=9)
    ax.plot(*PITCH_YZ, "y+", ms=12); ax.plot(ROLL_O[1], ROLL_O[2], "k+", ms=12)
    ax.set_title("x 88: section through the owner bar (y-z)"); ax.set_xlabel("y (mm, -face)"); ax.set_ylabel("z (mm)"); ax.grid(alpha=0.3)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=col[k], label=lbl[k]) for k in ("shells", "pitch_case", "roll_case", "cover", "yaw_and_hardware")],
               loc="lower center", ncol=5, fontsize=10)
    fig.suptitle("Shoulder roll clevis: space for stage 1 in the pitch-link frame (white = free over both full joint ranges)", fontsize=13)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    f = VIEWS / "shoulder-clevis-space.png"
    fig.savefig(f, dpi=80)
    print(f"wrote {f.relative_to(ROOT)}")


# ======================================================================================================================
# build / manifest: the two U's as the owner drew them (2026-11-20, Idle T-2e49mv): "Design the U for the blue and green
# as defined right now and then we look at the actual parts and fix collisions from there." Collisions with the torso
# shells and the upper-arm cover are measured afterwards, not designed around.
#
#   Stage 1 (blue, R_shoulder_pitch_to_roll_combined, pitch link): today's pitch interface (x 82.625..86, 4 sleeves, kept
#     from today's B-rep), a bar along y at x 86..90, and two arms running +x on both roll-servo faces: horn arm on the
#     roll main horn (+y, 4 x M3 horn+y), idler arm on a new roll idler (-y, 4 x M3 idler-y).
#   Stage 2 (green, R_shoulder_roll_to_yaw_combined, roll link), rebuilt from scratch (owner M-s9tnc9: simpler): a U
#     around the roll case's far (+x) end: two arms on the case's y faces (case frame, registered STS3250 transform)
#     clamping it with the far holes only (case+y.3/.4, case-y.3/.4), and as the U's bar one plain plate across the far
#     end face carrying today's yaw case clamp (4 PA2 sites, sleeves, spacers). No ribs / gussets / fillers; the
#     upper-arm cover posts are dropped (cover redesigned with the shell).
#   Roll idler: STS3250 STEP member "idler" (solid 12) placed with the registered roll case transform, on the pitch link.
#
#   .venv/bin/python -B robot/body/arm/shoulder_clevis.py build      (B-rep -> STEP / STL, cad-manifest.json)
#   .venv/bin/python -B robot/body/arm/shoulder_clevis.py manifest   (candidate manifest, screws from screw_plan)
#   .venv/bin/python -B robot/body/arm/shoulder_clevis.py collide    (standing overlaps, mm3 per pair)
#   .venv/bin/python -B robot/body/arm/shoulder_clevis.py views      (the two owner images)
# L side = mirror x -> -x of the R parts.
# ======================================================================================================================
OUT = ROOT / "artifacts/robot/body/arm/shoulder-clevis"
PARTS_DIR = OUT / "parts"
CANDIDATE = OUT / "assembly-parts-shoulder-u.json"
STS_STEP = ROOT / "artifacts/robot/actuators/interfaces/sources/feetech_sts3250.step"
TODAY = "artifacts/cove50-strength/complete-fdm-body-20261106/parts"
S1, S2 = "R_shoulder_pitch_to_roll_combined", "R_shoulder_roll_to_yaw_combined"
IDLER = "upper__R_roll_STS3250_idler"
# The shoulder servos (pitch, roll, yaw; T-rvhrzk 2026-11-28, owner: "the C047 is not used any more"): the body carries
# the Feetech STS3250 (strong tier, ST-3250-C001) as its own STEP members, placed with the transform registered on the old
# C047 meshes of the input manifest (robot/body/fastening/interfaces.py, fit rms 0.04 mm: the two share the case CAD):
# case = the STEP's case solids (exterior 0-2, case screws 3-8); horn = horn (11); shaft = the output shaft (9; 10
# duplicates it) less the horn (the STEP models the horn's spline on the shaft as an 8.2 mm3 overlap), on the horn's link:
# it turns with the horn and takes the rocker screw; idler = idler (12) where the joint uses one (pitch, roll; the yaw
# idler stays in its bag). Every member goes on with its case's transform; horn and idler are turned about the output
# axis to their registered holes.
# The elbow servo (owner 2026-11-30: the Shoulder task swaps it too) goes the same way: its old meshes come from
# robot/body/ape-proportions/elbow_flip.py (turned 180 deg; the rear idler is the pitch C047 idler re-registered there), the
# members are placed with the case transform registered on them, the horn / idler turned to their registered holes; its
# horn hardware (horn screws, washers, rocker screw) moves rigidly with the horn (manifest). Stage 3 / 4 are not rebuilt here.
SERVO_JOINTS = ("pitch", "roll", "yaw", "elbow")
SERVO_MEMBERS = {"case": (0, 1, 2, 3, 4, 5, 6, 7, 8), "horn": (11,), "shaft": (9,), "idler": (12,)}
SHAFT, HORN = 9, 11
OLD_MEMBER = {"case": "C047_case", "horn": "C047_main_horn", "shaft": "C047_main_horn", "idler": "C047_rear_idler"}
SHAFT_ROLE = "servo_output_shaft"   # not a servo role class: the registration fits horns and idlers only


def servo_name(s, j, m):
    return f"upper__{s}{j}_STS3250_{m}"
ROLL_XZ = (106.0, 360.0)

# Stage 1 (body frame, mm)
BAR_X, BAR_Z = (86.0, 90.0), (346.0, 370.0)   # the first straight bar (kept as the reference section: 4 x 24 = 96 mm2)
# Explore D (owner 2026-11-23, "hug tight"): the bar is an arc concentric with the roll axis, so that, turning with the pitch
# link about the roll axis, it sweeps a thin shell of revolution (rho ARC_R .. ARC_R + ARC_T) that a closed cover can hug.
# psi = angle about the roll axis from +z toward +x (deg, body frame at standing). ARC_R = the roll servo case's largest
# distance from the roll axis over the sector the arc sweeps relative to it (psi ARC_PSI[0] - 15 .. ARC_PSI[1] + 95: 14.3 mm)
# + 1.6 running clearance. The arms are fans: the hub disc r HUB_R plus the sector out to the arc's outer radius over ARC_PSI.
ARC_R, ARC_T = 15.9, 2.9               # inner radius, radial thickness (section 2.9 x 37.4 mm arc length = 108 mm2 >= 96); 3.5
                                       # gave a hood 0.6 mm too deep for the torso (pitch servo face x 80.5)
ARC_PSI = (-125.0, 0.0)                # the arc's span about the roll axis (the pitch hub sits at psi -137 .. -75)
HORN_FACE_Y = 23.284                   # outer face of the STS3250 roll horn (= its defined hole openings; the old C047 mesh: 23.68)
HORN_ARM_T = 4.98                      # horn arm 23.284 .. 28.274: stack 4.99 (catalogue sleeve 5.0 less 0.01, so the screw reads 2.51 of 2.5, not 2.49) -> M3x8 engages the horn's 2.5 mm past its point
IDLER_FACE_Y = -13.33                  # idler outer face (official STEP, registered case transform)
IDLER_ARM_T = 3.49                     # idler arm -13.33 .. -16.82: shop sleeve 4.5 x 3.1 x 3.5 less 0.01 (M-stwfam 2026-12-04; was 3.39
                                       # for a 3.4 tube cut): stack 3.495 from the hole opening (-13.325) -> M3x6 engages 2.005 of 2.1
                                       # (1.995 on the bought 3.5); a 3.0 sleeve under a 0.39 counterbore makes M3x6 bottom (2.495).
                                       # Kept (2026-12-06): full 2.1 needs the tip 0.9 past the idler, 0.3 from the roll case behind
                                       # it (1.20 gap); 2.0 of 2.1 leaves the tip short of the idler's back face and 1.2 from the case
# Hardware set (T-nbjes7, owner 2026-12-14): the roll horn and idler arms keep their thickness (stage 4 shares HORN_ARM_T) except
# for a recess in their outer faces as deep as the set tube's recess, so each tube (from the horn / idler face) ends flush with its
# floor: a disc RECESS_DISC_R about the roll axis and a lobe RECESS_LOBE_R round each tube (room for the press tool's 8 mm tip). An
# ISO 7092 M3 washer (3.2 / 6 x 0.5) on the tube, the head on the washer: horn 4 + 0.5 = stack 4.5 (was 4.99: a 4 mm tube alone put
# the M3x8 tip 0.3 mm from the roll case behind the horn, the washer keeps 0.8), idler 3 + 0.5 = 3.5 as before. (Washer counterbores
# r 3.1 left 0.74 mm of wall to the rocker hole and kept the press tip off the tubes; a spot face r 14 over the whole hub took the
# recovery FEM ratio from 1.26 to 1.06, the peak in the thinned fan root.)
ROLL_HORN_TUBE = HS.tube("M3", HORN_ARM_T)    # 4.5 x 3.1 x 4, recess 0.98: the horn arm 4.0 thick in its recess
ROLL_IDLER_TUBE = HS.tube("M3", IDLER_ARM_T)  # 4.5 x 3.1 x 3, recess 0.49: the idler arm 3.0 thick in its recess
M3_WASHER = HS.load()["washers"]["sizes"]["M3"]   # ISO 7092 M3: inner 3.2, outer 6.0, 0.5 thick
RECESS_LOBE_R = 4.15                   # recess lobe round each tube: the press tool's 8 mm tip + 0.15 (4.3 left 1.15 mm to the hub rim)
RECESS_DISC_R = 6.0                    # recess disc about the roll axis joining the lobes (the material between two lobes ends there 1.72
                                       # mm wide; without it the lobes cut 0.3 into the rocker hole in knife edges)
S1_SPOT_R = 0.3                        # the recess rim (convex) and floor corner (concave) rounding
HUB_R = 12.5                           # arm hub about the roll axis: bolt circle r 7 + 5.0 (the press spacer's dia 10 counter face
                                       # round each sleeve lies on the arm's flat face) + 0.5 (its edge rounding); was 12.0
HUB_JOIN_R = 2.0                       # 2D fillet where the arm's hub disc meets the fan
HORN_CENTRE_R = 3.0                    # through hole for the roll rocker screw (M3 button dk 5.7, driven through the horn arm at
                                       # its assembly step): 0.15 radial
IDLER_CENTRE_R, IDLER_POCKET_Y = 3.45, -14.73   # blind pocket over the idler shaft stub (r <= 3.0, to y -14.13): 0.45 mm
                                       # radial, 0.6 axial running clearance (was a r 3.6 through hole: 1.17 mm boss wall to
                                       # the idler sleeves at r 7)
# lead-in on the idler arm's inner face at the hub disc's +x edge: the roll servo slides in along -x and its rear stub (0.8 mm
# proud of the idler face) snaps over the arm. A 42 deg slope (width along x, depth at the edge), outside the idler sleeves'
# dia 10 counter discs (they reach x 117.58 on the stub's path), instead of the edge round that begins square to the stub
IDLER_LEAD_IN, IDLER_LEAD_IN_R = (0.95, 0.85), 0.2   # (width, depth), rounding of its edges (0.3 fails in OCC)
# the roll horn sleeve bores (horizontal) are teardrops toward print up, apex rounded 0.5 (1.28 mm left to the centre hole;
# a roof cut flat read as a floating ceiling); the idler ones stay round (a roof there reaches within 1.0 mm of the idler pocket)
PITCH_BORE_R, PITCH_CENTRE_R = 3.15, 2.95  # pitch-screw washer / head counterbores, rocker-screw head pocket (the head's seat:
                                       # 0.1 radial, 0.03 axial; its roof corner stays sharp on the head, a rounding there read
                                       # 0.82 mm to the counterbore floors). Counterbore 3.35 -> 3.15 (DIN 433 washer r 3.0 + 0.15)
                                       # with the set's 2 mm tubes: their floors at x 84.225 lie beside the rocker pocket's r 2.95
                                       # cylinder (to x 84.30), where 3.35 left a 0.74 mm wall
PITCH_YZ_C = (9.0, 352.0)              # pitch axis (along x); the 4 pitch sleeves sit on r 7 about it
PITCH_TUBE = HS.tube("M3", 2.49)       # set tube 4.5 x 3.1 x 2 for the old 2.49 span (recess 0.49): the counterbore floor
                                       # moves 0.49 toward the horn, the DIN 433 washer and the head with it (stack 2.5: the
                                       # M3x6 tip 0.8 mm from the pitch case, was 1.3)
PITCH_SLEEVE_X = (82.225, 82.225 + PITCH_TUBE["length"])  # entry end on the STS3250 pitch horn face (x 82.222 .. 82.224, not
                                       # quite plane), exit plane = counterbore floor
PITCH_HUB_R = 12.5                     # hub disc about the pitch axis: counterbore r 3.35 at r 7 + 2.15 wall; 1.8 mm clear of
                                       # the horn arm's inner face (13.5 left a 0.8 mm slit to it)
PITCH_HUB_X1 = 91.0                    # hub end face: past the arc's lower end (outer corner x 90.6), so it meets the arc's end
                                       # face at 55 deg (an end at x 90 met the arc's outer face at 31 deg: a knife-edge gap);
                                       # an end past the arc's inner corner (x 92.98, burying it) is not filleted by OCC
PITCH_ROCKER_ROOF_X = (84.30, 84.845)  # rocker-screw head pocket r PITCH_CENTRE_R (bed face .. 84.30; head r 2.85 to x 84.27),
                                       # then a conical roof 22 deg off the bed plane (68 deg overhang, limit 70) into
PITCH_DRIVER_R = 1.6                   # the hex-key channel (blade dia 3.0) to the hollow: the roof's normal reaches the
                                       # counterbore floor corners 1.47 mm off (a flat roof at x 84.6 left 0.69 mm and floated)
PITCH_BED_CHAMFER = 0.25               # 45 deg entry chamfer of the pitch sleeve bores on the bed face (elephant foot)
PITCH_BORE_THROUGH = 5.0               # counterbores and channel end this far past the arc's inner radius (x rx - ARC_R + 5):
                                       # through the arc bar into the hollow over their whole section
# Rounding by construction (design kit, owner 2026-11-29: no sharp edges exposed)
S1_EDGE_R = 0.8                        # convex edges (arm outlines, arc ends, hub rims)
S1_ROOT_R = 1.2                        # arm-to-arc root (2D, in the U section) and the pitch hub's root on the arc
S1_HUB_ROOT_R = 1.2                    # the pitch hub's root on the arc
S1_BAR_EDGE_R = 1.0                    # the arc bar's outer corners (2D, in the U section)
S1_BED_EDGE_R = 0.3                    # the pitch hub's rim on the bed face: within the first layer (no support under it)
S1_HOLE_EXIT_R = 0.5                   # counterbore / channel exits into the hollow and out of the hub's end face (0.3 left
                                       # 0.22 mm2 faces where they cross the hub's root on the arc)
S1_FLOOR_R = 0.3                       # counterbore floor corner (clear of the DIN 433 washer, r 3.0) and pocket floors 0.5
PITCH_SLEEVE = (2.25, 1.55)            # set tube 4.5 x 3.1 x 2 under the pitch horn screws (PITCH_TUBE; was the shop 2.5, M-stwfam)
M3_SLEEVE = (2.25, 1.55)               # shop sleeve 4.5 x 3.1 (r outer, r bore; M-stwfam 2026-12-04, was a 4.5 x 3.3 tube cut); cut = outer radius, as the hip roll-flip
M2_TUBE = HS.load()["tubes"]["sizes"]["M2"]
M2_SLEEVE = (M2_TUBE["outer_dia_mm"] / 2, M2_TUBE["inner_dia_mm"] / 2)   # set tube 3.5 x 2.1 (hardware-set.json; was the shop 3.0 x 2.1,
                                       # M-stwfam 2026-12-04) for the green U's M2 case holes, the roll case spacers too (the tube is the
                                       # spacer); the M2 button head dk 3.8 bears on the ring r 1.05 .. 1.75

# Stage 2 (canonical STS3250 case frame: output axis along +y through (x -25.5, z 0); case x -35.61..9.61, z +-12.36;
# +y face 6.4 at the strips |z| > 7.3, raised panel 7.5 over |z| < 6.7; -y face -25.6, raised panel -27.5 over x -9..4.5,
# |z| < 9; far end face x 9.61, flat over y -25..4, |z| < 10.5)
# The green U is one U section in the case's (x, y) plane (two arms on the case's y faces, the bar = the plate across the
# far end) extruded along z, cut to each arm's side outline in (x, z) and to the plate bottom (the yaw-local plane n
# PLATE_N[0], the bed); every profile is rounded in 2D and the body's remaining edges (all convex) in one fillet call
# before any cut (T-rvhrzk 2026-11-29: rounding by construction, no fillet pass on the finished part).
G_IN = (7.62, -27.62)                  # arm inner faces (+y, -y): 0.12 mm off the raised panels; the case strips (6.40,
                                       # -25.60) under the far holes are reached by a loose steel spacer per screw (ROLL_SPACER)
G_NY_OUT = -31.62                      # -y arm outer face (4.0 thick: sleeve 4.0 + spacer 2.0 = stack 6.0 -> M2x10, 4 mm in the
                                       # case thread as before; owner 2026-12-04: slimmer upper cover, was 6.0 thick with M2x12)
                                       # +y outer face = the rear cover pad plane (shoulder_shells MOUNTS rear boss face, case
                                       # y ~14.39): the cover pad bears on the U's own face, no recess (stack 6.8 + 1.2)
ROLL_SLEEVE_L = (6.0, 4.0)             # +y, -y: set tube 3.5 x 2.1 lengths (hardware set; were the shop 6.5 / 4.0, M-stwfam): the head
                                       # end stays where it was, so the +y tube's clamped end lies 0.8 inside the arm's inner face (was
                                       # 0.3 with the 6.5) and its spacer (2, was 1.5) reaches 0.8 into the r 1.75 bore; stack 8.0 both
                                       # sides, no face moved, the M2x12 / M2x10 where they were
ROLL_SPACER = (2.0, 2.0)               # +y, -y: set tube 3.5 x 2.1 x 2 as the spacer (was the shop 3.0 x 2.1 x 1.5 / 2.0), between the
                                       # tube's inner end and the case strip, 0.02 off it: the -y tube's exit plane is the arm's flat
                                       # inner face (press support), the stack stays steel to the case
G_ROOT_R = (1.0, 1.5)                  # arm-to-plate roots inside the U (+y, -y; 2D, in the U section): +y clears the case's
                                       # end rounding, -y the case face (y -25.6 there) by 0.5. +y 1.2 -> 1.0 (2026-12-16): the
                                       # arm face 0.12 and the plate 0.3 off the raised panel's corner (x 9.31, y 7.5, a near
                                       # square end round) left the 1.2 root in it (0.029 mm3 exact, assembly check); 1.0 clears
                                       # it by 0.035 mm (exact distance; 0.8: 0.092, its p99 stress 0.7 % up in the FEM)
G_TIP_X = -1.5                         # arm tips (case x); the far holes at x 3.5 / 7.25, z +-10.25 keep a dia 10 flat face round them
G_Z_LO = -15.4                         # both arms' and the plate's -z / -v end: 5.15 mm past the far holes (dia 10 press face)
G_NY_Z_HI = 15.6                       # -y arm's +z edge (the cover is >= 3.7 mm off it)
G_ARM_R = 3.0                          # arm tip corner radius (2D)
G_CORNER_R = 1.5                       # corner of the plate top and its +v end (2D); the concave corner where an arm's +z edge meets the plate top is a 3D fillet G_ROOT_R
G_BORE_CLEAR = 0.5                     # the +y arm's slanted +z edge: clearance to the head / driver bore at (v +10.25, w 32.75)
G_EAR_R, G_EAR_JOIN_R = 5.0, 1.5       # -y arm: ear round the front cover mount's axis (the boss r 4.5 reached x -4.3, past
                                       # the tip), its corners and its joins to the tip edge rounded in 2D
G_REAR_EAR_R = 4.5                     # +y arm: disc round the rear cover mount's axis from its boss back face out (the old boss r)
G_PAD_R = 4.5                          # front cover pad: a disc r 4.5 on the -y arm's outer face out to the cover pad plane,
G_PAD_RAMP_R = 1.0                     # its underside (toward the bed) a 45 deg ramp back into the arm (prints without support)
G_EDGE_R, G_BED_R = 0.8, 0.3           # convex edges of the body; edges on the bed (plate bottom, within the first layers)
G_MOUTH_R = 0.3                        # cutter mouths (bores, slots, pockets), sleeve bore ends too (within the press face tolerance)
G_POCKET_R = 0.4                       # inner edges of the nut slots and the yaw pad pocket (the cutters' own edges, filleted)
G_GROOVE_PAST = 1.0                    # the +y arm's head groove runs this far past the arm's inner face (was 0.3: the face clipped
                                       # its end corners' 0.5 rounds, and OCC could not round its mouth; round by design, T-qgkfs4)
G_END_GAP = 0.3                        # plate top = the plane 0.3 mm below the case far end face (x 9.61)
G_END_PLANE = 9.61 + G_END_GAP
# Yaw clamp: today's interface (assemble_complete_fdm_body stage 2). Yaw-local frame: origin YAW_P, v = YAW_V, w = +y (from
# YAW_P), n = YAW_N. 4 M2 sites at v +-10.25, w 8.30 / 32.75: spacers n 16.575 .. 17.575 on the yaw case tabs, the plate's
# sleeves from its bottom (the bed) n 17.575 up, heads on the sleeves in counterbores run up as the driver channels. Yaw case
# top (measured, mesh): n <= 16.6 at the tabs, a raised pad v +-9.13, w 18.11 .. 29.59 to n 18.48, an axis boss r 3.0 at
# (0, 0) to n 19.18.
YAW_P = np.array([127.0, -10.0, 306.0])
YAW_N = np.array([-0.1643989873053573, 0.0, 0.9863939238321437])
YAW_V = np.array([0.9863939238321437, 0.0, 0.1643989873053573])
YAW_SITES = [(u, w) for u in (-10.25, 10.25) for w in (8.30, 32.75)]
# yaw clamp (T-rvhrzk 2026-11-29): sleeve 1.5 (was 3.0: the two heads at v -10.25 stood 0.9 mm into the roll case's far end
# face, 3.6 / 0.7 mm3): spacer 1.0 + sleeve 1.5 = stack 2.5 -> M2x6; head top n 20.375, 0.57 mm under the case end face
# (hardware set, T-nbjes7: the set's shortest tube is 2, so the stack is 3.0 and the head top n 20.875, YAW_SLEEVE_L)
YAW_CASE_N = 16.575                    # the yaw case strip face (n), where the yaw tubes end (were the 1.0 mm spacers)
YAW_SLEEVE = M2_SLEEVE                 # set tube 3.5 x 2.1 (r outer, r bore; was the shop 3.0 x 2.1, M-stwfam 2026-12-04)
YAW_SLEEVE_L = HS.tube("M2", 2.0)["length"]   # set tube 3.5 x 2.1 x 2 (hardware set; the shop 1.5 before, 1.0 before that on a bed
                                       # 0.35 lower, which left the sleeve's bed end 0.35 deep in its bore: the press tool's 8 mm tip
                                       # met the bed ring): head on the tube, tube on the 1.0 spacer, spacer on the yaw case strip
                                       # (stack 3.0: the heads 0.5 higher than with the 1.5, the two under the roll case 0.07 / 0.22
                                       # mm below its far end face; screw_plan then picks M2x8, 4.3 engaged, tip 0.5 off the 4.8
                                       # bottom); ring under the heads (bed .. head pocket floor) 1.98 thick. YAW_SLEEVE_L is the
                                       # tube's depth in the plate (the bore and head pocket follow it); the tube itself is YAW_TUBE
PLATE_N = (17.575, 30.0)               # plate: bottom = the bed; top = the end-face plane
PLATE_BED = PLATE_N[0]                 # the bed, 0.975 clear of the yaw case tabs (n 16.6); the tubes stand 1.0 out of it
                                       # onto the case strip
# hardware set (T-nbjes7): the 1.0 mm measured spacer (3.8 x 2.4, no set item) under each tube is gone; the tube is the set's 3 mm
# M2 tube from YAW_TUBE_GAP off the case strip (as the other case sleeves, SLEEVE_CASE_GAP; flush on it the tube end read 0.035 mm3
# into the case tabs) to the head seat, about 2.0 of it pressed into the plate from the bed and 1.0 standing out of it toward the case
# (pressed to a 1.0 mm stop). The head seats 0.02 higher than on the old tube + spacer (n 19.595), the M2x8 as before; the plate is
# unchanged
YAW_TUBE_GAP = 0.02
YAW_TUBE = HS.tube("M2", PLATE_N[0] + YAW_SLEEVE_L - YAW_CASE_N)
assert YAW_TUBE["recess"] < 1e-6 and YAW_TUBE["pieces"] == 1, YAW_TUBE
YAW_TUBE_N = (YAW_CASE_N + YAW_TUBE_GAP, YAW_CASE_N + YAW_TUBE_GAP + YAW_TUBE["length"])   # tube ends along n (case end, head seat)
PLATE_V_HI = 14.0                      # +v end: 1.5 mm wall around the head pockets at v 10.25 (-v end: G_Z_LO)
POCKET = dict(v=(-9.55, 9.55), w=(17.8, 29.9), n_top=19.0, r=1.5)   # clears the yaw case's raised pad by 0.3..0.5 mm
AXIS_HOLE_R = 3.45                     # centre clearance over the yaw case axis boss (r 3.0)
SLEEVE_BORE_R = YAW_SLEEVE[0]          # bore of the 3.5 x 2.1 yaw tubes
BED_CHAMFER = 0.3                      # 45 deg entry chamfer of the yaw sleeve bores on the bed (elephant foot)
HEAD_POCKET_R = 2.1                    # head counterbore r (M2 ISO 7380 dk 3.8; 2.25 left 1.12 mm to the yaw pad pocket) from the sleeve top - 0.02, run up to n 60 as
                                       # the driver channel too: one bore; floor corner rounded 0.3. Under the case it leaves
                                       # through the plate top; under the +y arm (v -10.25, w 32.75) it runs along the arm's
                                       # inner face as a groove open toward the case (no knife edge where it breaks the face)
HEAD_FLOOR_R = 0.3
YAW_HEAD_K = 1.3                       # M2 ISO 7380 head height (the counterbore runs 0.3 past it)
DRIVER_R = 1.75                        # driver channel above the counterbores (hex 1.3 precision driver swept dia 3.0, tools.json)
POCKET_ROOF_R = 1.0                    # yaw pad pocket roof rounding
TEAR_TIP_R = 0.25                      # teardrop apex rounding (a 0.5 apex reads as a > 1 mm2 flat ceiling over the 6-7 mm bores)
SCREW_BORE_R_M3 = 1.7                  # cover mounts: M3 clearance for the screw tip past the nut
G_EAR_X0, G_EAR_T = -1.5, 2.0         # the ear's outer face 2.0 mm proud of the -y arm's, its 45 deg step from the arm tip (case x
                                       # -1.5): over the nut slot where the pad does not cover it (was -2.0, 0.9 on the 6 mm arm; with
                                       # the 4 mm arm and the 1.5 inset the slot lies 0.1 inside the arm face, and 0.9 left its
                                       # mouths unroundable and a 0.7 mm neck at the pad's edge). 1.4 -> 2.0 with the set's 2 mm
                                       # front tube (T-nbjes7): the nut slot moved 0.5 toward the pad, 0.4 outside the arm face, and
                                       # 1.4 left 0.69 mm over it
G_EAR_UP = 3.0                         # -y arm ear: x .. x_mount - G_EAR_R, z_mount - G_EAR_R .. + G_EAR_R + G_EAR_UP (the nut slot opens
                                       # 20 deg off -x toward +z: walls >= 1.6 beside it)


# B-rep building pieces: design_kit.connector (docs/design/design-kit.md section 3); the names here stay for the
# builders that use them (shoulder_shells.py)
occ_box, occ_cyl, _bool, largest = KC.box, KC.cyl, KC.boolean, KC.largest
transformed, mirror_x, sleeve = KC.transformed, KC.mirror_x, KC.sleeve


def today_step(name):
    from build123d import import_step
    sys.path.insert(0, str(ROOT))
    from infra.storage.blob_store import ensure
    return import_step(str(ensure(ROOT / TODAY / f"{name}.step")))


def registered(man=None):
    """Registered STS3250 instances of the right shoulder (robot/body/fastening/interfaces.py): roll case transform and
    the defined holes of the roll case and roll horn (body frame); idler holes = the definition under the case transform."""
    sys.path.insert(0, str(ROOT / "robot/body/fastening"))
    import interfaces as I
    man = man or json.loads(MANIFEST.read_text())
    need = {"upper__R_roll_C047_case", "upper__R_roll_C047_main_horn"}
    sub = dict(man, parts=[p for p in man["parts"] if p["name"] in need or p.get("motor")])
    iface = I.instances(F.Body(sub), sub)
    row = next(r for r in iface["instances"] if r["part"] == "upper__R_roll_C047_case")
    T = np.array(row["transform"], float); U, _, Vt = np.linalg.svd(T[:3, :3]); T[:3, :3] = U @ Vt
    holes = {h["label"]: h for h in iface["holes"] if h["part"] == "upper__R_roll_C047_case"}
    holes.update({h["label"]: h for h in iface["holes"] if h["part"] == "upper__R_roll_C047_main_horn"})
    defs = json.loads(I.DEFS.read_text())["motors"]["STS3250"]
    for h in defs["mount_holes"]:
        if h["member"] == "idler":
            holes[h["hole_id"]] = dict(label=h["hole_id"], opening=T[:3, :3] @ np.array(h["opening_mm"]) + T[:3, 3],
                                       axis_out=T[:3, :3] @ np.array(h["axis_out"]), thread=h["thread"])
    return T, holes, {r["part"]: {k: r[k] for k in ("fit_rms_mm", "modelled_with", "hole_snap")} for r in iface["instances"] if r["part"] in need}


def _ortho(T):
    T = np.array(T, float); U, _, Vt = np.linalg.svd(T[:3, :3]); T[:3, :3] = U @ Vt
    return T


_REG = {}   # the transforms registered on the old C047 meshes (servo_transforms)


def servo_transforms():
    """{(side, joint, member): 4x4} for the shoulder servos: each member's transform registered on its old C047 mesh in the
    input manifest; the roll idler (none there) and a missing idler take their case's transform."""
    sys.path.insert(0, str(ROOT / "robot/body/fastening"))
    import interfaces as I
    man = json.loads(MANIFEST.read_text())
    old = {f"upper__{s}{j}_{OLD_MEMBER[m]}": (s, j, m) for s in ("R_", "L_") for j in SERVO_JOINTS for m in SERVO_MEMBERS
           if m != "shaft"}
    sub = dict(man, parts=[p for p in man["parts"] if p["name"] in old])
    iface = I.instances(F.Body(sub), sub)
    reg = {old[r["part"]]: _ortho(r["transform"]) for r in iface["instances"] if r["part"] in old}
    _REG.clear(); _REG.update(reg)
    defs = json.loads(I.DEFS.read_text())["motors"]["STS3250"]
    o_c, a_c = (np.array(v, float) for v in defs["output_axis"])
    # every member goes on with its case's transform (the STEP is one consistent servo; the members' own fits may come out
    # mirrored or a few 0.1 mm off and then overlap the case), the horn and idler turned about the output axis to where
    # their registered holes are (the U's sleeve sites were built on those holes)
    T = {}
    for (s, j, m), Tm in reg.items():
        if m != "case":
            continue
        T[(s, j, m)] = Tm
        T[(s, j, "shaft")] = Tm
        for mem in ("horn", "idler"):
            if (s, j, mem) not in reg and not (mem == "idler" and j in ("pitch", "roll")):
                continue
            Tr = reg.get((s, j, mem))
            if Tr is None:
                T[(s, j, mem)] = Tm; continue
            hs = [np.array(h["opening_mm"], float) for h in defs["mount_holes"] if h["member"] == mem]
            want = [Tr[:3, :3] @ h + Tr[:3, 3] for h in hs]
            best = None
            for th in np.arange(0.0, 360.0, 0.05):
                Rz = _axis_rot(o_c, a_c, th)
                Tc = Tm @ Rz
                got = [Tc[:3, :3] @ h + Tc[:3, 3] for h in hs]
                e = sum(min(float(np.linalg.norm(g - w)) for w in want) for g in got)
                if best is None or e < best[0]:
                    best = (e, Tc, th)
            T[(s, j, mem)] = best[1]
    return T


def _axis_rot(o, a, deg):
    """4x4 rotation by deg about the line through o along a."""
    a = a / np.linalg.norm(a); t = np.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    R = np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = o - R @ o
    return M


def build_servos(Ts):
    """STS3250 STEP members placed for every shoulder servo (Ts = servo_transforms()): {(side, joint, member): [solids]}."""
    from build123d import import_step
    sol = import_step(str(STS_STEP)).solids()
    out = {}
    for (s, j, m), T in Ts.items():
        if m == "shaft":   # less the horn as placed (turned to its holes), so the two only touch
            out[(s, j, m)] = [largest(_bool("cut", transformed(sol[SHAFT], T), [transformed(sol[HORN], Ts[(s, j, "horn")])]))]
            continue
        out[(s, j, m)] = [transformed(sol[i], T) for i in SERVO_MEMBERS[m]]
    return out


def sts_case_mesh(T):
    """The STS3250 case solids under T as one mesh (the faces the green U sleeves run on to)."""
    import trimesh
    from build123d import import_step
    sol = import_step(str(STS_STEP)).solids()
    ms = []
    for i in SERVO_MEMBERS["case"]:
        v, f = transformed(sol[i], T).tessellate(0.02, 0.1)
        ms.append(trimesh.Trimesh([(p.X, p.Y, p.Z) for p in v], f))
    return trimesh.util.concatenate(ms)


def pitch_horn_holes(Ts):
    """Body-frame openings of the R pitch horn's 4 defined holes (horn+y.1-4) under its placed transform."""
    sys.path.insert(0, str(ROOT / "robot/body/fastening"))
    import interfaces as I
    T = Ts[("R_", "pitch", "horn")]
    return [T[:3, :3] @ np.array(h["opening_mm"], float) + T[:3, 3]
            for h in json.loads(I.DEFS.read_text())["motors"]["STS3250"]["mount_holes"] if h["member"] == "horn"]


def _prism_z(xy, z0, z1):
    """Solid over the closed (x, y) polygon, z0 .. z1."""
    from build123d import Face, Polyline, Solid, Vector, Wire
    f = Face(Wire(Polyline(*[Vector(x, y, z0) for x, y in xy], close=True).edges()))
    return Solid.extrude(f, Vector(0, 0, z1 - z0))


def build_stage1(holes, pitch_holes):
    """Blue U (pitch link), built from design-kit pieces and rounded while it is built (no fillet pass afterwards):

      U        the arms and the arc bar in one piece: the U section in (rho, y) about the roll axis (idler arm, arc bar
               rho ARC_R .. ARC_R + ARC_T, horn arm), its outer corners and its two roots rounded in 2D, revolved over
               ARC_PSI; the arms' hub discs (r HUB_R about the roll axis, fan to inside the arc) extruded across each arm;
               fused flush, faces unified, every remaining sharp edge (arm outlines, the arc's end faces) filleted in one
               call (all convex)
      pitch    a disc about the pitch axis (horn face .. PITCH_HUB_X1), its two rims rounded in 2D (bed side within the first
      hub      layer), less the roll case's running space (rho < ARC_R: flush with the arc's inner face); fused, its root on
               the arc filleted
      cutters  solids of revolution with rounded floors / roofs: the 4 pitch sleeve bores, their washer / head counterbores
               through the arc into the hollow (floors rounded clear of the washers), the pitch sleeve bores' 45 deg bed
               chamfer, the rocker head pocket with a conical roof into the hex-key channel, the 4 + 4 roll horn (teardrops
               toward print up) / idler set-tube bores, the recesses over them (disc + lobes), the roll rocker hole, a blind
               pocket over the idler stub; the counterbore, channel, rocker-hole and horn-bore exits and the recess rims filleted
    Sharp edges are left on mating faces (sleeve bores, the horn / idler seats) and on the rocker head pocket's roof corner
    (a seat round the head; rounding it thins the wall to the counterbore floors to 0.8 mm)."""
    rx, rz = ROLL_XZ
    hy0, hy1 = HORN_FACE_Y, HORN_FACE_Y + HORN_ARM_T
    iy1, iy0 = IDLER_FACE_Y, IDLER_FACE_Y - IDLER_ARM_T
    ro = ARC_R + ARC_T
    py, pz = PITCH_YZ_C
    x0, xe = PITCH_SLEEVE_X
    x_thru = rx - ARC_R + PITCH_BORE_THROUGH
    # 1. U: section (rho, y) = idler arm + arc bar + horn arm, from rho 2 (inside the hub discs) out to the arc's outer radius
    sec = [(2.0, iy0), (ro, iy0), (ro, hy1), (2.0, hy1), (2.0, hy0), (ARC_R, hy0), (ARC_R, iy1), (2.0, iy1)]
    a0 = np.radians(ARC_PSI[0])
    U = KC.revolved((rx, 0.0, rz), (0, 1, 0), sec, rounds={1: S1_BAR_EDGE_R, 2: S1_BAR_EDGE_R, 5: S1_ROOT_R, 6: S1_ROOT_R},
                    ref=(np.sin(a0), 0.0, np.cos(a0)), angle_deg=ARC_PSI[1] - ARC_PSI[0])
    disc = KC.hub_fan(rx, rz, HUB_R, ARC_R - 0.9, *ARC_PSI, r=2.0, r_inner=HUB_JOIN_R)
    U = KC.unify(largest(_bool("fuse", U, [KC.extrude_y(disc, hy0, hy1), KC.extrude_y(disc, iy0, iy1)])))
    U = KC.round_edges(U, S1_EDGE_R, S1_ROOT_R, what="blue U arms + arc")
    # 2. pitch hub
    L = PITCH_HUB_X1 - x0
    hub = KC.revolved((x0, py, pz), (1, 0, 0), [(0, 0), (PITCH_HUB_R, 0), (PITCH_HUB_R, L), (0, L)],
                      rounds={1: S1_BED_EDGE_R, 2: S1_EDGE_R})
    hub = largest(_bool("cut", hub, [occ_cyl((rx, iy1, rz), (rx, hy0, rz), ARC_R)]))
    body = KC.unify(largest(_bool("fuse", U, [hub])))
    body = KC.round_edges(body, S1_EDGE_R, S1_HUB_ROOT_R, what="blue U pitch hub root")
    # lead-in for the servo's rear stub: a prism along z, its (x, y) triangle run 1 mm past the edge and the face
    lw, ld = IDLER_LEAD_IN
    xt, xb = rx + HUB_R - lw, rx + HUB_R + 1.0
    body = largest(_bool("cut", body, [_prism_z([(xt, iy1), (xb, iy1 - ld * (xb - xt) / lw), (xb, iy1 + 1.0), (xt, iy1 + 1.0)],
                                               rz - HUB_R, rz + HUB_R)]))
    body = KC.round_edges(body, IDLER_LEAD_IN_R, IDLER_LEAD_IN_R, where=lambda m: m[0] > xt - 0.5 and iy0 + 0.9 < m[1] < iy1 + 0.05,
                          what="blue U idler lead-in")
    # 3. cutters
    cut, sleeves, sites = [], [], []
    for o in pitch_holes:     # on the pitch horn's defined holes (r 7 about the pitch axis)
        c = PITCH_SLEEVE[0] + PITCH_BED_CHAMFER + 1.0      # entry chamfer: the cone reaches the bore radius 0.3 above the bed
        cut.append(KC.revolved((x0 - 1.0, o[1], o[2]), (1, 0, 0), [(0, 0), (c, 0), (PITCH_SLEEVE[0], c - PITCH_SLEEVE[0]),
                                                                   (PITCH_SLEEVE[0], xe - x0 + 1.0), (0, xe - x0 + 1.0)]))
        cut.append(KC.revolved((xe, o[1], o[2]), (1, 0, 0), [(0, 0), (PITCH_BORE_R, 0), (PITCH_BORE_R, x_thru - xe), (0, x_thru - xe)],
                               rounds={1: S1_FLOOR_R}))
    # rocker-screw head pocket (the horn is screwed to the servo before the U goes on), conical roof, hex-key channel
    t1, t2, tz = PITCH_ROCKER_ROOF_X[0] - (x0 - 1.0), PITCH_ROCKER_ROOF_X[1] - (x0 - 1.0), x_thru - (x0 - 1.0)
    cut.append(KC.revolved((x0 - 1.0, py, pz), (1, 0, 0), [(0, 0), (PITCH_CENTRE_R, 0), (PITCH_CENTRE_R, t1), (PITCH_DRIVER_R, t2),
                                                           (PITCH_DRIVER_R, tz), (0, tz)], rounds={3: 0.5}))
    # horizontal holes (along y, print up +x): teardrops with the roof toward +x (the rounded apex, r 2.97, stays inside the
    # set tube's 4.5 bore); set tube from the horn / idler face to the recess floor
    tear = lambda o, r: KC.teardrop(o[0], o[2], r, up=(1.0, 0.0), tip_r=0.5)
    th, ti = ROLL_HORN_TUBE["length"], ROLL_IDLER_TUBE["length"]; tw = M3_WASHER["thickness_mm"]
    for k in range(1, 5):
        o = holes[f"STS3250.horn+y.{k}"]["opening"]
        a, b = (o[0], hy0, o[2]), (o[0], hy0 + th, o[2])
        cut.append(KC.extrude_y(tear(o, M3_SLEEVE[0]), hy0 - 1.0, hy0 + th + 1.0))
        sleeves.append(sleeve(a, b, *M3_SLEEVE))
        sites.append(dict(hole=f"STS3250.horn+y.{k}", clamp=a, head_face=(o[0], hy0 + th + tw, o[2]), washer=[b, (o[0], hy0 + th + tw, o[2])]))
        o = holes[f"STS3250.idler-y.{k}"]["opening"]
        a, b = (o[0], iy1, o[2]), (o[0], iy1 - ti, o[2])
        cut.append(occ_cyl((o[0], iy1 + 1.0, o[2]), (o[0], iy1 - ti - 1.0, o[2]), M3_SLEEVE[0]))
        sleeves.append(sleeve(a, b, *M3_SLEEVE))
        sites.append(dict(hole=f"STS3250.idler-y.{k}", clamp=a, head_face=(o[0], iy1 - ti - tw, o[2]), washer=[b, (o[0], iy1 - ti - tw, o[2])]))
    cut.append(occ_cyl((rx, hy0 - 1.0, rz), (rx, hy1 + 1.0, rz), HORN_CENTRE_R))
    for y0_, y1_ in ((hy0 + th, hy1 + 1.0), (iy1 - ti, iy0 - 1.0)):                # the recesses over the set tubes' ends
        cut.append(occ_cyl((rx, y0_, rz), (rx, y1_, rz), RECESS_DISC_R))
        for k in range(1, 5):
            for o in (holes[f"STS3250.horn+y.{k}"]["opening"], holes[f"STS3250.idler-y.{k}"]["opening"]):
                if (o[1] > 0) == (y0_ > 0):
                    cut.append(occ_cyl((o[0], y0_, o[2]), (o[0], y1_, o[2]), RECESS_LOBE_R))
    Ld = (iy1 + 1.0) - IDLER_POCKET_Y
    cut.append(KC.revolved((rx, iy1 + 1.0, rz), (0, -1, 0), [(0, 0), (IDLER_CENTRE_R, 0), (IDLER_CENTRE_R, Ld), (0, Ld)], rounds={2: 0.5}))
    part = largest(_bool("cut", body, cut))
    # 4. the counterbore / channel exits (out of the hub's end face, into the hollow) and the horn hole's outer edge
    horn_o = [holes[f"STS3250.horn+y.{k}"]["opening"] for k in range(1, 5)]   # the teardrop bores' mouths on the recess floor too
    axes = [(np.array([o[1], o[2]]), PITCH_BORE_R) for o in pitch_holes] + [(np.array([py, pz]), PITCH_DRIVER_R)]
    hf = hy0 + th                                                            # the horn arm's recess floor
    idl_o = [holes[f"STS3250.idler-y.{k}"]["opening"] for k in range(1, 5)]
    on_rim = lambda m, oo: (abs(np.hypot(m[0] - rx, m[2] - rz) - RECESS_DISC_R) < 0.05   # noqa: E731
                            or any(abs(np.hypot(m[0] - o[0], m[2] - o[2]) - RECESS_LOBE_R) < 0.05 for o in oo))
    spot = lambda m: ((hf - 0.05 < m[1] < hy1 + 0.05 and on_rim(m, horn_o))           # noqa: E731
                      or (iy0 - 0.05 < m[1] < iy1 - ti + 0.05 and on_rim(m, idl_o)))
    part = _round(part, S1_SPOT_R, None, where=spot, what="blue U recess rims")   # floor corners sharp: a washer seat (OCC did not fillet them)
    exit_edge = lambda m: ((m[0] > xe + 0.5 and min(abs(np.linalg.norm(m[1:] - c) - r) for c, r in axes) < 0.05)
                           or (abs(m[1] - hf) < 0.05 and np.hypot(m[0] - rx, m[2] - rz) < HORN_CENTRE_R + 0.1)
                           or (abs(m[1] - hf) < 0.05 and any(np.hypot(m[0] - o[0], m[2] - o[2]) < 3.5 for o in horn_o)))
    part = KC.round_edges(part, S1_HOLE_EXIT_R, where=exit_edge, what="blue U counterbore exits")
    pitch = []
    for k, o in enumerate(pitch_holes, 1):
        a, b = (x0, o[1], o[2]), (xe, o[1], o[2])
        pitch.append(sleeve(a, b, *PITCH_SLEEVE)); sites.append(dict(hole=f"STS3250.horn+y.{k} (pitch)", clamp=a, head_face=b))
    return part, pitch + sleeves, sites


S3 = "R_upper_arm_yaw_to_elbow_combined"
S4 = "R_forearm_elbow_to_wrist_combined"   # stage 4 (design-kit Y, owner 2026-12-04/05): built by stage4_y.py build_stage4
STAGE4_REPORT = {}
S4_PRINT = "horn cheek's outer face on the bed (layer normal X, up +x R / -x L): robot/body/arm/stage4_y.py (hand servo inline, 2026-12-10)"
S4W = "R_forearm_wrist_block"             # the hand servo's bottom end -> palm (owner 2026-12-09, inline ST3215): stage4_y.py build_wrist_block
S4W_PRINT = "palm face on the bed (layer normal Z, up +z): robot/body/arm/stage4_y.py build_wrist_block"
HORN_R = 10.0                          # STS3250 horn disc radius (STEP solid 11: x -35.5 .. -15.5 about x -25.5)
HORN_SLEEVE_L = 2.49                   # pitch / yaw horn sleeves: 2.5 + DIN 433 washer 0.5 = stack 3.0 -> M3x6 ISO 7380 engages
                                       # the horn's 2.5 mm thread past its 0.5 mm point
HORN_WASHER = (3.0, 1.6, 0.5)          # DIN 433 M3 washer 6 x 3.2 x 0.5 (r outer, r inner, t) on each horn sleeve
HORN_FACE_OFF = 0.005                  # printed faces and sleeve ends stand this far off the STS3250 horn face (its face is
                                       # not quite plane: flush read as 0.7 mm3 of overlap)
# Stage 3 (T-rvhrzk, owner M-n2y24r / M-hxqn3w; spec .cache/work/stage3-spec): an I (the column) between a hub on the yaw
# horn and an inverted U clamping the elbow case. Body frame, R side, mm; t = depth below the yaw horn face.
S3_HUB_R, S3_IN_R = 13.0, 10.5         # hub / column top: outer radius, hollow radius (washers reach r 10.0)
S3_YAW_TUBE = HS.tube("M3", HORN_SLEEVE_L)   # set tube 4.5 x 3.1 x 2 on the yaw horn (hardware set, T-nbjes7; was the shop 2.5)
S3_PLATE_T = HORN_FACE_OFF + S3_YAW_TUBE["length"]   # hub plate t 0.005 .. 2.005: the yaw horn tubes' length, washers on its
                                       # underside (2.495 with the shop 2.5 sleeves: the hollow's roof 0.49 nearer the horn; per-hole
                                       # washer counterbores r 3.05 left a 0.05 mm strip to the roof's r 10.1 round, unmeshable)
S3_BAND_T = 5.0                        # the column meets the hub at this depth
S3_HUB_TOP = 0.4                       # hub top beyond the horn disc (r > HORN_R): 0.4 below the horn face, as today (the yaw
                                       # case's face is 1.7 above the horn face plane beyond r 11: 2.1 mm clear); a pad r HORN_R
                                       # seats on the horn face (HORN_FACE_OFF)
S3_COL = dict(x=(118.9, 153.85), y=(-15.15, 9.0), r=(3.0, 3.0, 8.0, 8.0), z0=255.0)   # column bottom section at the plate
                                       # (2026-12-02: -x+y corner r 7 -> 8, 0.3 mm in at 45 deg: its bottom outline now crosses
                                       # the arm's sloped top at x 120.15, clear of the arm root's 2D round (x 119.23 .. 119.68);
                                       # at r 7 it crossed at 119.73, on the round's tangent line, and the outline stayed sharp.
                                       # r 7.5 .. 8 round clean; 8.5 and up leave the plate's slope edge sharp past the root)
                                       # underside, corner radii -x-y, +x-y, +x+y, -x+y (+y corners > 3 mm: the lower cover).
                                       # Owner M-sxgpsj: flush with the plate on -x / -y, one wall, no rim: on -x the column is
                                       # the wall (the plate's face stays 0.8 mm inside it); on -y it starts 0.8 mm inside the
                                       # plate's face and leans out through it about 2 mm up (the plate's -y face runs on to the cheek)
S3_WALL = 2.5                          # column wall (the hollow is the section offset -2.5, run through the plate)
S3_PLATE = dict(x=(119.2, 156.43), y=(-15.95, 9.95), z=(255.0, 259.76))   # clamp plate; underside 0.13 mm off the case top
S3_LAP = 1.0                           # members sharing an outer face overlap this far (their rounded ends inside each other)
S3_SLOPE = ((149.5, 9.95, 259.76), (156.43, 5.0, 259.76), (156.43, 9.25, 254.4))   # lateral +y corner: one sloped facet
                                       # through the plate's plan chamfer at its top, down the cheek (no ledge) 1.1 mm clear of
                                       # the M2x10_4 sleeve; the lower cover is trimmed locally to clear it (M-5r76hh). Its top
                                       # point at x 149.5 (was 150.5: the facet grazed the cheek's +y pad 0.28 deep at its inner
                                       # face, edges OCC could not round in one call; the wall over the sleeve 0.83 -> 0.86)
S3_RIM_END = 130.0                     # the plate's +y rim (y to S3_PLATE y1) ends at this x (was 128: 3.1 mm of the column's
                                       # straight +y face now lie between its r 8 corner and the rim end, inside the lower cover).
                                       # The rim end's underside edges stay sharp until the fuse: rounded on the plate alone, their
                                       # round met the column's bottom outline tangentially at z 255 and neither could be rounded;
                                       # rounded after the fuse with the column outline they make one convex chain round a step
S3_CHEEK_X = (152.52, 156.43)          # lateral cheek: inner face .. outer face (washer seat, the bed). Hardware set (T-nbjes7):
                                       # the inner face 0.91 nearer the case (was 153.43, the 1.0 loose spacer's end), 0.09 off its
                                       # hole strips (x 152.43; nothing of the case lies beyond x 152.46 outside the panel pocket),
                                       # the pocket as much deeper; a boss there sat 0.2 past the cheek's -y face and crossed the
                                       # plate underside. (At 152.495 the bores' cut on the fused body failed in OCC; 152.52 cuts)
S3_CHEEK_R = 28.0                      # cheek bottom: arc about the elbow axis (CRADLE_RELIEF_R), its corners rounded S3_ARM_R
S3_ARM_R = 3.0
S3_PANEL = dict(x=154.33, y=(-12.24, 6.24), z=249.47, gap=0.1, r=1.0)   # the elbow case's raised -y panel (measured on the
                                       # placed STS3250 case): the cheek's inner face is pocketed 0.1 mm off it
S3_CREASE = (0.75, 1.0)                # column-plate crease (convex, concave; the +y rim is 1.0 .. 1.9 mm); the cheek root 0.75
S3_EDGE_R = 0.4                        # every other edge
S3_ROCKER_TOP = 3.35                   # the rocker bore's teardrop roof cut flat this far from the yaw axis (apex 4.6 left
                                       # 0.23 mm to the -x horn sleeve bore at r 4.75 and opened its counter face; 1.4 mm now)
S3_PAD_R = 5.4                         # press pad (M-evmrv6): the medial arm's outline widened -y to a round pad about its -y
                                       # sleeve, run down to the S3_MED_R arc, 2D-rounded into the profile (the 10 mm counter disc
                                       # flat after the 0.4 edge rounds on that side; the +y sleeve's outline is held by the lower
                                       # cover, the bottom by S3_MED_R; on the lateral cheek the pad's join met the plate's -y face
                                       # between the plate underside and top and OCC left 5 join edges sharp: not padded)
S3_PAD_PLUS = {"STS3250.case-y.3": S3_PAD_R, "STS3250.case+y.3": S3_PAD_R + 0.2, "STS3250.case+y.4": BOM_CONFIG.value("shoulder-clevis", "S3_MED_NY_PAD_R_MM")}
                                       # (2026-12-02, the lateral -y sleeve: a round pad in the cheek profile broke the cutter
                                       # boolean after the joins; a pad over the cheek's outer 1.5 mm only does not help: the
                                       # counter disc lies on the cheek's inner face x S3_CHEEK_X[0]. Left at 74 % support)
                                       # M-vwmywq: round flat pads about the +y sleeves (lateral, medial), added to the cheek / arm
                                       # profile as circles (no run down; the medial one 0.2 larger so the arm's +y bottom corner,
                                       # 5.45 from it, lies inside); the medial -y pad (case+y.4) is
                                       # smaller so it keeps 0.3 mm to the lower cover
S3_PAD_ARC_R = 25.3                    # medial pads are kept down to this radius about the elbow axis (the arm's S3_MED_R arc relief
                                       # bites round them): in x 116.3 .. 119.6 stage 4 stays within r 20.3 at +-40 deg of the
                                       # vertical over the elbow range 0 .. 95 deg (either sense); the pads span +-10 .. 30 deg
S3_ROCKER_R = 3.25                     # yaw rocker M3x6 head (dk 5.7) passes clear through the hub plate (never clamped)
S3_ELBOW = ("STS3250.case-y.4", "STS3250.case-y.3")   # the case -y upper pair (y -13.25 / 7.25, z 252.51; M2x10_2 / _4)
S3_SPACER = (152.43, 153.43)           # the old 1.0 gap between the case face and the cheek's inner face (a loose spacer filled it
                                       # until the hardware set; now the cheek, S3_CHEEK_X); the case faces are measured from x 153.43
# Shop sizes (owner 2026-12-04 M-stwfam: every sleeve, spacer and washer a size a shop sells; robot/body/fastening/shop_sleeves.py,
# robot/body/checks/data/shop_sleeves.json). Stage 3's M2 sleeves the narrow shop 3.0 x 2.1 (were 3.2 x 2.2 tube cuts: bores
# r 1.60 -> 1.50, no face moved), its M2 spacers shop 3.0 x 2.1 x 1.0 (lateral was a measured 3.8/2.4 x 1.0, medial a 1.175 tube
# cut), the lateral washers DIN 433 M2 2.2/4.5 x 0.3 (were a measured 2.2/3.8 x 0.5), the yaw horn sleeves 4.5 x 3.1 x 2.5 (the
# bore was declared 3.3; cut unchanged)
# Hardware set (T-nbjes7, owner 2026-12-14): the elbow case M2 tubes are the set's 3.5 x 2.1 (bores r 1.50 -> 1.75) and the
# set's shortest tube is 2 mm, too long for the 1.0 mm case gap a loose spacer filled (it rides up on the case's holes and
# cannot pass the bore): the gap is now printed, the cheek's inner face (S3_CHEEK_X) and a boss r S3_BOSS_R round each case hole
# on the medial arm's inner face to S3_BOSS_GAP off the case face, and one 4 mm tube runs from the case face (SLEEVE_CASE_GAP
# off it) to the head
# (lateral: through the cheek to its bed face, stack 4.3 with the washer as before; medial: to the arm's outer face, which moves
# 0.5 out, S3_MED_X). The yaw horn sleeves are the set's 2 mm tube (S3_YAW_TUBE): the hub plate is 2.0 thick (S3_PLATE_T),
# the washer and head 0.49 nearer the horn, as the blue U's pitch hub (stack 3.0 -> 2.5, M3x6 kept)
S3_M2 = M2_SLEEVE                      # set tube 3.5 x 2.1 (r outer = bore cut, r bore)
S3_M2_OD = 2 * M2_SLEEVE[0]
S3_ELBOW_TUBE = 4.0                    # the case M2 tube length (lateral and medial): hardware set 3.5 x 2.1 x 4
S3_BOSS_ROOT_R, S3_BOSS_CORNER_R = 0.25, 0.5   # round by design (T-gjdf2a): the bosses' roots (one call; 0.3 and up failed next to
                                       # the pads' 0.4 rounds) and their outline's corners (2D)
S3_BOSS_INSET = 0.7                    # the bosses stay this far inside the medial arm's (y, z) outline (until 2026-12-21 they stood up
                                       # to 1.2 mm past its flat +-y sides, y1 + 1 / y0 - 1, their back faces exposed and left sharp)
S3_BOSS_R, S3_BOSS_GAP = 4.6, 0.05     # the medial bosses filling the case gap: radius (4.9 until 2026-12-21: 0.4-0.7 from the pads'
                                       # rounded rims left no room for a root round; round by design, T-gjdf2a) (inside the arm's r 5.3 / 5.6 press pads; the
                                       # press counter face is the boss face, flat: at r 2.9 the arm face 1.17 behind it read 80 %
                                       # support), face off the case; cut S3_MED_PANEL["gap"] clear of the case's raised panel
S3_MED_PANEL = dict(y=(-10.0, 4.0), gap=0.15)   # the elbow case's raised +y panel (x 119.33, y -9.5 .. 3.5, z 230 .. 254.9; its
                                       # base round reaches y -9.99 / 4.01 on the case mesh: clipped at -9.6 / 3.6 the bosses read
                                       # 4.7 mm3 into it)
S3_M3_SLEEVE = (2.25, 1.55)            # set tube 4.5 x 3.1 on the yaw horn
S3_WASHER = (2.25, 1.1, 0.3)           # ISO 7092 M2 washer 2.2 / 4.5 x 0.3 (r outer, r inner, t) on the cheek's bed face
SHOP_M2_SLEEVE = "https://www.ebay.de/itm/356750362408"
SHOP_M2_WASHER = "hardware set hw:M2-washer-ISO-7092"
# Stage 3 medial fork arm (owner M-heceae: a Y, the U grips the elbow case from both sides; design kit 2 + 2): the clamp's
# inverted U carries it as its medial leg, mirroring the lateral cheek. The case face there is x 120.43 at the holes, its raised
# panel x 119.33 (y -9.5 .. 3.5, z 230 .. 254.9): the arm's inner face stands 0.1 off the panel.
S3_MED = ("STS3250.case+y.4", "STS3250.case+y.3")    # the case +y pair (y -13.25 / 7.25, z 248.76): M2 into aluminium
S3_MED_X = (116.40, 119.23)            # arm outer face (screw head seat; the top in print, up -x) .. inner face (panel + 0.1);
                                       # hardware set (T-nbjes7): 0.5 out from 116.90 so the 4 mm tube from the case ends flush
                                       # with it (0.005 under), the heads 0.5 further out;
                                       # 2026-12-06: 0.27 in from 116.63 so the 2.5 shop sleeve ends 0 to 0.01 under the face (at
                                       # 116.905 one span read under 2.5 and took a 2.0 sleeve 0.5 down; was 0.275
                                       # down a r 2.1 counterbore the press tool's 8 mm tip could not enter, 7.8 mm3); the bore then
                                       # takes a plain entry chamfer (a counterbore under the chamfer depth left a 0.6 mm ledge);
                                       # the head stack (head on the sleeve end) is unchanged
S3_MED_R = 27.5                        # arm bottom: arc about the elbow axis, 1.66 mm of wall under the sleeves (they sit 3.75
                                       # lower than the lateral pair), corners rounded S3_ARM_R in 2D
S3_MED_TOP = [(-1.0, 259.76), (9.0932, 252.135), (9.95, 249.77)]
                                       # (the slope now runs on to the cover edge (8.2, 254.6) .. (9.95, 249.77), only removing
                                       # material: the 0.4 notch flat (5.83 .. 8.2 at z 254.6) was cut to a 0.1 mm sliver face
                                       # by the S3_ARM_R corner)
                                       # the arm's side profile top in (y, z): flush with the plate top to y -1.0, sloped down
                                       # through the plate underside at y 5.3 (1.2 past where the column's r 7 corner crosses the
                                       # arm's inner face, y 4.1: closer, the shallow meeting left edges OCC could not round) to
                                       # on to the lower cover's edge (below), then the +y edge down along the cover
S3_MED_ROOT = (1.5, 0.45)              # the arm's stub over the plate underside (x past its inner face) and its root (2D): kept
                                       # under 0.5 so the root stays clear of the column's r 7 corner past the slope (x 119.73)
S3_MED_TOP_R = 0.5                     # concave 2D corners (the press pad's join to the -y edge)
# medial tubes: the set tube (hardware_set.tube) that fills case face (less SLEEVE_CASE_GAP) .. arm face: 4 mm, flush (recess 0.005);
# the head seats on the tube end, in a counterbore that deep only if the recess passes the entry chamfer. The tube runs through
# the boss (S3_BOSS_R, arm inner face x 119.23 .. S3_BOSS_GAP off the case), so the stack is steel head to case (until the
# hardware set: a 2.5 shop sleeve on a loose 1.0 spacer, x 116.905 .. 120.405)
S3_MED_CBORE_R = 2.1                   # head counterbore, used only while the sleeve sits deeper than the chamfer (dia 3.8 head 0.2 clear), floor flush with the sleeve end, 45 deg entry
S3_MED_CBORE_CH = 0.15                 # chamfer on the press face
S3_FOOT = dict(y=(-8.75, -3.75), z_top=270.5, x_tab=153.5, x_col=147.0, z_bridge=267.0, r=1.5, r_in=1.0)
                                       # bed foot: an L 5 mm wide (y): a tab standing on the plate top at the bed face (x_tab ..
                                       # the bed face, x S3_PLATE x1) up to z_top, and a bridge from it into the column wall (x_col,
                                       # the column's face is x 148.6 .. 147.6 at z 267 .. 270.5) over z_bridge .. z_top; its outer
                                       # top corner r, its inner corner r_in (2D). Printed up -x the bed was the cheek's outer face
                                       # alone (273 mm2, z .. 259.76) and the centre of mass (y -6.2, z 266.7) stood 7.2 mm outside
                                       # its hull above it: the tab's end takes the contact up to z 270. The bridge ties the tab to
                                       # the column (a free tab is a dead-end load-path branch); the tab stays 2 mm off the column
                                       # down to the plate, where a rib joined along the column's crease left its joins unroundable
                                       # in OCC. Under the lower cover (its wall x >= 159.4 over y -9 .. -3, its lid z >= 272.7
                                       # there), so it is not seen; the cover goes on along -z from above it
STAGE3_REPORT = {}


def build_stage3(Ts):
    """Stage 3 (upper arm: yaw horn -> elbow case), rebuilt from design-kit pieces and rounded while it is built:

      hub and  one smooth loft from the rounded-rectangle bottom section (S3_COL, 1 mm inside the plate) through the
      column   circle r S3_HUB_R at S3_BAND_T (normal to the yaw axis) to the same circle at the horn face, top rim rounded
      plate    the plan (x, y) as a 2D-rounded sketch (from inside the arm to inside the cheek, the +y rim ending at x 128,
               a medial tongue cut to the arm's slope bridging the arm and the bowed column face) extruded z S3_PLATE, the
               lateral corner facet S3_SLOPE cut, rounded S3_EDGE_R as a prism
      cheek    the (y, z) side profile (plate top .. the r S3_CHEEK_R arc about the elbow axis, corners S3_ARM_R in 2D)
               extruded over S3_CHEEK_X (inner face S3_BOSS_GAP off the case's hole strips), the facet and the panel pocket
               (rounded floor) cut, rounded as a prism
      arm      the (y, z) side profile (top flush with the plate to S3_MED_TOP, sloped down to under the plate, the +y edge
               along the lower cover, the r S3_MED_R arc) extruded over S3_MED_X plus a stub over the plate underside, kept to
               its (x, z) section (root S3_MED_ROOT in 2D), the case-hole bosses as the cheek's, rounded as one piece
      hollow   the column section offset -S3_WALL, from below the plate through r S3_IN_R at S3_BAND_T to the hub plate's
               underside (its rim rounded): the screw heads go in from below
    fused flush (members sharing an outer face overlap S3_LAP with identical rounds), hollowed; then only the joins rounded:
    the column-plate crease S3_CREASE, the column's other creases, the cheek root, what the joins left (S3_EDGE_R); then the
    cutters: the 4 yaw horn tube bores
    and the rocker bore (teardrops, apex toward print up -x), the 2 elbow case sleeve bores along x (vertical in print,
    45 deg entry chamfer on the bed face x S3_CHEEK_X[1]) and the 2 medial ones (chamfer on x S3_MED_X[0]); the rocker bore's underside mouth filleted G_MOUTH_R, sleeve
    seats sharp. Returns (part, sleeves, sites, spacers); spacers is empty since the bosses (hardware set)."""
    import build123d as bd
    sys.path.insert(0, str(ROOT / "robot/body/fastening"))
    import interfaces as I
    defs = json.loads(I.DEFS.read_text())["motors"]["STS3250"]
    T = Ts[("R_", "yaw", "horn")]; R, t = T[:3, :3], T[:3, 3]
    a = R @ np.array([0.0, 1.0, 0.0])                       # out of the horn face, down into stage 3
    H = R @ np.array([-25.5, 9.2, 0.0]) + t                 # horn face centre
    horn = [(h["hole_id"], R @ np.array(h["opening_mm"], float) + t) for h in defs["mount_holes"] if h["member"] == "horn"]
    n = -a; w = np.array([0.0, 1.0, 0.0]) - a[1] * a; w /= np.linalg.norm(w); v = np.cross(w, n)
    Yf = np.eye(4); Yf[:3, 0], Yf[:3, 1], Yf[:3, 2], Yf[:3, 3] = v, w, n, H          # yaw-local (v, w, n) at the horn face
    up = np.array([-1.0, 0.0, 0.0]); up_vw = (float(up @ v), float(up @ w))         # print up -x, in the horn plane
    Tc = Ts[("R_", "elbow", "case")]
    o_c, a_c = (np.array(q, float) for q in defs["output_axis"])
    E = Tc[:3, :3] @ o_c + Tc[:3, 3]                        # a point on the elbow axis (along x)
    elbow = {h["hole_id"]: Tc[:3, :3] @ np.array(h["opening_mm"], float) + Tc[:3, 3] for h in defs["mount_holes"]
             if h["hole_id"] in S3_ELBOW + S3_MED}
    YZ = np.eye(4); YZ[:3, 0], YZ[:3, 1], YZ[:3, 2] = (0, 1, 0), (0, 0, 1), (1, 0, 0)  # sketch (y, z), extruded along x
    z0, z1 = S3_PLATE["z"]; x0, x1 = S3_PLATE["x"]; y0, y1 = S3_PLATE["y"]; cx0, cx1 = S3_CHEEK_X
    # 1-2. hub and column: one smooth loft from the column's bottom section (S3_COL) through the circle r S3_HUB_R at
    # S3_BAND_T to the same circle at the horn face (normal to the yaw axis): the hub band (t 0 .. S3_BAND_T, within 0.1 mm
    # of a cylinder) runs into the column without a crease (a revolved band left one whose convexity changes round the
    # axis, which OCC cannot fillet); its top rim rounded 1.0. The hollow: the section offset -S3_WALL from under the plate
    # to S3_BAND_T, then r S3_IN_R up to the hub plate's underside (its rim rounded 0.4: the washers reach r 10.0)
    pl = lambda tt: bd.Plane(origin=tuple(H + tt * a), x_dir=tuple(v), z_dir=tuple(n))  # noqa: E731
    def section(off, z):
        (a0, a1), (b0, b1) = S3_COL["x"], S3_COL["y"]
        f = KC._sketch([(a0 + off, b0 + off), (a1 - off, b0 + off), (a1 - off, b1 - off), (a0 + off, b1 - off)],
                       {i: r - off for i, r in enumerate(S3_COL["r"])})
        return (bd.Pos(0, 0, z) * f).outer_wire()
    circ = lambda r, tt: bd.Wire([bd.Edge.make_circle(r, pl(tt))])  # noqa: E731
    tdep = lambda m: float((m - H) @ a)  # noqa: E731
    rad = lambda m: float(np.linalg.norm((m - H) - ((m - H) @ a) * a))  # noqa: E731
    col = bd.Solid.make_loft([section(0.0, S3_COL["z0"]), circ(S3_HUB_R, S3_BAND_T), circ(S3_HUB_R, S3_HUB_TOP)])
    col = KC.round_edges(col, 1.0, where=lambda m: tdep(m) < S3_HUB_TOP + 0.01, what="stage 3 hub rim")
    pad = KC.revolved(tuple(H), a, [(0, HORN_FACE_OFF), (HORN_R, HORN_FACE_OFF), (HORN_R, S3_HUB_TOP + 0.5), (0, S3_HUB_TOP + 0.5)],
                      rounds={1: 0.3})
    col = KC.unify(largest(_bool("fuse", col, [pad])))
    hollow = bd.Solid.make_loft([section(S3_WALL, z0 - 1.0), circ(S3_IN_R, S3_BAND_T), circ(S3_IN_R, S3_PLATE_T)])
    hollow = KC.round_edges(hollow, 0.4, where=lambda m: tdep(m) < S3_PLATE_T + 0.01, what="stage 3 hollow roof")
    # 3. clamp members (design kit: each a 2D-rounded profile extruded along its own direction, its edges rounded while it is
    # a simple prism, then fused flush). Where two members share an outer face (plate top / -y / +y with the cheek and the
    # arm) they overlap by S3_LAP with identical S3_EDGE_R rounds, so each member's rounded end lies inside the other.
    mx0, mx1 = S3_MED_X
    (yS, _), (yE, zE) = S3_MED_TOP[:2]
    kS = (z1 - zE) / (yE - yS)                              # the arm's sloped top: dz/dy (down toward +y)
    yT = yS + (z1 - z0) / kS                                # ... where it crosses the plate underside
    P1, P2, P3 = (np.array(q, float) for q in S3_SLOPE)
    su = (P2 - P1) / np.linalg.norm(P2 - P1); sn = np.cross(P2 - P1, P3 - P2); sn /= np.linalg.norm(sn); sw = np.cross(sn, su)
    Ms = np.eye(4); Ms[:3, 0], Ms[:3, 1], Ms[:3, 2], Ms[:3, 3] = su, sw, sn, P1
    facet = KC.transformed(KC.box(-30.0, 40.0, -40.0, 40.0, 0.0, 30.0), Ms)   # the lateral +y corner facet (half-space)
    pad = lambda lab, run: (float(elbow[lab][1]), float(elbow[lab][2]), S3_PAD_PLUS.get(lab, S3_PAD_R), run)  # noqa: E731
    pads = [pad(lab, elbow[lab][1] < 0.0) for lab in S3_MED]   # medial: -y pad run down (M-evmrv6), +y round pad (M-vwmywq)
    keep = [(py, pz, pr) for py, pz, pr, _ in pads]         # ... both kept whole below the S3_MED_R arc (to S3_PAD_ARC_R)
    lat_pads = [pad(lab, False) for lab in S3_ELBOW if lab in S3_PAD_PLUS]   # lateral +y round pad (M-vwmywq)
    def arc_profile(poly, r, skip, pads=(), keep=()):       # (y, z) profile (+ pads) less the arc about the elbow axis, 2D-rounded
        f = bd.Polygon(*poly, align=None)
        for py, pz, pr, run in pads:
            f = f + (bd.Pos(py, pz - 20.0) * bd.SlotCenterToCenter(40.0, 2 * pr, rotation=90) if run   # run down to the arc
                     else bd.Pos(py, pz) * bd.Circle(pr))
        arc = bd.Pos(E[1], E[2]) * bd.Circle(r)
        for py, pz, pr in keep:                             # the arc relief bites round the kept pads (to S3_PAD_ARC_R)
            arc = arc - (bd.Pos(py, pz) * bd.Circle(pr) - bd.Pos(E[1], E[2]) * bd.Circle(S3_PAD_ARC_R))
        f = max((f - arc).faces(), key=lambda q: q.area)
        return KC.fillet_2d(f, S3_ARM_R, r_inner=S3_MED_TOP_R, skip_xy=skip)
    # plate: plan from inside the arm (S3_LAP) to inside the cheek, the +y rim ending at x 128, medial of it inside the
    # column's r 7 corner out to the arm's sloped top (a tongue bridging the arm and the bowed column face, cut to the slope)
    plan = [(mx1 - S3_LAP, y0), (cx0 + S3_LAP, y0), (cx0 + S3_LAP, y1), (S3_RIM_END, y1), (S3_RIM_END, 2.5), (124.0, 2.5), (121.0, yT + 0.5),
            (mx1 - S3_LAP, yT + 0.5)]
    plate = KC.extrude_z(KC._sketch(plan, {3: 1.0}), z0, z1)
    A, B = (yS - 2.0, z1 + 2.0 * kS), (yT + 2.0, z0 - 2.0 * kS)
    slope = KC.transformed(KC.extrude_z(KC._sketch([A, B, (B[0] + 10, B[1]), (B[0] + 10, A[1] + 5), (A[0], A[1] + 5)], {}),
                                        mx1 - 2 * S3_LAP, 127.0), YZ)
    plate = KC.round_edges(largest(_bool("cut", plate, [facet, slope])), S3_EDGE_R, what="stage 3 plate",
                           where=lambda m: not (m[2] < z0 + 0.05 and (m[0] < 122.5 or (m[0] < S3_RIM_END + 1.2 and m[1] > 2.6))))
                           # the tongue's and the rim end's underside: after the fuse (S3_RIM_END)
    # lateral cheek: (y, z) side profile from the plate top down to the r S3_CHEEK_R arc, extruded across its thickness,
    # the corner facet and the panel pocket (rounded floor) cut, then rounded as a prism
    p = S3_PANEL; g = p["gap"]
    pk = KC.extrude_z(KC.rounded_rect(p["y"][0] - g, p["y"][1] + g, 230.0, p["z"] + g, p["r"]), cx0 - 1.0, p["x"] + g)
    pk = KC.transformed(KC.round_edges(pk, G_POCKET_R, where=lambda m: m[2] > p["x"] + g - 0.01, what="stage 3 panel pocket"), YZ)
    cheek = KC.transformed(KC.extrude_z(arc_profile([(y0, 230.0), (y1, 230.0), (y1, z1), (y0, z1)], S3_CHEEK_R,
                                                    [(y0, z1), (y1, z1)], lat_pads), cx0, x1), YZ)
    # the case faces at the elbow holes (the tubes end SLEEVE_CASE_GAP off them, the bosses S3_BOSS_GAP): lateral x 152.445,
    # medial 120.425 (R)
    case = sts_case_mesh(Tc)
    case_x = {lab: S3_SPACER[1] - (_gap_to(case, np.array([S3_SPACER[1], *elbow[lab][1:]]), (-1.0, 0.0, 0.0)) + SLEEVE_CASE_GAP)
              for lab in S3_ELBOW}
    case_x.update({lab: mx1 + _gap_to(case, np.array([mx1, *elbow[lab][1:]]), (1.0, 0.0, 0.0)) + SLEEVE_CASE_GAP for lab in S3_MED})
    cheek = _rbd(largest(_bool("cut", cheek, [facet, pk])), S3_EDGE_R, S3_EDGE_R, what="stage 3 lateral cheek")
    # the medial arm's case-gap bosses go on the rounded member (rounded together with it OCC failed): each a (y, z) profile, the
    # circle S3_BOSS_R less the band clear of the case's raised panel (S3_MED_PANEL), its corners rounded S3_BOSS_CORNER_R in 2D,
    # extruded along x from inside the member to S3_BOSS_GAP off the case, fused, its root (one smooth loop) rounded
    # S3_BOSS_ROOT_R in one call. The free end's edge stays sharp: the face mates the case (0.05 off), and the tube's press
    # counter face is the boss face (flat) and the arm face 1.17 behind it (a stepped spacer); a 0.4 round there read neither
    # (support 80 %, was 91 % before the hardware set)
    def add_bosses(member, outline, labs, face_x, free_x, what):
        from design_kit import rounding as R
        mp = S3_MED_PANEL; bs = []
        inside = max(bd.offset(outline, -S3_BOSS_INSET).faces(), key=lambda q: q.area)   # the member's (y, z) outline, inset
        for lab in labs:
            y, z = (float(q) for q in elbow[lab][1:]); fx = free_x(lab)
            sk = (R.circle((y, z), S3_BOSS_R) & inside) - R.rect(mp["y"][0] - mp["gap"], mp["y"][1] + mp["gap"], z - 2 * S3_BOSS_R, z + 2 * S3_BOSS_R)
            bs.append(R.extrude(R.rounded(sk, S3_BOSS_CORNER_R, S3_BOSS_CORNER_R), "x", face_x + 0.5 * np.sign(face_x - fx), fx))
        member = largest(_bool("fuse", member, bs))
        root = lambda m: abs(m[0] - face_x) < 0.05 and any(np.hypot(m[1] - elbow[lab][1], m[2] - elbow[lab][2]) < S3_BOSS_R + 0.1  # noqa: E731
                                                           for lab in labs)
        return _rbd(member, S3_BOSS_ROOT_R, S3_BOSS_ROOT_R, keep=lambda m: not root(m), what=what + " boss roots")
    # medial arm: (y, z) side profile (top flush with the plate to yS, sloped down to under the plate, the +y edge along
    # the lower cover, the r S3_MED_R arc), extruded across the arm and a stub over the plate underside, kept to its (x, z)
    # section (the inner face and its root to the stub rounded in 2D, as the blue U's roots), rounded as one piece
    stub, root = S3_MED_ROOT
    med = [(y0, 225.0), (y1, 225.0)] + S3_MED_TOP[::-1] + [(y0, z1)]
    med_face = arc_profile(med, S3_MED_R, [(y0, z1), (yS, z1)], pads, keep)
    arm = KC.transformed(KC.extrude_z(med_face, mx0, mx1 + stub), YZ)
    sec = [(mx0 - 1.0, 200.0), (mx1, 200.0), (mx1, z0), (mx1 + stub + 1.0, z0), (mx1 + stub + 1.0, z1 + 1.0), (mx0 - 1.0, z1 + 1.0)]
    arm = largest(_bool("common", arm, [KC.extrude_y(KC._sketch(sec, {2: root}), y0 - 1.0, y1 + 1.0)]))
    arm = KC.round_edges(arm, S3_EDGE_R, what="stage 3 medial arm")
    med_face = max((med_face & bd.Pos((y0 + y1) / 2, 240.0) * bd.Rectangle(y1 - y0 + 2.0, 60.0)).faces(), key=lambda q: q.area)  # as cut (y0 - 1 .. y1 + 1)
    arm = add_bosses(arm, med_face, S3_MED, mx1, lambda lab: case_x[lab] - S3_BOSS_GAP, "stage 3 medial arm")
    # 4. fuse, hollow, round the join creases (cheek-plate, arm-plate, column-plate / arm) and whatever the joins left sharp
    body = KC.unify(largest(_bool("fuse", col, [plate, cheek, arm])))
    body = KC.unify(largest(_bool("cut", body, [hollow])))
    low = lambda m: abs(m[2] - z0) < 0.7 and rad(m) > S3_IN_R + 1.0  # noqa: E731  (the plate underside: cheek / arm roots)
    top = lambda m: abs(m[2] - z1) < 0.3 and rad(m) > S3_IN_R + 1.0  # noqa: E731  (the column on the plate top)
    # the arm / column / rim-end outline at the plate underside first: with it sharp OCC refuses the creases together and the
    # edge by edge fallback then depends on tiny changes elsewhere (the -y pad 5.4 -> 5.3 left 6 edges sharp)
    joins = lambda m: low(m) and m[0] < S3_RIM_END + 1.0 and m[1] > 4.3  # noqa: E731
    body, left0 = _round_each(body, S3_EDGE_R, S3_EDGE_R, where=joins, what="stage 3 underside joins")
    body, left = _round_each(body, S3_CREASE[0], S3_CREASE[1], where=top, what="stage 3 column-plate crease")
    body, left2 = _round_each(body, None, S3_CREASE[1], where=lambda m: not low(m), what="stage 3 column creases")
    body, left3 = _round_each(body, None, S3_CREASE[0], where=low, what="stage 3 cheek root")
    body, left4 = _round_each(body, S3_EDGE_R, None, what="stage 3 join edges")
    still = [list(map(float, np.round(KC.edge_mid(e), 2))) for e, _ in _sharp(body)]   # earlier misses a later pass rounded
    STAGE3_REPORT["edges_not_rounded_mm"] = [q for q in left0 + left + left2 + left3 if q in still] + left4
    # bed foot (S3_FOOT): its (x, z) section rounded in 2D, extruded along y, less the hollow, fused on the rounded body and
    # only its own edges rounded (its root concave S3_CREASE[1], the rest S3_EDGE_R): fused before the join passes it changed
    # how OCC rounded the whole body (40 more edges left sharp, an invalid solid)
    fp = S3_FOOT; (fy0, fy1), fz1, xt, xc, zb = fp["y"], fp["z_top"], fp["x_tab"], fp["x_col"], fp["z_bridge"]
    foot = KC.extrude_y(KC._sketch([(xt, z1 - S3_LAP), (x1, z1 - S3_LAP), (x1, fz1), (xc, fz1), (xc, zb), (xt, zb)],
                                   {2: fp["r"], 5: fp["r_in"]}), fy0, fy1)
    # its exposed y-end outline edges rounded on the foot alone (above the plate top, clear of the column-side end x_col): on
    # the fused body OCC refused most of them one by one and crashed on the outer top corner (2026-12-19, merged inputs)
    exposed = lambda m: m[2] > z1 + 0.05 and m[0] > xc + 0.05 and min(abs(m[1] - fy0), abs(m[1] - fy1)) < 1e-3  # noqa: E731
    foot = KC.round_edges(foot, S3_EDGE_R, where=exposed, what="stage 3 bed foot outline")
    body = KC.unify(largest(_bool("fuse", body, [largest(_bool("cut", foot, [hollow]))])))
    near_foot = lambda m: fy0 - 2.5 < m[1] < fy1 + 2.5 and z1 - 1.0 < m[2] < fz1 + 1.0 and m[0] > xc - 3.0  # noqa: E731
    body, left5 = _round_each(body, None, S3_CREASE[1], where=near_foot, what="stage 3 bed foot")
    STAGE3_REPORT["edges_not_rounded_mm"] += left5
    # 5. cutters
    cut, sleeves, sites, spacers = [], [], [], []
    nb0, nb1 = 1.0, -(S3_PLATE_T + 1.0)                     # yaw-local n: 1 mm above the horn face .. 1 mm under the plate
    for lab, o in horn + [("rocker", H)]:
        q = (np.linalg.inv(Yf) @ np.append(o, 1.0))[:3]
        r = S3_ROCKER_R if lab == "rocker" else M3_SLEEVE[0]
        top = S3_ROCKER_TOP if lab == "rocker" else None
        cut.append(KC.transformed(KC.extrude_z(KC.teardrop(q[0], q[1], r, up=up_vw, top=top, tip_r=TEAR_TIP_R), nb1, nb0), Yf))
        if lab != "rocker":
            pa, pb = o + a * HORN_FACE_OFF, o + a * S3_PLATE_T   # set tube from the horn face to the plate underside (washer, head)
            sleeves.append(sleeve(tuple(pa), tuple(pb), *S3_M3_SLEEVE)); sites.append(dict(hole=lab + " (yaw)", clamp=pa, head_face=pb))
    MED_SET = {}
    for lab in S3_ELBOW:                                    # lateral pair: bed face (washer seat) .. through the boss to the case
        o = elbow[lab]; ch = S3_M2[0] + BED_CHAMFER + 1.0; L = cx1 + 1.0 - (S3_SPACER[0])
        cut.append(KC.revolved((cx1 + 1.0, o[1], o[2]), (-1, 0, 0), [(0, 0), (ch, 0), (S3_M2[0], ch - S3_M2[0]),
                                                                    (S3_M2[0], L), (0, L)]))
        e = np.array([cx1 - S3_ELBOW_TUBE, o[1], o[2]])     # the 4 mm tube from the washer seat (flush) to its case end, x 152.43:
        pb = np.array([cx1, o[1], o[2]])                    # 0.005 off the case's hole strip, 0.09 proud of the cheek's inner face
        assert 0.0 <= e[0] - case_x[lab] < 0.05, (e[0], case_x[lab])
        sleeves.append(sleeve(tuple(e), tuple(pb), *S3_M2))
        sites.append(dict(hole=lab + " (elbow)", clamp=e, head_face=pb, tube_mm=S3_ELBOW_TUBE, tube_to_case_mm=round(float(e[0] - case_x[lab]), 3),
                          face_to_case_mm=round(float(cx0 - case_x[lab]), 3)))
    for lab in S3_MED:                                      # medial pair: the same bore mirrored (entry chamfer on the press face)
        o = elbow[lab]
        e = np.array([case_x[lab] - SLEEVE_CASE_GAP, o[1], o[2]])   # the tube's case end
        tb = HS.tube("M2", float(e[0] - mx0))
        assert tb["pieces"] == 1 and tb["length"] == S3_ELBOW_TUBE, tb
        seat = tb["recess"]; MED_SET[lab] = tb
        L = e[0] + 1.0 - (mx0 - 1.0); c, rb = S3_MED_CBORE_CH, S3_M2[0]
        prof = [(0, 0), (rb + 1.0 + c, 0), (rb, 1.0 + c), (rb, L), (0, L)]   # tube flush: plain bore, entry chamfer
        assert seat <= c, seat
        cut.append(KC.revolved((mx0 - 1.0, o[1], o[2]), (1, 0, 0), prof))
        pb = np.array([mx0 + seat, o[1], o[2]])
        sleeves.append(sleeve(tuple(e), tuple(pb), *S3_M2))
        sites.append(dict(hole=lab + " (elbow medial)", clamp=e, head_face=pb, tube_mm=S3_ELBOW_TUBE, tube_to_case_mm=SLEEVE_CASE_GAP,
                          boss_to_case_mm=S3_BOSS_GAP))
    STAGE3_REPORT["medial_set_tubes"] = MED_SET
    STAGE3_REPORT["case_face_x"] = {k: round(float(v), 3) for k, v in case_x.items()}
    try:
        part = largest(_bool("cut", body, cut))
    except ValueError:                                      # OCC returned a null shape (hardware set: the yaw counterbores)
        part = body
    if not 0.9 * body.volume < part.volume < body.volume:   # OCC can return the body with its hollow filled: cut one by one
        part = body
        print(f"stage 3: body valid {body.is_valid}, {len(cut)} cutters", flush=True)
        for i, c in enumerate(cut):
            v0 = part.volume
            try:
                part = largest(_bool("cut", part, [c]))
            except ValueError:
                raise RuntimeError(f"stage 3: cutter {i} of {len(cut)} (bounds {c.bounding_box().min} .. {c.bounding_box().max}) returned a null shape")
            if v0 - part.volume > 100.0:
                print(f"stage 3: cutter {i} took {v0 - part.volume:.0f} mm3", flush=True)
        if not 0.9 * body.volume < part.volume < body.volume:
            raise RuntimeError(f"stage 3: the bores' cut changed the volume {body.volume:.0f} -> {part.volume:.0f}")
        print("stage 3: bores cut one by one", flush=True)
    bare, was = part, _unmeshed(part)
    for k in (1.0, 0.9, 0.8, 0.7):                          # a mouth round the mesher cannot triangulate is built smaller
        part, left3 = _round_each(bare, k * G_MOUTH_R, k * G_MOUTH_R, where=lambda m: rad(m) < 4.65 and tdep(m) > S3_PLATE_T - 0.05,
                                  what="stage 3 rocker bore mouth")     # the yaw sleeve bores (seats) start at r 4.75
        bad = _unmeshed(part)
        if len(bad) <= len(was):
            break
    STAGE3_REPORT["edges_not_rounded_mm"] += left3
    if bad:                                                 # what the mesher still refuses (the arm root's corner blend) is healed
        from OCP.ShapeFix import ShapeFix_Shape
        sf = ShapeFix_Shape(part.wrapped); sf.SetPrecision(1e-5); sf.Perform(); fixed = bd.Solid(sf.Shape())
        if abs(fixed.volume / part.volume - 1.0) > 0.005:
            raise RuntimeError(f"stage 3: healing {bad} changed the volume {part.volume:.0f} -> {fixed.volume:.0f}")
        part = fixed
    STAGE3_REPORT["faces_healed_mm"] = bad
    STAGE3_REPORT.update(horn_face_centre=np.round(H, 3).tolist(), horn_axis_into_part=np.round(a, 5).tolist(),
                         elbow_axis_point=np.round(E, 3).tolist(), volume_mm3=round(part.volume, 1))
    return part, sleeves, sites, spacers


def yaw_pt(v, w, n):
    """Yaw-local (v, w, n) -> body frame."""
    return YAW_P + v * YAW_V + w * np.array([0.0, 1.0, 0.0]) + n * YAW_N


SLEEVE_CASE_GAP = 0.02                 # sleeve end to the servo case face it bears on


def _gap_to(mesh, p, d, r=(1.25, 1.30), n=12, reach=5.0):
    """Distance from p along d to the first surface of `mesh` within the ring r (sleeve bore .. outside) about the axis, less
    SLEEVE_CASE_GAP; 0 when nothing is within reach."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    u = np.cross(d, [1.0, 0, 0] if abs(d[0]) < 0.9 else [0, 1.0, 0]); u /= np.linalg.norm(u); v = np.cross(d, u)
    O = np.array([np.asarray(p, float) + rr * (np.cos(a) * u + np.sin(a) * v) for rr in r for a in np.linspace(0, 2 * np.pi, n, endpoint=False)])
    loc, idx, _ = mesh.ray.intersects_location(O, np.tile(d, (len(O), 1)))
    if not len(loc):
        return 0.0
    dist = np.einsum("ij,j->i", loc - O[idx], d)
    dist = dist[(dist > -0.01) & (dist < reach)]
    return float(max(0.0, dist.min() - SLEEVE_CASE_GAP)) if len(dist) else 0.0


def cover_mounts():
    """The two upper-arm cover mounts on the green U (shoulder_shells.MOUNTS, placed on the source cover's screw wells): per
    mount the well axis (x, z), the head side, the pad face, sleeve, nut pocket and screw tip along y (R, body frame)."""
    import shoulder_shells as SS
    return SS.mount_design(F.Body(json.loads(MANIFEST.read_text())).mesh("R_upper_arm_hard_cover")), SS


def _round_corners(face, r, skip=(), tol=0.05):
    """A planar face with every corner whose two edges are not tangent rounded in 2D (any edge type: lines and arcs), r where
    it fits, else the largest of r / 2, r / 4 that does; the corners at the points in skip are left."""
    import build123d as bd
    w = face.outer_wire(); es = list(w.edges()); want = []
    for v in face.vertices():
        if any(abs(v.X - a) < tol and abs(v.Y - b) < tol for a, b in skip):
            continue
        ts = []
        for e in es:
            for at, sg in ((0.0, 1.0), (1.0, -1.0)):
                q = e.position_at(at)
                if abs(q.X - v.X) < 1e-6 and abs(q.Y - v.Y) < 1e-6:
                    d = e.tangent_at(at) * sg; ts.append(np.array([d.X, d.Y]))
        if len(ts) == 2 and abs(float(ts[0] @ ts[1]) + 1.0) > 1e-4:
            want.append((v.X, v.Y))
    for a, b in want:
        for rr in (r, r / 2, r / 4):
            try:
                with bd.BuildSketch() as sk:
                    bd.add(face)
                    bd.fillet([v for v in sk.vertices() if abs(v.X - a) < 1e-6 and abs(v.Y - b) < 1e-6], rr)
                face = sk.sketch.faces()[0]
                break
            except Exception:  # noqa: BLE001
                continue
        else:
            raise RuntimeError(f"2D corner at ({a:.2f}, {b:.2f}) not rounded")
    return face


def _sharp(sh, where=None, deg=20.0):
    """[(edge, convex)] of the sharp edges of sh (design kit rule: faces meeting at more than deg)."""
    return KC.sharp_edges(sh, deg=deg, where=where)


def _fillet(sh, items):
    """KC.fillet_edges, None also when the result is not a sane solid (OCC can return a valid-looking shell turned inside out)."""
    try:
        out = KC.fillet_edges(sh, items)
    except Exception:  # noqa: BLE001  (OCC: no suitable edges, ...)
        return None
    if out is None or not (0.9 * sh.volume < out.volume < 1.05 * sh.volume):
        return None
    return out


def _round(sh, convex_r, concave_r, where=None, what="solid", ladder=(1.0, 0.67, 0.5)):
    """Every sharp edge of sh (optionally only where(midpoint)) filleted: the concave ones (concave_r) in one call, then the
    convex ones (convex_r, a number or a function of the midpoint) in one call, each at the radius times the first factor of
    ladder that OCC builds. Raises when none does."""
    for want_convex, r in ((False, concave_r), (True, convex_r)):
        es = [e for e, cv in _sharp(sh, where) if cv == want_convex]
        if not es or r is None:
            continue
        rf = r if callable(r) else (lambda m, r=r: r)
        for k in ladder:
            out = _fillet(sh, [(e, k * rf(KC.edge_mid(e))) for e in es])
            if out is not None:
                break
        else:
            raise RuntimeError(f"{what}: rounding {len(es)} {'convex' if want_convex else 'concave'} edges failed")
        sh = out
    return sh


STAGE2_REPORT = {}
LEVEL = "final"                        # components/arm.py sets "draft": the round-by-design calls (_rbd) are skipped


def _rbd(sh, convex_r, concave_r, keep=lambda m: False, what="solid", convex_first=False):
    """Round by design (design_kit/rounding.py round_body): every sharp edge not kept in one fixed call (or concave, then
    convex), no search; raises when OCC cannot build it (owner 2026-12-21, T-qgkfs4 / T-gjdf2a)."""
    from design_kit import rounding as R
    return sh if LEVEL == "draft" else R.round_body(sh, convex_r, concave_r, keep=keep, what=what, convex_first=convex_first)


def _unmeshed(sh):
    """Centres of the faces the mesher cannot triangulate."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRepTools import BRepTools
    from OCP.TopLoc import TopLoc_Location
    BRepMesh_IncrementalMesh(sh.wrapped, 0.03, False, 0.2, True)
    bad = [np.round(tuple(f.center()), 2).tolist() for f in sh.faces()
           if BRep_Tool.Triangulation_s(f.wrapped, TopLoc_Location()) is None]
    BRepTools.Clean_s(sh.wrapped)
    return bad


def _round_each(sh, convex_r, concave_r, where=None, what="solid"):
    """_round, and where OCC cannot round the edges together, edge by edge (each at its radius x 1, 0.67, 0.5): returns
    (solid, midpoints of the edges left sharp)."""
    try:
        return _round(sh, convex_r, concave_r, where=where, what=what), []
    except RuntimeError:
        pass
    left, tried = [], set()
    for want, r in ((False, concave_r), (True, convex_r)):
        while r is not None and len(tried) < 300:
            es = [e for e, cv in _sharp(sh, where) if cv == want and tuple(np.round(KC.edge_mid(e), 2)) not in tried]
            if not es:
                break
            k = tuple(np.round(KC.edge_mid(es[0]), 2)); tried.add(k)
            for f in (1.0, 0.67, 0.5):
                out = _fillet(sh, [(es[0], f * r)])
                if out is not None:
                    sh = out; break
            else:
                left.append([float(q) for q in k])
    return sh, left


def build_stage2(T, holes, mounts=None, mount_spec=None):
    """Green U (roll link), built from design-kit pieces in the roll case frame and rounded while it is built:

      U        one U section in the case's (x, y) plane: the +y arm (G_IN[0] .. the rear cover pad plane), the -y arm
               (G_NY_OUT .. G_IN[1]) and the bar = the plate from the plane G_END_GAP under the case's far end face out, its
               two roots rounded in 2D; extruded along z and cut to each arm's side outline in (x, z) (tip, -z end G_Z_LO,
               +z edge: +y arm slanted past the driver bore at (v +10.25, w 32.75), -y arm straight at G_NY_Z_HI with an ear
               round the front cover mount; the plate's +v end at PLATE_V_HI), every corner rounded in 2D; cut to the plate
               bottom (yaw-local n PLATE_N[0], the bed); every remaining edge (all convex) filleted in one call
      pad      front cover pad: a disc out to the cover's pad plane with a 45 deg ramp underneath, rounded before it is fused,
               its root on the arm face filleted
      cutters  roll-case sleeve bores (teardrops toward print up, through the arms); yaw sleeve bores (45 deg bed chamfer)
               and head / driver counterbores of revolution (rounded floor), the one under the +y arm opened into a groove
               along the arm's inner face; the yaw pad pocket and the nut slots with their own edges filleted; the axis-boss
               hole; the cover mounts' sleeve teardrops and screw bores. Their mouths on free faces filleted G_MOUTH_R; the
               sleeve bores' exit ends stay sharp (flat press support round the sleeve)
    Nothing of the U lies inside the roll servo case (inner faces 0.12 mm off its raised panels, the plate 0.31 mm under its
    far end). Print direction: plate bottom on the bed (up = YAW_N, 9.5 deg off +z).
    mounts: shoulder_shells.mount_design (None: no cover mounts). Returns (part, sleeves, sites, spacers) in the body frame;
    spacers = [(label, p0, p1)] of the roll-case spacers (from the sleeve end to 0.02 mm off the case)."""
    from build123d import Circle, Polygon, Pos
    Ti = np.linalg.inv(T)
    M_yaw = np.eye(4); M_yaw[:3, 0], M_yaw[:3, 1], M_yaw[:3, 2], M_yaw[:3, 3] = YAW_V, (0.0, 1.0, 0.0), YAW_N, YAW_P
    Yc = Ti @ M_yaw                                            # yaw-local (v, w, n) -> case frame
    yc = lambda v, w, n: (Yc @ np.array([v, w, n, 1.0]))[:3]  # noqa: E731
    n_of = lambda p: float((np.linalg.inv(Yc) @ np.append(p, 1.0))[2])  # noqa: E731
    to_c = lambda p: Ti[:3, :3] @ np.asarray(p, float) + Ti[:3, 3]  # noqa: E731
    up = Yc[:3, 2] / np.linalg.norm(Yc[:3, 2]); up_xz = (float(up[0]), float(up[2]))
    X_OUT, Y_SIDE = 30.0, -20.0                                # beyond the bed; the seam between the two side outlines (bar only)
    # cover mounts (case frame): centre (x, z) and the y values of the pad face, sleeve end, pocket, screw tip
    mc = {}
    for k, d in (mounts or {}).items():
        (x, z), yb = d["axis_xz"], lambda y, x=d["axis_xz"][0], z=d["axis_xz"][1]: float(to_c((x, y, z))[1])
        c = to_c((x, d["boss_face_y"], z))
        mc[k] = dict(c=(float(c[0]), float(c[2])), face=yb(d["boss_face_y"]), back=yb(d["boss_back_y"]), sleeve=[yb(v) for v in d["sleeve_y"]],
                     pocket=[yb(v) for v in d["pocket_y"]], tip=yb(d["screw_tip_y"]), h=d["head_side"],
                     slot=Ti[:3, :3] @ np.array([mount_spec[k].get("slot", (0.0, 1.0))[0], 0.0, mount_spec[k].get("slot", (0.0, 1.0))[1]]),
                     spec=mount_spec[k])
    y_py_out = mc["rear"]["face"] if "rear" in mc else 14.39
    # 1. U section (x, y), extruded along z
    sec = [(-10.0, y_py_out), (X_OUT, y_py_out), (X_OUT, G_NY_OUT), (-10.0, G_NY_OUT), (-10.0, G_IN[1]), (G_END_PLANE, G_IN[1]),
           (G_END_PLANE, G_IN[0]), (-10.0, G_IN[0])]
    rs = {}
    if "front" in mc:        # the ear (x < G_EAR_X0) is G_EAR_T thicker outward, a 45 deg step: over the nut slot, past the pad
        sec[3:4] = [(G_EAR_X0, G_NY_OUT), (G_EAR_X0 - G_EAR_T, G_NY_OUT - G_EAR_T), (-10.0, G_NY_OUT - G_EAR_T)]
        rs = {3: 1.0, 4: 1.0}
    U = KC.extrude_z(KC._sketch(sec, rs), -40.0, 40.0)
    # 2. side outlines (x, z): the +y arm's +z edge runs parallel to the yaw axis, G_BORE_CLEAR clear of the driver bore at
    # (v +10.25, w 32.75); the plate's +v end is the line v = PLATE_V_HI. The concave corner where an arm's +z edge meets the
    # plate top and the arm-to-plate roots stay sharp here and are filleted in 3D together (a 2D corner round and a 2D root
    # round are both tangent to the plate top and meet there in a degenerate patch)
    b0, b1 = (yc(10.25, 32.75, n)[[0, 2]] for n in (PLATE_N[0], 60.0))
    d = (b1 - b0) / np.linalg.norm(b1 - b0); nrm = np.array([d[1], -d[0]]); nrm = nrm if nrm[1] < 0 else -nrm
    off = b0 + (DRIVER_R + G_BORE_CLEAR) * nrm
    z_edge = lambda x: float(off[1] + (x - off[0]) * d[1] / d[0])  # noqa: E731
    p, q = yc(PLATE_V_HI, 0.0, 0.0)[[0, 2]], yc(PLATE_V_HI, 0.0, 40.0)[[0, 2]]
    z_v = lambda x: float(p[1] + (x - p[0]) * (q[1] - p[1]) / (q[0] - p[0]))  # noqa: E731
    far = [(X_OUT, G_Z_LO), (X_OUT, z_v(X_OUT))]
    # the arm tips: the lines x = G_TIP_X (case); the -y arm's +z edge runs parallel to the yaw axis too
    tip_x = lambda z: G_TIP_X  # noqa: E731
    def tip_meet(z_of_x):                   # where an edge z = z_of_x(x) meets the tip line
        z = 12.0
        for _ in range(30):
            z = z_of_x(tip_x(z))
        return (tip_x(z), z)
    ny_edge = lambda x: G_NY_Z_HI + (x - G_END_PLANE) * d[1] / d[0]  # noqa: E731
    py = [(tip_x(G_Z_LO), G_Z_LO), *far, (G_END_PLANE, z_v(G_END_PLANE)), (G_END_PLANE, z_edge(G_END_PLANE)), tip_meet(z_edge)]
    ny = [(tip_x(G_Z_LO), G_Z_LO), *far, (G_END_PLANE, z_v(G_END_PLANE)), (G_END_PLANE, G_NY_Z_HI), tip_meet(ny_edge)]
    rnd = {0: G_ARM_R, 3: G_CORNER_R, 5: G_ARM_R}
    f_py = KC._sketch(py, rnd)
    rnd_ny = dict(rnd)
    if "front" in mc:        # the ear: the -y arm's tip grows a block round the front cover mount (pad, sleeve, the nut slot
        fx_, fz_ = mc["front"]["c"]   # opening toward the tip), its corners rounded in 2D
        ex, ez1 = fx_ - G_EAR_R, fz_ + G_EAR_R + G_EAR_UP
        ny += [(G_TIP_X, ez1), (ex, ez1), (ex, fz_ - G_EAR_R), (G_TIP_X, fz_ - G_EAR_R)]
        rnd_ny.update({6: G_EAR_JOIN_R, 7: G_EAR_JOIN_R, 8: G_EAR_JOIN_R, 9: G_EAR_JOIN_R})
    f_ny = KC._sketch(ny, rnd_ny)
    py_parts = [KC.extrude_y(f_py, Y_SIDE, 40.0)]
    sides = KC.boolean("fuse", py_parts[0], py_parts[1:] + [KC.extrude_y(f_ny, -50.0, Y_SIDE)])
    bed = KC.transformed(KC.box(-60.0, 60.0, -60.0, 80.0, PLATE_BED, 80.0), Yc)
    body = KC.unify(largest(KC.boolean("common", U, [KC.unify(largest(sides)), bed])))
    on_bed = lambda m: abs(n_of(m) - PLATE_BED) < 0.01  # noqa: E731
    root_r = lambda m: G_ROOT_R[0] if m[1] > Y_SIDE else G_ROOT_R[1]  # noqa: E731
    body = _rbd(body, lambda m: G_BED_R if on_bed(m) else G_EDGE_R, root_r, what="green U body")
    # 3. rear cover mount boss: a disc round the mount axis from its back face out to the +y face (the mount sits at the +y
    # arm's corner over the plate top; behind the back face the yaw driver channel passes), its back rim rounded in 2D, fused,
    # its junction with the arm and plate filleted, its rim on the +y face rounded
    if "rear" in mc:
        (cx, cz), rb = mc["rear"]["c"], mc["rear"]["back"]
        ear = KC.revolved((cx, rb, cz), (0, 1, 0), [(0, 0), (G_REAR_EAR_R, 0), (G_REAR_EAR_R, y_py_out - rb), (0, y_py_out - rb)],
                          rounds={1: G_EDGE_R})
        body = KC.unify(largest(KC.boolean("fuse", body, [ear])))
        near = lambda m: np.hypot(m[0] - cx, m[2] - cz) < G_REAR_EAR_R + 2.0 and m[1] > rb - 0.5  # noqa: E731
        body = _rbd(body, 0.6, 0.6, keep=lambda m: not near(m), what="green U rear boss")     # 0.6: junction 1.2 and rim 0.8 fail in OCC
    # 3b. front cover pad
    if "front" in mc:
        fx, fz = mc["front"]["c"]; yf = mc["front"]["face"]; xk = fx + G_PAD_R; y_in = G_NY_OUT + 1.6
        disc = (Pos(fx, fz) * Circle(G_PAD_R) + Pos(fx + 0.5 * (xk + 4.0 - fx), fz) * __import__("build123d").Rectangle(xk + 4.0 - fx, 2 * G_PAD_R)).clean()
        pad = KC.extrude_y(disc.faces()[0], yf, y_in)
        ramp = KC.extrude_z(KC._sketch([(fx - 10.0, yf), (xk, yf), (xk + (y_in - yf), y_in), (fx - 10.0, y_in)], {1: G_PAD_RAMP_R}), -40.0, 40.0)
        pad = largest(KC.boolean("common", pad, [ramp]))
        pad = KC.round_edges(pad, G_EDGE_R, where=lambda m: m[1] < G_NY_OUT - 0.05, what="green U front pad")
        body = KC.unify(largest(KC.boolean("fuse", body, [pad])))
        body = _rbd(body, G_EDGE_R, G_EDGE_R, keep=lambda m: not (yf + 0.1 < m[1] < G_NY_OUT + 0.05 and np.hypot(m[0] - fx, m[2] - fz) < 2 * G_PAD_R + 4),
                    what="green U front pad root")
    # 4. cutters
    cut, keep, sleeves, sites, spacers = [], [], [], [], []
    case = sts_case_mesh(np.eye(4))
    for lab, side in (("case+y.3", 0), ("case+y.4", 0), ("case-y.3", 1), ("case-y.4", 1)):
        o = to_c(holes[f"STS3250.{lab}"]["opening"]); s = 1.0 if side == 0 else -1.0      # s: out of the U along y
        y_in, y_out = G_IN[side], (y_py_out if side == 0 else G_NY_OUT)
        cut.append(KC.extrude_y(KC.teardrop(o[0], o[2], M2_SLEEVE[0], up=up_xz, tip_r=TEAR_TIP_R), y_in - s * 1.0, y_out + s * 1.0))
        L = float(np.ceil(abs(y_out - y_in) * 10.0 - 1e-6) / 10.0)         # head end up to 0.1 mm proud (as before the shop sizes)
        b = np.array([o[0], y_in + s * L, o[2]]); a = b - np.array([0.0, s * ROLL_SLEEVE_L[side], 0.0])
        g = _gap_to(case, a, np.array([0.0, -s, 0.0]))                       # sleeve end to the case strip, less 0.02
        e = a - np.array([0.0, s * ROLL_SPACER[side], 0.0])
        sleeves.append(sleeve(a, b, *M2_SLEEVE)); spacers.append((lab, a, e, round(g - ROLL_SPACER[side], 3)))
        sites.append(dict(hole=f"STS3250.{lab}", clamp=e, head_face=b, spacer_mm=ROLL_SPACER[side], spacer_to_case_mm=round(g - ROLL_SPACER[side] + SLEEVE_CASE_GAP, 3)))
        keep.append((a, b, M2_SLEEVE[0]))
    nax = up
    n0 = PLATE_N[0] + YAW_SLEEVE_L - 0.02
    for u, w in YAW_SITES:
        c = YAW_SLEEVE[0] + BED_CHAMFER + 1.0
        cut.append(KC.revolved(yc(u, w, PLATE_BED - 1.0), nax, [(0, 0), (c, 0), (YAW_SLEEVE[0], c - YAW_SLEEVE[0]),
                                                                (YAW_SLEEVE[0], 1.0 + YAW_SLEEVE_L + 0.5), (0, 1.0 + YAW_SLEEVE_L + 0.5)]))
        Lh = 60.0 - n0
        if w > 20.0 and u < 0:
            # under the +y arm the bore runs inside the arm's inner face (case y G_IN[0]): the bore is a stadium open toward
            # the case (-w) to 1 mm past that face, so the arm is grooved with walls square to its face (no knife edge);
            # 2D-rounded, floor rounded
            w_end = w - (yc(u, w, n0)[1] - (G_IN[0] - G_GROOVE_PAST))
            R_ = HEAD_POCKET_R
            st = (Pos(u, w) * Circle(R_) + KC._sketch([(u - R_, w_end), (u + R_, w_end), (u + R_, w), (u - R_, w)], {0: 0.5, 1: 0.5})).clean().faces()[0]
            st = KC.extrude_z(st, n0, 60.0)
            cut.append(KC.transformed(KC.round_edges(st, HEAD_FLOOR_R, where=lambda m: m[2] < n0 + 0.01, what="groove cutter floor"), Yc))
        elif u > 0:
            h1 = YAW_HEAD_K + 0.3                                       # head counterbore, then a 45 deg cone into the driver channel
            cut.append(KC.revolved(yc(u, w, n0), nax, [(0, 0), (HEAD_POCKET_R, 0), (HEAD_POCKET_R, h1),
                                                       (DRIVER_R, h1 + HEAD_POCKET_R - DRIVER_R), (DRIVER_R, Lh), (0, Lh)],
                                   rounds={1: HEAD_FLOOR_R, 2: 0.5, 3: 0.5}))
        else:                                                           # under the case: one counterbore out through the plate top
            cut.append(KC.revolved(yc(u, w, n0), nax, [(0, 0), (HEAD_POCKET_R, 0), (HEAD_POCKET_R, Lh), (0, Lh)], rounds={1: HEAD_FLOOR_R}))
        a, b = yc(u, w, YAW_TUBE_N[0]), yc(u, w, YAW_TUBE_N[1])                     # case strip + gap .. head seat (YAW_TUBE)
        sleeves.append(sleeve(a, b, *YAW_SLEEVE)); keep.append((a, b, YAW_SLEEVE[0]))
    pk = KC.extrude_z(KC.rounded_rect(*POCKET["v"], *POCKET["w"], POCKET["r"]), PLATE_N[0] - 1.0, POCKET["n_top"])
    pk = KC.round_edges(pk, POCKET_ROOF_R, where=lambda m: m[2] > PLATE_N[0], what="yaw pad pocket cutter")
    cut += [KC.transformed(pk, Yc), KC.cyl(yc(0, 0, PLATE_N[0] - 1.0), yc(0, 0, PLATE_N[1] + 5.0), AXIS_HOLE_R)]
    for k, m in mc.items():
        (x, z), h = m["c"], m["h"]; sp = m["spec"]
        su = np.array([m["slot"][0], m["slot"][2]]); su /= np.linalg.norm(su); sv = np.array([-su[1], su[0]])
        s0, s1 = m["sleeve"]                                                  # pad face .. nut seat
        cut.append(KC.extrude_y(KC.teardrop(x, z, M3_SLEEVE[0], up=up_xz, tip_r=TEAR_TIP_R), s0 + h * 1.0, s1 - h * 0.3))
        sleeves.append(sleeve((x, s1, z), (x, s0, z), *M3_SLEEVE)); keep.append((np.array([x, s1, z]), np.array([x, s0, z]), M3_SLEEVE[0]))
        nut = mount_spec["NUT"]
        hw, e = nut["s"] / 2 + nut["clear"], nut["s"] / np.sqrt(3) + nut["clear"] / np.cos(np.pi / 6)
        prof = [tuple(np.array([x, z]) + uu * su + vv * sv) for uu, vv in ((-e, 0.0), (-e / 2, -hw), (20.0, -hw), (20.0, hw), (-e / 2, hw))]
        a_, b_ = sorted(m["pocket"])
        nc = KC.extrude_y(KC._sketch(prof, {0: 1.0, 1: 1.0, 4: 1.0}), a_, b_)
        far_y = m["pocket"][1]          # only the far face's loop: at the seat a fillet leaves a 0.25 mm ring round the sleeve bore
        cut.append(KC.round_edges(nc, G_POCKET_R, where=lambda q, far_y=far_y: abs(q[1] - far_y) < 0.01, what=f"{k} nut slot cutter"))
        p1 = m["pocket"][1]                                                  # the screw tip's bore past the pocket (closed top)
        if (p1 - m["tip"]) * h > 0:
            # closed 0.5 past the tip; where that leaves under 2 lines (1.24) to the arm's inner face, open through it instead
            # (front: with the 1.5 inset the closed end lay on the -y inner face, a 0.06 mm skin)
            end, y_in = m["tip"] - h * 0.5, G_IN[1] if h < 0 else G_IN[0]
            if (y_in - end) * -h < 1.24:
                end = y_in - h * 1.0
            cut.append(KC.extrude_y(KC.teardrop(x, z, SCREW_BORE_R_M3, up=up_xz, tip_r=TEAR_TIP_R), p1 + h * 0.05, end))
    part = largest(KC.boolean("cut", body, cut))
    # 5. cutter mouths, round by design (T-qgkfs4): every sharp edge left (all convex: the bores', slots' and pocket's mouths,
    # the sleeve bores' ends) G_MOUTH_R in one call (was a fillet per chain of edges, then edge by edge, twice: 60 of 93 s)
    # The yaw sleeve bores' head ends stay sharp: the tube stands 0.02 proud of the counterbore floor and the head covers it
    # (in the +y arm's groove the 0.05 mm floor ring between the bore and the floor's round left OCC no mouth round there)
    Yi = np.linalg.inv(Yc)
    def tube_end(m):
        q = (Yi @ np.append(m, 1.0))[:3]
        return abs(q[2] - n0) < 0.02 and any(abs(np.hypot(q[0] - u, q[1] - w) - YAW_SLEEVE[0]) < 0.02 for u, w in YAW_SITES)
    part = _rbd(part, G_MOUTH_R, G_MOUTH_R, keep=tube_end, what="green U cutter mouths")
    STAGE2_REPORT["mouth_edges_not_rounded_body_mm"] = []
    out = lambda s: transformed(s, T)  # noqa: E731
    spacers = [(lab, T[:3, :3] @ a + T[:3, 3], T[:3, :3] @ e + T[:3, 3], r) for lab, a, e, r in spacers]
    for s in sites:
        s["clamp"] = T[:3, :3] @ np.asarray(s["clamp"]) + T[:3, 3]; s["head_face"] = T[:3, :3] @ np.asarray(s["head_face"]) + T[:3, 3]
    return out(part), [out(s) for s in sleeves], sites, spacers


def _sha(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _rel(p):
    return str(Path(p).resolve().relative_to(ROOT))


def _export(name, shapes):
    from build123d import Compound, export_step, export_stl
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    comp = Compound(children=list(shapes))
    st, sl = PARTS_DIR / f"{name}.step", PARTS_DIR / f"{name}.stl"
    export_step(comp, str(st))
    import trimesh
    for tol, ang in ((0.02, 0.08), (0.035, 0.09)):   # first closed tessellation
        export_stl(comp, str(sl), tolerance=tol, angular_tolerance=ang)
        if trimesh.load(str(sl), force="mesh", process=True).is_watertight:
            break
    bb = comp.bounding_box()
    return dict(name=name, native_step=_rel(st), native_step_sha256=_sha(st), mesh=_rel(sl), mesh_sha256=_sha(sl),
                bounds_mm=[[round(bb.min.X, 3), round(bb.min.Y, 3), round(bb.min.Z, 3)], [round(bb.max.X, 3), round(bb.max.Y, 3), round(bb.max.Z, 3)]],
                volume_mm3=round(float(sum(s.volume for s in shapes)), 2), solids=len(shapes),
                valid=bool(all(s.is_valid for s in shapes)))


def _density(part):
    """Material and density of a part from its settings: the body definitions (robot/body/**/*.bom.yaml) over data/part_settings.json,
    merged as the checks merge them (checks/ctx.py overlay_definitions)."""
    data = ROOT / "robot/body/checks/data"
    if str(ROOT / "robot/body") not in sys.path:
        sys.path.insert(0, str(ROOT / "robot/body"))
    from checks.ctx import overlay_definitions
    settings, _, _ = overlay_definitions(json.loads((data / "part_settings.json").read_text()), str(MANIFEST))
    if part not in settings and S4W.split("_", 1)[1] in part:     # the wrist block is new: not in the input manifest yet, stage 4's setting
        part = part.replace(S4W.split("_", 1)[1], S4.split("_", 1)[1])
    mat = settings[part]["process"]["material"]
    return mat, json.loads((data / "materials.json").read_text())[mat]["density_g_cm3"]


def sections():
    """Wall / bar sections of the built parts (mm), from the constants."""
    return dict(
        stage1=dict(bar=dict(arc_about_roll_axis=dict(r_in=ARC_R, thickness=ARC_T, psi_deg=list(ARC_PSI),
                                                      arc_length_mid_mm=round(np.radians(ARC_PSI[1] - ARC_PSI[0]) * (ARC_R + ARC_T / 2), 2),
                                                      section_mm2=round(ARC_T * np.radians(ARC_PSI[1] - ARC_PSI[0]) * (ARC_R + ARC_T / 2), 1)),
                             reference_straight_bar=dict(x=list(BAR_X), z=list(BAR_Z)), section_mm=[BAR_X[1] - BAR_X[0], BAR_Z[1] - BAR_Z[0]],
                             y=[round(IDLER_FACE_Y - IDLER_ARM_T, 2), round(HORN_FACE_Y + HORN_ARM_T, 2)]),
                    horn_arm=dict(y=[HORN_FACE_Y, round(HORN_FACE_Y + HORN_ARM_T, 2)], thickness=HORN_ARM_T, hub_r=HUB_R),
                    idler_arm=dict(y=[round(IDLER_FACE_Y - IDLER_ARM_T, 2), IDLER_FACE_Y], thickness=IDLER_ARM_T, hub_r=HUB_R),
                    neck_height_at_bar=BAR_Z[1] - BAR_Z[0],
                    pitch_hub=dict(axis_yz=list(PITCH_YZ_C), x=[PITCH_SLEEVE_X[0], PITCH_HUB_X1], r=PITCH_HUB_R,
                                   sleeve_bore_r=M3_SLEEVE[0], counterbore_r=PITCH_BORE_R, counterbore_from_x=PITCH_SLEEVE_X[1],
                                   rocker_pocket=dict(r=PITCH_CENTRE_R, roof_x=list(PITCH_ROCKER_ROOF_X)), driver_channel_r=PITCH_DRIVER_R),
                    centre_holes=dict(horn=dict(r=HORN_CENTRE_R, through=True), idler_pocket=dict(r=IDLER_CENTRE_R, to_y=IDLER_POCKET_Y)),
                    horn_sleeve_bores="teardrops toward +x, apex rounded 0.5",
                    rounding=dict(edges=S1_EDGE_R, roots=S1_ROOT_R, bar_corners=S1_BAR_EDGE_R, bed_rim=S1_BED_EDGE_R,
                                  hole_exits=S1_HOLE_EXIT_R, counterbore_floor=S1_FLOOR_R,
                                  how="by construction: 2D-rounded U section revolved about the roll axis, per-solid fillets before the "
                                      "cuts, cutters of revolution with rounded floors; no fillet pass on the finished part")),
        stage2=dict(frame="U section in the STS3250 case frame (registered roll case transform), plate bottom and yaw sites in the "
                          "yaw-local frame (origin YAW_P, v, w = +y from YAW_P, n = YAW_N)",
                    arms=dict(inner_faces_case_y=list(G_IN), ny_outer_case_y=G_NY_OUT, py_outer="the rear cover pad plane",
                              tip_case_x=G_TIP_X, z_lo=G_Z_LO, ny_z_hi=G_NY_Z_HI, tip_r=G_ARM_R, corner_r=G_CORNER_R,
                              py_z_edge=f"parallel to the yaw axis, {G_BORE_CLEAR} mm clear of the driver bore at (v +10.25, w 32.75)",
                              ny_ear_r=G_EAR_R),
                    roots_r=dict(py=G_ROOT_R[0], ny=G_ROOT_R[1]), roll_case_spacers_mm=dict(py=ROLL_SPACER[0], ny=ROLL_SPACER[1]),
                    plate=dict(n=list(PLATE_N), bed_n=PLATE_BED, v_hi=PLATE_V_HI, top=f"plane {G_END_GAP} mm below the roll case end face (case x {G_END_PLANE:.2f})",
                               pocket=POCKET, axis_hole_r=AXIS_HOLE_R),
                    yaw_sites=dict(v_w=YAW_SITES, sleeve_bore_r=SLEEVE_BORE_R, sleeve_len=YAW_TUBE["length"], sleeve_in_plate=YAW_SLEEVE_L,
                                   sleeve_n=list(YAW_TUBE_N), bed_chamfer=BED_CHAMFER,
                                   head_and_driver_bore_r=HEAD_POCKET_R, head_floor_r=HEAD_FLOOR_R),
                    front_pad=dict(r=G_PAD_R, ramp_r=G_PAD_RAMP_R),
                    rounding=dict(edges=G_EDGE_R, bed=G_BED_R, mouths=G_MOUTH_R, pockets=G_POCKET_R,
                                  how="by construction: 2D-rounded U section and side outlines, one all-convex fillet call on the body "
                                      "before the cuts, cutters with their own rounded edges / floors, cutter mouths filleted; sleeve "
                                      "bores' exit ends sharp"),
                    print_up="yaw-local n (plate bottom on the bed)"))


def build():
    import time
    t0 = time.time()
    T, holes, fits = registered()
    print(f"registered ({time.time() - t0:.1f} s): {fits}", flush=True)
    Ts = servo_transforms()
    s1, s1_slv, s1_sites = build_stage1(holes, pitch_horn_holes(Ts))
    print(f"stage 1 built ({time.time() - t0:.1f} s): {s1.volume:.0f} mm3, valid {s1.is_valid}", flush=True)
    design, SS = cover_mounts()
    s2, s2_slv, s2_sites, s2_spacers = build_stage2(T, holes, design, dict(SS.MOUNTS, NUT=SS.NUT))
    print(f"stage 2 built ({time.time() - t0:.1f} s): {s2.volume:.0f} mm3, valid {s2.is_valid}", flush=True)
    servos = build_servos(Ts)
    s3, s3_slv, s3_sites, s3_spacers = build_stage3(Ts)
    print(f"stage 3 built ({time.time() - t0:.1f} s): {s3.volume:.0f} mm3, valid {s3.is_valid}", flush=True)
    import stage4_y
    s4, s4_slv = stage4_y.build_stage4(STAGE4_REPORT, Ts)
    print(f"stage 4 built ({time.time() - t0:.1f} s): {s4.volume:.0f} mm3, valid {s4.is_valid}", flush=True)
    s4w, s4w_slv = stage4_y.build_wrist_block(STAGE4_REPORT)
    print(f"wrist block built ({time.time() - t0:.1f} s): {s4w.volume:.0f} mm3, valid {s4w.is_valid}", flush=True)
    print(f"servos placed ({time.time() - t0:.1f} s): {len(servos)} STS3250 members", flush=True)
    rows = {}
    for side, f in (("R_", lambda s: s), ("L_", mirror_x)):
        for base, sol, slv in ((S1, s1, s1_slv), (S2, s2, s2_slv), (S3, s3, s3_slv), (S4, s4, s4_slv), (S4W, s4w, s4w_slv)):
            nm = base.replace("R_", side, 1)
            r = _export(nm, [f(sol)]); mat, rho = _density(nm)
            r.update(material=mat, density_g_cm3=rho, mass_g=round(r["volume_mm3"] * rho * 1e-3, 2))
            rows[nm] = r
            rs = _export(nm + "_steel_sleeves", [f(s) for s in slv])
            rs.update(material="304 stainless", mass_g=round(rs["volume_mm3"] * 7.93e-3, 2)); rows[nm + "_steel_sleeves"] = rs
    for (s, j, m), shapes in servos.items():
        nm = servo_name(s, j, m)
        rows[nm] = _export(nm, shapes)
        rows[nm].update(material="Feetech STS3250 STEP member " + m)
    sites = {"stage1": s1_sites, "stage2": s2_sites, "stage3": s3_sites}
    for v in sites.values():
        for s in v:
            s["clamp"] = np.round(s["clamp"], 3).tolist(); s["head_face"] = np.round(s["head_face"], 3).tolist()
            if "washer" in s:
                s["washer"] = np.round(s["washer"], 3).tolist()
    rep = dict(owner="2026-11-20: build the blue and green U as drawn; collisions measured afterwards (Idle T-2e49mv)",
               frame="body frame of the selected manifest (+x R side, -y face, +z up); L = mirror x",
               selected_manifest=str(MANIFEST.relative_to(ROOT)), registered_instances=fits,
               roll_case_transform=np.round(T, 6).tolist(), sections_mm=sections(), sleeve_sites_R=sites,
               sleeves=dict(M3="set tube 4.5 x 3.1 (r 2.25 / 1.55) from the horn / idler / pitch horn face; roll horn 4, idler 3, "
                               "pitch 2, each under an ISO 7092 M3 washer (the pitch horn's DIN 433)",
                            M2="set tube 3.5 x 2.1 (r 1.75 / 1.05); +y roll case tube 0.8 inside the arm's inner face, the spacers "
                               "the same tube"),
               roll_case_spacers_R=[dict(label=lab, p0=np.round(a, 4).tolist(), p1=np.round(e, 4).tolist(), to_case_mm=g)
                                    for lab, a, e, g in s2_spacers],
               elbow_case_spacers_R=[dict(label=lab, p0=np.round(a, 4).tolist(), p1=np.round(e, 4).tolist(), to_case_mm=g)
                                     for lab, a, e, g in s3_spacers],
               cover_mounts_R=design, stage2=STAGE2_REPORT, stage3=STAGE3_REPORT, stage4=STAGE4_REPORT, parts=rows, seconds=round(time.time() - t0, 1),
               source=dict(path=_rel(__file__), sha256=_sha(__file__)))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cad-manifest.json").write_text(json.dumps(rep, indent=1) + "\n")
    for k, r in rows.items():
        if k.startswith("R_") or k.startswith("upper__R"):
            print(f"  {k:52s} {r['volume_mm3']:9.1f} mm3  {r.get('mass_g', '')} g  solids {r['solids']} valid {r['valid']}  {r['bounds_mm']}")
    print(f"wrote {(OUT / 'cad-manifest.json').relative_to(ROOT)} ({time.time() - t0:.1f} s)")


# ---------------------------------------------------------------------------------------------- candidate manifest
SPECS = {   # screw_plan.plan_connector specs (connector_screws.json format; not added to that file)
    "shoulder_u_stage1": {"clamped": ["{S}shoulder_pitch_to_roll_combined", "{S}shoulder_pitch_to_roll_combined_steel_sleeves"]
                                     + [f"{{S}}shoulder_u_roll_{g}_washer_{i}" for g in ("horn", "idler") for i in range(4)],
                          "groups": {"roll_horn": {"standard_part": "upper__{S}roll_STS3250_horn", "head": "ISO 7380-1",
                                                   "holes": [f"STS3250.horn+y.{k}" for k in range(1, 5)],
                                                   "name": "{S}shoulder_u_roll_horn_screw_{i}", "owning_link": "{S}shoulder_pitch_link"},
                                     "roll_idler": {"standard_part": "upper__{S}roll_STS3250_idler", "head": "ISO 7380-1",
                                                    "holes": [f"STS3250.idler-y.{k}" for k in range(1, 5)],
                                                    "name": "{S}shoulder_u_roll_idler_screw_{i}", "owning_link": "{S}shoulder_pitch_link"}}},
    # the pitch horn screws through the blue U's pitch hub (were today's M3x6 on the old C047 horn mesh, 0.4 mm proud)
    "shoulder_u_stage1_pitch": {"clamped": ["{S}shoulder_pitch_to_roll_combined", "{S}shoulder_pitch_to_roll_combined_steel_sleeves"]
                                           + [f"upper__{{S}}pitch_horn_washer{i}" for i in range(1, 5)],
                                "groups": {"pitch_horn": {"standard_part": "upper__{S}pitch_STS3250_horn", "head": "ISO 7380-1",
                                                          "holes": [f"STS3250.horn+y.{k}" for k in range(1, 5)],
                                                          "name": "{S}shoulder_u_pitch_horn_screw_{i}", "owning_link": "{S}shoulder_pitch_link"}}},
    # the yaw horn screws through stage 3 (were today's M3x6, heads 13-15 mm3 inside stage 3 and its sleeves)
    "stage3_yaw_horn": {"clamped": ["{S}upper_arm_yaw_to_elbow_combined", "{S}upper_arm_yaw_to_elbow_combined_steel_sleeves"]
                                   + [f"upper__{{S}}yaw_horn_washer{i}" for i in range(1, 5)],
                        "groups": {"yaw_horn": {"standard_part": "upper__{S}yaw_STS3250_horn", "head": "ISO 7380-1",
                                                "holes": [f"STS3250.horn+y.{k}" for k in range(1, 5)],
                                                "name": "{S}upper_arm_yaw_horn_screw_{i}", "owning_link": "{S}upper_arm"}}},
    # the elbow horn and idler screws through stage 4's cheeks (stage4_y.py, hardware set: horn cheek 4.98 on 4.5 x 3.1 x 4 tubes +
    # ISO 7092 washers -> M3x8 as the blue U's roll horn arm; idler cheek on 4.5 x 3.1 x 3 tubes + washers -> M3x6); were today's
    # M3x6 + washers on the horn only (the old stage 4 had no idler screws)
    "stage4_elbow": {"clamped": ["{S}forearm_elbow_to_wrist_combined", "{S}forearm_elbow_to_wrist_combined_steel_sleeves"]
                                + [f"{{S}}forearm_elbow_{g}_washer_{i}" for g in ("horn", "idler") for i in range(4)],
                     "groups": {"elbow_horn": {"standard_part": "upper__{S}elbow_STS3250_horn", "head": "ISO 7380-1",
                                               "holes": [f"STS3250.horn+y.{k}" for k in range(1, 5)],
                                               "name": "{S}forearm_elbow_horn_screw_{i}", "owning_link": "{S}forearm"},
                                "elbow_idler": {"standard_part": "upper__{S}elbow_STS3250_idler", "head": "ISO 7380-1",
                                                "holes": [f"STS3250.idler-y.{k}" for k in range(1, 5)],
                                                "name": "{S}forearm_elbow_idler_screw_{i}", "owning_link": "{S}forearm"}}},
    # the roll case screws: head on the sleeve (arm outer face .. inner face), a loose spacer (ROLL_SPACER) on to the case strip
    "shoulder_u_stage2": {"clamped": ["{S}shoulder_roll_to_yaw_combined", "{S}shoulder_roll_to_yaw_combined_steel_sleeves"]
                                     + [f"{{S}}shoulder_u_roll_case_{g}_spacer_{i}" for g in ("py", "ny") for i in range(2)],
                          "groups": {"roll_case_py": {"standard_part": "upper__{S}roll_STS3250_case", "head": "ISO 7380-1",
                                                      "holes": ["STS3250.case+y.3", "STS3250.case+y.4"],
                                                      "name": "{S}shoulder_u_roll_case_py_screw_{i}", "owning_link": "{S}shoulder_roll_link"},
                                     "roll_case_ny": {"standard_part": "upper__{S}roll_STS3250_case", "head": "ISO 7380-1",
                                                      "holes": ["STS3250.case-y.3", "STS3250.case-y.4"],
                                                      "name": "{S}shoulder_u_roll_case_ny_screw_{i}", "owning_link": "{S}shoulder_roll_link"}}},
    # the yaw case clamp on the green U's plate (4 sites): screws from the yaw case's defined -y holes (STS3250 aluminium,
    # M2 tapped 4.8 deep) through the plate's 3 mm set tube (2.0 in the plate, 1.0 out of it to the case strip, where a 1.0 spacer
    # and a 2 mm tube were until T-nbjes7); replaces the 4 PA2x7 / PA2x9.2
    # inherited from the old assembler (1.8 of 3.0 mm engaged, two heads 2.7 mm off their seat)
    # the heads sit on the washers inside the plate's r 2.25 head pockets: screw_plan's seat rays (r 1.9 / 2.3 / 2.7) read the
    # plate top (up to 7.9 mm thick) there, so this group's seat is found with rays inside the pocket (seat_radii_mm)
    "shoulder_u_stage2_yaw": {"clamped": ["{S}shoulder_roll_to_yaw_combined", "{S}shoulder_roll_to_yaw_combined_steel_sleeves"],
                              "seat_radii_mm": [1.2, 1.4],     # on the 3.5 x 2.1 tube top (r 1.05 .. 1.75; with the 3.0 tube 1.6 read its mouth fillet)
                              # the 4.8 mm tap depth is the community STEP's (Feetech gives none): choose the length 1 mm off
                              # the bottom (M2x10 reaches 4.8 = the bottom, tip margin 0.0; M2x8 engages 2.8 of 3.0, 2.0 clear).
                              # With the set's 2 mm tube (stack 3.2) M2x6 engages 2.3 and M2x8 4.3 with the tip 0.5 off the
                              # bottom, 0.5 inside the 1 mm wanted: the rule picks M2x8, the smaller miss
                              "tip_clear_mm": 1.0,
                              "groups": {"yaw_case": {"standard_part": "upper__{S}yaw_STS3250_case", "head": "ISO 7380-1",
                                                      "holes": [f"STS3250.case-y.{k}" for k in range(1, 5)],
                                                      "name": "{S}shoulder_u_yaw_case_screw_{i}", "owning_link": "{S}shoulder_roll_link"}}},
}
SET_SCREW_LENGTHS = HS.load()["screws"]["lengths_mm"]   # {thread: [mm]}: the lengths screw_plan.choose_length may pick
REMOVED = ([f"upper__{{S}}roll_case_{k}{i}" for k in ("PA2x7_", "washer", "spacer") for i in range(1, 5)]
           + [f"upper__{{S}}roll_horn_{k}{i}" for k in ("M3x6_", "washer") for i in range(1, 5)]
           + [f"upper__{{S}}yaw_case_PA2x7_{i}" for i in range(1, 5)] + [f"{{S}}yawcase_PA2x9p2_{i}" for i in range(1, 5)]
           + [f"upper__{{S}}{j}_horn_M3x6_{i}" for j in ("pitch", "yaw", "elbow") for i in range(1, 5)]
           + [f"upper__{{S}}elbow_horn_washer{i}" for i in range(1, 5)]     # stage 4's M3x8 heads bear on the horn cheek
           + [f"upper__{{S}}yaw_case_washer{i}" for i in range(1, 5)]
           + [f"upper__{{S}}yaw_case_spacer{i}" for i in range(1, 5)]   # the plate's yaw tubes run to the case strip (hardware set)
           + [f"upper__{{S}}elbow_case_spacer{i}" for i in (2, 4)]   # stage 3's lateral case spacers: the cheek's bosses (hardware set)
           # the cover posts on stage 2 are dropped (cover redesigned with the shell): their M3 screws / nuts go too
           + [f"{{S}}upper_arm_shell_{k}_{h}" for k in ("front", "rear") for h in ("M3x8", "M3_nut")])


WRIST_SCREW = ("M3", "ISO 7380-1", 10.0)  # thread, head, length of R/L_wrist_M3x10_1..4 (assemble_complete_fdm_body.bom.yaml):
                                          # through the palm and the 1.0 palm sleeve into the wrist nut (stage4_y.py), the
                                          # M3x8 the assembler places ended 1.0 into the nut
HAND_PALM = ROOT / "artifacts/robot/body/hand/parts/{S}palm_lower.npz"   # the hand's wrist piece (hand generator, robot/body/hand/hand.py)


def wrist_screws(parts, s4rep):
    """The 4 wrist screws per hand (R/L_wrist_M3x10_1..4, palm_lower -> stage 4), screw from below, and their 4 wrist nuts
    (R/L_wrist_M3_nut_1..4): screw rows with a mesh and a screw_plan in place of the assembler's bounds-only R/L_wrist_M3x8
    rows (renamed by length), nut rows new (a forearm cover nut's row and mesh turned onto the z axis, flats normal to y).
    Axis and opening from stage 4's palm sleeves (cad-manifest stage4 sleeves 'palm (x, y)', R; L = mirror x), the opening
    on the sleeve's bed end; the head seat is the hand's wrist piece's counterbore floor (the hand generator's R/L_palm_lower,
    HAND_PALM: the body's palm, not the old gripper palm of the input manifest), measured along the axis (screw_plan.stack_along_axis,
    rays inside its r 3.1 counterbore). The thread ends in the ISO 4032 nut on the sleeve's top
    end (wrist_nut_z): engagement_mm = full thread (less the point) inside the nut, protrusion_mm = tip past its top face.
    Numbering as the assembler: x 128 / 135 outer, y -3 / 5 inner. Returns log lines."""
    import copy
    sys.path.insert(0, str(ROOT / "robot/body/fastening"))
    import screw_plan as SP
    thr, head, L = WRIST_SCREW
    hs = SP.screw_spec(thr, "M", head)
    idx = {q["name"]: k for k, q in enumerate(parts)}
    palm = sorted((sl for sl in s4rep["sleeves"] if sl["hole"].startswith("palm")), key=lambda sl: (sl["at"][0], sl["at"][1]))
    log = []
    Rn = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])   # cover nut (axis y, flats normal to x) -> axis z, flats normal to y
    for s, sx in (("R_", 1.0), ("L_", -1.0)):
        pm = F.load_mesh(_rel(HAND_PALM.with_name(HAND_PALM.name.format(S=s))))
        nsrc = parts[idx[f"{s}fore_front_178_M3_nut"]]
        for i, sl in enumerate(palm, 1):
            nm = f"{s}wrist_{thr}x{L:g}_{i}"; old = f"{s}wrist_{thr}x8_{i}"
            op = np.array([sx * sl["at"][0], sl["at"][1], sl["at"][2]]); a = np.array([0.0, 0.0, -1.0])
            stk = SP.stack_along_axis([pm], op, a, radii=(2.4, 2.6, 2.8))
            sleeve_len = float(sl["shop"]["length"])
            into = L - hs["point_mm"] - stk["stack_mm"]                      # shank (less the point) past the opening
            nz0, nz1 = (z - sl["at"][2] for z in sl["wrist_nut_z"])         # nut faces above the opening
            eng = max(0.0, min(into, nz1) - nz0); prot = L - stk["stack_mm"] - nz1
            pl = dict(thread=thr, head_dia_mm=hs["dk"], head_height_mm=hs["k"], point_mm=hs["point_mm"], length_mm=L,
                      opening=op, axis_out=a, stack_mm=stk["stack_mm"])
            m = SP.screw_mesh(pl)
            f = PARTS_DIR / f"{nm}.npz"
            np.savez_compressed(f, vertices=np.asarray(m.vertices, float), faces=np.asarray(m.faces, np.int64))
            q = copy.deepcopy(parts[idx[old]])
            q.update(name=nm, physical_part_id=nm, bom_group=f"{s}wrist_{thr}x{L:g}", role="fastener_proxy", mesh=_rel(f), mesh_sha256=_sha(f),
                     mesh_units="mm", bounds_mm=[np.round(m.bounds[0], 3).tolist(), np.round(m.bounds[1], 3).tolist()],
                     volume_mm3=round(float(m.volume), 3), mass_kg=round(float(m.volume) * 7.85e-6, 7),
                     material=f"{head} {thr}x{L:g} through {s}palm_lower and the wrist block's palm sleeve into its wrist nut",
                     mass_basis="mesh volume x 7.85 g/cm3",
                     shoulder_u=f"from the wrist block's palm sleeve {sl['hole']} (robot/body/arm/stage4_y.py PALM_HOLES) by "
                                "robot/body/arm/shoulder_clevis.py wrist_screws: head on the palm counterbore floor, screw from below",
                     screw_plan=dict(hole_id=f"{S4W.replace('R_', s, 1)}:{sl['hole']}", thread_label=thr, head_standard=head, length_mm=L,
                                     point_mm=hs["point_mm"], stack_mm=stk["stack_mm"], head_gap_mm=stk["gap_mm"],
                                     stack_spread_mm=stk["spread_mm"], into_sleeve_mm=round(into, 3), sleeve_length_mm=sleeve_len,
                                     engagement_mm=round(eng, 3), protrusion_mm=round(prot, 3),
                                     terminal=f"ISO 4032 M3 nut {s}wrist_M3_nut_{i} on the sleeve's top end (stage4_y.py)"))
            parts[idx[old]] = q
            # the wrist nut: the cover nut's mesh turned onto the z axis, its bottom face on the sleeve's top end
            nn = f"{s}wrist_M3_nut_{i}"
            mn = F.load_mesh(nsrc["mesh"]).copy()
            mn.apply_translation(-mn.bounds.mean(axis=0))
            T = np.eye(4); T[:3, :3] = Rn; mn.apply_transform(T)
            mn.apply_translation([op[0], op[1], sl["wrist_nut_z"][0] - mn.bounds[0][2]])
            f = PARTS_DIR / f"{nn}.npz"
            np.savez_compressed(f, vertices=np.asarray(mn.vertices, float), faces=np.asarray(mn.faces, np.int64))
            qn = copy.deepcopy(nsrc)
            for k in ("native_step", "native_step_sha256", "native_step_offset_mm", "physical_part_id"):
                qn.pop(k, None)
            qn.update(name=nn, mesh=_rel(f), mesh_sha256=_sha(f), mesh_units="mm",
                      bounds_mm=[np.round(mn.bounds[0], 3).tolist(), np.round(mn.bounds[1], 3).tolist()],
                      shoulder_u=f"ISO 4032 M3 on the wrist block's palm sleeve {sl['hole']}, in its twin-nut slot in the floor "
                                 "(robot/body/arm/stage4_y.py PALM_HOLES; shoulder_clevis.py wrist_screws)")
            parts.append(qn)
            log.append(f"{nm}: {thr}x{L:g} from {sl['hole']}, stack {stk['stack_mm']}, {eng:.2f} mm thread in {nn}, tip {prot:.2f} past it")
    return log


def _rebuilt_row(p, r):
    """A manifest row p carried onto the rebuilt part r (cad-manifest parts row)."""
    import copy
    q = copy.deepcopy(p)
    for k in ("native_solid_count", "native_validity", "volume_mm3", "mass_kg", "mass_basis"):
        q.pop(k, None)
    q.update(native_step=r["native_step"], native_step_sha256=r["native_step_sha256"], mesh=r["mesh"], mesh_sha256=r["mesh_sha256"],
             mesh_units="mm", bounds_mm=r["bounds_mm"], volume_mm3=r["volume_mm3"], native_solid_count=r["solids"],
             mass_kg=round(r["mass_g"] / 1000.0, 6),
             mass_basis=(f"native STEP volume x {r['density_g_cm3']} g/cm3 ({r['material']}, part setting material)"
                         if "density_g_cm3" in r else "304 SS sleeves, native STEP volume x 7.93 g/cm3"),
             shoulder_u="rebuilt by robot/body/arm/shoulder_clevis.py build (owner 2026-11-20, blue / green U)")
    return q


def manifest():
    import copy
    sys.path.insert(0, str(ROOT / "robot/body/fastening"))
    import interfaces as I
    import screw_plan as SP
    man = json.loads(MANIFEST.read_text())
    cad = json.loads((OUT / "cad-manifest.json").read_text())["parts"]
    by = {p["name"]: p for p in man["parts"]}
    removed = {r.replace("{S}", s) for r in REMOVED for s in ("R_", "L_")}
    parts, log = [], []
    for p in man["parts"]:
        n = p["name"]
        if n in removed:
            log.append(f"{n}: removed (replaced by a screw generated from its defined hole, or no longer used)"); continue
        if n in cad:
            parts.append(_rebuilt_row(p, cad[n])); log.append(f"{n}: rebuilt"); continue
        parts.append(p)
    # the wrist block (new with the inline hand servo): its rows copy stage 4's
    have = {q["name"] for q in parts}
    for s in ("R_", "L_"):
        for suf in ("", "_steel_sleeves"):
            nm = S4W.replace("R_", s, 1) + suf
            if nm in cad and nm not in have:
                q = _rebuilt_row(by[S4.replace("R_", s, 1) + suf], cad[nm])
                q.update(name=nm, physical_part_id=nm)
                parts.append(q); log.append(f"{nm}: added (stage4_y.py build_wrist_block)")
    # the shoulder servos: the old C047 rows are replaced by the STS3250 STEP members (servo_name); the case row keeps the
    # servo's catalogue mass and motor identity, horn / idler are inside that mass
    old = {f"upper__{s}{j}_{OLD_MEMBER[m]}": (s, j, m) for s in ("R_", "L_") for j in SERVO_JOINTS for m in SERVO_MEMBERS
           if m != "shaft"}
    keep_parts = []
    for p in parts:
        if p["name"] in old:
            log.append(f"{p['name']}: replaced by {servo_name(*old[p['name']])}"); continue
        keep_parts.append(p)
    parts = keep_parts
    for s in ("R_", "L_"):
        for j in SERVO_JOINTS:
            for m in SERVO_MEMBERS:
                n = servo_name(s, j, m)
                if n not in cad:
                    continue
                r = cad[n]
                src = by.get(f"upper__{s}{j}_{OLD_MEMBER[m]}") or by[f"upper__{s}{j}_C047_main_horn"]
                q = copy.deepcopy(src)
                for k in ("native_solid_count", "native_validity", "volume_mm3", "shoulder_u"):
                    q.pop(k, None)
                if m != "case":
                    q.pop("motor", None); q.pop("mass_kg", None); q.pop("mass_basis", None)
                # a new idler row copies its horn's row: it turns with the horn (same link)
                q.update(name=n, physical_part_id=n, native_step=r["native_step"], native_step_sha256=r["native_step_sha256"],
                         mesh=r["mesh"], mesh_sha256=r["mesh_sha256"], mesh_units="mm", bounds_mm=r["bounds_mm"],
                         volume_mm3=r["volume_mm3"], native_solid_count=r["solids"],
                         role={"case": "motor", "shaft": SHAFT_ROLE}.get(m, "output"),
                         shoulder_u=f"Feetech STS3250 STEP member {m} (solids {list(SERVO_MEMBERS[m])}) placed with the transform "
                                    f"registered on the old C047 mesh (robot/body/fastening/interfaces.py)")
                parts.append(q); log.append(f"{n}: added")
    # hardware that sat on the old C047 horn meshes, re-seated on the STS3250 members: the rocker screws move with their
    # horn face (0.4 mm toward the case), the pitch horn washers with the pitch sleeves' exit plane (+0.02 mm)
    Ts = servo_transforms()
    moves = {}
    for s in ("R_", "L_"):
        for j in SERVO_JOINTS:
            Tn, To = Ts[(s, j, "horn")], _REG[(s, j, "horn")]
            pc = np.array([-25.5, 9.2, 0.0])
            if j == "elbow":
                continue
            moves[f"upper__{s}{j}_central_rocker_M3x6"] = (Tn[:3, :3] @ pc + Tn[:3, 3]) - (To[:3, :3] @ pc + To[:3, 3])
    # the elbow rocker screw (the horn screws come from the defined holes, SPECS stage4_elbow): moved with the horn's
    # hole-pattern centre from the old C047 horn mesh's registered pose to the STS3250 horn's (the R C047 horn registers
    # mirrored and the members are turned 90 / 180 deg about the output axis onto the same 4-hole pattern, so only the
    # centre's shift is carried over, as for the shoulder rocker screws)
    hc = np.mean([np.array(h["opening_mm"], float) for h in json.loads(I.DEFS.read_text())["motors"]["STS3250"]["mount_holes"]
                  if h["member"] == "horn"], axis=0)
    for s in ("R_", "L_"):
        Tn, To = Ts[(s, "elbow", "horn")], _REG[(s, "elbow", "horn")]
        d = (Tn[:3, :3] @ hc + Tn[:3, 3]) - (To[:3, :3] @ hc + To[:3, 3])
        moves[f"upper__{s}elbow_central_rocker_M3x6"] = d
    # the pitch / yaw horn washers: DIN 433 M3 (6 x 3.2 x 0.5) on the horn sleeves' exit, each at the hole nearest the old
    # one (the old 3.2/6 x 1 washers, no standard size, were modelled inside the sleeves)
    import trimesh
    defs = json.loads(I.DEFS.read_text())["motors"]["STS3250"]
    hh = [np.array(h["opening_mm"], float) for h in defs["mount_holes"] if h["member"] == "horn"]
    ro, ri, tw = HORN_WASHER
    for q in parts:
        for s in ("R_", "L_"):
            for j in ("pitch", "yaw"):
                if not q["name"].startswith(f"upper__{s}{j}_horn_washer"):
                    continue
                T = Ts[(s, j, "horn")]; a = T[:3, :3] @ np.array([0.0, 1.0, 0.0])
                c_old = F.load_mesh(q["mesh"]).bounds.mean(0)
                o = min((T[:3, :3] @ h + T[:3, 3] for h in hh), key=lambda x: np.linalg.norm(x - c_old))
                w = trimesh.creation.annulus(r_min=ri, r_max=ro, height=tw, sections=64)
                w.apply_translation([0, 0, tw / 2])
                z = np.array([0.0, 0.0, 1.0]); R = trimesh.geometry.align_vectors(z, a)
                sl = PITCH_TUBE["length"] if j == "pitch" else S3_YAW_TUBE["length"]    # the pitch hub's / stage 3's set tube, in its counterbore
                w.apply_transform(R); w.apply_translation(o + a * (sl + HORN_FACE_OFF))
                f = PARTS_DIR / f"{q['name']}.npz"
                np.savez_compressed(f, vertices=np.asarray(w.vertices, float), faces=np.asarray(w.faces, np.int64))
                q.update(mesh=_rel(f), mesh_sha256=_sha(f), bounds_mm=[np.round(w.bounds[0], 3).tolist(), np.round(w.bounds[1], 3).tolist()],
                         volume_mm3=round(float(w.volume), 3), mass_kg=round(float(w.volume) * 7.93e-6, 7),
                         shoulder_u="DIN 433 M3 washer on the horn sleeve exit (robot/body/arm/shoulder_clevis.py manifest)")
                q.pop("native_step", None); q.pop("native_step_sha256", None)
                log.append(f"{q['name']}: DIN 433 M3 on {np.round(o + a * sl, 3).tolist()}")
    def ring(r0, r1, a, b):
        L = float(np.linalg.norm(b - a)); ax = (b - a) / L
        w = trimesh.creation.annulus(r_min=r0, r_max=r1, height=L, sections=64)
        w.apply_translation([0, 0, L / 2]); w.apply_transform(trimesh.geometry.align_vectors([0.0, 0.0, 1.0], ax)); w.apply_translation(a)
        return w, L
    # the blue U's roll horn and idler washers (hardware set: ISO 7092 M3 on each set tube's head end, in the arm's counterbore;
    # cad-manifest sleeve_sites_R stage1 'washer', R; L = mirror x), rows as the pitch horn washers
    wt = M3_WASHER
    for s, sx in (("R_", 1.0), ("L_", -1.0)):
        for site in json.loads((OUT / "cad-manifest.json").read_text())["sleeve_sites_R"]["stage1"]:
            if "washer" not in site:
                continue
            g = "horn" if "horn+y" in site["hole"] else "idler"; i = int(site["hole"].split(".")[-1]) - 1
            a_, b_ = (np.array(p) * [sx, 1, 1] for p in site["washer"])
            nm = f"{s}shoulder_u_roll_{g}_washer_{i}"
            w, L = ring(wt["inner_dia_mm"] / 2, wt["outer_dia_mm"] / 2, a_, b_)
            f = PARTS_DIR / f"{nm}.npz"
            np.savez_compressed(f, vertices=np.asarray(w.vertices, float), faces=np.asarray(w.faces, np.int64))
            q = copy.deepcopy(by["upper__R_pitch_horn_washer1"])
            for k in ("native_step", "native_step_sha256", "native_step_offset_mm"):
                q.pop(k, None)
            q.update(name=nm, physical_part_id=nm, owning_link=f"{s}shoulder_pitch_link", mesh=_rel(f), mesh_sha256=_sha(f), mesh_units="mm",
                     bounds_mm=[np.round(w.bounds[0], 3).tolist(), np.round(w.bounds[1], 3).tolist()],
                     volume_mm3=round(float(w.volume), 3), mass_kg=round(float(w.volume) * 7.93e-6, 7),
                     shoulder_u=f"ISO 7092 M3 washer on the roll {g} arm's set tube, in its counterbore under the head (robot/body/arm/shoulder_clevis.py manifest)")
            parts.append(q); log.append(f"{nm}: ISO 7092 M3 at {site['hole']}")
    # stage 4's elbow horn and idler washers (hardware set: ISO 7092 M3 on each set tube's head end, in the cheek's recess;
    # cad-manifest stage4 sleeves 'washer', R; L = mirror x), rows as the blue U's
    for s, sx in (("R_", 1.0), ("L_", -1.0)):
        for sl in json.loads((OUT / "cad-manifest.json").read_text())["stage4"]["sleeves"]:
            if "washer" not in sl:
                continue
            g = "horn" if "horn+y" in sl["hole"] else "idler"; i = int(sl["hole"].split(".")[-1]) - 1
            a_, b_ = (np.array(p) * [sx, 1, 1] for p in sl["washer"])
            nm = f"{s}forearm_elbow_{g}_washer_{i}"
            w, L = ring(wt["inner_dia_mm"] / 2, wt["outer_dia_mm"] / 2, a_, b_)
            f = PARTS_DIR / f"{nm}.npz"
            np.savez_compressed(f, vertices=np.asarray(w.vertices, float), faces=np.asarray(w.faces, np.int64))
            q = copy.deepcopy(by["upper__R_pitch_horn_washer1"])
            for k in ("native_step", "native_step_sha256", "native_step_offset_mm"):
                q.pop(k, None)
            q.update(name=nm, physical_part_id=nm, owning_link=f"{s}forearm", mesh=_rel(f), mesh_sha256=_sha(f), mesh_units="mm",
                     bounds_mm=[np.round(w.bounds[0], 3).tolist(), np.round(w.bounds[1], 3).tolist()],
                     volume_mm3=round(float(w.volume), 3), mass_kg=round(float(w.volume) * 7.93e-6, 7),
                     shoulder_u=f"ISO 7092 M3 washer on stage 4's elbow {g} cheek set tube, in its recess under the head (robot/body/arm/stage4_y.py)")
            parts.append(q); log.append(f"{nm}: ISO 7092 M3 at {sl['hole']}")
    # stage 3's lateral elbow-case washers: ISO 7092 M2 2.2 / 4.5 x 0.3 on the cheek's bed face (hardware set; was the shop
    # DIN 433 of the same size, before that a measured 2.2/3.8 x 0.5), on its source part's axis, the face toward the cheek kept
    # (arm_shell's lower cover tab follows the washer). The spacers under the cheek are gone (REMOVED: the cheek's bosses fill the
    # case gap, the 4 mm tube runs to the case)
    for q in parts:
        if not any(q["name"] == f"upper__{s}elbow_case_washer{k}" for s in ("R_", "L_") for k in ("2", "4")):
            continue
        b = np.asarray(q["bounds_mm"], float); sx = 1.0 if b[:, 0].mean() > 0 else -1.0
        yz = b[:, 1:].mean(0)
        x0 = b[0, 0] if sx > 0 else b[1, 0]; ro, ri, t = S3_WASHER
        x1 = x0 + sx * t; what = f"ISO 7092 M2 washer 2.2 / 4.5 x 0.3 ({SHOP_M2_WASHER}) on stage 3's cheek bed face"
        w, L = ring(ri, ro, np.array([x0, *yz]), np.array([x1, *yz]))
        f = PARTS_DIR / f"{q['name']}.npz"
        np.savez_compressed(f, vertices=np.asarray(w.vertices, float), faces=np.asarray(w.faces, np.int64))
        q.update(mesh=_rel(f), mesh_sha256=_sha(f), bounds_mm=[np.round(w.bounds[0], 3).tolist(), np.round(w.bounds[1], 3).tolist()],
                 volume_mm3=round(float(w.volume), 3), mass_kg=round(float(w.volume) * 7.93e-6, 7), shoulder_u=what)
        q.pop("native_step", None); q.pop("native_step_sha256", None)
        log.append(f"{q['name']}: {what}")
    # the roll case spacers (T-rvhrzk 2026-11-29): 304 tube 3.2 x 2.2 (the sleeve stock) cut to ROLL_SPACER, between each roll
    # case sleeve's inner end and the case strip (cad-manifest roll_case_spacers_R; L = mirror x); rows as the yaw case spacers
    templ = by["upper__R_yaw_case_spacer1"]
    for s, sx in (("R_", 1.0), ("L_", -1.0)):
        for sp in json.loads((OUT / "cad-manifest.json").read_text())["roll_case_spacers_R"]:
            g = "py" if "+y" in sp["label"] else "ny"; i = int(sp["label"][-1]) - 3
            a, b = np.array(sp["p0"]) * [sx, 1, 1], np.array(sp["p1"]) * [sx, 1, 1]
            L = float(np.linalg.norm(b - a)); ax = (b - a) / L
            w = trimesh.creation.annulus(r_min=M2_SLEEVE[1], r_max=M2_SLEEVE[0], height=L, sections=64)
            w.apply_translation([0, 0, L / 2])
            w.apply_transform(trimesh.geometry.align_vectors([0.0, 0.0, 1.0], ax)); w.apply_translation(a)
            nm = f"{s}shoulder_u_roll_case_{g}_spacer_{i}"
            f = PARTS_DIR / f"{nm}.npz"
            np.savez_compressed(f, vertices=np.asarray(w.vertices, float), faces=np.asarray(w.faces, np.int64))
            q = copy.deepcopy(templ)
            q.update(name=nm, physical_part_id=nm, owning_link=f"{s}shoulder_roll_link", mesh=_rel(f), mesh_sha256=_sha(f),
                     bounds_mm=[np.round(w.bounds[0], 3).tolist(), np.round(w.bounds[1], 3).tolist()],
                     volume_mm3=round(float(w.volume), 3), mass_kg=round(float(w.volume) * 7.93e-6, 7),
                     shoulder_u=f"shop M2 spacer 3.0 x 2.1 x {L:.1f} ({SHOP_M2_SLEEVE}) under the {sp['label']} sleeve, on to the case strip "
                                f"(robot/body/arm/shoulder_clevis.py manifest)")
            q.pop("native_step", None); q.pop("native_step_sha256", None)
            parts.append(q); log.append(f"{nm}: spacer {L:.2f} mm at {sp['label']}")
    for q in parts:
        if q["name"] in moves:
            d = moves[q["name"]]
            m = F.load_mesh(q["mesh"]).copy(); m.apply_translation(d)
            f = PARTS_DIR / f"{q['name']}.npz"
            np.savez_compressed(f, vertices=np.asarray(m.vertices, float), faces=np.asarray(m.faces, np.int64))
            q.update(mesh=_rel(f), mesh_sha256=_sha(f), bounds_mm=[np.round(m.bounds[0], 3).tolist(), np.round(m.bounds[1], 3).tolist()])
            q.pop("native_step", None); q.pop("native_step_sha256", None)
            log.append(f"{q['name']}: re-seated by {np.round(d, 3).tolist()} mm on the STS3250 member")
    # stage 4's forearm cover mounts (stage4_y.py COVER; cad-manifest stage4 sleeves / nuts, R; L = mirror x): each nut moved
    # along its axis onto its sleeve's inner end in the hex pocket, each cover screw an ISO 7380-1 of the length the report
    # chose (head face on the cover unchanged, 0.5..2.0 mm through the nut), named by that length
    s4rep = json.loads((OUT / "cad-manifest.json").read_text())["stage4"]
    hs = SP.screw_spec("M3", "M", "ISO 7380-1")
    idx = {q["name"]: k for k, q in enumerate(parts)}
    for s, sx in (("R_", 1.0), ("L_", -1.0)):
        for nut in s4rep["nuts"]:
            q = parts[idx[f"{s}fore_{nut['name']}_M3_nut"]]
            m = F.load_mesh(q["mesh"]).copy()
            out_face = m.bounds[0][1] if nut["y0"] < 0 else m.bounds[1][1]       # the face toward the cover
            d = np.array([0.0, nut["y0"] - out_face, 0.0]); m.apply_translation(d)
            f = PARTS_DIR / f"{q['name']}.npz"
            np.savez_compressed(f, vertices=np.asarray(m.vertices, float), faces=np.asarray(m.faces, np.int64))
            q.update(mesh=_rel(f), mesh_sha256=_sha(f), bounds_mm=[np.round(m.bounds[0], 3).tolist(), np.round(m.bounds[1], 3).tolist()],
                     shoulder_u="ISO 4032 M3 in the wrist block's hex pocket on its cover sleeve's inner end (robot/body/arm/stage4_y.py COVER)")
            # The translated nut mesh is generated here. The old shell-hardware STEPs are absent from the blob index.
            for k in ("native_step", "native_step_sha256", "native_step_offset_mm"):
                q.pop(k, None)
            log.append(f"{q['name']}: moved {np.round(d, 3).tolist()} onto the wrist block's sleeve")
        for sl in s4rep["sleeves"]:
            if not sl.get("cover"):
                continue
            half, tag = sl["cover"].split("_"); L = float(sl["screw_mm"]); out = -1.0 if half == "front" else 1.0
            old = f"{s}fore_{half}_M3x8_{tag}"; nm = f"{s}fore_{half}_M3x{L:g}_{tag}"
            pl = dict(thread="M3", head_dia_mm=hs["dk"], head_height_mm=hs["k"], point_mm=hs["point_mm"], length_mm=L, stack_mm=0.0,
                      opening=np.array([sx * sl["at"][0], sl["head_face_y"], sl["at"][2]]), axis_out=np.array([0.0, out, 0.0]))
            m = SP.screw_mesh(pl)
            f = PARTS_DIR / f"{nm}.npz"
            np.savez_compressed(f, vertices=np.asarray(m.vertices, float), faces=np.asarray(m.faces, np.int64))
            q = copy.deepcopy(parts[idx[old]])
            for k in ("native_step", "native_step_sha256", "native_step_offset_mm"):
                q.pop(k, None)
            q.update(name=nm, mesh=_rel(f), mesh_sha256=_sha(f), mesh_units="mm",
                     bounds_mm=[np.round(m.bounds[0], 3).tolist(), np.round(m.bounds[1], 3).tolist()],
                     volume_mm3=round(float(m.volume), 3), mass_kg=round(float(m.volume) * 7.85e-6, 7),
                     shoulder_u=f"ISO 7380-1 M3x{L:g} through the forearm cover and the wrist block's sleeve into its nut, "
                                f"{sl['protrusion_mm']} mm past it (robot/body/arm/stage4_y.py COVER)")
            if "physical_part_id" in q:
                q["physical_part_id"] = nm
            parts[idx[old]] = q
            log.append(f"{old}: replaced by {nm}")
    log += wrist_screws(parts, s4rep)
    for q in parts:
        if q["name"] in (S4, S4.replace("R_", "L_", 1)):
            q["print_orientation"] = S4_PRINT
        if q["name"] in (S4W, S4W.replace("R_", "L_", 1)):
            q["print_orientation"] = S4W_PRINT
    body = F.Body(dict(man, parts=parts))
    need = {servo_name(s, j, m) for s in ("R_", "L_") for j in SERVO_JOINTS for m in SERVO_MEMBERS}
    sub = dict(man, parts=[p for p in parts if p["name"] in need or p.get("motor")])
    iface = I.instances(F.Body(sub), sub)
    inst = {r["part"]: {k: r[k] for k in ("fit_rms_mm", "member", "mirrored", "modelled_with", "hole_snap")} for r in iface["instances"] if r["part"] in need}
    steel = 7.85e-3
    srows, plans = [], []
    for s in ("R_", "L_"):
        for conn, spec in SPECS.items():
            for pl in SP.plan_connector(body, iface, conn, s, spec=spec):
                if spec.get("seat_radii_mm"):
                    stk = SP.stack_along_axis([body.mesh(n) for n in pl["clamped"]], pl["opening"], pl["axis_out"],
                                              radii=tuple(spec["seat_radii_mm"]))
                    pl.update(stack_mm=stk["stack_mm"], head_gap_mm=stk["gap_mm"], stack_spread_mm=stk["spread_mm"], stack_rays=stk["rays"])
                # the length from the hardware set's lengths (screw_plan's are the head standard's whole series, M3x5 among them)
                hs = SP.screw_spec(pl["thread"], pl["family"], pl["head_standard"])
                clear = float(spec.get("tip_clear_mm", 0.0))
                pick = SP.choose_length(pl["stack_mm"], pl["hole_depth_mm"] - clear, pl["reference_engagement_mm"], SET_SCREW_LENGTHS[pl["thread"]], hs["point_mm"])
                pick["tip_margin_mm"] = round(pick["tip_margin_mm"] + clear, 3)
                pl.update(**pick)
                pl["bom_group"] = f"{s}{pl['group']}_{pl['thread_label']}x{pick['length_mm']:g}"
                m = SP.screw_mesh(pl); nm = pl["name"]
                f = PARTS_DIR / f"{nm}.npz"
                np.savez_compressed(f, vertices=np.asarray(m.vertices, float), faces=np.asarray(m.faces, np.int64))
                lbl = f"{pl['thread_label']}x{pl['length_mm']:g}"
                keep = ("hole_id", "thread_label", "head_standard", "length_mm", "stack_mm", "head_gap_mm", "engagement_mm",
                        "reference_engagement_mm", "hole_depth_mm", "tip_margin_mm", "shortfall_mm", "overrun_mm", "stack_change_to_fit_mm")
                srows.append(dict(name=nm, physical_part_id=nm, bom_group=pl["bom_group"], owning_link=pl["owning_link"], role="fastener_proxy",
                                  mesh=_rel(f), mesh_sha256=_sha(f), mesh_units="mm",
                                  bounds_mm=[np.round(m.bounds[0], 3).tolist(), np.round(m.bounds[1], 3).tolist()],
                                  volume_mm3=round(float(m.volume), 3), mass_kg=round(float(m.volume) * steel / 1000.0, 7),
                                  material=f"{pl['head_standard']} {lbl} into {pl['hole_id'].split(':')[1]} ({pl['terminal_material']})",
                                  color=[195, 204, 214, 255], display_group="mechanism", display_groups=["mechanism"],
                                  overlay_id="actuators_and_hardware", parent_assembly="complete_fdm_ape_body_assembly",
                                  inspection_reference=False, mass_basis="mesh volume x 7.85 g/cm3",
                                  shoulder_u="generated from its defined hole by robot/body/fastening/screw_plan.py",
                                  screw_plan={k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v) for k, v in pl.items() if k in keep}))
                plans.append(srows[-1])
    # the medial elbow case screws (ISO 7380-1): the case +y holes are defined M2 tapped in aluminium, so the thread family
    # comes from the hole's terminal material as screw_plan picks it (machine M2, as the yaw case screws); length chosen
    # from the defined hole and the stack (spacer + sleeve, read on the steel: r 1.3 / 1.5), head on the sleeve
    hs = SP.screw_spec("M2", "M", "ISO 7380-1")
    fams = SP.standards()["families_by_terminal_material"]
    for s in ("R_", "L_"):
        cm = [body.mesh(n) for n in [f"{s}upper_arm_yaw_to_elbow_combined", f"{s}upper_arm_yaw_to_elbow_combined_steel_sleeves"]]
        for i, h in enumerate(SP.hole_positions(iface, servo_name(s, "elbow", "case"), list(S3_MED)), 1):
            fam = fams[h["terminal_material"]]["family"]; thr = "M2" if fam == "M" else "PA2"
            stk = SP.stack_along_axis(cm, h["opening"], h["axis_out"], radii=(1.3, 1.5))
            pick = SP.choose_length(stk["stack_mm"], h["depth_mm"], h["reference_engagement_mm"], SET_SCREW_LENGTHS["M2"], hs["point_mm"])
            pl = dict(thread="M2", head_dia_mm=hs["dk"], head_height_mm=hs["k"], point_mm=hs["point_mm"], opening=np.asarray(h["opening"], float),
                      axis_out=np.asarray(h["axis_out"], float), stack_mm=stk["stack_mm"], head_gap_mm=stk["gap_mm"], hole_id=h["hole_id"],
                      thread_label=thr, head_standard="ISO 7380-1", hole_depth_mm=h["depth_mm"],
                      reference_engagement_mm=h["reference_engagement_mm"], **pick)
            m = SP.screw_mesh(pl); nm = f"upper__{s}elbow_case_{thr}x{pick['length_mm']:g}_med_{i}"
            f = PARTS_DIR / f"{nm}.npz"
            np.savez_compressed(f, vertices=np.asarray(m.vertices, float), faces=np.asarray(m.faces, np.int64))
            keep = ("hole_id", "thread_label", "head_standard", "length_mm", "stack_mm", "head_gap_mm", "engagement_mm",
                    "reference_engagement_mm", "hole_depth_mm", "tip_margin_mm", "shortfall_mm", "overrun_mm", "stack_change_to_fit_mm")
            srows.append(dict(name=nm, physical_part_id=nm, bom_group=f"{s}elbow_case_med_{thr}x{pick['length_mm']:g}", owning_link=f"{s}upper_arm",
                              role="fastener_proxy", mesh=_rel(f), mesh_sha256=_sha(f), mesh_units="mm",
                              bounds_mm=[np.round(m.bounds[0], 3).tolist(), np.round(m.bounds[1], 3).tolist()],
                              volume_mm3=round(float(m.volume), 3), mass_kg=round(float(m.volume) * steel / 1000.0, 7),
                              material=f"ISO 7380-1 {thr}x{pick['length_mm']:g} into {h['hole_id'].split(':')[1]} ({h['terminal_material']})",
                              color=[195, 204, 214, 255], display_group="mechanism", display_groups=["mechanism"],
                              overlay_id="actuators_and_hardware", parent_assembly="complete_fdm_ape_body_assembly",
                              inspection_reference=False, mass_basis="mesh volume x 7.85 g/cm3",
                              shoulder_u="stage 3 medial arm: length from its defined hole by robot/body/fastening/screw_plan.py",
                              screw_plan={k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v) for k, v in pl.items() if k in keep}))
            print(f"  {nm:36s} stack {stk['stack_mm']} gap {stk['gap_mm']} eng {pick['engagement_mm']} (ref {h['reference_engagement_mm']}) "
                  f"tip margin {pick['tip_margin_mm']} shortfall {pick['shortfall_mm']} overrun {pick['overrun_mm']}")
    parts += srows
    log += [f"{r['name']}: {r['screw_plan']['thread_label']}x{r['screw_plan']['length_mm']:g} into {r['screw_plan']['hole_id']}" for r in srows]
    import hashlib
    man["parts"] = parts
    man["study_id"] = man["result_id"] = "cove50-shoulder-u"
    man["shoulder_u"] = dict(idle_task="T-2e49mv (parent T-ce88t9)", owner="2026-11-20: build the blue and green U as drawn, then fix collisions",
                             source_manifest=str(MANIFEST.relative_to(ROOT)), source_manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
                             cad_manifest=_rel(OUT / "cad-manifest.json"), registered_instances=inst, screw_specs=SPECS, changes=log,
                             note="Kinematics (joints, ranges) unchanged. The pitch-horn interface, its screws, the rocker screws and "
                                  "the yaw-case washers and spacers are today's; the yaw-case screws come from its defined holes.")
    CANDIDATE.write_text(json.dumps(man, indent=1) + "\n")
    print(f"wrote {CANDIDATE.relative_to(ROOT)} ({len(parts)} parts)")
    print("instances:", json.dumps(inst))
    for r in srows:
        if r["name"].startswith("R_"):
            sp = r["screw_plan"]
            print(f"  {r['name']:36s} {sp['thread_label']}x{sp['length_mm']:g} {sp['hole_id']:44s} stack {sp['stack_mm']} gap {sp['head_gap_mm']} "
                  f"eng {sp['engagement_mm']} (ref {sp['reference_engagement_mm']}) tip margin {sp['tip_margin_mm']} shortfall {sp['shortfall_mm']} overrun {sp['overrun_mm']}")


# ---------------------------------------------------------------------------------------------- standing overlaps
NEW_R = [S1, S1 + "_steel_sleeves", S2, S2 + "_steel_sleeves", IDLER]


def _subjects(man):
    return NEW_R + [p["name"] for p in man["parts"] if p["name"].startswith("R_shoulder_u_")]


def collide(write=True):
    """Exact standing overlap volume (manifold3d booleans) of every new R part (stages, sleeves, idler, new screws)
    against every other part whose box comes within 1 mm; also the overlap meshes (for the collision image)."""
    import manifold3d as M
    import trimesh
    man = json.loads(CANDIDATE.read_text())
    body = F.Body(man)
    subj = _subjects(man)

    def mf(m):
        return M.Manifold(M.Mesh(vert_properties=np.asarray(m.vertices, np.float32), tri_verts=np.asarray(m.faces, np.uint32)))
    cache, rows, meshes = {}, [], []
    def get(n):
        if n not in cache:
            m = body.mesh(n)
            cache[n] = mf(m) if m.is_watertight else None
        return cache[n]
    names = list(body.parts)
    for a in subj:
        ma = body.mesh(a); lo, hi = ma.bounds
        for b in names:
            if b == a or (b in subj and subj.index(b) < subj.index(a)):
                continue
            pb = body.parts[b]
            mb = body.mesh(b)
            blo, bhi = mb.bounds
            if np.any(blo > hi + 1.0) or np.any(bhi < lo - 1.0):
                continue
            A, B = get(a), get(b)
            if A is None or B is None:
                rows.append(dict(a=a, b=b, overlap_mm3=None, note="not watertight")); continue
            X = A ^ B
            v = float(X.volume())
            if v > 1e-3:
                xm = X.to_mesh(); tm = trimesh.Trimesh(np.asarray(xm.vert_properties)[:, :3], np.asarray(xm.tri_verts), process=False)
                rows.append(dict(a=a, b=b, link_a=body.parts[a]["owning_link"], link_b=pb["owning_link"], overlap_mm3=round(v, 2),
                                 depth_box_mm=np.round(tm.bounds[1] - tm.bounds[0], 2).tolist(), centre_mm=np.round(tm.bounds.mean(0), 1).tolist()))
                meshes.append((a, b, tm))
    rows.sort(key=lambda r: -(r["overlap_mm3"] or 0))
    if write:
        (OUT / "standing-overlaps.json").write_text(json.dumps(dict(manifest=_rel(CANDIDATE), rows=rows), indent=1) + "\n")
        for r in rows:
            print(f"  {r['a']:44s} x {r['b']:44s} {r['overlap_mm3']} mm3  box {r.get('depth_box_mm')}  at {r.get('centre_mm')}")
    return rows, meshes


def _is_collision(a, b, man):
    """Pairs drawn red: not a generated screw in the standard part it threads into (modelled thread overlap), not a
    part with its own sleeves, not today's unchanged pitch-horn screws / washers (stale hardware models of the kept
    pitch interface, the same overlap as today)."""
    by = {p["name"]: p for p in man["parts"]}
    for s, o in ((a, b), (b, a)):
        hid = (by.get(s, {}).get("screw_plan") or {}).get("hole_id", "")
        if hid and hid.split(":")[0] == o:
            return False
        if o == s + "_steel_sleeves":
            return False
        if o.startswith("upper__R_pitch_horn_") or o.startswith("upper__R_pitch_central_rocker"):
            return False
    return True


# ---------------------------------------------------------------------------------------------- owner images
VIEW_LO, VIEW_HI = np.array([74.0, -26.0, 314.0]), np.array([142.0, 34.0, 380.0])
COL = {"case": (0.30, 0.30, 0.32), "horn": (0.62, 0.45, 0.82), "idler": (0.95, 0.60, 0.15), "blue": (0.15, 0.40, 0.90),
       "green": (0.20, 0.70, 0.25), "sleeve": (0.80, 0.80, 0.83), "screw": (0.55, 0.57, 0.60), "grey": (0.86, 0.86, 0.86),
       "pitchcase": (0.45, 0.45, 0.47)}


def _render(scene, d, up, lo, hi, px_mm=0.12, red=None):
    """Opaque orthographic render by ray casting (embree): first hit per pixel, Lambert + ambient shading, dark outlines
    where the hit part changes or the depth jumps; `red` meshes are drawn over everything (seen through)."""
    import trimesh
    d = np.asarray(d, float); d /= np.linalg.norm(d)
    u = np.cross(d, up); u /= np.linalg.norm(u); v = np.cross(u, d)
    C = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    pu, pv = C @ u, C @ v
    W, H = int((pu.max() - pu.min()) / px_mm), int((pv.max() - pv.min()) / px_mm)
    gu = pu.min() + (np.arange(W) + 0.5) * px_mm; gv = pv.max() - (np.arange(H) + 0.5) * px_mm
    GU, GV = np.meshgrid(gu, gv)
    c = 0.5 * (lo + hi); R = 0.5 * float(np.abs(d) @ (hi - lo))      # rays start on the near side of the view box
    org = GU.reshape(-1, 1) * u + GV.reshape(-1, 1) * v + (float(c @ d) - R) * d
    dirs = np.tile(d, (len(org), 1))
    ms = [m for m, _ in scene]
    cat = trimesh.util.concatenate(ms); fid = np.concatenate([np.full(len(m.faces), i) for i, m in enumerate(ms)])
    img = np.ones((H * W, 3)); pid = -np.ones(H * W, int); dep = np.full(H * W, np.inf)
    L = -d + 0.6 * v + 0.3 * u; L /= np.linalg.norm(L)
    def cast(mesh):
        rx = trimesh.ray.ray_pyembree.RayMeshIntersector(mesh)
        idx_tri, idx_ray, loc = rx.intersects_id(org, dirs, multiple_hits=False, return_locations=True)
        return idx_tri, idx_ray, loc
    tri, ray, loc = cast(cat)
    n = cat.face_normals[tri]; shade = 0.55 + 0.45 * np.abs(n @ L)
    cols = np.array([scene[i][1] for i in fid[tri]])
    img[ray] = np.clip(cols * shade[:, None], 0, 1); pid[ray] = fid[tri]; dep[ray] = (loc - org[ray]) @ d
    if red is not None and len(red.faces):
        tri, ray, loc = cast(red)
        n = red.face_normals[tri]; shade = 0.65 + 0.35 * np.abs(n @ L)
        img[ray] = np.clip(np.array([1.0, 0.05, 0.05]) * shade[:, None], 0, 1); pid[ray] = 10_000
    img = img.reshape(H, W, 3); pid = pid.reshape(H, W); dep = dep.reshape(H, W)
    edge = np.zeros((H, W), bool)
    for ax in (0, 1):
        dp = np.diff(pid, axis=ax) != 0
        dd = np.abs(np.diff(np.where(np.isfinite(dep), dep, 1e4), axis=ax)) > 1.2
        e = dp | dd
        if ax == 0:
            edge[1:] |= e; edge[:-1] |= e
        else:
            edge[:, 1:] |= e; edge[:, :-1] |= e
    img[edge] = img[edge] * 0.35
    return img, (pu.min(), pu.max(), pv.min(), pv.max())


VIEWS4 = [("TOP (from above): x right, y up (as your sketch)", (0, 0, -1), (0, 1, 0), "x mm (+ = outward)", "y mm (- = face)"),
          ("FRONT (from the face, -y)", (0, 1, 0), (0, 0, 1), "x mm (+ = outward)", "z mm"),
          ("SIDE (from outside, +x)", (-1, 0, 0), (0, 0, 1), "y mm (- = face)", "z mm"),
          ("3/4 view (from front, outside, above)", (-0.75, 0.9, -0.55), (0, 0, 1), None, None)]


def _scene(body, names_cols):
    return [(body.mesh(n), c) for n, c in names_cols]


def views():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    import trimesh
    man = json.loads(CANDIDATE.read_text()); body = F.Body(man)
    screws = [p["name"] for p in man["parts"] if p["name"].startswith("R_shoulder_u_")]
    base = [("upper__R_roll_STS3250_case", COL["case"]), ("upper__R_roll_STS3250_horn", COL["horn"]), (IDLER, COL["idler"]),
            ("upper__R_pitch_STS3250_horn", COL["horn"]), (S1, COL["blue"]), (S1 + "_steel_sleeves", COL["sleeve"]),
            (S2, COL["green"]), (S2 + "_steel_sleeves", COL["sleeve"])] + [(n, COL["screw"]) for n in screws]
    legend = [("roll servo case", COL["case"]), ("roll horn / pitch horn", COL["horn"]), ("roll idler (new)", COL["idler"]),
              ("stage 1 (blue U, pitch link)", COL["blue"]), ("stage 2 (green U, roll link)", COL["green"]),
              ("steel sleeves", COL["sleeve"]), ("new screws", COL["screw"])]
    VIEWS.mkdir(parents=True, exist_ok=True)
    rows, xm = collide(write=False)
    red_x = [m for a, b, m in xm if _is_collision(a, b, man)]
    red = trimesh.util.concatenate(red_x) if red_x else None
    extra = [("center_front_shell", COL["grey"]), ("center_back_shell", COL["grey"]), ("R_upper_arm_hard_cover", COL["grey"]),
             ("upper__R_yaw_STS3250_case", COL["grey"]), ("upper__R_pitch_STS3250_case", COL["grey"])]
    for fname, scene_names, title, red_m, leg in (
            ("shoulder-u-parts.png", base, "Right shoulder, new parts as built (standing). Blue = stage 1 U on the pitch link, "
             "green = stage 2 U on the roll link, orange = new roll idler.", None, legend),
            ("shoulder-u-collisions.png", base + extra, "Same parts with the torso shells, upper-arm cover, yaw and pitch "
             "cases in light grey. RED = interpenetration at standing, part vs shell / cover / case / other link\n(drawn on top, seen through the grey; screw threads in their holes left out).", red,
             legend + [("torso shells / arm cover / yaw + pitch case", COL["grey"]), ("interpenetration (standing)", (1.0, 0.05, 0.05))])):
        sc = _scene(body, scene_names)
        fig, axs = plt.subplots(2, 2, figsize=(16, 16), dpi=90)
        for ax, (t, d, up, xl, yl) in zip(axs.ravel(), VIEWS4):
            img, ext = _render(sc, d, up, VIEW_LO, VIEW_HI, red=red_m)
            ax.imshow(img, extent=ext, interpolation="bilinear")
            ax.set_title(t, fontsize=13)
            if xl:
                ax.set_xlabel(xl); ax.set_ylabel(yl); ax.tick_params(labelsize=9)
                for s in ax.spines.values():
                    s.set_color("#bbbbbb")
            else:
                ax.axis("off")
            if d == (0, 0, -1):    # roll axis (along y at x 106) and pitch axis (along x at y 9)
                ax.axvline(ROLL_XZ[0], color="#ff7f0e", lw=1.0, ls="--"); ax.axhline(9.0, color="#d62728", lw=1.0, ls="--")
        fig.legend(handles=[Patch(facecolor=c, edgecolor="#444444", label=l) for l, c in leg], loc="lower center", ncol=4, fontsize=12, frameon=False)
        fig.suptitle(title, fontsize=13)
        fig.tight_layout(rect=(0, 0.05, 1, 0.97))
        fig.savefig(VIEWS / fname, facecolor="white")
        plt.close(fig)
        print(f"wrote {(VIEWS / fname).relative_to(ROOT)}")


if __name__ == "__main__":
    {"space": space, "build": build, "manifest": manifest, "collide": collide, "views": views}[sys.argv[1] if len(sys.argv) > 1 else "space"]()
