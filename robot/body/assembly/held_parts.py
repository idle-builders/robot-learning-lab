"""Parts of the selected body that nothing held (Idle T-3npyjq, connectivity triage 2026-11-20): rebuilt or removed here,
manifest patched like the other screw edits (torso_screws.py, foot_screws.py).

Per part, what was missing and what this script does (measurements: docs/research/design-checks.md, connectivity):

  fan stack (SameSky 4010 fan,     the 4 M3 fan screws clamped only the fan (head on its front flange at y 10.6, washer and
  lead guide, leads, cap)          nut behind it), and the two compute M2.5x30 screws through fan_bridge_standoff_0/1 ended in
                                   nuts that floated 2.0 mm off the standoff ends (standoff face y 8.6, nut face y 10.6): the
                                   2 mm fan bridge plate between them was never modelled. Added: fan_bridge_plate (printed,
                                   y 8.6..10.6, flush set M3 tubes 4.5 x 3.1 x 2), clamped by the two compute screws between standoffs and
                                   bridge nuts; the fan's two upper holes are screwed to it with M3x16 (heads on the plate's
                                   front face, the old M3 screws, washers and nuts of those holes kept, only the screws
                                   re-seated). The lower right hole (x 10.55, z 434.5) cannot take a head on the plate: the
                                   Radian heatsink fins stand 0.6 mm in front of the plate there; its screw, washer and nut
                                   held nothing but the fan and are removed. The lead-guide screw (lower left) is unchanged.
                                   The fan model's corner holes are counterbored 3.7 mm from the front (face y 10.6, floor
                                   14.3, r about 2.9): the plate sleeve faces that pocket and the plate bears on the fan face
                                   around it (mount_check reads +3.7 mm sleeve-to-fan; the old screws stood 3.7 mm proud of
                                   the same floor). Fan-to-plate is a bench subassembly: at standing the ROCK4D blocks 10 %
                                   of the driver path 7.6-11.8 mm from the heads.
  compute posts 0 .. 3             (T-v7bxz9 review) no printed plastic in the clamps: the column posts' spacers become a 3 mm set tube
  (compute_FF4_spacer_0 .. 3)      from the board to the washer floor in the column, the plain posts' a 3 + 2 stack from the board to a
                                   washer counterbored in the plate front (COMPUTE_TUBES, head_carrier_posts.json; compute_columns /
                                   compute_plain). Before:
  compute plain posts 2 / 3        (hardware set, T-nbjes7) the M2.5 x 10 through the head carrier, a supplier round spacer
  (spacers, rear washers, nuts)    6.0 / 2.7 x 4.0 (no set item), ROCK4D and an M2.5 washer 2.7 / 6 x 0.3 (no set item) into
                                   ROCK4D's rear nut: the spacer becomes the set's M3 tube 4.5 x 3.1 x 4 (an M2.5 passes it) on the
                                   same axis and faces (carrier rear face .. board), the washer the set's ISO 7092 M2.5 (2.7 / 5 x
                                   0.5) from the board's back face, and the nut moves 0.2 mm along the axis onto it (the screw's
                                   thread then ends 0.3 past the nut's far face, the 2.0 mm nut fully engaged). The posts are
                                   measured on the supplier parts in the shell pass (neck-head head_holes.py): spacer length
                                   and board faces stay, so the carrier and the screw are unchanged.
  fan bridge posts                 (T-ehaxks round 7) fan_bridge_standoff_0 / 1 were printed columns 6 / 2.7 mm on a pinned STEP, 14.8 /
  (fan_bridge_standoff_0 / 1)      12.3 mm of plastic in the compute screws' clamp with no sleeve: now set M3 tubes stacked from the board's
                                   back face (BRIDGE_TUBES: 6 + 6 + 3 to the plate's compute tube, 6 + 6 to the heatsink guard's tab), the
                                   plate's compute bosses 0.2 proud of its front (BOSS_LIFT; their tubes y 8.8 .. 10.8) and the bridge
                                   nuts moved onto them, so the clamp is steel from the board to the nut (bridge_posts).
  fan lead guide                   (T-ehaxks) Rebuilt from the pinned STEP as a post with an open channel for the pre-terminated leads.
  (fan_lead_guide_r16)             The screw tab's 6 mm tube bears on the fan counterbore floor. Print on the post's outer face.
  chest indicator relief           rebuilt here for the retired centre front shell until 2026-11-29; built since by
                                   robot/body/hip-shell/hip_section/pelvis_form.py pelvis-core (CORE_ACCENT) in a pocket of
                                   the pelvis core's front half (T-zqs8fr).
  center_front_low_L/R_M2x10       the two lower front-shell screws of the r1 shell (x +-16, z 224): motor_refit.py
                                   edit_front_shell removed the shelves they screwed into (the hip pitch ST3025 sweeps there)
                                   and re-attached the shell with the FRONT_POSTS; no part around them, tips 0.495 mm3 in the
                                   hip pitch case. Modelling leftovers: removed.
  hip-roll servo case               (was: the ST3215 vendor STEP's invalid rear housing rebuilt here) gone: the hip roll is
                                   the STS3250's own STEP members, placed by build_upper_hip_connectors.py (roll-flip-cad).
Not changed here (need other builders; see the Idle task): pelvis cells 08 / 09 (the narrower-hip sweep removed the
cradle floor under the lower cell and both cell ends are open: retention belongs in the cradle's B-rep pass, T-dgz6qv),
head_neck_collar (needs screw lands on the neck yaw-to-pitch link). B0410 already reaches the core by screw through its
F-F standoffs (5e3e81fa0).

  recreate:  .venv/bin/python -B robot/body/assembly/held_parts.py build   (parts + records.json in OUT)
             .venv/bin/python -B robot/body/assembly/held_parts.py apply   (patch the roll-flip variant manifest)
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "robot/body/bom"))
import bom_config as BOM_CONFIG  # noqa: E402
CFG = BOM_CONFIG.section("held-parts")   # configured values: robot/body/assembly/held_parts.bom.yaml config:

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "robot/body/motor-refit"))
sys.path.insert(0, str(ROOT / "robot/body"))
sys.path.insert(0, str(ROOT / "robot/body/fastening"))
sys.path.insert(0, str(ROOT / "robot/body/standard-hardware"))
import hardware_set as HS  # noqa: E402  the body's hardware set (T-nbjes7)

OUT = ROOT / "artifacts/robot/body/assembly/held-parts"
SHELL_PASS = ROOT / "artifacts/robot/body/ape-proportions/shell-pass/assembly-parts.json"   # unedited sources: build repeats after apply
VARIANT = ROOT / "artifacts/robot/body/ape-proportions/shell-pass/assembly-parts-roll-flip.json"
TASK = "T-3npyjq"

# fan bridge plate (manifest frame, head link at standing = neutral)
PLATE_Y = CFG["PLATE_Y"]
FAN_C, FAN_HALF = CFG["FAN_C"], CFG["FAN_HALF"]
FAN_OPEN_R = CFG["FAN_OPEN_R"]
FAN_HOLES = CFG["FAN_HOLES"]
FAN_DROP = CFG["FAN_DROP"]
LEAD_GUIDE_KEEPOUT = CFG["LEAD_GUIDE_KEEPOUT"]
GUIDE_SCREW = CFG["GUIDE_SCREW"]
BOSS_R = CFG["BOSS_R"]
# hardware set (T-nbjes7): the set's M3 tube through the 2 mm plate, flush on both faces, for the fan's M3 screws and the compute
# M2.5 screws alike (an M2.5 screw passes the M3 tube; was a 3.9 x 2.7 shop sleeve for those, 4.5 x 3.2 for the M3)
_TUBE = HS.tube("M3", PLATE_Y[1] - PLATE_Y[0])
assert _TUBE["recess"] == 0 and _TUBE["pieces"] == 1, _TUBE
SLEEVE_M3 = SLEEVE_M2P5 = (_TUBE["od"], _TUBE["id"])
COMPUTE = CFG["COMPUTE"]
COMPUTE_PLAIN = CFG["COMPUTE_PLAIN"]        # {spacers, washers, nuts}: the compute plain posts' supplier hardware (hardware set)
_W25 = HS.load()["washers"]["sizes"]["M2.5"]   # ISO 7092 M2.5: inner 2.7, outer 5.0, 0.5 thick
PLATE, PLATE_SLEEVES = CFG["PLATE"], CFG["PLATE_SLEEVES"]
_POSTS = json.loads((ROOT / "robot/body/neck-head/head_carrier_posts.json").read_text())["groups"]["compute"]
COMPUTE_TUBES = _POSTS["tubes_mm"]          # the compute posts' set tubes, board side first (head_carrier_posts.json, one source with the carrier)
COMPUTE_COLUMN_SPACERS = [n for n in _POSTS["spacers"] if n not in COMPUTE_PLAIN["spacers"]]   # the column posts' spacer names
BRIDGE_TUBES = CFG["BRIDGE_TUBES"]          # {standoff: [set tube lengths from the board's back face]}: the bridge posts as set tubes
BOSS_LIFT = CFG["BOSS_LIFT"]                # the compute bosses' front face this far in front of the plate (the nuts' seat on the tubes)
BRIDGE_NUTS = CFG["BRIDGE_NUTS"]            # {screw: its bridge nut}
GUIDE = CFG["GUIDE"]                        # the fan lead guide: {name, post, channel, web, hole} (see build_lead_guide)

REMOVE = ("center_front_low_L_M2x10", "center_front_low_R_M2x10", "fan_guide_front_washer") + FAN_DROP


def _src():
    return {p["name"]: p for p in json.loads(SHELL_PASS.read_text())["parts"]}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _screw_axis(by, name):
    from checks import bodylib as BL
    from mount_check import screw_geometry
    g = screw_geometry(BL.load_mesh(by[name]["mesh"]))
    return np.asarray(g["_head"], float), np.asarray(g["_d"], float)


def build_plate(MR, by):
    from design_kit import occ_ops as C
    y0, y1 = PLATE_Y
    cx, cz = FAN_C
    s = C.box((cx - FAN_HALF, y0, cz - FAN_HALF), (cx + FAN_HALF, y1, cz + FAN_HALF))
    bosses = {}
    for scr in COMPUTE:
        h, d = _screw_axis(by, scr)
        assert abs(d[1]) > 0.999, f"{scr}: axis not along y"
        bosses[scr] = (float(h[0]), float(h[2]))
    arms = []
    x_in = cx + FAN_HALF - 4.5                   # arms start inside the fan frame's right edge
    for bx, bz in bosses.values():
        lo = bz < cz                             # lower boss below the fan, upper boss above it
        z_in = cz - FAN_HALF + 1.5 if lo else cz + FAN_HALF - 1.5
        arms.append(C.cylinder((bx, y0, bz), (bx, y1 + BOSS_LIFT, bz), BOSS_R))
        arms.append(C.box((x_in, y0, bz - BOSS_R if lo else z_in), (bx, y1, z_in if lo else bz + BOSS_R)))
        arms.append(C.box((bx - 0.01, y0, bz if lo else z_in), (bx + BOSS_R, y1, z_in if lo else bz)))
    s = C.fuse(s, *arms)
    (lx0, lx1), (lz0, lz1) = LEAD_GUIDE_KEEPOUT
    tools = [C.cylinder((cx, y0 - 1, cz), (cx, y1 + 1, cz), FAN_OPEN_R), C.box((lx0, y0 - 1, lz0), (lx1, y1 + 1, lz1))]
    holes = [((x, z), SLEEVE_M3) for x, z in FAN_HOLES.values()] + [(b, SLEEVE_M2P5) for b in bosses.values()]
    tools += [C.cylinder((x, y0 - 1, z), (x, y1 + BOSS_LIFT + 1, z), od / 2) for (x, z), (od, _) in holes]
    s = C.largest_solid(C.cut_many(s, tools, min_keep=0.1))   # the air opening takes most of the square
    assert C.valid(s) and C.n_solids(s) == 1, "fan bridge plate is not one valid solid"
    # the fan holes' tubes flush with the plate's faces; the compute bosses' tubes flush with the boss's lifted front face, so they
    # start BOSS_LIFT inside the plate's back face, where the bridge tubes' (or the guard tab's tube's) end meets them
    ends = [(y0, y1)] * len(FAN_HOLES) + [(y1 + BOSS_LIFT - (y1 - y0), y1 + BOSS_LIFT)] * len(bosses)
    sleeves = [C.cut(C.cylinder((x, a, z), (x, b, z), od / 2), C.cylinder((x, a - 0.5, z), (x, b + 0.5, z), idd / 2))
               for ((x, z), (od, idd)), (a, b) in zip(holes, ends)]
    rec = MR.save(PLATE, s, "printed")
    srec = MR.save(PLATE_SLEEVES, MR.compound(sleeves), "purchased")
    srec.update(BOM_CONFIG.mass_record(PLATE_SLEEVES, srec["volume_mm3"], "held-parts", fallback="HARDWARE_MATERIAL", basis="native STEP volume"))
    print(PLATE, rec["volume_mm3"], "mm3;", len(sleeves), "sleeves", flush=True)
    return rec, srec, dict(holes=[dict(at_xz=list(c), sleeve_od_id_mm=list(sz)) for c, sz in holes], bosses=bosses)


def plate_rows(by, rec, srec):
    """Manifest rows: the plate, its sleeves, and the two upper fan screws re-seated as M3x16 (the guide screw's mesh moved)."""
    from checks import bodylib as BL
    stand = by["fan_bridge_standoff_0"]
    common = dict(owning_link=stand["owning_link"], parent_assembly=stand.get("parent_assembly"), display_group="mechanism",
                  display_groups=["mechanism"], overlay_id=stand.get("overlay_id"), inspection_reference=False,
                  held_parts=f"{TASK}: fan bridge plate between the bridge standoffs and their nuts")
    rows = [dict(name=PLATE, role="printed_structural_connector", color=[64, 156, 212, 255],
                 material=f"{BOM_CONFIG.material(PLATE, 'held-parts')} FDM", **common, **rec),
            dict(name=PLATE_SLEEVES, role="compression_limit_sleeves", color=[215, 222, 230, 255],
                 material=f"{BOM_CONFIG.material(PLATE_SLEEVES, 'held-parts', fallback='HARDWARE_MATERIAL')} compression sleeves", **common, **srec)]
    g = by[GUIDE_SCREW]
    gm = BL.load_mesh(g["mesh"])
    gh, _ = _screw_axis(by, GUIDE_SCREW)
    (OUT / "parts").mkdir(parents=True, exist_ok=True)
    for old, (x, z) in FAN_HOLES.items():
        m = gm.copy(); m.apply_translation([x - gh[0], 0.0, z - gh[2]])
        name = old.replace("fan_M3_", "fan_plate_M3x16_")
        npz = OUT / "parts" / f"{name}.npz"
        np.savez_compressed(npz, vertices=np.asarray(m.vertices), faces=np.asarray(m.faces))
        q = copy.deepcopy(g)
        for k in ("native_step", "native_step_sha256", "source", "source_transform"):
            q.pop(k, None)
        q.update(name=name, mesh=str(npz.relative_to(ROOT)), mesh_sha256=_sha(npz),
                 bounds_mm=[m.bounds[0].round(3).tolist(), m.bounds[1].round(3).tolist()],
                 replaces=old, held_parts=f"{TASK}: M3x16, head on the fan bridge plate (mesh of {GUIDE_SCREW} moved to the hole)")
        rows.append(q)
    return rows


def seat_nuts(by):
    """Seat the three M3 fan nuts against their washers and model the set's 2.4 mm nut thickness."""
    from checks import bodylib as BL
    recs = {}
    thickness = HS.load()["nuts"]["sizes"]["M3"]["thickness_mm"]
    tags = [scr.removeprefix("fan_M3_") for scr in FAN_HOLES] + ["-21_430"]
    for tag in tags:
        nut, washer = f"fan_nut_{tag}", f"fan_washer_{tag}"
        nm, wm = BL.load_mesh(by[nut]["mesh"]), BL.load_mesh(by[washer]["mesh"])
        dy = float(wm.bounds[1][1] - nm.bounds[0][1])        # < 0: towards the washer
        scale = thickness / nm.extents[1]
        transform = np.diag([1.0, scale, 1.0, 1.0])
        transform[1, 3] = wm.bounds[1][1] - scale * nm.bounds[0][1]
        m = nm.copy().apply_transform(transform)
        npz = OUT / "parts" / f"{nut}.npz"
        np.savez_compressed(npz, vertices=np.asarray(m.vertices), faces=np.asarray(m.faces))
        recs[nut] = dict(mesh=str(npz.relative_to(ROOT)), mesh_sha256=_sha(npz), native_step=None, native_step_sha256=None,
                         bounds_mm=[m.bounds[0].round(3).tolist(), m.bounds[1].round(3).tolist()],
                         held_parts=f"M3 ISO 4032, seated on {washer} (moved {dy:+.3f} mm along y)")
        print(nut, f"moved {dy:+.3f} mm onto {washer}", flush=True)
    return recs


def _tube_stack(MR, name, cx, cz, board, s, lengths):
    """Set M3 tubes stacked loose along y from the board face `board` toward the carrier (-s), board side first: (record, span mm)."""
    import cad_ops as C
    pieces, y = [], board
    for L in lengths:
        t = HS.tube("M3", L)
        assert t["recess"] == 0 and t["pieces"] == 1, (name, t)
        a, b = sorted((y, y - s * L))
        pieces.append(C.cut(C.cylinder((cx, a, cz), (cx, b, cz), t["od"] / 2), C.cylinder((cx, a - 0.5, cz), (cx, b + 0.5, cz), t["id"] / 2)))
        y -= s * L
    rec = MR.save(name, MR.compound(pieces) if len(pieces) > 1 else pieces[0], "purchased")
    rec.update(BOM_CONFIG.mass_record(name, rec["volume_mm3"], "held-parts", fallback="HARDWARE_MATERIAL", basis="native STEP volume"), role="spacer")
    return rec, float(sum(lengths))


def compute_columns(MR, by):
    """The compute column posts' clamp (T-v7bxz9 review): the supplier spacer they replaced becomes the set's 3 mm M3 tube from the board's
    front face to the washer's counterbore floor, loose in the column's bore (head_carrier_posts.json compute.tubes_mm.column). Records
    keyed by part name."""
    from checks import bodylib as BL
    recs = {}
    for sp in COMPUTE_COLUMN_SPACERS:
        sm = BL.load_mesh(by[sp]["mesh"])
        cx, cz = (float(v) for v in sm.bounds.mean(0)[[0, 2]])
        board = float(sm.bounds[1][1])                                       # the board is at the spacer's +y end (carrier front -y)
        recs[sp], span = _tube_stack(MR, sp, cx, cz, board, 1.0, COMPUTE_TUBES["column"])
        recs[sp].update(held_parts=f"T-v7bxz9 review: set M3 tube {span:g} from the board's front face to the column's washer floor (y {board - span:.3f})")
        print(sp, "tube", COMPUTE_TUBES["column"], f"y {board - span:.3f} .. {board:.3f}", flush=True)
    return recs


def compute_plain(MR, by):
    """The compute plain posts' spacers, rear washers and nuts as set items (see the module doc). Records keyed by part name."""
    from design_kit import occ_ops as C
    from checks import bodylib as BL
    recs = {}
    for sp, wa, nut in zip(COMPUTE_PLAIN["spacers"], COMPUTE_PLAIN["washers"], COMPUTE_PLAIN["nuts"]):
        sm, wm, nm = (BL.load_mesh(by[n]["mesh"]) for n in (sp, wa, nut))
        ext = sm.bounds[1] - sm.bounds[0]
        assert abs(ext[0] - ext[2]) < 0.05 and ext[1] < ext[0], f"{sp}: axis not along y ({ext})"
        cx, cz = (float(v) for v in sm.bounds.mean(0)[[0, 2]])
        y0, y1 = float(sm.bounds[0][1]), float(sm.bounds[1][1])
        s = 1.0 if wm.bounds.mean(0)[1] > sm.bounds.mean(0)[1] else -1.0     # spacer -> board -> washer -> nut along s * y
        board = y1 if s > 0 else y0                                          # the board's front face
        recs[sp], span = _tube_stack(MR, sp, cx, cz, board, s, COMPUTE_TUBES["plain"])
        recs[sp].update(held_parts=f"T-v7bxz9 review: set M3 tubes {' + '.join(f'{L:g}' for L in COMPUTE_TUBES['plain'])} from the board's front face "
                                   f"to the carrier front's washer (y {board - s * span:.3f}), in place of the 4 mm spacer and the plate under the head")
        wf = float(wm.bounds[0][1] if s > 0 else wm.bounds[1][1])           # the washer's board-side face, kept
        wb = wf + s * _W25["thickness_mm"]
        ring = C.cut(C.cylinder((cx, wf, cz), (cx, wb, cz), _W25["outer_dia_mm"] / 2),
                     C.cylinder((cx, wf - s * 0.5, cz), (cx, wb + s * 0.5, cz), _W25["inner_dia_mm"] / 2))
        recs[wa] = MR.save(wa, ring, "purchased")
        recs[wa].update(BOM_CONFIG.mass_record(wa, recs[wa]["volume_mm3"], "held-parts", fallback="HARDWARE_MATERIAL", basis="native STEP volume"),
                        held_parts="hardware set (T-nbjes7): ISO 7092 M2.5 washer from the board's back face (was 2.7 / 6 x 0.3)")
        dy = wb - float(nm.bounds[0][1] if s > 0 else nm.bounds[1][1])
        m = nm.copy(); m.apply_translation([0.0, dy, 0.0])
        npz = OUT / "parts" / f"{nut}.npz"
        np.savez_compressed(npz, vertices=np.asarray(m.vertices), faces=np.asarray(m.faces))
        recs[nut] = dict(mesh=str(npz.relative_to(ROOT)), mesh_sha256=_sha(npz), native_step=None, native_step_sha256=None,
                         bounds_mm=[m.bounds[0].round(3).tolist(), m.bounds[1].round(3).tolist()],
                         held_parts=f"hardware set (T-nbjes7): seated on {wa} (moved {dy:+.3f} mm along y)")
        print(sp, "tubes", COMPUTE_TUBES["plain"], f"from y {board:.3f};", wa, f"y {min(wf, wb):.3f} .. {max(wf, wb):.3f};", nut, f"moved {dy:+.3f} mm", flush=True)
    return recs


def bridge_posts(MR, by):
    """The fan bridge posts (was: fan_bridge_standoff_0 / 1, printed columns 6 / 2.7 mm on a pinned STEP, 14.8 and 12.3 mm long in the compute
    screws' clamp with no sleeve): each a stack of the set's M3 tubes (an M2.5 passes them) from the board's back face along the screw, so the
    clamp from the board to the bridge nut is steel throughout. Lower: 6 + 6 + 3 to the plate's compute tube (y 8.8, BOSS_LIFT inside the
    plate's back face); upper: 6 + 6 to the heatsink guard's tab (y 5.8; the tab's 3 mm tube runs on to the plate's). The bridge nuts move
    BOSS_LIFT along the screw onto the lifted boss faces. Records keyed by part name."""
    from design_kit import occ_ops as C
    from checks import bodylib as BL
    recs = {}
    for scr, post in COMPUTE.items():
        h, d = _screw_axis(by, scr)
        x, z = float(h[0]), float(h[2])
        y = float(BL.load_mesh(by[post]["mesh"]).bounds[0][1])          # the board's back face (the old standoff's front end)
        pieces = []
        for L in BRIDGE_TUBES[post]:
            t = HS.tube("M3", L)
            assert t["recess"] == 0 and t["pieces"] == 1, (post, t)
            pieces.append(C.cut(C.cylinder((x, y, z), (x, y + L, z), t["od"] / 2), C.cylinder((x, y - 0.5, z), (x, y + L + 0.5, z), t["id"] / 2)))
            y += L
        recs[post] = MR.save(post, MR.compound(pieces), "purchased")
        recs[post].update(BOM_CONFIG.mass_record(post, recs[post]["volume_mm3"], "held-parts", fallback="HARDWARE_MATERIAL", basis="native STEP volume"),
                          role="spacer", held_parts="hardware set (T-ehaxks): set M3 tubes " + " + ".join(f"{L:g}" for L in BRIDGE_TUBES[post])
                          + f" from the board's back face to y {y:.3f} (was a printed standoff on a pinned STEP)")
        nut = BRIDGE_NUTS[scr]
        nm = BL.load_mesh(by[nut]["mesh"])
        m = nm.copy(); m.apply_translation([0.0, BOSS_LIFT, 0.0])
        npz = OUT / "parts" / f"{nut}.npz"
        np.savez_compressed(npz, vertices=np.asarray(m.vertices), faces=np.asarray(m.faces))
        recs[nut] = dict(mesh=str(npz.relative_to(ROOT)), mesh_sha256=_sha(npz), native_step=None, native_step_sha256=None,
                         bounds_mm=[m.bounds[0].round(3).tolist(), m.bounds[1].round(3).tolist()],
                         held_parts=f"T-ehaxks: on the fan bridge plate's lifted boss (moved {BOSS_LIFT:+.3f} mm along y)")
        print(post, "tubes", BRIDGE_TUBES[post], f"to y {y:.3f};", nut, f"moved {BOSS_LIFT:+.3f} mm", flush=True)
    return recs


def build_lead_guide(MR, by):
    """The fan lead guide (was fan_lead_guide_r16 on a pinned STEP: a 1.4 mm plate with three closed 1.4 mm holes the fan's pre-terminated
    leads cannot be threaded through, no print settings): a post at the leads' turn with one clip channel open toward the board (-y), the
    three leads side by side in it, and a web joining the post to the screw tab in the plate cutout. The 6 mm compression tube
    runs from the screw head through the tab to the fan counterbore floor. Print on the post's outer face (x min)."""
    from design_kit import occ_ops as C
    from checks import bodylib as BL
    g = GUIDE
    (x0, x1), (py0, py1), (pz0, pz1) = g["post"]
    (_, cy1), (cz0, cz1) = g["channel"]
    wy1, (wz0, wz1), wx1 = g["web"]
    hx, hz = g["hole"]
    tube = HS.tube("M3", g["sleeve_length"])
    hr = tube["od"] / 2
    back = g["fan_counterbore_floor"]
    wy0 = back - tube["length"]
    tb = g["top_bridge_z"]
    s = C.fuse(C.box((x0, py0, pz0), (x1, py1, pz1)),                      # the post
               C.box((x0, py1 - 0.01, tb), (x1, wy0 + 0.01, pz1)),          # its top runs back to the web
               C.box((x0, wy0, wz0), (wx1, wy1, wz1)))                     # the web and the tab
    s = C.cut(s, C.box((x0 - 1, py0 - 1, cz0), (x1 + 1, cy1, cz1)),        # the channel, open at the post's front face
              C.cylinder((hx, wy0 - 1, hz), (hx, wy1 + 1, hz), hr))
    assert C.valid(s) and C.n_solids(s) == 1, "fan lead guide is not one valid solid"
    rec = MR.save(g["name"], s, "printed")
    rec.update(BOM_CONFIG.mass_record(g["name"], rec["volume_mm3"], "held-parts"), role="produced_holder",
               held_parts="T-ehaxks: parametric (build_lead_guide), one clip channel open toward the board; was a pinned STEP with closed holes")
    sleeve_name = g["name"] + "_steel_sleeves"
    sleeve = C.cut(C.cylinder((hx, wy0, hz), (hx, back, hz), hr),
                   C.cylinder((hx, wy0 - 0.5, hz), (hx, back + 0.5, hz), tube["id"] / 2))
    sleeve_rec = MR.save(sleeve_name, sleeve, "purchased")
    sleeve_rec.update(BOM_CONFIG.mass_record(sleeve_name, sleeve_rec["volume_mm3"], "held-parts",
                                            fallback="HARDWARE_MATERIAL", basis="native STEP volume"))
    screw = BL.load_mesh(by[GUIDE_SCREW]["mesh"]).copy()
    screw.apply_translation([0.0, wy0 - PLATE_Y[0], 0.0])
    npz = OUT / "parts" / f"{GUIDE_SCREW}.npz"
    np.savez_compressed(npz, vertices=np.asarray(screw.vertices), faces=np.asarray(screw.faces))
    screw_rec = dict(mesh=str(npz.relative_to(ROOT)), mesh_sha256=_sha(npz), native_step=None, native_step_sha256=None,
                     bounds_mm=[screw.bounds[0].round(3).tolist(), screw.bounds[1].round(3).tolist()])
    print(g["name"], rec["volume_mm3"], "mm3", flush=True)
    return {g["name"]: rec, GUIDE_SCREW: screw_rec}, dict(
        name=sleeve_name, owning_link=by[g["name"]]["owning_link"], role="compression_limit_sleeves",
        color=[215, 222, 230, 255], **sleeve_rec)


def build():
    import motor_refit as MR
    (OUT / "parts").mkdir(parents=True, exist_ok=True)
    MR.PARTS = OUT / "parts"
    by = _src()
    plate, psleeves, plan = build_plate(MR, by)
    recs = seat_nuts(by)
    recs.update(compute_plain(MR, by))
    recs.update(compute_columns(MR, by))
    recs.update(bridge_posts(MR, by))
    guide_recs, guide_sleeve = build_lead_guide(MR, by)
    recs.update(guide_recs)
    new_rows = plate_rows(by, plate, psleeves)
    new_rows.append(guide_sleeve)
    (OUT / "records.json").write_text(json.dumps(dict(records=recs, new_rows=new_rows, remove=list(REMOVE),
                                                      replace=list(FAN_HOLES), plate_plan=plan), indent=1) + "\n")
    print("wrote", (OUT / "records.json").relative_to(ROOT), flush=True)


def swap_parts(parts):
    """The part list with the held-parts edits applied (idempotent). Without the build output it stays as it was and says so."""
    if not (OUT / "records.json").exists():
        print(f"WARNING held parts: {(OUT / 'records.json').relative_to(ROOT)} missing, the fan stack and "
              f"the stale front-shell screws stay as they were; run `.venv/bin/python -B robot/body/assembly/held_parts.py build` ({TASK})")
        return parts
    d = json.loads((OUT / "records.json").read_text())
    new_names = {r["name"] for r in d["new_rows"]}
    drop = set(d["remove"]) | set(d["replace"]) | new_names
    res = []
    for p in parts:
        if p["name"] in drop:
            continue
        if p["name"] in d["records"]:
            q = dict(p); q.update(d["records"][p["name"]]); q.pop("placement_offset_mm", None)
            q.pop("native_step_offset_mm", None)
            res.append(q)
        else:
            res.append(p)
    return res + [copy.deepcopy(r) for r in d["new_rows"]]


def apply(variant: Path = VARIANT, out: Path | None = None):
    man = json.loads(variant.read_text())
    n0 = len(man["parts"])
    man["parts"] = swap_parts(man["parts"])
    (out or variant).write_text(json.dumps(man, indent=1) + "\n")
    print("wrote", out or variant, n0, "->", len(man["parts"]), "parts")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["build", "apply"])
    ap.add_argument("--variant", default=str(VARIANT))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    build() if a.phase == "build" else apply(Path(a.variant), Path(a.out) if a.out else None)
