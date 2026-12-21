"""RS05 body: fit the 10S1P pack and the power, bus and supervisor boards inside the torso (T-6857fs).

The power and bus layout (rs05_layout.py, T-56bwsw; owner pick M-radak2: 10S1P P50B) named its parts; the owner's rule
(2026-12-19): no part is approved for buying before it fits inside the body. This script screens maker dimensions and
planning envelopes in the RS05 body's torso:

  1. the torso room: voxels (1 mm) enclosed in x and y on every z layer by the pelvis core shells, the fixed torso
     parts and the room the moving parts sweep (an axis-bracketing estimate of the interior);
  2. minus the fixed torso parts of the scenario, with 1 mm clearance (a fit, not a gap rule), and minus the room the
     moving parts sweep, with 2 mm: hip yaw x hip pitch, shoulder pitch x shoulder roll, neck yaw x neck pitch with the
     head, over the declared ranges;
  3. places the parts in assembly order (the pack, then the boards largest first) by a beam search: each sits in free
     room and has a straight insertion path out of the torso along -y (front shell off) or +y (back shell off) past every
     fixed part in the grid, the moving hardware at the zero-joint assembly pose and every part placed before it;
     cells are their cylinders with wrap, boards their boxes;
  4. measures mesh Boolean overlaps and sampled surface distances against fixed parts, other placements and the
     selected moving groups at sampled poses. Open meshes with overlapping bounds are listed as unmeasured.

Scenarios: keep (today's chassis, carriers, r33 boards and nine cells stay), today_plus_one (the nine cells stay, the
carriers come out, a tenth cell and every board go in), today_plus_one_bought (the same with only the bought boards,
then the largest flat boards that still go in: the room left for the boards still to be designed), rebuild (cells and
carriers out, the ten cells as welded blocks in the form that places most). T-qkhhnx adds: today_plus_one_designed
(the custom boards from rs05_boards.py), chassis_kept_designed and chassis_cradle_kept_designed (today's chassis, and
its pelvis cradle, stay; only the front, and rear, carriers come out), carriers_planned (every item mounted: card
guides, the tenth cell in a saddle), its carriers_planned_head_* variants (what moving parts to the head frees), and
carriers_final (the result the owner chose: the right CAN and servo-bus adapters in the head, rs05_head_fit.py).

Sizes come from the maker's page where it gives them; parts still to be designed (the 10S BMS, the RS05 branch board,
the dump resistors, the port and fuse targets kept from r33) are planning envelopes and say so: their fit reserves room,
it does not prove a board.

    MUJOCO_GL=cgl .venv/bin/python -B robot/electronics/power/rs05_fit.py build     # record + renders
    MUJOCO_GL=cgl .venv/bin/python -B robot/electronics/power/rs05_fit.py views     # renders from the record

Writes robot/electronics/power/rs05-fit.json (committed record) and renders to .cache/work/rs05-fit/ (derived).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import json
import sys
import time
from pathlib import Path

import numpy as np
import trimesh
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "robot/body/checks"))
sys.path.insert(0, str(ROOT / "robot/body"))
import bodylib as BL  # noqa: E402

MANIFEST = "artifacts/robot/body/rs05/assembly-parts-rs05.json"
RECORD = ROOT / "robot/electronics/power/rs05-fit.json"
WORK = ROOT / ".cache/work/rs05-fit"
P = 1.0                      # voxel pitch, mm
ONLY = None                  # --only SCENARIO: recompute that scenario, keep the others from the record
EXACT = True                 # --quick skips the exact mesh check (iteration only; the record says so)
CLEAR = 1                    # voxels (1 mm) to fixed parts, the shells and other placed parts: a fit, not a gap rule
CLEAR_MOVING = 2             # voxels (2 mm) to the room the moving parts sweep
LO = np.array([-94.0, -58.0, 186.0])
HI = np.array([94.0, 68.0, 400.0])
SHELLS = ("pelvis_core_front", "pelvis_core_back")
FRONT_SPLIT_Y = 5.7          # pelvis core splits front / back at y 5.7 (owner M-mndqec)

POLOLU_F12 = "Pololu D42V110F12 (5677): 1.25 x 1.7 x 0.355 in, www.pololu.com/product/5677/specs, read 2026-12-19"
POLOLU_F5 = "Pololu D42V110F5 (5671): 1.25 x 1.7 x 0.355 in, www.pololu.com/product/5671/specs, read 2026-12-19"
POLOLU_D36 = ("Pololu D36V28F5 (3782): 0.7 x 0.8 x 0.345 in without headers, 5.3-50 V in, 3.2 A typ at 36 V, "
              "www.pololu.com/product/3782/specs, read 2026-12-19")
WAVESHARE = ("Waveshare Bus Servo Adapter (A), SKU 25514: 42 x 33 mm, holes 2.5 mm; height not stated (13 mm is a "
             "planning height for the USB-C and servo headers), www.waveshare.com/wiki/Bus_Servo_Adapter_(A), read 2026-12-19")
CANABLE = ("CANable 2.0: canable.io and openlightlabs.com state no board size; 50 x 20 x 10 mm is a planning envelope "
           "(unknown until measured)")
R33 = ("r33 planning target (artifacts/cove50-power-integration/selected-round-20261026/authored-source/robot/"
       "power-integration/cad/internal-r31-20261025/define_current_packages.py)")

# What gets placed. size_mm: board length x width x height (tallest part); kind: bought (maker size), planning (to design).
# target: where the part should sit when there is a choice (mm): the pack items near the cells, the boards near the
# front carrier that holds today's supervisor and precharge, the ports at the back.
ITEMS = [
    dict(name="Cell_10_P50B", size_mm=[22.7, 22.7, 72.4], rows=[1], qty=1, kind="bought", group="pack", target=[0, 15, 300],
         source="Molicel INR-21700-P50B, the nine cells' model in the body (21.5 x 70.1 mm can) plus 2 x 0.95 mm end "
                "insulators"),
    dict(name="BMS_10S_BQ76952", size_mm=[70.0, 50.0, 8.0], qty=1, kind="planning", group="pack", target=[0, 0, 300],
         source="planning envelope: r33's 3S BMS board measured 40 x 55 x 5.9 mm (installed-torso-r7 "
                "BMS_native_board_with_FET_hulls.step); a 10S board carries 11 cell taps and 60 V FETs (to design, T-jj3wtm)"),
    dict(name="RS05_branch_board", size_mm=[70.0, 50.0, 15.0], qty=1, kind="planning", group="boards",
         target=[0, -30, 300], source="planning envelope: 4 limb fuses, 4 reverse blockers (LTC4359), 4 regen clamps and "
                                      "their bulk capacitors on one board (to design, T-jj3wtm)"),
    dict(name="XT90_service_disconnect", size_mm=[52.0, 32.0, 25.0], qty=1, kind="planning", group="ports",
         target=[0, 45, 240], source=R33 + ", XT90_service_disconnect 52 x 32 x 25"),
    dict(name="Main_fuse_MIDI40A", size_mm=[50.0, 27.0, 25.0], qty=1, kind="planning", group="boards",
         target=[0, -30, 260], source=R33 + ", MIDI40A_fuse_and_stud_carrier 50 x 27 x 25"),
    dict(name="XT30_charge_port", size_mm=[32.0, 27.0, 30.0], qty=1, kind="planning", group="ports",
         target=[0, 45, 240], source=R33 + ", XT30_charge_port_and_interlock 32 x 27 x 30"),
    dict(name="Reg_12V_R_D42V110F12", size_mm=[43.2, 31.8, 9.0], qty=1, kind="bought", group="boards",
         target=[30, -30, 320], source=POLOLU_F12),
    dict(name="Reg_12V_L_D42V110F12", size_mm=[43.2, 31.8, 9.0], qty=1, kind="bought", group="boards",
         target=[-30, -30, 320], source=POLOLU_F12),
    dict(name="Reg_12V_H_D42V110F12", size_mm=[43.2, 31.8, 9.0], qty=1, kind="bought", group="boards",
         target=[0, -30, 340], source=POLOLU_F12),
    dict(name="Reg_5V_compute_D42V110F5", size_mm=[43.2, 31.8, 9.0], qty=1, kind="bought", group="boards",
         target=[0, -30, 340], source=POLOLU_F5),
    dict(name="TTL_R_Waveshare_adapter", size_mm=[42.0, 33.0, 13.0], qty=1, kind="bought", group="boards",
         target=[20, -20, 350], source=WAVESHARE),
    dict(name="TTL_L_Waveshare_adapter", size_mm=[42.0, 33.0, 13.0], qty=1, kind="bought", group="boards",
         target=[-20, -20, 350], source=WAVESHARE),
    dict(name="CAN_R_CANable2", size_mm=[50.0, 20.0, 10.0], qty=1, kind="planning", group="boards",
         target=[20, -20, 350], source=CANABLE),
    dict(name="CAN_L_CANable2", size_mm=[50.0, 20.0, 10.0], qty=1, kind="planning", group="boards",
         target=[-20, -20, 350], source=CANABLE),
    dict(name="Reg_5V_supervisor_D36V28F5", size_mm=[20.3, 17.8, 8.8], qty=1, kind="bought", group="boards",
         target=[0, -30, 320], source=POLOLU_D36),
]
for k in range(4):
    ITEMS.append(dict(name=f"Dump_resistor_{k}", size_mm=[28.0, 27.0, 15.0], qty=1, kind="planning", group="boards",
                      target=[0, -30, 280], source="planning envelope for a 25 W aluminium-housed dump resistor (r33 "
                                                   "RH025_limb, one per RS05 branch clamp; value and rating to size)"))
for k in range(4):
    ITEMS.append(dict(name=f"Bulk_cap_main_{k}", size_mm=[15.0, 15.0, 37.0], qty=1, kind="planning", group="boards",
                      target=[0, -20, 280], source=R33 + ", Bulk2200 main: 13 x 27 mm can in a 15 x 37 mm profile"))

# ---------------------------------------------------------------------------------------------------------- voxels
SHAPE = tuple(np.ceil((HI - LO) / P).astype(int))


def centers():
    ix = [LO[a] + P * (np.arange(SHAPE[a]) + 0.5) for a in range(3)]
    return ix


def idx(pts):
    i = np.floor((np.asarray(pts) - LO) / P).astype(int)
    ok = np.all((i >= 0) & (i < np.array(SHAPE)), axis=1)
    return i[ok]


def mark(grid, pts):
    i = idx(pts)
    grid[i[:, 0], i[:, 1], i[:, 2]] = True


def solid_points(m: trimesh.Trimesh, cache_key: str):
    """Points that fill a mesh at the voxel pitch (surface samples + interior voxel centres when closed), cached."""
    f = WORK / "pts" / f"{cache_key}.npy"
    if f.exists():
        return np.load(f)
    n = int(min(200000, max(400, m.area / (0.6 * P) ** 2)))
    pts = [trimesh.sample.sample_surface(m, n, seed=1)[0], m.vertices]
    if m.is_watertight and m.volume > 1.0:
        b = m.bounds
        g = np.stack(np.meshgrid(*[np.arange(b[0][a] + P / 2, b[1][a], P) for a in range(3)], indexing="ij"), -1)
        g = g.reshape(-1, 3)
        if len(g):
            try:
                pts.append(g[m.contains(g)])
            except Exception:
                pass
    out = np.vstack(pts).astype(np.float32)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f, out)
    return out


def key(p):
    h = hashlib.sha1((str(P) + p["mesh"] + json.dumps(p.get("placement_offset_mm")) + str(Path(ROOT / p["mesh"]).stat().st_mtime_ns
                      if (ROOT / p["mesh"]).exists() else "")).encode()).hexdigest()[:16]
    return h


def dilate(g, r=CLEAR):
    return ndimage.binary_dilation(g, structure=ndimage.generate_binary_structure(3, 1), iterations=r) if r else g


# ---------------------------------------------------------------------------------------------------------- body
# The neck: the XM335 neck this branch still carries is purged (owner 2026-12-20, M-y6jmrq: "It will be ST motors");
# the fit uses main's ST3215 neck core (both servos in the torso core, the head pitched by a linkage), read from the main
# checkout's selected body manifest. Its overlap with the RS05 shoulder drums (7.0 / 7.3 cm3) is open.
XM335_PARTS = ("upper__neck_yaw_case_XM335", "upper__neck_root_M2x6_", "combined__neck_root_cradle", "neck_root_tower_")
def main_checkout():
    import subprocess
    common = subprocess.run(["git", "rev-parse", "--git-common-dir"], cwd=ROOT, check=True,
                            capture_output=True, text=True).stdout
    return (ROOT / common.strip()).resolve().parent


def compose_neck(man):
    """Swap the RS05 manifest's XM335 neck for main's ST3215 neck core (parts on the torso and the neck links, joints)."""
    from bom import bom_config, definitions

    checkout = main_checkout()
    definition = checkout / "robot/body/complete_body.bom.yaml"
    src_path = checkout / bom_config.body_manifest(definitions.load([definition]))
    src_bytes = src_path.read_bytes()
    src = json.loads(src_bytes)
    nj = [j for j in src["joints"] if j["name"].startswith("neck") or j["child"] == "head"]
    links = {j["child"] for j in nj}
    old_links = {j["child"] for j in man["joints"] if j["name"].startswith("neck") or j["child"] == "head"}

    def absolute(p):
        p = dict(p)
        for k in ("mesh", "native_step"):
            if p.get(k):
                p[k] = str(checkout / p[k])
        return p
    parts = [p for p in man["parts"] if p["owning_link"] not in old_links and not p["name"].startswith(XM335_PARTS)]
    parts += [absolute(p) for p in src["parts"] if p["owning_link"] in links or
              (p["owning_link"] == "torso" and p["name"].startswith("neck_"))]
    joints = [j for j in man["joints"] if j["child"] not in old_links] + nj
    man = dict(man, parts=parts, joints=joints)
    man["neck_source"] = dict(path=str(src_path.relative_to(checkout)), sha256=hashlib.sha256(src_bytes).hexdigest(),
                              removed=list(XM335_PARTS), links=sorted(links),
                              ranges_deg={j["name"]: j.get("range_deg") for j in nj if j.get("range_deg")})
    return man


def load_body():
    man = compose_neck(json.loads((ROOT / MANIFEST).read_text()))
    body = BL.Body(man)
    from core import declare_ranges
    declare_ranges(body)
    for jn, r in man["neck_source"]["ranges_deg"].items():      # main's neck as main declares it, not this branch's XM335
        body.joints[jn]["range_deg"] = [float(x) for x in r]
    return man, body


def subtree(body, link):
    kids = {link}
    changed = True
    while changed:
        changed = False
        for j in body.joints.values():
            if j["parent"] in kids and j["child"] not in kids:
                kids.add(j["child"])
                changed = True
    return kids


def limb_sets(body):
    """Moving groups that reach into the torso: (name, links, [poses])."""
    J = body.joints

    def rng(n, step):
        r = J[n]["range_deg"]
        v = list(np.arange(r[0], r[1] + 1e-6, step))
        return v + ([r[1]] if r[1] not in v else [])

    sets = []
    for s in ("R", "L"):
        yaw, pitch = f"{s}_hip_yaw", f"{s}_hip_pitch"
        links = {J[yaw]["child"], J[pitch]["child"]}
        sets.append((f"{s} hip yaw x hip pitch", links, [{yaw: a, pitch: b} for a in rng(yaw, 10) for b in rng(pitch, 10)]))
        sp = f"{s}_shoulder_pitch"
        roll = next((j["name"] for j in J.values() if j["parent"] == J[sp]["child"] and j.get("range_deg")), None)
        links = {J[sp]["child"]} | ({J[roll]["child"]} if roll else set())
        poses = [{sp: a, **({roll: b} if roll else {})} for a in rng(sp, 10) for b in (rng(roll, 15) if roll else [0])]
        sets.append((f"{s} shoulder pitch x {roll or 'none'}", links, poses))
    if "neck_yaw" in J and J["neck_yaw"].get("range_deg"):
        neck_links = {j["child"] for j in J.values() if j["child"] != "torso" and
                      (j["name"].startswith("neck") or j["child"] == "head")}
        npitch = rng("neck_pitch", 6) if J.get("neck_pitch", {}).get("range_deg") else [0.0]
        sets.append(("neck yaw x neck pitch (neck and head)", neck_links,
                     [{"neck_yaw": a, "neck_pitch": b} for a in rng("neck_yaw", 10) for b in npitch]))
    return sets


# Scenario "rebuild": what today's torso interior gives up so the new set can be packed; the room left after packing is
# what a new spine chassis / carrier has to be designed in (shoulder grips, hip yaw saddles and neck pockets included).
CARRIER_ROLES = ("printed_structural_carrier", "printed_structural_car", "battery_cell", "battery_insulator",
                 "battery_heatsink_fin", "source_power_board", "insulating_mount_spacer", "manufactured_tray")
CARRIER_NAMES = ("combined__stage", "Power_supervisor", "Main_precharge", "Supervisor_frame", "torso_iface_stage",
                 "Honeycomb_", "Main_H1", "Main_H2", "BMS_", "stage1_iface_", "IMU_", "ADC_", "body_IMU_", "foot_ADC_")
# A 10S1P pack is built outside the body (cells welded with nickel strip, wrapped) and goes in as one block or a few
# blocks joined by series leads. Cell 21.6 mm with its wrap, 72 mm with end insulators; cells touch in a row (pitch
# 21.6), a nested second row sits 18.7 mm behind (21.6 sin 60); 1 mm of wrap and fish paper all round.
CELL_D, CELL_L, WRAP = 21.7, 71.4, 0.5   # can with wrap (P50B 21.55 mm nominal), with end insulators; block wrap per side
ROW = CELL_D * 0.866                       # a nested second row sits this far behind the first


def cells_xy(rows):
    """Cell centres (x, y) of a block: rows of n cells touching, each next row nested half a cell over."""
    out = []
    for r, n in enumerate(rows):
        off = CELL_D / 2 if (r % 2 and len(rows) > 1 and rows[r] <= rows[r - 1]) else 0.0
        out += [(i * CELL_D + off, r * ROW) for i in range(n)]
    return out


def block_size(rows):
    xy = np.array(cells_xy(rows))
    return [float(xy[:, 0].max() + CELL_D + 2 * WRAP), float(xy[:, 1].max() + CELL_D + 2 * WRAP), CELL_L + 2 * WRAP]


def row(k):
    return [k]


def nest(a, b):
    return [a, b]


PACK_FORMS = [  # (label, [block rows]); tried in order, the first whose blocks all go in is used
    ("one block of 10: nested rows of 5 and 5", [nest(5, 5)]),
    ("two rows of 5", [row(5), row(5)]),
    ("a row of 5 and nested rows of 3 and 2", [row(5), nest(3, 2)]),
    ("a row of 5, a row of 3, a row of 2", [row(5), row(3), row(2)]),
    ("a row of 5, two pairs and a single (today's 5 + 2 + 2 and one more)", [row(5), row(2), row(2), row(1)]),
    ("a row of 4 and two rows of 3", [row(4), row(3), row(3)]),
    ("five pairs", [row(2)] * 5),
]
PACK_SOURCE = ("Molicel INR-21700-P50B, 21.5 x 70.1 mm can in the body model, plus wrap and end insulators; block "
               "sizes from the cell pitch (planning: nickel strip, wrap and series leads to design)")


def pack_items(form):
    label, blocks = form
    n = len(blocks)
    return [dict(name=f"Pack_block_{k + 1}_of_{n}", size_mm=[round(x, 1) for x in block_size(rows)], rows=rows, qty=1,
                 kind="bought", group="pack", target=[0, 15, 290], source=PACK_SOURCE) for k, rows in enumerate(blocks)]


def block_mask(rows):
    """Voxels of a pack block in its own frame (cells along z): the union of its cylinders with their wrap."""
    size = np.array(block_size(rows))
    k = np.ceil(size / P).astype(int)
    g = [P * (np.arange(k[a]) + 0.5) for a in range(3)]
    X, Y = np.meshgrid(g[0], g[1], indexing="ij")
    m2 = np.zeros(k[:2], bool)
    r = CELL_D / 2 + WRAP
    for cx, cy in cells_xy(rows):
        m2 |= (X - (cx + r)) ** 2 + (Y - (cy + r)) ** 2 <= r ** 2
    return np.repeat(m2[:, :, None], k[2], axis=2)


def masks(it):
    """(size_mm, mask) per orientation: axis permutations (and mirror images for a nested block) of the item's voxels.
    A mounted item (see mounted) keeps its mount axis along y."""
    if "rows" not in it:
        ds = orientations(it["size_mm"])
        if "mount_y_mm" in it:
            ds = [d for d in ds if abs(d[1] - it["mount_y_mm"]) < 1e-6]
        return [(d, None, None) for d in ds]
    base = block_mask(it["rows"])
    size = np.array(block_size(it["rows"]))
    out, seen = [], set()
    flips = [(base, False), (base[:, ::-1, :], True)] if len(it["rows"]) > 1 else [(base, False)]
    for b, fl in flips:
        for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
            m = np.ascontiguousarray(np.transpose(b, perm))
            h = hashlib.sha1(np.packbits(m).tobytes() + bytes(str(m.shape), "ascii")).hexdigest()
            if h not in seen:
                seen.add(h)
                out.append((size[list(perm)], m, (perm, fl)))
    return out


REBUILD_ITEMS = [
    dict(name="Power_supervisor_r33_board", size_mm=[94.0, 68.0, 9.8], qty=1, kind="planning", group="front",
         target=[0, -30, 320], source="r33 Power_supervisor_source_board as installed (68 x 9.8 x 94 mm bounds in the body)"),
    dict(name="IMU_board_4517", size_mm=[25.4, 17.8, 6.0], qty=1, kind="bought", group="boards", target=[0, 30, 300],
         source="body_IMU_4517 as in the body (25.4 x 4.5 x 17.8 mm) plus its M2 screw heads"),
    dict(name="ADC_board_6494", size_mm=[30.5, 17.8, 6.0], qty=1, kind="bought", group="boards", target=[0, 30, 330],
         source="foot_ADC_6494 as in the body (30.5 x 4.2 x 17.8 mm) plus its M2 screw heads"),
    dict(name="Main_precharge_r33_board", size_mm=[52.0, 46.0, 7.5], qty=1, kind="planning", group="front",
         target=[0, -30, 300], source="r33 Main_precharge_source_board as installed (52 x 7.5 x 46 mm bounds in the body)"),
]


BOARDS_RECORD = ROOT / "robot/electronics/power/rs05-boards.json"

# Carrier planning (scenario carriers_planned): every board slides into a printed card guide, a grooved rail along
# each of its two long edges, in any orientation, so it needs no plate behind it. Its envelope grows by the rails on the
# long edges and by a band on the short edges for the wires and the end stop. The tenth cell sits in a printed saddle
# with walls round it. Planning allowances, not a design: the carrier builder places the real rails. (Boards flat on
# plate patches facing the shell openings, 2.5 mm plate + 2-3 mm standoffs + a 1.5-3 mm band, left 7-8 of 17 items
# out: measured 2026-12-21.)
GUIDE_RAIL_MM = 2.0           # card-guide rail beyond each long edge (groove 1.6 mm PCB + 1.2 mm wall, edge in 1 mm)
WIRE_BAND_MM = 1.5            # short edges: wires leaving the board, the end stop
SADDLE_WALL_MM = 2.5          # printed saddle round the tenth cell (wall + strap)


def mounted(it):
    """The item as it goes on a carrier: in a card guide (rails on the long edges, a band on the short ones)."""
    if it["name"].startswith("Cell_"):
        d, l = CELL_D + 2 * WRAP + 2 * SADDLE_WALL_MM, CELL_L + 2 * SADDLE_WALL_MM
        return dict({k: v for k, v in it.items() if k != "rows"}, name=it["name"], size_mm=[d, d, l], mount="saddle")
    a, b, t = sorted(it["size_mm"], reverse=True)
    return dict(it, size_mm=[a + 2 * WIRE_BAND_MM, b + 2 * GUIDE_RAIL_MM, t], mount="card_guide", board_mm=[a, b, t])


def designed_items():
    """The custom boards sized from their components (rs05_boards.py, T-qkhhnx) and the XT60 / XT30 cable items."""
    rec = json.loads(BOARDS_RECORD.read_text())
    items = [dict(name=b["name"], size_mm=b["envelope_mm"], qty=1, kind="designed", group="boards",
                  target=[0, -30, 300], source=f"rs05-boards.json: {b['function']}") for b in rec["boards"] if b.get("envelope_mm")]
    items += [dict(name=c["name"], size_mm=c["size_mm"], qty=1, kind="bought", group="ports", target=[0, 45, 300],
                   source=c["source"]) for c in rec["cable_items"]]
    # stamp what the fit reads (names, envelopes, cable items), so a wording change in the board record does not mark
    # the fit as stale
    read = json.dumps([[it["name"], it["size_mm"]] for it in items], sort_keys=True).encode()
    return items, hashlib.sha256(read).hexdigest()


def is_carrier(n, p):
    return p.get("role", "").startswith(CARRIER_ROLES) or n.startswith(CARRIER_NAMES)


# today's front power carrier (stage 3) and the r33 boards it holds; today's rear IMU/ADC carrier (stage 4), its boards and
# the screws into the chassis
FRONT_CARRIER = ("combined__stage3", "Power_supervisor", "Main_precharge", "Supervisor_frame", "Main_H")
REAR_CARRIER = ("combined__stage4", "body_IMU_", "foot_ADC_", "IMU_M2", "ADC_M2", "stage1_iface_threaded_sleeve_stage4",
                "torso_iface_stage4")


def drop_for(which):
    """The torso parts a scenario takes out (the build and the renders use the same rule)."""
    return {"keep": lambda n, p: False,
            "rebuild": is_carrier,
            "chassis_kept_designed": lambda n, p: n.startswith(FRONT_CARRIER),
            "chassis_cradle_kept_designed": lambda n, p: n.startswith(FRONT_CARRIER + REAR_CARRIER),
            "carriers_planned": lambda n, p: n.startswith(FRONT_CARRIER + REAR_CARRIER),
            "carriers_planned_head_power": lambda n, p: n.startswith(FRONT_CARRIER + REAR_CARRIER),
            "carriers_planned_head_adapters": lambda n, p: n.startswith(FRONT_CARRIER + REAR_CARRIER),
            "carriers_planned_head_compute_set": lambda n, p: n.startswith(FRONT_CARRIER + REAR_CARRIER),
            "carriers_planned_head_all": lambda n, p: n.startswith(FRONT_CARRIER + REAR_CARRIER),
            "carriers_planned_head_split": lambda n, p: n.startswith(FRONT_CARRIER + REAR_CARRIER),
            "carriers_final": lambda n, p: n.startswith(FRONT_CARRIER + REAR_CARRIER),
            }.get(which, lambda n, p: is_carrier(n, p) and not p.get("role", "").startswith("battery"))


def torso_room(body, drop=lambda n, p: False):
    """Shell and fixed-part voxel grids, plus the fixed-part names after applying the scenario's exclusions."""
    parts = body.parts
    wall = np.zeros(SHAPE, bool)
    for n in SHELLS:
        mark(wall, solid_points(body.mesh(n), key(parts[n])))
    fixed = np.zeros(SHAPE, bool)
    names = []
    for n, p in parts.items():
        if p["owning_link"] != "torso" or n in SHELLS or drop(n, p):
            continue
        b = np.asarray(p["bounds_mm"], float)
        if np.any(b[1] < LO) or np.any(b[0] > HI):
            continue
        mark(fixed, solid_points(body.mesh(n), key(p)))
        names.append(n)
    return wall, fixed, names


def enclosed(barrier):
    """Voxels with barrier on both sides along x and along y in their z layer."""
    def both(axis):
        a = np.maximum.accumulate(barrier, axis=axis)
        b = np.flip(np.maximum.accumulate(np.flip(barrier, axis=axis), axis=axis), axis=axis)
        return a & b
    return both(0) & both(1) & ~barrier


def swept(body, sets):
    """Voxels the moving parts pass through, per group, and the posed points (for the exact check)."""
    out, per = np.zeros(SHAPE, bool), {}
    for name, links, poses in sets:
        g = np.zeros(SHAPE, bool)
        pts = {n: solid_points(body.mesh(n), key(p)) for n, p in body.parts.items() if p["owning_link"] in links}
        for q in poses:
            Ts = {l: body.link_T(l, q) for l in links}
            for n, x in pts.items():
                T = Ts[body.parts[n]["owning_link"]]
                mark(g, x @ T[:3, :3].T + T[:3, 3])
        per[name] = int(g.sum())
        out |= g
    return out, per


def assembly_obstacles(body):
    """Moving hardware at the zero-joint assembly pose, within the insertion grid."""
    grid = np.zeros(SHAPE, bool)
    for n, p in body.parts.items():
        link = p["owning_link"]
        if link == body.root:
            continue
        T = body.link_T(link, {})
        # Reject parts outside the grid before loading their meshes.
        b = p["bounds_mm"]
        corners = np.array([[b[i][0], b[j][1], b[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        posed = BL.apply(T, corners)
        if np.any(posed.max(0) < LO) or np.any(posed.min(0) > HI):
            continue
        mark(grid, BL.apply(T, solid_points(body.mesh(n), key(p))))
    return grid


# ---------------------------------------------------------------------------------------------------------- packing
def orientations(size):
    s = np.asarray(size, float)
    seen, out = set(), []
    for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        d = tuple(s[list(perm)])
        if d not in seen:
            seen.add(d)
            out.append(np.array(d))
    return out


def sat(g):
    s = np.zeros(tuple(np.array(g.shape) + 1), np.int32)
    s[1:, 1:, 1:] = g.astype(np.int32).cumsum(0).cumsum(1).cumsum(2)
    return s


def box_sums(S, k):
    """Sum of a grid over every k-box position (via its summed-area table S): array of shape SHAPE - k + 1."""
    kx, ky, kz = k
    return (S[kx:, ky:, kz:] - S[:-kx, ky:, kz:] - S[kx:, :-ky, kz:] - S[kx:, ky:, :-kz]
            + S[:-kx, :-ky, kz:] + S[:-kx, ky:, :-kz] + S[kx:, :-ky, :-kz] - S[:-kx, :-ky, :-kz])


def path_clear(block, k, direction, S=None):
    """For every box position: True when the prism from the box to the grid's y end (direction -1: y 0; +1: y max) holds
    no blocked voxel."""
    kx, ky, kz = k
    # column sums over the x-z footprint per y layer, then cumulative along y
    S = sat(block) if S is None else S
    ny = block.shape[1]
    foot = (S[kx:, 1:, kz:] - S[:-kx, 1:, kz:] - S[kx:, 1:, :-kz] + S[:-kx, 1:, :-kz]
            - S[kx:, :-1, kz:] + S[:-kx, :-1, kz:] + S[kx:, :-1, :-kz] - S[:-kx, :-1, :-kz])  # per y layer
    cum = np.cumsum(foot, axis=1)                         # layers 0..y
    if direction < 0:
        # prism from y 0 to the box's far face (y0 + ky - 1)
        tot = cum[:, ky - 1:, :]
    else:
        total = cum[:, -1:, :]
        before = np.concatenate([np.zeros_like(cum[:, :1, :]), cum[:, :-1, :]], axis=1)
        tot = total - before[:, : ny - ky + 1, :]
    return tot == 0


def corr(grid, mask):
    """Count of grid voxels under the mask at every lower-corner position ('valid'), by FFT."""
    from scipy.signal import fftconvolve
    return fftconvolve(grid.astype(np.float32), mask[::-1, ::-1, ::-1].astype(np.float32), mode="valid")


def path_clear_mask(block, mask, direction):
    """Conservative path screen using the whole projected footprint up to the far face of the mask."""
    foot = mask.any(axis=1)[:, None, :]
    ky = mask.shape[1]
    if direction < 0:
        cum = np.cumsum(block, axis=1, dtype=np.int32)
        return corr(cum, foot)[:, ky - 1:, :] < 0.5
    cum = np.flip(np.cumsum(np.flip(block, axis=1), axis=1, dtype=np.int32), axis=1)
    return corr(cum, foot)[:, : block.shape[1] - ky + 1, :] < 0.5


def candidates(occ, stat_front, stat_back, placed_block, it, n=1, bin_mm=8.0):
    """Positions where item it fits with a straight insertion path: (distance to target, lo, k, size, direction, centre,
    mask), nearest first; with n > 1 the nearest per bin_mm cell, so the candidates are spread out."""
    cx, S, out = centers(), sat(occ), []
    Sp = {-1: sat(stat_front | placed_block), +1: sat(stat_back | placed_block)}
    for d, m, meta in masks(it):
        k = np.ceil(d / P).astype(int) if m is None else np.array(m.shape)
        fits = (box_sums(S, k) == 0) if m is None else (corr(occ, m) < 0.5)
        if not fits.any():
            continue
        for direction, stat in ((-1, stat_front), (+1, stat_back)):
            if m is None:
                ok = fits & path_clear(stat, k, direction, Sp[direction])
            else:
                ok = fits & path_clear_mask(stat | placed_block, m, direction)
            if not ok.any():
                continue
            ii = np.argwhere(ok)
            c = np.stack([cx[a][ii[:, a]] - P / 2 + k[a] * P / 2 for a in range(3)], 1)
            dist = np.linalg.norm(c - np.asarray(it["target"], float), axis=1)
            if n == 1:
                j = int(np.argmin(dist))
                out.append((float(dist[j]), ii[j], k, d, direction, c[j], m, meta, it))
                continue
            bins = np.floor(c / bin_mm).astype(int)
            o = np.lexsort((dist, bins[:, 2], bins[:, 1], bins[:, 0]))
            first = np.ones(len(o), bool)
            first[1:] = np.any(np.diff(bins[o], axis=0) != 0, axis=1)
            for j in o[first]:
                out.append((float(dist[j]), ii[j], k, d, direction, c[j], m, meta, it))
    out.sort(key=lambda t: t[0])
    return out[: max(n, 1)]


def put(occ, placed_block, cand, name):
    _, i0, k, d, direction, c, m, meta, it = cand
    lo, hi = i0, i0 + k
    sl = tuple(slice(lo[a], hi[a]) for a in range(3))
    if m is None:
        placed_block[sl] = True
        occ[tuple(slice(max(0, lo[a] - CLEAR), min(SHAPE[a], hi[a] + CLEAR)) for a in range(3))] = True
    else:
        g = np.zeros(SHAPE, bool)
        g[sl] = m
        placed_block |= g
        occ |= dilate(g)
    bmin = LO + lo * P + (k * P - d) / 2
    shape = {}
    if m is not None:
        perm, fl = meta
        size = np.array(block_size(it["rows"]))
        r = CELL_D / 2 + WRAP
        cells = []
        for cx_, cy_ in cells_xy(it["rows"]):
            loc = np.array([cx_ + r, cy_ + r, size[2] / 2])
            if fl:
                loc[1] = np.ceil(size[1] / P) * P - loc[1]
            cells.append([round(float(v), 2) for v in LO + lo * P + loc[list(perm)]])
        axis = perm.index(2)
        extent = np.full(3, r)
        extent[axis] = size[2] / 2
        bmin, bmax = np.min(cells, axis=0) - extent, np.max(cells, axis=0) + extent
        shape = dict(cells=len(cells), cell_axis="xyz"[axis], cell_centers_mm=cells,
                     cell_length_mm=CELL_L, cell_diameter_mm=CELL_D)
    else:
        bmax = bmin + d
    return dict(**shape, item=name, placed=True, size_mm=[round(float(x), 2) for x in d], center_mm=[round(float(x), 1) for x in c],
                bounds_mm=[[round(float(x), 2) for x in bmin], [round(float(x), 2) for x in bmax]],
                insert_along="-y (front shell off)" if direction < 0 else "+y (back shell off)",
                from_target_mm=round(cand[0], 1),
                **({"mount": it["mount"]} if "mount" in it else {}),
                **({"board_mm": it["board_mm"]} if "board_mm" in it else {}))


BEAM, SPREAD = int(os.environ.get("RS05_FIT_BEAM", 8)), int(os.environ.get("RS05_FIT_SPREAD", 6))          # partial layouts kept, spread-out candidate positions tried per part and layout


def place_all(free, block_static_front, block_static_back, items):
    """Packing in assembly order (the pack first, then the boards and ports largest first: a part placed earlier is in
    the way of every later insertion path). Each part must sit in free room and have a straight insertion path along -y
    or +y. A beam search over every part keeps the BEAM layouts that placed most parts (then nearest their targets),
    trying SPREAD spread-out positions per part. Returns placements, occupancy and placed voxels of the best layout."""
    rank = dict(pack=0, ports=1, boards=1, front=1)
    order = sorted(range(len(items)), key=lambda i: (rank[items[i]["group"]], -np.prod(items[i]["size_mm"])))
    beam = [(0, 0.0, ~free, np.zeros(SHAPE, bool), [])]          # (parts placed, distance sum, occ, placed, rows)
    for i in order:
        it = items[i]
        nxt = []
        for nplaced, dsum, occ, pb, rows in beam:
            cands = candidates(occ, block_static_front, block_static_back, pb, it, SPREAD)
            if not cands:
                nxt.append((nplaced, dsum, occ, pb, rows + [dict(item=it["name"], placed=False)]))
            for cand in cands:
                o2, p2 = occ.copy(), pb.copy()
                nxt.append((nplaced + 1, dsum + cand[0], o2, p2, rows + [put(o2, p2, cand, it["name"])]))
        nxt.sort(key=lambda t: (-t[0], t[1]))
        beam = nxt[:BEAM]
    best = (None, beam[0][4], beam[0][2], beam[0][3])
    return best[1], best[2], best[3]


# ---------------------------------------------------------------------------------------------------------- exact check
def box_mesh(b):
    b = np.asarray(b, float)
    m = trimesh.creation.box(extents=b[1] - b[0])
    m.apply_translation((b[0] + b[1]) / 2)
    return m


def item_mesh(r):
    """A placed item's solid: its cells (cylinders with wrap) for a pack block or a cell, else its box."""
    if (r.get("cell_centers_mm") or r["item"].startswith("Cell_")) and r.get("mount") != "saddle":
        b = np.asarray(r["bounds_mm"], float)
        if r.get("cell_centers_mm"):
            ax, centres = "xyz".index(r["cell_axis"]), r["cell_centers_mm"]
        else:
            ax, centres = int(np.argmax(b[1] - b[0])), [list((b[0] + b[1]) / 2)]
        ms = []
        for c in centres:
            m = trimesh.creation.cylinder(radius=CELL_D / 2 + WRAP, height=CELL_L + 2 * WRAP, sections=40)
            if ax != 2:
                m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0] if ax == 0 else [1, 0, 0]))
            m.apply_translation(c)
            ms.append(m)
        return trimesh.boolean.union(ms, engine="manifold") if len(ms) > 1 else ms[0]
    return box_mesh(r["bounds_mm"])


def exact(body, placements, fixed_names, sets):
    """Mesh overlaps (mm3) and sampled surface distances (mm) for the recorded placements."""
    prep = {}

    def prepared(n):
        if n not in prep:
            prep[n] = BL.Prepped(body.mesh(n))
        return prep[n]

    def compare(mf, pts, corners, transform, part, distance_limit):
        moved = BL.apply(transform, corners)
        gap = np.maximum(moved.min(0) - part.bounds[1], part.bounds[0] - moved.max(0))
        if np.any(gap > 0):
            volume = 0.0
        elif mf is None or part.mf is None:
            volume = None
        else:
            # Surface proximity alone misses containment, even with closed meshes.
            volume = float((mf.transform(transform[:3, :4]) ^ part.mf).volume())
        if volume is not None and volume > 0.01:
            distance = 0.0
        elif np.linalg.norm(np.maximum(gap, 0)) < distance_limit:
            distance = float(part.tree.query(BL.apply(transform, pts), k=1)[0].min())
        else:
            distance = float("inf")
        return volume, distance

    moving = {}
    for _, links, poses in sets:
        for link in links:
            moving[link] = [(q, np.linalg.inv(body.link_T(link, q))) for q in poses]
    moving_parts = [(n, moving[p["owning_link"]]) for n, p in body.parts.items() if p["owning_link"] in moving]
    boxes = {r["item"]: BL.Prepped(r["solid"] if "solid" in r else item_mesh(r)) for r in placements if r["placed"]}
    identity = np.eye(4)
    out = {}
    for name, box in boxes.items():
        pts = box.tree.data
        b = box.bounds
        corners = np.array([[b[i][0], b[j][1], b[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        overlaps, unmeasured, nearest = {}, {}, {}
        pairs = {
            "fixed": ((n, None, identity, prepared(n)) for n in fixed_names + list(SHELLS)),
            "moving": ((n, q, T, prepared(n)) for n, poses in moving_parts for q, T in poses),
            "placed": ((n, None, identity, obj) for n, obj in boxes.items() if n != name),
        }
        for group, checks in pairs.items():
            overlaps[group], unmeasured[group] = {}, {}
            best, limit = None, 6.0 if group != "placed" else float("inf")
            for n, q, T, part in checks:
                volume, distance = compare(box.mf, pts, corners, T, part, limit)
                pose = {"pose": {k: round(float(v), 1) for k, v in q.items()}} if q is not None else {}
                if volume is None:
                    unmeasured[group].setdefault(n, pose)
                elif volume > 0 and volume > overlaps[group].get(n, {}).get("mm3", 0):
                    overlaps[group][n] = dict(mm3=volume, **pose)
                if distance < limit:
                    best, limit = dict(part=n, mm=round(distance, 2), **pose), distance
            nearest[group] = best
        out[name] = dict(
            overlap_fixed_mm3=round(sum(r["mm3"] for r in overlaps["fixed"].values()), 2)
                              if not unmeasured["fixed"] else None,
            nearest_fixed=nearest["fixed"], nearest_moving=nearest["moving"],
            nearest_placed_mm=nearest["placed"]["mm"] if nearest["placed"] else None,
            overlap_by_part={group: hits for group, hits in overlaps.items() if hits},
            overlap_unmeasured={group: hits for group, hits in unmeasured.items() if hits})
    return out


# ---------------------------------------------------------------------------------------------------------- main
BUDGET_T = (8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0)        # board stack heights tried, mm
BUDGET_WH = tuple(float(x) for x in range(20, 130, 10))        # board sides tried, mm


def budget(occ, stat_front, stat_back, placed_block, n=4):
    """The largest boards (flat boxes: two sides from BUDGET_WH, a height from BUDGET_T) that still fit one after the
    other, each with a straight insertion path: the room left for the boards still to be designed."""
    out = []
    occ, placed_block = occ.copy(), placed_block.copy()
    for _ in range(n):
        best = None
        S = sat(occ)
        Sp = {-1: sat(stat_front | placed_block), +1: sat(stat_back | placed_block)}
        sizes = sorted({tuple(sorted((a, b), reverse=True)) + (t,) for a in BUDGET_WH for b in BUDGET_WH for t in BUDGET_T
                        if min(a, b) >= t}, key=lambda d: -d[0] * d[1] * d[2])
        for d0 in sizes:
            if best is not None and d0[0] * d0[1] * d0[2] <= best[0]:
                break
            for d in orientations(d0):
                k = np.ceil(d / P).astype(int)
                fits = box_sums(S, k) == 0
                if not fits.any():
                    continue
                for direction, stat in ((-1, stat_front), (+1, stat_back)):
                    ok = fits & path_clear(stat, k, direction, Sp[direction])
                    if ok.any():
                        i0 = np.argwhere(ok)[0]
                        best = (d0[0] * d0[1] * d0[2], (0.0, i0, k, d, direction, LO + i0 * P + k * P / 2, None, None,
                                                         dict(name=f"budget_{len(out) + 1}")))
                        break
                if best is not None:
                    break
        if best is None:
            break
        out.append(put(occ, placed_block, best[1], f"Budget_board_{len(out) + 1}"))
    return out


def scenario(body, sets, sw, wall, inside_all, fw, bw, assembly, drop, items, with_budget=False, do_exact=True):
    """Pack items into the torso room left by the fixed parts that are not dropped; measure it."""
    v = P ** 3 / 1000.0
    _, fixed, fixed_names = torso_room(body, drop)
    inside = inside_all
    free = inside & ~(dilate(fixed) | dilate(sw, CLEAR_MOVING) | dilate(wall))
    block_front = dilate(fixed | bw | assembly)       # inserting along -y: front shell off, the back shell stays
    block_back = dilate(fixed | fw | assembly)
    placements, occ, placed = place_all(free.copy(), block_front, block_back, items)
    space = budget(occ, block_front, block_back, placed) if with_budget else None
    free_after = free & ~dilate(placed)
    lab, nlab = ndimage.label(free_after)
    sizes = np.bincount(lab.ravel())[1:] if nlab else np.array([0])
    hull = trimesh.util.concatenate([body.mesh(n) for n in SHELLS]).convex_hull
    for r in placements:
        if r["placed"]:
            b = np.asarray(r["bounds_mm"], float)
            corners = np.array([[b[i][0], b[j][1], b[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
            r["corners_inside_shell_hull"] = int(hull.contains(corners).sum())
    room = dict(enclosed=round(float(inside.sum()) * v, 1),
                fixed_parts=round(float((inside & fixed).sum()) * v, 1),
                free_with_clearances=round(float(free.sum()) * v, 1),
                items_total=round(sum(float(np.prod(it["size_mm"])) for it in items) / 1000.0, 1),
                placed_items=round(sum(float(np.prod(r["size_mm"])) for r in placements if r["placed"]) / 1000.0, 1),
                free_after_placing=round(float(free_after.sum()) * v, 1),
                largest_free_pocket_after=round(float(sizes.max()) * v, 1) if len(sizes) else 0.0)
    S = sat(~free)
    fits = {}
    for it in items:
        fits[it["name"]] = sum(int(clear.sum()) for clear in (
            box_sums(S, np.ceil(d / P).astype(int)) == 0 if mask is None else corr(~free, mask) < 0.5
            for d, mask, _ in masks(it)))
    check = exact(body, placements + (space or []), fixed_names, sets) if (EXACT and do_exact) else {}
    return dict(room_cm3=room, **({"room_left_for_boards_to_design": space} if space is not None else {}),
                fixed_parts=fixed_names, placements=placements, exact_check=check,
                positions_in_empty_room=fits, not_placed=[r["item"] for r in placements if not r["placed"]]), placed


def build(args):
    t0 = time.time()
    man, body = load_body()
    sets = limb_sets(body)
    wall, fixed_all, _ = torso_room(body)
    assembly = assembly_obstacles(body)
    sw, per_set = swept(body, sets)
    inside = enclosed(wall | fixed_all | sw) | (fixed_all & ~wall)
    parts = body.parts
    fw, bw = np.zeros(SHAPE, bool), np.zeros(SHAPE, bool)
    mark(fw, solid_points(body.mesh(SHELLS[0]), key(parts[SHELLS[0]])))
    mark(bw, solid_points(body.mesh(SHELLS[1]), key(parts[SHELLS[1]])))
    old = {}
    if ONLY and RECORD.exists():
        prev = json.loads(RECORD.read_text())
        same = (prev["manifest_sha256"] == hashlib.sha256((ROOT / MANIFEST).read_bytes()).hexdigest() and
                prev["neck"]["sha256"] == man["neck_source"]["sha256"])
        if not same:
            sys.exit("--only: the body or neck manifest changed since the record; run the full build")
        old = prev["scenarios"]
        for v in old.values():
            v.pop("what", None)                          # written afresh below

    def want(name):
        return not ONLY or name == ONLY or name not in old

    keep = scenario(body, sets, sw, wall, inside, fw, bw, assembly, lambda n, p: False, ITEMS)[0] \
        if want("keep") else old["keep"]
    others = [it for it in ITEMS if not it["name"].startswith("Cell_")]
    cell10 = [it for it in ITEMS if it["name"].startswith("Cell_")]
    # today's nine cells where they are, a tenth placed, the carriers rebuilt around them
    plus1 = scenario(body, sets, sw, wall, inside, fw, bw, assembly,
                     lambda n, p: is_carrier(n, p) and not p.get("role", "").startswith("battery"),
                     cell10 + REBUILD_ITEMS + others)[0] if want("today_plus_one") else old["today_plus_one"]
    # the tenth cell is bought, so it is in this list
    bought = [it for it in cell10 + REBUILD_ITEMS + others if it["kind"] == "bought" or it["name"].startswith("CAN_")]
    plus1_bought = scenario(body, sets, sw, wall, inside, fw, bw, assembly,
                            lambda n, p: is_carrier(n, p) and not p.get("role", "").startswith("battery"),
                            bought, with_budget=True)[0] if want("today_plus_one_bought") else old["today_plus_one_bought"]
    designed, boards_sha = designed_items()
    on_boards = ("Reg_5V_supervisor_D36V28F5",)           # soldered on the brake clamp board (rs05_boards.py)
    if want("today_plus_one_designed"):
        plus1_designed = scenario(body, sets, sw, wall, inside, fw, bw, assembly,
                                  lambda n, p: is_carrier(n, p) and not p.get("role", "").startswith("battery"),
                                  [it for it in bought if it["name"] not in on_boards] + designed, with_budget=True)[0]
        plus1_designed["boards_sizes_sha256"] = boards_sha
    else:
        plus1_designed = old["today_plus_one_designed"]
    # today's chassis, pelvis cradle, rear IMU/ADC carrier and nine cells stay; only the front power carrier (stage 3)
    # and the r33 boards it holds come out: the smallest carrier rebuild
    if want("chassis_kept_designed"):
        chassis_kept = scenario(body, sets, sw, wall, inside, fw, bw, assembly, drop_for("chassis_kept_designed"),
                                [it for it in bought if it["name"] not in on_boards + ("IMU_board_4517",
                                                                                                "ADC_board_6494")]
                                + designed, with_budget=True)[0]
        chassis_kept["boards_sizes_sha256"] = boards_sha
    else:
        chassis_kept = old["chassis_kept_designed"]
    # the chassis (shoulder grips, neck cradle, hip mounts) and the pelvis cradle with today's nine cells stay; both the
    # front power carrier and the rear IMU/ADC carrier come out, and everything else goes in, IMU and ADC included
    if want("chassis_cradle_kept_designed"):
        cradle_kept = scenario(body, sets, sw, wall, inside, fw, bw, assembly, drop_for("chassis_cradle_kept_designed"),
                               [it for it in bought if it["name"] not in on_boards] + designed,
                               with_budget=True)[0]
        cradle_kept["boards_sizes_sha256"] = boards_sha
    else:
        cradle_kept = old["chassis_cradle_kept_designed"]
    # the same set, each item mounted: what the new front and rear carriers are designed from
    if want("carriers_planned"):
        planned = scenario(body, sets, sw, wall, inside, fw, bw, assembly, drop_for("carriers_planned"),
                           [mounted(it) for it in bought if it["name"] not in on_boards] + [mounted(it) for it in designed],
                           with_budget=False)[0]
        planned["boards_sizes_sha256"] = boards_sha
        planned["mount"] = dict(guide_rail_mm=GUIDE_RAIL_MM, wire_band_mm=WIRE_BAND_MM, saddle_wall_mm=SADDLE_WALL_MM)
    else:
        planned = old.get("carriers_planned")
    # two ways to free the torso, each measured the same way: the head's own power in the head (its 12 V regulator and
    # the compute's 5 V regulator), or the four USB bus adapters next to the ROCK 4D in the head
    head_power = ("Reg_12V_H_D42V110F12", "Reg_5V_compute_D42V110F5")
    head_adapters = ("CAN_R_CANable2", "CAN_L_CANable2", "TTL_R_Waveshare_adapter", "TTL_L_Waveshare_adapter")
    variants = {}
    compute_set = head_adapters + ("Reg_5V_compute_D42V110F5",)      # everything that serves the ROCK 4D
    for variant, out in (("carriers_planned_head_power", head_power), ("carriers_planned_head_adapters", head_adapters),
                         ("carriers_planned_head_compute_set", compute_set),
                         ("carriers_planned_head_all", head_adapters + head_power),
                         # what the head has room for (rs05_head_fit.py, 2026-12-21): one CAN and one servo-bus adapter
                         ("carriers_planned_head_split", ("CAN_R_CANable2", "TTL_R_Waveshare_adapter")),
                         # the result: one CAN and one servo-bus adapter in the head, and the torso's 5 V compute
                         # regulator dropped: the head the owner accepted (M-f78pta) makes the ROCK 4D's 5 V itself
                         # with a Pololu D24V50F5 on the 12 V head feed (rs05_head_fit.py places it)
                         ("carriers_final", ("CAN_R_CANable2", "TTL_R_Waveshare_adapter", "Reg_5V_compute_D42V110F5"))):
        if want(variant):
            v = scenario(body, sets, sw, wall, inside, fw, bw, assembly, drop_for("carriers_planned"),
                         [mounted(it) for it in bought + designed if it["name"] not in on_boards + out])[0]
            v["boards_sizes_sha256"] = boards_sha
            if variant == "carriers_final":
                v["moved_to_head"] = list(out[:2])
                v["dropped"] = [out[2]]
            else:
                v["moved_to_head"] = list(out)
            variants[variant] = v
        elif old.get(variant):
            variants[variant] = old[variant]
    tried, best = [], None
    for form in (PACK_FORMS if want("rebuild") else []):
        rebuild, _ = scenario(body, sets, sw, wall, inside, fw, bw, assembly, is_carrier, pack_items(form) + REBUILD_ITEMS + others,
                              do_exact=False)
        packed = [r for r in rebuild["placements"] if r["item"].startswith("Pack_block")]
        cells = sum(r.get("cells", 0) for r in packed if r["placed"])
        tried.append(dict(form=form[0], block_mm=[[round(x, 1) for x in block_size(b)] for b in form[1]],
                          cells_placed=cells, not_placed=rebuild["not_placed"]))
        print("pack form", tried[-1])
        rebuild["pack_form"] = form[0]
        if best is None or (cells, -len(rebuild["not_placed"])) > best[0]:
            best = ((cells, -len(rebuild["not_placed"])), rebuild)
        if cells == 10 and not rebuild["not_placed"]:
            break
    rebuild = best[1] if best else old["rebuild"]
    if best:
        rebuild["pack_forms_tried"] = tried
    if EXACT and best:
        rebuild["exact_check"] = exact(body, rebuild["placements"], rebuild["fixed_parts"], sets)
    rec = dict(
        schema="ape0.power.rs05-fit.v1", task="T-6857fs", layout="robot/electronics/power/rs05-layout.json (T-56bwsw)",
        decision="M-radak2 (10S1P P50B, one pack)",
        manifest=MANIFEST, manifest_sha256=hashlib.sha256((ROOT / MANIFEST).read_bytes()).hexdigest(),
        neck=dict(man["neck_source"], decision="M-y6jmrq (owner 2026-12-20: XM335 purged, ST servos)"),
        method=__doc__.split("\n\n")[1].strip() + "\n\n" + __doc__.split("\n\n")[2].strip(),
        limitations=[
            "The fit and insertion screens are bounded by the voxel grid and the selected joint samples.",
            "The ST3215 neck and RS05 shoulder drums interfere in the composed CAD; the volume checks measure "
            "electrical placements against that geometry, not interference between existing body parts.",
            "Wiring, connector access, mounts and the shell installation sequence are unverified.",
        ],
        voxel_mm=P, clearance_fixed_mm=CLEAR * P, clearance_moving_mm=CLEAR_MOVING * P, exact_check_run=EXACT,
        moving_groups={s[0]: dict(poses=len(s[2]), voxels=per_set[s[0]]) for s in sets},
        items=[{k: it[k] for k in ("name", "size_mm", "kind", "group", "source")} for it in REBUILD_ITEMS + ITEMS],
        pack_forms=[dict(form=f[0], rows=f[1], block_mm=[[round(x, 1) for x in block_size(b)] for b in f[1]])
                    for f in PACK_FORMS],
        scenarios=dict(
            keep=dict(what="today's spine chassis, pelvis cradle, front power carrier (r33 supervisor and precharge "
                           "boards), rear IMU/ADC carrier and nine cells stay; the new set goes in around them", **keep),
            today_plus_one=dict(what="today's nine cells stay where they are; the printed carriers, r33 boards and IMU/ADC "
                                     "come out; a tenth cell and every board are packed; the room left is what new "
                                     "carriers must be designed in", **plus1),
            today_plus_one_bought=dict(what="as today_plus_one with only the tenth cell and the bought boards (maker "
                                            "sizes; CANable 2.0 as its planning envelope) placed, then the largest "
                                            "flat boards that still go in one after the other: the room left for the "
                                            "boards still to be designed", **plus1_bought),
            today_plus_one_designed=dict(what="as today_plus_one with the bought boards and the custom boards sized from "
                                              "their components (rs05_boards.py) plus the XT60 service disconnect and "
                                              "XT30 charge port; then the room still left", **plus1_designed),
            chassis_kept_designed=dict(what="today's chassis, pelvis cradle, rear IMU/ADC carrier (with the IMU and ADC) "
                                            "and nine cells stay; the front power carrier and the r33 boards come out; "
                                            "the tenth cell, the bought boards, the custom boards, XT60 and XT30 go in",
                                       **chassis_kept),
            chassis_cradle_kept_designed=dict(what="today's chassis (shoulder grips, neck cradle, hip mounts), pelvis "
                                                   "cradle and nine cells stay; the front power carrier and the rear "
                                                   "IMU/ADC carrier come out; the tenth cell, the bought boards (IMU and "
                                                   "ADC included), the custom boards, XT60 and XT30 go in",
                                              **cradle_kept),
            **({"carriers_planned": dict(what="as chassis_cradle_kept_designed with every item mounted: boards in "
                                              "card guides (rails on the long edges, a wire band on the short "
                                              "ones), the tenth cell in a saddle; baseline before moving adapters to the head",
                                         **planned)} if planned else {}),
            **{k: dict(what={
                "carriers_planned_head_power": "as carriers_planned with the head's 12 V regulator and the compute's "
                                               "5 V regulator moved to the head (not placed in the torso)",
                "carriers_planned_head_adapters": "as carriers_planned with the four USB bus adapters moved to the head "
                                                  "(not placed in the torso)",
                "carriers_planned_head_compute_set": "as carriers_planned with the four USB bus adapters and the "
                                                     "compute's 5 V regulator moved to the head (not placed in the torso)",
                "carriers_planned_head_all": "as carriers_planned with the four USB bus adapters and both head "
                                             "regulators moved to the head (not placed in the torso)",
                "carriers_planned_head_split": "as carriers_planned with one CAN and one servo-bus adapter (what the "
                                               "head has room for, rs05-head-fit.json) moved to the head",
                "carriers_final": "the result: as carriers_planned with the right CAN and servo-bus adapters in the "
                                  "head (rs05-head-fit.json) and the torso's 5 V compute regulator dropped, because "
                                  "the accepted head makes the ROCK 4D's 5 V itself (M-f78pta: a Pololu D24V50F5 on "
                                  "the 12 V head feed, placed in the head fit)"}[k], **v) for k, v in variants.items()},
            rebuild=dict(what="today's printed carriers, cells, r33 boards and IMU/ADC come out (shells, RS05 drums, "
                              "hip yaw cases and neck core stay); the ten cells go in as welded blocks (the pack form "
                              "that placed most cells) and every board is packed; the room left is what a new chassis "
                              "must be designed in", **rebuild)),
        seconds=round(time.time() - t0, 1))
    RECORD.write_text(json.dumps(rec, indent=1) + "\n")
    for k in rec["scenarios"]:
        sc = rec["scenarios"][k]
        print(k, json.dumps(dict(room=sc["room_cm3"], not_placed=sc["not_placed"])))
    print("seconds", rec["seconds"])
    if not args.no_views:
        for k in rec["scenarios"]:
            args.scenario = k
            views(args)


def views(args):
    """Renders of the torso with the placed set (derived): owner, front, side, top; shells clear, limbs hidden."""
    sys.path.insert(0, str(ROOT / "robot/actuators/rs05-fit"))
    import views as V
    rec = json.loads(RECORD.read_text())
    manifest_bytes = (ROOT / MANIFEST).read_bytes()
    man = compose_neck(json.loads(manifest_bytes))
    for source, measured, current in (
        ("RS05 body", rec["manifest_sha256"], hashlib.sha256(manifest_bytes).hexdigest()),
        ("ST3215 neck", rec["neck"]["sha256"], man["neck_source"]["sha256"]),
    ):
        if current != measured:
            print(f"Warning: {source} manifest differs from the measured input. "
                  "This render combines the saved placements with current geometry.", file=sys.stderr)
    which = getattr(args, "scenario", "rebuild")
    sc = rec["scenarios"][which]
    drop = drop_for(which)
    parts = [p for p in man["parts"] if p["owning_link"] == "torso" and not drop(p["name"], p)]
    mesh_dir = WORK / "boxes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    for r in sc["placements"] + sc.get("room_left_for_boards_to_design", []):
        if not r["placed"]:
            continue
        f = mesh_dir / f"{r['item']}.stl"
        m = item_mesh(r)
        m.export(f)
        parts.append(dict(name=r["item"], owning_link="torso", mesh=str(f.relative_to(ROOT)), bounds_mm=r["bounds_mm"],
                          role="battery_cell" if r["item"].startswith(("Cell_", "Pack_")) else
                          ("source_power_board" if r["item"].startswith("Budget_") else "power_fit_box"),
                          rs05_new=not r["item"].startswith(("Pack_", "Budget_"))))
    scene = dict(man, parts=parts)
    out = WORK / f"torso-fit-{which}.png"
    V.render(scene, out, None, "clear", "[[0,0.005,0.30],0.62]", {}, args.size)
    print("render", out.relative_to(ROOT))
    return out


BUILT = "artifacts/robot/body/rs05/carriers/assembly-parts-rs05-carriers.json"   # rs05_power_carriers.py build
BUILT_RECORD = ROOT / "robot/electronics/power/rs05-carriers-fit.json"
PATH_INSET_MM = 1.5          # the insertion prism trims all four edges including those the card guides' far-end lips overhang
LATER = ("_bracket", "_cell_strap", "_board_")   # fitted after the boards they cover (assembly order, report.json)


def built(args):
    """The fit rerun on the carriers as built: each board at its seat in the printed carriers (rs05_power_carriers.py),
    with the carriers, their hardware and every other torso part fixed; the same exact check as the scenarios (mesh
    overlaps, sampled distances to the fixed parts and to the moving parts at every swept pose), plus each board's
    reduced straight prism from its seated outer face to its open side against a subset of obstacles (the carriers, their
    chassis screws and inserts, the boards the fit placed before it, the shell that stays on)."""
    global MANIFEST
    t0 = time.time()
    MANIFEST = BUILT
    man, body = load_body()
    sets = limb_sets(body)
    parts = body.parts
    fit = {r["item"]: r for r in json.loads(RECORD.read_text())["scenarios"]["carriers_final"]["placements"]}
    boards = [n for n in fit if n in parts]                      # the fit's order
    missing = [n for n, r in fit.items() if r["placed"] and n not in parts]
    if missing:
        sys.exit(f"built: the carriers manifest lacks {missing}; rerun rs05_power_carriers.py build")
    _, _, fixed_names = torso_room(body, lambda n, p: n in fit)
    # each board as the overlay models it (the tenth cell with its wrap already in its diameter)
    placements = [dict(item=n, placed=True, bounds_mm=parts[n]["bounds_mm"], solid=body.mesh(n)) for n in boards]
    check = exact(body, placements, fixed_names, sets)
    for n in boards:                                 # its own retention screw and spacer pass through its corner hole
        own = {m: v for m, v in check[n]["overlap_by_part"].get("fixed", {}).items()
               if m.endswith(f"_board_{n}_M2x6") or (m.endswith("_board_spacers") and
                                                      any(k.endswith(f"_board_{n}_M2x6") for k in parts))}
        if own:
            check[n]["through_corner_hole_mm3"] = {m: round(v["mm3"], 2) for m, v in own.items()}
            check[n]["overlap_by_part"]["fixed"] = {m: v for m, v in check[n]["overlap_by_part"]["fixed"].items() if m not in own}
            check[n]["overlap_fixed_mm3"] = round(sum(v["mm3"] for v in check[n]["overlap_by_part"]["fixed"].values()), 2)
    grid = np.zeros(SHAPE, bool)
    obstacles = [n for n in fixed_names if not any(t in n for t in LATER)]
    paths = {}
    for i, n in enumerate(boards):
        b = np.asarray(parts[n]["bounds_mm"], float)
        front = fit[n]["insert_along"].startswith("-y")
        lo, hi = b[0].copy(), b[1].copy()
        lo[[0, 2]] += PATH_INSET_MM
        hi[[0, 2]] -= PATH_INSET_MM
        lo[1], hi[1] = (LO[1], b[0][1]) if front else (b[1][1], HI[1])
        stays = SHELLS[1] if front else SHELLS[0]
        i0, i1 = idx(np.array([lo + P / 2])), idx(np.array([hi - P / 2]))    # the voxels whose centres are in the prism
        hits = {}
        for m in obstacles + boards[:i] + [stays]:      # on the fit's voxels (1 mm), as the fit screened the paths
            pb = np.asarray(parts[m]["bounds_mm"], float)
            if np.any(pb[1] < lo) or np.any(pb[0] > hi):
                continue
            grid[:] = False
            mark(grid, solid_points(body.mesh(m), key(parts[m])))
            v = int(grid[i0[0][0]:i1[0][0] + 1, i0[0][1]:i1[0][1] + 1, i0[0][2]:i1[0][2] + 1].sum()) * P ** 3
            if v:
                hits[m] = v
        paths[n] = dict(insert_along=fit[n]["insert_along"],
                        prism_mm=[[round(float(x), 2) for x in lo], [round(float(x), 2) for x in hi]], blocked_voxels_mm3=hits)
    rec = dict(
        schema="ape0.power.rs05-carriers-fit.v1", task="T-qkhhnx",
        manifest=BUILT, manifest_sha256=hashlib.sha256((ROOT / BUILT).read_bytes()).hexdigest(),
        generator="robot/body/rs05/rs05_power_carriers.py build (the RS05 manifest with stage 3 and 4 replaced by the "
                  "printed power carriers, their hardware and the boards at their seats)",
        neck=man["neck_source"], method=built.__doc__.strip(),
        limitations=["Boards are the overlay's solids: the PCB over its footprint and the components above it 1.2 mm in "
                     "from the long edges, where the rails' walls and lips sit (custom boards keep 1.5 mm free, "
                     "rs05-boards.json; assumed for the bought modules). As full boxes the brackets would reach 9.9 to "
                     "20.1 mm3 into the TTL_L, IMU and BMS edge strips. Connectors and wires beyond the card guides' "
                     "allowances are not modelled.",
                     f"Insertion prisms leave out {PATH_INSET_MM} mm along all four edges (including the far-end lips) and the "
                     "in-plane 1.3 mm slide into the grooves; the brackets, the cell strap and the board screws go in "
                     "after the boards they cover and are not obstacles.",
                     "The ST3215 neck and RS05 shoulder drums interfere in the composed CAD (rs05-fit.json)."],
        clearance_aimed_mm=dict(fixed=CLEAR * P, moving=CLEAR_MOVING * P),
        moving_groups={s[0]: len(s[2]) for s in sets},
        boards=boards, exact_check=check, insertion_paths=paths, seconds=round(time.time() - t0, 1))
    BUILT_RECORD.write_text(json.dumps(rec, indent=1) + "\n")
    for n in boards:
        e = check[n]
        print(n, "| overlap fixed", e["overlap_fixed_mm3"], "moving", e["overlap_by_part"].get("moving"),
              "| nearest fixed", e["nearest_fixed"], "moving", e["nearest_moving"], "placed", e["nearest_placed_mm"],
              "| path", paths[n]["blocked_voxels_mm3"], "| by part", e["overlap_by_part"].get("fixed"))
    print("seconds", rec["seconds"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build", "views", "built"))
    ap.add_argument("--no-views", action="store_true")
    ap.add_argument("--size", type=int, default=560)
    ap.add_argument("--only", help="recompute one scenario and keep the others from the record (same inputs)")
    ap.add_argument("--quick", action="store_true", help="skip the exact mesh check (iteration only)")
    ap.add_argument("--scenario", default="today_plus_one",
                    choices=("keep", "today_plus_one", "today_plus_one_bought", "today_plus_one_designed", "chassis_kept_designed",
                             "chassis_cradle_kept_designed", "carriers_planned",
                             "carriers_planned_head_power", "carriers_planned_head_adapters",
                             "carriers_planned_head_compute_set", "carriers_planned_head_all",
                             "carriers_planned_head_split", "carriers_final", "rebuild"))
    ap.add_argument("--manifest", help="debug only: another manifest (the record names the one it read)")
    a = ap.parse_args()
    if a.only:
        global ONLY
        ONLY = a.only
    if a.quick:
        global EXACT
        EXACT = False
    if a.manifest:
        global MANIFEST
        MANIFEST = a.manifest
    {"build": build, "views": views, "built": built}[a.cmd](a)


if __name__ == "__main__":
    main()
