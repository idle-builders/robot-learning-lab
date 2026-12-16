"""Torso core parts and their screw connections (Idle T-j4yf5h; before: T-nh6ytf, T-bv7bwe, T-htfaaz, T-jxshhv, T-zqs8fr).

Builds the spine chassis (spine_chassis.py), the front power carrier and the rear IMU / ADC carrier (torso_carriers.py), all clean
on the design kit, with the hardware they carry, and patches the roll-flip variant manifest:

  chassis sleeves      pressed 304 clearance sleeves (shop sizes): the hip yaw cases' rail and deck holes, the shoulder pitch cheeks,
                       the pelvis core posts; the 4 brass M3 x 4 heat-set inserts of the neck anchor pad (robot/body/neck-head/
                       neck_anchor.json) join the same sleeve part (the checks find a part's pressed-in hardware by its _steel_sleeves name)
  stage joints         brass M3 x 4 heat-set inserts in the chassis (owner 2026-12-14; were threaded M2 steel sleeves, T-bv7bwe),
                       in its sleeve part with the neck anchor's: 4 for the cradle (back face), 4 for the front carrier (rail fronts,
                       top blocks), 6 for the rear carrier (back face); ISO 7380-1 M3 x 8 from the carrier side, no nut
  hip yaw case screws  ISO 7380-1 M2 into the ST3215 cases' inboard holes, 2 from below through the rail, 2 from above through the deck,
                       per side (the case sat unscrewed in its pocket before)
  stage 4 board screws the IMU's and the ADC's 4 + 4 ISO 7380-1 M2 x 6 into brass M2 x 3 heat-set inserts in the rear carrier
                       (spine_chassis.BOARD_INSERT; were threaded steel sleeves and PA2 into printed pilots, neither in the hardware set)
  shoulder pitch case  ISO 7380-1 M2 x 12 through the cheek's ISO 7092 washer, the cheek sleeve and a 3 mm set tube into the STS3250
  screws               case's tapped -y holes, per side 4 (were PA2 x 12 ISO 7045 on a measured 0.5 mm washer)

  recreate:  .venv/bin/python -B robot/body/torso/torso_screws.py build   (parts + records.json in OUT)
             .venv/bin/python -B robot/body/torso/torso_screws.py apply   (patch the roll-flip variant manifest)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "robot/body/motor-refit"))
sys.path.insert(0, str(ROOT / "robot/body"))
sys.path.insert(0, str(ROOT / "robot/body/fastening"))
sys.path.insert(0, str(ROOT / "robot/body/bom"))
sys.path.insert(0, str(ROOT / "robot/body/standard-hardware"))
import bom_config as BOM_CONFIG  # noqa: E402
import hardware_set as HS  # noqa: E402  the body's hardware set (T-nbjes7)
CFG = BOM_CONFIG.section("torso-screws")   # configured values: robot/body/torso/torso_screws.bom.yaml config:

OUT = ROOT / "artifacts/robot/body/torso/torso-screws"
VARIANT = ROOT / "artifacts/robot/body/ape-proportions/shell-pass/assembly-parts-roll-flip.json"
STAGE3 = "stage3_front_power_electronics_carrier"
PART, SLEEVES = f"combined__{STAGE3}", f"combined__{STAGE3}_steel_sleeves"
STAGE4 = "stage4_rear_imu_adc_carrier"
PART4, SLEEVES4 = f"combined__{STAGE4}", f"combined__{STAGE4}_steel_sleeves"
LEGACY_BOARD_SCREWS = ("IMU_M2x6_", "ADC_M2x6_")
STALE = ("torso_mate_",)      # torso_mate_<n>_M3x16_socket_screw / _rear_M3_washer / _front_M3_washer / _M3_hex_nut
GENERATED = ("stage1_iface_threaded_sleeve_", "stage1_iface_insert_", "stage4_imu_threaded_sleeve_", "stage4_imu_insert_", "stage4_adc_insert_",
             "torso_iface_", "lower__R_yaw_case_", "lower__L_yaw_case_", "upper__A_R_clocked_pitch_PA2x",
             "upper__A_L_clocked_pitch_PA2x", "upper__A_R_clocked_pitch_M2x", "upper__A_L_clocked_pitch_M2x")   # this builder's hardware


STAGE1 = "stage1_center_torso_spine_chassis"
STAGE1_SLEEVES = f"combined__{STAGE1}_steel_sleeves"
PART1 = f"combined__{STAGE1}"
# ISO 7380-1 button head M2 (dk 3.5, k 1.04): low enough for the front carrier's joints under the power supervisor
BUTTON_M2 = dict(thread="M2", major=2.0, head_d=3.5, head_h=1.04, standard="ISO 7380-1")
# ISO 7380-1 M3 (dk 5.7, k 1.65, checks/data/hardware.json): the stage joints into the chassis' brass M3 x 4 heat-set inserts (owner 2026-12-14)
BUTTON_M3 = dict(thread="M3", major=3.0, head_d=5.7, head_h=1.65, standard="ISO 7380-1")
JOINT_SCREW_L = {"stage2": 8, "stage3": 8, "stage4": 8}        # the 3.0 clamp (torso_carriers.JOINT_CLAMP) + the 4.0 insert + 1.0 into its tip bore
YAW_CASE_SCREW_L = {"rail": 10, "deck": 8}   # rail 6.0 + 4.0 (ST3215 reference engagement); deck 6.0 + 2.0 of the 2.8 hole (the set has no 5.5 tube)
BOARD_SCREW_L = 6              # the rear boards' M2 into their M2 x 3 inserts: IMU board 1.57 + 3.0 + 1.43 (the tip 0.35 short of the cell's fin
                               # behind the plate), ADC board 1.33 + 3.0 + 1.67
# shoulder pitch clocked screws: the PA2x10 (assembly generator, pinned) engaged 1.8 of the STS3250 case's 3.0 reference. The case's
# mount holes are tapped M2 in aluminium (robot/actuators/interfaces/standard-parts.json, STS3250.case-y: reference engagement 3.0,
# modelled depth 4.8), so the screw is the hardware set's ISO 7380-1 M2 x 12 button head (was PA2x12 ISO 7045, a thread-former for
# plastics; T-nbjes7), dk / k from robot/body/checks/data/hardware.json. Its washer is the set's ISO 7092 M2 (2.2 / 4.5 x 0.3; was a
# measured 2.2 / 4.2 x 0.5 at x 39.925 .. 40.425, from the pinned assembly), flush on the cheek's inboard face (spine_chassis CHEEK_X,
# 40.4), so the head seats at 40.1 (was 39.9) and the M2x12 ends at 52.1: 4.48 into the 4.8 hole from the case face (47.62), the tip
# 0.32 off its bottom (was 4.28 / 0.52). Their 3 mm spacers (cheek face 44.4 .. 47.4, the case 47.62) are the set's M2 tube
# 3.5 x 2.1 x 3 (hardware-set.json; were 4.2 / 2.4, then the shop size 4.0 x 2.1); length and seat unchanged
_B = json.loads((ROOT / "robot/body/checks/data/hardware.json").read_text())["screw_standards"]["head_types"]["ISO 7380-1"]["M2"]
PITCH_BUTTON = dict(thread="M2", major=2.0, head_d=_B["dk"], head_h=_B["k"], standard="ISO 7380-1")
_PW = HS.load()["washers"]["sizes"]["M2"]
PITCH_WASHER = (_PW["outer_dia_mm"], _PW["inner_dia_mm"], _PW["thickness_mm"])   # ISO 7092 M2 (outer, inner, thickness)
PITCH_FACE_X = 40.4                      # the cheek's inboard face (spine_chassis.CHEEK_X[0]): the washer's clamped face
PITCH_SEAT_X = round(PITCH_FACE_X - PITCH_WASHER[2], 4)   # the head's seat on the washer (40.1)
PITCH_SPACER_X, PITCH_SCREW_L = (44.4, 47.4), 12
_PT = HS.tube("M2", PITCH_SPACER_X[1] - PITCH_SPACER_X[0])
assert _PT["recess"] == 0 and _PT["pieces"] == 1, _PT
PITCH_SPACER = (_PT["od"], _PT["id"])
FRONT_SPACER_Y = (-37.123, -35.123)      # the old spacers' faces (board front .. front washer)
LEGACY_PITCH_SCREWS = ("upper__A_R_clocked_pitch_PA2x10_", "upper__A_L_clocked_pitch_PA2x10_")


def _tube(p_in, p_out, ro, ri):
    import numpy as np
    from design_kit import connector as K
    a, b = np.asarray(p_in, float), np.asarray(p_out, float)
    return K.boolean("cut", K.cyl(tuple(a), tuple(b), ro), [K.cyl(tuple(a + (a - b) * 0.05), tuple(b + (b - a) * 0.05), ri)])


def _screw(head_seat, axis, L, spec=BUTTON_M2):
    """Head (on the seat, outside) + shank of length L along axis (head to tip) as one solid."""
    import numpy as np
    from design_kit import connector as K
    s, d = np.asarray(head_seat, float), np.asarray(axis, float) / np.linalg.norm(axis)
    head = K.cyl(tuple(s - d * spec["head_h"]), tuple(s), spec["head_d"] / 2)
    return K.largest(K.boolean("fuse", head, [K.cyl(tuple(s), tuple(s + d * L), spec["major"] / 2)]))


def _hw_record(MR, name, solid, role, spec):
    rec = dict(MR.save(name, solid.wrapped, "purchased"), role=role, owning_link="torso", hardware_spec=spec)
    rec.update(BOM_CONFIG.mass_record(name, rec["volume_mm3"], "torso-screws", fallback="HARDWARE_MATERIAL", basis="native STEP volume"))
    return rec


def build():
    import numpy as np
    from build123d import Compound
    import common
    import motor_refit as MR
    import spine_chassis as SC
    import torso_carriers as TC
    (OUT / "parts").mkdir(parents=True, exist_ok=True)
    MR.PARTS = OUT / "parts"
    common.STAGE4_BOSS_REAR_Y = SC.BACK_Y                      # the rear carrier's plate, its full 4.0 (stage4_board_sites)
    common.STAGE4_FRONT_Y += SC.DORSAL_BACK - common.STAGE4_BOARD_SHIFT_Y   # the boards moved back with the chassis' back face
    common.STAGE4_BOARD_SHIFT_Y = SC.DORSAL_BACK
    rails = common.stage4_rail_sites()
    ch = SC.build(rails, CFG)
    rear, rear_sites, imu_sites = TC.rear_carrier(rails)
    front, front_sites = TC.front_carrier()
    recs = {PART1: MR.save(PART1, ch["solid"].wrapped, "printed"), PART: MR.save(PART, front.wrapped, "printed"),
            PART4: MR.save(PART4, rear.wrapped, "printed")}
    # pressed sleeves: chassis (clearance sites + core post sleeves + neck anchor inserts), front, rear
    clear = [s for s in ch["sites"] if s["kind"] == "clearance"]
    joint_sites = [s for s in ch["sites"] if s["kind"] == "insert"]       # the stage joints' M3 heat-set inserts (spine_chassis.JOINT_INSERT)
    inserts = neck_anchor_inserts(neck_anchor()) + [_tube(s["p_in"], s["p_out"], s["od"] / 2, s["id"] / 2) for s in joint_sites]
    sl1 = [_tube(s["p_in"], s["p_out"], s["od"] / 2, s["id"] / 2) for s in clear] + list(ch["post_sleeves"])
    recs[STAGE1_SLEEVES] = MR.save(STAGE1_SLEEVES, Compound(children=sl1 + inserts).wrapped, "purchased")
    steel, brass = BOM_CONFIG.material_row(CFG["HARDWARE_MATERIAL"]), BOM_CONFIG.material_row(CFG["INSERT_MATERIAL"])
    recs[STAGE1_SLEEVES]["mass_kg"] = round((sum(s.volume for s in sl1) * steel["density_g_cm3"] +
                                             sum(s.volume for s in inserts) * brass["density_g_cm3"]) * 1e-6, 6)
    recs[STAGE1_SLEEVES]["mass_basis"] = ("native STEP volume per solid: sleeves x steel, the neck anchor's and the stage joints' inserts x brass"
                                          " (torso_screws.bom.yaml config)")
    for name, sites in ((SLEEVES, front_sites), (SLEEVES4, rear_sites)):
        recs[name] = MR.save(name, Compound(children=[_tube(s["p_in"], s["p_out"], s["od"] / 2, s["id"] / 2) for s in sites]).wrapped, "purchased")
        recs[name].update(BOM_CONFIG.mass_record(name, recs[name]["volume_mm3"], "torso-screws", fallback="HARDWARE_MATERIAL",
                                                 basis="native STEP volume"))
    # stage joints: brass M3 x 4 heat-set insert in the chassis (in its sleeve part, above) + button M3 x 8 from the carrier side
    added, joints = {}, []
    carrier_sites = {s["joint"]: s for s in front_sites + rear_sites if s.get("joint")}
    carrier_sites.update({s["joint"]: s for s in TC.cradle_sites()})
    for s in joint_sites:
        j = s["joint"]; tag = j.split("_")[0]
        c = carrier_sites[j]
        L = JOINT_SCREW_L[tag]
        sn = f"torso_iface_{j}_M3x{L}"
        added[sn] = _hw_record(MR, sn, _screw(c["p_in"], np.subtract(c["p_out"], c["p_in"]), L, BUTTON_M3), "fastener",
                               dict(kind="screw", standard=BUTTON_M3["standard"], thread="M3", length_mm=L,
                                    threaded_into=f"{STAGE1_SLEEVES} (heat-set insert at {j})"))
        joints.append(dict(joint=j, screw=sn, insert_mm=[s["p_in"], s["p_out"]], head_seat_mm=c["p_in"], length_mm=L))
    # IMU and ADC boards: brass M2 x 3 heat-set inserts in the rear carrier, M2 x 6 button screws from the boards (spine_chassis.BOARD_INSERT)
    count = {}
    for s in imu_sites:
        tag = "IMU" if s["board"] == TC.IMU_BOARD else "ADC"
        i = count[tag] = count.get(tag, -1) + 1
        tn = f"stage4_{tag.lower()}_insert_{i}_M2"
        added[tn] = _hw_record(MR, tn, _tube(s["p_in"], s["p_out"], s["od"] / 2, s["id"] / 2), "insert",
                               dict(kind="insert", thread="M2", length_mm=round(float(np.linalg.norm(np.subtract(s["p_out"], s["p_in"]))), 2),
                                    outer_dia_mm=3.6, material="brass"))
        added[tn].update(BOM_CONFIG.mass_record(tn, added[tn]["volume_mm3"], "torso-screws", fallback="INSERT_MATERIAL",
                                                basis="native STEP volume (the insert as a tube of its 3.2 hole)"))
        b = next(q for q in common.stage4_board_sites() if q["board"] == s["board"] and abs(q["x"] - s["p_in"][0]) < 1e-6
                 and abs(q["z"] - s["p_in"][2]) < 1e-6)
        sn = f"{tag}_M2x{BOARD_SCREW_L}_{i}"
        added[sn] = _hw_record(MR, sn, _screw((b["x"], b["y_top"], b["z"]), (0.0, -1.0, 0.0), BOARD_SCREW_L), "fastener",
                               dict(kind="screw", standard=BUTTON_M2["standard"], thread="M2", length_mm=BOARD_SCREW_L, threaded_into=tn))
    # hip yaw case screws (both sides)
    for s in (q for q in ch["sites"] if q["kind"] == "clearance" and q["job"].startswith("hip yaw case")):
        side = "R" if s["p_in"][0] > 0 else "L"
        where = "rail" if "horn" in s["job"] else "deck"
        L = YAW_CASE_SCREW_L[where]
        k = sum(1 for n in added if n.startswith(f"lower__{side}_yaw_case_{where}_"))
        sn = f"lower__{side}_yaw_case_{where}_M2x{L}_{k}"
        added[sn] = _hw_record(MR, sn, _screw(s["p_in"], np.subtract(s["p_out"], s["p_in"]), L), "fastener",
                               dict(kind="screw", standard=BUTTON_M2["standard"], thread="M2", length_mm=L,
                                    into=f"lower__{side}_yaw_servo_case_reference"))
    # shoulder pitch clocked screws (ISO 7380-1 M2x12), their ISO 7092 washers and their set tube spacers, both sides, legacy index
    # order (y, z)
    assert abs(SC.CHEEK_X[0] - PITCH_FACE_X) < 1e-9, (SC.CHEEK_X, PITCH_FACE_X)
    for side, sx in (("R", 1.0), ("L", -1.0)):
        for k, (y, z) in enumerate(((-1.25, 360.3), (-1.25, 384.75), (19.25, 360.3), (19.25, 384.75))):
            sn = f"upper__A_{side}_clocked_pitch_M2x{PITCH_SCREW_L}_{k}"
            added[sn] = _hw_record(MR, sn, _screw((sx * PITCH_SEAT_X, y, z), (sx, 0.0, 0.0), PITCH_SCREW_L, PITCH_BUTTON), "fastener",
                                   dict(kind="screw", standard=PITCH_BUTTON["standard"], thread="M2", length_mm=PITCH_SCREW_L,
                                        into=f"upper__{side}_pitch_STS3250_case"))
            wn = f"upper__A_{side}_clocked_pitch_washer_{k}"
            recs[wn] = _hw_record(MR, wn, _tube((sx * PITCH_SEAT_X, y, z), (sx * PITCH_FACE_X, y, z), PITCH_WASHER[0] / 2, PITCH_WASHER[1] / 2),
                                  "fastener", dict(kind="washer", standard="ISO 7092", thread="M2", outer_dia_mm=PITCH_WASHER[0],
                                                   inner_dia_mm=PITCH_WASHER[1], thickness_mm=PITCH_WASHER[2]))
            pn = f"upper__A_{side}_clocked_pitch_spacer_3mm_{k}"
            recs[pn] = dict(_hw_record(MR, pn, _tube((sx * PITCH_SPACER_X[0], y, z), (sx * PITCH_SPACER_X[1], y, z), PITCH_SPACER[0] / 2,
                                                         PITCH_SPACER[1] / 2), "case_mount_spacer",
                                       dict(kind="sleeve", outer_dia_mm=PITCH_SPACER[0], inner_dia_mm=PITCH_SPACER[1], length_mm=_PT["length"])))
    # the main precharge board's 2 mm front spacers (between the board and the screws' front washers): shop steel spacers 4.0 x 2.1 x 2.0 in
    # the places of the unscripted printed ones (held_parts defect old-study-torso-power)
    for nm, (x, z) in (("Main_H1_2mm_front_spacer", TC.PRECHARGE_HOLES[0]), ("Main_H2_2mm_front_spacer", TC.PRECHARGE_HOLES[1])):
        recs[nm] = _hw_record(MR, nm, _tube((x, FRONT_SPACER_Y[0], z), (x, FRONT_SPACER_Y[1], z), 2.0, 1.05), "case_mount_spacer",
                              dict(kind="spacer", outer_dia_mm=4.0, inner_dia_mm=2.1, length_mm=2.0))
    screws = []                                  # the boards' screws are in added (stage4_board_screws: PA2, retired)
    moved = moved_parts(SC.DORSAL_BACK)
    (OUT / "records.json").write_text(json.dumps(dict(records=recs, added=added, screws=screws, interface_joints=joints, moved=moved,
                                                      core_posts=ch["posts"], chassis_refused=ch["refused"]), indent=1) + "\n")
    print("wrote", OUT / "records.json", {k: v["volume_mm3"] for k, v in recs.items()}, f"{len(added)} added", flush=True)


# Bought / made parts this builder moves back with the outer dorsal cells (spine_chassis.DORSAL_BACK, owner 2026-12-13): name -> (mesh, STEP)
# as the body has them (the archived study meshes, motor-refit's insulators, the boards' supplier STEPs). Moved mesh copies are written
# next to the parts; a STEP keeps its file and gets native_step_offset_mm.
_CACHE = "artifacts/cove50-strength/torso-fdm-carrier-20261105/neighbor_meshes_cache"
_CELLS = ("01_Upper_Dorsal_L2", "02_Upper_Dorsal_L1", "04_Upper_Dorsal_R1", "05_Upper_Dorsal_R2")
MOVED = {**{f"Honeycomb_Cell_{c}": (f"{_CACHE}/Honeycomb_Cell_{c}.npz", None) for c in _CELLS},
         **{f"Honeycomb_Fin_{c}": (f"{_CACHE}/Honeycomb_Fin_{c}.npz", None) for c in _CELLS},
         **{f"Honeycomb_Cell_{c}_top_insulator": (f"artifacts/robot/body/motor-refit/parts/Honeycomb_Cell_{c}_top_insulator.npz", None)
            for c in _CELLS},
         "body_IMU_4517": (f"{_CACHE}/body_IMU_4517.npz", "artifacts/cove50-sensor-integration/v17/parts/body_IMU_4517.step"),
         "foot_ADC_6494": ("artifacts/cove50-sensor-integration/v17/parts/foot_ADC_6494.stl",
                           "artifacts/cove50-sensor-integration/v17/parts/foot_ADC_6494.step")}


def moved_parts(dy: float) -> dict:
    """MOVED's parts translated by dy along +y: {name: manifest fields} (mesh copy in OUT/parts, bounds, STEP offset)."""
    import numpy as np
    from checks import bodylib as BL
    out = {}
    for name, (mesh, step) in MOVED.items():
        m = BL.load_mesh(str(ROOT / mesh)).copy()
        m.apply_translation((0.0, dy, 0.0))
        f = OUT / "parts" / f"{name}.npz"
        np.savez_compressed(f, vertices=np.asarray(m.vertices, float), faces=np.asarray(m.faces, np.int64))
        rec = dict(mesh=str(f.relative_to(ROOT)), mesh_sha256=hashlib.sha256(f.read_bytes()).hexdigest(), mesh_units="mm",
                   bounds_mm=[np.round(m.bounds[0], 3).tolist(), np.round(m.bounds[1], 3).tolist()],
                   torso_screws=f"moved {dy:g} mm back (+y) with the outer dorsal cells by robot/body/torso/torso_screws.py (T-j4yf5h)")
        if step:
            rec.update(native_step=step, native_step_offset_mm=[0.0, round(dy, 4), 0.0])
        out[name] = rec
    return out


NECK_ANCHOR = ROOT / "robot/body/neck-head/neck_anchor.json"


def neck_anchor() -> dict:
    return json.loads(NECK_ANCHOR.read_text())


def _y_cyl(x, y0, y1, z, r):
    """A cylinder of radius r along y from y0 to y1 at (x, z)."""
    from build123d import Align, Cylinder, Plane
    return Plane(origin=(float(x), float(min(y0, y1)), float(z)), z_dir=(0.0, 1.0, 0.0)) * Cylinder(
        float(r), float(abs(y1 - y0)), align=(Align.CENTER, Align.CENTER, Align.MIN))


def neck_anchor_inserts(na: dict) -> list:
    """The 2 brass M3 x 4 heat-set inserts as solids: a tube of the insert's hole diameter (ro) with the M3 minor diameter as bore,
    from the pad's rear face (flush) inward."""
    ins = na["insert"]
    minor = json.loads((ROOT / "robot/body/neck-head/head_carrier_posts.json").read_text())["threads"][ins["thread"]]["minor_dia"]
    y1 = float(na["face_y_mm"])
    y0 = y1 - float(ins["length"])
    return [_y_cyl(x, y0, y1, z, float(ins["ro"])).cut(_y_cyl(x, y0 - 0.05, y1 + 0.05, z, minor / 2)) for x, z in na["sites_xz_mm"]]


def swap_parts(parts):
    """The manifest part list with the stage 1 (rail bores), 3 and 4 carriers + sleeves replaced by the rebuilt ones, the stale
    torso_mate hardware dropped and the 8 stage 4 board screws replaced by the generated ones. Without the build output the manifest stays buildable (unedited stage 3, stale parts kept) and says so."""
    if not (OUT / "records.json").exists():
        print(f"WARNING torso screws: {(OUT / 'records.json').relative_to(ROOT)} missing, the UNEDITED stage 3 carrier and the "
              "stale torso_mate parts stay in the manifest; run `.venv/bin/python -B robot/body/torso/torso_screws.py build` "
              "(T-nh6ytf) first")
        return parts
    doc = json.loads((OUT / "records.json").read_text())
    recs, added = doc["records"], doc.get("added", {})
    new = {q["name"]: q for q in doc.get("screws", [])}           # stage 4 board screws replace the legacy ones of the same name
    drop_legacy = bool(new) or any(n.startswith(LEGACY_BOARD_SCREWS) for n in added)
    if not drop_legacy:
        print(f"WARNING torso screws: {(OUT / 'records.json').relative_to(ROOT)} has no generated stage 4 board screws (written "
              "before T-htfaaz); the legacy IMU_M2x6 / ADC_M2x6 rows stay; rerun `.venv/bin/python -B robot/body/torso/torso_screws.py build`")
    res = []
    for p in parts:
        if p["name"].startswith(STALE) or p["name"] in added:     # added: re-applied below (idempotent)
            continue
        if p["name"].startswith(GENERATED) and p["name"] not in added:   # interface hardware of an earlier build (other names)
            continue
        if p["name"] in new:
            res.append(new.pop(p["name"]))
            continue
        if p["name"] in doc.get("moved", {}):                     # moved back with the outer dorsal cells (absolute fields: idempotent)
            q = dict(p); q.update(doc["moved"][p["name"]]); q.pop("placement_offset_mm", None)
            res.append(q)
            continue
        if drop_legacy and p["name"].startswith(LEGACY_BOARD_SCREWS):
            continue
        if p["name"].startswith(LEGACY_PITCH_SCREWS):            # replaced by the generated M2x12 (added)
            continue
        if p["name"] in recs:
            q = dict(p); q.update(recs[p["name"]]); q.pop("native_step_offset_mm", None); q.pop("placement_offset_mm", None)
            q["torso_screws"] = "rebuilt by robot/body/torso/torso_screws.py (T-j4yf5h)"
            res.append(q)
        else:
            res.append(p)
    tmpl = next((p for p in res if p["name"] == STAGE1_SLEEVES), None)
    for n, rec in added.items():                 # threaded stage-1 sleeves and their screws (T-bv7bwe)
        q = {k: v for k, v in (tmpl or {}).items() if k in ("color", "display_group", "display_groups", "parent_assembly",
                                                              "inspection_reference", "overlay_id")}
        q.update(name=n, **rec)
        q["torso_screws"] = "added by robot/body/torso/torso_screws.py (T-j4yf5h: stage joints, hip yaw case screws)"
        res.append(q)
    return res + list(new.values())


def apply(variant: Path = VARIANT, out: Path | None = None):
    """Patch a roll-flip variant manifest in place (or into `out`)."""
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
