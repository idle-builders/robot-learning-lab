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
  stage 4 board screws the 4 ADC PA2 screws into printed pilots of the rear carrier (screw_plan.py); the IMU's 4 M2 x 6 into
                       threaded sleeves in it (build)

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
import bom_config as BOM_CONFIG  # noqa: E402
CFG = BOM_CONFIG.section("torso-screws")   # configured values: robot/body/torso/torso_screws.bom.yaml config:

OUT = ROOT / "artifacts/robot/body/torso/torso-screws"
VARIANT = ROOT / "artifacts/robot/body/ape-proportions/shell-pass/assembly-parts-roll-flip.json"
STAGE3 = "stage3_front_power_electronics_carrier"
PART, SLEEVES = f"combined__{STAGE3}", f"combined__{STAGE3}_steel_sleeves"
STAGE4 = "stage4_rear_imu_adc_carrier"
PART4, SLEEVES4 = f"combined__{STAGE4}", f"combined__{STAGE4}_steel_sleeves"
LEGACY_BOARD_SCREWS = ("IMU_M2x6_", "ADC_M2x6_")
STALE = ("torso_mate_",)      # torso_mate_<n>_M3x16_socket_screw / _rear_M3_washer / _front_M3_washer / _M3_hex_nut
GENERATED = ("stage1_iface_threaded_sleeve_", "stage1_iface_insert_", "stage4_imu_threaded_sleeve_", "torso_iface_", "lower__R_yaw_case_", "lower__L_yaw_case_", "upper__A_R_clocked_pitch_PA2x",
             "upper__A_L_clocked_pitch_PA2x")   # this builder's hardware


STAGE1 = "stage1_center_torso_spine_chassis"
STAGE1_SLEEVES = f"combined__{STAGE1}_steel_sleeves"
PART1 = f"combined__{STAGE1}"
# ISO 7380-1 button head M2 (dk 3.5, k 1.04): low enough for the front carrier's joints under the power supervisor
BUTTON_M2 = dict(thread="M2", major=2.0, head_d=3.5, head_h=1.04, standard="ISO 7380-1")
# ISO 7380-1 M3 (dk 5.7, k 1.65, checks/data/hardware.json): the stage joints into the chassis' brass M3 x 4 heat-set inserts (owner 2026-12-14)
BUTTON_M3 = dict(thread="M3", major=3.0, head_d=5.7, head_h=1.65, standard="ISO 7380-1")
JOINT_SCREW_L = {"stage2": 8, "stage3": 8, "stage4": 8}        # the 3.5 clamp (torso_carriers.JOINT_CLAMP) + the 4.0 insert + 0.5 into its tip bore
YAW_CASE_SCREW_L = {"rail": 10, "deck": 8}
IMU_SCREW_L = 6                # board 1.57 + the 3.0 threaded sleeve + 0.93: the tip 0.35 short of the cell's fin behind the plate
# shoulder pitch clocked screws: the PA2x10 (assembly generator, pinned) engaged 1.8 of the STS3250 case's 3.0 reference; PA2x12 from the
# same seat (head on the washer at |x| 39.9) ends 4.28 into the 4.8 hole. Their 3 mm spacers (cheek face 44.4 .. 47.4, the case 47.62)
# become the shop size 4.0 x 2.1 x 3.0 (M-stwfam; were 4.2 / 2.4)
PITCH_PAN = dict(thread="M2", major=2.0, head_d=3.7, head_h=1.5, standard="ISO 7045")
PITCH_SEAT_X, PITCH_SPACER_X, PITCH_SCREW_L = 39.9, (44.4, 47.4), 12
PITCH_SPACER = (4.0, 2.1)
FRONT_SPACER_Y = (-37.123, -35.123)      # the old spacers' faces (board front .. front washer)
LEGACY_PITCH_SCREWS = ("upper__A_R_clocked_pitch_PA2x10_", "upper__A_L_clocked_pitch_PA2x10_")                    # rail 6.0 + 4.0 (ST3215 reference engagement); deck 5.5 + 2.5 (hole 2.8)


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
    common.STAGE4_BOSS_REAR_Y = SC.BACK_Y                      # the rear carrier's pilots run its full 4.0 (board screw plans)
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
    # IMU board: threaded M2 sleeves in the rear carrier, M2 x 6 button screws from the board (torso_carriers.IMU_BOARD); the legacy names
    for i, s in enumerate(imu_sites):
        tn = f"stage4_imu_threaded_sleeve_{i}_M2"
        added[tn] = _hw_record(MR, tn, _tube(s["p_in"], s["p_out"], s["od"] / 2, s["id"] / 2), "threaded_sleeve",
                               dict(kind="threaded_sleeve", thread="M2", outer_dia_mm=s["od"], length_mm=round(float(np.linalg.norm(
                                   np.subtract(s["p_out"], s["p_in"]))), 2), material="304 stainless steel"))
        b = next(q for q in common.stage4_board_sites() if q["board"] == TC.IMU_BOARD and abs(q["x"] - s["p_in"][0]) < 1e-6
                 and abs(q["z"] - s["p_in"][2]) < 1e-6)
        sn = f"IMU_M2x{IMU_SCREW_L}_{i}"
        added[sn] = _hw_record(MR, sn, _screw((b["x"], b["y_top"], b["z"]), (0.0, -1.0, 0.0), IMU_SCREW_L), "fastener",
                               dict(kind="screw", standard=BUTTON_M2["standard"], thread="M2", length_mm=IMU_SCREW_L, threaded_into=tn))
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
    # shoulder pitch clocked screws (PA2x12) and their spacers (shop size), both sides, legacy index order (y, z)
    for side, sx in (("R", 1.0), ("L", -1.0)):
        for k, (y, z) in enumerate(((-1.25, 360.3), (-1.25, 384.75), (19.25, 360.3), (19.25, 384.75))):
            sn = f"upper__A_{side}_clocked_pitch_PA2x{PITCH_SCREW_L}_{k}"
            added[sn] = _hw_record(MR, sn, _screw((sx * PITCH_SEAT_X, y, z), (sx, 0.0, 0.0), PITCH_SCREW_L, PITCH_PAN), "fastener",
                                   dict(kind="screw", standard="ISO 7045", thread="M2", family="PA", length_mm=PITCH_SCREW_L,
                                        into=f"upper__{side}_pitch_STS3250_case"))
            pn = f"upper__A_{side}_clocked_pitch_spacer_3mm_{k}"
            recs[pn] = dict(_hw_record(MR, pn, _tube((sx * PITCH_SPACER_X[0], y, z), (sx * PITCH_SPACER_X[1], y, z), PITCH_SPACER[0] / 2,
                                                         PITCH_SPACER[1] / 2), "case_mount_spacer",
                                       dict(kind="spacer", outer_dia_mm=PITCH_SPACER[0], inner_dia_mm=PITCH_SPACER[1], length_mm=3.0)))
    # the main precharge board's 2 mm front spacers (between the board and the screws' front washers): shop steel spacers 4.0 x 2.1 x 2.0 in
    # the places of the unscripted printed ones (held_parts defect old-study-torso-power)
    for nm, (x, z) in (("Main_H1_2mm_front_spacer", TC.PRECHARGE_HOLES[0]), ("Main_H2_2mm_front_spacer", TC.PRECHARGE_HOLES[1])):
        recs[nm] = _hw_record(MR, nm, _tube((x, FRONT_SPACER_Y[0], z), (x, FRONT_SPACER_Y[1], z), 2.0, 1.05), "case_mount_spacer",
                              dict(kind="spacer", outer_dia_mm=4.0, inner_dia_mm=2.1, length_mm=2.0))
    screws = stage4_board_screws(recs)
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


def stage4_board_screws(recs: dict) -> list[dict]:
    """The 4 ADC board screws as manifest entries (screw_plan.py plans, envelope meshes written next to the parts): M2 PA2
    thread-forming screws from the board's outer side into printed pilots of the carrier (the IMU's: build, threaded sleeves)."""
    import numpy as np
    import trimesh
    import common
    import screw_plan as SP
    rho = SP.standards()["density_g_cm3"]
    carrier = np.load(ROOT / recs[PART4]["mesh"])
    meshes = {PART4: trimesh.Trimesh(carrier["vertices"], carrier["faces"], process=False)}
    sites = common.stage4_board_sites()
    y1 = common.STAGE4_FRONT_Y
    holes = []
    for part in common.STAGE4_BOARDS:                              # PCB slab: back face to the far end of the mount hole
        hs = [h for h in sites if h["board"] == part]
        (xa, xb), (za, zb), top = hs[0]["board_x"], hs[0]["board_z"], max(h["y_top"] for h in hs)
        meshes[part] = trimesh.creation.box(extents=[xb - xa, top - hs[0]["y_seat"], zb - za],
                                            transform=trimesh.transformations.translation_matrix([(xa + xb) / 2, (top + hs[0]["y_seat"]) / 2, (za + zb) / 2]))
        for i, h in enumerate(hs):
            holes.append(dict(hole_id=f"{part}:pcb.{i}", opening=[h["x"], h["y_seat"], h["z"]], axis_out=[0.0, 1.0, 0.0], thread="M2",
                              terminal_material="plastic", depth_mm=y1 - common.STAGE4_BOSS_REAR_Y, reference_engagement_mm=2.0 * 2.0))
    iface = dict(holes=holes)
    out = []
    for conn in ("torso_stage4_adc_board",):                  # the IMU's are threaded (build: torso_carriers.IMU_BOARD)
        for pl in SP.plan_connector(None, iface, conn, "", mesh=lambda n: meshes[n]):
            pl.update(thread_label="PA2", family="PA")            # the standards table has no PA2 head series, the M2 series is used
            pl["bom_group"] = f"{pl['group']}_PA2x{pl['length_mm']:g}"
            m = SP.screw_mesh(pl)
            f = OUT / "parts" / f"{pl['name']}.npz"
            np.savez_compressed(f, vertices=np.asarray(m.vertices, np.float32), faces=np.asarray(m.faces, np.int32))
            lbl = f"PA2x{pl['length_mm']:g}"
            out.append(dict(
                name=pl["name"], physical_part_id=pl["name"], bom_group=pl["bom_group"], owning_link=pl["owning_link"], role="fastener_proxy",
                mesh=str(f.relative_to(ROOT)), mesh_sha256=hashlib.sha256(f.read_bytes()).hexdigest(), mesh_units="mm",
                bounds_mm=[np.round(m.bounds[0], 3).tolist(), np.round(m.bounds[1], 3).tolist()],
                volume_mm3=round(float(m.volume), 3), mass_kg=round(float(m.volume) * rho * 1e-6, 9),
                material=f"{pl['head_standard']} {lbl} into {pl['hole_id']} (printed pilot, dia {common.PA2_PILOT_DIA}); head dia "
                         f"{pl['head_dia_mm']} x {pl['head_height_mm']}, shank dia 2, {pl['point_mm']} mm point (envelope)",
                color=[195, 204, 214, 255], display_group="mechanism", display_groups=["mechanism"],
                overlay_id="actuators_and_hardware", parent_assembly="complete_fdm_ape_body_assembly", inspection_reference=False,
                mass_basis="mesh volume x 7.85 g/cm3", torso_screws="generated by robot/body/torso/torso_screws.py (T-htfaaz)",
                screw_plan={k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v) for k, v in pl.items()
                            if k in ("hole_id", "thread_label", "head_standard", "length_mm", "stack_mm", "head_gap_mm", "engagement_mm",
                                     "reference_engagement_mm", "hole_depth_mm", "tip_margin_mm", "shortfall_mm", "overrun_mm",
                                     "stack_change_to_fit_mm")}))
            print(f"{pl['name']}: {lbl} into {pl['hole_id']}: stack {pl['stack_mm']}, engagement {pl['engagement_mm']} of "
                  f"{pl['reference_engagement_mm']}, tip margin {pl['tip_margin_mm']}", flush=True)
    return out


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
    drop_legacy = bool(new)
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
        if p["name"].startswith(LEGACY_PITCH_SCREWS):            # replaced by the generated PA2x12 (added)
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
