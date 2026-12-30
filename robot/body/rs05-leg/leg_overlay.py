"""Main's body layout (robot/body/skeleton/body-layout.json) with the RS05 leg in it: read by components/body_manifest.py each time the
body is put together, so main's layout file stays main's. Out: every part of main's leg links but the servos that stay. Moved: the hip-roll
servo and the leg's joint origins (leg_layout.py). In: a row per part of the rs05_leg components."""
from __future__ import annotations

import copy
import re

import leg_connectors as C
import leg_foot
import leg_layout as L

LINKS = {"hip_yaw": "yaw_link", "pitch_roll": "pitch_link", "thigh": "roll_link", "shin": "shin", "ankle": "ankle_pitch"}
DRUM_LINKS = {"hip_pitch": ("yaw_link", "pitch_link"), "knee": ("roll_link", "shin"), "ankle_pitch": ("shin", "ankle_pitch")}
KEPT = re.compile(r"^[RL]_(yaw_upper_horn_reference|yaw_passive_idler_reference|roll_STS3250_\w+|foot_roll_ST3215_\w+)$")
COLORS = {"hip_yaw": [46, 178, 136, 255], "pitch_roll": [240, 190, 50, 255], "thigh": [64, 156, 212, 255], "shin": [42, 138, 184, 255], "ankle": [28, 164, 142, 255]}
BASE = dict(display_group="mechanism", display_groups=["mechanism"], parent_assembly="complete_fdm_ape_body_assembly", inspection_reference=False)
STEEL, PRINT = 7.85, 1.06            # g/cm3: 304 steel; Bambu PAHT-CF (checks/data/materials.json)


def row(name, link, role, color, density=None, **kw):
    """density: g/cm3, scaled to the built volume by body_manifest (a unit volume here)."""
    r = dict(name=name, physical_part_id=name, bom_group=name, owning_link=link, role=role, color=color, component=True, **BASE)
    if density:
        r.update(volume_mm3=1000.0, mass_kg=density * 1e-3, mass_basis=f"native STEP volume x {density:g} g/cm3")
    r.update(kw)
    return r


def terminal_part(side, stage, terminal):
    """The manifest part a screw's terminal belongs to."""
    if "RS05" in terminal:
        joint, _, member = terminal.split(" ")
        return f"{side}_{joint}_RS05_{member}"
    return f"{side}_" + {"yaw servo horn": "yaw_upper_horn_reference", "roll servo case": "roll_STS3250_case", "roll servo horn": "roll_STS3250_horn",
                         "roll servo idler": "roll_STS3250_idler"}[terminal] if stage != "ankle" else f"{side}_foot_roll_ST3215_{terminal.split()[-1]}"


def rows():
    out = []
    for s in "RL":
        for j, (case, output) in DRUM_LINKS.items():
            mat = "RobStride RS05 maker STEP, split into case and output flange (robot/actuators/interfaces/standard_parts.py)"
            out.append(row(f"{s}_{j}_RS05_case", f"{s}_{case}", "motor", [38, 42, 48, 255], material=mat, motor="RobStride RS05", mass_kg=0.176,
                           mass_basis="Maker 191 g per actuator, split case 176 g / output flange 15 g (estimate)"))
            out.append(row(f"{s}_{j}_RS05_output", f"{s}_{output}", "output", [150, 156, 166, 255], material=mat, mass_kg=0.015,
                           mass_basis="Maker 191 g per actuator, split case 176 g / output flange 15 g (estimate)"))
        for stage, link in LINKS.items():
            r, own, n = C.PARTS[stage]("draft"), f"{s}_{link}", f"{s}_rs05_{stage}"
            out.append(row(n, own, "printed_structural_connector", COLORS[stage], PRINT, material="Bambu PAHT-CF"))
            out.append(row(f"{n}_steel_sleeves", own, "compression_limit_sleeves", [215, 222, 230, 255], STEEL, material="304 stainless compression tubes"))
            k = 0
            for q in r["screws"]:
                t, sx = q["thread"], 1.0 if s == "R" else -1.0
                eng = min(q["engagement"], q["hole_depth"])
                part = terminal_part(s, stage, q["terminal"])
                out.append(row(f"{s}_rs05_{q['name']}_{t}x{q['length']:g}", own, "fastener_proxy", [195, 204, 214, 255], STEEL,
                               bom_group=f"{s}_rs05_{re.sub(r'_[0-9]+$', '', q['name'])}_{t}x{q['length']:g}",
                               overlay_id="actuators_and_hardware", material=f"ISO 7380-1 {t}x{q['length']:g} into {part}",
                               screw_plan=dict(thread_label=t, head_standard="ISO 7380-1", stack_mm=round(q["seat"], 3), hole_depth_mm=q["hole_depth"],
                                               reference_engagement_mm=q["hole_depth"] if q["hole_depth"] < 3.6 else 1.5 * int(t[1:]), hole_id=part, head_gap_mm=0.0,
                                               length_mm=q["length"], engagement_mm=round(eng, 3), tip_margin_mm=round(q["hole_depth"] - q["engagement"], 3),
                                               opening_mm=[sx * q["opening"][0], *q["opening"][1:]])))
                for _ in range(q["washers"]):
                    out.append(row(f"{n}_washer_{k}", own, "standard_nominal", [215, 222, 230, 255], STEEL, bom_group=f"{n}_washer", hardware_kind="washer",
                                   material="M3 washer ISO 7092 (3.2 / 6 x 0.5)"))
                    k += 1
    return out


def shell_rows():
    """The shells, their tubes and screws; the inserts they screw into (in the connectors, and in the shin front half's tab)."""
    out = []
    ins = dict(role="compression_limit_sleeves", color=[200, 160, 64, 255], density=8.47, material="Brass knurled heat-set insert M2 x 3 mm (Brass CuZn39Pb3 (CW614N))")
    for s in "RL":
        for stage, link in LINKS.items():
            out += [row(f"{s}_rs05_{stage}_insert_{i}", f"{s}_{link}", bom_group=f"{s}_rs05_{stage}_insert", **ins) for i in range(len(L.shell_sites(stage)))]
        out.append(row(f"{s}_shin_front_hard_cover_insert", f"{s}_shin", **ins))
        for n, q in L.SHELLS.items():
            own = f"{s}_{q['link']}"
            out.append(row(f"{s}_{n}", own, "body_shell", [231, 222, 201, 255], 1.05, material="Bambu ABS hard-shell cover (process.material of the part's print setting)",
                           display_group="ape_body_shell", display_groups=["ape_body_shell"], display_opacity=1.0))
            out.append(row(f"{s}_{n}_steel_sleeves", own, "compression_limit_sleeves", [215, 222, 230, 255], STEEL, material="304 steel sleeves 3.5 x 2.1 (M2) in the shell's bosses"))
            for i, t in enumerate(L.shell_screws(n)):
                part = f"{s}_shin_front_hard_cover_insert" if t != L.SHELL_TUBE else f"{s}_rs05_{q['stage']}_insert"
                out.append(row(f"{s}_{n}_{i}_M2x{L.SHELL_SCREW:g}", own, "fastener_proxy", [195, 204, 214, 255], STEEL, bom_group=f"{s}_{n}_M2x{L.SHELL_SCREW:g}",
                               overlay_id="actuators_and_hardware", material=f"ISO 7380-1 M2x{L.SHELL_SCREW:g} on a {t:g} mm tube into the brass M2 x 3 insert {part}"))
    return out


def turned_screw(part):
    """A foot-roll case screw where the turned servo has it (leg_foot.case_screws makes its mesh)."""
    part, s = copy.deepcopy(part), part["name"][0]
    part["component"] = True
    on = part["on_tube"]
    on["opening_mm"], on["axis"] = leg_foot.turned(on["opening_mm"], s), leg_foot.turned(on["axis"], s, vector=True)
    for k in ("mesh", "mesh_sha256", "bounds_mm"):
        part.pop(k, None)
    return part


def moved_roll(part):
    """The hip-roll servo is shifted in z by rs05_leg.motors (baked into its STEP and mesh, so no placement_offset_mm stays)."""
    part = copy.deepcopy(part)
    part["component"] = True
    for k in ("placement_offset_mm", "native_step_offset_mm", "volume_mm3"):
        part.pop(k, None)
    return part


def apply(layout):
    out = dict(layout)
    legs = {f"{s}_{k}" for s in "RL" for k in ("yaw_link", "pitch_link", "roll_link", "shin", "ankle_pitch")}
    parts = [p for p in layout["parts"] if p["owning_link"] not in legs or KEPT.match(p["name"])]
    parts = [moved_roll(p) if "_roll_STS3250_" in p["name"] and p["name"][2:].startswith("roll_") else p for p in parts]
    parts = [turned_screw(p) if p["name"][2:] in leg_foot.CASE_SCREWS else p for p in parts]
    out["parts"] = parts + rows() + shell_rows()
    out["joints"] = []
    for j in layout["joints"]:
        j = dict(j)
        if j["name"][2:] in L.JOINTS and j["name"][0] in "RL":
            x, y, z = L.JOINTS[j["name"][2:]]
            j["origin_world_mm"] = [x if j["name"][0] == "R" else -x, y, z]
            j["reason"] = "RS05 leg (robot/body/rs05-leg/leg_layout.py)"
            j.pop("previous_origin_world_mm", None)
        out["joints"].append(j)
    return out
