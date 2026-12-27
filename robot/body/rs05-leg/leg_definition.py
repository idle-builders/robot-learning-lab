"""Writes the RS05 leg's body definition (rs05_leg.bom.yaml, schema robot/body/bom/schema.json) for both sides from the connectors' own
screw rows: parts, tubes by count, print settings, strength setups, build order. Edit here, then

    .venv/bin/python -B robot/body/rs05-leg/leg_definition.py"""
from __future__ import annotations

import re
from collections import Counter, OrderedDict
from pathlib import Path

import numpy as np

import leg_connectors as C
import leg_layout as L

HERE = Path(__file__).resolve().parent
OUT = HERE / "rs05_leg.bom.yaml"
SECTION = {"hip_yaw": "Hip", "pitch_roll": "Hip", "thigh": "Knee", "shin": "Knee", "ankle": "Ankle / foot"}
SHAPE = {"hip_yaw": "hub on the yaw horn, saddle over the hip drum, medial disc on its back face", "pitch_roll": "Y: lateral plate on the hip drum's output, arms to the roll servo's horn and idler",
         "thigh": "U round the roll servo's case, medial plate on the knee drum's back face", "shin": "I: lateral plate, knee output to the ankle drum's back face",
         "ankle": "Y: medial plate on the ankle drum's output, arms to the foot-roll servo's horn and idler"}
# print direction on the right side (x mirrors), and why
UP = {"hip_yaw": ("+y", "its flat front side on the bed; the saddle bends in the layers"), "pitch_roll": ("-x", "the plate's outer face on the bed, the arms stand up"),
      "thigh": ("+x", "the plate's inner-leg face on the bed, the cheeks stand up"), "shin": ("-x", "the plate's outer face on the bed"),
      "ankle": ("+x", "the plate's inner-leg face on the bed, the arms stand up")}
SHOP = {"M2": "eBay.de (listing 356750362408)", "M3": "eBay.de (listing 358802411763)", "M4": "eBay.de (listing 358802415154)"}

# strength: held at the upper joint's screws, loaded at the lower's (a Y's idler is a bearing). The ground pushes at the sole's middle; a
# case is that force carried to the loaded joint, (Fx, Fy, Fz) N on the right foot. 5.5 kg robot (the first RS05 body weighed 5.57 with four
# more drums). `recovery`: 1.5 g on one straight leg with as much push fore-aft and sideways as the hip's motors hold (5.5 N m pitch, 4.9 roll)
SOLE = np.array([54.5, -12.0, 0.0])
GROUND = {"stance_5p5kg_1g": ((0.0, -6.0, 54.0), False), "recovery_5p5kg_1p5g": ((16.0, -20.0, 80.9), False), "landing_160N": ((0.0, 0.0, 160.0), True), "side_40N": ((40.0, 0.0, 54.0), True)}
STALL = {"hip_pitch": 5500.0, "knee": 5500.0, "ankle_pitch": 5500.0, "hip_roll": 4900.0, "ankle_roll": 2940.0}
FEM = {  # part: (supports {name: (group, bearing joint)}, load group, joint the load acts at, sign of the ground force, stall joints)
    "hip_yaw": ({"yaw_horn": ("yaw_horn", None)}, "case", "hip_pitch", 1, ["hip_pitch"]),
    "pitch_roll": ({"roll_horn": ("roll_horn", None), "roll_idler": ("roll_idler", "hip_roll")}, "output", "hip_pitch", -1, ["hip_pitch", "hip_roll"]),
    "thigh": ({"case_front": ("roll_case_front", None), "case_back": ("roll_case_back", None)}, "case", "knee", 1, ["knee"]),
    "shin": ({"knee_output": ("output", None)}, "case", "ankle_pitch", 1, ["knee"]),
    "ankle": ({"roll_horn": ("roll_horn", None), "roll_idler": ("roll_idler", "ankle_roll")}, "output", "ankle_pitch", -1, ["ankle_pitch", "ankle_roll"]),
}


# the shells: print direction on the right side and why, the sphere whose cap on the skin takes a fall (centre 30 mm outside)
SHELL_UP = {"hip_cheek_shell": ([0.97, -0.25, 0.0], "screened over 30 directions: the only one without a feature under a line; stands on 23 mm2 of its inner wall with its balance 2.6 mm outside, on the support it needs inside anyway"), "thigh_shell_front": ("-y", "the split rim on the bed, the skin free of support"),
            "thigh_shell_back": ("+y", "the split rim on the bed, the skin free of support"), "shin_front_hard_cover": ("+z", "standing on its level lower edge, as main's"),
            "shin_back_hard_cover": ("+y", "the split rim on the bed, the skin free of support")}
SHELL_FALL = {"thigh_shell_front": ((53.0, -61.0, 140.0), (0.0, 1.0, 0.0)), "shin_front_hard_cover": ((53.0, -60.0, 115.0), (0.0, 1.0, 0.0)),
              "thigh_shell_back": ((47.0, 68.0, 165.0), (0.0, -1.0, 0.0)), "shin_back_hard_cover": ((53.0, 66.0, 78.0), (0.0, -1.0, 0.0)),
              "hip_cheek_shell": ((109.0, 5.0, 250.0), (-1.0, 0.0, 0.0))}
WEIGHT = 54.0                                                   # N, 5.5 kg


def side(v, s):
    return [round(float(x) * (1 if s == "R" else m), 2) + 0.0 for x, m in zip(v, (-1, 1, 1, 1, -1, -1))]


def names(s, stage, rows, group):
    return [f"{s}_rs05_{q['name']}_{q['thread']}x{q['length']:g}" for q in rows if re.sub(r"_\d+$", "", q["name"]) == f"{stage}_{group}"]


def fem(s, stage, rows):
    sup, load, at, sign, stalls = FEM[stage]
    n = f"{s}_rs05_{stage}"
    holes = lambda g: dict(of=f"{n}_steel_sleeves", screws=names(s, stage, rows, g), gap_mm=1.0)  # noqa: E731
    o = np.array(L.JOINTS[at])
    cases = OrderedDict()
    for c, (F, stress) in GROUND.items():
        F = np.array(F)
        w = np.r_[F, np.cross(SOLE - o, F)] * sign
        cases[c] = dict(wrench_N_Nmm=side(w, s), **({"stress_test": True} if stress else {}))
    for j in stalls:
        cases[f"{j}_stall"] = dict(stall=dict(joint=f"{s}_{j}", torque_Nmm=STALL[j]))
    return dict(_doc=f"Held at {', '.join(sup)}, loaded at the {at} screws; ground force at the sole's middle carried there (leg_definition.py). Landing (3 g on one leg) and a 40 N side "
                     "push (twice what the hip roll servo holds) are stress tests.", mesh_h_mm=1.2, origin_mm=dict(joint=f"{s}_{at}", offset_mm=[0.0, 0.0, 0.0]), materials=["Bambu PAHT-CF"],
                supports={k: dict(holes=holes(g), **({"free_rotation_about_joint": f"{s}_{j}"} if j else {})) for k, (g, j) in sup.items()},
                load=dict(holes=holes(load), rigid=True), load_cases=cases)


def flip(up, s):
    if not isinstance(up, str):
        return [round(up[0] * (1 if s == "R" else -1), 3), *up[1:]]
    return up if s == "R" or up[1] != "x" else {"+": "-", "-": "+"}[up[0]] + up[1]


INSERT = dict(line="insert:M2x3-brass-heat-set", name="Brass knurled heat-set insert M2 x 3 mm", quantity=1, make_buy="buy",
              spec=dict(kind="insert", thread="M2", length_mm=3, outer_dia_mm=3.6, standard="brass knurled heat-set insert for plastics"), supplier="unknown", part_number="unknown")


def tube_line(th, t, k):
    ro, ri = C.TUBE[th]
    return OrderedDict(line=f"sleeve:{2 * ro:g}x{2 * ri:g}x{t:g}", name=f"304 steel sleeve {2 * ro:g} x {2 * ri:g} x {t:g} mm ({th})", quantity=k, make_buy="buy",
                       spec=dict(kind="sleeve", outer_dia_mm=2 * ro, inner_dia_mm=round(2 * ri, 2), length_mm=int(t) if t == int(t) else t,
                                 standard="304 stainless compression sleeve (shop size, robot/body/checks/data/shop_sleeves.json)"),
                       supplier=SHOP[th], part_number="unknown")


def tube_set(part, cont, section):
    return OrderedDict(match=f"{part}_steel_sleeves", kind="hardware", line="steel-sleeve-sets", name="Steel sleeve sets (CAD parts; the sleeves are bought by size, see contains)",
                       make_buy="context", quantity=1, joined_to=[dict(part=part, how="pressed")], contains=cont, section=section)


def insert_part(match, part, section):
    return OrderedDict(match=match, kind="hardware", line="steel-sleeve-sets", name="Steel sleeve sets (CAD parts; the sleeves are bought by size, see contains)", make_buy="context",
                       quantity=1, joined_to=[dict(part=part, how="pressed")], contains=[dict(INSERT)], notes="Melted in flush with the face (hole 3.2 x 3.3, tip bore 2.4 on), on the bench.", section=section)


def shell_parts(s):
    out = []
    for n, q in L.SHELLS.items():
        name, (up, why), sec, tubes = f"{s}_{n}", SHELL_UP[n], SECTION[q["stage"]], L.shell_screws(n)
        (c, d), x = SHELL_FALL[n], 1.0 if s == "R" else -1.0
        r = L.RIB                                                     # what the thigh's front rests on in a fall (curved to the knee drum + gap)
        stops = dict(ribs=dict(stop_gap_mm=r["gap"], contact=[f"{s}_knee_RS05_case"], gap_mm=round(r["gap"] + 0.2, 2))) if n == "thigh_shell_front" else {}
        if n == "hip_cheek_shell":
            r = L.CAP_RIB
            x0, y0 = L.YAW["axis"][0] + r["neck_r"] + r["gap"], L.YAW["axis"][1]
            stops = dict(ribs=dict(stop_gap_mm=r["gap"], box=dict(x=sorted([(x0 - 0.12) * x, (x0 + 0.12) * x]), y=[y0 - r["tip"] / 2, y0 + r["tip"] / 2], z=[r["z"][0] - 0.1, r["z"][1] + 0.1])))
        bosses = [(p, 5.0) for f in q["faces"] for p, _ in L.shell_sites(q["stage"], f)] + ([((rx, r["y"], r["z"][1] - 1.2), 3.0) for rx in r["x"]] if n == "thigh_shell_front" else [])
        push = lambda f: side(np.r_[np.array(d) * f, 0.0, 0.0, 0.0], s)  # noqa: E731
        out.append(OrderedDict(match=name, kind="printed", line=f"print:{name}", name=name, make_buy="make", quantity=1,
                               process=dict(printer="Bambu X2D", material="Bambu ABS", material_source="the body shell material (robot/body/leg/thigh_shell.bom.yaml R_thigh_shell_front)",
                                            up=flip(up, s), up_source=why),
                               fem=dict(_doc="Cover, held at its tubes; the robot's weight on a 20 mm patch of its skin, and a fall at 5 times that, as main's (a stress test on the shin, where main sets none).", mesh_h_mm=1.0 if n == "hip_cheek_shell" else 0.6,
                                        origin_mm="load_centroid", supports=dict(posts=dict(holes=dict(of=f"{name}_steel_sleeves", screws=[f"{name}_{i}_M2x{L.SHELL_SCREW:g}" for i in range(len(tubes))], gap_mm=1.0)),
                                                                                       **stops),
                                        load=dict(box={}, within=dict(centre_mm=[c[0] * x, c[1], c[2]], radius_mm=31.5)),
                                        load_cases=dict(lean_body_weight=dict(wrench_N_Nmm=push(WEIGHT)), fall_5x_body_weight=dict(wrench_N_Nmm=push(5 * WEIGHT), **({"stress_test": True} if q["link"] == "shin" else {})))),
                               **({"overhang": dict(accepted_bridges=[dict(centre_mm=[round(p[0] * x, 2), p[1], float(p[2])], radius_mm=rad, max_span_mm=16.0, floats=True,
                                                                           why="a boss or rib end over the inside of the shell, printed on support, as main's") for p, rad in bosses])} if up in ("-y", "+y") else {}),
                               notes="robot/body/rs05-leg/leg_shells.py", section=sec))
        out.append(tube_set(name, [tube_line("M2", t, k) for t, k in sorted(Counter(tubes).items())], sec))
        out.append(OrderedDict(match=f"{name}_*_M2x{L.SHELL_SCREW:g}", kind="hardware", line=f"hw:M2-x-{L.SHELL_SCREW:g}-ISO-7380-1", name=f"M2 x {L.SHELL_SCREW:g} ISO 7380-1", make_buy="buy",
                               quantity=len(tubes), spec=dict(kind="screw", thread="M2", family="M", standard="ISO 7380-1", length_mm=int(L.SHELL_SCREW)), supplier="unknown",
                               part_number=f"M2 x {L.SHELL_SCREW:g} ISO 7380-1", section=sec))
    out += [insert_part(f"{s}_rs05_{st}_insert_{i}", f"{s}_rs05_{st}", SECTION[st]) for st in L.SHELL_SITES for i in range(len(L.shell_sites(st)))]
    return out + [insert_part(f"{s}_shin_front_hard_cover_insert", f"{s}_shin_front_hard_cover", SECTION["shin"])]


def foot_plate(s):
    """main's foot plate entry with the strength setup for this leg: its load about the turned servo's axis, 5.5 kg."""
    import copy
    import yaml
    p = copy.deepcopy(next(p for p in yaml.safe_load((L.ROOT / "robot/body/leg/foot_screws.bom.yaml").read_text())["parts"] if p["match"] == f"{s}_foot_monocoque_combined"))
    f, o = p["fem"], np.array(L.JOINTS["ankle_roll"])
    at = np.array([o[0], o[1], 0.0])
    f.pop("convergence", None)
    f["_doc"] = "Held at the foot servo's case screws, the ground force at the sole's middle (leg_definition.py)."
    f["origin_mm"] = dict(joint=f"{s}_ankle_roll", offset_mm=[0.0, 0.0, -float(o[2])])
    f["load_cases"] = {c: dict(wrench_N_Nmm=side(np.r_[F, np.cross(SOLE - at, F)], s), **({"stress_test": True} if st else {})) for c, (F, st) in GROUND.items()}
    return p


def parts():
    out = []
    for s in "RL":
        out += [*shell_parts(s), foot_plate(s)]
        for stage, f in C.PARTS.items():
            rows, n = f("draft")["screws"], f"{s}_rs05_{stage}"
            up, why = UP[stage]
            printed = OrderedDict(match=n, kind="printed", line=f"print:{n}", name=n, make_buy="make", quantity=1,
                                  process=dict(printer="Bambu X2D", material="Bambu PAHT-CF", layer_normal_axes=[up[1]], up=flip(up, s), up_source=f"designed so: {why}",
                                               material_alternatives=["Bambu PETG-CF"]),
                                  edges=dict(press_land_margin_mm=0.5, first_layers_mm=1.05), fem=fem(s, stage, rows),
                                  notes=f"{SHAPE[stage]} (robot/body/rs05-leg/leg_connectors.py)", section=SECTION[stage])
            out.append(printed)
            tubes = Counter((q["thread"], t) for q in rows for t in q["tubes"])
            out.append(tube_set(n, [tube_line(th, t, k) for (th, t), k in sorted(tubes.items())], SECTION[stage]))
            for g in dict.fromkeys(re.sub(r"_\d+$", "", q["name"]) for q in rows):
                q = next(q for q in rows if q["name"].startswith(g + "_"))
                k = sum(re.sub(r"_\d+$", "", r["name"]) == g for r in rows)
                out.append(OrderedDict(match=f"{s}_rs05_{g}_*_{q['thread']}x{q['length']:g}", kind="hardware", line=f"hw:{q['thread']}-x-{q['length']:g}-ISO-7380-1",
                                       name=f"{q['thread']} x {q['length']:g} ISO 7380-1", make_buy="buy", quantity=k,
                                       spec=dict(kind="screw", thread=q["thread"], family="M", standard="ISO 7380-1", length_mm=int(q["length"])), supplier="unknown",
                                       part_number=f"{q['thread']} x {q['length']:g} ISO 7380-1", section=SECTION[stage]))
            if any(q["washers"] for q in rows):
                out.append(OrderedDict(match=f"{n}_washer_*", kind="hardware", line="hw:M3-washer-ISO-7092", name="M3 washer ISO 7092 (3.2 / 6 x 0.5)", make_buy="buy",
                                       quantity=sum(q["washers"] for q in rows), spec=dict(kind="washer", inner_dia_mm=3.2, outer_dia_mm=6.0, thickness_mm=0.5), supplier="unknown",
                                       part_number="M3 washer ISO 7092", section=SECTION[stage]))
        out.append(OrderedDict(match=[f"{s}_{j}_RS05_case" for j in L.DRUMS], kind="purchased", line="actuator:RobStride-RS05", name="RobStride RS05 (leg pitch joints)", make_buy="buy",
                               quantity=3, supplier="RobStride", part_number="RobStride 05 (RS05)", heat_source=dict(kind="servo_case"),
                               notes="Quasi-direct drive, CAN, XT30(2+2) socket in the drum's side (leg_layout.py SOCKET). Prices: docs/research/actuators-power-and-electronics.md.", section="Knee"))
        out.append(OrderedDict(match=[f"{s}_{j}_RS05_output" for j in L.DRUMS], kind="included", line="rs05-output-flanges", name="RS05 output flanges (part of each drum)", make_buy="included",
                               quantity=3, notes="The drum's rotating flange, a part of its own so that it turns with its link.", section="Knee"))
    return out


def steps():
    """Each leg from the hip down. A drum goes on its case link before the link below closes over its output."""
    out, last = [], {}
    for s in "RL":
        leg, x = ("right_leg", 1.0) if s == "R" else ("left_leg", -1.0)
        rows = {k: f("draft")["screws"] for k, f in C.PARTS.items()}
        prev = [f"{leg}:p002"]

        def step(i, part=None, screw=None, direction=None, why=""):
            d = OrderedDict(id=f"{leg}:rs-{i}", subassembly=leg)
            d["part" if part else "screw"] = part or screw
            d["direction"] = [round(v * (x if k == 0 else 1.0), 3) + 0.0 for k, v in enumerate(direction)] if direction else "screw axis"
            d.update(after=list(prev), status="designer", derived=why)
            out.append(d); prev[:] = [d["id"]]
        body = lambda st: [f"{s}_rs05_{st}", f"{s}_rs05_{st}_steel_sleeves"] + [f"{s}_rs05_{st}_insert_{i}" for i in range(len(L.shell_sites(st)))]  # noqa: E731
        shell = lambda n: [f"{s}_{n}", f"{s}_{n}_steel_sleeves"] + ([f"{s}_{n}_insert"] if n == "shin_front_hard_cover" else [])  # noqa: E731
        shell_screws = lambda n: [f"{s}_{n}_{i}_M2x{L.SHELL_SCREW:g}" for i in range(len(L.shell_screws(n)))]  # noqa: E731
        wash = lambda st, g: [f"{s}_rs05_{st}_washer_{i}" for i in range(sum(q["washers"] for q in rows[st]))] if any(q["washers"] for q in rows[st]) else []  # noqa: E731
        drum = lambda j: [f"{s}_{j}_RS05_case", f"{s}_{j}_RS05_output"]  # noqa: E731
        roll = [f"{s}_roll_STS3250_{m}" for m in ("case", "horn", "shaft", "idler")]
        step("hip-cap", shell("hip_cheek_shell"), direction=(0, 0, 1), why="first held under the pelvis: the yaw link's hub comes up through its ceiling")
        step("hip-yaw", body("hip_yaw"), direction=(0, 0, 1), why="up through the cap onto the yaw horn")
        step("hip-yaw-screws", screw=names(s, "hip_yaw", rows["hip_yaw"], "yaw_horn"), why="from below, before the hip drum fills the saddle")
        step("hip-cap-screws", screw=shell_screws("hip_cheek_shell"), why="from the front and the back")
        step("hip-drum", drum("hip_pitch"), direction=(-1, 0, 0), why="slides in under the saddle from outside onto the medial disc")
        step("hip-drum-screws", screw=names(s, "hip_yaw", rows["hip_yaw"], "case"), why="from the inner side through the disc")
        step("pitch-roll", body("pitch_roll") + wash("pitch_roll", "roll_horn"), direction=(-1, 0, 0), why="onto the hip drum's output")
        step("pitch-roll-output-screws", screw=names(s, "pitch_roll", rows["pitch_roll"], "output"), why="from outside")
        step("roll-servo", roll, direction=(0, 0, 1), why="up between the Y's arms, its idler's boss along the arm's groove")
        step("roll-horn-screws", screw=names(s, "pitch_roll", rows["pitch_roll"], "roll_horn"), why="from the front")
        step("roll-idler-screws", screw=names(s, "pitch_roll", rows["pitch_roll"], "roll_idler"), why="from the back")
        step("thigh", body("thigh"), direction=(0, 0, 1), why="the U round the roll servo's case from below, its pads beside the case's ribs")
        step("thigh-front-screws", screw=names(s, "thigh", rows["thigh"], "roll_case_front"), why="from the front")
        step("thigh-back-screws", screw=names(s, "thigh", rows["thigh"], "roll_case_back"), why="from the back")
        step("knee-drum", drum("knee"), direction=(-1, 0, 0), why="from outside onto the thigh's plate")
        step("knee-drum-screws", screw=names(s, "thigh", rows["thigh"], "case"), why="from the inner side through the plate")
        step("shin", body("shin"), direction=(-1, 0, 0), why="onto the knee's output from outside")
        step("shin-output-screws", screw=names(s, "shin", rows["shin"], "output"), why="from outside")
        step("ankle-drum", drum("ankle_pitch"), direction=(1, 0, 0), why="from the inner side onto the shin's plate")
        step("ankle-drum-screws", screw=names(s, "shin", rows["shin"], "case"), why="from outside through the plate")
        step("ankle", body("ankle") + wash("ankle", "roll_horn"), direction=(1, 0, 0), why="onto the ankle's output")
        step("ankle-output-screws", screw=names(s, "ankle", rows["ankle"], "output"), why="from the inner side")
        step("shin-front", shell("shin_front_hard_cover"), direction=(0, 1, 0), why="onto the shin's bar from the front")
        step("shin-front-screws", screw=shell_screws("shin_front_hard_cover"), why="from the front")
        step("shin-back", shell("shin_back_hard_cover"), direction=(0, -1, 0), why="from behind, its bosses along the plate and the front half's tab")
        step("shin-back-screws", screw=shell_screws("shin_back_hard_cover"), why="from outside, and from the inner side into the tab")
        # the thigh halves after the shin's: the other way round the shin cover's knee discs would pass their lower edges
        for h, d in (("front", 1), ("back", -1)):
            step(f"thigh-shell-{h}", shell(f"thigh_shell_{h}"), direction=(0, d, 0), why=f"onto the cheek from the {h}")
            step(f"thigh-shell-{h}-screws", screw=shell_screws(f"thigh_shell_{h}"), why=f"from the {h}")
        step("foot-servo", [f"{s}_foot_roll_ST3215_{m}" for m in ("case", "shaft", "horn", "idler")], direction=(0, 0, 1), why="up between the Y's arms, its idler's boss along the arm's groove")
        step("foot-roll-horn-screws", screw=names(s, "ankle", rows["ankle"], "roll_horn"), why="from the front")
        step("foot-roll-idler-screws", screw=names(s, "ankle", rows["ankle"], "roll_idler"), why="from the back")
        last[leg] = prev[0]
    # the two lower pelvis cells and their fins after both legs: in place they stand 2 mm in front of the hip drums' back screws
    late = [("fin-09", "Honeycomb_Fin_09_Lower_Pelvis_R", [0.0, 0.0, 1.0]), ("cell-09", ["Honeycomb_Cell_09_Lower_Pelvis_R", "Honeycomb_Cell_09_Lower_Pelvis_R_top_insulator"], [0.0, 1.0, 0.0]),
            ("cell-08", ["Honeycomb_Cell_08_Lower_Pelvis_L", "Honeycomb_Cell_08_Lower_Pelvis_L_top_insulator"], [0.0, 1.0, 0.0]), ("fin-08", "Honeycomb_Fin_08_Lower_Pelvis_L", [1.0, 0.0, 0.0])]
    prev = []
    for i, part, d in late:
        out.append(OrderedDict(id=f"final_body:rs-{i}", subassembly="final_body", part=part, direction=d, after=prev, status="designer",
                               derived="moved from the torso (motor_refit.bom.yaml): in place before the legs, cells 08 and 09 block the hip drums' back screws"))
        prev = [f"final_body:rs-{i}"]
    return out, last


OLD_PARTS = ["hip_pitch_ST3025_*", "knee_ST3025_*", "ankle_pitch_ST3025_*", "hip_yaw_to_pitch_combined*", "hip_pitch_to_roll_roll_flip*", "thigh_roll_flip*", "shin_combined*",
             "ankle_coupler_combined*", "A14_*", "A13_*", "A9_*", "ankle_pitch_horn_*", "ankle_pitch_idler_*", "knee_horn_*", "knee_idler_*", "ankle_case_*", "B13_output_*",
             "thigh_shell_*", "Thigh_*", "shin_*", "Shin_*", "hip_cheek_*", "foot_monocoque_combined"]
OLD_STEPS = ["p003", "s004", "p005", "s006", "p040", "s064", "p008", "s009", "p010", "s011", "s012", "p013", "s014", "s015", "p016", "s017", "p018", "s019", "s020", "p021", "s022",
             "s023", "p024", "p025", "knee-horn-M3x6", "knee-idler-M3x6", "p027", "ankle-case-lateral-M2", "ankle-case-medial-M2", "p030", "s031", "p032", "s033", "s034", "p035", "p036",
             "ankle-horn-M3x6", "ankle-idler-M3x6", "p037", "s038", "p039", "p042"]


def main():
    import yaml

    class D(yaml.SafeDumper):
        ignore_aliases = lambda self, data: True  # noqa: E731
    D.add_representer(OrderedDict, lambda d, v: d.represent_mapping("tag:yaml.org,2002:map", v.items()))
    st, last = steps()
    doc = OrderedDict(schema="cove50-body-definition/1", definition="rs05-leg", owner="RS05 leg (parallel/rs05, T-7bh7d3)",
                      doc="Generated by leg_definition.py: edit there. The leg with RobStride RS05 drums at hip pitch, knee and ankle pitch, in place of main's leg.",
                      replaces=OrderedDict(parts=[f"{s}_{p}" for s in "RL" for p in OLD_PARTS],
                                           steps=OrderedDict((f"{leg}:{i}", last[leg]) for leg in ("right_leg", "left_leg") for i in OLD_STEPS) | {
                                               "torso:p004": "torso:s008", "torso:p059": "torso:s008", "torso:p057": "torso:s008", "torso:p061": "torso:s008"},
                                           after={"final_body:p020": ["final_body:rs-fin-08"]}),
                      parts=parts(), assembly=OrderedDict(steps=st))
    OUT.write_text("# Generated by robot/body/rs05-leg/leg_definition.py; edit that file.\n" + yaml.dump(doc, Dumper=D, sort_keys=False, width=160, allow_unicode=True))
    print("wrote", OUT.relative_to(L.ROOT), len(doc["parts"]), "entries", len(st), "steps")


if __name__ == "__main__":
    main()
