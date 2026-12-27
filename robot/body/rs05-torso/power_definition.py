"""Writes the body definition of the RS05 torso's power set (rs05_torso.bom.yaml, schema robot/body/bom/schema.json) from the carriers' own
hardware: parts, print settings, strength setups, build order. Edit here, then

    .venv/bin/python -B robot/body/rs05-torso/power_definition.py"""
from __future__ import annotations

from collections import Counter, OrderedDict
from pathlib import Path

import power_carriers as C
import power_layout as L

HERE = Path(__file__).resolve().parent
OUT = HERE / "rs05_torso.bom.yaml"
SHOP = {"M2": "eBay.de (listing 356750362408)", "M3": "eBay.de (listing 358802411763)"}
UP = {"front": ("-y", "the plate's back on the bed, the cell's ribs stand up"), "rear": ("+y", "the upper plate on the bed, the lower plate 5.5 mm over it on support"),
      "head": ("+y", "the fan columns' ends down, the plate 2.9 mm over the bed on support, the boards' bosses up")}
BUY = {**{f"TTL_{k}_Waveshare_adapter": ("Waveshare", "Bus Servo Adapter (A), SKU 25514") for k in "RL"}, "CAN_CANable2": ("Openlight Labs (canable.io)", "CANable 2.0"),
       "Reg_5V_head_D24V50F5": ("Pololu", "D24V50F5 (2851)"), **{f"Reg_12V_{k}_D42V110F12": ("Pololu", "D42V110F12 (5677)") for k in "RLH"},
       "XT60_service_disconnect": ("AMASS", "XT60-M / XT60-F"), "XT30PW_charge_port": ("AMASS", "XT30PW-M")}
# boards and wiring plugged and unplugged by hand, and dropped with the robot: 0.2 kg (boards, the tenth cell) at 6 g; as main's carriers
CASES = {"connector_push_30N": (0.0, 30.0, 0.0), "connector_pull_30N": (0.0, -30.0, 0.0), "connector_side_20N": (20.0, 0.0, 0.0), "fall_6g": (0.0, 0.0, -11.8)}
# main's steps of the two carriers, their screws and boards -> the last step here that stands in for them
GONE = {"rear": ["p019", "s020", "s021", "s022", "s023", "stage4-rail-x-11-z316", "stage4-rail-x-11-z326", "p028", "s029", "p032", "s033"],
        "front": ["p040", "stage3-joint-0", "stage3-joint-1", "stage3-joint-2", "stage3-joint-3", "p045", "s046", "s047", "p048", "s049", "s050", "s051", "s052"]}
START = {"rear": ["neck_head:core-arm-horn-screws"], "front": ["torso:p056"], "head": ["neck_head_fan_bench:p001"]}      # the rear carrier's upper plate stands behind the neck's servos: after them, before the back shell
# what followed main's rear carrier and its boards waits for what these waited for instead
WAITS = {**{i: "torso:p044" for i in GONE["rear"]}, **{i: "torso:s027" for i in ("p028", "s029", "p032", "s033")}}


def tube(t, length, k):
    ro, ri = C.M2_TUBE if t == "M2" else C.M3_TUBE
    return OrderedDict(line=f"sleeve:{2 * ro:g}x{2 * ri:g}x{length:g}", name=f"304 steel sleeve {2 * ro:g} x {2 * ri:g} x {length:g} mm ({t})", quantity=k, make_buy="buy",
                       spec=dict(kind="sleeve", outer_dia_mm=2 * ro, inner_dia_mm=round(2 * ri, 2), length_mm=int(length), standard="304 stainless compression sleeve (shop size, robot/body/checks/data/shop_sleeves.json)"),
                       supplier=SHOP[t], part_number="unknown")


def printed(name, up, why, boards=None, section="Torso"):
    e = OrderedDict(match=name, kind="printed", line=f"print:{name}", name=name, make_buy="make", quantity=1,
                    process=dict(printer="Bambu X2D", material="Bambu PAHT-CF", up=up, up_source=why, layer_normal_axes=[up[1]], material_alternatives=["Bambu PETG-CF"]),
                    notes="robot/body/rs05-torso/power_carriers.py", section=section)
    if name.endswith("_head"):
        e["fem"] = dict(_doc="Held at the fan's three screws; a USB plug pushed, pulled and sideways, and a fall at 6 g with 0.06 kg of boards.", mesh_h_mm=1.2, origin_mm="load_centroid", materials=["Bambu PAHT-CF"],
                        supports=dict(fan_screws=dict(contact=["power_carrier_head_M3_inserts"], gap_mm=0.3)), load=dict(contact=boards, gap_mm=0.3),
                        load_cases=dict(plug_push_20N=dict(wrench_N_Nmm=[0.0, -20.0, 0.0, 0.0, 0.0, 0.0]), plug_pull_20N=dict(wrench_N_Nmm=[0.0, 20.0, 0.0, 0.0, 0.0, 0.0]),
                                        plug_side_20N=dict(wrench_N_Nmm=[0.0, 0.0, -20.0, 0.0, 0.0, 0.0]), fall_6g=dict(wrench_N_Nmm=[0.0, 0.0, -3.5, 0.0, 0.0, 0.0])))
        e["overhang"] = dict(accepted_bridges=[dict(lo_mm=[-28.0, 21.0, 429.0], hi_mm=[42.0, 32.0, 489.0], max_span_mm=90.0, floats=True, why="the plate over the fan columns' ends, printed on support")])
    elif boards:
        e["fem"] = dict(_doc="Held at its four chassis joints; the boards' connectors pushed, pulled and sideways, and a fall at 6 g (power_definition.py).", mesh_h_mm=1.4, origin_mm="load_centroid",
                        materials=["Bambu PAHT-CF"], supports=dict(chassis_joints=dict(holes=dict(of=f"{name}_steel_sleeves", mate=["combined__stage1_center_torso_spine_chassis"], gap_mm=1.0, r_max_mm=5.0))),
                        load=dict(contact=boards, gap_mm=0.3), load_cases={k: dict(wrench_N_Nmm=[*f, 0.0, 0.0, 0.0]) for k, f in CASES.items()})
        e["overhang"] = dict(accepted_bridges=[dict(lo_mm=[-61.0, 34.0, 268.0], hi_mm=[59.0, 44.8, 380.0], max_span_mm=130.0, floats=True, why="the lower plate and the bosses' ends over the bed, printed on support")]) \
            if name.endswith("_rear") else dict(accepted_bridges=[dict(lo_mm=[-16.0, -37.0, 276.0], hi_mm=[16.0, -13.0, 353.0], max_span_mm=40.0, why="the half rings' crowns")])
    return e


def main():
    import yaml

    class D(yaml.SafeDumper):
        ignore_aliases = lambda self, data: True  # noqa: E731
    D.add_representer(OrderedDict, lambda d, v: d.represent_mapping("tag:yaml.org,2002:map", v.items()))
    parts, steps, last = [], [], {}
    unit = []                                                       # what the head's fan unit carries in with it
    for side in ("rear", "front", "head"):
        tag, hw = f"power_carrier_{side}", C.SIDES[side]("draft")["hw"]
        sec = "Neck / head" if side == "head" else "Torso"
        boards = [n for n, q in L.PLACES.items() if q["side"] == side] if side != "head" else list(L.HEAD)
        parts.append(printed(tag, *UP[side], boards=boards, section=sec))
        straps = [f"{tag}_cell_strap_{k}" for k in range(len(C.RIB_Z))] if side == "front" else []
        for n in straps:                                               # the tenth cell thrown forward at 6 g, half on each strap; twice that
            e = printed(n, "+z", "on its long edge: the arc in the layers")
            e["fem"] = dict(_doc="Held at its two tubes, the cell thrown against it at 12 g.", mesh_h_mm=0.8, origin_mm="load_centroid", materials=["Bambu PAHT-CF"],
                            supports=dict(screws=dict(holes=dict(of=f"{n}_steel_sleeves", screws=[f"{tag}_{q[0]}" for q in hw["screws"] if q[0].startswith(f"strap_{n[-1]}_")], gap_mm=1.0))), load=dict(contact=[L.CELL["name"]], gap_mm=0.6),
                            load_cases=dict(cell_12g=dict(wrench_N_Nmm=[0.0, -4.2, 0.0, 0.0, 0.0, 0.0])))
            parts.append(e)
        for g in dict.fromkeys(t[4] for t in hw["tubes"]):
            n = Counter((t[2], t[3]) for t in hw["tubes"] if t[4] == g)
            own = tag if g == "steel_sleeves" else f"{tag}_{g.removesuffix('_steel_sleeves')}" if g.endswith("_steel_sleeves") else None
            parts.append(OrderedDict(match=f"{tag}_{g}", kind="hardware", line="steel-sleeve-sets", name="Steel sleeve sets (CAD parts; the sleeves are bought by size, see contains)", make_buy="context", quantity=1,
                                     **({"joined_to": [dict(part=own, how="pressed")]} if own else dict(notes="Loose, under the board screws' heads.")),
                                     contains=[tube(t, length, k) for (t, length), k in sorted(n.items())], section="Torso"))
        parts.append(OrderedDict(match=f"{tag}_inserts", kind="hardware", line="steel-sleeve-sets", name="Steel sleeve sets (CAD parts; the sleeves are bought by size, see contains)", make_buy="context", quantity=1,
                                 joined_to=[dict(part=tag, how="pressed")], notes="Melted in flush with the bosses (hole 3.2 x 3.3, tip bore 2.4 on), on the bench.",
                                 contains=[OrderedDict(line="insert:M2x3-brass-heat-set", name="Brass knurled heat-set insert M2 x 3 mm", quantity=len(hw["inserts"]), make_buy="buy", supplier="unknown", part_number="unknown",
                                                       spec=dict(kind="insert", thread="M2", length_mm=3, outer_dia_mm=3.6, standard="brass knurled heat-set insert for plastics"))], section=sec))
        if hw.get("m3"):
            parts.append(OrderedDict(match=f"{tag}_M3_inserts", kind="hardware", line="steel-sleeve-sets", name="Steel sleeve sets (CAD parts; the sleeves are bought by size, see contains)", make_buy="context", quantity=1,
                                     joined_to=[dict(part=tag, how="pressed")], notes="Melted into the three columns from the fan's side, flush with their ends.",
                                     contains=[OrderedDict(line="insert:M3x4-brass-heat-set", name="Brass knurled heat-set insert M3 x 4 mm", quantity=len(hw["m3"]), make_buy="buy", supplier="unknown", part_number="unknown",
                                                           spec=dict(kind="insert", thread="M3", length_mm=4, outer_dia_mm=4.6, standard="brass knurled heat-set insert for plastics"))], section="Neck / head"))
        for (t, length), k in sorted(Counter((q[3], q[4]) for q in hw["screws"]).items()):
            label = f"{t} x {length:g} ISO 7380-1"
            parts.append(OrderedDict(match=[f"{tag}_{q[0]}" for q in hw["screws"] if (q[3], q[4]) == (t, length)], kind="hardware", line=f"hw:{t}-x-{length:g}-ISO-7380-1", name=label, make_buy="buy", quantity=k,
                                     spec=dict(kind="screw", thread=t, family="M", standard="ISO 7380-1", length_mm=int(length)), supplier="unknown", part_number=label, section=sec))
        # ---- the order
        d, prev, bench = [0.0, -float(L.SIDES[side]["out"]) if side != "head" else -1.0, 0.0], list(START[side]), {"head": "neck_head_fan_bench", "rear": "final_body"}.get(side, "torso")

        def step(i, part=None, screw=None, why=""):
            q = OrderedDict(id=f"{bench}:rs-{side}-{i}", subassembly=bench)
            q["part" if part else "screw"] = part or screw
            q.update(direction=([0.0, 1.0, 0.0] if L.HEAD.get(i, {}).get("out") == -1 else d) if part else "screw axis", after=list(prev), status="designer", derived=why)
            steps.append(q); prev[:] = [q["id"]]
        screws = lambda s: [f"{tag}_{q[0]}" for q in hw["screws"] if q[0].startswith(s)]  # noqa: E731
        if side == "head":
            step("bracket", [tag, f"{tag}_M3_inserts", f"{tag}_inserts"], why="onto the back of the fan; the fan's three screws then go into its inserts")
            prev[:] = ["neck_head_fan_bench:s005"]
            unit = [tag, *C.hardware(side, hw), *boards]
        else:
            step("carrier", [tag, f"{tag}_steel_sleeves", f"{tag}_inserts"], why="onto the chassis")
            step("chassis-screws", screw=screws("chassis_"), why="before the boards cover two of them")
        for n in boards:
            step(n, n, why="flat onto its bosses")
        if any(t[4] == "board_tubes" for t in hw["tubes"]):
            step("board-tubes", f"{tag}_board_tubes", why="under the heads of the boards that lie on the plate")
        step("board-screws", screw=screws("board_"))
        if side == "front":
            step("cell", L.CELL["name"], why="into the half rings")
            step("straps", [m for n in straps for m in (n, f"{n}_steel_sleeves")], why="over the cell")
            step("strap-screws", screw=screws("strap_"))
        elif side == "rear":
            for n in L.PLUGS:
                step(n, n, why="onto the plate; its cable tie goes through the two slots beforehand")
        last[side] = prev[0]
    for n, q in {**L.PLACES, **L.HEAD}.items():
        if q.get("part"):
            continue
        sec = "Neck / head" if n in L.HEAD else "Torso"
        if n in BUY:
            parts.append(OrderedDict(match=n, kind="purchased", line=f"purchased:{BUY[n][1]}", name=BUY[n][1], make_buy="buy", quantity=1, supplier=BUY[n][0], part_number=BUY[n][1], section=sec))
        else:
            parts.append(OrderedDict(match=n, kind="purchased", line=f"purchased:{n}", name=n, make_buy="buy", quantity=1, supplier="unknown", part_number="custom board, robot/electronics/power/rs05_boards.py", section=sec))
    parts += [OrderedDict(match=n, kind="purchased", line=f"purchased:{n}", name=BUY[n][1], make_buy="buy", quantity=1, supplier=BUY[n][0], part_number=BUY[n][1], section="Torso") for n in L.PLUGS]
    parts.append(OrderedDict(match=L.CELL["name"], kind="purchased", line="battery-cell-21700", name="21700 Li-ion cell", make_buy="buy", quantity=1, supplier="Molicel", part_number="INR-21700-P50B",
                             heat_source=dict(kind="battery_cell"), section="Torso"))
    out = ["combined__stage3*", "combined__stage4*", "Power_supervisor*", "Main_precharge*", "Main_H*", "IMU_M2x6*", "ADC_M2x6*", "torso_iface_stage3*", "torso_iface_stage4*", "stage4_*", "fan_nut_*", "fan_washer_*"]
    doc = OrderedDict(schema="cove50-body-definition/1", definition="rs05-torso", owner="RS05 power set (parallel/rs05, T-areh8f)",
                      doc="Generated by power_definition.py: edit there. The 10S power set on main's spine chassis, in place of main's front power carrier and rear IMU / ADC carrier.",
                      replaces=OrderedDict(parts=out, steps=OrderedDict((f"torso:{i}", WAITS.get(i, last[s])) for s in GONE for i in GONE[s]),
                                           joins={"neck_head_bench:p013": unit, "neck_head:p007": unit}, after={"neck_head_fan_bench:s002": ["neck_head_fan_bench:rs-head-bracket"], "final_body:p020": [last["rear"]]}), parts=parts, assembly=OrderedDict(steps=steps))
    OUT.write_text("# Generated by robot/body/rs05-torso/power_definition.py; edit that file.\n" + yaml.dump(doc, Dumper=D, sort_keys=False, width=160, allow_unicode=True))
    print("wrote", OUT.relative_to(L.ROOT), len(parts), "entries", len(steps), "steps")


if __name__ == "__main__":
    main()
