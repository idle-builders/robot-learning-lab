"""Main's body layout with the RS05 power set in the torso: main's two carriers, their boards and hardware out, the rows of the rs05_torso
components in (components/rs05_torso.py calls it each time the body is put together)."""
from __future__ import annotations

import copy

import power_carriers as C
import power_layout as L

BASE = dict(owning_link="torso", display_group="mechanism", display_groups=["mechanism"], parent_assembly="complete_fdm_ape_body_assembly", inspection_reference=False, component=True)
STEEL, PRINT, BRASS = 7.85, 1.06, 8.47


def row(name, role, color, density=None, **kw):
    """density: g/cm3, scaled to the built volume by body_manifest (a unit volume here)."""
    r = dict(name=name, physical_part_id=name, bom_group=name, role=role, color=color, **copy.deepcopy(BASE))
    if density:
        r.update(volume_mm3=1000.0, mass_kg=density * 1e-3, mass_basis=f"native STEP volume x {density:g} g/cm3")
    r.update(kw)
    return r


def board_mass(name):
    """kg: the board's 1.6 mm at 1.85 g/cm3, its parts' boxes at half a gram per cm3; an estimate."""
    q = L.of(name)
    a, b = q["size"]
    return round((a * b * L.PCB * 1.85 + a * b * (L.height(name) - L.PCB) * 0.5) * 1e-6, 5)


def rows():
    out, green = [], [42, 134, 82, 255]
    for side in C.SIDES:
        tag, first = f"power_carrier_{side}", len(out)
        prints = [tag] + ([f"{tag}_cell_strap_{k}" for k in range(len(C.RIB_Z))] if side == "front" else [])
        out += [row(n, "printed_structural_carrier", [70, 130, 220, 255], PRINT, material="Bambu PAHT-CF") for n in prints]
        for n in C.hardware(side, C.SIDES[side]("draft")["hw"]):
            if "_M" in n and not n.endswith("_inserts"):
                t, length = n.rsplit("_", 1)[1].split("x")
                out.append(row(n, "fastener", [215, 222, 230, 255], STEEL, hardware_spec=dict(kind="screw", standard="ISO 7380-1", thread=t, length_mm=int(length))))
            elif n.endswith("_inserts"):
                out.append(row(n, "insert", [200, 160, 64, 255], BRASS, hardware_spec=dict(kind="insert", **(dict(thread="M3", length_mm=4.0, outer_dia_mm=4.6) if "M3" in n else dict(thread="M2", length_mm=3.0, outer_dia_mm=3.6)))))
            else:
                out.append(row(n, "compression_limit_sleeves", [215, 222, 230, 255], STEEL, material="304 stainless compression tubes"))
        if side == "head":
            for r in out[first:]:
                r["owning_link"] = "head"
    for n, q in {**L.PLACES, **L.HEAD}.items():
        if not q.get("part"):
            out.append(row(n, "purchased_module" if q.get("height") else "source_power_board", green, overlay_id="electronics_and_battery", mass_kg=board_mass(n), owning_link="head" if n in L.HEAD else "torso",
                           mass_basis="estimate: PCB 1.6 mm at 1.85 g/cm3, the parts' envelope at 0.5 g/cm3"))
    out += [row(n, "purchased_module", [230, 190, 40, 255], overlay_id="electronics_and_battery", mass_kg=0.006, mass_basis="estimate") for n in L.PLUGS]
    out.append(row(L.CELL["name"], "battery_cell", [56, 136, 98, 255], overlay_id="electronics_and_battery"))
    return out


def moved(part):
    """Main's IMU or ADC board where this body has it (the component makes its STEP and mesh)."""
    part = dict(copy.deepcopy(part), component=True)
    for k in ("mesh", "mesh_sha256", "native_step", "native_step_sha256", "native_step_offset_mm", "bounds_mm", "torso_screws"):
        part.pop(k, None)
    return part


def apply(layout, main_out):
    parts = [moved(p) if p["name"] in L.MAKER else p for p in layout["parts"] if p["name"] in L.MAKER or not p["name"].startswith(main_out)]
    return dict(layout, parts=parts + rows())
