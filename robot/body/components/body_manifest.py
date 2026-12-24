"""The whole body as one manifest (`body.manifest`, .cache/work/body/manifest.json), put together from the newest component
versions in seconds. It is what the checks, the BOM and the pages read.

  .venv/bin/python -B robot/body/components/parts.py build arm foot hand hip leg neck sensing torso --level final --jobs 5
  .venv/bin/python -B robot/body/components/body_manifest.py [--out PATH]
  .venv/bin/python -B robot/body/checks/run.py --parts NAME --checks light

The layout (robot/body/skeleton/body-layout.json) holds the joints, the bought parts with their geometry and each component
part's metadata; every component part's STEP and mesh come from its final version current for this checkout's sources. The
hardware that follows a connector follows it here too:
  - a screw whose steel tube got longer or shorter (layout `on_tube`) moves its head to the tube's new end, with the washers
    between, and takes the length of the hardware set that fits its hole (screw_plan.choose_length);
  - a screw connector_screws.json names and the layout lacks is planned from its defined hole (R; L is its mirror);
  - a component's part the layout lacks takes the row of its sibling (the same name but for its index or screw size), whose old size leaves.
A component without a current final stops it."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / p) for p in ("robot/body", "robot/body/bom", "robot/body/fastening", "robot/body/components", "robot/body/standard-hardware")]
import hardware_set as HS  # noqa: E402
import interfaces as I  # noqa: E402
import parts as PARTS  # noqa: E402
import screw_plan as SP  # noqa: E402
from checks import bodylib as BL  # noqa: E402

LAYOUT = ROOT / "robot/body/skeleton/body-layout.json"
OUT = ROOT / ".cache/work/body/manifest.json"
TUBE_RAY = {"M2": 1.4, "M2.5": 1.6, "M3": 1.9}      # mm: a radius inside the set tube's wall
MOVED = 0.05                                        # mm: a tube end that moved less stays


def sized(name):
    """The name without its index and screw size: what a sibling shares."""
    return re.sub(r"_?\d+$", "", re.sub(r"_M\d+(p5)?x\d+", "_M", name))


def write_mesh(row, folder, vertices, faces, tag):
    f = folder / f"{row['name']}-{tag}.npz"
    np.savez(f, vertices=np.asarray(vertices, float), faces=np.asarray(faces, np.int64))
    row.update(mesh=str(f), mesh_sha256=hashlib.sha256(f.read_bytes()).hexdigest(), mesh_units="mm",
               bounds_mm=[np.round(np.min(vertices, 0), 3).tolist(), np.round(np.max(vertices, 0), 3).tolist()])


def tube_end(sleeves, opening, a, r):
    """Distance along a from the opening to the far end of the tube standing on it, or None."""
    got = SP.stack_along_axis([sleeves], opening, a, radii=(r,))
    return got["stack_mm"] if got["rays"] >= 4 and got["gap_mm"] < 0.5 else None


def screw_row(row, plan, folder):
    m = SP.screw_mesh(plan); lbl = f"{plan['thread_label']}x{plan['length_mm']:g}"
    write_mesh(row, folder, m.vertices, m.faces, lbl)
    d = SP.standards()["density_g_cm3"] * 1e-3
    row.update(volume_mm3=round(float(m.volume), 3), mass_kg=round(float(m.volume) * d / 1000.0, 7),
               material=f"{plan['head_standard']} {lbl} into {plan['hole_id'].split(':', 1)[1]}",
               screw_plan={k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v) for k, v in plan.items()
                           if k not in ("opening", "axis_out", "clamped", "thread", "point_mm", "head_dia_mm", "countersunk")})
    if row.get("bom_group"):
        row["bom_group"] = re.sub(r"(PA)?M?\d+(\.5)?x[\d.]+$", lbl, row["bom_group"])


def compose(log=print):
    folder = OUT.parent / "meshes"; folder.mkdir(parents=True, exist_ok=True)
    base = json.loads(LAYOUT.read_text())
    rows = {p["name"]: p for p in base["parts"]}
    comp, stale = set(), []
    for c in PARTS.COMPONENTS:                                             # ---- the component parts
        v = PARTS.current(c, "final", PARTS.index(c))
        if not v:
            stale.append(c); continue
        d = PARTS.store() / c / v["version"]
        for n in v["parts"]:
            if n not in rows:
                sib = [q for q in rows if sized(q) == sized(n)]
                if not sib:
                    raise SystemExit(f"{c}: {n} is not in the layout and has no sibling there")
                rows[n] = dict(copy.deepcopy(rows[sib[0]]), name=n, physical_part_id=n)
                log(f"added {n} (as {sib[0]})")
            comp.add(n); row = rows[n]; row["component"] = c
            m = trimesh.load(d / f"{n}.glb", force="mesh", process=False)
            write_mesh(row, folder, np.asarray(m.vertices) * 1000.0, m.faces, v["version"][:8])
            for k in ("native_step", "native_step_sha256", "native_step_offset_mm"):
                row.pop(k, None)
            if (d / f"{n}.step").exists():
                row.update(native_step=str(d / f"{n}.step"), native_step_sha256=hashlib.sha256((d / f"{n}.step").read_bytes()).hexdigest())
            if row.get("volume_mm3") and row.get("mass_kg"):
                vol = float(m.volume) * 1e9
                row.update(mass_kg=round(row["mass_kg"] * vol / row["volume_mm3"], 7), volume_mm3=round(vol, 3))
    if stale:
        raise SystemExit(f"no final of today's sources: {', '.join(stale)}; run parts.py build {' '.join(stale)} --level final")
    gone = [n for n, p in rows.items() if p.get("component") is True]              # no component makes it any more
    for n in gone:
        del rows[n]; log(f"removed {n} (no component makes it)")
    made = {}                                                              # an old size of a component's screw leaves
    for n in comp:
        made.setdefault(sized(n), []).append(n)
    for n in [q for q in rows if q not in comp and re.search(r"_M\d+(p5)?x\d+", q) and sized(q) in made
              and any(re.sub(r"_M\d+(p5)?x\d+", "_M", q) == re.sub(r"_M\d+(p5)?x\d+", "_M", k) for k in made[sized(q)])]:
        del rows[n]; log(f"removed {n} (another size now)")

    # ---- the screws and washers on tubes whose end moved
    lengths, heads = HS.load()["screws"]["lengths_mm"], SP.standards()["head_types"]
    sleeves = {n: BL.load_mesh(rows[n]["mesh"]) for n in comp if n.endswith("_steel_sleeves")}
    washers = {n: BL.load_mesh(p["mesh"]) for n, p in rows.items() if "washer" in n and n not in comp}
    for n, row in list(rows.items()):
        on = row.pop("on_tube", None)
        if not on or on["sleeves"] not in sleeves:
            continue
        pl, opening, a, e0 = row["screw_plan"], np.array(on["opening_mm"]), np.array(on["axis"]), on["end_mm"]
        th = pl["thread_label"].replace("PA", "M"); hd = heads[pl["head_standard"]][th]; pt = SP.standards()["point_mm"]
        e1 = tube_end(sleeves[on["sleeves"]], opening, a, TUBE_RAY[th])
        if e1 is None:
            raise SystemExit(f"{n}: no tube of {on['sleeves']} stands at its hole {np.round(opening, 2).tolist()} any more")
        if abs(e1 - e0) < MOVED:
            continue
        stack = pl["stack_mm"] + e1 - e0
        plan = dict(pl, thread=th, head_dia_mm=hd["dk"], head_height_mm=hd["k"], point_mm=pt, opening=opening, axis_out=a,
                    **SP.choose_length(stack, pl["hole_depth_mm"], pl["reference_engagement_mm"], [float(x) for x in lengths[th]], pt))
        plan["stack_mm"] = stack
        screw_row(row, plan, folder)
        for w, m in washers.items():
            c = m.bounds.mean(0) - opening
            if np.linalg.norm(c - (c @ a) * a) < 0.2 and e0 - 0.1 < c @ a < pl["stack_mm"] + 0.1:
                write_mesh(rows[w], folder, m.vertices + a * (e1 - e0), m.faces, f"{e1 - e0:+.2f}")
        log(f"{n}: tube end {e0:.2f} -> {e1:.2f}, {pl['thread_label']}x{pl['length_mm']:g} -> x{plan['length_mm']:g}, engaged {plan['engagement_mm']:g}"
            f" of {pl['reference_engagement_mm']:g}, tip margin {plan['tip_margin_mm']:g}")

    # ---- declared screws the layout lacks
    man = dict(base, parts=list(rows.values()))
    body = BL.Body(man)
    for conn, spec in SP.connectors().items():
        for g in spec["groups"].values():
            for i in range(len(g["holes"])):
                names = [g["name"].replace("{S}", s).replace("{i}", str(i)) for s in ("R_", "L_")]
                if names[0] in rows or "R_" not in SP.sides_of(spec) or f"R_{conn}" not in rows:
                    continue
                seat_on = g["standard_part"].replace("{S}", "R_")
                sub = dict(man, parts=[rows[q] for q in rows if q.startswith(seat_on.rsplit("_", 1)[0] + "_")])      # that servo only
                iface = I.instances(BL.Body(sub), sub)
                pl = next(p for p in SP.plan_connector(body, iface, conn, "R_", spec=dict(spec, groups={"g": g})) if p["name"] == names[0])
                sl = BL.load_mesh(rows[f"R_{conn}_steel_sleeves"]["mesh"])
                stack = tube_end(sl, pl["opening"], np.asarray(pl["axis_out"], float), TUBE_RAY[pl["thread"]])
                hd = heads["ISO 7380-1"][pl["thread"]]
                pl.update(head_standard="ISO 7380-1", head_dia_mm=hd["dk"], head_height_mm=hd["k"])
                pl.update(SP.choose_length(stack, pl["hole_depth_mm"], pl["reference_engagement_mm"], [float(x) for x in lengths[pl["thread"]]], pl["point_mm"]))
                pl["stack_mm"] = stack
                sib = next(rows[q] for q in rows if sized(q) == sized(names[0]))
                for s, n in zip(("R_", "L_"), names):
                    row = dict(copy.deepcopy(sib), name=n, physical_part_id=n, owning_link=s + sib["owning_link"][2:])
                    if s == "L_":
                        pl = dict(pl, opening=pl["opening"] * [-1, 1, 1], axis_out=np.asarray(pl["axis_out"]) * [-1, 1, 1], hole_id="L_" + pl["hole_id"][2:])
                    screw_row(row, pl, folder); rows[n] = row
                    log(f"added {n}: {pl['thread_label']}x{pl['length_mm']:g} into {pl['hole_id']}, engaged {pl['engagement_mm']:g}")
    man["parts"] = list(rows.values()); man.pop("_doc", None)
    man["composed_from_components"] = {c: PARTS.current(c, "final", PARTS.index(c))["version"] for c in PARTS.COMPONENTS}
    return man


def stale(man: dict) -> list:
    """The components that have moved on since the manifest was put together (sources changed, or a newer version)."""
    made = man.get("composed_from_components") or {}
    return [c for c in PARTS.COMPONENTS if made.get(c) != (PARTS.current(c, "final", PARTS.index(c)) or {}).get("version")]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT))
    a_ = ap.parse_args(); t0 = time.time()
    man_ = compose()
    Path(a_.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a_.out).write_text(json.dumps(man_) + "\n")
    print(f"wrote {a_.out}: {len(man_['parts'])} parts, {len(man_['composed_from_components'])} components, {time.time() - t0:.0f} s")
