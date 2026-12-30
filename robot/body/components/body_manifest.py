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
  - a component's own screw keeps its plan true to its mesh (layout `on_hole`): stack, length and engagement as built;
  - a component's part the layout lacks takes the row of its sibling (the same name but for its index or screw size), whose old size leaves.
A screw placed by hand through a component's tube (layout `through`) does not follow it: a tube that changed under one stops the
run, as does a component without a current final or a frozen input that is missing (artifacts/robot/body/inputs, Git-ignored)."""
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
import bom_config  # noqa: E402
import hardware_set as HS  # noqa: E402
import interfaces as I  # noqa: E402
import mount_check as MC  # noqa: E402
import parts as PARTS  # noqa: E402
import screw_plan as SP  # noqa: E402
from checks import bodylib as BL  # noqa: E402

LAYOUT = ROOT / "robot/body/skeleton/body-layout.json"
OUT = ROOT / bom_config.body_manifest()             # of the chosen leg set (body.legs, APE0_LEGS)
TUBE_RAY = {"M2": 1.4, "M2.5": 1.6, "M3": 1.9}      # mm: a radius inside the set tube's wall
MOVED = 0.05                                        # mm: a tube end that moved less stays


def sized(name):
    """The name without its index and screw size: what a sibling shares."""
    return re.sub(r"_?\d+$", "", re.sub(r"_M\d+(p5)?x\d+", "_M", name))


def unsized(name):
    """The name without its screw size: the same screw at another length."""
    return re.sub(r"_M\d+(p5)?x\d+", "_M", name)


def write_mesh(row, folder, vertices, faces, tag):
    f = folder / f"{row['name']}-{tag}.npz"
    np.savez(f, vertices=np.asarray(vertices, float), faces=np.asarray(faces, np.int64))
    row.update(mesh=str(f), mesh_sha256=hashlib.sha256(f.read_bytes()).hexdigest(), mesh_units="mm",
               bounds_mm=[np.round(np.min(vertices, 0), 3).tolist(), np.round(np.max(vertices, 0), 3).tolist()])


def axis_of(mesh, head_h):
    """(head seat on the axis, unit axis tip -> head) of a screw's mesh."""
    g = MC.screw_geometry(mesh)
    a = -np.asarray(g["axis"], float)
    a /= np.linalg.norm(a)
    return np.asarray(g["head_mm"], float) - a * head_h, a


def tube_span(sleeves, point, a, r):
    """[start, end] along a from the point of the tubes round that axis (rays inside their wall), or None."""
    u = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0]); u /= np.linalg.norm(u); v = np.cross(a, u)
    o = np.array([point + r * (np.cos(t) * u + np.sin(t) * v) - 40.0 * a for t in np.linspace(0, 2 * np.pi, 12, endpoint=False)])
    hit, ray, _ = sleeves.ray.intersects_location(o, np.tile(a, (12, 1)))
    d = (hit - point) @ a if len(hit) else np.zeros(0)
    keep = [d[ray == k] for k in range(12)]
    keep = [q[(q > -35.0) & (q < 25.0)] for q in keep]
    if sum(len(q) >= 2 for q in keep) < 8:
        return None
    return [round(float(np.median([q.min() for q in keep if len(q) >= 2])), 2), round(float(np.median([q.max() for q in keep if len(q) >= 2])), 2)]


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


def inputs_state():
    """{file: sha256} of what the assembly itself reads (the frozen geometry by the hashes the layout holds)."""
    files = [LAYOUT, Path(__file__), SP.__file__, I.__file__, ROOT / "robot/body/fastening/connector_screws.json",
             ROOT / "robot/body/standard-hardware/hardware-set.json", ROOT / "robot/body/checks/data/hardware.json",
             ROOT / "robot/actuators/interfaces/standard-parts.json"]
    return {str(Path(f).resolve().relative_to(ROOT.resolve())): hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files}


def compose(log=print):
    folder = OUT.parent / "meshes"; folder.mkdir(parents=True, exist_ok=True)
    base = json.loads(LAYOUT.read_text())
    for m in PARTS.MODULES.values():                                       # a section that changes the layout (its REPLACES' stand-in)
        base = getattr(m, "overlay", lambda b: b)(base)
    rows = {p["name"]: p for p in base["parts"]}
    lost = sorted({p[k] for p in rows.values() for k in ("mesh", "native_step") if p.get(k) and not (ROOT / p[k]).is_file()})
    if lost:
        raise SystemExit(f"{len(lost)} frozen input files are missing, e.g. {lost[0]}: copy artifacts/robot/body/inputs from the main checkout "
                         "(docs/operations/repository-structure.md); there, `.venv/bin/python -m infra.storage.blob_store restore "
                         "artifacts/robot/body/inputs` fetches them from the private Drive archive")
    comp, stale = set(), []
    for c in PARTS.COMPONENTS:                                             # ---- the component parts
        v = PARTS.current(c, "final", PARTS.index(c))
        if not v:
            stale.append(c); continue
        d = PARTS.store() / c / v["version"]
        for n in v["parts"]:
            if n not in rows:
                sib = sorted((q for q in rows if sized(q) == sized(n)), key=lambda q: unsized(q) != unsized(n))     # the same place first
                if not sib:
                    raise SystemExit(f"{c}: {n} is not in the layout and has no sibling there")
                rows[n] = dict(copy.deepcopy(rows[sib[0]]), name=n, physical_part_id=n)
                if unsized(sib[0]) != unsized(n):
                    for k in ("screw_plan", "on_hole"):              # another place: its hole is not this one's
                        rows[n].pop(k, None)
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
    for n in [q for q in rows if q not in comp and re.search(r"_M\d+(p5)?x\d+", q) and any(unsized(q) == unsized(k) for k in made.get(sized(q), []))]:
        del rows[n]; log(f"removed {n} (another size now)")

    # ---- the screws and washers on tubes whose end moved
    lengths, heads = HS.load()["screws"]["lengths_mm"], SP.standards()["head_types"]
    sleeves = {n: BL.load_mesh(rows[n]["mesh"]) for n in comp if n.endswith("_steel_sleeves")}
    washers = {n: BL.load_mesh(p["mesh"]) for n, p in rows.items() if "washer" in n and n not in comp}
    comp_washers = {n: BL.load_mesh(p["mesh"]) for n, p in rows.items() if "washer" in n and n in comp}
    for n, row in list(rows.items()):
        hole = row.pop("on_hole", None)                                    # a component's own screw: its plan as its mesh is
        if hole and n in comp:
            pl = row["screw_plan"]; th = pl["thread_label"].replace("PA", "M"); hd = heads[pl["head_standard"]][th]
            m = BL.load_mesh(row["mesh"]); seat, a = axis_of(m, hd["k"])
            L = min(lengths[th], key=lambda q: abs(q - float(np.ptp(np.asarray(m.vertices) @ a)) + hd["k"])); stack = float((seat - np.array(hole["opening_mm"])) @ np.array(hole["axis"]))
            if abs(L - pl["length_mm"]) > MOVED or abs(stack - pl["stack_mm"]) > MOVED:
                lbl = f"{pl['thread_label']}x{L:g}"
                pl.update(SP.choose_length(stack, pl["hole_depth_mm"], pl["reference_engagement_mm"], [float(L)], SP.standards()["point_mm"]), stack_mm=round(stack, 3))
                row["material"] = re.sub(r"(PA)?M?\d+(\.\d+)?x[\d.]+", lbl, row["material"], count=1)
                row["bom_group"] = re.sub(r"_M\d+(p5)?x\d+", f"_{lbl}", row.get("bom_group") or "") or None
                log(f"{n}: {lbl}, stack {stack:.2f}, engaged {pl['engagement_mm']:g}")
        thru = row.pop("through", None)
        if thru:
            now = tube_span(sleeves[thru["sleeves"]], np.array(thru["point_mm"]), np.array(thru["axis"]), thru["ray_r_mm"]) if thru["sleeves"] in sleeves else None
            if now is None or np.abs(np.subtract(now, thru["span_mm"])).max() > MOVED:
                raise SystemExit(f"{n}: the tube of {thru['sleeves']} it runs through changed ({thru['span_mm']} -> {now} mm along its axis) and this "
                                 "screw does not follow it: place it again in robot/body/skeleton/body-layout.json")
        on = row.pop("on_tube", None)
        if not on:
            continue
        if on["sleeves"] not in sleeves:
            raise SystemExit(f"{n}: {on['sleeves']}, whose tube it stands on, is made by no component any more")
        pl, opening, a, e0 = row["screw_plan"], np.array(on["opening_mm"]), np.array(on["axis"]), on["end_mm"]
        a = a / np.linalg.norm(a)
        th = pl["thread_label"].replace("PA", "M"); hd = heads[pl["head_standard"]][th]; pt = SP.standards()["point_mm"]
        e1 = tube_end(sleeves[on["sleeves"]], opening, a, TUBE_RAY[th])
        if e1 is None:
            raise SystemExit(f"{n}: no tube of {on['sleeves']} stands at its hole {np.round(opening, 2).tolist()} any more")
        stack = pl["stack_mm"] + (e1 - e0 if abs(e1 - e0) >= MOVED else 0.0)
        for w, wm in comp_washers.items():
            c = wm.bounds.mean(0) - opening
            if np.linalg.norm(c - (c @ a) * a) < 0.25:
                wt = (wm.vertices - opening) @ a
                if e1 - 0.15 < wt.min() < e1 + 2.0 and wt.max() > stack + MOVED:
                    stack = float(wt.max())
        for w, wm in washers.items():
            c = wm.bounds.mean(0) - opening
            if np.linalg.norm(c - (c @ a) * a) < 0.25:
                wt = (wm.vertices - opening) @ a
                if abs(e1 - e0) >= MOVED and e0 - 0.1 < wt.min() < pl["stack_mm"] + 0.1:
                    delta = float(e1 - e0)
                    write_mesh(rows[w], folder, wm.vertices + a * delta, wm.faces, f"{delta:+.2f}")
                    log(f"{w}: moved {delta:+.2f} mm with {n}")
                elif -0.1 < wt.min() < e1 - MOVED:
                    delta = float(e1 - wt.min())
                    write_mesh(rows[w], folder, wm.vertices + a * delta, wm.faces, f"{delta:+.2f}")
                    w_top = float(e1 + wt.max() - wt.min())
                    if w_top > stack + MOVED:
                        stack = w_top
                    log(f"{w}: moved {delta:+.2f} mm along {n} to tube end {e1:.2f}")
        seat_now, a_now = axis_of(BL.load_mesh(row["mesh"]), hd["k"])
        d_seat = seat_now - opening; s_along = float(d_seat @ a)
        s_perp = float(np.linalg.norm(d_seat - s_along * a))
        if (abs(e1 - e0) < MOVED and abs(stack - pl["stack_mm"]) < MOVED and abs(s_along - stack) < MOVED
                and s_perp < 0.05 and float(a_now @ a) >= 0.99998):
            continue
        plan = dict(pl, thread=th, head_dia_mm=hd["dk"], head_height_mm=hd["k"], point_mm=pt, opening=opening, axis_out=a,
                    **SP.choose_length(stack, pl["hole_depth_mm"], pl["reference_engagement_mm"], [float(x) for x in lengths[th]], pt))
        plan["stack_mm"] = stack
        screw_row(row, plan, folder)
        log(f"{n}: tube end {e0:.2f} -> {e1:.2f}, stack {pl['stack_mm']:.2f} -> {stack:.2f}, {pl['thread_label']}x{pl['length_mm']:g} -> x{plan['length_mm']:g}, engaged {plan['engagement_mm']:g}"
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
                if stack is None:
                    raise SystemExit(f"{names[0]}: no tube of R_{conn}_steel_sleeves stands at its hole {np.round(pl['opening'], 2).tolist()}")
                hd = heads["ISO 7380-1"][pl["thread"]]
                pl.update(head_standard="ISO 7380-1", head_dia_mm=hd["dk"], head_height_mm=hd["k"])
                pl.update(SP.choose_length(stack, pl["hole_depth_mm"], pl["reference_engagement_mm"], [float(x) for x in lengths[pl["thread"]]], pl["point_mm"]))
                pl["stack_mm"] = stack
                sib = next(rows[q] for q in rows if sized(q) == sized(names[0]))
                for s, n in zip(("R_", "L_"), names):
                    row = dict(copy.deepcopy(sib), name=n, physical_part_id=n, owning_link=s + sib["owning_link"][2:])
                    if row.get("bom_group", "").startswith(("R_", "L_")):
                        row["bom_group"] = s + row["bom_group"][2:]
                    pl_s = dict(pl)
                    if s == "L_":
                        op_l = pl["opening"] * [-1, 1, 1]; ax_l = np.asarray(pl["axis_out"]) * [-1, 1, 1]
                        l_seat = g["standard_part"].replace("{S}", "L_")
                        l_sub = dict(man, parts=[rows[q] for q in rows if q.startswith(l_seat.rsplit("_", 1)[0] + "_")])
                        l_holes = [h for h in I.instances(BL.Body(l_sub), l_sub)["holes"] if h["part"] == l_seat]
                        hid_l = min(l_holes, key=lambda h: np.linalg.norm(np.array(h["opening"]) - op_l))["hole_id"] if l_holes else "L_" + pl["hole_id"][2:]
                        pl_s = dict(pl, name=n, side="L_", owning_link=row["owning_link"], standard_part=l_seat,
                                    bom_group="L_" + pl["bom_group"][2:] if pl.get("bom_group", "").startswith("R_") else pl.get("bom_group"),
                                    opening=op_l, axis_out=ax_l, hole_id=hid_l)
                    screw_row(row, pl_s, folder); rows[n] = row
                    log(f"added {n}: {pl_s['thread_label']}x{pl_s['length_mm']:g} into {pl_s['hole_id']}, engaged {pl_s['engagement_mm']:g}")
    man["parts"] = list(rows.values()); man.pop("_doc", None)
    man["composed_from_inputs"] = inputs_state()
    man["composed_from_components"] = {c: PARTS.current(c, "final", PARTS.index(c))["version"] for c in PARTS.COMPONENTS}
    return man


def stale(man: dict) -> list:
    """The components that have moved on since the manifest was put together (sources changed, or a newer version), then the
    assembly's own inputs that changed."""
    made, inp = man.get("composed_from_components") or {}, man.get("composed_from_inputs") or {}
    cur = {c: (PARTS.current(c, "final", PARTS.index(c)) or {}).get("version") for c in PARTS.COMPONENTS}
    return ([c for c in PARTS.COMPONENTS if c not in made or cur[c] is None or made[c] != cur[c]]
            + [c for c in sorted(made) if c not in cur]
            + [f for f, h in inputs_state().items() if inp.get(f) != h])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT))
    a_ = ap.parse_args(); t0 = time.time()
    man_ = compose()
    Path(a_.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a_.out).write_text(json.dumps(man_) + "\n")
    print(f"wrote {a_.out}: {len(man_['parts'])} parts, {len(man_['composed_from_components'])} components, {time.time() - t0:.0f} s")
