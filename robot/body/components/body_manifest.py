"""The whole body as one manifest, put together from the newest component versions in seconds.

  .venv/bin/python -B robot/body/components/parts.py build arm foot hand hip leg neck sensing torso --level final --jobs 5
  .venv/bin/python -B robot/body/components/body_manifest.py [--out PATH]          # default .cache/work/body/manifest.json
  .venv/bin/python -B robot/body/checks/run.py --manifest .cache/work/body/manifest.json --parts NAME --checks light

The checks read a body manifest. The declared one (complete_body.bom.yaml `body:`) is written by the make.py chain, which runs the
builders one after another and is only as new as its last run. This one takes the declared manifest as the layout (joints, links,
bought parts) and puts in every component part (STEP and mesh; the final version current for this checkout's sources). The hardware
that follows a connector follows it here too:
  - a screw whose steel tube got longer or shorter moves its head to the tube's new end, with the washers between, and takes the
    length of the hardware set that fits its hole (screw_plan.choose_length);
  - a screw connector_screws.json names and the layout lacks is planned from its defined hole (R; L is its mirror);
  - a component's part the layout lacks takes the row of its sibling (the same name but for its index or screw size), whose old size leaves.
A component without a current final stops it. Nothing under artifacts/ is written."""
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
import parts as PARTS  # noqa: E402
import screw_plan as SP  # noqa: E402
from checks import bodylib as BL  # noqa: E402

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


def axis_of(mesh, head_h):
    """(seat point on the axis, unit axis tip -> head) of a button-head screw's mesh."""
    w, v = np.linalg.eigh(np.cov(np.asarray(trimesh.sample.sample_surface(mesh, 4000, seed=0)[0]).T))
    a = v[:, 0] if w[1] - w[0] > w[2] - w[1] else v[:, 2]           # the direction whose spread differs from the other two
    c = mesh.bounds.mean(0); t = (mesh.vertices - c) @ a; r = np.linalg.norm(mesh.vertices - c - np.outer(t, a), axis=1)
    if t[r.argmax()] < 0:
        a, t = -a, -t
    return c + a * (t.max() - head_h), a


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
    base = json.loads((ROOT / bom_config.body_manifest()).read_text())
    rows = {p["name"]: p for p in copy.deepcopy(base["parts"])}
    old = BL.Body(base)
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
            comp.add(n); row = rows[n]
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
    made = {}                                                              # an old size of a component's screw leaves
    for n in comp:
        made.setdefault(sized(n), []).append(n)
    for n in [q for q in rows if q not in comp and re.search(r"_M\d+(p5)?x\d+", q) and sized(q) in made
              and any(re.sub(r"_M\d+(p5)?x\d+", "_M", q) == re.sub(r"_M\d+(p5)?x\d+", "_M", k) for k in made[sized(q)])]:
        del rows[n]; log(f"removed {n} (another size now)")

    # ---- the screws and washers on tubes whose end moved
    lengths, heads = HS.load()["screws"]["lengths_mm"], SP.standards()["head_types"]
    sleeves = {n: (old.mesh(n), BL.load_mesh(rows[n]["mesh"])) for n in comp if n.endswith("_steel_sleeves") and n in old.parts}
    washers = {n: BL.load_mesh(p["mesh"]) for n, p in rows.items() if "washer" in n and n not in comp}
    for n, row in list(rows.items()):
        pl = row.get("screw_plan") or {}
        th = (pl.get("thread_label") or "").replace("PA", "M")
        if n in comp or th not in TUBE_RAY or not all(k in pl for k in ("stack_mm", "hole_depth_mm", "reference_engagement_mm", "hole_id")):
            continue
        hd = heads[pl["head_standard"]][th]
        seat, a = axis_of(BL.load_mesh(row["mesh"]), hd["k"])
        opening = seat - a * pl["stack_mm"]
        for sn, (so, sw) in sleeves.items():
            if rows[sn]["owning_link"] != row["owning_link"]:
                continue
            e0, e1 = tube_end(so, opening, a, TUBE_RAY[th]), tube_end(sw, opening, a, TUBE_RAY[th])
            if e0 is None or e1 is None or abs(e1 - e0) < MOVED:
                continue
            stack = pl["stack_mm"] + e1 - e0
            pt = SP.standards()["point_mm"]
            plan = dict(pl, thread=th, thread_label=pl["thread_label"], head_dia_mm=hd["dk"], head_height_mm=hd["k"], point_mm=pt, opening=opening, axis_out=a,
                        **SP.choose_length(stack, pl["hole_depth_mm"], pl["reference_engagement_mm"], [float(x) for x in lengths[th]], pt))
            plan["stack_mm"] = stack
            screw_row(row, plan, folder)
            for w, m in washers.items():
                c = m.bounds.mean(0) - opening
                if np.linalg.norm(c - (c @ a) * a) < 0.2 and e0 - 0.1 < c @ a < pl["stack_mm"] + 0.1:
                    write_mesh(rows[w], folder, m.vertices + a * (e1 - e0), m.faces, f"{e1 - e0:+.2f}")
            log(f"{n}: tube end {e0:.2f} -> {e1:.2f}, {pl['thread_label']}x{pl['length_mm']:g} -> x{plan['length_mm']:g}, engaged {plan['engagement_mm']:g}"
                f" of {pl['reference_engagement_mm']:g}, tip margin {plan['tip_margin_mm']:g}")
            break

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
    man["parts"] = list(rows.values())
    man["composed_from_components"] = {c: PARTS.current(c, "final", PARTS.index(c))["version"] for c in PARTS.COMPONENTS}
    return man


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT))
    a_ = ap.parse_args(); t0 = time.time()
    man_ = compose()
    Path(a_.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a_.out).write_text(json.dumps(man_) + "\n")
    print(f"wrote {a_.out}: {len(man_['parts'])} parts, {len(man_['composed_from_components'])} components, {time.time() - t0:.0f} s")
