"""RS05 body: do the power boards, the bus adapters and the tenth cell go into torso and head where power_layout.py puts them (T-areh8f)?

Measured on today's body (.cache/work/body-rs05/manifest.json, APE0_LEGS=rs05) with main's two carriers out (OUT) and, once they are in the body, the RS05
carriers and their hardware in: mesh overlaps and sampled distances of every board, plug and the cell to the fixed torso parts, to the moving
parts at every pose of the hips, shoulders and neck over their declared ranges, and to each other; and what stands in the straight way of
each from the open side (front shell off, or back shell off). The three boards in the head the same way, against the head's own parts and the
neck, seen from the head; they go in on the fan unit, on the bench.

    .venv/bin/python -B robot/electronics/power/rs05_fit.py            # prints, writes rs05-fit.json"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / p) for p in ("robot/body/checks", "robot/body", "robot/body/bom", "robot/body/rs05-torso")]
import bodylib as BL  # noqa: E402
import power_layout as PL  # noqa: E402

import definitions  # noqa: E402

MANIFEST = definitions.manifest_for("rs05")
RECORD = ROOT / "robot/electronics/power/rs05-fit.json"
SHELLS = ("pelvis_core_front", "pelvis_core_back")
# what comes off with each half of the core shell: out of the way of everything that goes in from that side
WITH_SHELL = dict(front=("pelvis_core_front", "ape_body_shell__chest_indicator"), rear=("pelvis_core_back",))
from components.rs05_torso import HEAD_OUT, MAIN_OUT  # noqa: E402
OWN = "power_carrier_"                 # the RS05 carriers' parts (robot/body/rs05-torso)


def load_body():
    body = BL.Body(json.loads((ROOT / MANIFEST).read_text()))
    from core import declare_ranges
    declare_ranges(body)
    return body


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


def items(body):
    """{name: mesh} of everything placed: the layout's solids, main's IMU and ADC boards at their places."""
    out = PL.solids()
    layout = {p["name"]: p for p in json.loads((ROOT / "robot/body/skeleton/body-layout.json").read_text())["parts"]}
    for n in PL.MAKER:
        out[n] = BL.load_mesh(layout[n]["mesh"]).copy().apply_transform(PL.maker_T(n))
    return out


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
    boxes = {n: BL.Prepped(m) for n, m in placements.items()}
    identity = np.eye(4)
    out = {}
    for name, box in boxes.items():
        pts = box.tree.data
        b = box.bounds
        corners = np.array([[b[i][0], b[j][1], b[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        overlaps, unmeasured, nearest = {}, {}, {}
        pairs = {
            "fixed": ((n, None, identity, prepared(n)) for n in fixed_names),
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


def way_in(name, box, side, obstacles):
    """{part: mm3} standing in the straight way of a box from the open side (its outline 0.3 mm in, from its middle depth outward)."""
    lo, hi = box.bounds.copy()
    lo, hi = lo + [0.3, 0, 0.3], hi - [0.3, 0, 0.3]
    mid = 0.5 * (lo[1] + hi[1])
    lo[1], hi[1] = (-70.0, mid) if side == "front" else (mid, 75.0)
    prism = BL.Prepped(trimesh.creation.box(bounds=[lo, hi]))
    hits = {}
    for n, p in obstacles.items():
        if n == name or np.any(p.bounds[1] < lo) or np.any(p.bounds[0] > hi) or p.mf is None:
            continue
        v = float((prism.mf ^ p.mf).volume())
        if v > 0.05:
            hits[n] = round(v, 2)
    return hits


class HeadFrame:
    """The body seen from the head: every link's pose relative to the head's at the same joint values."""

    def __init__(self, body):
        self.body, self.parts = body, body.parts

    def link_T(self, link, q):
        return np.linalg.inv(self.body.link_T("head", q)) @ self.body.link_T(link, q)

    def mesh(self, n):
        return self.body.mesh(n)


def neck_set(body):
    ny_lo, ny_hi = body.joints["neck_yaw"]["range_deg"]
    np_lo, np_hi = body.joints["neck_pitch"]["range_deg"]
    links = {"torso"} | {j["child"] for j in body.joints.values() if j["name"].startswith("neck") and j["child"] != "head"}
    yaws = np.unique(np.r_[np.arange(ny_lo, ny_hi, 15.0), ny_hi, 0.0])
    pitches = np.unique(np.r_[np.arange(np_lo, np_hi, 6.0), np_hi, 0.0])
    return [("neck yaw x pitch, from the head", links, [{"neck_yaw": float(a), "neck_pitch": float(b)} for a in yaws for b in pitches])]


def main():
    t0, body = time.time(), load_body()
    placed = items(body)
    inside = {n: m for n, m in placed.items() if n not in PL.HEAD}
    fixed = [n for n, p in body.parts.items() if p["owning_link"] == "torso" and n not in placed and not n.startswith(MAIN_OUT)]
    check = exact(body, inside, fixed, limb_sets(body))
    side = {n: "front" if n == PL.CELL["name"] else PL.PLACES.get(n, {}).get("side", "rear") for n in inside}
    prep = {n: BL.Prepped(body.mesh(n)) for n in fixed if n not in SHELLS and (not n.startswith(OWN) or n.endswith(("_front", "_rear")))}
    asm = {n: BL.Prepped(body.mesh(n)) for n, p in body.parts.items() if p["owning_link"] != "torso" and p["bounds_mm"][0][2] < 400 and p["bounds_mm"][1][2] > 262
           and p["bounds_mm"][0][0] < 70 and p["bounds_mm"][1][0] > -70}
    boxes = {n: BL.Prepped(m) for n, m in inside.items()}
    for n, e in check.items():
        off = WITH_SHELL[side[n]]
        e["in_its_way"] = way_in(n, boxes[n], side[n], {k: v for k, v in {**prep, **asm, **boxes}.items() if not k.startswith(off)})
    head = [n for n, p in body.parts.items() if p["owning_link"] == "head" and n not in placed and not n.startswith(HEAD_OUT)]
    check |= exact(HeadFrame(body), {n: placed[n] for n in PL.HEAD}, head, neck_set(body))
    for n, e in check.items():
        own = {k: v for k, v in e["overlap_by_part"].get("fixed", {}).items() if k.startswith(OWN) and n in k}      # its own screws, through its holes
        others = {k: round(v["mm3"], 2) for g in e["overlap_by_part"].values() for k, v in g.items() if k not in own}
        near = e["nearest_fixed"] or {}
        print(f"{n:26s} overlaps {others or 'none'}{' unmeasured ' + str(sorted({k for g in e['overlap_unmeasured'].values() for k in g})) if e['overlap_unmeasured'] else ''}; "
              f"nearest fixed {near}, moving {e['nearest_moving']}, placed {e['nearest_placed_mm']}; in its way {e.get('in_its_way') or 'nothing'}", flush=True)
    RECORD.write_text(json.dumps(dict(schema="ape0.power.rs05-fit.v2", task="T-6857fs, T-areh8f", decision="M-radak2 (10S1P P50B, one pack)", method=__doc__.split("\n\n")[1].strip(),
                                      layout="robot/body/rs05-torso/power_layout.py", clearance_aimed_mm=dict(fixed=1.0, moving=2.0),
                                      limitations=["Boards are boxes: the PCB over its outline, its parts in from the edge and out of the corners; wires and plugs' mates are not modelled.",
                                                   "Sampled joint angles; the shells' own way on is not checked here."],
                                      check=check, seconds=round(time.time() - t0)), indent=1) + "\n")


if __name__ == "__main__":
    main()
