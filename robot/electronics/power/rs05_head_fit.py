"""RS05 body: fit the ROCK 4D's bus adapters and 5 V regulator in the head (T-qkhhnx).

Owner 2026-12-21 ("Move them to the head"): the ROCK 4D's bus adapters and 5 V regulator leave the torso, where they
left one board without room (rs05-fit.json, carriers_planned_*), and go next to the ROCK 4D they serve, as far as the
head has room (MOVED below). This measures whether the head has the room, on the head main declares today (the
same body rs05_fit.py composes: the RS05 manifest with main's ST3215 neck and head).

Method, with rs05_fit.py's voxel tools (1 mm, the same clearances):
  1. the room inside the head skin: enclosed in x and y on each z layer, less the head's parts (ROCK 4D, cameras,
     microphone, fan, heatsink, carriers) with 1 mm, less 2 mm round what the neck-yaw link sweeps through the head
     over the declared neck pitch range (the head moves about the neck; its own parts ride with it);
  2. each item mounted as on the torso carriers (rs05_fit.mounted: card guides on the long edges, a wire band on the
     short ones), placed largest first nearest the ROCK 4D, any orientation; the insertion path is checked only against
     the other items, because how the head skin opens and in which order its parts go in is not decided here;
  3. the exact check: mesh overlaps and sampled distances to the head's parts and to the neck-yaw link's parts at
     every sampled pitch.

    MUJOCO_GL=cgl .venv/bin/python -B robot/electronics/power/rs05_head_fit.py build     # record + render
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rs05_fit as F  # noqa: E402

RECORD = F.ROOT / "robot/electronics/power/rs05-head-fit.json"
# All five did not fit (2026-12-21: one CAN and one servo-bus adapter placed, the other pair and the 5 V regulator not).
# The head that the owner accepted on 2026-10-26 (M-f78pta) already makes the ROCK 4D's 5 V itself, with a Pololu 2851
# (D24V50F5) on the 12 V head feed, so the torso's D42V110F5 is dropped and that module goes in the head; the head
# takes one CAN and one servo-bus adapter, the other pair stays in the torso (rs05_fit.py carriers_final).
MOVED = ("CAN_R_CANable2", "TTL_R_Waveshare_adapter", "Reg_5V_head_D24V50F5")
HEAD_REG = dict(name="Reg_5V_head_D24V50F5", size_mm=[20.3, 17.8, 8.8], qty=1, kind="bought", group="boards",
                source="Pololu D24V50F5 (2851): 0.7 x 0.8 x 0.35 in (17.8 x 20.3 x 8.8 mm) without headers, 6-38 V in, "
                       "5 A typ, two M2 holes; www.pololu.com/product/2851/specs, read 2026-12-21; the accepted head's "
                       "local 5 V (M-f78pta)")
PITCH_STEP_DEG = 3.0


class HeadFrame:
    """The body seen from the head: every link's pose relative to the head's at the same joint values."""

    def __init__(self, body):
        self.body = body

    def __getattr__(self, name):
        return getattr(self.body, name)

    def link_T(self, link, q):
        return np.linalg.inv(self.body.link_T("head", q)) @ self.body.link_T(link, q)


def grid_for(bounds, pad=3.0):
    F.LO = np.floor(np.asarray(bounds[0], float) - pad)
    F.HI = np.ceil(np.asarray(bounds[1], float) + pad)
    F.SHAPE = tuple(np.ceil((F.HI - F.LO) / F.P).astype(int))


def build(args):
    t0 = time.time()
    man, body = F.load_body()
    parts = body.parts
    head = [n for n, p in parts.items() if p["owning_link"] == "head"]
    skins = [n for n in head if parts[n].get("role") == "body_shell"]
    inner = [n for n in head if n not in skins]
    b = np.array([parts[n]["bounds_mm"] for n in skins], float)
    grid_for([b[:, 0].min(0), b[:, 1].max(0)])
    F.SHELLS = tuple(skins)                       # the exact check measures against these as fixed parts

    wall = np.zeros(F.SHAPE, bool)
    for n in skins:
        F.mark(wall, F.solid_points(body.mesh(n), F.key(parts[n])))
    fixed = np.zeros(F.SHAPE, bool)
    hulls = {}
    for n in inner:
        m = body.mesh(n)
        if not m.is_watertight:          # an open maker mesh (the ROCK 4D) is filled as its convex hull, not its skin
            hulls[n] = m.convex_hull
            m = hulls[n]
        F.mark(fixed, F.solid_points(m, F.key(parts[n]) + ("-hull" if n in hulls else "")))

    J = body.joints
    lo, hi = J["neck_pitch"]["range_deg"]
    pitches = sorted(set(np.round(np.append(np.arange(lo, hi, PITCH_STEP_DEG), [hi, 0.0]), 1).tolist()))
    neck_links = {j["child"] for j in J.values() if j["name"].startswith("neck") and j["child"] != "head"}
    sets = [("neck pitch (neck-yaw link in the head frame)", neck_links, [{"neck_pitch": a} for a in pitches])]
    hf = HeadFrame(body)
    sw, per_set = F.swept(hf, sets)

    inside = F.enclosed(wall | fixed | sw) | (fixed & ~wall)
    free = inside & ~(F.dilate(fixed) | F.dilate(sw, F.CLEAR_MOVING) | F.dilate(wall))
    rock = np.asarray(parts["ROCK4D_official"]["bounds_mm"], float) if "ROCK4D_official" in parts else b.mean(0)
    target = [round(float(x), 1) for x in rock.mean(0)]
    items = [F.mounted(dict(it, target=target)) for it in F.ITEMS + [HEAD_REG] if it["name"] in MOVED]
    none = np.zeros(F.SHAPE, bool)
    placements, occ, placed = F.place_all(free.copy(), none, none, items)
    check = F.exact(hf, placements, inner, sets)
    # parts the mesh Booleans cannot measure (open meshes): overlap with their convex hull instead
    for r in placements:
        e = check.get(r["item"])
        if not e:
            continue
        hull_mm3 = {n: round(float(F.trimesh.boolean.intersection([F.item_mesh(r), hulls[n]], engine="manifold").volume), 2)
                    for n in e.get("overlap_unmeasured", {}).get("fixed", {}) if n in hulls}
        if hull_mm3:
            e["overlap_with_convex_hull_mm3"] = hull_mm3
    v = F.P ** 3 / 1000.0
    rec = dict(
        schema="ape0.power.rs05-head-fit.v1", task="T-qkhhnx",
        decision="owner 2026-12-21: the ROCK 4D's bus adapters and 5 V regulator move to the head",
        manifest=F.MANIFEST, manifest_sha256=hashlib.sha256((F.ROOT / F.MANIFEST).read_bytes()).hexdigest(),
        head_source=man["neck_source"], method=__doc__.split("\n\n")[2].strip(),
        limitations=["Insertion paths are checked only between the placed items: how the head skin opens and the order "
                     "its parts go in are not decided here.",
                     "Item sizes are maker envelopes plus the card-guide allowances; cables and connectors at the "
                     "adapters' USB ends are inside those allowances only as far as the wire band reaches."],
        voxel_mm=F.P, clearance_fixed_mm=F.CLEAR * F.P, clearance_moving_mm=F.CLEAR_MOVING * F.P,
        head_skin=skins, head_parts=inner, filled_as_convex_hull=sorted(hulls),
        neck_pitch_deg=dict(range=[lo, hi], samples=len(pitches)), swept_voxels=per_set,
        room_cm3=dict(enclosed=round(float(inside.sum()) * v, 1),
                      head_parts=round(float((inside & fixed).sum()) * v, 1),
                      free_with_clearances=round(float(free.sum()) * v, 1),
                      items_total=round(sum(float(np.prod(it["size_mm"])) for it in items) / 1000.0, 1),
                      free_after_placing=round(float((free & ~F.dilate(placed)).sum()) * v, 1)),
        mount=dict(guide_rail_mm=F.GUIDE_RAIL_MM, wire_band_mm=F.WIRE_BAND_MM),
        placements=placements, exact_check=check, not_placed=[r["item"] for r in placements if not r["placed"]],
        seconds=round(time.time() - t0, 1))
    RECORD.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(dict(room=rec["room_cm3"], not_placed=rec["not_placed"])))
    for r in placements:
        e = check.get(r["item"], {})
        print(r["item"], r.get("bounds_mm"), "fixed", e.get("nearest_fixed"), "moving", e.get("nearest_moving"),
              "overlap", e.get("overlap_fixed_mm3"), "hull overlap", e.get("overlap_with_convex_hull_mm3"))
    if not args.no_views:
        render(man, rec, args.size)


def render(man, rec, size):
    sys.path.insert(0, str(F.ROOT / "robot/actuators/rs05-fit"))
    import views as V
    parts = [p for p in man["parts"] if p["owning_link"] == "head"]
    mesh_dir = F.WORK / "head-boxes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    for r in rec["placements"]:
        if r["placed"]:
            f = mesh_dir / f"{r['item']}.stl"
            F.item_mesh(r).export(f)
            parts.append(dict(name=r["item"], owning_link="head", mesh=str(f.relative_to(F.ROOT)),
                              bounds_mm=r["bounds_mm"], role="power_fit_box", rs05_new=True))
    out = F.WORK / "head-fit.png"
    V.render(dict(man, parts=parts), out, None, "clear", "[[0,0,0.45],0.32]", {}, size)
    print("render", out.relative_to(F.ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build",))
    ap.add_argument("--no-views", action="store_true")
    ap.add_argument("--size", type=int, default=560)
    build(ap.parse_args())


if __name__ == "__main__":
    main()
