"""Measure of the turned elbow (owner idea 2026-12-11, T-x4drek; locked in for the RS05 body 2026-12-16): the elbow RS05
turned 90 deg so its axis runs down the upper arm, driving the elbow through a stock 1:1 steel bevel pair.

    .venv/bin/python -B robot/body/rs05/kit/elbow_bevel_screen.py measure
    .venv/bin/python -B robot/body/rs05/kit/elbow_bevel_screen.py paths

`paths` writes "j_assembly" and "assembly_paths" into elbow-bevel.json. It measures the J2 slide onto J3
and the straight drivers at each fastening step, and samples the gear and assembled K3 meshes during insertion.
With the bearings seated, the gear drops through the hood gear_drop mm medial of its seat and slides out to it.
K3 rises through the slot 1.5 mm medial of its seat and slides its boss into the gear's bore. Each step estimates
overlap with L4, the bearings and, for K3, the seated gear, on a 0.5 / 0.6 mm grid.

`measure` reads the branch's source body manifest (STS3250 elbow, labelled "main body" in the output)
and the RS05 body's (rs05_body.py, the turned elbow) and writes
robot/body/rs05/kit/elbow-bevel.json: per manifest, the convex outline of every right-arm part (covers, motor,
connectors, gears) in horizontal sections at its own elbow axis and 12 / 23 mm above and below it (the elbow fit
study's measure, robot/actuators/rs05-fit/elbow_fit.py), the upper arm's outline at 45 mm above the elbow (through the
turned drum), and the arm's mass and point-mass inertia about the shoulder axes from the parts' declared masses.

The paper screen that came before the CAD (the stack under the shoulder-yaw horn, the mass and inertia of the turned
drum on the earlier RS05 elbow) and the measure against that earlier elbow are in Git history (commit 2a4c4c7).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
for d in ("robot/body", "robot/body/bom", "robot/body/checks"):
    sys.path.insert(0, str(ROOT / d))
from bodylib import load_mesh, to_mf  # noqa: E402

MANIFEST = ROOT / "artifacts/robot/body/rs05/assembly-parts-rs05.json"                       # the RS05 body, turned elbow
MAIN_MANIFEST = ROOT / "artifacts/robot/body/hip-shell/hip-section/assembly-parts-pelvis-core.json"   # branch source (servo elbow)
LEVELS = (-23, -12, 0, 12, 23)
ARM = ("upper_arm", "forearm", "right_finger", "left_finger", "finger_front_proximal", "finger_front_distal", "finger_back_proximal",
       "finger_back_distal", "thumb_proximal", "thumb_distal")       # both hands: the twin-crawl and the paw (2026-12)


def measure():
    import trimesh
    from shapely.geometry import MultiPoint
    out = {}
    for tag, mf in (("main body", MAIN_MANIFEST), ("rs05 body", MANIFEST)):
        man = json.loads(mf.read_text())
        J = {j["name"]: j for j in man["joints"]}
        ez = J["R_elbow"]["origin_world_mm"][2]
        parts = []
        for p in man["parts"]:
            if p["owning_link"] in {f"R_{l}" for l in ARM} and p.get("mesh"):
                m = load_mesh(p["mesh"])
                if p.get("placement_offset_mm"):
                    m.apply_translation(p["placement_offset_mm"])
                parts.append((p, m))
        arm = trimesh.util.concatenate([m for _, m in parts])

        def sec(z):
            s = arm.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
            b = MultiPoint([tuple(q) for q in np.vstack(s.discrete)[:, :2]]).convex_hull.bounds
            return dict(width_mm=round(b[2] - b[0], 1), depth_mm=round(b[3] - b[1], 1), x=[round(b[0], 1), round(b[2], 1)],
                        y=[round(b[1], 1), round(b[3], 1)])
        lv = {dz: sec(ez + dz) for dz in LEVELS}
        pts = []
        for p, m in parts:
            if p.get("mass_kg"):
                c = m.center_mass if m.is_watertight else m.bounds.mean(0)
                pts.append((float(p["mass_kg"]), c))

        def inertia(jn):
            a = np.asarray(J[jn]["axis_world_neutral"], float)
            a /= np.linalg.norm(a)
            o = np.asarray(J[jn]["origin_world_mm"], float)
            return sum(m * float(np.sum(np.cross(c - o, a) ** 2)) for m, c in pts) * 1e-6
        out[tag] = dict(elbow_z=round(ez, 2), levels=lv, elbow_width_max_mm=max(v["width_mm"] for v in lv.values()),
                        elbow_depth_max_mm=max(v["depth_mm"] for v in lv.values()), upper_arm_at_45=sec(ez + 45.0),
                        arm_mass_declared_kg=round(sum(m for m, _ in pts), 3),
                        I_shoulder_pitch_kgm2=round(inertia("R_shoulder_pitch"), 6), I_shoulder_roll_kgm2=round(inertia("R_shoulder_roll"), 6))
    t, mn = out["rs05 body"], out["main body"]
    out["rs05 vs main body"] = dict(width_mm=round(t["elbow_width_max_mm"] - mn["elbow_width_max_mm"], 1),
                                    depth_mm=round(t["elbow_depth_max_mm"] - mn["elbow_depth_max_mm"], 1),
                                    mass_g=round(1e3 * (t["arm_mass_declared_kg"] - mn["arm_mass_declared_kg"]), 1),
                                    I_shoulder_pitch=round(t["I_shoulder_pitch_kgm2"] / mn["I_shoulder_pitch_kgm2"], 3),
                                    I_shoulder_roll=round(t["I_shoulder_roll_kgm2"] / mn["I_shoulder_roll_kgm2"], 3))
    f = Path(__file__).with_name("elbow-bevel.json")
    f.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["rs05 vs main body"]), {k: (v["elbow_width_max_mm"], v["elbow_depth_max_mm"]) for k, v in out.items() if "elbow_z" in v})


def j_paths(mesh, by):
    """Measure the J2/J3 slide and straight drivers against the parts present at each step."""
    import patterns as PT
    import rig
    import trimesh

    j2, j3 = "R_upper_arm_elbow_bevel", "R_upper_arm_yaw_adapter"
    drum = "R_elbow_RS05"
    yaw = ["upper__R_yaw_STS3250_case", "upper__R_yaw_STS3250_horn", "upper__R_yaw_STS3250_shaft"]
    rocker = "upper__R_yaw_central_rocker_M3x6"
    j2_screws = sorted(n for n in by if n.startswith(f"{j2}_screw_"))
    j3_screws = sorted(n for n in by if n.startswith(f"{j3}_screw_"))
    j2_defs = PT.pair_J("J2")[0].screws
    lock_index = min(range(len(j2_defs)), key=lambda i: j2_defs[i]["p"][1])
    lock = j2_screws[lock_index]
    lock_def = j2_defs[lock_index]
    bench = [n for n in j2_screws if n != lock]
    moving = [j2, drum, *bench]
    fixed = [j3, *yaw, rocker, *j3_screws]
    meshes = {n: mesh(n) for n in moving + fixed + [lock]}
    solids = {n: to_mf(m) for n, m in meshes.items()}
    invalid = [n for n, solid in solids.items() if solid is None]
    if invalid:
        raise RuntimeError(f"J assembly requires closed meshes: {invalid}")
    lock_sleeve = min(mesh(f"{j2}_steel_sleeves").split(), key=lambda m: m.bounds.mean(0)[1])
    sleeve_solid = to_mf(lock_sleeve)
    offsets = np.arange(0., 44.01, 2.)
    slide = {
        f"{x:g}": round(sum((solids[m].translate((x, 0, 0)) ^ solids[n]).volume()
                             for m in moving for n in fixed), 3)
        for x in offsets
    }
    preinstalled_overlap = max((sleeve_solid.translate((x, 0, 0)) ^ solids[j3]).volume() for x in offsets)

    def driver(name, point, axis, obstacles):
        axis = np.asarray(axis) / np.linalg.norm(axis)
        head = point + ((meshes[name].vertices - point) @ axis).max() * axis
        # A 3 mm blade starts 0.05 mm beyond the head and reaches 60 mm.
        tube = trimesh.creation.cylinder(radius=1.5, sections=32,
                                        segment=[head + 0.05 * axis, head + 60 * axis])
        tool = to_mf(tube)
        return round(sum((tool ^ solids[n]).volume() for n in obstacles if n != name), 3)

    horn_tool = {n: driver(n, s["p"], s["out"], fixed)
                 for n, s in zip(j3_screws, PT.pair_J("J3")[0].screws, strict=True)}
    y = rig.shoulder_yaw()
    # the horn's centre screw goes in before J3 (J3 keeps only a pocket for its head)
    horn_tool[rocker] = driver(rocker, y.ax(y.face("horn")), y.a, yaw)
    drum_tool = {n: driver(n, s["p"], s["out"], moving)
                 for n, s in zip(j2_screws, j2_defs, strict=True) if n != lock}
    return dict(scope="Right side with covers off. The horn's centre screw, then J3 onto the horn and J2 onto the drum, "
                      "slide J2 in from +x, then insert the lock sleeve and screw from above. The slide samples "
                      "the printed parts, actuators and fitted screws. Sleeve overlap is screened separately for the lock sleeve.",
                j2_slide_by_x_mm3=slide,
                preinstalled_lock_sleeve_peak_overlap_mm3=round(preinstalled_overlap, 3),
                driver_blade_diameter_mm=3.0, driver_length_mm=60.0,
                horn_driver_overlap_mm3=horn_tool, drum_driver_overlap_mm3=drum_tool,
                lock_driver_overlap_mm3={lock: driver(lock, lock_def["p"], lock_def["out"], moving + fixed)})


def paths():
    sys.path.insert(0, str(ROOT / "robot/body/rs05/kit"))
    import rig
    man = json.loads(MANIFEST.read_text())
    by = {p["name"]: p for p in man["parts"]}

    def mesh(n):
        m = load_mesh(by[n]["mesh"]).copy()
        if by[n].get("placement_offset_mm"):
            m.apply_translation(by[n]["placement_offset_mm"])
        return m

    def fill(m, pitch):
        lo, hi = m.bounds
        g = np.stack(np.meshgrid(*[np.arange(lo[i], hi[i], pitch) for i in range(3)], indexing="ij"), -1).reshape(-1, 3)
        return g[m.contains(g)]
    gear, L4, k3 = mesh("R_elbow_bevel_gear"), mesh("R_elbow_gearbox"), mesh("R_forearm_elbow_bevel")
    walls = [L4, mesh("R_elbow_bevel_bearing_0"), mesh("R_elbow_bevel_bearing_1")]
    G = rig.GEARBOX

    def shared(Q, ms, v):
        return round(sum(int(m.contains(Q).sum()) for m in ms) * v, 1)
    V = fill(gear, 0.5)
    drop = {f"{dz:g}": shared(V + [-G["gear_drop"], 0, dz], walls, 0.125) for dz in np.arange(0.0, 40.01, 2.0)}
    slide = {f"{x:g}": shared(V + [x, 0, 0], walls, 0.125) for x in np.arange(-G["gear_drop"], 0.01, 1.0)}
    obstacles = walls + [gear]
    K = fill(k3, 0.6)
    # During both moves K3 stays at or below its seated height.
    K = K[K[:, 2] >= min(m.bounds[0, 2] for m in obstacles)]
    rise = {f"{dz:g}": shared(K + [-1.5, 0, -dz], obstacles, 0.216) for dz in np.arange(0.0, 36.01, 3.0)}
    engage = {f"{x:g}": shared(K + [x, 0, 0], obstacles, 0.216) for x in np.linspace(-1.5, 0.0, 7)}
    f = Path(__file__).with_name("elbow-bevel.json")
    out = json.loads(f.read_text()) if f.exists() else {}
    out["j_assembly"] = j_paths(mesh, by)
    out["assembly_paths"] = dict(scope="Right side, sampled gear drop and slide and K3 rise and slide.",
                                 gear_drop_mm=G["gear_drop"], gear_drop_by_height_mm3=drop, gear_slide_by_x_mm3=slide,
                                 k3_rise_by_depth_mm3=rise, k3_slide_by_x_mm3=engage,
                                 worst_mm3=max(max(leg.values()) for leg in (drop, slide, rise, engage)))
    f.write_text(json.dumps(out, indent=1) + "\n")
    print("J2/J3 assembly", out["j_assembly"])
    print(out["assembly_paths"]["worst_mm3"], "gear drop", max(drop.values()), "gear slide", max(slide.values()),
          "K3 rise", max(rise.values()), "K3 slide", max(engage.values()))


if __name__ == "__main__":
    paths() if sys.argv[1:] == ["paths"] else measure()
