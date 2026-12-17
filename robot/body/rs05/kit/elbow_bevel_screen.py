"""Measure of the turned elbow (owner idea 2026-12-11, T-x4drek; locked in for the RS05 body 2026-12-16): the elbow RS05
turned 90 deg so its axis runs down the upper arm, driving the elbow through a stock 1:1 steel bevel pair.

    .venv/bin/python -B robot/body/rs05/kit/elbow_bevel_screen.py measure
    .venv/bin/python -B robot/body/rs05/kit/elbow_bevel_screen.py paths

`paths` samples the gear and assembled K3 meshes during insertion and writes "assembly_paths" into elbow-bevel.json.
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
from bodylib import load_mesh  # noqa: E402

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
    # J2 with the drum slides onto J3 from the medial side (it comes in from +x): J2 and the drum's top against J3, the yaw
    # servo's case and horn, every 2 mm of the last 40; then the lock screw (the back screw at -45 deg) is driven from above
    fixed = [mesh("R_upper_arm_yaw_adapter"), mesh("upper__R_yaw_STS3250_case"), mesh("upper__R_yaw_STS3250_horn")]
    drum = mesh("R_elbow_RS05")
    Jm = np.vstack([fill(mesh("R_upper_arm_elbow_bevel"), 0.5), (lambda d: d[d[:, 2] > d[:, 2].max() - 6.0])(fill(drum, 0.6))])
    j_slide = {f"{x:g}": shared(Jm + [x, 0, 0], fixed, 0.125) for x in np.arange(0.0, 40.01, 2.0)}
    heads = []
    for n in sorted(n for n in by if n.startswith("R_upper_arm_elbow_bevel_screw_")):
        m = mesh(n)
        heads.append((n, m.bounds[1][2], m.bounds.mean(0)))
    j_driver = {}
    for n, ztop, c in heads:
        orig = np.array([[c[0] + 1.2 * np.cos(q), c[1] + 1.2 * np.sin(q), ztop + 0.05] for q in np.linspace(0, 2 * np.pi, 13)[:-1]] + [[c[0], c[1], ztop + 0.05]])
        free = 60.0
        for m in fixed:
            loc, _, _ = m.ray.intersects_location(orig, np.tile([0, 0, 1.0], (len(orig), 1)))
            if len(loc):
                free = min(free, float((loc[:, 2] - ztop).min()))
        j_driver[n] = round(free, 1)
    f = Path(__file__).with_name("elbow-bevel.json")
    out = json.loads(f.read_text()) if f.exists() else {}
    out["j_assembly"] = dict(scope="J3 on the horn (its 4 screws and the centre screw from below, nothing under it yet); J2 on "
                             "the drum (its back screws from above, nothing over it yet); then J2 with the drum slid in from +x "
                             "onto J3 under the yaw servo, and the lock screw driven from above with the servo in place",
                             j2_slide_by_x_mm3=j_slide, driver_free_above_head_mm_with_servo=j_driver)
    out["assembly_paths"] = dict(scope="Right side, sampled gear drop and slide and K3 rise and slide.",
                                 gear_drop_mm=G["gear_drop"], gear_drop_by_height_mm3=drop, gear_slide_by_x_mm3=slide,
                                 k3_rise_by_depth_mm3=rise, k3_slide_by_x_mm3=engage,
                                 worst_mm3=max(max(leg.values()) for leg in (drop, slide, rise, engage)))
    f.write_text(json.dumps(out, indent=1) + "\n")
    print("J2 slide", max(j_slide.values()), "drivers from above", j_driver)
    print(out["assembly_paths"]["worst_mm3"], "gear drop", max(drop.values()), "gear slide", max(slide.values()),
          "K3 rise", max(rise.values()), "K3 slide", max(engage.values()))


if __name__ == "__main__":
    paths() if sys.argv[1:] == ["paths"] else measure()
