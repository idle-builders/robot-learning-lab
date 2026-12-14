"""Screen of the turned elbow (owner idea 2026-12-11, T-x4drek): the elbow RS05 turned 90 deg so its axis runs down the
upper arm, driving the elbow through a stock 1:1 steel bevel pair. A paper screen on the RS05 body's manifest, before any
CAD: does the stack fit under the shoulder-yaw horn, and what does it do to the arm's mass and its inertia about the
shoulder axes?

Stack (mm, along the arm, from the elbow axis up): the bevel pair's mounting distance (apex to hub back face) + an
adapter from the RS05 output flange to the pinion hub + the RS05 (output face to back face) + a plate from the back face
to the shoulder-yaw horn, against the room from the elbow axis to the horn's lowest point (rig.shoulder_yaw).

Inertia: point masses at each right-arm part's centre of mass (parts with a declared mass: connectors, motor, screws,
sleeves; the covers carry none, so they are left out of every case alike), about the shoulder pitch and roll axes of
the manifest. The turned case moves the drum up the arm, adds the bevel pair, the adapter with its stub shaft and the
elbow shaft with two bearings, and lowers the elbow (and everything below it, the drum with it) by `drop`.

    .venv/bin/python -B robot/body/rs05/kit/elbow_bevel_screen.py            # the paper screen
    .venv/bin/python -B robot/body/rs05/kit/elbow_bevel_screen.py measure    # the built study against the RS05 body

`measure` reads main's body manifest, the RS05 body's and the turned-elbow study's (rs05_body.py with APE0_ELBOW_BEVEL=1) and writes
robot/body/rs05/kit/elbow-bevel.json: per manifest, the convex outline of every right-arm part (covers, motor,
connectors, gears) in horizontal sections at its own elbow axis and 12 / 23 mm above and below it (the elbow fit
study's measure, robot/actuators/rs05-fit/elbow_fit.py), the upper arm's outline at 45 mm above the elbow (through the
turned drum), and the arm's mass and point-mass inertia about the shoulder axes from the parts' declared masses.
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

MANIFEST = ROOT / "artifacts/robot/body/rs05/assembly-parts-rs05.json"
# Maedler 38551100 (maedler.de/Article/38551100, read 2026-12-11): spiral 1:1, m1, 20/20, d 30, da 31.4, hub ND 25 x NL 8.4,
# L 17.3, b 8, bore 8 H7, mounting distance E 26, admissible 6.3 N m, 112 g per pair, hubs soft (no keyway, no set screw)
GEAR = dict(part="Maedler 38551100", E=26.0, d=30.0, da=31.4, L=17.3, NL=8.4, ND=25.0, bore=8.0, rated_Nm=6.3, pair_kg=0.112)
STEEL = 7.85e-6        # kg/mm3
HUB_KG = np.pi * (0.25 * GEAR["ND"] ** 2 - 0.25 * GEAR["bore"] ** 2) * GEAR["NL"] * STEEL      # one soft hub, about 29 g
# the gear stage options: mounting distance used in the stack (apex -> the face the gear mounts by), adapter, pair mass
# and the extra parts (kg); "hubless" turns both soft hubs off (the teeth are induction hardened, hubs and bores soft) and
# screws each gear by its back face (3 x M3 tapped at r 6.5, inside the teeth's small end at r 9.3)
OPTIONS = {
    "stock hubs": dict(E=GEAR["E"], adapter=4.0, pair_kg=GEAR["pair_kg"],
                       extra=[("adapter + stub shaft", 0.020), ("elbow shaft + 2 bearings", 0.020)]),
    "hubs turned off": dict(E=GEAR["E"] - GEAR["NL"], adapter=4.0, pair_kg=GEAR["pair_kg"] - 2 * HUB_KG,
                            extra=[("adapter, 7075", 0.008), ("elbow shaft dia 8 x 30 + 2 x 688 bearings", 0.020)]),
}
RS05_LEN = 44.0        # output face (local 30.5) to back face (-13.5)
PLATE = 4.0            # back face -> yaw horn (the kit's plate)
HORN_Z = 298.4         # the shoulder-yaw horn's lowest point (rig.shoulder_yaw)
DRUM_XY = (136.0, -3.0)  # the drum axis meets the elbow axis (y -3), under the arm's middle


def main():
    man = json.loads(MANIFEST.read_text())
    J = {j["name"]: j for j in man["joints"]}
    E = np.array(J["R_elbow"]["origin_world_mm"], float)
    room = HORN_Z - E[2]
    rows = []
    for p in man["parts"]:
        if p["owning_link"] in ("R_upper_arm", "R_forearm") and p.get("mass_kg"):
            m = load_mesh(p["mesh"])
            c = (m.center_mass if m.is_watertight else m.bounds.mean(0)) + np.asarray(p.get("placement_offset_mm") or [0, 0, 0])
            rows.append((p["name"], p["owning_link"], float(p["mass_kg"]), c))

    def inertia(axis_j, pts):
        a = np.asarray(J[axis_j]["axis_world_neutral"], float)
        a /= np.linalg.norm(a)
        o = np.asarray(J[axis_j]["origin_world_mm"], float)
        return sum(m * float(np.sum(np.cross(c - o, a) ** 2)) for _, _, m, c in pts) * 1e-6

    def turned(o, drop):
        g = E - [0, 0, drop]
        stack0 = o["E"] + o["adapter"]
        out = []
        for n, l, m, c in rows:
            if n == "R_elbow_RS05":
                c = np.array([*DRUM_XY, g[2] + stack0 + 0.5 * RS05_LEN])
            elif n == "R_elbow_RS05_output":
                c = np.array([*DRUM_XY, g[2] + stack0 - 1.0])
            elif l == "R_forearm":
                c = c - [0, 0, drop]
            out.append((n, l, m, c))
        r = 0.5 * GEAR["d"] / np.sqrt(2.0) + 0.25 * GEAR["L"]
        out += [("pinion", None, 0.5 * o["pair_kg"], np.array([*DRUM_XY, g[2] + r])),
                ("gear", None, 0.5 * o["pair_kg"], np.array([DRUM_XY[0] + r, DRUM_XY[1], g[2]]))]
        out += [(n, None, m, np.array([*DRUM_XY, g[2] + o["E"] + 0.5 * o["adapter"]]) if "adapter" in n else g + [2.0, 0, 0])
                for n, m in o["extra"]]
        return out

    cases = {"today": rows}
    res = dict(gear=GEAR, hub_kg=round(HUB_KG, 4), room_mm=round(room, 1), options={}, cases={})
    for k, o in OPTIONS.items():
        need = o["E"] + o["adapter"] + RS05_LEN + PLATE
        drop = max(round(need - room, 1), 0.0)
        res["options"][k] = dict(stack_mm=round(need, 1), elbow_lower_mm=drop, gear_stage_kg=round(o["pair_kg"] + sum(m for _, m in o["extra"]), 3))
        cases[f"{k}, elbow {drop:g} mm lower"] = turned(o, drop)
    base = {a: inertia(a, rows) for a in ("R_shoulder_pitch", "R_shoulder_roll")}
    for k, pts in cases.items():
        I = {a: inertia(a, pts) for a in base}
        res["cases"][k] = dict(mass_kg=round(sum(m for _, _, m, _ in pts), 3),
                               **{f"I_{a[2:]}_kgm2": round(v, 6) for a, v in I.items()},
                               **{f"I_{a[2:]}_vs_today": round(v / base[a], 3) for a, v in I.items()})
    print(json.dumps(res, indent=1))


BEVEL_MANIFEST = ROOT / "artifacts/robot/body/rs05-bevel/assembly-parts-rs05.json"
MAIN_MANIFEST = ROOT / "artifacts/robot/body/hip-shell/hip-section/assembly-parts-pelvis-core.json"   # main's body (servo elbow)
LEVELS = (-23, -12, 0, 12, 23)
ARM = ("upper_arm", "forearm", "right_finger", "left_finger", "finger_front_proximal", "finger_front_distal", "finger_back_proximal",
       "finger_back_distal", "thumb_proximal", "thumb_distal")       # both hands: the twin-crawl and the paw (2026-12)


def measure():
    import trimesh
    from shapely.geometry import MultiPoint
    out = {}
    for tag, mf in (("main body", MAIN_MANIFEST), ("rs05 body", MANIFEST), ("turned elbow", BEVEL_MANIFEST)):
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
    b, t = out["rs05 body"], out["turned elbow"]
    out["turned vs rs05 body"] = dict(width_mm=round(t["elbow_width_max_mm"] - b["elbow_width_max_mm"], 1),
                                      depth_mm=round(t["elbow_depth_max_mm"] - b["elbow_depth_max_mm"], 1),
                                      mass_g=round(1e3 * (t["arm_mass_declared_kg"] - b["arm_mass_declared_kg"]), 1),
                                      I_shoulder_pitch=round(t["I_shoulder_pitch_kgm2"] / b["I_shoulder_pitch_kgm2"], 3),
                                      I_shoulder_roll=round(t["I_shoulder_roll_kgm2"] / b["I_shoulder_roll_kgm2"], 3))
    mn = out["main body"]
    out["turned vs main body"] = dict(width_mm=round(t["elbow_width_max_mm"] - mn["elbow_width_max_mm"], 1),
                                      depth_mm=round(t["elbow_depth_max_mm"] - mn["elbow_depth_max_mm"], 1))
    f = Path(__file__).with_name("elbow-bevel.json")
    f.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["turned vs rs05 body"]), {k: (v["elbow_width_max_mm"], v["elbow_depth_max_mm"]) for k, v in out.items() if "elbow_z" in v})


if __name__ == "__main__":
    measure() if sys.argv[1:] == ["measure"] else main()
