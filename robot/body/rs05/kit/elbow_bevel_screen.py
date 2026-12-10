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

    .venv/bin/python -B robot/body/rs05/kit/elbow_bevel_screen.py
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
GEAR = dict(part="Maedler 38551100", E=26.0, d=30.0, da=31.4, L=17.3, rated_Nm=6.3, pair_kg=0.112)
ADAPTER = 4.0          # output flange -> pinion hub (a disc with an 8 mm stub shaft, cross-pinned): the pinion hub's back
                       # face (dia 25) covers the RS05's M4 circle (r 12), so it cannot bolt to the flange directly
RS05_LEN = 44.0        # output face (local 30.5) to back face (-13.5)
PLATE = 4.0            # back face -> yaw horn (the kit's plate)
HORN_Z = 298.4         # the shoulder-yaw horn's lowest point (rig.shoulder_yaw)
DRUM_XY = (136.0, -3.0)  # the drum axis meets the elbow axis (y -3), under the arm's middle
EXTRA = [("adapter + stub shaft", 0.020), ("elbow shaft + 2 bearings", 0.020)]   # estimates (steel / aluminium)


def main():
    man = json.loads(MANIFEST.read_text())
    J = {j["name"]: j for j in man["joints"]}
    E = np.array(J["R_elbow"]["origin_world_mm"], float)
    need = GEAR["E"] + ADAPTER + RS05_LEN + PLATE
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

    def turned(drop):
        g = E - [0, 0, drop]
        out = []
        for n, l, m, c in rows:
            if n == "R_elbow_RS05":
                c = np.array([*DRUM_XY, g[2] + GEAR["E"] + ADAPTER + 0.5 * RS05_LEN])
            elif n == "R_elbow_RS05_output":
                c = np.array([*DRUM_XY, g[2] + GEAR["E"] + ADAPTER - 1.0])
            elif l == "R_forearm":
                c = c - [0, 0, drop]
            out.append((n, l, m, c))
        r = 0.5 * GEAR["d"] / np.sqrt(2.0) + 0.25 * GEAR["L"]
        out += [("pinion", None, 0.5 * GEAR["pair_kg"], np.array([*DRUM_XY, g[2] + r])),
                ("gear", None, 0.5 * GEAR["pair_kg"], np.array([DRUM_XY[0] + r, DRUM_XY[1], g[2]]))]
        out += [(n, None, m, np.array([*DRUM_XY, g[2] + GEAR["E"] + 0.5 * ADAPTER]) if "adapter" in n else g + [2.0, 0, 0])
                for n, m in EXTRA]
        return out

    cases = {"today": rows, "turned, elbow kept (does not fit)": turned(0.0)}
    for drop in sorted({round(need - room, 1), 14.0}):
        cases[f"turned, elbow {drop:g} mm lower"] = turned(drop)
    base = {a: inertia(a, rows) for a in ("R_shoulder_pitch", "R_shoulder_roll")}
    res = dict(gear=GEAR, stack_need_mm=need, room_mm=round(room, 1), short_by_mm=round(need - room, 1), cases={})
    for k, pts in cases.items():
        I = {a: inertia(a, pts) for a in base}
        res["cases"][k] = dict(mass_kg=round(sum(m for _, _, m, _ in pts), 3),
                               **{f"I_{a[2:]}_kgm2": round(v, 6) for a, v in I.items()},
                               **{f"I_{a[2:]}_vs_today": round(v / base[a], 3) for a, v in I.items()})
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
