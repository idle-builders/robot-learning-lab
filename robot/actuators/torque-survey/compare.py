"""Scale-normalized comparison of torque-controllable actuators against the locked r5-tier3 set.

Reads rows from ../brick-survey/actuators.csv and prints a Markdown table:

    python3 robot/actuators/torque-survey/compare.py

The metrics are rough sizing aids, not a selection:
- torque ratio  = peak torque / (M * g * H/2): how strong a joint is for the body that has to carry it
- speed ratio   = no-load speed / sqrt(g / (H/2)): joint speed relative to the body's pendulum rate
- drop-in: all 22 servos replaced by this actuator on the same 50 cm frame (body mass = today's minus the servos plus
  22 of these; wiring, drivers and bigger brackets not counted), and the torque ratio on that heavier body.
- legs only: the 12 leg joints (hip pitch/roll/yaw, knee, ankle pitch/roll) get this actuator, arms and neck keep their
  servos. This is the realistic mix for heavy actuators.
"""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path

G = 9.81
BODY_MASS_KG = 4.4953  # robot/model/current-model.json motor_assignment.mass_kg
BODY_HEIGHT_M = 0.50  # cove50 target height
SERVO_MASS_KG = (6 * 124 + 10 * 74.5 + 6 * 55) / 1000  # r5-tier3 motor map, 22 joints
JOINTS = 22
LEG_JOINTS = 12
LEG_SERVO_MASS_KG = (6 * 124 + 2 * 74.5 + 4 * 55) / 1000  # fast-leg x6, hip roll x2, hip yaw + ankle roll x4
REFERENCE = "waveshare-st3025"  # knee/hip-pitch servo; sets the torque ratio to match

ROWS = [
    # current set, for reference
    "waveshare-st3025",
    "feetech-sts3250",
    "feetech-st3215-c047",
    # high-ratio servos with current modes
    "robotis-xm430-w210",
    "robotis-xm540-w150",
]
CSV_PATH = Path(__file__).resolve().parent.parent / "brick-survey" / "actuators.csv"
IDS_PATH = Path(__file__).resolve().parent / "ids.txt"


def num(text: str) -> float | None:
    m = re.search(r"-?\d+(?:\.\d+)?", text or "")
    return float(m.group()) if m else None


def torque_ratio(t: float, mass: float, height: float) -> float:
    return t / (mass * G * height / 2)


def speed_ratio(w: float, height: float) -> float:
    return w / math.sqrt(G / (height / 2))


def main() -> None:
    rows = {r["id"]: r for r in csv.DictReader(CSV_PATH.open())}
    ids = ROWS + [line.strip() for line in IDS_PATH.read_text().splitlines() if line.strip() and not line.startswith("#")]
    ref = rows[REFERENCE]
    k_ref = torque_ratio(num(ref["stall_torque_nm"]), BODY_MASS_KG, BODY_HEIGHT_M)

    print(f"Body: {BODY_MASS_KG:.2f} kg, {BODY_HEIGHT_M:.2f} m; servos {SERVO_MASS_KG:.2f} kg; "
          f"reference torque ratio {k_ref:.2f} ({REFERENCE})\n")
    print("| id | mass g | peak N m | speed rad/s | N m/kg | torque ratio @50 cm | speed ratio @50 cm "
          "| all-22 body kg | all-22 torque ratio | legs-only body kg | legs-only torque ratio | USD qty1 | USD x12 legs |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for i in ids:
        r = rows.get(i)
        if r is None:
            print(f"| {i} | missing row |" + " |" * 11)
            continue
        m = num(r["mass_g"])
        t = num(r["stall_torque_nm"])
        w = num(r["no_load_speed_rad_s"])
        p = num(r["best_unit_usd_qty1"])
        cells = [i, f"{m:.0f}" if m else "?", f"{t:.1f}" if t else "?", f"{w:.1f}" if w else "?"]
        cells.append(f"{t / (m / 1000):.0f}" if m and t else "?")
        cells.append(f"{torque_ratio(t, BODY_MASS_KG, BODY_HEIGHT_M):.2f}" if t else "?")
        cells.append(f"{speed_ratio(w, BODY_HEIGHT_M):.1f}" if w else "?")
        if m and t:
            body = BODY_MASS_KG - SERVO_MASS_KG + JOINTS * m / 1000
            legs = BODY_MASS_KG - LEG_SERVO_MASS_KG + LEG_JOINTS * m / 1000
            cells += [f"{body:.1f}", f"{torque_ratio(t, body, BODY_HEIGHT_M):.2f}",
                      f"{legs:.1f}", f"{torque_ratio(t, legs, BODY_HEIGHT_M):.2f}"]
        else:
            cells += ["?", "?", "?", "?"]
        cells += [f"{p:.0f}" if p else "?", f"{p * LEG_JOINTS:,.0f}" if p else "?"]
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
