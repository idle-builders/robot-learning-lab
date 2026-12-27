"""Where the RS05 leg's actuators sit, and every terminal its printed parts screw to (docs/design/design-kit-rs05.md section 3).

The one source of the RS05 leg's layout: the connectors, the shells, the placed motors and the body's overlay read it.
Right side, body frame (+x R side, -y face, +z up), mm; the left leg is the x mirror. RS05 terminals come from
robot/actuators/interfaces/standard-parts.json. The drums' left cases are real motors, not mirrored ones: `socket_deg` gives
each side's own clocking, chosen so that both sides' back holes land on the mirrored places."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DEFS = ROOT / "robot/actuators/interfaces/standard-parts.json"

FACE, BACK, CASE_R, CASE_CLEAR_R = 30.5, -13.5, 23.0, 23.7     # RS05 local z of the output and back faces; a housing detail reaches r 23.58
FLANGE_R, RING_R0 = 15.0, 17.5                                 # output flange, inner edge of the housing ring in its plane
HALF = 0.5 * (FACE - BACK)

# joint -> axis (y, z), drum centre x, output direction along x, the cable socket's direction (deg from +y toward +z) on each
# side, a dowel's direction. The socket: 37 deg from a back hole on one side, 53 on the other, so the sides differ by 16.
DRUMS = {
    # 2.5 mm further out than the first RS05 leg: the yaw link's disc behind it is trimmed by the pelvis wall it swings past
    "hip_pitch": dict(axis=(2.0, 226.0), x=46.5, out=1, socket_deg=dict(R=-82.0, L=-98.0), dowel_deg=90.0),    # down, on the inner side of the thigh
    "knee": dict(axis=(4.0, 123.0), x=53.0, out=1, socket_deg=dict(R=154.0, L=138.0), dowel_deg=-90.0),       # to the front, up under the thigh's cheek
    # z 69 (main 61): the foot servo's case corner rises to z 42 at the foot's -20 deg roll, and the boot goes over it
    "ankle_pitch": dict(axis=(4.0, 69.0), x=53.0, out=-1, socket_deg=dict(R=42.0, L=58.0), dowel_deg=90.0),   # up to the back
}
SOCKET = dict(back=(4.7, 10.5), half_w=8.25, plug_r=34.0, plug_half_w=6.5)     # behind the back face, the opening's half width; a right-angle plug's
#                                                                 allowance outside the drum: to this radius, half width (the bought plug is 12.3 wide)

ROLL_DZ = -5.0                                                 # hip roll servo against main's body: its case turns under the hip drum
ROLL = dict(axis=(56.0, 185.0), horn_y=-11.6, idler_y=25.0, boss=(3.0, 25.8),
            front=[(66.25, 156.0), (45.75, 156.0)], front_y=-8.61, back=[(66.25, 152.24), (45.75, 152.24)], back_y=22.99,
            case_x=(43.64, 68.36), case_z=(149.89, 195.11), corner_r=16.0)
FOOT_TURN = np.array([54.5, -1.65])                            # the foot-roll servo turned 180 deg about the vertical here (owner 2026-12-09)
FOOT = dict(axis=(42.0, 19.0), horn_y=-21.3, idler_y=15.95, boss=(3.0, 16.5), case_x=(31.89, 77.11), case_z=(6.64, 31.36))
YAW = dict(axis=(59.0, 2.0), horn_z=274.75)
BOLT_R = 7.0                                                   # every servo horn and idler: 4 x M3 on dia 14

# what the torso leaves over the yaw link (r from the yaw axis, z), measured on main's body 2026-12-26 at every angle: pelvis
# core, chassis yaw mount
YAW_FLOOR = [(12.3, 266.8), (18.0, 266.8), (18.0, 254.8), (20.0, 254.8), (28.0, 253.2), (36.0, 251.7), (44.0, 249.9), (47.0, 249.0)]

# where the shells screw to the connectors: M2 x 3 brass inserts, their place on the connector's face by the way they look
SHELL_SITES = {
    "thigh": dict(front=[(56.0, -14.82, 154.5), (36.5, -14.82, 156.5)], back=[(56.0, 29.2, 162.3), (36.5, 29.2, 162.3)]),
    "shin": dict(front=[(42.0, -15.5, 95.8), (68.0, -15.5, 95.8)], out=[(82.0, 14.0, 96.0)]),
    "hip_yaw": dict(front=[(39.0, -25.0, 245.0)], back=[(42.0, 29.0, 243.0)]),
}
SITE_DIR = dict(front=(0.0, -1.0, 0.0), back=(0.0, 1.0, 0.0), out=(1.0, 0.0, 0.0))


# the shells, by main's part names: the link they ride on, the connector and faces they screw to, screws into another shell besides
SHELLS = {
    "hip_cheek_shell": dict(link="yaw_link", stage="hip_yaw", faces=("front", "back"), tab=0),
    "thigh_shell_front": dict(link="roll_link", stage="thigh", faces=("front",), tab=0),
    "thigh_shell_back": dict(link="roll_link", stage="thigh", faces=("back",), tab=0),
    "shin_front_hard_cover": dict(link="shin", stage="shin", faces=("front",), tab=0),
    "shin_back_hard_cover": dict(link="shin", stage="shin", faces=("out",), tab=1),
}
RIB = dict(x=(47.0, 60.0), t=1.6, y=-15.5, z=(125.5, 138.0), gap=0.15)      # the thigh front's fall ribs: curved to the knee drum + `gap`, capped at y so the top doesn't taper to a knife edge in -y slices
CAP_RIB = dict(t=8.0, tip=4.0, neck_r=16.0, z=(250.9, 254.0), gap=0.15)     # the hip cap's, one, from its outer wall to the yaw link's neck at its widest; flat, the middle `tip` mm of it touch first: a fall on the hip
SHELL_TUBE, SHELL_SCREW = 3.0, 6.0                             # M2 set tube and screw under a shell's head; the tab's tube is 2


def shell_screws(shell):
    """Tube length per screw of a shell, in the order leg_shells.py makes them."""
    q = SHELLS[shell]
    return [SHELL_TUBE] * sum(len(SHELL_SITES[q["stage"]][f]) for f in q["faces"]) + [2.0] * q["tab"]


def shell_sites(stage, face=None):
    """[(point, outward direction)] of a connector's shell inserts."""
    return [(p, SITE_DIR[f]) for f, ps in SHELL_SITES.get(stage, {}).items() if face in (None, f) for p in ps]


JOINTS = {                                                     # origins that differ from main's body
    "hip_pitch": (46.5, 2.0, 226.0), "hip_roll": (56.0, -12.0, 185.0), "knee": (53.0, 4.0, 123.0),
    "ankle_pitch": (53.0, 4.0, 69.0), "ankle_roll": (42.0, -1.65, 19.0),
}


def az(deg):
    """Unit vector in the (y, z) plane at an angle from +y toward +z."""
    t = np.radians(deg)
    return np.array([np.cos(t), np.sin(t)])


@lru_cache(maxsize=1)
def rs05():
    return json.loads(DEFS.read_text())["motors"]["RS05"]


def drum_T(joint, member="case", side="R"):
    """4x4 from the RS05 STEP's frame to the body for the case (clocked by its socket, local -x) or the output (by a dowel, local -y)."""
    d = DRUMS[joint]
    s = 1.0 if side == "R" else -1.0
    a = np.array([s * d["out"], 0.0, 0.0])
    if member == "case":
        x = -np.array([0.0, *az(d["socket_deg"][side])])
        y = np.cross(a, x)
    else:
        y = -np.array([0.0, *az(d["dowel_deg"])])
        x = np.cross(y, a)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2] = x, y, a
    T[:3, 3] = np.array([s * d["x"], *d["axis"]]) - a * (0.5 * (FACE + BACK))
    return T


def faces(joint):
    """x of the output face and of the back face (right side)."""
    d = DRUMS[joint]
    return d["x"] + d["out"] * HALF, d["x"] - d["out"] * HALF


def terminals(joint, which, side="R"):
    """[(y, z)] of the drum's holes: which = 'output' (6 x M4), 'back' (4 x M3), 'ring' (8 x M3) or 'dowel' (3)."""
    T = drum_T(joint, "output" if which in ("output", "dowel") else "case", side)
    if which == "dowel":
        loc = [(-8.23, 4.75, FACE), (8.23, 4.75, FACE), (0.0, -9.5, FACE)]
    else:
        key = {"output": ("horn", "+z"), "back": ("case", "-z"), "ring": ("case", "+z")}[which]
        loc = [h["opening_mm"] for h in rs05()["mount_holes"] if (h["member"], h["face"]) == key]
    return [tuple(np.round((T @ np.array([*p, 1.0]))[1:3], 4)) for p in loc]


def bolt4(c):
    """The 4 x M3 of a servo horn or idler about c (its own two axes)."""
    return [(c[0] + BOLT_R, c[1]), (c[0], c[1] + BOLT_R), (c[0] - BOLT_R, c[1]), (c[0], c[1] - BOLT_R)]


if __name__ == "__main__":
    for j in DRUMS:
        print(j, "output x, back x", faces(j))
        for w in ("output", "dowel", "back"):
            r, l = np.array(terminals(j, w)), np.array(terminals(j, w, "L"))
            off = np.linalg.norm(r[:, None] - l[None], axis=2).min(1).max()
            print("  ", w, r.round(2).tolist(), "left lies on the mirrored places within", round(float(off), 3), "mm")
