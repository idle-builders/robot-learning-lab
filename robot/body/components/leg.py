"""Leg components on the skeleton (docs/research/build-and-landing.md "A different paradigm"; recipe in README.md here).

Each leg builder reads the body in a few places; `extract` writes what it reads, once, into the leg skeleton files
(robot/body/skeleton/leg*.json) with the builder's own functions on today's body, and at build time the component's
module (robot/body/components/_leg_<builder>.py) replaces those functions with skeleton values and makes any read of the
source manifest raise. A leg component reads its skeleton file and its own code, never another section's outputs or the
whole-body manifest. One module and one skeleton file per builder, so an edit to one builder marks only its components.

Components (R built, L mirrored):
  leg.thigh        roll-flip Stage 4 (robot/body/leg/build_upper_hip_connectors.py), R/L_thigh_roll_flip + steel sleeves
  leg.pitch-roll   roll-flip Stage 5 (same builder), R/L_hip_pitch_to_roll_roll_flip + steel sleeves + shims
  leg.hip-yaw      robot/body/motor-refit/hip_yaw_screws.py, R/L_hip_yaw_to_pitch_combined + steel sleeves
  leg.shin-frame   robot/body/motor-refit/knee_shin_screws.py, then thigh_shell.py frame_pilots (the shin cover's
                   insert holes and front lips), R/L_shin_combined + steel sleeves
  leg.thigh-shell  robot/body/leg/thigh_shell.py build, R/L_thigh_shell_front / back (mesh)
  leg.shin-cover   robot/body/leg/thigh_shell.py shin-cover, R/L_shin_front / back_hard_cover (mesh)
Levels: draft (3D fillets and edge rounding skipped: the part's shape and interfaces, for layout and viewing; may be an
invalid solid) and final (today's builder unchanged). Not components: the bought hardware the generators place (the
STS3250 roll servo members, screws, nuts, washers)."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

SOURCES = ["robot/body/leg", "robot/body/motor-refit"]
# component -> (module, stage, skeleton file)
_MAP = {
    "leg.thigh": ("_leg_roll_flip", "stage4", "leg.json"),
    "leg.pitch-roll": ("_leg_roll_flip", "stage5", "leg.json"),
    "leg.hip-yaw": ("_leg_hip_yaw", "hip_yaw", "leg-hip-yaw.json"),
    "leg.shin-frame": ("_leg_shin", "shin_frame", "leg-shin.json"),
    "leg.thigh-shell": ("_leg_shell", "thigh_shell", "leg-shell.json"),
    "leg.shin-cover": ("_leg_shell", "shin_cover", "leg-shell.json"),
}
COMPONENTS = {c: s for c, (_, s, _) in _MAP.items()}


def skeleton_of(component: str) -> Path:
    return ROOT / "robot/body/skeleton" / _MAP[component][2]


def build(component: str, level: str) -> dict:
    """{part name: [build123d solids] | trimesh} for the component, R and L."""
    mod, stage, _ = _MAP[component]
    return importlib.import_module(mod).build(stage, level)


def extract(*modules):
    """Write the skeleton file of each builder module (all when none given) from today's body."""
    for mod in modules or dict.fromkeys(m for m, _, _ in _MAP.values()):
        importlib.import_module(mod).extract()


if __name__ == "__main__":
    if sys.argv[1:2] == ["extract"]:
        extract(*sys.argv[2:])
    else:
        sys.exit("usage: leg.py extract [_leg_<builder> ...]")
