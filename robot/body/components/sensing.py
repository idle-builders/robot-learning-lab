"""Foot sensing components on the skeleton (docs/research/build-and-landing.md "A different paradigm").

The three foot-sensing builders (robot/electronics/sensing/) read no other section: each places its parts from the
contact coupon (foot-contact-coupon.json) in the STEP frame of the sensor studies, and the body places each STEP by its
`native_step_offset_mm`. That offset is the one thing they need from the body: `extract` writes it per part into the
sensing skeleton (robot/body/skeleton/sensing.json), and `build` moves the builder's solids by it, so the parts land where
the body has them. The builders run unchanged (their byte-identical STEP writing is not used here).

Components (R and L both built by the builder: the sensor is a bought part and is never mirrored):
  sensing.sensors    fsr_sensors.py, R/L_<site>_sensor (the manufacturer FSR 402 STEP placed per site)
  sensing.backings   fsr_backings.py, R/L_<site>_backing and R/L_<site>_bond
  sensing.pucks      fsr_pucks.py, R/L_<site>_actuator_v17
Levels: no fillets or rounding in these builders, so draft and final build the same solids (final adds the STEPs)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SENSING = ROOT / "robot/electronics/sensing"
for p in (SENSING, ROOT / "robot/body/bom"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

SOURCES = ["robot/electronics/sensing"]
SKELETON = ROOT / "robot/body/skeleton/sensing.json"
COMPONENTS = {
    "sensing.sensors": "fsr_sensors",
    "sensing.backings": "fsr_backings",
    "sensing.pucks": "fsr_pucks",
}
STEP_DIRS = ("artifacts/cove50-sensor-integration/v4/parts/", "artifacts/cove50-sensor-integration/v17/parts/")


def skeleton_of(component: str) -> Path:
    return SKELETON


def extract() -> dict:
    """The sensing skeleton: per part the offset (mm, body frame) the selected body places its native STEP with."""
    import bom_config as config
    manifest = config.body_manifest()
    body = json.loads((ROOT / manifest).read_text())
    sites = [s["id"] for s in json.loads((SENSING / "foot-contact-coupon.json").read_text())["right_sites"]]
    names = {f"{side}_{site}_{kind}" for side in "RL" for site in sites for kind in ("sensor", "backing", "bond", "actuator_v17")}
    place = {p["name"]: [float(x) for x in p.get("native_step_offset_mm") or (0.0, 0.0, 0.0)]
             for p in body["parts"] if p["name"] in names and str(p.get("native_step") or "").startswith(STEP_DIRS)}
    if set(place) != names:
        raise SystemExit(f"sensing extract: {sorted(names - set(place))} not in {manifest} with a sensor-study STEP")
    sk = dict(schema="ape0-skeleton/0", section="sensing",
              note="Per part the translation (mm, body frame) from its builder's STEP frame to the body: the body manifest's "
                   "native_step_offset_mm. Extracted from today's body by robot/body/components/sensing.py extract; the sensing "
                   "components read only this.",
              source_manifest=manifest, step_offset_mm=dict(sorted(place.items())))
    SKELETON.parent.mkdir(parents=True, exist_ok=True)
    SKELETON.write_text(json.dumps(sk, indent=1) + "\n")
    return sk


def build(component: str, level: str) -> dict:
    """{part name: [solids]} in the body frame, R and L."""
    import importlib
    sk = json.loads(SKELETON.read_text())
    mod = importlib.import_module(COMPONENTS[component])          # only this component's builder
    shapes = {"fsr_sensors": lambda: mod.sensors(), "fsr_backings": lambda: mod.discs(), "fsr_pucks": lambda: mod.pucks()}[mod.__name__]()
    out = {}
    for name, shape in shapes.items():
        off = sk["step_offset_mm"][name]
        out[name] = [s.translate(tuple(off)) for s in shape.solids()]
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["extract"]:
        extract()
    else:
        sys.exit("usage: sensing.py extract")
