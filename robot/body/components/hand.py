"""Hand components on the skeleton (docs/research/build-and-landing.md "A different paradigm").

The hand builder (robot/body/hand/hand.py, drive_layout.py) reads the rest of the body in one place: stage 4's wrist block
mesh, whose floor outline is the wrist piece's pocket (stage4_outline). `extract` writes that outline once into the hand
skeleton (robot/body/skeleton/hand.json); `install` makes the builder take it from there, and reading the wrist block mesh
then fails loudly. Everything else the hand places comes from its own constants, drive_layout.py, the hardware set and the
supplier ST3215 STEP.

Components (R built, L the x mirror, as hand.py build), each a group of today's parts with the hardware that sits in them:
  hand.palm      R/L_palm_lower, R/L_palm_paw and their steel sleeves, the MCP pins, the paw's M2 screws and nuts, the
                 digit lines across the palm cavity (the palm's shape decides where all of these sit)
  hand.fingers   the front and back finger phalanges, their PIP pins and the four finger springs
  hand.thumb     the thumb phalanges, its IP pin and its two springs
  hand.bars      the whiffletree bars, the bar pin and the main line's pins A and B
  hand.spool     the spool on the servo horn, its M3 screw, sleeve and dowels
  hand.servo     the ST3215 members (case, horn, idler, shaft) as the meshes hand.py makes of the supplier STEP, and the eight
                 M2 case screws (the members' native STEPs stay with hand.py build: the case's exterior solids overlap, so
                 as solids they are not the part's shape)
Levels: the hand is mesh booleans (Manifold) with no fillets, so draft and final build the same meshes."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for p in ("robot/body/hand", "robot/body", "robot/body/bom"):
    if str(ROOT / p) not in sys.path:
        sys.path.insert(0, str(ROOT / p))

SOURCES = ["robot/body/hand"]
SKELETON = ROOT / "robot/body/skeleton/hand.json"
COMPONENTS = {
    "hand.palm": "palm",
    "hand.fingers": "fingers",
    "hand.thumb": "thumb",
    "hand.bars": "bars",
    "hand.spool": "spool",
    "hand.servo": "servo",
}


def skeleton_of(component: str) -> Path:
    return SKELETON


def builder():
    """robot/body/hand/hand.py, loaded as `hand_builder` (this module is `hand` to parts.py)."""
    import importlib.util
    if "hand_builder" not in sys.modules:
        spec = importlib.util.spec_from_file_location("hand_builder", ROOT / "robot/body/hand/hand.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["hand_builder"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["hand_builder"]


def _outline_rows(geom) -> list:
    return [dict(exterior=[list(map(float, c)) for c in g.exterior.coords],
                 interiors=[[list(map(float, c)) for c in r.coords] for r in g.interiors])
            for g in getattr(geom, "geoms", [geom])]


def _outline(rows):
    from shapely.geometry import MultiPolygon, Polygon
    polys = [Polygon(r["exterior"], r["interiors"]) for r in rows]
    return polys[0] if len(polys) == 1 else MultiPolygon(polys)


def extract() -> dict:
    """The hand skeleton: stage 4's floor outline (hand.py stage4_outline on today's wrist block mesh)."""
    import bom_config as config
    H = builder()
    sk = dict(schema="ape0-skeleton/0", section="hand",
              note="Frame: body frame (+x R side, -y face, +z up), mm, right hand; L = mirror x. stage4_outline: the wrist "
                   "block's floor outline between the wrist face and the hand's top (x, y polygons), cut from "
                   f"{H.STAGE4_MESH}. Extracted by robot/body/components/hand.py extract; the hand components read only this.",
              source_manifest=config.body_manifest(), stage4_outline=_outline_rows(H.stage4_outline()))
    SKELETON.parent.mkdir(parents=True, exist_ok=True)
    SKELETON.write_text(json.dumps(sk, indent=1) + "\n")
    return sk


class _NoMesh(type(ROOT)):
    def open(self, *a, **k):
        raise RuntimeError("hand component read the wrist block mesh: add what it needs to the hand skeleton")


def install():
    H = builder()
    sk = json.loads(SKELETON.read_text())
    H.stage4_outline = lambda: _outline(sk["stage4_outline"])
    H.STAGE4_MESH = _NoMesh(str(ROOT / H.STAGE4_MESH))
    return H


def _mesh(H, m):
    """A manifold as the part mesh hand.py saves (its npz: float64 vertices, int64 faces)."""
    import trimesh
    t = H.tm(m)
    return trimesh.Trimesh(np.asarray(t.vertices, np.float64), np.asarray(t.faces, np.int64), process=False)


def _springs(H, which):
    out = {}
    for jn, (spec, key, k, parent, _, y) in H.JOINTS.items():
        if not jn.startswith(which):
            continue
        P = H.chain_frames(spec, H.OPEN[key])[k][1]
        ri, ro, cl = H.SPRING_COIL[spec["pin_d"][k]]
        out[f"R_hand_spring_{jn}"] = (H.ycyl(P[0], P[2], y - cl / 2, y + cl / 2, ro, 32) -
                                      H.ycyl(P[0], P[2], y - cl / 2 - 1, y + cl / 2 + 1, ri, 32))
    return out


def _parts(H, stage):
    """{R part name: manifold} as hand.py build names and makes them."""
    R = {}
    if stage == "palm":
        palm = H.build_palm()
        lower_sl, paw_sl = H.sleeves(palm)
        R["R_palm_lower"], R["R_palm_lower_steel_sleeves"] = palm["palm_lower"], lower_sl
        R["R_palm_paw"], R["R_palm_paw_steel_sleeves"] = palm["paw"], paw_sl
        R.update({f"R_hand_{n}": m for n, (m, _spec, _) in H.pin_solids(palm).items()})
        R.update({f"R_hand_{n}": m for n, m in H.screw_solids(palm).items()})
        line = None
        for a, b in H.line_paths(palm).values():
            seg = H.cyl(a, b, H.LINE_D / 2, 12)
            line = seg if line is None else line + seg
        R["R_hand_line"] = line
    elif stage in ("fingers", "thumb"):
        R.update({f"R_{n}": m for n, m in H.fingers().items() if n.startswith(stage[:-1] if stage == "fingers" else stage)})
        R.update({f"R_hand_{n}": m for n, (m, _spec) in H.pip_pins().items() if (n.startswith("pin_thumb") == (stage == "thumb"))})
        R.update(_springs(H, "finger" if stage == "fingers" else "thumb"))
    elif stage == "bars":
        b2, b1, _ = H.bars(0.0)
        R["R_hand_bar2"], R["R_hand_bar1"], R["R_hand_bar_pin"] = b2, b1, H.bar_pin(0.0)[0]
        R.update({f"R_hand_{n}": m for n, (m, _spec) in H.line_pins().items()})
    elif stage == "spool":
        R["R_hand_spool"] = H.spool()
        R.update({f"R_hand_{n}": m for n, (m, _spec) in H.spool_hardware().items()})
    elif stage == "servo":
        R.update({f"R_hand_ST3215_{k}": m for k, m in H.servo_members().items()})
        R.update({f"R_hand_{n}": m for n, (m, _spec, _) in H.case_screws().items()})
    return R


def build(component: str, level: str) -> dict:
    """{part name: trimesh | [solids]} for the component, R and L."""
    stage = COMPONENTS[component]
    H = install()
    out = {}
    for n, m in _parts(H, stage).items():
        out[n] = _mesh(H, m)
        out["L_" + n[2:]] = _mesh(H, H.mirror_x(m))
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["extract"]:
        extract()
    else:
        sys.exit("usage: hand.py extract")
