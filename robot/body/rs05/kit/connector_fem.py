"""RS05 design kit: test-piece FEM of the connector patterns for one RobStride RS05 joint.

Each test piece is one link on one RS05 in a common local frame: joint axis = x through the origin, the output face (and
the housing-ring face) at x = 0, the back face at x = -44, case radius 23. The link runs down (-z) to an end block at
z -60..-70 whose bottom face is clamped (the rest of the robot). The actuator side is a rigid load patch (the RS05 is
aluminium): the bores of the bolts the pattern uses, the dowel holes, and for a two-sided output the idler-pin bore,
which may turn about the joint axis (a plain bearing: forces, no torque about the axis).

Patterns (docs/design/design-kit-rs05.md):
  output side (the driven link on the flange)
    out_plate      hub boss on the flange (6 x M4 + 3 dowels) and one 4 mm plate down the link (one-sided)
    out_plate6     the same with a 6 mm plate
    out_disc       flush disc: the plate is a r 26 disc (the shell's round cap) plus the link (shell-connector merge)
    out_u          two-sided U: out_plate plus an inner arm on an idler pin in the back cheek, joined at the link end
    out_disc_shell out_disc plus the shell's two side walls (2.1 mm, front and back of the link, below the drum) joined to
                   the plate: the flush disc and the shell as one channel (shell-connector merge carrying load)
  case side (the parent link on the case)
    case_back      a 4 mm plate on the back face (4 x M3 on dia 38.5) down the link (one-sided)
    case_back6     the same 6 mm
    case_ring      a 4 mm ring plate on the housing ring (8 x M3 on dia 41.5) down the link (one-sided, next to the output)
    case_u         two-sided U: back plate and ring plate joined at the link end
    case_back_shell case_back plus the shell's two side walls joined to it (as out_disc_shell)

Load cases (wrench on the actuator patch at the case centre (-22, 0, 0), N and N mm):
    stall          RS05 peak torque 5.5 N m about the axis
    landing        stall torque plus 160 N along the link (5.45 kg at 3 g on one leg)
    fall_side      160 N along the joint axis (a side fall onto the joint, 5.45 kg at 3 g)
    knock_fore     60 N fore-aft across the link

Writes robot/body/rs05/kit/connector-fem.json: per pattern its mass, width beyond the case, and per material and case
the p99 von Mises strength ratio, the p99 layer ratio (layers normal to x: every piece prints flat on its plate) and the
largest displacement. Measurements only.

    python3 infra/tools/memguard.py --timeout-s 3000 -- .venv/bin/python -B robot/body/rs05/kit/connector_fem.py [--only NAME ...]
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "robot/body"))
sys.path.insert(0, str(ROOT / "robot/body/checks"))
from design_kit import connector as KC  # noqa: E402

OUT = HERE / "connector-fem.json"
CANDIDATES = ROOT / "robot/actuators/interfaces/candidate-parts.json"
MATERIALS = ["Bambu PAHT-CF", "Bambu PETG-CF"]
DENSITY = {"Bambu PAHT-CF": 1.20e-3, "Bambu PETG-CF": 1.29e-3}   # g / mm3, solid (study values)

L_BACK = -44.0            # back face x
CASE_R = 23.0
RING_R0, RING_R1 = 17.5, 24.8
HUB_R = 14.5
CHEEK_T, PLATE_T, RUN = 3.0, 4.0, KC.RUN_CLEAR
PIN_R = 4.0
LINK_R = 15.5             # half width of the link plates (shin outer plate)
Z_END0, Z_END1 = -60.0, -70.0
ORIGIN = np.array([-22.0, 0.0, 0.0])
CASES = dict(stall=[0, 0, 0, 5500.0, 0, 0],
             landing=[0, 0, -160.0, 5500.0, 0, 0],
             fall_side=[160.0, 0, 0, 0, 0, 0],
             knock_fore=[0, 60.0, 0, 0, 0, 0])


def rs05_holes():
    """Hole axes in the test-piece frame (y, z) per kind, from the maker's STEP (candidate-parts.json).
    Local RS05 frame -> piece: x = lz - 30.5, y = ly, z = -lx (as rs05_body.drum_T)."""
    c = json.loads(CANDIDATES.read_text())["motors"]["RS05"]["mount_holes"]
    out = {}
    for kind, pre in (("front", "RS05.case+z"), ("back", "RS05.case-z"), ("horn", "RS05.horn+z")):
        out[kind] = [(h["opening_mm"][1], -h["opening_mm"][0]) for h in c if h["hole_id"].startswith(pre)]
    out["dowel"] = [(b, -a) for a, b in [(-8.23, 4.75), (8.23, 4.75), (0.0, -9.5)]]
    return out


H = rs05_holes()


# ------------------------------------------------------------------------------------------------ geometry
def disc(x0, x1, r, y=0.0, z=0.0):
    return KC.cyl((x0, y, z), (x1, y, z), r)


def plate(x0, x1, face):
    from build123d import Plane, Pos, extrude
    s = extrude(Plane.YZ.offset(x0) * face, amount=x1 - x0).solids()[0]
    lo = s.bounding_box().min.X
    return Pos(x0 - lo, 0, 0) * s if abs(lo - x0) > 1e-3 else s


def link_face(r=LINK_R, top_r=None):
    """The link outline in (y, z): a rounded bar from the axis down to the end block, its top a circle of top_r."""
    from build123d import Circle, Pos, Rectangle
    f = Pos(0, 0.5 * Z_END1) * Rectangle(2 * r, -Z_END1) + Circle(top_r or r)
    return KC.fillet_2d(f.clean().faces()[0], 3.0, r_inner=5.0)


def end_block(x0, x1):
    return KC.box(x0, x1, -LINK_R, LINK_R, Z_END1, Z_END0)


def bores(kind, x0, x1, r):
    return [KC.cyl((x0 - 1, y, z), (x1 + 1, y, z), r) for y, z in H[kind]]


def fuse(parts):
    return KC.largest(KC.boolean("fuse", parts[0], parts[1:]))


def cut(a, tools):
    return KC.largest(KC.boolean("cut", a, tools))


M4_R, M3_R, DOWEL_R = 2.2, KC.SLEEVES["M3"][0], 2.15
X_PLATE = CHEEK_T + RUN                  # the driven plate clears the case's ring cheek
X_INNER1 = L_BACK - CHEEK_T - 2.0 - RUN  # inner arm clears the back cheek and its pin boss


def out_side(plate_t=PLATE_T, top_r=HUB_R + 1.0, two_sided=False):
    x1 = X_PLATE + plate_t
    parts = [disc(0.0, X_PLATE, HUB_R), plate(X_PLATE, x1, link_face(top_r=top_r)), end_block(X_PLATE, x1)]
    tools = bores("horn", 0.0, x1, M4_R) + [KC.cyl((-1, y, z), (3.4, y, z), DOWEL_R) for y, z in H["dowel"]]
    patch = dict(bores=[("horn", M4_R, 0.0, x1), ("dowel", DOWEL_R, 0.0, 3.4)])
    if two_sided:
        x0 = X_INNER1 - PLATE_T
        parts += [plate(x0, X_INNER1, link_face(r=12.0, top_r=PIN_R + 5.5)), end_block(x0, x1)]
        tools.append(disc(x0 - 1, X_INNER1 + 1, PIN_R + 0.1))
        patch["pin"] = (PIN_R + 0.1, x0, X_INNER1)
    return cut(fuse(parts), tools), patch


SHELL_T = 2.1             # thigh shell wall


def shell_walls(x0, x1):
    """The shell's front and back walls along the link below the drum (y = +-LINK_R .. +-(LINK_R + SHELL_T))."""
    z0 = -(CASE_R + RUN)
    return [KC.box(x0, x1, LINK_R - 0.5, LINK_R + SHELL_T, Z_END1, z0), KC.box(x0, x1, -LINK_R - SHELL_T, -LINK_R + 0.5, Z_END1, z0)]


def with_walls(built, x0, x1):
    solid, patch = built
    return fuse([solid] + shell_walls(x0, x1)), patch


def case_side(back=True, ring=False, plate_t=PLATE_T):
    parts, tools, patch, xs = [], [], dict(bores=[]), []
    if back:
        x0 = L_BACK - plate_t
        parts += [plate(x0, L_BACK, link_face(top_r=CASE_R)), end_block(x0, L_BACK)]
        tools += bores("back", x0, L_BACK, M3_R)
        patch["bores"].append(("back", M3_R, x0, L_BACK)); xs += [x0, L_BACK]
    if ring:
        x1 = plate_t
        parts += [plate(0.0, x1, link_face(top_r=RING_R1)), end_block(0.0, x1)]
        tools += bores("front", 0.0, x1, M3_R) + [disc(-1, x1 + 1, RING_R0 + 0.5)]
        patch["bores"].append(("front", M3_R, 0.0, x1)); xs += [0.0, x1]
    if back and ring:
        parts.append(end_block(min(xs), max(xs)))
    return cut(fuse(parts), tools), patch


PATTERNS = {
    "out_plate": lambda: out_side(),
    "out_plate6": lambda: out_side(plate_t=6.0),
    "out_disc": lambda: out_side(top_r=26.0),
    "out_u": lambda: out_side(two_sided=True),
    "out_disc_shell": lambda: with_walls(out_side(top_r=26.0), L_BACK - PLATE_T, X_PLATE + PLATE_T),
    "case_back_shell": lambda: with_walls(case_side(back=True), L_BACK - PLATE_T, PLATE_T + RUN + PLATE_T),
    "case_back": lambda: case_side(back=True),
    "case_back6": lambda: case_side(back=True, plate_t=6.0),
    "case_ring": lambda: case_side(back=False, ring=True),
    "case_u": lambda: case_side(back=True, ring=True),
}


# ------------------------------------------------------------------------------------------------ FEM
def weights(points, tri, patch):
    """Nodal area weights of the load patch (bolt / dowel bores) and the pin bore nodes."""
    from checks import fem_lib as FL

    def bore_pred(kind, r, x0, x1):
        P = np.array(H[kind])
        def pred(c, _v):
            d = np.min(np.hypot(c[:, 1, None] - P[None, :, 0], c[:, 2, None] - P[None, :, 1]), axis=1)
            return (np.abs(d - r) < 0.3) & (c[:, 0] > x0 - 0.05) & (c[:, 0] < x1 + 0.05)
        return pred
    w = np.zeros(len(points))
    for kind, r, x0, x1 in patch["bores"]:
        w += FL.select_patch_weights(points, tri, bore_pred(kind, r, x0, x1))
    pin_nodes = None
    if "pin" in patch:
        r, x0, x1 = patch["pin"]
        wp = FL.select_patch_weights(points, tri, lambda c, _v: (np.abs(np.hypot(c[:, 1], c[:, 2]) - r) < 0.3)
                                     & (c[:, 0] > x0 - 0.05) & (c[:, 0] < x1 + 0.05))
        pin_nodes = np.flatnonzero(wp > 0)
        w += wp
    support = FL.select_patch_weights(points, tri, lambda c, _v: c[:, 2] < Z_END1 + 0.05)
    return w, support, pin_nodes


def run(name, h_max):
    from checks import fem_core as FC
    from checks import fem_lib as FL
    from build123d import export_step
    t0 = time.time()
    solid, patch = PATTERNS[name]()
    bb = solid.bounding_box()
    vol = solid.volume
    with tempfile.TemporaryDirectory() as td:
        step = Path(td) / f"{name}.step"
        export_step(solid, str(step))
        mesh = FL.mesh_compound_steps([("polymer", step)], [], h_max=h_max)
    w_load, w_sup, pin = weights(mesh["points"], mesh["tri"], patch)
    release = [dict(nodes=pin, axis=[1.0, 0, 0], point=[0.0, 0, 0], joint="pin")] if pin is not None else None
    wr = {k: np.asarray(v, float) for k, v in CASES.items()}
    res = dict(volume_mm3=round(vol, 0),
               x_extent_mm=[round(bb.min.X, 1), round(bb.max.X, 1)],
               width_beyond_case_mm=round(max(bb.max.X, 0.0) - 0.0 + max(L_BACK - bb.min.X, 0.0), 1),
               nodes=int(len(mesh["points"])), tets=int(len(mesh["tet"])),
               load_patch_nodes=int((w_load > 0).sum()), support_nodes=int((w_sup > 0).sum()), materials={})
    for mat in MATERIALS:
        rows = FC.solve(mesh, [w_sup], w_load, ORIGIN, wr, mat, 0, rigid_load=True, release=release)
        res["materials"][mat] = dict(mass_g=round(vol * DENSITY[mat], 1),
                                     cases={k: {kk: r[kk] for kk in ("p99_strength_ratio", "p99_layer_ratio", "p99_vm_MPa",
                                                                      "peak_vm_MPa", "max_displacement_mm", "peak_vm_location_mm")}
                                            for k, r in rows.items()})
    res["seconds"] = round(time.time() - t0, 0)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--h", type=float, default=1.2)
    a = ap.parse_args()
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    out["_doc"] = (__doc__.split("\n\n")[0] + " Frame, patterns and load cases: the script's docstring. Ratios: material strength "
                   "(in-plane 88 / 59 MPa, layer 64 / 38 MPa for PAHT-CF / PETG-CF) over the p99 stress.")
    out["mesh_h_mm"] = a.h
    out.setdefault("patterns", {})
    for name in a.only or PATTERNS:
        print(f"== {name}", flush=True)
        out["patterns"][name] = run(name, a.h)
        OUT.write_text(json.dumps(out, indent=1))
        r = out["patterns"][name]
        for mat, m in r["materials"].items():
            print(f"  {mat:14s} {m['mass_g']:6.1f} g  " + "  ".join(
                f"{k} s{c['p99_strength_ratio']}/l{c['p99_layer_ratio']}/{c['max_displacement_mm']}mm" for k, c in m["cases"].items()), flush=True)


if __name__ == "__main__":
    main()
