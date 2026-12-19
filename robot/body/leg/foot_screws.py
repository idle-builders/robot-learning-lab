"""Foot monocoque (R/L_foot_monocoque_combined): the four ST3215 foot-roll case screws mountable (Idle T-rptay5).

The printed plate is built round by design in foot_plate.py (owner 2026-12-19, T-d55sfd: it was the TopOpt chain's foot STEP
edited with B-rep cuts and rounded by a greedy fillet search, 93 min a final build). This script places the hardware and
writes the parts: every hole position comes from the standard-part definition of the registered case
(robot/actuators/interfaces/standard-parts.json, ST3215.case+y.2/.4 and case-y.2/.4, through screw_plan.hole_positions), the
stacks from the old sleeve rows (the source STEP's four shop sleeves: hole centres, case face, the plate's floor):

  screws    4 x M2 machine screw (the ST3215 case is plastic: a tapped hole of a standard part takes a machine screw, not a
            thread-forming PA screw), the set's ISO 7380-1 button head (roll_flip_checks.hip_screws generates it from the
            stack; it was an ISO 7045 pan head). Modelled tap depth: 1.4 mm (+y) / 2.8 mm (-y); the
            true depth is unknown (T-2yg465). The 4.0 mm reference (2 x 2.0) cannot be reached by a blind hole this deep, so
            the screw is the longest standard length whose clamped stack does not exceed the plate's present floor
            (L - point - depth <= floor). This limits full-diameter thread engagement. With the set stacks, the point projects
            about 0.4 mm beyond the modelled bore depth. Confirm depth to the physical stop before tightening the case screws.
  sleeves   the set's M2 tube 3.5 / 2.1 from the case face (0.2 mm off the hole opening, 0.00 contact) toward the head seat,
            with up to two ISO 7092 M2 washers on its end where the stack needs them (hardware set, below).
            Not pressed: pushed in by hand into a bore SLIP_CLEAR per side over the sleeve, then held by the screw (owner
            2026-12-15, T-2zsx4w: the heated press's dia 20 body meets the foot plate 3.35 mm under the axes). The foot is held
            in y by its walls on the case's two opposite faces, in x / z by the sleeves; the sleeves still carry the clamp
            (head to case face, no printed creep). Still a sleeve set to every check (manifest role unchanged); the definition's
            joined_to {how: slip} tells the press check not to score a press path for them.
  plate     foot_plate.py: the sole slab on the old plan outline, a U round the case (two flat 4 mm walls on its faces from
            the case face to the tubes' end, the -y heads on their washers outside it, a block across its -x end with the
            cable bore), the boot bosses; profiles rounded in 2D, the body's edges in two fillet calls, flared cutters.
  bosses    two blocks for the boot halves' retention screws (T-jh7fcm; sites from manifest.shell_pass.boot.screws, shells.py):
            toe tip and heel (foot_plate.py builds them), each with the hole of a brass M2 x 3 heat-set insert from its face (INSERT_HOLE_D, the insert's
            length + INSERT_HOLE_EXTRA deep) and a TIP_BORE_D bore beyond it to the old pilot's depth (hardware set, T-g66znp: the
            PA2 thread-forming screw into a dia 1.7 pilot became an M2 screw into the insert). The inserts are parts of this
            builder (INSERT_PART_<half>: a tube of the hole with the M2 minor diameter as bore, as the shin frame's), with a STEP,
            so the geometry check measures them against the plate's exact hole.
The boot shell (a body shell) is not edited here.

Hardware set (T-nbjes7, T-g66znp): the case sleeves are the set's M2 tube 3.5 / 2.1 (hardware_set.py) in a bore 2 x SLIP_CLEAR over
it (3.6), each stack the set combination (`set_stack`: one tube and up to two ISO 7092 M2 washers 0.3 on its end) nearest above
the old shop sleeve's span, so the thread never ends deeper in the case than before: +y tube 4 (span 3.9 -> 4.0, head seat 0.1 mm
higher, M2x6 engages 1.3 of the 1.4 hole), -y tube 4 + 2 washers (span 4.5 -> 4.6, M2x8 engages 2.7 of 2.8). Where washers lie on
the tube's end (on the -y wall's face) the plate records the head seat (screw_seat_planes) for the generated
screws. The 0.5 mm M3 washer would make 4.5 exactly, but its 3.2 hole under the M2 head (dk 3.5-3.8) leaves a 0.15-0.3 mm rim and
it floats 0.6 mm on the M2 shank.

  recreate:  .venv/bin/python -B robot/body/leg/foot_screws.py build   (parts + records.json in OUT)
             .venv/bin/python -B robot/body/leg/foot_screws.py apply   (patch the roll-flip variant manifest)
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "robot/body/motor-refit"))
sys.path.insert(0, str(ROOT / "robot/body/fastening"))
sys.path.insert(0, str(ROOT / "robot/body"))
import cad_ops as C  # noqa: E402
import motor_refit as MR  # noqa: E402
sys.path.insert(0, str(ROOT / "robot/body/standard-hardware"))
import hardware_set as HS  # noqa: E402  the body's hardware set (T-nbjes7): the M2 sleeve tube, its lengths, the ISO 7092 M2 washer

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "robot/body/bom"))
import bom_config as BOM_CONFIG  # noqa: E402
CFG = BOM_CONFIG.section("foot-screws")   # configured values: robot/body/leg/foot_screws.bom.yaml config:

OUT = ROOT / "artifacts/robot/body/leg/foot-screws"
SHELL_PASS = ROOT / "artifacts/robot/body/ape-proportions/shell-pass/assembly-parts.json"
VARIANT = SHELL_PASS.with_name("assembly-parts-roll-flip.json")
CONNECTOR = CFG["CONNECTOR"]
PART, SLEEVES = CFG["PART"], CFG["SLEEVES"]
OLD_SCREWS = ("B13_front_PA2x6_", "B13_rear_PA2x6_")
SLIP_CLEAR = CFG["SLIP_CLEAR"]
WASHER_PART, INSERT_PART = CFG["WASHER_PART"], CFG["INSERT_PART"]
M2_MINOR_D = 1.567            # ISO 724 M2 minor diameter: the insert's modelled bore (as thigh_shell.py's)
INSERT_HOLE_D, INSERT_HOLE_EXTRA, TIP_BORE_D = CFG["INSERT_HOLE_D"], CFG["INSERT_HOLE_EXTRA"], CFG["TIP_BORE_D"]
HARDWARE = HS.load()
TUBE = HARDWARE["tubes"]
WASHER_LINE = HS.bom_line("hw:M2-washer-ISO-7092")
WASHER = WASHER_LINE["spec"]
INSERT_LINE = HS.bom_line("insert:M2x3-brass-heat-set")
INSERT_LEN = INSERT_LINE["spec"]["length_mm"]
MAX_WASHERS = 2
LEVEL = "final"       # foot_plate.build level: "draft" skips the 3D rounds (robot/body/components/foot.py sets it)


def set_stack(span, most):
    """The hardware-set clamp stack for a sleeve span (mm, case face to head seat) of the old shop sleeve: one set M2 tube and
    0..MAX_WASHERS ISO 7092 M2 washers on its end, the shortest such stack not shorter than `span` (the screw's thread then ends
    no deeper than before) and not longer than `most` (the plate's floor); fewer washers first."""
    t = WASHER["thickness_mm"]
    c = sorted((round(L + k * t - span, 6), k, float(L)) for L in TUBE["lengths_mm"] for k in range(MAX_WASHERS + 1)
               if span - 1e-6 <= L + k * t <= most + 1e-6)
    assert c, f"no set M2 stack between {span:.3f} and {most:.3f} mm"
    _, k, L = c[0]
    tube = HS.tube("M2", L)
    return dict(tube=L, washers=k, span=round(L + k * t, 3), bom=HS.bom_line(tube["line"]))


def washer_ring(y0, y1, x, z):
    """An ISO 7092 M2 washer on the axis along y at (x, z), from y0 to y1."""
    return C.cut(C.cylinder((x, y0, z), (x, y1, z), WASHER["outer_dia_mm"] / 2.0),
                 C.cylinder((x, y0 - 0.5, z), (x, y1 + 0.5, z), WASHER["inner_dia_mm"] / 2.0))


def bbox(s):
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    b = Bnd_Box(); BRepBndLib.Add_s(s, b)
    return np.array(b.Get(), float)


def boot_inserts(sites):
    """The boot bosses' record and their brass M2 x 3 heat-set inserts (Idle T-jh7fcm, hardware set T-g66znp): the plate builds
    the bosses and holes (foot_plate.py) at the shell pass's sites (manifest.shell_pass.boot.screws, written by
    robot/body/ape-proportions/shells.py; right foot, the left is the mirror). Each insert is a tube of the hole with the M2
    minor diameter as bore, flush with the boss face."""
    if not sites:
        print("WARNING foot: the shell-pass manifest names no boot retention screws, no bosses built", flush=True)
    hole_depth = INSERT_LEN + INSERT_HOLE_EXTRA
    inserts = {st["half"]: C.cut(C.cylinder((st["x"], st["face_y"], st["z"]), (st["x"], st["face_y"] + st["dir"] * INSERT_LEN, st["z"]), INSERT_HOLE_D / 2),
                                 C.cylinder((st["x"], st["face_y"] - st["dir"] * 0.5, st["z"]), (st["x"], st["face_y"] + st["dir"] * (INSERT_LEN + 0.5), st["z"]),
                                            M2_MINOR_D / 2)) for st in sites}
    rec = [dict(half=st["half"], boss_lo=st["boss_lo"], boss_hi=st["boss_hi"], face_y=st["face_y"], insert_hole_dia_mm=INSERT_HOLE_D,
                insert_hole_depth_mm=round(hole_depth, 3), tip_bore_dia_mm=TIP_BORE_D, tip_bore_bottom_from_face_mm=st["pilot_depth_mm"])
           for st in sites]
    return rec, inserts


def build_right():
    import interfaces as I
    import screw_plan as SP
    from checks import bodylib as F
    sys.path.insert(0, str(HERE))
    import foot_roll_servo as FRS
    man = json.loads(SHELL_PASS.read_text())      # the declared input: the unedited sources (build is repeatable after apply)
    man["parts"] = FRS.swap_parts(man["parts"])   # the ankle-roll ST3215 STEP members in place of the old C047 rows, as in the variant
    iface = FRS.snap_iface(I.instances(F.Body(man), man))   # holes where foot_roll_servo placed them; identical in the roll-flip variant
    st = SP.standards()
    pt = st["point_mm"]
    by = {p["name"]: p for p in man["parts"]}

    def load(name):
        s = MR.load_step(by[name]["native_step"])
        return C.translate(s, by[name].get("native_step_offset_mm") or (0, 0, 0))
    S = load("R_" + SLEEVES)                                         # the old sleeves locate the case holes and set the stacks
    old = C.solids(S)
    assert len(old) == 4, len(old)
    ob = [bbox(s) for s in old]                                      # the source's sleeves locate the holes
    od, idia = TUBE["sizes"]["M2"]["outer_dia_mm"], TUBE["sizes"]["M2"]["inner_dia_mm"]   # the set's M2 tube 3.5 / 2.1
    screw_set = HARDWARE["screws"]
    lens = screw_set["lengths_mm"]["M2"]
    sleeves, washers, hole_axes, plan, seats = [], [], [], [], {}
    rb = od / 2 + SLIP_CLEAR                                           # printed bore radius: the tube's, plus the slip clearance
    import foot_plate as FP
    assert abs(2 * rb - FP.SLIP_D) < 1e-9, (2 * rb, FP.SLIP_D)
    for gname, g in SP.connectors()[CONNECTOR]["groups"].items():
        for h in SP.hole_positions(iface, g["standard_part"].replace("{S}", "R_"), g["holes"]):
            x, y0, z = h["opening"]; a = float(np.sign(h["axis_out"][1])); depth = h["depth_mm"]
            b = next(b for b in ob if abs((b[0] + b[3]) / 2 - x) < 0.5 and abs((b[2] + b[5]) / 2 - z) < 0.5 and (b[1] + b[4]) / 2 * a > 0)
            x, z = (b[0] + b[3]) / 2, (b[2] + b[5]) / 2              # the printed bore's own centre (the registered hole is within 0.003 mm of it)
            floor = a * (b[4] if a > 0 else b[1]) - a * y0          # present stack, from the hole opening
            y_face = b[1] if a > 0 else b[4]                          # where the old sleeve met the case: its face stands 0.2 mm off the opening
            L = max(l for l in lens if l - pt - depth <= floor + 1e-6)   # thread end at the modelled hole bottom, stack not thicker than now
            off = a * (y_face - y0)                                     # the case face off the hole opening (0.2)
            ss = set_stack(L - pt - depth - off, floor - off)             # the set stack over the old shop sleeve's span (module doc)
            screw = HS.bom_line(f"hw:M2-x-{L:g}-{screw_set['head'].replace(' ', '-')}")
            stack = off + ss["span"]
            y_tube, y1 = y_face + a * ss["tube"], y0 + a * stack         # the tube's end, the head seat (on the washers if any)
            sleeves.append(C.cut(C.cylinder((x, y_face, z), (x, y_tube, z), od / 2), C.cylinder((x, y_face - a * 0.5, z), (x, y_tube + a * 0.5, z), idia / 2)))
            t = WASHER["thickness_mm"]
            washers += [washer_ring(*sorted((y_tube + a * k * t, y_tube + a * (k + 1) * t)), x, z) for k in range(ss["washers"])]
            if ss["washers"]:
                seats[gname] = [1, round(y1, 4)]                       # the head seat for the generated screws (roll_flip_checks.hip_screws)
            hole_axes.append((x, z, a))
            plan.append(dict(hole=h["hole_id"], group=gname, length_mm=L, stack_mm=round(stack, 3), tube_mm=ss["tube"], washers=ss["washers"],
                             sleeve_line=ss["bom"]["line"], sleeve_span_mm=ss["span"], sleeve_span_before_mm=round(L - pt - depth - off, 3),
                             screw_bom=screw, sleeve_bom=ss["bom"],
                             tip_to_modelled_bottom_mm=round(depth - (L - stack), 3),
                             floor_before_mm=round(floor, 3), depth_mm=depth, engagement_mm=round(L - pt - stack, 3),
                             thread_end_to_hole_bottom_mm=round(depth - (L - pt - stack), 3), head_seat_y=round(y1, 3), tube_end_y=round(y_tube, 3)))
            print(plan[-1], flush=True)
    sites = (man.get("shell_pass", {}).get("boot", {}) or {}).get("screws") or []
    for st in sites:
        assert st["pilot_depth_mm"] > INSERT_LEN + INSERT_HOLE_EXTRA, st            # the tip bore runs on past the insert's hole
    P = FP.build([(h[0], h[1], h[2]) for h in hole_axes],
                 [dict(st, insert_hole_d=INSERT_HOLE_D, insert_hole_depth=INSERT_LEN + INSERT_HOLE_EXTRA, tip_bore_d=TIP_BORE_D)
                  for st in sites], level=LEVEL)
    assert C.valid(P.wrapped), "foot plate is not a valid solid"
    boot, inserts = boot_inserts(sites)
    print(f"printed volume {C.volume(P.wrapped):.0f} mm3 ({LEVEL})", flush=True)
    return dict(part=P.wrapped, sleeves=MR.compound(sleeves), washers=washers, inserts=inserts,
                plan=dict(holes=plan, boot_bosses=boot, rounds=dict(by="design (robot/body/leg/foot_plate.py)", level=LEVEL),
                          slip_clear_mm=SLIP_CLEAR, bore_dia_mm=round(2 * rb, 3), sleeve_od_mm=od, sleeve_id_mm=idia,
                          screw_seat_planes=seats, volume_after_mm3=C.volume(P.wrapped)))


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    MR.PARTS = OUT / "parts"
    r = build_right()
    recs = {}
    for side in ("R", "L"):
        parts = [(PART, r["part"], "printed"), (SLEEVES, r["sleeves"], "purchased")]
        parts += [(f"{WASHER_PART}_{i}", w, "purchased") for i, w in enumerate(r["washers"])]   # one part per washer: a set item each
        parts += [(f"{INSERT_PART}_{h}", w, "purchased") for h, w in sorted(r["inserts"].items())]   # the boot bosses' heat-set inserts
        for base, shape, kind in parts:
            sh = shape if side == "R" else C.mirror_x(shape)
            nm = f"{side}_{base}"
            rec = MR.save(nm, sh, kind)
            if kind == "purchased":
                rec.update(BOM_CONFIG.mass_record(nm, C.volume(sh), "foot-screws", fallback="HARDWARE_MATERIAL", basis="native STEP volume"))
            recs[nm] = rec
    (OUT / "records.json").write_text(json.dumps(dict(plan=r["plan"], records=recs), indent=1) + "\n")
    print("wrote", OUT / "records.json", flush=True)


def swap_parts(parts):
    """The manifest part list with the foot monocoque + sleeves of both sides replaced by the edited ones (offset 0), the M2
    washers on the -y tubes added after the sleeves, and the plate's head seat over them recorded (screw_seat_planes: the
    generated case screws seat on the washers, which are not among the clamped parts connector_screws.json names)."""
    if not (OUT / "records.json").exists():   # derived output not built here: keep the manifest buildable, say so loudly
        print(f"WARNING foot: {(OUT / 'records.json').relative_to(ROOT)} missing, the UNEDITED foot monocoque stays in the "
              "manifest; run `.venv/bin/python -B robot/body/leg/foot_screws.py build` (T-rptay5) first")
        return parts
    built = json.loads((OUT / "records.json").read_text())
    recs, seats = built["records"], built["plan"].get("screw_seat_planes") or {}
    res = []
    for p in parts:
        if p["name"][2:].startswith((WASHER_PART + "_", INSERT_PART + "_")):   # a manifest that already carries them: added again below
            continue
        if p["name"] in recs:
            q = dict(p); q.update(recs[p["name"]]); q.pop("native_step_offset_mm", None); q.pop("placement_offset_mm", None)
            q["foot_screws"] = "edited by robot/body/leg/foot_screws.py (T-rptay5)"
            if p["name"][2:] == PART and seats:
                q["screw_seat_planes"] = seats              # along y: the left foot (x mirror) seats at the same y
            res.append(q)
            if p["name"][2:] == SLEEVES:                     # the washers after their sleeves
                for nm in sorted(k for k in recs if k.startswith(p["name"][:2] + WASHER_PART + "_")):
                    w = dict(q); w.update(recs[nm])
                    w.update(name=nm, physical_part_id=nm, bom_group=p["name"][:2] + WASHER_PART, role="standard_nominal", hardware_kind="washer",
                             material=f"{WASHER_LINE['name']} ({BOM_CONFIG.material(nm, 'foot-screws', fallback='HARDWARE_MATERIAL')})",
                             manufacturing="ISO 7092 M2 washer (bought), two on each -y case sleeve tube's end under the case screw head")
                    res.append(w)
                for nm in sorted(k for k in recs if k.startswith(p["name"][:2] + INSERT_PART + "_")):
                    w = dict(q); w.update(recs[nm])
                    w.update(name=nm, physical_part_id=nm, bom_group=nm, role="compression_limit_sleeves", color=[200, 160, 64, 255],
                             material=f"{INSERT_LINE['name']} ({BOM_CONFIG.material(nm, 'foot-screws', fallback='HARDWARE_MATERIAL')})",
                             manufacturing=f"brass M2 x {INSERT_LEN:g} heat-set insert (bought), melted into the boot boss's dia {INSERT_HOLE_D:g} hole flush "
                                           "with its face; modelled as a tube of the hole with the M2 minor diameter as bore")
                    res.append(w)
        else:
            res.append(p)
    return res


@contextlib.contextmanager
def left_labels():
    """screw_plan.hole_positions reading `holes_L` of this connector's groups on the left side: the left case instance numbers
    its holes mirrored in z, so the same physical holes carry other labels (connector_screws.json)."""
    import screw_plan as SP
    full, spec = SP.hole_positions, SP.connectors()[CONNECTOR]["groups"]
    side = {tuple(g["holes"]): g["holes_L"] for g in spec.values()}
    SP.hole_positions = lambda iface, sp, labels: full(iface, sp, side.get(tuple(labels), labels) if sp.startswith("L_") else labels)
    try:
        yield
    finally:
        SP.hole_positions = full


@contextlib.contextmanager
def only_connector():
    """screw_plan.connectors() restricted to this connector (roll_flip_checks.hip_screws walks all of them)."""
    import screw_plan as SP
    full = SP.connectors
    SP.connectors = lambda: {CONNECTOR: full()[CONNECTOR]}
    try:
        yield
    finally:
        SP.connectors = full


def patch_parts(parts, man):
    import roll_flip_checks as RF
    res = [p for p in swap_parts(parts) if not (p["name"][2:].startswith(OLD_SCREWS) and p["role"] == "fastener_proxy")]
    with only_connector(), left_labels():
        rows, _ = RF.hip_screws(res, man)
    return res + rows


def apply(variant: Path = VARIANT, out: Path | None = None):
    """Patch a roll-flip variant manifest in place (or into `out`)."""
    sys.path.insert(0, str(ROOT / "robot/body/leg"))
    man = json.loads(variant.read_text())
    man["parts"] = patch_parts(man["parts"], man)
    (out or variant).write_text(json.dumps(man, indent=1) + "\n")
    print("wrote", out or variant, len(man["parts"]), "parts")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["build", "apply"])
    ap.add_argument("--variant", default=str(VARIANT))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    build() if a.phase == "build" else apply(Path(a.variant), Path(a.out) if a.out else None)
