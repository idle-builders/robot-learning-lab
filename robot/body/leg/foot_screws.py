"""Foot monocoque (R/L_foot_monocoque_combined): the four ST3215 foot-roll case screws mountable (Idle T-rptay5).

The part comes from the TopOpt chain (build_topopt.py, not touched here). Its four PA2x6 screws (two on the +y case face,
two on the -y face) were modelled with 0.55 mm engagement in the case's blind tapped holes, the sleeves 0.2 mm off the
case face, and the screw not a standard part. This script edits the foot STEP with exact B-rep operations (cad_ops) and
takes every hole position from the standard-part definition of the registered case
(robot/actuators/interfaces/standard-parts.json, ST3215.case+y.2/.4 and case-y.2/.4, through screw_plan.hole_positions):

  screws    4 x M2 machine screw (the ST3215 case is plastic: a tapped hole of a standard part takes a machine screw, not a
            thread-forming PA screw), ISO 7045 pan head (sourced). Modelled tap depth: 1.4 mm (+y) / 2.8 mm (-y); the
            true depth is unknown (T-2yg465). The 4.0 mm reference (2 x 2.0) cannot be reached by a blind hole this deep, so
            the screw is the longest standard length whose clamped stack does not exceed the plate's present floor
            (L - point - depth <= floor): the tip stops at the modelled hole bottom, engagement = modelled depth.
  sleeves   full thickness of that stack, from the case face (0.2 mm off the hole opening, 0.00 contact) to the head seat, head on the outer face.
            Not pressed: pushed in by hand into a bore SLIP_CLEAR per side over the sleeve, then held by the screw (owner
            2026-12-15, T-2zsx4w: the heated press's dia 20 body meets the foot plate 3.35 mm under the axes). The foot is held
            in y by its ears on the case's two opposite faces, in x / z by the sleeves; the sleeves still carry the clamp
            (head to case face, no printed creep). Manifest role `spacer`: steel in the screw stack, not a pressed sleeve set.
  floor     the stack plane is the head seat: a pocket around each head removes the printed wall above the plane (driver path).
  ears      the part's back face under the sleeves was partly recessed from the case face: a printed ear (press_lib ANVIL_D annulus)
            reaches the case face (0.00 contact), the flat counter face the anvil rests on. EAR_H thick (two print lines), and
            clipped where a servo member stands proud of the case face over the ear: from the case's top lip (z 12 on the +y
            face; above it the ear would be a sliver between the lip and its own end) and, EAR_CLEAR off, from the members
            that turn with the roll output (horn, shaft, idler) (T-2zsx4w).
  rims      a printed tube RIM_W thick round each sleeve's bore from the case face to the head seat: next to the foot-roll
            output (shaft and idler) the source's bore wall ran out to a 0.09 mm knife rim (T-2zsx4w).
  trims     knife-edge fins and spikes of the source part (0.05-0.1 mm thick, left by the TopOpt chain at the plate's edges) are
            cut off with the boxes in TRIM_BOXES (T-2zsx4w).
  bosses    two blocks for the boot halves' retention screws (T-jh7fcm; sites from manifest.shell_pass.boot.screws, shells.py):
            toe tip and heel, each with a dia 1.7 PA2 pilot from its face.
The boot shell (a body shell) is not edited here.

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

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "robot/body/bom"))
import bom_config as BOM_CONFIG  # noqa: E402
CFG = BOM_CONFIG.section("foot-screws")   # configured values: robot/body/leg/foot_screws.bom.yaml config:

OUT = ROOT / "artifacts/robot/body/leg/foot-screws"
SHELL_PASS = ROOT / "artifacts/robot/body/ape-proportions/shell-pass/assembly-parts.json"
VARIANT = SHELL_PASS.with_name("assembly-parts-roll-flip.json")
CONNECTOR = CFG["CONNECTOR"]
PART, SLEEVES = CFG["PART"], CFG["SLEEVES"]
KEEP_OUT = CFG["KEEP_OUT"]
OLD_SCREWS = ("B13_front_PA2x6_", "B13_rear_PA2x6_")
POCKET_R = CFG["POCKET_R"]
EAR_R = CFG["EAR_R"]
EAR_H = CFG["EAR_H"]
EAR_CLEAR = CFG["EAR_CLEAR"]
POCKET_H = CFG["POCKET_H"]
TRIM_BOXES = CFG["TRIM_BOXES"]
RIM_W = CFG["RIM_W"]
SLIP_CLEAR = CFG["SLIP_CLEAR"]


def bbox(s):
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    b = Bnd_Box(); BRepBndLib.Add_s(s, b)
    return np.array(b.Get(), float)


def ear_clips(members, x, z, y0, y1):
    """Boxes that clip one ear (axis along y at x, z; slab y0..y1 beyond the case face) where a member [(solid, margin mm)] stands
    proud of the case face inside the ear's slab: from that member's lowest point there upward when it lies above the axis (its
    highest point downward when below), over its own x extent, grown by its margin. Without them the ear keeps a sliver between
    the member and the ear's end, or runs at no clearance along a member that turns. Where a clip's side edge crosses the ear's
    round top (bottom), the ear beside it narrows to nothing toward the crown: the crown is cut level across the whole ear from
    the height where that strip is EAR_H wide."""
    lo, hi = sorted((y0, y1))
    slab = C.box((x - EAR_R - 0.5, lo + 1e-3, z - EAR_R - 0.5), (x + EAR_R + 0.5, hi, z + EAR_R + 0.5))
    out = []
    for k, m in members:
        pr = C.common(k, slab)
        if C.volume(pr) < 1e-6:
            continue
        b = bbox(pr)
        if not (b[2] > z or b[5] < z):
            continue
        up = b[2] > z
        x0, x1 = b[0] - m, b[3] + m
        z0, z1 = (b[2] - m, z + EAR_R + 1.0) if up else (z - EAR_R - 1.0, b[5] + m)
        out.append(C.box((x0, lo - 0.5, z0), (x1, hi + 0.5, z1)))
        for w in ((x - x0) + EAR_H if x0 > x - EAR_R else None, (x1 - x) + EAR_H if x1 < x + EAR_R else None):
            if w is not None and w < EAR_R:
                zc = float(np.sqrt(EAR_R ** 2 - w ** 2))
                out.append(C.box((x - EAR_R - 1.0, lo - 0.5, max(z0, z + zc)), (x + EAR_R + 1.0, hi + 0.5, z1)) if up else
                           C.box((x - EAR_R - 1.0, lo - 0.5, z0), (x + EAR_R + 1.0, hi + 0.5, min(z1, z - zc))))
    return out


def boot_bosses(P, man):
    """The two retention bosses of the boot halves (Idle T-jh7fcm): a block on the plate at the toe tip and at the heel, each with
    a PA2 pilot along the screw axis from its face. Sites, block and pilot come from the shell pass that cut the boot
    (manifest.shell_pass.boot.screws, written by robot/body/ape-proportions/shells.py; right foot, the left is the mirror)."""
    sites = (man.get("shell_pass", {}).get("boot", {}) or {}).get("screws") or []
    if not sites:
        print("WARNING foot: the shell-pass manifest names no boot retention screws, no bosses built", flush=True)
        return P, []
    v0 = C.volume(P)
    P = C.fuse(P, *[C.box(st["boss_lo"], st["boss_hi"]) for st in sites])
    pilots = []
    for st in sites:
        x, z, d, fy = st["x"], st["z"], st["dir"], st["face_y"]
        pilots.append(C.cylinder((x, fy - d * 0.5, z), (x, fy + d * st["pilot_depth_mm"], z), st["pilot_dia_mm"] / 2))
    P = C.largest_solid(C.cut_many(P, pilots))
    rec = [dict(half=st["half"], boss_lo=st["boss_lo"], boss_hi=st["boss_hi"], face_y=st["face_y"], pilot_dia_mm=st["pilot_dia_mm"],
                pilot_depth_mm=st["pilot_depth_mm"]) for st in sites]
    print(f"boot retention bosses: {len(sites)}, volume {v0:.0f} -> {C.volume(P):.0f} mm3", flush=True)
    return P, rec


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
    P, S = load("R_" + PART), load("R_" + SLEEVES)
    old = C.solids(S)
    assert len(old) == 4, len(old)
    ob = [bbox(s) for s in old]
    od = float(np.mean([b[3] - b[0] for b in ob]))                    # sleeve OD of the pressed-in tube
    idia = json.loads((ROOT / "robot/actuators/interfaces/standard-parts.json").read_text())["sleeve"]["bore_for"]["M2"][0]
    lens = st["head_types"]["ISO 7045"]["M2"]["lengths"]
    sleeves, pockets, ears, ear_at, rims, bores, plan = [], [], [], [], [], [], []
    rb = round(od / 2, 2) + SLIP_CLEAR                                 # printed bore radius: the sleeve's, plus the slip clearance
    for gname, g in SP.connectors()[CONNECTOR]["groups"].items():
        for h in SP.hole_positions(iface, g["standard_part"].replace("{S}", "R_"), g["holes"]):
            x, y0, z = h["opening"]; a = float(np.sign(h["axis_out"][1])); depth = h["depth_mm"]
            b = next(b for b in ob if abs((b[0] + b[3]) / 2 - x) < 0.5 and abs((b[2] + b[5]) / 2 - z) < 0.5 and (b[1] + b[4]) / 2 * a > 0)
            x, z = (b[0] + b[3]) / 2, (b[2] + b[5]) / 2              # the printed bore's own centre (the registered hole is within 0.003 mm of it)
            floor = a * (b[4] if a > 0 else b[1]) - a * y0          # present stack, from the hole opening
            y_face = b[1] if a > 0 else b[4]                          # where the old sleeve met the case: its face stands 0.2 mm off the opening
            L = max(l for l in lens if l - pt - depth <= floor + 1e-6)   # tip at the modelled hole bottom, stack not thicker than now
            stack = L - pt - depth
            y1 = y0 + a * stack
            sleeves.append(C.cut(C.cylinder((x, y_face, z), (x, y1, z), od / 2), C.cylinder((x, y_face - a * 0.5, z), (x, y1 + a * 0.5, z), idia / 2)))
            pockets.append(C.cylinder((x, y1, z), (x, y1 + a * POCKET_H, z), POCKET_R))
            ears.append(C.cut(C.cylinder((x, y_face, z), (x, y_face + a * EAR_H, z), EAR_R),       # a tube: the bore is its own
                              C.cylinder((x, y_face - a * 0.5, z), (x, y_face + a * (EAR_H + 0.5), z), rb)))
            ear_at.append((x, z, y_face, y_face + a * EAR_H))
            rims.append(C.cut(C.cylinder((x, y_face, z), (x, y1, z), rb + RIM_W),
                              C.cylinder((x, y_face - a * 0.5, z), (x, y1 + a * 0.5, z), rb)))
            bores.append(C.cylinder((x, y_face - a * 0.5, z), (x, y1 + a * 0.5, z), rb))   # the source's bore (= sleeve OD) opened to the slip fit
            plan.append(dict(hole=h["hole_id"], length_mm=L, stack_mm=round(stack, 3), sleeve_len_mm=round(a * (y1 - y_face), 3), floor_before_mm=round(floor, 3), depth_mm=depth,
                             head_seat_y=round(y1, 3)))
            print(plan[-1], flush=True)
    v0 = C.volume(P)
    keep_out = [load("R_" + n) for n in KEEP_OUT]   # the ears stop at the servo: case, shaft, idler, horn (standing contact, no overlap)
    members = [(k, 0.0 if i == 0 else EAR_CLEAR) for i, k in enumerate(keep_out)]   # KEEP_OUT[0] the case; the rest turn with the output
    ears = [C.cut(e, *keep_out, *ear_clips(members, *at)) for e, at in zip(ears, ear_at)]
    rims = [C.cut(r, *keep_out) for r in rims]
    P = C.largest_solid(C.cut_many(C.fuse(P, *ears, *rims), pockets + bores))
    P = C.largest_solid(C.cut(P, *[C.box(b["lo"], b["hi"]) for b in TRIM_BOXES]))   # the source's knife-edge fins (T-2zsx4w)
    P, boot = boot_bosses(P, man)
    assert C.valid(P), "edited foot is not a valid solid"
    print(f"printed volume {v0:.0f} -> {C.volume(P):.0f} mm3, solids {C.n_solids(P)}", flush=True)
    return dict(part=P, sleeves=MR.compound(sleeves), plan=dict(holes=plan, boot_bosses=boot, pocket_r_mm=POCKET_R, ear_r_mm=EAR_R, ear_h_mm=EAR_H, ear_clear_mm=EAR_CLEAR,
                                                              rim_w_mm=RIM_W, slip_clear_mm=SLIP_CLEAR, trim_boxes=TRIM_BOXES, sleeve_od_mm=od, sleeve_id_mm=idia,
                                                              volume_before_mm3=v0, volume_after_mm3=C.volume(P)))


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    MR.PARTS = OUT / "parts"
    r = build_right()
    recs = {}
    for side in ("R", "L"):
        for base, key, kind in ((PART, "part", "printed"), (SLEEVES, "sleeves", "purchased")):
            sh = r[key] if side == "R" else C.mirror_x(r[key])
            nm = f"{side}_{base}"
            rec = MR.save(nm, sh, kind)
            if kind == "purchased":
                rec.update(BOM_CONFIG.mass_record(nm, C.volume(sh), "foot-screws", fallback="HARDWARE_MATERIAL", basis="native STEP volume"))
                rec["role"] = "spacer"      # pushed in by hand, not pressed: no press tool path to score (T-2zsx4w)
            recs[nm] = rec
    (OUT / "records.json").write_text(json.dumps(dict(plan=r["plan"], records=recs), indent=1) + "\n")
    print("wrote", OUT / "records.json", flush=True)


def swap_parts(parts):
    """The manifest part list with the foot monocoque + sleeves of both sides replaced by the edited ones (offset 0)."""
    if not (OUT / "records.json").exists():   # derived output not built here: keep the manifest buildable, say so loudly
        print(f"WARNING foot: {(OUT / 'records.json').relative_to(ROOT)} missing, the UNEDITED foot monocoque stays in the "
              "manifest; run `.venv/bin/python -B robot/body/leg/foot_screws.py build` (T-rptay5) first")
        return parts
    recs = json.loads((OUT / "records.json").read_text())["records"]
    res = []
    for p in parts:
        if p["name"] in recs:
            q = dict(p); q.update(recs[p["name"]]); q.pop("native_step_offset_mm", None); q.pop("placement_offset_mm", None)
            q["foot_screws"] = "edited by robot/body/leg/foot_screws.py (T-rptay5)"
            res.append(q)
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
