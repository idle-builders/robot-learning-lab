"""Ankle coupler (R/L_ankle_coupler_combined): the four foot-roll horn screws and the seven ankle-pitch wheel screws, their
sleeves and washers (Idle T-9wpegg, T-kmcn4j), on the coupler built round by design in ankle_coupler.py (owner 2026-12-19,
T-d55sfd: it was the motor refit's coupler STEP edited with B-rep cuts and rounded by a greedy fillet search, 71 min a final
build). Every hole position comes from the standard-part definitions of the registered roll horn (ST3215.horn+y.1-4) and
ankle-pitch wheel (ST3025.horn+z.1/2/4, idler-z.1-4) through screw_plan.hole_positions; the refit's old sleeves give the old
plate thicknesses, which the stacks keep:

  roll horn   4 x ISO 7380-1 M3x6 into the horn flange (reference engagement 2.5): stack 3.0 = the set's M3 tube 4.5 / 3.1 x 3
              from the horn face to the head seat (the plate's face).
  wheel horn  3 x M3x6 (the fourth hole, the top one, lies in the flange hub's channel on the slide-on along +z: no screw):
              stack 2.55 = tube 2 from the flange face + an ISO 7092 M3 washer 0.5 on its end (each washer a part
              {side}_WASHER_PART_<i>; the coupler records the seat for the generated screws), heads in pockets of the ear.
  wheel idler 4 x M3x6: stack 2.0 = tube 2 from the flange face to the ear's outer face.
The coupler's ears stay inside the shin's bore about the ankle-pitch axis less SHIN_CLEAR (measured on the shin mesh).
Printed up -x (R): the wheel-horn ear's outer face on the bed.

  recreate:  .venv/bin/python -B robot/body/motor-refit/ankle_coupler_screws.py build   (parts + records.json in OUT)
             .venv/bin/python -B robot/body/motor-refit/ankle_coupler_screws.py apply   (patch the roll-flip variant manifest)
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
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "robot/body/fastening"))
sys.path.insert(0, str(ROOT / "robot/body"))
import cad_ops as C  # noqa: E402
import motor_refit as MR  # noqa: E402
sys.path.insert(0, str(ROOT / "robot/body/standard-hardware"))
import hardware_set as HS  # noqa: E402  the body's hardware set (T-nbjes7): the M3 sleeve tube and its lengths, the ISO 7092 M3 washer

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "robot/body/bom"))
import bom_config as BOM_CONFIG  # noqa: E402
CFG = BOM_CONFIG.section("ankle-coupler-screws")   # configured values: robot/body/motor-refit/ankle_coupler_screws.bom.yaml config:

OUT = ROOT / "artifacts/robot/body/leg/ankle-coupler-screws"
SHELL_PASS = ROOT / "artifacts/robot/body/ape-proportions/shell-pass/assembly-parts.json"
VARIANT = SHELL_PASS.with_name("assembly-parts-roll-flip.json")
CONNECTOR = CFG["CONNECTOR"]
PART, SLEEVES, WASHER_PART = CFG["PART"], CFG["SLEEVES"], CFG["WASHER_PART"]
HORN = CFG["HORN"]

TUBE = HS.load()["tubes"]["sizes"]["M3"]                  # the set's M3 sleeve tube, 4.5 / 3.1 (an M3 screw passes 3.1)
R_SLEEVE = (TUBE["outer_dia_mm"] / 2.0, TUBE["inner_dia_mm"] / 2.0)
WASHER = HS.load()["washers"]["sizes"]["M3"]              # ISO 7092 M3: 3.2 / 6.0 x 0.5
SEAT_TOL = CFG["SEAT_TOL"]
SHIN_CLEAR = CFG["SHIN_CLEAR"]
HUB_SLIDE = CFG["HUB_SLIDE"]
RIM_TRIM_PROBE_R = CFG["RIM_TRIM_PROBE_R"]
RIM_TRIM_PAST = CFG["RIM_TRIM_PAST"]
LEVEL = "final"       # ankle_coupler.build level: "draft" skips the 3D rounds (robot/body/components/foot.py sets it)


def bbox(s):
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    b = Bnd_Box(); BRepBndLib.Add_s(s, b)
    return np.array(b.Get(), float)


def window_stack(length, point, ref):
    """Clamped stack that gives exactly the reference engagement for a standard length (screw_plan.choose_length)."""
    return length - point - ref


def set_stack(span):
    """The hardware-set clamp stack (T-nbjes7) for a head seat `span` mm from the clamped face: one set tube (hardware_set.tube)
    flush on that face and, where the tube ends one ISO 7092 M3 washer thickness (within SEAT_TOL) under the seat, that washer on
    the tube's end; the head seats on top, within SEAT_TOL of where it sat. -> dict(tube, washer, seat, line) in mm."""
    t = HS.tube("M3", span)
    assert t["pieces"] == 1, t
    w = WASHER["thickness_mm"] if abs(t["recess"] - WASHER["thickness_mm"]) <= SEAT_TOL else 0.0
    assert abs(span - t["length"] - w) <= SEAT_TOL, f"no set stack for a {span:.3f} mm span: tube {t['length']} + washer {w}"
    return dict(tube=float(t["length"]), washer=w, seat=float(t["length"]) + w, line=t["line"])


def washer_ring(a, b):
    """An ISO 7092 M3 washer from a to b (points on its axis)."""
    return C.cut(C.cylinder(a, b, WASHER["outer_dia_mm"] / 2.0), C.cylinder(a, b, WASHER["inner_dia_mm"] / 2.0))




WHEEL = CFG["WHEEL"]
WHEEL_GROUPS = CFG["WHEEL_GROUPS"]


def shin_bore_r(shin, cy, cz, x0=72.0, x1=80.0):
    """Radius of the shin's bore about the ankle-pitch axis (cy, cz): the nearest shin section vertex over the wheel-side span."""
    r = []
    for x in np.arange(x0, x1 + 1e-9, 1.0):
        sec = shin.section(plane_origin=[x, 0, 0], plane_normal=[1, 0, 0])
        if sec is not None:
            d = np.linalg.norm(np.asarray(sec.vertices)[:, 1:3] - np.array([cy, cz]), axis=1)
            d = d[(d > 8.0) & (d < 14.0)]
            if len(d):
                r.append(d.min())
    return float(min(r))



def disc_radius(mesh, xa, xb, cy, cz):
    """Largest radius about the wheel axis (cy, cz) of the wheel mesh's vertices between xa and xb: the flange disc the
    coupler passes on the slide-on (the tessellation's vertices lie on the circle)."""
    v = np.asarray(mesh.vertices)
    sel = (v[:, 0] >= xa - 1e-6) & (v[:, 0] <= xb + 1e-6)
    return float(np.hypot(v[sel, 1] - cy, v[sel, 2] - cz).max())


def flange_back(mesh, base, s, cy, cz):
    """x of the flange's back face at RIM_TRIM_PROBE_R on the slide side: the second hit of an axial ray from outside the face."""
    d = np.array([0.0, *np.asarray(HUB_SLIDE, float)[1:]]); d /= np.linalg.norm(d)
    o = np.array([base + s * 5.0, cy, cz]) + d * RIM_TRIM_PROBE_R
    loc, _, _ = mesh.ray.intersects_location([o], [[-s, 0.0, 0.0]], multiple_hits=True)
    xs = sorted(loc[:, 0], key=lambda x: (x - o[0]) * -s)
    assert len(xs) >= 2 and abs(xs[0] - base) < 0.2, (xs, base)
    return float(xs[1])


def wheel_face(mesh, h, ring=3.0, n=8):
    """x of the wheel flange face around a hole: median of the first hit of axial rays on a ring around the hole opening."""
    a = np.asarray(h["axis_out"], float); o = np.asarray(h["opening"], float)
    pts = [o + np.array([0.0, ring * np.cos(t), ring * np.sin(t)]) + a * 8.0 for t in np.linspace(0, 2 * np.pi, n, endpoint=False)]
    loc, ray, _ = mesh.ray.intersects_location(pts, [-a] * n, multiple_hits=False)
    return float(np.median(loc[:, 0])) if len(loc) else None



def wheel_hardware(iface, st, mesh, old_sleeves):
    """The 8 ankle-pitch sleeves (7 screwed) of the right coupler: per wheel flange the screws, the set stacks, the tubes and
    washers, measured as before on the wheel mesh and the refit's old sleeves (they give the plate's old thickness, which
    the stacks keep). Returns (sleeves, washers, plan, geometry interfaces)."""
    import screw_plan as SP
    g = SP.connectors()[CONNECTOR]["groups"]
    pt = st["point_mm"]
    lens = st["head_types"]["ISO 7380-1"]["M3"]["lengths"]
    grp = {name: SP.hole_positions(iface, "R_" + WHEEL, g[name]["holes"]) for name, _ in WHEEL_GROUPS}
    hh = grp["ST3025_idler"]               # the wheel axis: the centre of the four idler holes (the horn has three screws)
    assert len(hh) == 4, len(hh)
    cy = float(np.mean([h["opening"][1] for h in hh])); cz = float(np.mean([h["opening"][2] for h in hh]))
    sleeves, washers, plan, itf = [], [], {}, dict(wheel_axis=(cy, cz))
    for name, member in WHEEL_GROUPS:
        holes = grp[name]; h0 = holes[0]
        s = float(np.sign(h0["axis_out"][0]))
        ref, depth = h0["reference_engagement_mm"], h0["depth_mm"]
        x_open = float(h0["opening"][0])
        base = float(np.median([wheel_face(mesh, h) for h in holes]))                    # the tubes stand on the real face
        mine = [b for b in (bbox(x) for x in old_sleeves)
                if any(abs((b[1] + b[4]) / 2 - h["opening"][1]) < 0.5 and abs((b[2] + b[5]) / 2 - h["opening"][2]) < 0.5 for h in holes)
                and abs((b[0] + b[3]) / 2 - base) < 6.0]
        assert len(mine) == len(holes), (name, len(mine), len(holes))
        x_out = max(b[3] for b in mine) if s > 0 else min(b[0] for b in mine)            # the old plate's outer face
        L = max(l for l in lens if 1.0 <= window_stack(l, pt, ref) <= abs(x_out - base) + 1e-6)
        stack = window_stack(L, pt, ref)
        sst = set_stack(abs(x_open + s * stack - base))
        x_tube, x_seat = base + s * sst["tube"], base + s * sst["seat"]
        for h in holes:
            y, z = float(h["opening"][1]), float(h["opening"][2])
            sleeves.append(C.cut(C.cylinder((base, y, z), (x_tube, y, z), R_SLEEVE[0]),
                                 C.cylinder((base - s * 0.5, y, z), (x_tube + s * 0.5, y, z), R_SLEEVE[1])))
            if sst["washer"]:
                washers.append(washer_ring((x_tube, y, z), (x_seat, y, z)))
        yz = [(float(h["opening"][1]), float(h["opening"][2])) for h in holes]
        if member == "horn":
            back = flange_back(mesh, base, s, cy, cz)
            itf.update(horn_face_x=base, horn_tube_end_x=x_tube, bed_x=x_out, horn_holes=yz,
                       flange_r=disc_radius(mesh, *sorted((base, back - s * RIM_TRIM_PAST)), cy, cz))
        else:
            assert not sst["washer"] and abs(x_seat - x_tube) < 1e-9, sst
            itf.update(idler_face_x=base, idler_seat_x=x_seat, idler_holes=yz)
        plan[name] = dict(length_mm=L, stack_mm=stack, head_seat_x=x_seat, wheel_face_x=base, plate_out_before_x=x_out,
                          tube_mm=sst["tube"], washer_mm=sst["washer"], sleeve_line=sst["line"],
                          holes=[h.get("label") or h["hole_id"] for h in holes])
        print(f"{name}: M3x{L:g} stack {stack:.2f}; wheel face {base:.3f}, set tube {sst['tube']:g} + washer {sst['washer']:g}, "
              f"head seat {x_seat:.3f}", flush=True)
    return sleeves, washers, plan, itf


def build_right():
    import interfaces as I
    import screw_plan as SP
    from checks import bodylib as F
    import ankle_coupler as AK
    man = json.loads(VARIANT.read_text())
    body = F.Body(man)
    sys.path.insert(0, str(ROOT / "robot/body/leg"))
    import foot_roll_servo as FRS
    iface = FRS.snap_iface(I.instances(body, man))   # the horn's holes where foot_roll_servo placed them (no fit noise)
    st = SP.standards()
    pt = st["point_mm"]
    g = SP.connectors()[CONNECTOR]["groups"]["B13_horn"]
    holes = SP.hole_positions(iface, "R_" + HORN, g["holes"])
    # the refit's old sleeves (shell-pass manifest, not the variant, which carries this script's output) set the stacks
    by = {p["name"]: p for p in json.loads(SHELL_PASS.read_text())["parts"]}
    S = C.translate(MR.load_step(by["R_" + SLEEVES]["native_step"]), by["R_" + SLEEVES].get("native_step_offset_mm") or (0, 0, 0))
    h0 = holes[0]
    ref, depth = h0["reference_engagement_mm"], h0["depth_mm"]
    y_face = h0["opening"][1]
    old, keep = [], []                    # the four sleeves on the horn (axis along y), the rest on the wheel
    for sol in C.solids(S):
        b = bbox(sol)
        c = ((b[0] + b[3]) / 2, (b[2] + b[5]) / 2)
        (old if any(abs(c[0] - h["opening"][0]) < 0.5 and abs(c[1] - h["opening"][2]) < 0.5 for h in holes) else keep).append(sol)
    assert len(old) == 4 and len(keep) == len(C.solids(S)) - 4, (len(old), len(keep))
    floor_now = max(bbox(s)[4] for s in old) - y_face                       # the old plate floor under the sleeves (2.8)
    lens = st["head_types"]["ISO 7380-1"]["M3"]["lengths"]
    L = min(l for l in lens if window_stack(l, pt, ref) >= floor_now - 1e-6)
    stack = window_stack(L, pt, ref)
    assert stack + depth - (L - pt) >= -1e-6, "tip passes the hole bottom"
    sst = set_stack(stack)                                                 # stack 3.0 = the set's 3 mm tube
    assert not sst["washer"], sst
    y_seat = y_face + sst["seat"]
    print(f"M3x{L:g}: ref engagement {ref}, hole depth {depth}, floor before {floor_now:.2f} -> stack {stack:.2f}, head seat y {y_seat:.2f}",
          flush=True)
    roll_sleeves = []
    for h in holes:
        x, _, z = h["opening"]
        roll_sleeves.append(C.cut(C.cylinder((x, y_face, z), (x, y_seat, z), R_SLEEVE[0]),
                                  C.cylinder((x, y_face - 0.5, z), (x, y_seat + 0.5, z), R_SLEEVE[1])))
    wheel_sleeves, wheel_washers, wheel_plan, itf = wheel_hardware(iface, st, body.mesh("R_" + WHEEL), keep)
    bore = shin_bore_r(body.mesh("R_shin_combined"), *itf["wheel_axis"])
    assert AK.EAR_R <= bore - SHIN_CLEAR + 1e-6, f"ear r {AK.EAR_R} outside the shin's bore r {bore:.3f} less {SHIN_CLEAR}"
    itf.update(roll_axis=(float(np.mean([h["opening"][0] for h in holes])), float(np.mean([h["opening"][2] for h in holes]))),
               horn_face=float(y_face), roll_seat=float(y_seat), roll_holes=[(float(h["opening"][0]), float(h["opening"][2])) for h in holes],
               sleeve_r=R_SLEEVE[0])
    P = AK.build(itf, LEVEL)
    assert C.valid(P.wrapped), "coupler is not a valid solid"
    print(f"printed volume {C.volume(P.wrapped):.0f} mm3 ({LEVEL})", flush=True)
    return dict(part=P.wrapped, sleeves=MR.compound(roll_sleeves + wheel_sleeves), washers=wheel_washers,
                plan=dict(wheel=wheel_plan, rounds=dict(by="design (robot/body/motor-refit/ankle_coupler.py)", level=LEVEL),
                          interfaces={k: v for k, v in itf.items()}, length_mm=L, stack_mm=stack, head_seat_y=y_seat,
                          plate_floor_before_mm=floor_now, tube_mm=sst["tube"], sleeve_line=sst["line"], shin_bore_r_mm=bore,
                          volume_after_mm3=C.volume(P.wrapped)))


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "parts").mkdir(exist_ok=True)
    MR.PARTS = OUT / "parts"
    r = build_right()
    recs = {}
    for side in ("R", "L"):
        parts = [(PART, r["part"], "printed"), (SLEEVES, r["sleeves"], "purchased")]
        parts += [(f"{WASHER_PART}_{i}", w, "purchased") for i, w in enumerate(r["washers"])]   # one part per washer: a set item each
        for base, shape, kind in parts:
            sh = shape if side == "R" else C.mirror_x(shape)
            nm = f"{side}_{base}"
            rec = MR.save(nm, sh, kind)
            if kind == "purchased":
                rec.update(BOM_CONFIG.mass_record(nm, C.volume(sh), "ankle-coupler-screws", fallback="HARDWARE_MATERIAL", basis="native STEP volume"))
            recs[nm] = rec
    (OUT / "records.json").write_text(json.dumps(dict(plan=r["plan"], records=recs), indent=1) + "\n")
    print("wrote", OUT / "records.json", flush=True)



def swap_parts(parts):
    """The manifest part list with the ankle coupler + sleeves of both sides replaced by the edited ones (offset 0), the washers
    under the wheel-horn screw heads added after the sleeves, and the coupler's wheel-horn head seat recorded (screw_seat_planes:
    the generated screws seat on the washers, which are not among the clamped parts connector_screws.json names)."""
    if not (OUT / "records.json").exists():   # derived output not built here: keep the manifest buildable, say so loudly
        print(f"WARNING ankle coupler: {(OUT / 'records.json').relative_to(ROOT)} missing, the UNEDITED coupler stays in the "
              "manifest; run `.venv/bin/python -B robot/body/motor-refit/ankle_coupler_screws.py build` (T-9wpegg) first")
        return parts
    built = json.loads((OUT / "records.json").read_text())
    recs, wplan = built["records"], built["plan"]["wheel"]
    res = []
    for p in parts:
        if p["name"][2:].startswith(WASHER_PART + "_"):   # a manifest that already carries them: added again below
            continue
        if p["name"] in recs:
            q = dict(p); q.update(recs[p["name"]]); q.pop("native_step_offset_mm", None); q.pop("placement_offset_mm", None)
            q["ankle_coupler_screws"] = "edited by robot/body/motor-refit/ankle_coupler_screws.py (T-9wpegg, T-kmcn4j)"
            if p["name"][2:] == PART:
                m = -1.0 if p["name"].startswith("L_") else 1.0
                q["screw_seat_planes"] = {g: [0, m * pl["head_seat_x"]] for g, pl in wplan.items()
                                          if isinstance(pl, dict) and pl.get("washer_mm")}
            res.append(q)
            if p["name"][2:] == SLEEVES:            # the washers after their sleeves (none in an older build the bootstrap pass reads)
                for nm in sorted(k for k in recs if k.startswith(p["name"][:2] + WASHER_PART + "_")):
                    w = dict(q); w.update(recs[nm])
                    w.update(name=nm, physical_part_id=nm, bom_group=p["name"][:2] + WASHER_PART, role="standard_nominal", hardware_kind="washer",
                             material=f"ISO 7092 M3 washer 3.2 / 6.0 x 0.5 ({BOM_CONFIG.material(nm, 'ankle-coupler-screws', fallback='HARDWARE_MATERIAL')})",
                             manufacturing="ISO 7092 M3 washer (bought) under an ankle-pitch horn screw head, on its sleeve tube's end")
                    res.append(w)
        else:
            res.append(p)
    return res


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
    sys.path.insert(0, str(ROOT / "robot/body/leg"))
    import roll_flip_checks as RF
    res = [p for p in swap_parts(parts) if not (p["name"][2:].startswith("B13_output_NBK_M3x4_H0p8_") and p["role"] == "fastener_proxy")]
    with only_connector():
        rows, _ = RF.hip_screws(res, man)
    return res + rows


def apply(variant: Path = VARIANT, out: Path | None = None):
    """Patch a roll-flip variant manifest in place (or into `out`)."""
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
