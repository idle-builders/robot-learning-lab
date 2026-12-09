"""Shin frame (R/L_shin_combined): screwed to both flanges of the knee ST3025 output wheel, as the ankle coupler is to the
ankle wheel (ankle_coupler_screws.py, Idle T-kmcn4j).

When motor_refit.py put the Waveshare ST3025 at the knee it dropped the r1 horn screws: the shin frame kept 8 steel sleeves
on the wheel's bolt circles (2.0 long, ending 2.15 mm short of the horn flange on the horn hub's plane and 0.2 mm short of
the idler face) and only the knee cap's M3x8 (thigh_shell.py cap_mount, ST3025.idler-z.2) went into the wheel. This script
edits the refit STEP with the exact B-rep operations of the ankle (cad_ops), every hole position from the standard-part
definition of the registered knee wheel (robot/actuators/interfaces/standard-parts.json):

  holes     the knee wheel registers as its horn member (interfaces.instances: the horn alone fits it tighter than the whole
            output, rms 0.021 against 0.032, both with every hole located), so the idler holes are the horn's registration
            applied to the idler rows of the same definition, as cap_mount places the cap's hole.
  screws    ISO 7380-1 M3 on three horn holes (ST3025.horn+z.1, .3, .4 on the right, tapped through the 2.95 flange) and on the
            idler holes ST3025.idler-z.1, .3, .4 (tapped through 3.5); ST3025.idler-z.2 keeps the knee cap's M3x8 and its stack (owner-
            approved cap: its sleeve on the frame's sleeve end at CAP_FACE_X is not moved). The length is the longest standard
            length whose reference-engagement window (screw_plan: stack = L - point - reference engagement) fits between the
            wheel face and the frame plate's outer face (the plate is not thickened); the sleeve is the shop length that fills
            that stack from the measured wheel face (shop_sleeves.py: never longer, at most 0.5 shorter), the head seat sits
            on the sleeve end and screw_plan.choose_length takes the final length and engagement from that stack.
  sleeves   304 shop sleeves 4.5 x 3.1 (robot/body/checks/data/shop_sleeves.json) from the wheel face to the head seat; the cap
            hole's sleeve stays where it was (the cap's sleeve stands on its end), now a shop 4.5 x 3.1 x 2.
  rings     a printed ring about the knee axis from each plate to the measured flange face (the plates stood off the faces:
            horn side 2.15 mm, the horn hub's height; idler side 0.2 mm), so every sleeve ends on the flange face; the horn
            ring stays HUB_CLEAR off the hub, both stay RING_INSET inside the plate disc's outline.
  pockets   a pocket of the press tip's radius (press_lib TIP_D / 2 + clearance) around each head from the head seat outward
            (hex-key access and press-tool path in one cut); where it reaches the knee disc's outline (r 10.5 against the head
            pocket's 11.05) it runs on radially as a slot of its own width through the rim (no feather edge).
  centre    each plate's central hole is closed to WHEEL_CENTRE_R (the horn and idler centre screws stay reachable).
  channel   the frame slides onto the wheel along HUB_SLIDE (+y, step p025) and the horn hub (r 4.0, 2.0 tall) sweeps through the
            horn-side ring on the way: a channel of hub radius + HUB_CHANNEL_CLEAR through the ring, from the flange face to the
            plate face, open along the slide; the one horn hole it crosses (R horn+z.2, L horn+z.4) gets no screw and no sleeve and
            the frame's old bore there is filled (owner 2026-12-09, candidate D).

The L parts are the mirror (x -> -x) of the R ones, as in the motor refit; the L screws are the mirrored R screws, each matched
to the L wheel's own registered hole.

  recreate:  .venv/bin/python -B robot/body/motor-refit/knee_shin_screws.py build   (parts + records.json in OUT)
  compose:   add_parts (knee_shin_screws.bom.yaml compose entry knee-shin-screws, stage roll-flip)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "robot/body/fastening"))
sys.path.insert(0, str(ROOT / "robot/body"))
sys.path.insert(0, str(ROOT / "robot/body/bom"))
import cad_ops as C  # noqa: E402
import motor_refit as MR  # noqa: E402
import bom_config as BOM_CONFIG  # noqa: E402
CFG = BOM_CONFIG.section("knee-shin-screws")   # configured values: robot/body/motor-refit/knee_shin_screws.bom.yaml config:

OUT = ROOT / "artifacts/robot/body/leg/knee-shin-screws"
SHELL_PASS = ROOT / "artifacts/robot/body/ape-proportions/shell-pass/assembly-parts.json"
PART, SLEEVES, WHEEL = CFG["PART"], CFG["SLEEVES"], CFG["WHEEL"]
STANDARD = CFG["STANDARD"]
GROUPS = CFG["GROUPS"]
CAP_HOLE = CFG["CAP_HOLE"]
HEAD = CFG["HEAD"]
SLEEVE_OD = CFG["SLEEVE_OD"]
TIP_R = CFG["TIP_R"]
FILLET_R = CFG["FILLET_R"]
POCKET_TOP = CFG["POCKET_TOP"]
HUB_CLEAR = CFG["HUB_CLEAR"]
RING_INSET = CFG["RING_INSET"]
RING_EMBED = CFG["RING_EMBED"]
CENTRE_OLD_R = CFG["CENTRE_OLD_R"]
SLOT_WITHIN = CFG["SLOT_WITHIN"]
WHEEL_CENTRE_R = CFG["WHEEL_CENTRE_R"]
HUB_SLIDE = CFG["HUB_SLIDE"]
HUB_CHANNEL_CLEAR = CFG["HUB_CHANNEL_CLEAR"]


def bbox(s):
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    b = Bnd_Box(); BRepBndLib.Add_s(s, b)
    return np.array(b.Get(), float)


def axis_ring(xa, xb, cy, cz, r_in, r_out):
    """Annulus about the knee axis (along x) from xa to xb; seams at 45 deg between the hole axes (ankle_coupler_screws.axis_cylinder)."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    xa, xb = sorted((float(xa), float(xb)))
    cyl = lambda r, a, b: BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(a, cy, cz), gp_Dir(1, 0, 0), gp_Dir(0, 1, 1)), float(r), float(b - a)).Shape()
    outer = cyl(r_out, xa, xb)
    return C.cut(outer, cyl(r_in, xa - 1.0, xb + 1.0)) if r_in > 0 else outer


def slide_side(cy, cz, p, half_w):
    """True when the point p (y, z) lies on the slide-on side of the axis (cy, cz), within half_w of the line along HUB_SLIDE."""
    d = np.asarray(HUB_SLIDE, float)[1:]; d = d / np.linalg.norm(d)
    u = np.asarray(p, float) - [cy, cz]
    return float(u @ d) > 0 and abs(float(u @ [-d[1], d[0]])) < half_w


def hub_channel(xa, xb, cy, cz, r, length=30.0):
    """The horn hub's sweep while the frame slides on along HUB_SLIDE: a cylinder of radius r about the axis between xa and xb,
    run out along the slide direction as a strip of its own width (design kit: a hub that passes a clamping ring)."""
    d = np.array([0.0, *np.asarray(HUB_SLIDE, float)[1:]]); d /= np.linalg.norm(d)
    perp = np.array([0.0, -d[2], d[1]])
    a, b = np.array([xa, cy, cz]) - perp * r, np.array([xb, cy, cz]) + perp * r + d * length
    return C.fuse(C.box(np.minimum(a, b), np.maximum(a, b)), C.cylinder((xa, cy, cz), (xb, cy, cz), r))


def pocket_along_x(x_seat, s, y, z, x_end, r, fr, out=None):
    """Pocket cutter along x: cylinder r from the head seat x_seat outward to x_end, its edge at the seat rounded by fr. With
    out = (unit radial direction in y-z, length): the pocket runs on radially as a slot of the same width past the plate's outline,
    so where it breaks through the knee disc's rim its walls meet the outline steeply (a round pocket nearly tangent to the outline
    left 0.05 mm feather edges there)."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    cyl = C.cylinder((x_seat, y, z), (x_end, y, z), r)
    if out is not None:
        (uy, uz), L = out
        n = np.array([np.sign(x_end - x_seat), 0.0, 0.0]); u = np.array([0.0, uy, uz]); v = np.cross(n, u)
        o = np.array([x_seat, y, z]) - v * r
        box = BRepPrimAPI_MakeBox(gp_Ax2(gp_Pnt(*o), gp_Dir(*n), gp_Dir(*u)), float(L), float(2 * r), float(abs(x_end - x_seat))).Shape()
        cyl = C.fuse(cyl, box)
    mk = BRepFilletAPI_MakeFillet(cyl)
    ex = TopExp_Explorer(cyl, TopAbs_EDGE)
    while ex.More():
        e = TopoDS.Edge_s(ex.Current()); c = BRepAdaptor_Curve(e)
        mid = c.Value(0.5 * (c.FirstParameter() + c.LastParameter()))
        if abs(c.Value(c.FirstParameter()).X() - x_seat) < 1e-6 and abs(mid.X() - x_seat) < 1e-6:
            mk.Add(fr, e)
        ex.Next()
    mk.Build()
    assert mk.IsDone()
    return mk.Shape()


def wheel_face(mesh, opening, axis_out, ring=3.0, n=8):
    """x of the flange face around a hole: median of the first hit of axial rays on a ring around the hole opening."""
    a = np.asarray(axis_out, float); o = np.asarray(opening, float)
    pts = [o + np.array([0.0, ring * np.cos(t), ring * np.sin(t)]) + a * 8.0 for t in np.linspace(0, 2 * np.pi, n, endpoint=False)]
    loc, _, _ = mesh.ray.intersects_location(pts, [-a] * n, multiple_hits=False)
    return float(np.median(loc[:, 0]))


def wheel_holes(iface, side):
    """Every mount hole (horn and idler, not the centres) of the registered knee wheel, body frame: the instance transform
    applied to the standard part's rows (the instance registers as its horn member; see the module doc)."""
    defs = json.loads((ROOT / "robot/actuators/interfaces/standard-parts.json").read_text())["motors"][STANDARD]
    inst = next(i for i in iface["instances"] if i["part"] == side + WHEEL)
    T = np.asarray(inst["transform"], float)
    out = {}
    for h in defs["mount_holes"]:
        if h["member"] in GROUPS and not h.get("centre"):
            a = T[:3, :3] @ np.asarray(h["axis_out"], float)
            out[h["hole_id"]] = dict(label=h["hole_id"], member=h["member"], thread=h["thread"],
                                     opening=T[:3, :3] @ np.asarray(h["opening_mm"], float) + T[:3, 3], axis_out=a / np.linalg.norm(a),
                                     depth_mm=h["modelled_depth_mm"], reference_engagement_mm=h["reference_engagement_mm"],
                                     terminal_material=h["terminal_material"], registered_member=inst["member"],
                                     registration_rms_mm=inst["fit_rms_mm"])
    return out


def plate_radius(shin, cy, cz, xs):
    """Outline radius of the frame's knee disc: over the angles where the plate is a disc (outline within 15 mm of the axis),
    the smallest outline radius found in sections at xs."""
    rs = []
    for x in xs:
        sec = shin.section(plane_origin=[x, 0, 0], plane_normal=[1, 0, 0])
        v = np.asarray(sec.vertices)[:, 1:] - [cy, cz]
        d = np.hypot(v[:, 0], v[:, 1]); a = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
        for a0 in range(-180, 180, 10):
            s = (a >= a0) & (a < a0 + 10) & (d > 9.5) & (d < 20.0)     # beyond the sleeve bores (bolt circle 7 + 2.25)
            if s.any() and d[s].max() < 15.0:
                rs.append(float(d[s].max()))
    return min(rs)


def outline_distance(shin, x, y, z, u, start=2.4):
    """Distance from a hole axis (x, y, z) to the frame's outline along the radial direction u (y-z): an in-plane ray from inside
    the plate material beyond the bore."""
    o = np.array([x, y + start * u[0], z + start * u[1]])
    loc, _, _ = shin.ray.intersects_location([o], [[0.0, u[0], u[1]]], multiple_hits=False)
    return float(start + np.linalg.norm(loc[0] - o)) if len(loc) else np.inf


def plate_face_near_centre(shin, cy, cz, s, x_in, r=4.6):
    """x of the plate's outer face just outside its central hole: first hit of axial rays from outside, between the holes."""
    o = [[x_in + s * 20.0, cy + r * np.cos(t), cz + r * np.sin(t)] for t in np.radians([45, 135, 225, 315])]
    loc, _, _ = shin.ray.intersects_location(o, [[-s, 0.0, 0.0]] * 4, multiple_hits=False)
    return float(np.median(loc[:, 0]))


def build_right():
    import interfaces as I
    import screw_plan as SP
    import shop_sleeves as SS
    from checks import bodylib as F
    man = json.loads(SHELL_PASS.read_text())
    body = F.Body(man)
    iface = I.instances(body, man)
    holes = wheel_holes(iface, "R_")
    spec = SP.screw_spec("M3", "M", HEAD)
    pt, lens = spec["point_mm"], spec["lengths"]
    by = {p["name"]: p for p in man["parts"]}

    def load(name):                       # body frame: the manifest's native offset applied once, saved with offset 0
        s = MR.load_step(by[name]["native_step"])
        return C.translate(s, by[name].get("native_step_offset_mm") or (0, 0, 0))
    P, S = load("R_" + PART), load("R_" + SLEEVES)
    wheel, shin = body.mesh("R_" + WHEEL), body.mesh("R_" + PART)
    knee = next(j for j in man["joints"] if j["name"] == "R_knee")
    cy, cz = float(knee["origin_world_mm"][1]), float(knee["origin_world_mm"][2])
    old, keep = {}, []                    # the frame's 8 knee sleeves (one per hole) and its other sleeves
    for sol in C.solids(S):
        b = bbox(sol); c = (b[:3] + b[3:]) / 2
        hit = [k for k, h in holes.items() if abs(c[1] - h["opening"][1]) < 0.5 and abs(c[2] - h["opening"][2]) < 0.5
               and abs(c[0] - h["opening"][0]) < 6.0]
        if hit:
            old[hit[0]] = (sol, b)
        else:
            keep.append(sol)
    assert len(old) == 8, sorted(old)
    plate_r = plate_radius(shin, cy, cz, [float(np.mean([old[k][1][0], old[k][1][3]])) for k in (GROUPS["horn"][0], GROUPS["idler"][0])])
    ring_r = plate_r - RING_INSET
    print(f"knee wheel registered as {holes[CAP_HOLE]['registered_member']} (rms {holes[CAP_HOLE]['registration_rms_mm']}); "
          f"plate disc r {plate_r:.2f} -> rings r {ring_r:.2f}", flush=True)
    add, pockets, bores, sleeves, plan, screws, channels, empty = [], [], [], [], {}, [], [], []
    for member, labels in GROUPS.items():
        hs = [holes[k] for k in labels]
        s = float(np.sign(hs[0]["axis_out"][0]))
        ref, depth = hs[0]["reference_engagement_mm"], hs[0]["depth_mm"]
        x_open = float(np.median([h["opening"][0] for h in hs]))
        face = float(np.median([wheel_face(wheel, h["opening"], h["axis_out"]) for h in hs]))
        x_in = min(old[k][1][0] for k in labels) if s > 0 else max(old[k][1][3] for k in labels)     # plate face toward the wheel
        x_out = max(old[k][1][3] for k in labels) if s > 0 else min(old[k][1][0] for k in labels)    # plate face away from it
        # the plate is not thickened: the longest standard length whose window stack fits between the wheel face and the plate's outer face
        win = lambda L: L - pt - ref
        L0 = max(L for L in lens if 1.0 <= win(L) and (x_open + s * win(L) - face) * s <= (x_out - face) * s + 1e-6)
        # the span to 0.01 mm: the registration's noise (~0.003) must not drop a sleeve that fills the window exactly to the next shorter size
        ss = SS.shop_sleeve("M3", round((x_open + s * win(L0) - face) * s, 2), od=SLEEVE_OD)
        x_seat = face + s * ss["pieces"] * ss["length"]
        stack = (x_seat - x_open) * s
        pick = SP.choose_length(stack, depth, ref, lens, pt)
        hub_r = None
        if (face - x_in) * s < -0.5:      # the plate stands off the flange: the ring fills the gap, off the hub where there is one
            sec = wheel.section(plane_origin=[face + s * 1.0, 0, 0], plane_normal=[1, 0, 0])
            hub_r = float(np.hypot(*(np.asarray(sec.vertices)[:, 1:] - [cy, cz]).T).max()) if sec is not None else 0.0
        r_in = (hub_r + HUB_CLEAR) if hub_r else WHEEL_CENTRE_R
        add.append(axis_ring(face, x_in + s * RING_EMBED, cy, cz, r_in, ring_r))
        channel_r = None
        if hub_r:                         # the hub sweeps through the ring as the frame slides on: a channel up to the plate face
            channel_r = hub_r + HUB_CHANNEL_CLEAR
            channels.append(hub_channel(*sorted((face - s * 1.0, x_in)), cy, cz, channel_r))
        x_centre = plate_face_near_centre(shin, cy, cz, s, x_in)
        add.append(axis_ring(x_in, x_centre, cy, cz, WHEEL_CENTRE_R, CENTRE_OLD_R + 0.3))        # the plate's centre closed to WHEEL_CENTRE_R
        pockets.append(C.cylinder((x_in - s * 1.0, cy, cz), (x_centre + s * 1.0, cy, cz), WHEEL_CENTRE_R))
        print(f"{member}: M3x{pick['length_mm']:g} (window M3x{L0:g}), sleeve {ss['length']:g} x {ss['pieces']} (shop, recess {ss['recess']}), "
              f"stack {stack:.3f} from the opening x {x_open:.2f}; flange face {face:.2f}, plate {x_in:.2f}..{x_out:.2f}, head seat {x_seat:.2f}, "
              f"engagement {pick['engagement_mm']} (ref {ref}), tip margin {pick['tip_margin_mm']}, hub r {hub_r}", flush=True)
        rows = []
        for i, k in enumerate(labels):
            h = holes[k]
            # bores, pockets and sleeves on the frame's own bore axis (the r1 bolt circle): the registered opening lies within a few
            # um of it, and a bore 0.003 mm off the old one left 0.05 mm2 crescents that gmsh could not mesh (PLC error)
            ob = old[k][1]; y, z = float((ob[1] + ob[4]) / 2), float((ob[2] + ob[5]) / 2)
            assert np.hypot(y - h["opening"][1], z - h["opening"][2]) < 0.05, (k, y, z, h["opening"])
            # the old bore (dia 4.496) filled first, so the new one is cut into solid: a bore cut 0.002 mm wider than the old one
            # left the old face in pieces at the ring's embed end, and gmsh could not close the right frame's 1D mesh there
            add.append(C.cylinder((x_in - s * 0.1, y, z), (x_out, y, z), SLEEVE_OD / 2 + 0.3))
            if channel_r and slide_side(cy, cz, (y, z), channel_r + SLEEVE_OD / 2):
                # the hole in the hub's path (owner 2026-12-09, candidate D): no screw, no sleeve, its old bore filled
                empty.append(k)
                rows.append(dict(hole=k, screw=None, note=f"in the horn hub's slide-on channel (r {channel_r:.2f} along {HUB_SLIDE}): "
                                                           "left empty, the frame's old bore filled"))
                continue
            if k == CAP_HOLE:             # the cap's stack stays: its frame sleeve where it was, the bore through the ring
                a0, a1 = (ob[0], ob[3]) if s > 0 else (ob[3], ob[0])
                bores.append(C.cylinder((face - s * 0.5, y, z), (x_out + s * 0.5, y, z), SLEEVE_OD / 2))
                sleeves.append(C.cut(C.cylinder((a0, y, z), (a1, y, z), SLEEVE_OD / 2),
                                     C.cylinder((a0 - s * 0.5, y, z), (a1 + s * 0.5, y, z), SS.inner("M3", SLEEVE_OD) / 2)))
                rows.append(dict(hole=k, screw=None, sleeve_from_x=round(float(a0), 3), sleeve_to_x=round(float(a1), 3),
                                 sleeve_gap_to_face_mm=round(float((a0 - face) * s), 3),
                                 note="the knee cap's M3x8 (thigh_shell.py cap_mount) is this hole's screw; its stack is unchanged"))
                continue
            u = np.array([y - cy, z - cz]); d = float(np.linalg.norm(u)); u = u / d
            edge = outline_distance(shin, (x_in + x_out) / 2, y, z, u)          # the plate's outline outward of the hole
            pockets.append(pocket_along_x(x_seat, s, y, z, x_out + s * POCKET_TOP, TIP_R, FILLET_R,
                                          out=(u, edge + 2.0) if edge < TIP_R + SLOT_WITHIN else None))
            bores.append(C.cylinder((face - s * 0.5, y, z), (x_seat + s * 0.5, y, z), SLEEVE_OD / 2))
            sleeves.append(C.cut(C.cylinder((face, y, z), (x_seat, y, z), SLEEVE_OD / 2),
                                 C.cylinder((face - s * 0.5, y, z), (x_seat + s * 0.5, y, z), SS.inner("M3", SLEEVE_OD) / 2)))
            sp = dict(thread="M3", family="M", head_standard=HEAD, head_dia_mm=spec["dk"], head_height_mm=spec["k"],
                      countersunk=spec["countersunk"], point_mm=pt, opening=np.asarray(h["opening"], float),
                      axis_out=np.asarray(h["axis_out"], float), stack_mm=float((x_seat - h["opening"][0]) * s),
                      hole_id=f"R_{WHEEL}:{k}", label=k, member=member, index=i, terminal_material=h["terminal_material"],
                      hole_depth_mm=depth, reference_engagement_mm=ref,
                      **SP.choose_length(float((x_seat - h["opening"][0]) * s), depth, ref, lens, pt))
            screws.append(sp)
            rows.append(dict(hole=k, screw=f"M3x{sp['length_mm']:g}", sleeve_from_x=round(face, 3), sleeve_to_x=round(x_seat, 3),
                             engagement_mm=sp["engagement_mm"], tip_margin_mm=sp["tip_margin_mm"],
                             outline_from_hole_mm=round(edge, 2), pocket_runs_through_rim=bool(edge < TIP_R + SLOT_WITHIN)))
        plan[member] = dict(length_mm=pick["length_mm"], window_length_mm=L0, sleeve=ss, stack_mm=round(stack, 3), head_seat_x=round(x_seat, 3),
                            flange_face_x=round(face, 3), opening_x=round(x_open, 3), plate_in_x=round(float(x_in), 3),
                            plate_out_x=round(float(x_out), 3), hub_r_mm=hub_r, ring_r_mm=[round(r_in, 3), round(ring_r, 3)], holes=rows,
                            hub_channel_r_mm=round(channel_r, 3) if channel_r else None)
    v0 = C.volume(P)
    P = C.fuse(P, *add)
    P = C.cut_many(P, pockets + bores)
    assert len(empty) == 1, f"the horn hub's channel should cross exactly one horn hole, crosses {empty}"
    P = C.cut(P, *channels)
    P = C.largest_solid(P)
    assert C.valid(P), "edited shin frame is not a valid solid"
    print(f"printed volume {v0:.0f} -> {C.volume(P):.0f} mm3, solids {C.n_solids(P)}", flush=True)
    plan.update(empty_hole=empty[0], hub_slide=HUB_SLIDE, plate_disc_r_mm=round(plate_r, 3), volume_before_mm3=round(v0, 1), volume_after_mm3=round(C.volume(P), 1),
                registered_member=holes[CAP_HOLE]["registered_member"])
    return dict(part=P, sleeves=MR.compound(keep + sleeves), screws=screws, plan=plan, iface_L=wheel_holes(iface, "L_"))


def screw_name(side, sp):
    return f"{side}knee_{sp['member']}_M3x{sp['length_mm']:g}_{sp['index']}"


def save_screw(name, mesh):
    f = OUT / "parts" / f"{name}.npz"
    np.savez_compressed(f, vertices=np.asarray(mesh.vertices, float), faces=np.asarray(mesh.faces, np.int64))
    return dict(mesh=str(f.relative_to(ROOT)), mesh_sha256=hashlib.sha256(f.read_bytes()).hexdigest(), mesh_units="mm",
                bounds_mm=[np.round(mesh.bounds[0], 3).tolist(), np.round(mesh.bounds[1], 3).tolist()])


def screw_rows(screws, iface_L):
    import screw_plan as SP
    rho = SP.standards()["density_g_cm3"] * 1e-3      # g/mm3
    rows = {}
    for sp in screws:
        m = SP.screw_mesh(sp)
        for side in ("R_", "L_"):
            ms = m.copy()
            hole_id = sp["hole_id"]
            if side == "L_":
                ms.apply_transform(np.diag([-1.0, 1.0, 1.0, 1.0]))
                if ms.volume < 0:
                    ms.invert()
                o = np.asarray(sp["opening"], float) * [-1.0, 1.0, 1.0]
                lb, d = min(((k, float(np.linalg.norm(h["opening"] - o))) for k, h in iface_L.items()), key=lambda q: q[1])
                assert d < 0.3, f"no L knee wheel hole within 0.3 mm of the mirrored {sp['label']} ({d:.3f})"
                hole_id = f"L_{WHEEL}:{lb}"
            nm = screw_name(side, sp)
            lbl = f"M3x{sp['length_mm']:g}"
            rows[nm] = dict(name=nm, physical_part_id=nm, bom_group=nm, owning_link=f"{side}shin", role="fastener_proxy",
                            **save_screw(nm, ms), volume_mm3=round(float(ms.volume), 3), mass_kg=round(float(ms.volume) * rho * 1e-3, 7),
                            material=f"{HEAD} {lbl} (hex socket button head on the shop sleeve) through the shin frame into the knee wheel's "
                                     f"{hole_id.split(':')[1]} ({sp['terminal_material']}, M3 tapped through {sp['hole_depth_mm']} mm); head dk "
                                     f"{sp['head_dia_mm']} x k {sp['head_height_mm']}, shank dia 3, {sp['point_mm']} mm point (envelope)",
                            color=[195, 204, 214, 255], display_group="mechanism", display_groups=["mechanism"],
                            overlay_id="actuators_and_hardware", parent_assembly="complete_fdm_ape_body_assembly",
                            inspection_reference=False, mass_basis=f"mesh volume x {rho * 1e3:g} g/cm3",
                            roll_flip="generated at the knee wheel's defined hole by robot/body/motor-refit/knee_shin_screws.py",
                            screw_plan={k: (round(float(sp[k]), 3) if isinstance(sp[k], (float, np.floating)) else sp[k])
                                        for k in ("thread", "head_standard", "length_mm", "stack_mm", "engagement_mm",
                                                  "reference_engagement_mm", "hole_depth_mm", "tip_margin_mm", "shortfall_mm",
                                                  "overrun_mm", "stack_change_to_fit_mm")} | dict(hole_id=hole_id, thread_label="M3"))
    return rows


def build():
    (OUT / "parts").mkdir(parents=True, exist_ok=True)
    MR.PARTS = OUT / "parts"
    r = build_right()
    recs = {}
    for side in ("R", "L"):
        for base, key, kind in ((PART, "part", "printed"), (SLEEVES, "sleeves", "purchased")):
            sh = r[key] if side == "R" else C.mirror_x(r[key])
            nm = f"{side}_{base}"
            rec = MR.save(nm, sh, kind)
            if kind == "purchased":
                rec.update(BOM_CONFIG.mass_record(nm, C.volume(sh), "knee-shin-screws", fallback="HARDWARE_MATERIAL", basis="native STEP volume"))
            recs[nm] = rec
    screws = screw_rows(r["screws"], r["iface_L"])
    plan = json.loads(json.dumps(r["plan"], default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    (OUT / "records.json").write_text(json.dumps(dict(plan=plan, records=recs, screws=screws), indent=1) + "\n")
    print("wrote", OUT / "records.json", flush=True)


def add_parts(man):
    """compose entry `knee-shin-screws` (knee_shin_screws.bom.yaml): the shin frames + sleeves of both legs replaced by the
    edited ones (offset 0) and their knee wheel screws added."""
    if not (OUT / "records.json").exists():   # derived output not built here: keep the manifest buildable, say so loudly
        msg = (f"WARNING knee shin screws: {(OUT / 'records.json').relative_to(ROOT)} missing, the UNEDITED shin frame stays in the "
               "manifest without its knee wheel screws; run `.venv/bin/python -B robot/body/motor-refit/knee_shin_screws.py build` first")
        print(msg)
        return [msg]
    built = json.loads((OUT / "records.json").read_text())
    recs, screws = built["records"], built["screws"]
    parts = []
    for p in man["parts"]:
        if p["name"] in screws:
            continue
        if p["name"] in recs:
            p = dict(p); p.update(recs[p["name"]]); p.pop("native_step_offset_mm", None); p.pop("placement_offset_mm", None)
            p["knee_shin_screws"] = "edited by robot/body/motor-refit/knee_shin_screws.py"
        parts.append(p)
    man["parts"] = parts + list(screws.values())
    return [f"{n}: replaced by knee_shin_screws.py" for n in recs] + [f"{n}: {s['screw_plan']['length_mm']:g} mm into {s['screw_plan']['hole_id']}"
                                                                     for n, s in screws.items()]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["build"])
    ap.parse_args()
    build()
