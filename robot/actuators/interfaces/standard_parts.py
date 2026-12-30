"""Standard-part interface definitions: where every purchased part can be screwed to (owner 2026-11-18, Idle T-ze9wtj).

Each motor is defined from its own official STEP (owner): every tapped hole that opens on the part's outside is read
from the B-rep (position of its opening, outward axis, tap diameter, modelled depth), labelled by member (case / horn /
idler) and face, and given its thread and the maximum tap depth from the maker's drawing. Case-assembly screws (holes the
servo's own screws occupy) are listed separately and are not mount holes. Generic hardware (screw, washer, nut, sleeve
families) is defined from ISO / maker tables below.

  .venv/bin/python -B robot/actuators/interfaces/standard_parts.py      # writes standard-parts.json next to this file
  .venv/bin/python -B robot/actuators/interfaces/standard_parts.py --candidates   # writes candidate-parts.json (CAD
                                                                                 # studies; body generators don't read it)

Frames: each motor's definition is in its official STEP's own frame (mm); the mount check registers every instance in
the body to that frame. Sources (URL, sha256, retrieval date) are in sources.json; the files live in
artifacts/robot/actuators/interfaces/sources/ (external inputs, kept in the private store).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SRC = ROOT / "artifacts/robot/actuators/interfaces/sources"
OUT = HERE / "standard-parts.json"

# tap drill (modelled hole) diameter -> thread
TAP = [(1.25, 1.45, "M1.7"), (1.55, 1.75, "M2"), (2.0, 2.15, "M2.5"), (2.4, 2.6, "M3")]

# Generic hardware. Clearance and head sizes: ISO 273 (fine..medium), ISO 7380 / ISO 7045 / ISO 4762 heads; PA = B-PA
# thread-forming screws for plastics (major dia 2.0 for PA2), pilot hole per maker guidance ~0.8 d.
SCREW_FAMILIES = {
    "M1.7": dict(major_dia_mm=1.7, tap_dia_mm=1.35, clearance_dia_mm=[1.85, 2.0], head_dia_mm=[3.0, 3.4]),
    "M2": dict(major_dia_mm=2.0, tap_dia_mm=1.6, clearance_dia_mm=[2.2, 2.4], head_dia_mm=[3.5, 3.8]),
    "PA2": dict(major_dia_mm=2.0, tap_dia_mm=1.6, clearance_dia_mm=[2.2, 2.4], head_dia_mm=[3.5, 3.8],
                note="thread-forming screw for plastics; terminal is a 1.6-1.7 mm pilot hole in plastic, no nut"),
    "M2.5": dict(major_dia_mm=2.5, tap_dia_mm=2.05, clearance_dia_mm=[2.7, 2.9], head_dia_mm=[4.5, 5.0]),
    "M3": dict(major_dia_mm=3.0, tap_dia_mm=2.5, clearance_dia_mm=[3.2, 3.4], head_dia_mm=[5.5, 5.7]),
    "M4": dict(major_dia_mm=4.0, tap_dia_mm=3.3, clearance_dia_mm=[4.3, 4.5], head_dia_mm=[7.0, 7.6]),
}
# reference thread engagement (mm) by the material of the terminal, as a multiple of the major diameter
ENGAGEMENT_REF = {"aluminium": 1.5, "steel": 1.0, "plastic": 2.0, "brass": 1.5}
SLEEVE = dict(material="304 stainless tube, pressed in (owner M-pxbsxq)", rule="every hole where a printed part is "
              "clamped under a screw head or nut carries one; holes a screw threads into carry none (owner 2026-11-18)",
              bore_for={"M2": [2.2, 2.4], "PA2": [2.2, 2.4], "M2.5": [2.7, 2.9], "M3": [3.2, 3.4]},
              head_bearing="the head (or washer) should bear on the sleeve's steel end: report the bearing ring width "
                           "min(head r, sleeve outer r) - sleeve inner r (mm)")

# Motors. members: solid indices of the official STEP; case_screws: hole openings the servo's own screws occupy (not
# mount holes), as (x, y, z) within 0.3 mm; drawing: thread / max tap depth per member+face from the maker's drawing.
MOTORS = {
    "ST3025": dict(
        maker="Waveshare (Feetech ST-3025-C002)", tiers=["fast leg: hip pitch, knee, ankle pitch"],
        step="artifacts/cove50-engineering-competition/elbow-studio/direct-servo/r1/source/ST3025-MODEL/ST3025-MODEL.stp",
        case_exterior=[0, 4, 5], members={"horn": [2, 7], "idler": [8, 9, 15]}, case_material="aluminium",
        horn_material="aluminium",
        frame="output axis along +z through (x 10, y 0); horn on +z",
        output_axis=((10.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        case_screws=[(s * 17.65, t * 7.65, z) for s in (-1, 1) for t in (-1, 1) for z in (-21.45, -19.45)],
        drawing=dict(source="Waveshare ST3025 product drawing (wiki); tap depths from the official STEP",
                     max_tap_depth_mm={}),
    ),
    "ST3215": dict(
        maker="Waveshare ST3215 12 V (= Feetech ST-3215 12 V, C047 case)", tiers=["light: hip yaw, ankle roll"],
        step="artifacts/robot/actuators/interfaces/sources/st3215-3d/ST3215.step",
        case_exterior=[0, 1, 2], members={"horn": [6], "idler": [7], "shaft": [5]}, case_material="plastic", horn_material="aluminium",
        frame="output axis along +y through (x -25.5, z 0); horn on +y",
        output_axis=((-25.5, 0.0, 0.0), (0.0, 1.0, 0.0)),
        case_screws=[(-32.6, 4.9, s * 9.35) for s in (-1, 1)] + [(7.25, y, s * 10.0) for s in (-1, 1) for y in (4.9, -15.1)],
        drawing=dict(source="Waveshare ST3215-2D.zip ST3215.pdf (SCS215, 2022-06-08): 4 M2 per face, horn 4-M3 on "
                            "dia 14, output 10.11 from the edge; no tap depth given", max_tap_depth_mm={}),
    ),
    "STS3250": dict(
        maker="Feetech STS3250 (ST-3250-C001)", tiers=["strong: hip roll, shoulder pitch/roll/yaw, elbow"],
        step="artifacts/robot/actuators/interfaces/sources/feetech_sts3250.step",
        case_exterior=[0, 1, 2], members={"horn": [11], "idler": [12], "shaft": [9, 10]}, case_material="aluminium", horn_material="aluminium",
        frame="output axis along +y through (x -25.5, z 0); horn on +y (same case frame as ST3215)",
        output_axis=((-25.5, 0.0, 0.0), (0.0, 1.0, 0.0)),
        case_screws=[(-32.6, y, s * 9.35) for s in (-1, 1) for y in (3.4, 4.9)] + [(7.25, 4.9, s * 10.0) for s in (-1, 1)],
        drawing=dict(source="Feetech STS3250 product specification A/0 2024-01-16 p6-7: 4-M2.0 per face, horn 4-M3 "
                            "on dia 14 (4.5 thick), idler 4-M3 (3.1), rocker screw M3x6, case aluminium. STEP is a "
                            "community model (step.parts, earthtojake); Feetech publishes none", max_tap_depth_mm={}),
    ),
    "XM335": dict(
        maker="ROBOTIS DYNAMIXEL XM335-T323-T", tiers=["neck yaw, neck pitch"],
        step="artifacts/robot/actuators/interfaces/sources/XM335.stp",
        case_exterior=[0, 1, 2], members={"horn": [5, 6], "idler": [3, 4]}, case_material="plastic", horn_material="aluminium",
        frame="output axis along +z through (x 0, y 0); horn on +z",
        output_axis=((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        case_screws=[],
        drawing=dict(source="ROBOTIS XM335.pdf (2026-01-12): horn 4-M2 TAP DP4.5 PCD 12; idler 4-M2 TAP DP2 PCD 12; "
                            "side/back/bottom M2 TAP DP2; 2-M1.7 TAP DP3 front and rear",
                     max_tap_depth_mm={"horn": 4.5, "idler": 2.0, "case:M2": 2.0, "case:M1.7": 3.0}),
    ),
    "RS05": dict(
        maker="RobStride 05 (RS05) quasi-direct-drive joint module, CAN 2.0",
        tiers=["quasi-direct drive: hip pitch, knee, ankle pitch (parallel/rs05)"],
        step="artifacts/robot/actuators/interfaces/derived/RS05-case-output.step",
        case_exterior=[0], members={"horn": [1]}, case_material="aluminium", horn_material="aluminium",
        frame="output axis along +z through (0, 0); output flange face z 30.5 with three dia 4 dowel pins on dia 19 to z 33.5 (the STEP; the maker drawing's "
              "dia 19); back face z -13.5; body dia 46, 44 long + 3 dowels (maker drawing). The maker's "
              "one fused solid is split into case and output flange (split_rs05)",
        output_axis=((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        case_screws=[],
        taps=TAP + [(3.25, 3.4, "M4")],
        min_depth_mm=1.0,
        screw_families={"M4": dict(major_dia_mm=4.0, tap_dia_mm=3.3, clearance_dia_mm=[4.3, 4.5],
                                   head_dia_mm=[7.0, 7.6])},
        extra=dict(mass_g=191.0, mass_source="RS05 User Manual 260713 1.4 (191 g +- 3 g)",
                   mass_note="the STEP is solid inside (71034 mm3, 2.69 g/cm3 at 191 g): take mass from mass_g, "
                             "never from volume x density",
                   connector="XT30(2+2) power + CAN, board end XT30PB(2+2)-M.G.B (manual 2.3)",
                   electrical="48 V rated, 15-60 V; 5.5 N m peak, 1.6 N m rated; see "
                              "docs/research/actuators-power-and-electronics.md (RS05 detail)"),
        drawing=dict(source="RobStride RS05 User Manual 260713 p8 (outline and mounting dimensions): back 4-M3 depth 10 "
                            "on dia 38.5; front housing 8-M3 depth 7 on dia 41.5; output 6-M4 depth 3.5 on dia 24, "
                            "spigot dia 19; 'screw depth should not exceed the depth of the casing thread'. The STEP "
                            "models each M3 with a dia 3.2 entry counterbore (front 2.5, back 1.8 + 0.5 deep), so its "
                            "M3 openings sit at the counterbore floor; the M4 holes are modelled 6.25 deep against "
                            "the drawing's 3.5",
                     max_tap_depth_mm={"horn": 3.5, "case+z:M3": 7.0, "case-z:M3": 10.0}),
    ),
}

# What names a servo part of the body as this standard part (fastening/interfaces.py model_of), and which parts share a case CAD.
IDENTITY = {
    "ST3025": dict(identified_by=["ST3025", "ST-3025"]),
    "ST3215": dict(identified_by=["ST3215", "ST-3215"], shares_case_cad_with=["STS3250"]),
    "STS3250": dict(identified_by=["STS3250", "ST-3250"], shares_case_cad_with=["ST3215"]),
    "XM335": dict(identified_by=["XM335"]),
    "RS05": dict(identified_by=["RS05", "RobStride 05"]),
}
IDENTITY_NOTE = ("identified_by: tokens of a servo part's body definition (part_number, spec) or manifest motor text that name this "
                 "standard part (fastening/interfaces.py model_of; exactly one standard part must match). shares_case_cad_with: standard "
                 "parts with the same case frame and hole pattern, so a body may model one with the other's CAD (the registration tries both).")

# Candidate motors for CAD studies (not in the selected body). Same reader as MOTORS, written to candidate-parts.json so
# standard-parts.json, which the body generators read, stays unchanged. Extra spec keys, used only here:
#   taps / screw_families   thread table and families beyond the global ones (e.g. M4)
#   min_depth_mm            skip holes modelled shallower than this (cosmetic or internal features, not threads)
#   extra                   catalogue facts copied into the entry as they are (mass, connector, ...)
#   member_regions          for a STEP fused into one solid: (member, face, max distance from the output axis) of the
#                           hole openings that belong to a moving member
#   max_tap_depth_mm keys   may be "<member><face>:<thread>" (e.g. "case+z:M3") where faces differ
CANDIDATES = {}


# Official sources (owner-approved downloads 2026-11-18); fetched again by URL and sha256 when missing.
SOURCES = {
    "st3215-3d/ST3215.step": dict(url="https://files.waveshare.com/upload/5/59/ST3215-3D.zip", archive="ST3215-3D.zip",
                                 archive_sha256="2735561e0c1dc899b35d4740273e5340f15967028d2dd4014feed03d8175562c",
                                 page="https://www.waveshare.com/wiki/ST3215_Servo"),
    "st3215-2d/ST3215.pdf": dict(url="https://files.waveshare.com/upload/0/08/ST3215-2D.zip", archive="ST3215-2D.zip",
                                archive_sha256="bd034f5301ec271a77a87e8bf5f6bb9995bb3348ba728b97ae3c58dffa79dc1b",
                                page="https://www.waveshare.com/wiki/ST3215_Servo"),
    "feetech-sts3250-spec.pdf": dict(url="https://www.feetechrc.com/Data/feetechrc/upload/file/20260622/6391772424007467984928587.pdf",
                                     sha256="92926b0571809316d17f0d9cb3d8da8924a7f234f950c7eabc7330be0665c2d7",
                                     page="https://www.feetechrc.com/en/562636.html"),
    "feetech_sts3250.step": dict(url="https://media.githubusercontent.com/media/earthtojake/step.parts/c6113328a5695b976a010a203a90fe86191769bf/catalog/step/feetech_sts3250.step",
                                 sha256="cf46f17da455e1f158114791bb31404c24d925e8a758bbd6189f8ee815a571bf",
                                 page="https://www.step.parts/parts/feetech_sts3250", note="community model; Feetech publishes no STEP"),
    "XM335.stp": dict(url="https://www.dropbox.com/scl/fi/nwt3zokelb7jezcbcdx7y/XM335.stp?rlkey=287d8xerqsq98xqw5fjy873gx&dl=1",
                      sha256="df2e22d7110e8de1db42a71e409d6cc3984195fcdbb0144b79e0415441b407e7",
                      page="https://emanual.robotis.com/docs/en/dxl/x/xm335-t323/#drawings (robotis.com download.php?no=2236)"),
    "XM335.pdf": dict(url="https://www.dropbox.com/scl/fi/t7w6essqmcdgsg0x55jp0/XM335.pdf?rlkey=5da1pnrbs90754nd3vqlsxlpt&dl=1",
                      sha256="4beaa90293f6ca656951e91b336faa422ef271a72259562f7508836a3762e9aa",
                      page="https://emanual.robotis.com/docs/en/dxl/x/xm335-t323/#drawings (robotis.com download.php?no=2235)"),
    "RobStride_RS05-20261109.stp": dict(
        url="https://raw.githubusercontent.com/RobStride/Product_Information/d739e98128afb8371dd177400c44ad54682ece23/"
            "Product%20Literature/CAN2.0/RS05/RS05-20261109.stp",
        sha256="f802784facf23a1fb819d5d37f396c8369c851d5c10dda598566594117c588b1",
        page="https://github.com/RobStride/Product_Information (Product Literature/CAN2.0/RS05; manual "
             "RS05User Manual260713.pdf); maker model, Creo export 2026-11-09"),
}


def fetch_sources():
    """Download any missing official source into artifacts/robot/actuators/interfaces/sources/ and check its sha256."""
    import subprocess
    import zipfile
    for rel, s in SOURCES.items():
        dst = SRC / rel
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = SRC / (s.get("archive") or rel)
        subprocess.run(["curl", "-sL", "--max-time", "300", "-A", "Mozilla/5.0", "-o", str(tmp), s["url"]], check=True)
        want = s.get("archive_sha256") or s.get("sha256")
        if want and sha(tmp) != want:
            raise RuntimeError(f"{tmp.name}: sha256 {sha(tmp)} != recorded {want}")
        if s.get("archive"):
            zipfile.ZipFile(tmp).extractall(dst.parent)


def split_rs05():
    """The maker's RS05 STEP is one fused solid. The body needs its two moving members, so the output flange (r 16, z 29 to the
    dowel tops, with the material round its six M4 holes) is cut out of the case along the groove between flange and housing ring."""
    from build123d import Align, Compound, Cylinder, Pos, export_step, import_step
    out = ROOT / MOTORS["RS05"]["step"]
    if out.exists():
        return out
    solid = import_step(str(SRC / "RobStride_RS05-20261109.stp")).solids()[0]
    low = (Align.CENTER, Align.CENTER, Align.MIN)
    plug = Pos(0, 0, 28.8) * Cylinder(16.9, 6.0, align=low) + Pos(0, 0, 24.05) * Cylinder(14.2, 6.0, align=low)     # beside the groove's own faces
    # four dimples of the back face (r 21, no mount holes) do not survive the STEP export of the cut solid: filled flush
    dimples = [(-16.172, 13.361), (13.361, 16.172), (16.172, -13.361), (-13.361, -16.172)]
    solid = (solid + [Pos(x, y, -13.5) * Cylinder(2.2, 2.6, align=low) for x, y in dimples]).solids()[0]
    parts = [max((solid - plug).solids(), key=lambda q: q.volume), max((solid & plug).solids(), key=lambda q: q.volume)]
    if abs(sum(q.volume for q in parts) - solid.volume) > 1.0:
        raise RuntimeError("RS05 split lost material")
    out.parent.mkdir(parents=True, exist_ok=True)
    export_step(Compound(children=parts, label="RS05"), str(out), timestamp="2026-11-09T00:00:00")
    if not all(q.is_valid for q in import_step(str(out)).solids()):
        out.unlink()
        raise RuntimeError("RS05 split does not survive its STEP export")
    return out


def thread_of(d, taps=None):
    for lo, hi, t in taps or TAP:
        if lo <= d <= hi:
            return t
    return None


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def classify_inside(solids):
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.gp import gp_Pnt
    from OCP.TopAbs import TopAbs_IN, TopAbs_ON

    def inside(p):
        for s in solids:
            c = BRepClass3d_SolidClassifier(s.wrapped, gp_Pnt(*map(float, p)), 1e-6)
            if c.State() in (TopAbs_IN, TopAbs_ON):
                return True
        return False
    return inside


def face_label(axis_out, frame_axes=("x", "y", "z")):
    k = int(np.argmax(np.abs(axis_out)))
    return ("+" if axis_out[k] > 0 else "-") + frame_axes[k]


def build_motor(key, spec):
    import sys
    sys.path.insert(0, str(HERE))
    from build123d import import_step
    from holes import holes_of_shape
    path = ROOT / spec["step"]
    shape = import_step(str(path))
    solids = shape.solids()
    member_of = {i: m for m, idx in spec["members"].items() for i in idx}
    inside = classify_inside(solids)
    centre = np.mean([[s.center().X, s.center().Y, s.center().Z] for s in solids], axis=0)
    families = {**SCREW_FAMILIES, **spec.get("screw_families", {})}
    mount, case_screw, other = [], [], []
    seen = []
    for i, so in enumerate(solids):
        member = member_of.get(i, "case")
        if member == "shaft":
            continue
        for h in holes_of_shape(so):
            if h["span_deg"] < 300:
                continue
            if h["depth_mm"] < spec.get("min_depth_mm", 0.0):
                continue
            thr = thread_of(h["dia_mm"], spec.get("taps"))
            for end, far in ((h["end_a"], h["end_b"]), (h["end_b"], h["end_a"])):
                ax = (end - far) / max(np.linalg.norm(end - far), 1e-9)       # outward along the hole
                if inside(end + 0.5 * ax):
                    continue                                                  # this end is closed / inside the servo
                if float(ax @ (end - centre)) <= 0:
                    continue                                                  # opens toward the servo, not out of it
                key_pt = tuple(np.round(end, 2))
                if any(np.linalg.norm(np.array(key_pt) - np.array(s)) < 0.05 for s in seen):
                    continue
                seen.append(key_pt)
                # tapped through the member (the far end opens too, e.g. a horn flange): the thread there is only the
                # member's thickness, so no screw can engage more than modelled_depth_mm
                through = not inside(far - 0.5 * ax)
                row = dict(member=member, solid=i, face=face_label(ax), opening_mm=np.round(end, 3).tolist(),
                           axis_out=np.round(ax, 4).tolist(), tap_dia_mm=h["dia_mm"], modelled_depth_mm=h["depth_mm"],
                           thread=thr, through=bool(through))
                p0, d0 = (np.array(v, float) for v in spec["output_axis"])
                on_axis = np.linalg.norm((end - p0) - ((end - p0) @ d0) * d0) < 0.2 and abs(float(ax @ d0)) > 0.99
                if on_axis:
                    row["member"] = "idler" if float(ax @ d0) < 0 else "horn"
                    row["centre"] = True
                for reg_member, reg_face, reg_r in spec.get("member_regions", []):
                    if row["face"] == reg_face and np.linalg.norm((end - p0) - ((end - p0) @ d0) * d0) <= reg_r:
                        row["member"] = reg_member
                if any(np.linalg.norm(end - np.array(c)) < 0.3 for c in spec["case_screws"]):
                    case_screw.append(row)
                elif thr is None:
                    other.append(row)
                else:
                    mount.append(row)
    # labels and drawing data
    mount.sort(key=lambda r: (r["member"], r["face"], r["thread"], tuple(r["opening_mm"])))
    counts = {}
    md = spec["drawing"]["max_tap_depth_mm"]
    mat = {"case": spec["case_material"], "horn": spec["horn_material"], "idler": spec["horn_material"]}
    for r in mount:
        base = f"{r['member']}{r['face']}" + (".centre" if r.get("centre") else "")
        counts[base] = counts.get(base, 0) + 1
        r["hole_id"] = f"{key}.{base}.{counts[base]}"
        r["drawing_max_tap_depth_mm"] = md.get(f"{r['member']}{r['face']}:{r['thread']}",
                                               md.get(r["member"], md.get(f"{r['member']}:{r['thread']}")))
        major = families[r["thread"]]["major_dia_mm"]
        r["terminal_material"] = mat[r["member"]]
        ref = ENGAGEMENT_REF[mat[r["member"]]] * major
        r["material_reference_engagement_mm"] = round(ref, 2)
        # the reference is what the part can give: the material rule (x major dia), capped by the drawing's tap depth
        # and, for a hole tapped through its member, by the thread that exists (e.g. STS3250 horn: 4-M3 through a
        # 2.5 mm flange, Feetech spec p7; 1.5 x 3 = 4.5 mm is not reachable there)
        caps = [x for x in (r["drawing_max_tap_depth_mm"], r["modelled_depth_mm"] if r["through"] else None) if x]
        r["reference_engagement_mm"] = round(min([ref] + caps), 2)
        r["reference_basis"] = ("tapped through the member: its thickness" if r["through"] and r["modelled_depth_mm"] < ref
                                else "drawing tap depth" if r["drawing_max_tap_depth_mm"] and r["drawing_max_tap_depth_mm"] < ref
                                else f"{ENGAGEMENT_REF[mat[r['member']]]} x major dia ({mat[r['member']]})")
    return dict(maker=spec["maker"], tiers=spec["tiers"], frame=spec["frame"],
                step=spec["step"], step_sha256=sha(path), members={k: v for k, v in spec["members"].items()},
                case_exterior=spec["case_exterior"],
                case_material=spec["case_material"], drawing=spec["drawing"]["source"],
                mount_holes=mount, case_screw_holes=case_screw, other_holes=other,
                summary=counts, output_axis=spec["output_axis"], **spec.get("extra", {}))


def main():
    import sys
    fetch_sources()
    split_rs05()
    if "--candidates" in sys.argv:
        # candidate motors only; standard-parts.json (read by the body generators) is left untouched
        cand = dict(schema="robot-learning-lab.standard-parts.v1",
                    note="Candidate motors for CAD studies, built by standard_parts.py --candidates from each maker's "
                         "official STEP and drawing; same fields as standard-parts.json. Not in the selected body or "
                         "the motor map; the body generators and the mount check do not read this file.",
                    screw_families={k: v for c in CANDIDATES.values() for k, v in c.get("screw_families", {}).items()},
                    motors={k: build_motor(k, v) for k, v in CANDIDATES.items()})
        (HERE / "candidate-parts.json").write_text(json.dumps(cand, indent=1))
        for k, m in cand["motors"].items():
            print(k, m["summary"], "case screws", len(m["case_screw_holes"]), "other", len(m["other_holes"]))
        return
    out = dict(schema="robot-learning-lab.standard-parts.v1",
               note="Built by standard_parts.py from each maker's official STEP and drawing; edit the script, not this "
                    "file. Frames are the STEP files' own; the mount check registers each instance to them.",
               screw_families=SCREW_FAMILIES, engagement_reference_x_major_dia=ENGAGEMENT_REF, sleeve=SLEEVE,
               motors={k: dict(build_motor(k, v), **IDENTITY[k]) for k, v in MOTORS.items()}, identity_note=IDENTITY_NOTE)
    OUT.write_text(json.dumps(out, indent=1))
    for k, m in out["motors"].items():
        print(k, m["summary"], "case screws", len(m["case_screw_holes"]), "other", len(m["other_holes"]))


if __name__ == "__main__":
    main()
