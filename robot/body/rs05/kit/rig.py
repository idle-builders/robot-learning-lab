"""Two-actuator rigs for the RS05 design kit (docs/design/design-kit-rs05.md section 3): the maker STEP of each
actuator placed at its spacing in the RS05 body, with its screw terminals (robot/actuators/interfaces/*-parts.json) and
an analytic envelope for clearance and driver-path measurements.

Frames are the RS05 body's (right side): +x lateral, -y face side, +z up, mm. Joint positions are the RS05 body
manifest (rs05_body.py places them the same way). The shoulder mount also reads torso
meshes around the drum. Measurements only.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
CACHE = ROOT / ".cache/work/rs05-kit/parts"
SRC = ROOT / "artifacts/robot/actuators/interfaces/sources"


def _entry(path, key):
    d = json.loads((ROOT / path).read_text())

    def find(o):
        if isinstance(o, dict):
            if key in o and isinstance(o[key], dict) and "mount_holes" in o[key]:
                return o[key]
            for v in o.values():
                r = find(v)
                if r:
                    return r
    return find(d)


def _step_meshes(step, groups, tol=0.05):
    """{group: trimesh (local mm)} of a STEP's solids, cached. groups = {name: [solid index] or None (= the rest)}."""
    import trimesh
    CACHE.mkdir(parents=True, exist_ok=True)
    out, missing = {}, []
    for g in groups:
        f = CACHE / f"{Path(step).stem}-{g}.npz"
        if f.exists():
            z = np.load(f)
            out[g] = trimesh.Trimesh(z["v"], z["f"], process=False)
        else:
            missing.append(g)
    if not missing:
        return out
    from build123d import Compound, export_stl, import_step
    sols = import_step(str(step)).solids()
    taken = {i for v in groups.values() if v for i in v}
    for g in missing:
        idx = groups[g] if groups[g] is not None else [i for i in range(len(sols)) if i not in taken]
        tmp = CACHE / f"{Path(step).stem}-{g}.stl"
        export_stl(Compound([sols[i] for i in idx]), str(tmp), tolerance=tol, angular_tolerance=0.2)
        m = trimesh.load(tmp)
        tmp.unlink()
        np.savez(CACHE / f"{Path(step).stem}-{g}.npz", v=m.vertices, f=m.faces)
        out[g] = m
    return out


class Actuator:
    """An actuator placed in the world: world = O + R @ (local - pivot). Members are meshes in world mm, holes are
    terminals {id, member, thread, p (on the seat face), out (unit, away from the actuator)}."""

    def __init__(self, name, kind, R, O, pivot=(0, 0, 0)):
        self.name, self.kind = name, kind
        self.R, self.O, self.pivot = np.asarray(R, float), np.asarray(O, float), np.asarray(pivot, float)

    def w(self, p):
        return self.O + (np.asarray(p, float) - self.pivot) @ self.R.T

    def wd(self, d):
        return np.asarray(d, float) @ self.R.T

    def local(self, P):
        return (np.asarray(P, float) - self.O) @ self.R + self.pivot

    def meshes(self):
        out = {}
        for g, m in self._local_meshes().items():
            mm = m.copy()
            mm.vertices = self.w(mm.vertices)
            out[g] = mm
        return out


# ---------------------------------------------------------------------------------------------- RS05
RS05 = dict(face=30.5, back=-13.5, r=23.0, flange_r=15.2, ring_r0=17.5, dowel_top=33.5, dowel_r=2.15,
            ring_bc=20.75, back_bc=19.25, out_bc=12.0)


class Drum(Actuator):
    """RobStride RS05: local +z = output, back face z -13.5, ring and output face z 30.5, case r 23."""
    G = RS05

    def __init__(self, name, centre, axis, ref=(0, 0, 1)):
        a = np.asarray(axis, float) / np.linalg.norm(axis)
        u = np.asarray(ref, float) - (np.asarray(ref, float) @ a) * a
        u /= np.linalg.norm(u)
        v = np.cross(a, u)
        mid = 0.5 * (RS05["face"] + RS05["back"])
        super().__init__(name, "RS05", np.column_stack([u, v, a]), np.asarray(centre, float), (0, 0, mid))
        e = _entry("robot/actuators/interfaces/candidate-parts.json", "RS05")
        self.holes = []
        for h in e["mount_holes"]:
            lo = np.array(h["opening_mm"], float)
            face = RS05["face"] if h["axis_out"][2] > 0 else RS05["back"]
            lo[2] = face                                       # the seat face (the STEP opens M3 at a counterbore floor)
            member = "output" if h["hole_id"].startswith("RS05.horn") else ("ring" if h["axis_out"][2] > 0 else "back")
            self.holes.append(dict(id=h["hole_id"], member=member, thread=h["thread"], p=self.w(lo),
                                   out=self.wd(h["axis_out"]), ang=float(np.degrees(np.arctan2(lo[1], lo[0])))))
        self.a = a
        self.dowels = [self.w((r * np.cos(t), r * np.sin(t), RS05["face"])) for r, t in self._dowel_rt()]

    def _dowel_rt(self):
        """The three dowels (rs05_body MOTORS: local x, y of the maker drawing's dia 19 circle)."""
        return [(float(np.hypot(x, y)), float(np.arctan2(y, x))) for x, y in ((-8.23, 4.75), (8.23, 4.75), (0.0, -9.5))]

    def _local_meshes(self):
        """The maker STEP as one mesh (it is one fused solid with its screws; the output is not a separate body)."""
        if not hasattr(self, "_lm"):
            self._lm = {"case": _step_meshes(SRC / "RobStride_RS05-20261109.stp", {"all": None})["all"]}
        return self._lm

    def at(self, r, ang_deg, z):
        """World point at radius r, angle (deg, from the frame's u toward v) and local z."""
        t = np.radians(ang_deg)
        return self.w((r * np.cos(t), r * np.sin(t), z))

    def ax(self, z):
        """World point on the axis at local z."""
        return self.w((0, 0, z))

    def envelope(self, P, member="case"):
        """Signed distance of world points to the drum (case: r 23 from back to face; output: flange r 15.2 and dowels)."""
        L = self.local(P)
        q, z = np.hypot(L[:, 0], L[:, 1]), L[:, 2]
        if member == "case":
            g = self.G
            dx, dy = q - g["r"], np.abs(z - 0.5 * (g["face"] + g["back"])) - 0.5 * (g["face"] - g["back"])
        else:
            dx, dy = q - self.G["flange_r"], np.abs(z - 0.5 * (28.6 + self.G["dowel_top"])) - 0.5 * (self.G["dowel_top"] - 28.6)
        return np.minimum(np.maximum(dx, dy), 0) + np.hypot(np.maximum(dx, 0), np.maximum(dy, 0))


# ---------------------------------------------------------------------------------------------- STS3250
STS = dict(axis_x=-25.5, case=((-35.6, 9.6), (-25.4, 6.2), (-12.4, 12.4)), idler_boss_r=3.0)


class Servo(Actuator):
    """Feetech STS3250 (maker frame: output axis +y through (x -25.5, z 0), horn on +y, case toward +x)."""

    def __init__(self, name, R, O, model="STS3250"):
        super().__init__(name, model, R, O, (STS["axis_x"], 0, 0))
        self.entry = _entry("robot/actuators/interfaces/standard-parts.json", model)
        self.holes = [dict(id=h["hole_id"], member=h["hole_id"].split(".")[1].split("+")[0].split("-")[0],
                           thread=h["thread"], p=self.w(h["opening_mm"]), out=self.wd(h["axis_out"]),
                           centre=".centre" in h["hole_id"]) for h in self.entry["mount_holes"]]
        self.a = self.wd((0, 1, 0))                    # output axis, toward the horn
        self.idler_boss = next(h for h in self.holes if h["member"] == "idler" and h["centre"])

    def _local_meshes(self):
        if not hasattr(self, "_lm"):
            self._lm = _step_meshes(ROOT / self.entry["step"], {"case": None, **self.entry["members"]})
        return self._lm

    def ax(self, y):
        return self.w((STS["axis_x"], y, 0))

    def face(self, member):
        return next(h["opening_mm"][1] for h in self.entry["mount_holes"]
                    if h["member"] == member and ".centre" not in h["hole_id"])

    def envelope(self, P, member="case"):
        L = self.local(P)
        (x0, x1), (y0, y1), (z0, z1) = STS["case"]
        q = np.hypot(L[:, 0] - STS["axis_x"], L[:, 2])
        if member != "case":                           # horn or idler disc r 10 on its face
            y0, y1 = (4.7, self.face("horn")) if member == "horn" else (self.face("idler"), -24.3)
            dx, dy = q - 10.0, np.abs(L[:, 1] - 0.5 * (y0 + y1)) - 0.5 * (y1 - y0)
            return np.minimum(np.maximum(dx, dy), 0) + np.hypot(np.maximum(dx, 0), np.maximum(dy, 0))
        c = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)])
        h = np.array([0.5 * (x1 - x0), 0.5 * (y1 - y0), 0.5 * (z1 - z0)])
        d = np.abs(L - c) - h
        box = np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0)
        boss_y = float(self.local(self.idler_boss["p"])[1])
        dx = q - STS["idler_boss_r"]
        dy = np.abs(L[:, 1] - 0.5 * (boss_y + y0)) - 0.5 * (y0 - boss_y)
        boss = np.minimum(np.maximum(dx, dy), 0) + np.hypot(np.maximum(dx, 0), np.maximum(dy, 0))
        return np.minimum(box, boss)


# ---------------------------------------------------------------------------------------------- the RS05 body's actuators
def knee():
    """Knee RS05: axis x through (y 4, z 123), output lateral at x 75 (RS05 body)."""
    return Drum("knee", (75.0 - 22.0, 4.0, 123.0), (1, 0, 0))


def ankle(output="lateral"):
    """Ankle-pitch RS05: axis x through (y 4, z 61); its lateral face at x 75 (output lateral) or its back face there."""
    if output == "lateral":
        return Drum("ankle", (75.0 - 22.0, 4.0, 61.0), (1, 0, 0))
    return Drum("ankle", (75.0 - 22.0, 4.0, 61.0), (-1, 0, 0))


def hip_pitch():
    """Hip-pitch RS05: axis x through (y 2, z 226), output lateral at x 66."""
    return Drum("hip_pitch", (66.0 - 22.0, 2.0, 226.0), (1, 0, 0))


def elbow():
    """Elbow RS05 (the measured RS05 elbow, rs05_body ELBOW_C 139): axis x through (y -3, z 231.8), output medial."""
    return Drum("elbow", (139.0, -3.0, 231.8), (-1, 0, 0))


# ---------------------------------------------------------------------------------------------- the turned elbow
# T-x4drek (owner 2026-12-11): the elbow RS05 turned 90 deg, its axis down the upper arm and its output toward the elbow,
# driving the elbow through a 1:1 steel bevel pair (robot/body/rs05/kit/elbow_bevel_screen.py). The pair is Maedler 38551100
# (maedler.de/Article/38551100, read 2026-12-11: spiral, m1, 20/20, pitch dia 30, outside dia 31.4, bore 8 H7, mounting
# distance 26 to the hub's back face, hub dia 25 x 8.4, length 17.3, 6.3 N m admissible, 112 g per pair) with both soft
# hubs turned off: each gear then mounts by its back face, 17.6 mm from the apex (toe at 8.7), about 27 g. The pinion
# sits on a 4 mm 7075 adapter on the RS05 output: the adapter goes on first (6 x M4 countersunk into the flange, reached
# while nothing covers them), then the pinion on the adapter's pilot (r 4 in its bore), held by 4 x M2x12 button heads
# from its toe face through clearance holes (r 1.1 at r 6) into the adapter, tapped M2 (3.1 mm of thread). Codex review
# 2026-12-17: screws into the pinion's back face from the motor side leave the M4 heads under the pinion (back face r 13
# over the M4 circle at r 12). The heads (Bossard BN 19, r 1.75 x 1.3) turn with the pinion within r 7.75 and 1.3 mm under the
# toe face, 0.95 mm inside the gear's toe face; 5.5 N m at r 6 is 229 N per M2 with equal load sharing in shear. Owner
# 2026-12-13 (dashboard notes on the first design): the upper arm holds the motor by its top only, and a
# closed box under the motor carries the gears; 2026-12-14: a round housing with the forearm turning in its middle (GEARBOX).
BEVEL = dict(part="Maedler 38551100, hubs turned off", E=17.6, toe=8.7, d=30.0, da=31.4, b=8.0, bore=8.0,
             rated_Nm=6.3, gear_kg=round(0.056 - 0.0291, 4), adapter=4.0, plate=5.0, bearing=(8.0, 16.0, 5.0),
             bearing_kg=0.004, shaft_r=4.0, pin_screw=dict(r=6.0, n=4, ang0=45.0, head=(1.75, 1.3), hole_r=1.1, pilot=4.0))
ELBOW_DROP = 7.0          # the stack (gear 17.6 + adapter 4 + RS05 44 + J 8 under the yaw horn's lowest point, z 298.4): J's
                          # 8 mm (J2 over J3's 4 mm flanges, T-t7vj2v; 5 for the one-plate J1) put the elbow 7 mm lower
                          # needs the elbow 4 mm lower than the RS05 body's (z 231.76 -> 227.76)
TURNED_X = 134.5          # the drum axis (vertical) meets the elbow axis here, under the upper arm's middle
ELBOW_CLOCK = -8.0        # the turned drum clocked about its axis so its back holes sit at +-45 and +-135 deg: three clear
                          # the horn adapter J3, and the one at -45 is beside the yaw servo, where a driver reaches it from
                          # above (T-t7vj2v)
# The round gearbox (owner 2026-12-14, dashboard notes on the compact box: "Why is this rectangular", "Why so far outside,
# we need to build a differential that moves the connection inside", "a round housing that moves a rotating piece in the
# middle"; x along the elbow axis, mm, raised frame):
#   housing  L4, a knuckle round the elbow axis (r 19.7, cavity r 17.2) from x 113 to 157.6 under a round hood on the
#            RS05's front ring; closed at both ends: the 688 (8 x 16 x 5) in the medial end, the 6704
#            (20 x 27 x 4) in the lateral end right behind the gear; open at the bottom front between them (the slot) where
#            the forearm swings through. The hood is 1 mm past the drum (r 24): the ring screws' sleeves (r 2.25 at r 20.75)
#            reach r 23, so a hood flush with the drum leaves 0.2 mm over them
#   rotor    the forearm's own hub (K3) turns in the middle of the housing (x 122-143.2), under the pinion, bolted to the
#            gear's front face: 3 x M3 from the housing's lateral face through a 7075 spigot (r 10, in the 6704) and the
#            gear into inserts in K3, 60 deg apart in the sector the pinion leaves K3 full (250-10 deg from the back toward
#            up, elbow straight). The spigot's end, flush with the housing's lateral face, is the only turning part seen
#            from the side. The gear is centred by a pilot on the spigot and a 1 mm boss on K3 in its bore (K3, 1.5 mm from
#            the housing's medial wall, slides that far to let the gear down between it and the 6704); an 8 mm steel pin
#            pressed into K3's medial end runs in the 688 (no through shaft: the inserts need K3's middle). K3 goes in
#            through the slot without its pin; the pin is pressed in last from outside, through a hole in the housing's
#            medial end and the 688 (Codex review 2026-12-17: with the pin in, K3 needs 5.5 mm of travel along the axis
#            where the slot gives 1.5).
GEARBOX = dict(wall=2.5, cav_r=0.5 * BEVEL["da"] + 1.5, x_med=113.0, seat=(114.5, 119.5), x_ring=120.5, rotor=(122.0, TURNED_X + BEVEL["toe"]),
               slot=(120.5, 144.7), lat_seat=(152.6, 156.6), x_lat=157.6, hood_r=24.0, hood_dz=13.0, plate_t=4.0,
               hub=(TURNED_X + BEVEL["E"], 157.6), spigot_r=10.0, pilot=144.2, shaft=(115.0, 130.0), bearing_lat=(20.0, 27.0, 4.0),
               screw_r=6.5, screw_ang=(250.0, 310.0, 10.0), insert=6.0, gear_drop=14.0)
K3_SEAM_Z = 209.5 - ELBOW_DROP  # 0.5 mm above the paw's ST3215 case (lowered with the elbow), in the raised frame


def elbow_z():
    """The turned elbow's axis height (raised frame): the RS05 body's elbow less ELBOW_DROP."""
    return 231.7638 - ELBOW_DROP


def elbow_turned():
    """Turned elbow RS05: axis vertical through (x TURNED_X, y -3), output face down at the pinion adapter's top."""
    face_z = elbow_z() + BEVEL["E"] + BEVEL["adapter"]
    c = np.radians(ELBOW_CLOCK)
    return Drum("elbow", (TURNED_X, -3.0, face_z + 0.5 * (RS05["face"] - RS05["back"])), (0, 0, -1), ref=(np.cos(c), np.sin(c), 0))


def bevel_gear_mesh(apex, axis, bore_r):
    """The hubless bevel gear's envelope (teeth as their tip cone; trimesh): toe at 8.7 from the apex, tip cone from
    r 10.0 there to the heel's outside dia 31.4 at 15.0, the back cone down to r 13 at the back face (17.6), a bore."""
    import trimesh
    B = BEVEL
    prof = [(bore_r, B["toe"]), (10.0, B["toe"]), (0.5 * B["da"], 15.0), (0.5 * B["da"], 15.6), (13.0, B["E"]),
            (bore_r, B["E"]), (bore_r, B["toe"])]
    m = trimesh.creation.revolve(np.array(prof, float), sections=96)
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    T = trimesh.geometry.align_vectors([0, 0, 1.0], a)
    T[:3, 3] = apex
    m.apply_transform(T)
    if m.volume < 0:
        m.invert()
    return m


def _bored(m, holes):
    """m less the cylinders [(p0, p1, r)] (the gear stage's screw holes and counterbores; manifold)."""
    import trimesh
    cut = trimesh.util.concatenate([trimesh.creation.cylinder(radius=r, sections=32, segment=[p0, p1]) for p0, p1, r in holes])
    return trimesh.boolean.difference([m, cut], engine="manifold")


def rotor_screws():
    """The 3 M3 through the spigot and the gear into K3 (elbow straight): [(x along the axis is free, y, z)]."""
    G, ez = GEARBOX, elbow_z()
    return [np.array([0.0, -3.0 + G["screw_r"] * np.cos(np.radians(a)), ez + G["screw_r"] * np.sin(np.radians(a))])
            for a in G["screw_ang"]]


def pinion_envelope():
    """The pinion with its screw heads' turning ring (r 4.25-7.75 for heads of r 1.75 at r 6, 1.3 under the toe face):
    what the forearm's rotor clears over the elbow's range."""
    import trimesh
    B, PS, ez = BEVEL, BEVEL["pin_screw"], elbow_z()
    apex = np.array([TURNED_X, -3.0, ez])
    ring = trimesh.creation.annulus(r_min=PS["r"] - PS["head"][0], r_max=PS["r"] + PS["head"][0], sections=96,
                                    segment=[apex + [0, 0, B["toe"] - PS["head"][1]], apex + [0, 0, B["toe"] + 0.5]])
    return trimesh.util.concatenate([bevel_gear_mesh(apex, (0, 0, 1.0), 0.5 * B["bore"]), ring])


def bevel_parts():
    """The gear stage in the raised frame (right arm): {name: (mesh, link, role, kg, doc)}. Bearing masses are the steel
    annulus at 70 % (an estimate, no maker data in the repository)."""
    import trimesh
    B, G, ez = BEVEL, GEARBOX, elbow_z()
    apex = np.array([TURNED_X, -3.0, ez])
    X = np.array([1.0, 0, 0])

    def on_axis(x):
        return np.array([x, -3.0, ez])
    out = {}
    PS = B["pin_screw"]
    pin_holes = [(apex + [PS["r"] * np.cos(a), PS["r"] * np.sin(a), B["toe"] - 1.0],
                  apex + [PS["r"] * np.cos(a), PS["r"] * np.sin(a), B["E"] + 1.0], PS["hole_r"])
                 for a in np.radians(PS["ang0"] + np.arange(PS["n"]) * 360.0 / PS["n"])]
    out["R_elbow_bevel_pinion"] = (_bored(bevel_gear_mesh(apex, (0, 0, 1.0), 0.5 * B["bore"]), pin_holes), "R_upper_arm", "gear",
                                   B["gear_kg"], f"bevel pinion on the turned elbow RS05's output ({B['part']}; 4 x M2 clearance at r 6)")
    rs = rotor_screws()
    gear_holes = [(q + [TURNED_X + B["toe"] - 1.0, 0, 0], q + [TURNED_X + B["E"] + 1.0, 0, 0], 1.7) for q in rs]
    out["R_elbow_bevel_gear"] = (_bored(bevel_gear_mesh(apex, X, 0.5 * B["bore"]), gear_holes), "R_forearm", "gear", B["gear_kg"],
                                 f"bevel gear on the elbow shaft, clamped between the spigot and the forearm's hub ({B['part']}; "
                                 "3 x M3 clearance at r 6.5)")
    back, face = B["E"], B["E"] + B["adapter"]
    ad = trimesh.creation.revolve([(0, back - PS["pilot"]), (0.5 * B["bore"] - 0.01, back - PS["pilot"]),
                                  (0.5 * B["bore"] - 0.01, back), (15.0, back), (15.0, face), (0, face)], sections=96)
    ad.apply_translation(apex)
    D = elbow_turned()
    # The maker output has three 3 mm proud dowels. Their pockets enter from the motor side.
    ad = _bored(ad, [(p - D.a, p + (D.G["dowel_top"] - D.G["face"] + 0.2) * D.a, D.G["dowel_r"] + 0.1)
                     for p in D.dowels])
    tap_holes = [(p0 + [0, 0, back - B["toe"]], p1 + [0, 0, B["adapter"]], 0.8) for p0, p1, _ in pin_holes]
    ad = _bored(ad, tap_holes)
    # 90 degree head seats opened from the pinion side, with Ø4.3 clearance through the plate.
    seat_profile = [(0, back - 1.0), (5.0, back - 1.0), (5.0, back - 1e-3), (4.0, back),
                    (2.15, back + 1.85), (2.15, face + 1.0), (0, face + 1.0)]
    seat_tool = trimesh.creation.revolve(seat_profile, sections=48)
    seats = [seat_tool.copy().apply_translation([h["p"][0], h["p"][1], ez])
             for h in D.holes if h["member"] == "output"]
    ad = trimesh.boolean.difference([ad, *seats], engine="manifold")
    out["R_elbow_bevel_adapter"] = (ad, "R_upper_arm", "adapter", round(ad.volume * 2.81e-6, 4),
                                    "7075 adapter disc on the RS05 output flange (6 x M4 countersunk, driven before the pinion goes "
                                    "on), a pilot (r 4) in the pinion's bore, 4 x M2 tapped for the pinion's screws")
    heads = [trimesh.creation.cylinder(radius=PS["head"][0], sections=24,
                                       segment=[apex + [PS["r"] * np.cos(a), PS["r"] * np.sin(a), B["toe"] - PS["head"][1]],
                                                apex + [PS["r"] * np.cos(a), PS["r"] * np.sin(a), B["toe"]]])
             for a in np.radians(PS["ang0"] + np.arange(PS["n"]) * 360.0 / PS["n"])]
    hm = trimesh.util.concatenate(heads)
    out["R_elbow_bevel_pinion_screws"] = (hm, "R_upper_arm", "screw", round(PS["n"] * 0.0005, 4),
                                          "4 x M2x12 button head (Bossard BN 19, 1805614 candidate) from the pinion's toe face "
                                          "into the adapter (heads modelled; they turn with the pinion)")
    h0, x1 = G["hub"]
    sr, xp = G["spigot_r"], G["pilot"]                                # the pilot runs in the gear's bore from xp
    seat = x1 - 1.65 - 0.35                                           # the M3 heads' seat (K3's screws: head 1.65 + 0.35)
    hub = _bored(trimesh.util.concatenate([
        trimesh.creation.cylinder(radius=B["shaft_r"] - 0.01, sections=48, segment=[on_axis(xp), on_axis(h0)]),
        trimesh.creation.cylinder(radius=sr, sections=96, segment=[on_axis(h0), on_axis(x1)])]),
        [(q + [h0 - 1.0, 0, 0], q + [x1 + 1.0, 0, 0], 1.7) for q in rs] + [(q + [seat, 0, 0], q + [x1 + 1.0, 0, 0], 3.05) for q in rs])
    hub_mm3 = np.pi * (sr ** 2 * (x1 - h0) + B["shaft_r"] ** 2 * (h0 - xp))
    out["R_elbow_bevel_hub"] = (hub, "R_forearm", "hub", round(hub_mm3 * 2.81e-6, 4),
                                "7075 spigot (r 10) on the gear's back face through the housing's 6704, its end flush with the "
                                "housing's lateral face (3 x M3 through spigot and gear into the forearm's hub), a pilot in the gear's bore")
    sh = trimesh.creation.cylinder(radius=B["shaft_r"], sections=48, segment=[on_axis(G["shaft"][0]), on_axis(G["shaft"][1])])
    out["R_elbow_bevel_shaft"] = (sh, "R_forearm", "shaft", round(sh.volume * 7.85e-6, 4),
                                  "8 mm steel pin pressed into the forearm's hub (K3) last, from outside through the housing's "
                                  "medial end and its 688; turns with the forearm")
    for i, (x, (ri, ro, w), name) in enumerate(((G["seat"][0], B["bearing"], "688 (8 x 16 x 5) in the housing's medial end"),
                                                 (G["lat_seat"][0], G["bearing_lat"], "6704 (20 x 27 x 4) in the housing's lateral end"))):
        br = trimesh.creation.annulus(r_min=0.5 * ri, r_max=0.5 * ro, height=w, sections=48, segment=[on_axis(x), on_axis(x + w)])
        out[f"R_elbow_bevel_bearing_{i}"] = (br, "R_upper_arm", "bearing", round(0.7 * abs(br.volume) * 7.85e-6, 4), f"ball bearing {name}")
    return out


def hip_roll():
    """Hip-roll STS3250: output axis y through (x 56, z 185), horn on -y; the case hangs below the axis on the thigh."""
    R = np.column_stack([(0, 0, -1.0), (0, -1.0, 0), (-1.0, 0, 0)])       # local x -> -z, y -> -y, z -> -x
    return Servo("hip_roll", R, (56.0, -2.4, 185.0))


def shoulder_yaw():
    """Shoulder-yaw STS3250: output axis along the upper arm (-0.16, 0, 0.99) through (127, -10, 318), horn at the
    bottom; the case lies toward +y (back) from the axis."""
    a = np.array([-0.16, 0.0, 0.99]); a /= np.linalg.norm(a)
    yl = -a                                    # horn toward the elbow
    xl = np.array([0, 1.0, 0]); xl -= (xl @ yl) * yl; xl /= np.linalg.norm(xl)
    zl = np.cross(xl, yl)
    A0 = np.array([127.0, -10.0, 318.0])
    t = (298.4 + 1.6 + 9.2 * abs(yl[2]) - A0[2]) / a[2]     # horn's lowest point at z 298.4 (RS05 body; the tilted horn
                                                           # disc reaches 1.6 mm below its centre)
    return Servo("shoulder_yaw", np.column_stack([xl, yl, zl]), A0 + t * a)


def foot_roll(turned=True):
    """Foot-roll servo (Feetech ST3215-C047, the body's B13 part): the ST3215 STEP and its own terminal faces.
    As the RS05 body has it (turned=False): output axis y through (x 67,
    z 19), horn on +y (back), the case lying medially from the axis. turned (owner 2026-12-09, "Rotate the c047 by 180
    degrees"): the same case turned 180 deg about the vertical through the case envelope centre (x 54.5, y -1.65): it fills the same
    space, its output axis moves to x 42 (medial, beside the ankle's medial output) and the horn to the front."""
    R = np.column_stack([(-1.0, 0, 0), (0, 1.0, 0), (0, 0, -1.0)])       # local x -> -x, y -> +y, z -> -z
    O = np.array([67.0, 8.4, 19.0])
    if turned:
        Rz = np.diag([-1.0, -1.0, 1.0])
        c = np.array([54.5, -1.65, 0.0])
        R, O = Rz @ R, Rz @ (O - c) + c
    return Servo("foot_roll", R, O, model="ST3215")


def hip_yaw():
    """Hip-yaw STS3250 (the selected body's lower__R_yaw_servo_case_reference): output axis vertical through (x 59, y 2),
    horn down with its face at z 274.75 (R_yaw_upper_horn_reference), the case lying medially from the axis."""
    R = np.column_stack([(-1.0, 0, 0), (0, 0, -1.0), (0, -1.0, 0)])       # local x -> -x, y -> -z, z -> -y
    return Servo("hip_yaw", R, (59.0, 2.0, 274.75 + 9.2))


SOURCE = ROOT / "artifacts/robot/body/hip-shell/hip-section/assembly-parts-pelvis-core.json"   # the selected body


def source_mesh(name):
    """A part of the selected body as a mesh (mm, placement offset applied)."""
    import trimesh
    P = {p["name"]: p for p in json.loads(SOURCE.read_text())["parts"]}
    path = ROOT / P[name]["mesh"]
    if path.suffix == ".npz":
        z = np.load(path)
        m = trimesh.Trimesh(z["vertices"], z["faces"], process=False)
    else:
        m = trimesh.load(path, force="mesh")
    if P[name].get("placement_offset_mm"):
        m.apply_translation(P[name]["placement_offset_mm"])
    return m


def yaw_floor(axis_xy=(59.0, 2.0), dr=2.0):
    """The torso over the hip, seen from the hip yaw link: (r, z) of the lowest point within dr of each radius r (mm,
    0.5 mm steps) from the yaw axis, over every angle (the yaw range turns the link under most of it), of the pelvis
    battery cradle, of the pelvis shells' floor above z 240 (z 255 at r 20 down to 248 at r 45, open inside r 20 for
    the yaw horn) and of the spine chassis's yaw-servo mount (z 266 from r 12.3). A part on the yaw link stays below
    this floor less RUN."""
    from trimesh.sample import sample_surface
    V = np.vstack([sample_surface(source_mesh(n), 300000, seed=0)[0] for n in
                   ("combined__stage2_lower_pelvis_battery_cradle", "pelvis_core_front", "pelvis_core_back",
                    "combined__stage1_center_torso_spine_chassis")])
    V = V[(V[:, 2] > 240.0) & (V[:, 2] < 300.0)]
    r = np.hypot(V[:, 0] - axis_xy[0], V[:, 1] - axis_xy[1])
    rs = np.arange(0.0, 80.0, 0.5)
    z = np.array([V[np.abs(r - q) <= dr, 2].min() if (np.abs(r - q) <= dr).any() else 1e3 for q in rs])
    # a calm profile: the lowest within 2 mm either side, averaged over 4 mm and lowered 0.3 mm (the sampled floor is
    # noisy and terraced the parts cut under it)
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    z = np.minimum(z, 400.0)
    z = uniform_filter1d(minimum_filter1d(z, 9, mode="nearest"), 9, mode="nearest") - 0.3
    return rs, z


# ---------------------------------------------------------------------------------------------- the shoulder (round 2)
def shoulder_pitch(clock_deg=8.0):
    """Shoulder-pitch RS05 (rs05_body DRUMS shoulder_pitch): axis x through (y 9, z 364), output lateral at x 75.5, back
    face at x 31.5, the case on the torso. clock_deg turns the case about its axis (from +y toward +z) from the kit's
    default clocking: 8 deg puts the four back-face screws on the diagonals (two low ones at y -4.6 / 22.6, z 350.4), so
    F's foot on the chassis passes between their driver paths."""
    t = np.radians(clock_deg)
    return Drum("shoulder_pitch", (75.5 - 22.0, 9.0, 364.0), (1, 0, 0), ref=(0, -np.sin(t), np.cos(t)))


def shoulder_roll():
    """Shoulder-roll STS3250 as the RS05 body has it (the shoulder-clevis mesh, raised 12 mm with the arm): output axis
    along y through (x 106, z 372), horn on +y (back, face y 23.3), idler face y -13.3, the case hanging below the axis
    and turned 20 deg laterally about y (fitted to the placed mesh)."""
    t = np.radians(-20.0)
    Ry = np.array([[np.cos(t), 0, np.sin(t)], [0, 1.0, 0], [-np.sin(t), 0, np.cos(t)]])
    R = Ry @ np.column_stack([(0, 0, -1.0), (0, 1.0, 0), (1.0, 0, 0)])     # local x -> -z, y -> +y, z -> +x, then turned
    return Servo("shoulder_roll", R, (106.0, 14.074, 372.0))


def _drum_cut(m, name):
    """A torso part of the selected body as the RS05 bodies cut it round the two shoulder drums (the earlier builder's
    clear cut: the drum cylinder r 23 + 1.5 from 1.5 mm behind the back face to 4.5 mm past the output; the chest back
    shell 0.3 mm). Read from the selected body so the kit does not depend on the RS05 body it feeds."""
    import trimesh
    pad = {"combined__stage1_center_torso_spine_chassis": 1.5, "combined__stage1_center_torso_spine_chassis_steel_sleeves": 1.5,
           "combined__stage3_front_power_electronics_carrier": 1.5, "combined__neck_root_cradle": 1.5,
           "pelvis_core_back": 0.3}.get(name)
    if pad is None:
        return m
    import manifold3d as M3

    def man(t):
        t = trimesh.Trimesh(t.vertices, t.faces, process=True)
        return M3.Manifold(M3.Mesh(vert_properties=np.asarray(t.vertices, np.float32), tri_verts=np.asarray(t.faces, np.uint32)))
    res = man(m)
    if res.is_empty():          # not a closed volume: cut by faces instead (triangles inside the cylinder dropped)
        c = m.triangles_center
        keep = np.ones(len(c), bool)
        for sg in (1.0, -1.0):
            inside = (np.hypot(c[:, 1] - 9.0, c[:, 2] - 364.0) < 23.0 + pad) & (sg * c[:, 0] > 31.5 - pad) & (sg * c[:, 0] < 78.5 + pad)
            keep &= ~inside
        m = m.copy()
        m.update_faces(keep)
        m.remove_unreferenced_vertices()
        return m
    for sg in (1.0, -1.0):
        x0, x1 = sorted((sg * (31.5 - pad), sg * (75.5 + 3.0 + pad)))
        res = res - man(trimesh.creation.cylinder(radius=23.0 + pad, segment=[[x0, 9.0, 364.0], [x1, 9.0, 364.0]], sections=96))
    r = res.to_mesh()
    return trimesh.Trimesh(np.asarray(r.vert_properties)[:, :3], np.asarray(r.tri_verts), process=False)


class Torso:
    """Torso obstacles and terminals from the selected body cut round the shoulder drums (_drum_cut), clipped around
    the shoulder.

    Omit the shells for assembly access. For F5's assembly step, include both towers and omit the neck and cradle.
    The tray beside the drum's back face takes the F1–F4 heat-set inserts at z 347.5, 7 mm above the cells.
    """
    name, kind = "torso", "torso"
    BOX = (np.array([-2.0, -40.0, 320.0]), np.array([95.0, 62.0, 395.0]))
    CHASSIS = "combined__stage1_center_torso_spine_chassis"
    MESHES = (CHASSIS, CHASSIS + "_steel_sleeves", "combined__neck_root_cradle",
              "combined__stage3_front_power_electronics_carrier", "Power_supervisor_source_board",
              "pelvis_core_front", "pelvis_core_back")
    BOXES = (("Honeycomb_Cell_04_Upper_Dorsal_R1", (11.7, 14.8, 269.1), (33.1, 36.4, 340.5)),
             ("Honeycomb_Cell_05_Upper_Dorsal_R2", (34.0, 14.8, 269.1), (55.5, 36.4, 340.5)),
             ("Honeycomb_Cell_07_Upper_Core_R", (0.5, -4.5, 269.1), (21.9, 16.9, 340.5)),
             ("neck_yaw_XM335", (-9.5, -4.5, 348.5), (9.5, 30.5, 370.5)))
    PAD_Z = 347.5

    def __init__(self, inserts=((18.0, 3.4), (18.0, 14.6)), shells=True, before_neck=False):
        self.shells, self.before_neck = shells, before_neck
        self.holes = [dict(id=f"torso.pad.{i + 1}", member="pad", thread="M3", p=np.array([x, y, self.PAD_Z]),
                           out=np.array([0, 0, 1.0])) for i, (x, y) in enumerate(inserts)]

    def meshes(self):
        if not hasattr(self, "_m"):
            import trimesh
            out = {}
            lo, hi = self.BOX
            if self.before_neck:
                lo = np.array([-hi[0], lo[1], lo[2]])
            for n in self.MESHES:
                if (not self.shells and n.startswith("pelvis_core")) or (self.before_neck and n == "combined__neck_root_cradle"):
                    continue
                m = _drum_cut(source_mesh(n), n)
                c = m.triangles_center
                m.update_faces(np.all((c > lo) & (c < hi), axis=1))
                m.remove_unreferenced_vertices()
                if n == self.CHASSIS:
                    # the old shoulder post on the pad (x 11.8-24, up to z 358.7) is the old servo's mount: the pad is
                    # flat at z 347.5 for F and ends at x 27.3 (the rebuild trims it); the drum's own clear cut stays
                    c = m.triangles_center
                    x = np.abs(c[:, 0])
                    post = (x > 13.6) & (x < 29.9) & (c[:, 1] > -3.5) & (c[:, 1] < 21.5) & (c[:, 2] > self.PAD_Z + 0.2)
                    # and its lateral end (x 27.3-29.8) under F's back disc
                    edge = (x > 27.3) & (x < 31.0) & (c[:, 1] > -3.5) & (c[:, 1] < 21.5) & (c[:, 2] > 340.9)
                    m.update_faces(~(post | edge))
                    m.remove_unreferenced_vertices()
                    # the drum's clear cut left 4 mm3 specks of the old servo's mount bosses over the drum (x 40.5-44.3,
                    # z 386.5-387.5): debris the rebuild removes, not torso
                    parts = [b for b in m.split(only_watertight=False) if np.prod(b.extents) > 50.0]
                    m = trimesh.util.concatenate(parts)
                out[n] = m
            for n, a, b in self.BOXES:
                if not (self.before_neck and n == "neck_yaw_XM335"):
                    out[n] = trimesh.creation.box(bounds=[a, b])
            self._m = out
        return self._m

    def _trees(self):
        if not hasattr(self, "_t"):
            from scipy.spatial import cKDTree
            from trimesh.sample import sample_surface
            self._t = {n: cKDTree(sample_surface(m, max(2000, int(m.area / 0.04)), seed=i)[0])
                       for i, (n, m) in enumerate(self.meshes().items()) if n in self.MESHES}
        return self._t

    def envelope(self, P, member="case", tower_bores=None):
        """Distance (mm) to the nearest torso surface (meshes: unsigned, less 0.3 mm sampling; boxes: signed)."""
        P = np.asarray(P, float)
        d = np.full(len(P), np.inf)
        for n, tree in self._trees().items():
            near = tree.query(P)[0] - 0.3
            if n == self.CHASSIS and tower_bores is not None:
                near = np.maximum(near, -tower_bores(P))
            d = np.minimum(d, near)
        for n, a, b in self.BOXES:
            if self.before_neck and n == "neck_yaw_XM335":
                continue
            c, h = 0.5 * (np.array(a) + b), 0.5 * (np.array(b) - a)
            q = np.abs(P - c) - h
            d = np.minimum(d, np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0))
        return d
