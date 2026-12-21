"""RS05 head power bracket (T-qkhhnx): one printed bracket that holds the right CANable 2.0, the right Waveshare bus servo
adapter and the Pololu D24V50F5 5 V regulator in the head, where the head fit put them
(robot/electronics/power/rs05-head-fit.json; owner 2026-12-21: these parts move from the torso to the head next to the
ROCK 4D). The body is the RS05 manifest with main's ST3215 neck and head (rs05_fit.load_body / compose_neck).

The three boards sit behind the ROCK 4D, its heatsink fan and the fan bridge plate (y > 6), where main's head carrier
(combined__head_sensor_compute_carrier) does not reach: behind the board it has only the microphone wall at x 46..52, a
2 mm wall 13 mm from the nearest board. The structure that is there is the fan: its three M3 x 16 (fan_plate_M3x16_*,
fan_M3x16_guide) run from the fan bridge plate's front through the fan into ISO 4032 nuts on the fan's back face (y 21.1).
The bracket takes the place of those three nuts and washers: three bosses on the fan's back face with M3 x 4 heat-set
inserts, the same screws, the same bores. The bracket is fitted on the bench as part of main's fan unit
(neck_head_fan_bench) and goes into the head with it, along -y onto the bridge posts, as the fan unit does today.

Card guides as on the torso carriers (rs05_power_carriers.Item: seats, side walls, lips, end stops, retention boss, plate
behind the PCB with a window), the board in the plane the fit put it, its components toward the side it is loaded from:

  TTL_R    PCB in x-z at y 26, components toward +y; lands along -y and slides 1.3 mm into far-end grooves (left end);
  CAN_R    PCB in y-z at x 33, components toward -x; slides up (+z) its full length along full-length grooves;
  Reg_5V   PCB in x-y at z 480.9 (top), components down; slides in along +x along full-length grooves.

The two sliding boards slide because the bracket's own TTL frame is in their straight landing path. Each board is held
by one M2 x 6 with a 2 mm M2 tube under the head through its near-end corner hole into an M2 x 3 insert in a boss
behind the PCB (rs05_power_carriers conventions). The bracket is a frame behind the TTL board (on the fan bosses), a post
right of the regulator, a top plate over the regulator and a bridge over the CAN adapter to a plate behind it.

Trimming (0.25 mm voxels): 1 mm from every fixed head part's exact surface and the head skin (the ROCK 4D, the cameras,
the microphone, the fan and the standoffs as their convex hulls, as the head fit does), 2 mm from what the neck-yaw link
sweeps through the head over neck pitch -30..18 deg (rs05_head_fit.HeadFrame), clear of every board, of each board's
way in, of the straight path the fan unit takes into the head (-y) and of the room to fit the two fan bridge nuts after
it. Card guides are cut where they break a clearance and the cut is reported; the fan bosses bear on the fan (0.1 mm).

    .venv/bin/python -B robot/body/rs05/rs05_head_power_bracket.py build    # part, overlay manifest, report
    MUJOCO_GL=cgl .venv/bin/python -B robot/body/rs05/rs05_head_power_bracket.py views   # .cache/work/rs05-head-power

Writes artifacts/robot/body/rs05/head-power/ (parts, report.json) and the overlay manifest
artifacts/robot/body/rs05/head-power/assembly-parts-rs05-head-power.json: the composed body (main's head), the fan's
three nuts and washers out, the bracket, its hardware and the three boards as boxes at their seats in.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import trimesh
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "robot/electronics/power"))
sys.path.insert(0, str(ROOT / "robot/body/rs05"))
sys.path.insert(0, str(ROOT / "robot/body/checks"))
import rs05_fit as F  # noqa: E402
import rs05_head_fit as HF  # noqa: E402
import rs05_power_carriers as PC  # noqa: E402

HEAD_FIT = ROOT / "robot/electronics/power/rs05-head-fit.json"
OUT = ROOT / "artifacts/robot/body/rs05/head-power"
OVERLAY = OUT / "assembly-parts-rs05-head-power.json"
WORK = ROOT / ".cache/work/rs05-head-power"
TAG = "head_power_bracket"

H, RAIL, BAND, PCB, GAP = PC.H, PC.RAIL, PC.BAND, PC.PCB, PC.GAP
SEAT_T, CONTACT, LIP_T, EDGE_IN, SLIDE = PC.SEAT_T, PC.CONTACT, PC.LIP_T, PC.EDGE_IN, PC.SLIDE
SLAB_GAP, BOSS_R, BOSS_D, SPACER = PC.SLAB_GAP, PC.BOSS_R, PC.BOSS_D, PC.SPACER
CLEAR_FIXED, CLEAR_MOVING = F.CLEAR * F.P, F.CLEAR_MOVING * F.P       # 1 mm, 2 mm (the head fit's)

# board orientation: normal axis, components side (+1 / -1 along it), near end (0: low u), screw side (-1: low v), slides
ORIENT = {
    "TTL_R_Waveshare_adapter": dict(na=1, n=+1, near=1, sig=-1, slide=False, plate_t=1.6),
    "CAN_R_CANable2": dict(na=0, n=-1, near=0, sig=-1, slide=True, plate_t=2.4),
    "Reg_5V_head_D24V50F5": dict(na=2, n=-1, near=0, sig=-1, slide=True, plate_t=2.4),
}
# The fan's three M3 x 16 and the nuts / washers the bracket replaces (main's head; held_parts.bom.yaml neck_head_fan_bench)
FAN = "SameSky_4010_fan"
FAN_SCREWS = ("fan_M3x16_guide", "fan_plate_M3x16_-21_462", "fan_plate_M3x16_11_462")
REPLACED = ("fan_nut_-21_430", "fan_nut_-21_462", "fan_nut_11_462",
            "fan_washer_-21_430", "fan_washer_-21_462", "fan_washer_11_462")
FAN_BACK_Y = 21.1                     # fan back face at its corner holes (washer seat; probed on the fan mesh)
M3_INSERT = dict(r=2.3, L=4.0, hole_r=2.1)       # hardware set M3 x 4, OD 4.6
M3_BOSS_R = 3.6
# the fan unit's parts: they move with the bracket when it goes into the head (-y); the rest is fixed then
FAN_UNIT = ("fan_bridge_plate", "fan_bridge_plate_steel_sleeves", "fan_lead_guide_r16_steel_sleeves", "SameSky_4010_fan", "fan_black_formed_lead", "fan_red_formed_lead",
            "fan_yellow_formed_lead", "fan_tach_insulating_cap", "fan_lead_guide_r16") + FAN_SCREWS
# the two fan bridge nuts go on the plate's back after the fan unit is in (neck_head_bench s014 / s015): room for them
BRIDGE_NUTS = ("fan_bridge_nut_0", "fan_bridge_nut_1")
NUT_ROOM_R = 4.5

# structure (manifest frame, mm): posts, top plate and bridge, besides each board's card guide and plate
POST = ((4.4, 22.3, 466.0), (13.5, 28.5, 484.5))              # right of the regulator, left of the bridge nut room
TOP = ((-21.0, 4.9, 481.5), (13.5, 29.1, 484.5))              # over the regulator (its plate, thickened)
BRIDGE = ((4.4, 22.3, 481.5), (37.4, 28.5, 484.5))            # over the CAN adapter to its back plate
CAN_POST = ((33.6, 20.0, 476.0), (37.4, 30.0, 484.5))         # joins the bridge to the CAN plate
CAN_RIB = ((36.0, 20.5, 426.0), (39.0, 24.5, 482.0))          # stiffener behind the CAN plate


# ============================================================================================ items
class HeadItem(PC.Item):
    """rs05_power_carriers.Item with the board normal along any axis (na) and, optionally, full-length grooves that the
    board slides along (from its near end)."""

    def __init__(self, r, na, n, near, sig, slide, plate_t):
        self.name, self.r, self.side = r["item"], r, "head"
        self.B = np.asarray(r["bounds_mm"], float)
        self.na, self.n = na, float(n)
        self.yb = self.B[1][na] if n < 0 else self.B[0][na]
        self.kind, self.cell, self.connector, self.tie = "bought", False, False, False
        a, b, t = r["board_mm"]
        ext = self.B[1] - self.B[0]
        if abs(ext[na] - t) > 0.05:
            raise ValueError(f"{self.name}: height {ext[na]} along {'xyz'[na]} is not {t}")
        o = [k for k in range(3) if k != na]
        for ua, va in ((o[0], o[1]), (o[1], o[0])):
            if abs(ext[ua] - (a + 2 * BAND)) < 0.05 and abs(ext[va] - (b + 2 * RAIL)) < 0.05:
                break
        else:
            raise ValueError(f"{self.name}: envelope {ext} is not board {r['board_mm']} + allowances")
        self.ua, self.va, self.t, self.tg = ua, va, t, PCB
        self.u = (self.B[0][ua], self.B[1][ua])
        self.v = (self.B[0][va], self.B[1][va])
        self.ub = (self.u[0] + BAND, self.u[1] - BAND)
        self.vb = (self.v[0] + RAIL, self.v[1] - RAIL)
        self.p0, self.near, self.sig, self.seat_t = 0.0, near, sig, SEAT_T
        self.slide, self.plate_t = slide, plate_t

    def box(self, u0, u1, v0, v1, w0, w1):
        lo, hi = np.zeros(3), np.zeros(3)
        lo[self.ua], hi[self.ua] = min(u0, u1), max(u0, u1)
        lo[self.va], hi[self.va] = min(v0, v1), max(v0, v1)
        y0, y1 = self.y(w0), self.y(w1)
        lo[self.na], hi[self.na] = min(y0, y1), max(y0, y1)
        return lo, hi

    def pt(self, u, v, w):
        p = np.zeros(3)
        p[self.ua], p[self.va], p[self.na] = u, v, self.y(w)
        return p

    @property
    def shift(self):
        return 0.0 if self.slide else super().shift

    def protected(self, cv, m):
        super().protected(cv, m)
        if self.slide:                 # lips along the whole rail: the board is held in the grooves as it slides
            top = self.p0 + self.tg + GAP + LIP_T
            for sgn in (-1, 1):
                ve = self.vb[0] if sgn < 0 else self.vb[1]
                cv.box(m, *self.box(self.u[0], self.u[1], ve - sgn * EDGE_IN, ve + sgn * RAIL, self.p0 + self.tg + GAP, top))

    def boss(self, cv, m):
        u, v = self.hole()
        cv.cyl(m, self.na, self.pt(u, v, 0), BOSS_R, self.y(self.p0 - BOSS_D), self.y(self.p0 - CONTACT))

    def holes(self, cv, m):
        u, v = self.hole()
        cv.cyl(m, self.na, self.pt(u, v, 0), PC.INSERT["M2"]["hole_r"], self.y(self.p0 - PC.INSERT["M2"]["L"] - CONTACT),
               self.y(self.p0 + 0.01))

    def fill(self, cv, m):
        w0, w1 = self.p0 - SLAB_GAP - self.plate_t, self.p0 - SLAB_GAP
        cv.box(m, *self.box(self.u[0] - 1.2, self.u[1] + 1.2, self.v[0] - 1.2, self.v[1] + 1.2, w0, w1))
        if self.ub[1] - self.ub[0] > 16 and self.vb[1] - self.vb[0] > 14:
            cv.box(m, *self.box(self.ub[0] + PC.WINDOW, self.ub[1] - PC.WINDOW, self.vb[0] + PC.WINDOW,
                                self.vb[1] - PC.WINDOW, w0 - 0.1, w1 + 0.1), val=False)

    def path_u(self, pad):
        """u range the board covers in place and on its way in."""
        if not self.slide:
            s = self.shift
            return min(self.ub[0], self.ub[0] + s) - pad, max(self.ub[1], self.ub[1] + s) + pad
        return (-1e3, self.ub[1] + pad) if self.near == 0 else (self.ub[0] - pad, 1e3)

    def keepout(self, cv, m, pad=0.3, own=False):
        if not self.slide:
            return super().keepout(cv, m, pad, own)
        u0, u1 = self.path_u(pad)
        if not own:
            cv.box(m, *self.box(u0, u1, self.vb[0] - pad, self.vb[1] + pad, self.p0 - pad, self.p0 + self.t + pad))
            return
        # own guide: the PCB's slot between seat and lips, the components between the lips
        cv.box(m, *self.box(u0, u1, self.vb[0] - GAP + 0.01, self.vb[1] + GAP - 0.01, self.p0 - CONTACT + 0.01,
                            self.p0 + self.tg + GAP - 0.01))
        cv.box(m, *self.box(u0, u1, self.vb[0] + EDGE_IN + GAP, self.vb[1] - EDGE_IN - GAP, self.p0 - CONTACT + 0.01,
                            self.p0 + self.t + pad))

    def screw(self):
        u, v = self.hole()
        head = self.pt(u, v, self.p0 + self.tg + SPACER)
        axis = np.zeros(3)
        axis[self.na] = -self.n
        return dict(thread="M2", length=6, seat=head, axis=axis,
                    insert=(self.pt(u, v, self.p0 - PC.INSERT["M2"]["L"] - CONTACT), self.pt(u, v, self.p0 - CONTACT)),
                    spacer=(self.pt(u, v, self.p0 + self.tg), head),
                    clamps=f"{self.name} (its near-end corner hole, a 2 mm M2 tube under the head) to the bracket")


def items():
    rec = json.loads(HEAD_FIT.read_text())
    out = []
    for r in rec["placements"]:
        if not r["placed"]:
            raise SystemExit(f"{r['item']} not placed by the head fit")
        out.append(HeadItem(r, **ORIENT[r["item"]]))
    return out


# ============================================================================================ room
def room(body):
    """The head fit's 1 mm grids: skin, the head's other parts (open meshes as convex hulls) and the neck-yaw link's sweep
    in the head frame over the declared neck pitch range. Cached on the composed body's sources."""
    man_bytes = (ROOT / F.MANIFEST).read_bytes() + json.dumps(body.parts["head_skin_back"]["mesh"]).encode()
    key = hashlib.sha256(man_bytes + HEAD_FIT.read_bytes() + b"v2").hexdigest()[:16]
    f = WORK / f"room-{key}.npz"
    parts = body.parts
    head = [n for n, p in parts.items() if p["owning_link"] == "head"]
    skins = [n for n in head if parts[n].get("role") == "body_shell"]
    b = np.array([parts[n]["bounds_mm"] for n in skins], float)
    HF.grid_for([b[:, 0].min(0), b[:, 1].max(0)])
    if f.exists():
        z = np.load(f)
        return {k: z[k] for k in z.files}, skins
    wall = np.zeros(F.SHAPE, bool)
    for n in skins:
        F.mark(wall, F.solid_points(body.mesh(n), F.key(parts[n])))
    fixed, fan = np.zeros(F.SHAPE, bool), np.zeros(F.SHAPE, bool)
    for n in head:
        if n in skins or n in REPLACED or n in FAN_SCREWS:
            continue
        m = body.mesh(n)
        hull = not m.is_watertight
        F.mark(fan if n == FAN else fixed, F.solid_points(m.convex_hull if hull else m, F.key(parts[n]) + ("-hull" if hull else "")))
    J = body.joints
    lo, hi = J["neck_pitch"]["range_deg"]
    pitches = sorted(set(np.round(np.append(np.arange(lo, hi, HF.PITCH_STEP_DEG), [hi, 0.0]), 1).tolist()))
    neck_links = {j["child"] for j in J.values() if j["name"].startswith("neck") and j["child"] != "head"}
    sw, _ = F.swept(HF.HeadFrame(body), [("neck pitch", neck_links, [{"neck_pitch": a} for a in pitches])])
    WORK.mkdir(parents=True, exist_ok=True)
    out = dict(wall=wall, fixed=fixed, fan=fan, sw=sw, lo=F.LO, pitches=np.array(pitches))
    np.savez_compressed(f, **out)
    return out, skins


def solid_on(cv, meshes, coarse=None):
    """Voxels of the canvas on or inside the given meshes: dense surface samples, plus the 1 mm grid's interior."""
    out = cv.new()
    hi = cv.lo + H * (cv.n - 1)
    for m in meshes:
        b = m.bounds
        if np.any(b[1] < cv.lo - 1) or np.any(b[0] > hi + 1):
            continue
        k = int(min(4_000_000, max(2000, m.area / 0.02)))
        pts = np.vstack([trimesh.sample.sample_surface(m, k, seed=3)[0], m.vertices])
        pts = pts[np.all((pts >= cv.lo - 0.5) & (pts <= hi + 0.5), axis=1)]
        i = np.floor((pts - cv.lo) / H + 0.5).astype(int)
        ok = np.all((i >= 0) & (i < cv.n), axis=1)
        out[i[ok, 0], i[ok, 1], i[ok, 2]] = True
    if coarse is not None:
        out |= cv.sample(coarse.astype(np.float32)) > 0.5
    return out


def dist_mm(mask):
    return (ndimage.distance_transform_edt(~mask) * H).astype(np.float32)


# ============================================================================================ build
def build(args):
    t0 = time.time()
    man, body = F.load_body()
    R, skins = room(body)
    print(f"room grids {time.time() - t0:.0f} s", flush=True)
    its = items()
    by = {it.name: it for it in its}
    parts = body.parts
    head = [n for n, p in parts.items() if p["owning_link"] == "head"]

    lo = np.min([it.B[0] for it in its], axis=0) - [6, 6, 8]
    hi = np.max([it.B[1] for it in its], axis=0) + [7, 6, 6]
    cv = PC.Canvas(lo, hi)
    print(f"canvas {cv.n} ({np.prod(cv.n) / 1e6:.1f} M voxels)", flush=True)

    def mesh(n):
        m = body.mesh(n)
        return m if m.is_watertight else m.convex_hull

    fixed_names = [n for n in head if n not in skins and n not in REPLACED and n not in FAN_SCREWS]
    others = [n for n in fixed_names if n != FAN]
    s_other = solid_on(cv, [mesh(n) for n in others + skins], R["fixed"] | R["wall"])     # fan screws: they mate
    s_fan = solid_on(cv, [mesh(FAN)], R["fan"])
    d_other, d_fan = dist_mm(s_other), dist_mm(s_fan)
    # the fan's interior from the coarse grid is part of s_other already; the fan's own distance governs near its face
    d_sw = cv.sample((ndimage.distance_transform_edt(~R["sw"]) * F.P - 0.5 * F.P).astype(np.float32))
    bad_fixed = (d_other < CLEAR_FIXED) | (d_fan < CLEAR_FIXED)
    bad_sw = d_sw < CLEAR_MOVING
    print(f"clearance fields {time.time() - t0:.0f} s", flush=True)

    # the fan unit goes in along -y: nothing fixed behind (larger y than) a bracket voxel in its x-z column
    unit_fixed = solid_on(cv, [mesh(n) for n in fixed_names if n not in FAN_UNIT + BRIDGE_NUTS])
    shadow = np.flip(np.maximum.accumulate(np.flip(unit_fixed, axis=1), axis=1), axis=1)
    shadow = ndimage.binary_dilation(shadow, iterations=2)
    # room for the two fan bridge nuts (on the plate's back after the fan unit is in) and a hand or spanner to them
    nut_room = cv.new()
    for n in BRIDGE_NUTS:
        b = np.asarray(parts[n]["bounds_mm"], float)
        c = (b[0] + b[1]) / 2
        cv.cyl(nut_room, 1, c, NUT_ROOM_R, b[0][1], 400.0)

    report = dict(task="T-qkhhnx", decision="owner 2026-12-21: the ROCK 4D's right bus adapters and 5 V regulator move "
                  "to the head", head_fit_sha256=hashlib.sha256(HEAD_FIT.read_bytes()).hexdigest(),
                  base_manifest=F.MANIFEST, base_manifest_sha256=hashlib.sha256((ROOT / F.MANIFEST).read_bytes()).hexdigest(),
                  head_source=man["neck_source"], voxel_mm=H, clearance_fixed_mm=CLEAR_FIXED,
                  clearance_moving_mm=CLEAR_MOVING, neck_pitch_samples=len(R["pitches"]), parts={}, items={}, screws=[],
                  findings=[], replaced_parts=list(REPLACED), position_changes="none: each board sits in its head-fit "
                  "envelope, the PCB on the envelope's back face (p0 = 0)")

    prot, fill, holes = cv.new(), cv.new(), cv.new()
    keep_board, keep_own = {}, cv.new()
    for it in its:
        it.protected(cv, prot)
        it.fill(cv, fill)
        it.holes(cv, holes)
        it.keepout(cv, keep_own, own=True)
        keep_board[it.name] = cv.new()
        it.keepout(cv, keep_board[it.name])

    # fan bosses: M3 x 4 inserts in place of the three nuts, bearing on the fan's back face
    boss = cv.new()
    screws, inserts, spacers = [], [], []
    fan_points = []
    for s in FAN_SCREWS:
        b = np.asarray(parts[s]["bounds_mm"], float)
        c = (b[0] + b[1]) / 2
        y0 = FAN_BACK_Y + CONTACT
        cv.cyl(boss, 1, c, M3_BOSS_R, y0, by["TTL_R_Waveshare_adapter"].yb - CONTACT)
        cv.cyl(holes, 1, c, M3_INSERT["hole_r"], y0 - 0.01, y0 + M3_INSERT["L"] + 0.2)
        inserts.append((((c[0], y0, c[2]), (c[0], y0 + M3_INSERT["L"], c[2])), "M3"))
        fan_points.append(dict(screw=s, x=round(float(c[0]), 2), z=round(float(c[2]), 2),
                               screw_tip_y=round(float(b[1][1]), 2), insert_y=[round(y0, 2), round(y0 + M3_INSERT["L"], 2)],
                               engagement_mm=round(float(b[1][1]) - y0, 2)))
    report["fan_mount"] = dict(how="three bosses on the fan's back face (y %.1f, 0.1 mm air) with M3 x 4 heat-set inserts; "
                                   "the fan's own M3 x 16 from the plate front thread into them in place of the ISO 4032 "
                                   "nuts and ISO 7092 washers" % FAN_BACK_Y, points=fan_points)
    for it in its:
        s = it.screw()
        screws.append(dict(s, name=f"{TAG}_board_{it.name}_M2x6"))
        inserts.append((s["insert"], "M2"))
        spacers.append(s["spacer"])

    # structure
    for lo_, hi_ in (POST, TOP, BRIDGE, CAN_POST, CAN_RIB):
        cv.box(fill, lo_, hi_)

    all_boards = cv.new()
    for k in keep_board.values():
        all_boards |= k
    # protected: cut by other boards' ways in, the clearances (bosses may bear on the fan) and the holes
    prot_cut = cv.new()
    for it in its:
        mine = cv.new()
        it.protected(cv, mine)
        oth = cv.new()
        for o in its:
            if o is not it:
                oth |= keep_board[o.name]
        hit = mine & oth
        if hit.any():
            report["findings"].append(dict(item=it.name, what="card guide inside another board's way in (cut)",
                                           mm3=round(cv.vol(hit), 1)))
        prot_cut |= hit
        clr = mine & ~hit & (bad_fixed | bad_sw)
        if clr.any():
            idx = np.argwhere(clr)
            report["findings"].append(dict(item=it.name, what="card guide within 1 mm of a fixed part or the skin (cut)",
                                           mm3=round(cv.vol(clr), 1),
                                           bounds_mm=[[round(float(v), 1) for v in cv.lo + H * idx.min(0)],
                                                      [round(float(v), 1) for v in cv.lo + H * idx.max(0)]]))
        prot_cut |= clr
    boss_bad = boss & ((d_other < CLEAR_FIXED) | bad_sw)
    report["parts"][TAG] = dict(fan_boss_in_clearance_of_other_parts_mm3=round(cv.vol(boss_bad), 1))
    report["parts"][TAG]["path_shadow_on_protected_mm3"] = round(cv.vol((prot | boss) & shadow), 1)
    report["parts"][TAG]["nut_room_on_protected_mm3"] = round(cv.vol((prot | boss) & nut_room), 1)

    fill_ok = fill & ~bad_fixed & ~bad_sw & ~keep_own & ~all_boards & ~shadow & ~nut_room
    fill_ok = ndimage.binary_opening(fill_ok, iterations=2)
    solid = ((prot & ~prot_cut) | fill_ok | (boss & ~boss_bad)) & ~holes
    PC.DROPPED.clear()
    solid, dropped = PC.largest(solid, cv)
    report["parts"][TAG]["fragments_dropped_mm3"] = dropped
    report["parts"][TAG]["fragments_dropped"] = list(PC.DROPPED)
    # what the bracket would still break, measured on its final voxels (should be zero: everything above is trimmed)
    report["parts"][TAG]["voxels_within_1mm_of_fixed_mm3"] = round(cv.vol(solid & (d_other < CLEAR_FIXED) & ~boss), 2)
    report["parts"][TAG]["voxels_within_2mm_of_sweep_mm3"] = round(cv.vol(solid & bad_sw), 2)
    report["parts"][TAG]["min_distance_to_fixed_mm"] = round(float(d_other[solid & ~boss].min()), 2)
    report["parts"][TAG]["min_distance_to_sweep_mm"] = round(float(d_sw[solid].min()), 2)
    report["parts"][TAG]["min_distance_to_fan_off_bosses_mm"] = round(float(d_fan[solid & ~ndimage.binary_dilation(boss, iterations=2)].min()), 2)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "parts").mkdir(exist_ok=True)
    for f in (OUT / "parts").glob("*"):
        f.unlink()
    rows = [emit(cv, solid, report)]
    rows += hardware_rows(screws, inserts, spacers, its, report)
    for it in its:
        report["items"][it.name] = dict(
            normal="xyz"[it.na], components_toward=("+" if it.n > 0 else "-") + "xyz"[it.na],
            pcb_back_face_mm=round(float(it.yb), 2), length_axis="xyz"[it.ua], rails_on="xyz"[it.va] + " edges",
            load=(f"slides {'+' if it.near == 0 else '-'}{'xyz'[it.ua]} along full-length grooves from its "
                  f"{'low' if it.near == 0 else 'high'}-{'xyz'[it.ua]} end to the end stop" if it.slide else
                  f"lands moving {'-' if it.n > 0 else '+'}{'xyz'[it.na]} {SLIDE} mm short of its stop, slides "
                  f"{SLIDE} mm {'-' if it.near == 1 else '+'}{'xyz'[it.ua]} into the far-end grooves"),
            screw_hole_mm=[round(float(x), 2) for x in it.pt(*it.hole(), 0)],
            retention="M2 x 6 with a 2 mm M2 tube under the head through its near-end corner hole into an M2 x 3 insert",
            hole_basis="corner hole 2.5 mm in from the board edges: assumed for the bought modules (rs05_power_carriers)")
    write_overlay(man, rows, report)
    report["assembly"] = assembly(its, report)
    report["cables"] = CABLES
    report["seconds"] = round(time.time() - t0, 1)
    (OUT / "report.json").write_text(json.dumps(report, indent=1, default=float))
    print(f"wrote {OVERLAY.relative_to(ROOT)} and {(OUT / 'report.json').relative_to(ROOT)} ({time.time() - t0:.0f} s)")
    print(json.dumps(dict(part=report["parts"][TAG], findings=report["findings"]), indent=1, default=float))


# ============================================================================================ rows
def row(name, role, mesh, doc, color, **extra):
    f = OUT / "parts" / f"{name}.stl"
    mesh.export(f)
    lo, hi = mesh.bounds
    r = dict(name=name, owning_link="head", role=role, mesh=str(f.relative_to(ROOT)), mesh_units="mm",
             bounds_mm=[[round(float(v), 3) for v in lo], [round(float(v), 3) for v in hi]],
             mesh_sha256=hashlib.sha256(f.read_bytes()).hexdigest(), color=list(color), display_group="mechanism",
             display_groups=["mechanism"], parent_assembly="rs05_head_power_bracket", rs05_new=role.startswith("printed"),
             notes=doc, volume_mm3=round(float(abs(mesh.volume)), 1),
             head_power="robot/body/rs05/rs05_head_power_bracket.py (T-qkhhnx)")
    r.update(extra)
    return r


def emit(cv, solid, report):
    mesh = PC.mesh_of(cv, solid)
    ext = mesh.bounds[1] - mesh.bounds[0]
    p = report["parts"][TAG]
    p.update(voxel_volume_mm3=round(cv.vol(solid), 1), mesh_volume_mm3=round(float(mesh.volume), 1),
             mass_g=round(float(mesh.volume) * PC.DENSITY / 1000.0, 1), size_mm=[round(float(x), 1) for x in ext],
             watertight=bool(mesh.is_watertight), faces=len(mesh.faces), bed_fits_256=bool(all(x <= 256 for x in ext)))
    print(f"  {TAG}: {p['mass_g']} g, {p['size_mm']} mm, watertight {p['watertight']}", flush=True)
    return row(TAG, "printed_structural_carrier", mesh, "RS05 head power bracket: card guides for TTL_R, CAN_R and the "
               "head 5 V regulator, on the fan's three M3 x 16 (M3 x 4 inserts in place of the fan nuts)",
               (70, 130, 220, 255), material="Bambu PAHT-CF (as the head's printed parts)",
               mass_kg=round(float(mesh.volume) * PC.DENSITY * 1e-6, 4),
               mass_basis=f"closed mesh volume x {PC.DENSITY} g/cm3 (Bambu PAHT-CF)")


def hardware_rows(screws, inserts, spacers, its, report):
    rows = []
    for s in screws:
        m = PC.screw_mesh(s)
        rows.append(row(s["name"], "fastener", m, s["clamps"], (215, 222, 230, 255),
                        hardware_spec=dict(kind="screw", standard="ISO 7380-1", thread="M2", length_mm=6,
                                           head="hex socket button head", set_line="M2 x 6"),
                        mass_kg=round(float(m.volume) * PC.STEEL * 1e-6, 5)))
        report["screws"].append(dict(name=s["name"], thread="M2", length_mm=6, clamps=s["clamps"],
                                     head_seat_mm=[round(float(x), 2) for x in s["seat"]],
                                     axis=[float(x) for x in s["axis"]]))
    ro, ri = PC.TUBE["M2"]
    m = trimesh.util.concatenate([PC.tube_mesh(a, b, ro, ri) for a, b in spacers])
    rows.append(row(f"{TAG}_board_spacers", "spacer", m, "2 mm M2 304 tubes (hardware set, the tube as a spacer) under the "
                    "three board screws' heads", (215, 222, 230, 255), mass_kg=round(float(m.volume) * PC.STEEL * 1e-6, 5),
                    hardware_spec=dict(kind="spacer", thread="M2", outer_dia_mm=3.5, inner_dia_mm=2.1, length_mm=SPACER)))
    for thread in ("M2", "M3"):
        ms = [PC.tube_mesh(a, b, (PC.INSERT["M2"]["r"] if thread == "M2" else M3_INSERT["r"]), 0.8 if thread == "M2" else 1.25)
              for (a, b), t in inserts if t == thread]
        m = trimesh.util.concatenate(ms)
        L, od = (3.0, 3.6) if thread == "M2" else (4.0, 4.6)
        doc = ("M2 x 3 brass heat-set inserts (hardware set) in the board bosses" if thread == "M2" else
               "M3 x 4 brass heat-set inserts (hardware set) in the fan bosses: the fan's three M3 x 16 thread into them")
        rows.append(row(f"{TAG}_{thread}_inserts", "threaded_sleeve", m, doc, (200, 170, 90, 255),
                        hardware_spec=dict(kind="insert", thread=thread, length_mm=L, outer_dia_mm=od),
                        mass_kg=round(float(m.volume) * 8.5e-6, 5)))
    for it in its:
        rows.append(row(it.name, "purchased_module", it.board_mesh(), f"{it.name}: board {it.r['board_mm']} mm as a box at "
                        "its seat (head fit item, components 1.2 mm in from the grooved edges)", (42, 134, 82, 255)))
    return rows


def write_overlay(man, rows, report):
    keep = [p for p in man["parts"] if p["name"] not in REPLACED]
    out = dict(man, parts=keep + rows)
    out["study_id"] = man.get("study_id")
    out["head_power"] = dict(builder="robot/body/rs05/rs05_head_power_bracket.py", task="T-qkhhnx", base=F.MANIFEST,
                             base_sha256=report["base_manifest_sha256"], head_source=man["neck_source"],
                             fit_record=str(HEAD_FIT.relative_to(ROOT)), removed=list(REPLACED),
                             added=[r["name"] for r in rows])
    report["added_parts"] = [r["name"] for r in rows]
    OVERLAY.write_text(json.dumps(out, indent=1))


CABLES = [
    dict(cable="TTL_R USB (ROCK 4D host port to the Waveshare adapter)", route="from the adapter's USB-C on its component "
         "side (+y, toward the back skin) down past the bracket's lower edge and forward under the fan to the ROCK 4D's "
         "USB ports at its right (+x) edge; a short (about 0.15 m) USB-C to USB-A lead with a right-angle USB-C plug: "
         "the back skin is 4 to 8 mm behind the adapter's components, too little for a straight plug"),
    dict(cable="TTL_R servo bus", route="the adapter's servo header and power input on its component side; the bus leaves "
         "the head down through the neck opening to the right arm's ST3215 chain"),
    dict(cable="CAN_R USB", route="from the CANable's USB-C at its low (-z) end, which is its near end: straight down out of "
         "the adapter's slide-in opening and forward round the bridge's lower post to the ROCK 4D's USB ports at x 43; "
         "right-angle USB-C plug (the room below the adapter to the skin is about 8 to 12 mm)"),
    dict(cable="CAN_R bus", route="CAN_H / CAN_L / GND from its screw terminal at the top (+z) end, beside the bridge "
         "(the bridge crosses at y 22.3 .. 28.5; leave the terminal's wires at y < 22 or y > 29), down the back of the "
         "head to the neck opening and into the neck harness to the right-side RS05 bus"),
    dict(cable="Reg_5V input and output", route="12 V head feed (Reg_12V_H in the torso) up through the neck opening to the "
         "regulator's input at its -x (near) end; its 5 V output to the ROCK 4D's power input, short leads forward over "
         "the fan bridge plate; solder the leads before the regulator slides in (its pins are at the slide-in end)"),
    dict(cable="LEFT pair (CAN_L and TTL_L, in the torso)", route="two USB cables from the torso's left CAN and servo-bus "
         "adapters up through the neck (inside the neck harness, with slack for neck yaw -60..60 deg and pitch -30..18 deg "
         "at the neck joints) into the head through the neck opening, to the ROCK 4D's remaining USB host ports; a USB "
         "hub is not in the head: the ROCK 4D needs four USB host connections for the four adapters (check its port "
         "count when the harness is designed)"),
]


def assembly(its, report):
    b = {it.name: it for it in its}
    steps = [
        dict(step="bracket prep", what="3 M3 x 4 heat-set inserts into the fan bosses from the fan-side face (flush); "
             "3 M2 x 3 inserts into the board bosses"),
        dict(step="regulator", part="Reg_5V_head_D24V50F5", direction="+x",
             what="leads soldered first; slides +x along its full-length grooves (PCB up, components down) from the open "
                  "-x end to the end stop; M2 x 6 with a 2 mm M2 tube from below (+z) through its corner hole at "
                  f"{report['items']['Reg_5V_head_D24V50F5']['screw_hole_mm']} into the insert"),
        dict(step="CAN adapter", part="CAN_R_CANable2", direction="+z",
             what="slides up (+z) its full length along the grooves behind it (PCB at x 33, components toward -x) to the "
                  "top end stop; M2 x 6 with a 2 mm M2 tube along +x through its lower corner hole at "
                  f"{report['items']['CAN_R_CANable2']['screw_hole_mm']} into the insert"),
        dict(step="servo-bus adapter", part="TTL_R_Waveshare_adapter", direction="-y",
             what=f"lands on its seats (moving -y) {SLIDE} mm right of its stop, slides {SLIDE} mm -x into the left "
                  "grooves; M2 x 6 with a 2 mm M2 tube along -y through its right lower corner hole at "
                  f"{report['items']['TTL_R_Waveshare_adapter']['screw_hole_mm']} into the insert"),
        dict(step="cables on the bench", what="plug the USB leads (right-angle plugs) and the CAN and servo-bus leads into "
             "the three boards while they are reachable: once the fan unit is in, the adapters' component sides face "
             "the back skin and the regulator's face the fan"),
        dict(step="fan unit (main's neck_head_fan_bench, changed)", direction="-y",
             what="fan with its formed leads onto the back of the fan bridge plate as today; the loaded bracket onto the "
                  "fan's back face (bosses on the three corner holes); the three M3 x 16 from the plate front (hex key 2) "
                  "through plate and fan into the bracket's M3 inserts, in place of the ISO 4032 nuts and ISO 7092 "
                  "washers (" + ", ".join(REPLACED) + ")"),
        dict(step="fan unit into the head (main's neck_head_bench:p013)", direction="-y",
             what="the fan unit with the bracket and boards onto the lower post and guard tab from behind, as today; "
                  "then the two M2.5 x 25 from the carrier front into fan_bridge_nut_0 / _1 on the plate's back: the "
                  "bracket keeps a 4.5 mm radius column behind each nut free (x 17.7, z 425.9 / 474.9)"),
        dict(step="head unit onto the neck, harness", what="as main's head order (neck_head:p007), then route the leads "
             "(cables) and close the head skin (front, back) as today"),
    ]
    return steps


# ============================================================================================ views
def views(args):
    sys.path.insert(0, str(ROOT / "robot/actuators/rs05-fit"))
    import views as V
    man = json.loads(OVERLAY.read_text())
    WORK.mkdir(parents=True, exist_ok=True)
    head = [p for p in man["parts"] if p["owning_link"] == "head"]
    scene = dict(man, parts=head)
    focus = "[[0.005,0.012,0.455],0.30]"
    V.VIEWS = (("back", -90, 0), ("side", 0, 0), ("top", -90, -89), ("owner", -60, -30))
    for name, regex, shells in (("head-power-skin", None, "clear"), ("head-power-open", None, "off"),
                                ("head-power-bracket", r"^(head_power_bracket|TTL_R|CAN_R|Reg_5V|SameSky|fan_)", "off")):
        out = WORK / f"{name}.png"
        V.render(scene, out, regex, shells, focus if name != "head-power-bracket" else "[[0.007,0.02,0.455],0.24]", {},
                 args.size)
        print("render", out.relative_to(ROOT))
    V.VIEWS = (("back", -90, 0), ("side", 0, 0), ("top", -90, -89), ("owner", -60, -30))
    out = WORK / "head-power-bracket-alone.png"
    V.render(scene, out, r"^head_power_bracket", "off", "[[0.007,0.02,0.455],0.22]", {}, args.size)
    print("render", out.relative_to(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build", "views"))
    ap.add_argument("--size", type=int, default=560)
    a = ap.parse_args()
    if a.cmd == "build":
        build(a)
    else:
        views(a)


if __name__ == "__main__":
    main()
