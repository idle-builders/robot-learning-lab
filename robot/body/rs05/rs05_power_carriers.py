"""RS05 torso power carriers (T-qkhhnx): the printed front and rear carriers that hold the tenth cell and the twelve boards
and ports where the torso fit put them (robot/electronics/power/rs05-fit.json, scenario carriers_final), replacing
today's front power carrier (stage 3 and the r33 supervisor / precharge boards) and rear IMU/ADC carrier (stage 4).
Today's spine chassis, pelvis cradle and nine cells with their fins stay as they are.

Every board sits in a card guide on its two long edges (the fit's allowances: 2 mm rail beyond each long edge, a 1.5 mm
wire band on each short edge), in the plane the fit put it, its components facing the open shell side:

  seat        a 1 mm ledge behind the PCB (0.6 mm on brackets), 1 mm under each long edge;
  side wall   from 0.2 mm beyond the edge to the rail's outer face, up to 1.2 mm in front of the PCB;
  groove      at the far end only: a 1 mm lip over the PCB's two far corners for the last 1.1 mm, 0.2 mm over the
              PCB (1.6 + 0.2 groove), and a corner end stop in the band;
  retention   one M2 x 6 (hardware set) through the board's near-end corner hole into an M2 x 3 heat-set insert in a boss
              behind the PCB; the XT60 / XT30 bodies have no hole: a cable tie through two slots in the seats.

A board goes in from its recorded open side (moving +y from the front, -y from the back) 1.3 mm
short of its stop, so it clears the lips, lands on the seats and slides 1.3 mm into the far-end grooves; then its screw.
The fit placed each board with a straight path past the boards before it, so a board that stands in front of an earlier
one (front: the CAN adapter before the distribution and servo-bus boards; rear: the ADC and the XT30 before the BMS, the
head regulator and the IMU) cannot have its rails on the carrier that is screwed on first: those boards sit on a small
bracket screwed to the carrier after the boards behind it. The tenth cell sits in a saddle (back half ring, side walls,
end plates) and is held from the front by a printed strap screwed into the saddle's walls.

Each carrier is the card guides, the saddle and the chassis pads (protected: never trimmed) joined by plates behind the
boards, posts and beams (fill), trimmed to the fit's room: 1 mm from fixed parts and the shells, 2 mm from the room the
hips, shoulders and neck sweep, 0.5 mm from the carrier's own straight insertion path past fixed parts and the zero-pose
limbs, and clear of every board and its insertion prism. Fastening reuses the chassis's bores:

  rear    4 of the 6 stage-4 M2.5 threaded steel sleeves in the chassis back face (the two at x -11.2 sit under the BMS
          with only 3.8 mm of room and a bore that ends 4 mm short of an M2.5 x 10 tip); M2.5 x 10 through a 2 mm M3 tube;
  front   the 4 stage-3 bores in the chassis's front rib (x +-17, z 288 / 338): their clearance sleeves give way to M2 x 3
          heat-set inserts (3 mm rib, 3.3 mm bore; the cells sit 0.25 mm behind the rib, so no nut fits; stage 3 never
          had screws there); M2 x 6 through a 4 mm M2 tube.

Built on a 0.25 mm voxel grid from axis-aligned boxes and cylinders (sharp mating faces and bores), meshed by marching
cubes. Measurements only; nothing accepts or rejects.

    .venv/bin/python -B robot/body/rs05/rs05_power_carriers.py build    # parts, overlay manifest, report
    MUJOCO_GL=cgl .venv/bin/python -B robot/body/rs05/rs05_power_carriers.py views   # renders to .cache/work/rs05-carriers

Writes artifacts/robot/body/rs05/carriers/ (parts, report.json) and the overlay manifest
artifacts/robot/body/rs05/carriers/assembly-parts-rs05-carriers.json: the RS05 variant manifest with the stage 3 / stage 4
parts out and the carriers, brackets, strap, hardware, boards and the tenth cell in. The checks and the fit read it with
--manifest.
"""
from __future__ import annotations

import argparse
import copy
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
sys.path.insert(0, str(ROOT / "robot/body/checks"))
import rs05_fit as FIT  # noqa: E402

BASE = "artifacts/robot/body/rs05/assembly-parts-rs05.json"
FIT_RECORD = ROOT / "robot/electronics/power/rs05-fit.json"
BOARDS_RECORD = ROOT / "robot/electronics/power/rs05-boards.json"
SCENARIO = "carriers_final"
OUT = ROOT / "artifacts/robot/body/rs05/carriers"
OVERLAY = OUT / "assembly-parts-rs05-carriers.json"
WORK = ROOT / ".cache/work/rs05-carriers"

H = 0.25                 # voxel pitch of the carrier build (mm)
DENSITY = 1.06           # Bambu PAHT-CF g/cm3 (robot/body/checks/data/materials.json; as the RS05 kit and today's carriers)
STEEL = 7.93             # g/cm3, 304 sleeves, inserts as steel-equivalent (brass 8.5)

# card guide (mm); RAIL and BAND are the fit's planning allowances (rs05_fit.GUIDE_RAIL_MM, WIRE_BAND_MM)
RAIL, BAND = FIT.GUIDE_RAIL_MM, FIT.WIRE_BAND_MM
PCB = 1.6
GAP = 0.2                # groove clearance over the PCB / beyond its edge
SEAT_T = 1.0             # ledge behind the PCB
CONTACT = 0.1            # air left at every designed contact face (board on its seat, pad on the chassis)
LIP_T = 1.0              # groove lip in front of the PCB
EDGE_IN = 1.0            # board edge inside the groove
SLIDE = 1.3              # the board lands this far short of its stop, then slides into the far-end grooves
LIP_U = SLIDE - GAP      # lip length over the PCB's far corners
SLAB_GAP, SLAB_T = 0.6, 1.6   # plate behind the PCB: air gap for solder joints, thickness
BOSS_R, BOSS_D = 2.6, 3.1     # retention boss behind the PCB (radius, depth): the M2 x 3 insert and 0.1 mm
SPACER = 2.0                  # M2 tube under the retention screw's head: an M2 x 6 then ends 2.4 mm behind the PCB
BRACKET_SEAT_T = 0.6          # seats of the boards on a bracket: 1 mm of room to the board behind (fit)
WINDOW = 5.0                  # frame width of the plate behind a board round its window

# hardware set (robot/body/standard-hardware/hardware-set.json on main, owner 2026-12-14; M-fqgnv4): ISO 7380-1 heads
# (robot/body/checks/data/hardware.json head_types: M2 dk 3.8 k 1.3, M2.5 dk 4.7 k 1.5), 304 tubes M2 3.5 / 2.1 and M3
# 4.5 / 3.1 (an M2.5 passes the M3 tube) in 2 / 3 / 4 / 6 / 8 mm, brass heat-set inserts M2 x 3 (OD 3.6)
HEAD = {"M2": (1.9, 1.3), "M2.5": (2.35, 1.5)}
TUBE = {"M2": (1.75, 1.05), "M3": (2.25, 1.55)}
INSERT = dict(M2=dict(r=1.8, L=3.0, hole_r=1.6))
SET_LENGTHS = {"M2": (6, 8, 10, 12), "M2.5": (10, 25)}

# chassis interfaces (robot/body/torso/common.py stage_interface_specs, stage4_rail_sites; probed on the RS05 chassis mesh)
REAR_FACE_Y = 35.40                       # chassis back face at the stage-4 rail sites (common.STAGE4_RAIL_Y0)
REAR_SITES = ((-33.6, 304.0), (-33.6, 335.0), (11.2, 304.0), (11.2, 335.0))   # threaded sleeves stage4_0, _1, _4, _5
REAR_SLEEVES_KEPT = ("stage1_iface_threaded_sleeve_stage4_0_M2p5", "stage1_iface_threaded_sleeve_stage4_1_M2p5",
                     "stage1_iface_threaded_sleeve_stage4_4_M2p5", "stage1_iface_threaded_sleeve_stage4_5_M2p5")
REAR_PAD_T = 2.0                          # M3 tube 2 mm; M2.5 x 10 tip at y 27.4 in the open bore (ends at y 25.6)
FRONT_FACE_Y = -6.10                      # chassis front rib (common.stage_interface_specs stage 3 support face)
FRONT_RIB_T = 3.0                         # rib -6.1 .. -3.1 (probed), the M2 x 3 insert's length
FRONT_SITES = ((-17.0, 288.0), (-17.0, 338.0), (17.0, 288.0), (17.0, 338.0))
FRONT_PAD_T = 4.0                         # M2 tube 4 mm; M2 x 6 engages 2 mm of the 3 mm insert, tip 1 mm before the rib's back

CELL_R = FIT.CELL_D / 2 + FIT.WRAP        # 11.35: the cell with its wrap allowance (fit)
SADDLE_IN = CELL_R + 0.15
SADDLE_W = FIT.SADDLE_WALL_MM

DROP = FIT.FRONT_CARRIER + FIT.REAR_CARRIER      # the parts the fit's carriers_final scenario takes out


# ============================================================================================ room (fit grids)
def room():
    """The fit's torso grids for carriers_final (1 mm): fixed parts kept, shells, moving sweeps, zero-pose limbs. The fit
    measures against main's ST3215 neck (rs05_fit.compose_neck); this branch's manifest still carries the XM335 neck,
    so its torso parts (root cradle, yaw case, screws) count as fixed too."""
    key = hashlib.sha256((ROOT / BASE).read_bytes() + FIT_RECORD.read_bytes() + b"xm335").hexdigest()[:16]
    f = WORK / f"room-{key}.npz"
    if f.exists():
        z = np.load(f)
        return {k: z[k] for k in z.files}
    _, body = FIT.load_body()
    sets = FIT.limb_sets(body)
    wall, fixed, _ = FIT.torso_room(body, lambda n, p: n.startswith(DROP))
    from bodylib import load_mesh
    for p in json.loads((ROOT / BASE).read_text())["parts"]:
        if p["owning_link"] == "torso" and p["name"].startswith(FIT.XM335_PARTS) and p.get("mesh"):
            m = load_mesh(p["mesh"])
            if p.get("placement_offset_mm"):
                m.apply_translation(p["placement_offset_mm"])
            FIT.mark(fixed, FIT.solid_points(m, FIT.key(p)))
    asm = FIT.assembly_obstacles(body)
    sw, _ = FIT.swept(body, sets)
    fw, bw = np.zeros(FIT.SHAPE, bool), np.zeros(FIT.SHAPE, bool)
    FIT.mark(fw, FIT.solid_points(body.mesh(FIT.SHELLS[0]), FIT.key(body.parts[FIT.SHELLS[0]])))
    FIT.mark(bw, FIT.solid_points(body.mesh(FIT.SHELLS[1]), FIT.key(body.parts[FIT.SHELLS[1]])))
    WORK.mkdir(parents=True, exist_ok=True)
    out = dict(wall=wall, fixed=fixed, asm=asm, sw=sw, fw=fw, bw=bw)
    np.savez_compressed(f, **out)
    return out


def clearance_field(R, side):
    """Signed room on the fit grid (mm, >= 0 where the carrier may be): 1 mm to the shells, 2 mm to the swept limbs and
    neck, 0.5 mm to the straight insertion path's obstacles (front: from -y; rear: from +y), 0.3 mm to the fixed parts
    on this 1 mm grid (near_field keeps the fill 0.5 mm off their exact surfaces)."""
    def dist(mask):
        return ndimage.distance_transform_edt(~mask) * FIT.P - 0.5 * FIT.P
    obstacles = R["fixed"] | R["asm"] | (R["bw"] if side == "front" else R["fw"])
    if side == "front":
        shadow = np.maximum.accumulate(obstacles, axis=1)
    else:
        shadow = np.flip(np.maximum.accumulate(np.flip(obstacles, axis=1), axis=1), axis=1)
    g_move = np.minimum.reduce([dist(R["sw"]) - 2.0, dist(R["wall"]) - 1.0, dist(shadow) - 0.5])
    g = np.minimum(g_move, dist(R["fixed"]) - 0.3)
    return g.astype(np.float32), g_move.astype(np.float32)


# ============================================================================================ voxel canvas
class Canvas:
    """Boolean voxel masks over a box at pitch H (voxel centres lo + H i)."""

    def __init__(self, lo, hi):
        self.lo = np.asarray(lo, float)
        self.n = np.ceil((np.asarray(hi, float) - self.lo) / H).astype(int) + 1
        self.ax = [self.lo[a] + H * np.arange(self.n[a]) for a in range(3)]

    def new(self):
        return np.zeros(tuple(self.n), bool)

    def sl(self, lo, hi):
        out = []
        for a in range(3):
            i0 = int(np.ceil((lo[a] - self.lo[a]) / H - 1e-9))
            i1 = int(np.floor((hi[a] - self.lo[a]) / H + 1e-9)) + 1
            out.append(slice(max(i0, 0), min(max(i1, 0), self.n[a])))
        return tuple(out)

    def box(self, m, lo, hi, val=True):
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        m[self.sl(lo, hi)] = val

    def cyl(self, m, axis, c, r, t0, t1, val=True):
        """Cylinder along axis (0 x, 1 y, 2 z) through c (3-vector; the axis component ignored), radius r, t0..t1."""
        lo, hi = np.array(c, float) - r, np.array(c, float) + r
        lo[axis], hi[axis] = min(t0, t1), max(t0, t1)
        s = self.sl(lo, hi)
        o = [a for a in range(3) if a != axis]
        g0 = self.ax[o[0]][s[o[0]]][:, None] - c[o[0]]
        g1 = self.ax[o[1]][s[o[1]]][None, :] - c[o[1]]
        disk = g0 ** 2 + g1 ** 2 <= r * r
        shape = [1, 1, 1]
        shape[o[0]], shape[o[1]] = disk.shape
        d3 = disk.reshape(shape)
        if val:
            m[s] |= d3
        else:
            m[s] &= ~d3

    def sample(self, field, step=None):
        """A field on the fit grid (1 mm cells from FIT.LO) evaluated at every voxel centre (trilinear)."""
        out = np.empty(tuple(self.n), np.float32)
        X, Y = np.meshgrid(self.ax[0], self.ax[1], indexing="ij")
        cx = (X - FIT.LO[0]) / FIT.P - 0.5
        cy = (Y - FIT.LO[1]) / FIT.P - 0.5
        for k, z in enumerate(self.ax[2]):
            cz = np.full_like(cx, (z - FIT.LO[2]) / FIT.P - 0.5)
            out[:, :, k] = ndimage.map_coordinates(field, [cx, cy, cz], order=1, mode="nearest")
        return out

    def vol(self, m):
        return float(m.sum()) * H ** 3


def mesh_of(cv, m, sigma=0.55):
    """Closed marching-cubes mesh of a voxel mask (lightly smoothed), decimated."""
    from skimage.measure import marching_cubes
    import fast_simplification
    v = ndimage.gaussian_filter(np.pad(m, 3).astype(np.float32), sigma)
    verts, faces, _, _ = marching_cubes(v, 0.5, spacing=(H, H, H))
    verts += cv.lo - 3 * H
    mesh = trimesh.Trimesh(verts, faces[:, ::-1], process=True)
    target = 120000
    if len(mesh.faces) > target:
        try:
            vv, ff = fast_simplification.simplify(mesh.vertices, mesh.faces, 1 - target / len(mesh.faces))
            dec = trimesh.Trimesh(vv, ff, process=True)
            if dec.is_watertight:
                mesh = dec
        except Exception:
            pass
    if mesh.volume < 0:
        mesh.invert()
    return mesh


# ============================================================================================ items
class Item:
    """A placed board (fit record) in its card-guide frame: u along the band (long) edges' normal... u = the board's
    length axis (bands at its ends), v = its width axis (rails on the long edges), w = height from the envelope's back
    face toward the open side (y = yb + n w)."""

    def __init__(self, r, side, kinds):
        self.name, self.r, self.side = r["item"], r, side
        self.B = np.asarray(r["bounds_mm"], float)
        self.n = -1.0 if side == "front" else 1.0
        self.yb = self.B[1][1] if self.n < 0 else self.B[0][1]
        self.kind = kinds.get(self.name, "bought")
        self.cell = r.get("mount") == "saddle"
        self.connector = False
        self.tie = False
        if self.cell:
            return
        a, b, t = r["board_mm"]
        ext = self.B[1] - self.B[0]
        if abs(ext[0] - (a + 2 * BAND)) < 0.05 and abs(ext[2] - (b + 2 * RAIL)) < 0.05:
            self.ua, self.va = 0, 2
        elif abs(ext[2] - (a + 2 * BAND)) < 0.05 and abs(ext[0] - (b + 2 * RAIL)) < 0.05:
            self.ua, self.va = 2, 0
        else:
            raise ValueError(f"{self.name}: envelope {ext} is not board {r['board_mm']} + allowances")
        self.t = t
        self.connector = self.name.startswith(("XT60", "XT30"))
        self.tg = t if self.connector else PCB          # what the groove holds: the PCB, or a connector body
        self.u = (self.B[0][self.ua], self.B[1][self.ua])
        self.v = (self.B[0][self.va], self.B[1][self.va])
        self.ub = (self.u[0] + BAND, self.u[1] - BAND)
        self.vb = (self.v[0] + RAIL, self.v[1] - RAIL)
        self.p0, self.near, self.sig = 0.0, 0, -1       # PCB back offset, near end (0: ub0), screw corner side
        self.seat_t = SEAT_T
        self.tie = self.connector                        # cable tie instead of the corner screw

    def y(self, w):
        return self.yb + self.n * w

    def box(self, u0, u1, v0, v1, w0, w1):
        lo, hi = np.zeros(3), np.zeros(3)
        lo[self.ua], hi[self.ua] = min(u0, u1), max(u0, u1)
        lo[self.va], hi[self.va] = min(v0, v1), max(v0, v1)
        y0, y1 = self.y(w0), self.y(w1)
        lo[1], hi[1] = min(y0, y1), max(y0, y1)
        return lo, hi

    def pt(self, u, v, w):
        p = np.zeros(3)
        p[self.ua], p[self.va], p[1] = u, v, self.y(w)
        return p

    @property
    def far(self):
        return self.ub[1] if self.near == 0 else self.ub[0]

    @property
    def shift(self):
        """Offset along u of the board while it goes in (away from the far-end grooves)."""
        return -SLIDE if self.near == 0 else SLIDE

    def board_box(self, shift=0.0):
        return self.box(self.ub[0] + shift, self.ub[1] + shift, self.vb[0], self.vb[1], self.p0, self.p0 + self.t)

    def hole(self):
        """(u, v) of the retention screw: the near-end corner hole on side sig (3 mm in on custom boards, whose corners
        are kept free for a mounting screw; 2.5 mm assumed on the bought modules)."""
        inset = 3.0 if self.kind == "designed" else 2.5
        u = self.ub[0] + inset if self.near == 0 else self.ub[1] - inset
        v = self.vb[0] + inset if self.sig < 0 else self.vb[1] - inset
        return u, v

    def protected(self, cv, m):
        """Seats, side walls, far-end lips and stops on both long edges; the retention boss."""
        top = self.p0 + self.tg + GAP + LIP_T
        for sgn in (-1, 1):
            ve = self.vb[0] if sgn < 0 else self.vb[1]
            vin, vout = ve - sgn * EDGE_IN, ve + sgn * RAIL
            cv.box(m, *self.box(self.u[0], self.u[1], vin, vout, self.p0 - self.seat_t, self.p0 - CONTACT))  # seat
            cv.box(m, *self.box(self.u[0], self.u[1], ve + sgn * GAP, vout, self.p0 - self.seat_t, top))      # side wall
            f = self.far
            fo = 1.0 if f == self.ub[1] else -1.0                                                       # outward at the far end
            cv.box(m, *self.box(f - fo * LIP_U, f + fo * BAND, vin, vout, self.p0 + self.tg + GAP, top))    # lip
            cv.box(m, *self.box(f + fo * GAP, f + fo * BAND, vin, vout, self.p0 - self.seat_t, top))          # end stop
        if not self.tie:
            self.boss(cv, m)

    def boss(self, cv, m):
        u, v = self.hole()
        cv.cyl(m, 1, self.pt(u, v, 0), BOSS_R, self.y(self.p0 - BOSS_D), self.y(self.p0 - CONTACT))

    def holes(self, cv, m):
        if self.tie:                    # Run the tie through the side walls too, or the slots end blind at the seat.
            um = self.ub[0] + 1.75 if self.near == 0 else self.ub[1] - 1.75  # keep the full slot beside the board
            for sgn in (-1, 1):
                ve = self.vb[0] if sgn < 0 else self.vb[1]
                cv.box(m, *self.box(um - 1.5, um + 1.5, ve + sgn * 0.4, ve + sgn * 1.6,
                                     self.p0 - self.seat_t - 3, self.p0 + self.tg + GAP + LIP_T + H))
            return
        u, v = self.hole()
        c = self.pt(u, v, 0)
        cv.cyl(m, 1, c, INSERT["M2"]["hole_r"], self.y(self.p0 - INSERT["M2"]["L"] - CONTACT), self.y(self.p0 + 0.01))

    def fill(self, cv, m):
        """Plate behind the PCB over the board and its rails, with a window (wire room, mass) inside a 5 mm frame."""
        w0, w1 = self.p0 - SLAB_GAP - SLAB_T, self.p0 - SLAB_GAP
        cv.box(m, *self.box(self.u[0] - 1.2, self.u[1] + 1.2, self.v[0] - 1.2, self.v[1] + 1.2, w0, w1))   # reaches the neighbours
        if self.ub[1] - self.ub[0] > 16 and self.vb[1] - self.vb[0] > 14:
            cv.box(m, *self.box(self.ub[0] + WINDOW, self.ub[1] - WINDOW, self.vb[0] + WINDOW, self.vb[1] - WINDOW,
                                w0 - 0.1, w1 + 0.1), val=False)

    def keepout(self, cv, m, pad=0.3, own=False):
        """The board in place and while it goes in, with its straight path out to the open side. For the item's own
        carrier (own) only the components above the groove edge strips: the lips and walls are designed round it."""
        for s in (0.0, self.shift):
            u0, u1 = self.ub[0] + s - pad, self.ub[1] + s + pad
            v0, v1 = (self.vb[0] + EDGE_IN + GAP, self.vb[1] - EDGE_IN - GAP) if own else (self.vb[0] - pad, self.vb[1] + pad)
            w0 = self.p0 + self.tg + GAP if own else self.p0 - pad
            if own and s != 0.0:
                v0, v1, w0 = self.vb[0] - pad, self.vb[1] + pad, self.p0 + 0.01
                u0, u1 = (self.ub[0] + s - pad, self.ub[1] + s - LIP_U - pad) if self.near == 0 else \
                    (self.ub[0] + s + LIP_U + pad, self.ub[1] + s + pad)
            cv.box(m, *self.box(u0, u1, v0, v1, w0, 200.0))

    def envelope(self, cv, m, pad=0.3):
        lo, hi = self.B[0] - pad, self.B[1] + pad
        cv.box(m, lo, hi)

    # hardware -------------------------------------------------------------------------------------------------
    def screw(self):
        if self.tie or self.cell:
            return None
        u, v = self.hole()
        L = 6
        head = self.pt(u, v, self.p0 + self.tg + SPACER)
        return dict(thread="M2", length=L, seat=head, axis=np.array([0, -self.n, 0]),
                    insert=(self.pt(u, v, self.p0 - INSERT["M2"]["L"] - CONTACT), self.pt(u, v, self.p0 - CONTACT)),
                    spacer=(self.pt(u, v, self.p0 + self.tg), head),
                    clamps=f"{self.name} (its corner hole, a 2 mm M2 tube under the head) to the carrier")

    def board_parts(self):
        """The board as boxes: PCB (or connector body) over the footprint, components 1.2 mm in from the long edges and
        clear of the screw corner (2 x the hole's inset square: the custom boards' 6 x 6 mm corner keep-out)."""
        out = [self.box(self.ub[0], self.ub[1], self.vb[0], self.vb[1], self.p0, self.p0 + self.tg)]
        if self.connector or self.t <= self.tg + 0.05:
            return out
        v0, v1 = self.vb[0] + EDGE_IN + GAP, self.vb[1] - EDGE_IN - GAP
        w0, w1 = self.p0 + self.tg, self.p0 + self.t
        if self.tie:
            return out + [self.box(self.ub[0], self.ub[1], v0, v1, w0, w1)]
        u, v = self.hole()
        k = 2 * abs(u - (self.ub[0] if self.near == 0 else self.ub[1]))
        uc0, uc1 = (self.ub[0], self.ub[0] + k) if self.near == 0 else (self.ub[1] - k, self.ub[1])
        um0, um1 = (uc1, self.ub[1]) if self.near == 0 else (self.ub[0], uc0)
        out.append(self.box(um0, um1, v0, v1, w0, w1))
        vc0, vc1 = (self.vb[0] + k, v1) if self.sig < 0 else (v0, self.vb[1] - k)
        out.append(self.box(uc0, uc1, vc0, vc1, w0, w1))
        return out

    def board_mesh(self):
        """The PCB (or a connector's body) over the whole footprint, the components above it 1.2 mm in from the long
        edges, where the grooves' lips and walls are (custom boards keep 1.5 mm free at the edge, rs05-boards.json;
        an assumption for the bought modules)."""
        def bx(lo, hi):
            m = trimesh.creation.box(extents=hi - lo)
            m.apply_translation((lo + hi) / 2)
            return m
        boxes = [bx(lo, hi) for lo, hi in self.board_parts()]
        return trimesh.boolean.union(boxes, engine="manifold") if len(boxes) > 1 else boxes[0]


def score(it, others, behind, g_move, cands):
    """Per candidate (PCB offset, near end, screw corner): voxels (0.25 mm) of the card guide with the board, and of the
    retention boss, that fall in the clearance, in another board's way in or in a board behind (boxes, + 0.3 mm)."""
    cv = Canvas(it.B[0] - 7, it.B[1] + 7)
    g = cv.sample(g_move)
    other = cv.new()
    for o in others:
        if not o.cell:
            o.keepout(cv, other)
    for o in behind:
        for lo, hi in o.board_parts():
            cv.box(other, lo - 0.3, hi + 0.3)
    bad = (g < 0) | other | near_field(cv, fixed_names(), iters=1)
    out = {}
    tie = it.tie
    for c in cands:
        it.p0, it.near, it.sig = c
        it.tie = True
        m = cv.new()
        it.protected(cv, m)
        cv.box(m, *it.board_box())
        b = cv.new()
        it.boss(cv, b)
        out[c] = (int((m & bad).sum()), int((b & bad).sum()))
    it.tie = tie
    return out


# ============================================================================================ hardware meshes
def cyl(p0, p1, r, sections=24):
    return trimesh.creation.cylinder(radius=r, segment=[np.asarray(p0, float), np.asarray(p1, float)], sections=sections)


def screw_mesh(s):
    hr, hk = HEAD[s["thread"]]
    a = s["axis"] / np.linalg.norm(s["axis"])        # from the head into the thread
    head = cyl(s["seat"] - hk * a, s["seat"], hr)
    d = {"M2": 1.0, "M2.5": 1.25}[s["thread"]]
    shank = cyl(s["seat"], s["seat"] + s["length"] * a, d)
    return trimesh.boolean.union([head, shank], engine="manifold")


def tube_mesh(p0, p1, ro, ri):
    return trimesh.creation.annulus(r_min=ri, r_max=ro, segment=[np.asarray(p0, float), np.asarray(p1, float)], sections=24)


# ============================================================================================ build
def build(args):
    t0 = time.time()
    rec = json.loads(FIT_RECORD.read_text())
    sc = rec["scenarios"][SCENARIO]
    if sc.get("boards_sizes_sha256") != FIT.designed_items()[1]:
        raise ValueError("Board sizes differ from carriers_final. Rebuild the torso fit before the carriers.")
    boards = json.loads(BOARDS_RECORD.read_text())
    kinds = {b["name"]: "designed" for b in boards["boards"]}
    R = room()
    print(f"room grids {time.time() - t0:.0f} s", flush=True)
    placements = [r for r in sc["placements"] if r["placed"]]
    sides = {"front": [], "rear": []}
    for r in placements:
        side = "front" if r["insert_along"].startswith("-y") else "rear"
        sides[side].append(Item(r, side, kinds))
    parts_dir = OUT / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    for f in parts_dir.glob("*"):
        f.unlink()
    rows, report = [], dict(scenario=SCENARIO, fit_record_sha256=hashlib.sha256(FIT_RECORD.read_bytes()).hexdigest(),
                            base_manifest=BASE, base_manifest_sha256=hashlib.sha256((ROOT / BASE).read_bytes()).hexdigest(),
                            voxel_mm=H, parts={}, items={}, screws=[], findings=[])
    for side in ("front", "rear"):
        rows += build_side(side, sides[side], R, parts_dir, report)
        print(f"{side} done {time.time() - t0:.0f} s", flush=True)
    write_overlay(rows, report)
    report["assembly"] = assembly(sides, report)
    report["seconds"] = round(time.time() - t0, 1)
    (OUT / "report.json").write_text(json.dumps(report, indent=1, default=float))
    print(f"wrote {OVERLAY.relative_to(ROOT)} and {(OUT / 'report.json').relative_to(ROOT)} ({time.time() - t0:.0f} s)")


def outer_items(items):
    """Items whose board stands in front of (toward the open side) an item placed before it, overlapping in x-z: they
    cannot be on the carrier that is screwed on before the boards (their rails would block the earlier board's way in)."""
    out = set()
    for a in items:
        for b in items:
            if a is b or a.cell or b.cell:
                continue
            la, ha = a.B[0], a.B[1]
            lb, hb = b.B[0], b.B[1]
            overlap = all(min(ha[k], hb[k]) - max(la[k], lb[k]) > 0 for k in (0, 2))
            in_front = (la[1] >= hb[1] - 1e-6) if a.n > 0 else (ha[1] <= lb[1] + 1e-6)
            if overlap and in_front:
                out.add(a.name)
    return out


def build_side(side, items, R, parts_dir, report):
    g_coarse, g_move = clearance_field(R, side)
    tag = f"power_carrier_{side}"
    outer = outer_items(items)

    # choose per board: PCB flush with the envelope's back face or 1.2 mm in (seat inside), near end and screw corner
    for it in items:
        if it.cell:
            continue
        group = [o for o in items if o is not it and ((o.name in outer) == (it.name in outer))]
        behind = [o for o in items if o.name not in outer and not o.cell] if it.name in outer else []
        if it.name in outer:
            it.seat_t = BRACKET_SEAT_T
        cands = [(0.0, near, sig) for near in (0, 1) for sig in (-1, 1)]
        sc_ = score(it, group, behind, g_move, cands)
        best = min(cands, key=lambda c: (sc_[c][0] + sc_[c][1], sc_[c][1]))
        if not it.connector and sc_[best][1] > 0:       # no corner has room for the boss: a cable tie instead
            it.tie = True
            best = min(cands, key=lambda c: sc_[c][0])
        it.p0, it.near, it.sig = best
        scores = {c: sum(v) if not it.tie else v[0] for c, v in sc_.items()}
        report["items"][it.name] = dict(side=side, carrier=f"{tag}_bracket" if it.name in outer else tag,
                                        pcb_back_offset_mm=it.p0, near_end="low" if it.near == 0 else "high",
                                        length_axis="xyz"[it.ua], rails_on="xyz"[it.va] + " edges",
                                        screw_corner=None if it.tie else [round(float(x), 2) for x in it.hole()],
                                        protected_points_in_clearance_or_other_boards=scores[best],
                                        boss_points_in_conflict=sc_[best][1], seat_mm=it.seat_t,
                                        kind=it.kind, retention="cable tie through the seats" if it.tie else
                                        "M2x6 with a 2 mm M2 tube under the head into an M2x3 insert")
    lo = np.min([it.B[0] for it in items], axis=0) - [4, 4, 6]
    hi = np.max([it.B[1] for it in items], axis=0) + [4, 4, 6]
    if side == "front":
        lo[1], hi[1] = min(lo[1], -44.0), max(hi[1], -2.0)
    else:
        lo[1], hi[1] = min(lo[1], 33.0), max(hi[1], 58.0)
    cv = Canvas(lo, hi)
    g = cv.sample(g_coarse)
    print(f"  {side} canvas {cv.n} ({np.prod(cv.n) / 1e6:.1f} M voxels)", flush=True)
    main_items = [it for it in items if it.name not in outer]
    bracket_items = [it for it in items if it.name in outer]
    cell = next((it for it in items if it.cell), None)

    prot, fill, holes, keep_all, keep_fill = cv.new(), cv.new(), cv.new(), cv.new(), cv.new()
    for it in main_items:
        if it.cell:
            continue
        it.protected(cv, prot)
        it.fill(cv, fill)
        it.holes(cv, holes)
        it.keepout(cv, keep_fill, own=True)
    for o in items:
        if o.cell:
            continue
        if o in bracket_items:
            o.envelope(cv, keep_all, pad=0.3)
    # boards of this side: the protected features of one board stay clear of every other board and its way in
    keep_board = {it.name: cv.new() for it in items if not it.cell}
    for it in items:
        if not it.cell:
            it.keepout(cv, keep_board[it.name])
    screws, tubes, inserts, spacers = [], [], [], []

    if side == "front":
        cell_features(cv, cell, prot, holes, keep_all)
        front_structure(cv, prot, fill, holes, screws, tubes, inserts)
    else:
        rear_structure(cv, prot, fill, holes, screws, tubes, inserts, bracket_items)
    for it in main_items:
        s = it.screw()
        if s:
            screws.append(dict(s, name=f"{tag}_board_{it.name}_M2x6", part=tag))
            inserts.append((s["insert"], "M2", tag))
            spacers.append((*s["spacer"], "M2", tag))

    # carrier: protected features (cut only by other boards' ways in, by the holes and by the cell), fill trimmed to the
    # room and clear of every board
    other_boards = cv.new()
    for it in main_items:
        if it.cell:
            continue
        mine = cv.new()
        it.protected(cv, mine)
        others = cv.new()
        for o in items:
            if o is not it and not o.cell:
                others |= keep_board[o.name]
        hit = mine & others
        if hit.any():
            report["findings"].append(dict(part=tag, item=it.name, what="card guide inside another board's way in (cut)",
                                           mm3=round(cv.vol(hit), 1)))
        other_boards |= others & mine
    all_boards = cv.new()
    for it in items:
        if not it.cell:
            all_boards |= keep_board[it.name]
    near = near_field(cv, fixed_names())
    report["parts"].setdefault(tag, {})["near_field_voxels"] = int(near.sum())
    fill_ok = fill & (g >= 0) & ~near & ~keep_fill & ~all_boards
    fill_ok = ndimage.binary_opening(fill_ok, iterations=2)          # trimming slivers thinner than about 1 mm
    solid = (prot & ~other_boards) | fill_ok
    solid &= ~keep_all & ~holes
    in_clear = prot & (g < 0) & ~holes
    report["parts"].setdefault(tag, {})["protected_in_clearance_mm3"] = round(cv.vol(in_clear), 1)
    DROPPED.clear()
    solid, dropped = largest(solid, cv)
    report["parts"][tag]["fragments_dropped_mm3"] = dropped
    report["parts"][tag]["fragments_dropped"] = list(DROPPED)
    rows = [emit(cv, solid, tag, parts_dir, report, doc=f"RS05 torso {side} power carrier (card guides, chassis pads)")]

    # brackets for the boards in front of earlier ones, and the cell strap (front)
    if bracket_items:
        b_prot, b_fill, b_holes = cv.new(), cv.new(), cv.new()
        for it in bracket_items:
            it.protected(cv, b_prot)
            it.fill(cv, b_fill)
            it.holes(cv, b_holes)
        if side == "front":
            front_bracket(cv, b_prot, b_fill, b_holes, screws, tubes, inserts, bracket_items)
        else:
            rear_bracket(cv, b_prot, b_fill, b_holes, screws, tubes, inserts, bracket_items)
        btag = f"{tag}_bracket"
        for it in bracket_items:
            s = it.screw()
            if s:
                screws.append(dict(s, name=f"{btag}_board_{it.name}_M2x6", part=btag))
                inserts.append((s["insert"], "M2", btag))
                spacers.append((*s["spacer"], "M2", btag))
        own = cv.new()
        for it in bracket_items:
            it.keepout(cv, own, own=True)
        carrier_clear = ndimage.binary_dilation(solid, iterations=1)
        inner = cv.new()                    # the boards behind the bracket, in place (they are in before it)
        for it in items:
            if it not in bracket_items and not it.cell:
                for lo_, hi_ in it.board_parts():
                    cv.box(inner, lo_ - 0.3, hi_ + 0.3)
        b_fill_ok = ndimage.binary_opening(b_fill & (g >= 0) & ~near & ~own & ~inner, iterations=2)
        b_solid = (b_prot | b_fill_ok) & ~b_holes & ~carrier_clear
        bb = cv.new()
        for it in bracket_items:
            bb |= keep_board[it.name]
        report["parts"].setdefault(btag, {})["protected_in_clearance_mm3"] = round(cv.vol(b_prot & (g < 0) & ~b_holes), 1)
        report["parts"][btag]["overlap_with_carrier_before_trim_mm3"] = round(cv.vol(b_prot & solid), 1)
        b_solid, dropped = largest(b_solid)
        report["parts"][btag]["fragments_dropped_mm3"] = dropped
        rows.append(emit(cv, b_solid, btag, parts_dir, report, doc=f"RS05 torso {side} bracket for "
                         + ", ".join(it.name for it in bracket_items) + " (on the carrier after the boards behind them)"))
    if side == "front" and cell is not None:
        s_prot, s_holes = cv.new(), cv.new()
        strap(cv, s_prot, s_holes, screws, tubes, inserts)
        s_solid, dropped = largest(s_prot & ~s_holes)
        stag = f"{tag}_cell_strap"
        rows.append(emit(cv, s_solid, stag, parts_dir, report, doc="RS05 torso tenth-cell strap (printed bar, 4 x M2 into the saddle walls)"))

    rows += hardware_rows(side, tag, screws, tubes, inserts, spacers, items, parts_dir, report)
    return rows


DROPPED = []


def largest(m, cv=None):
    """The largest connected piece; the others are dropped (their volume, and where the larger ones were, in DROPPED)."""
    lab, n = ndimage.label(m)
    if n <= 1:
        return m, 0.0
    sizes = np.bincount(lab.ravel())[1:]
    k = int(np.argmax(sizes)) + 1
    dropped = float(sizes.sum() - sizes[k - 1]) * H ** 3
    if cv is not None:
        for j in np.argsort(sizes)[::-1][1:4]:
            if sizes[j] * H ** 3 < 2.0:
                break
            idx = np.argwhere(lab == j + 1)
            DROPPED.append(dict(mm3=round(float(sizes[j]) * H ** 3, 1),
                                bounds_mm=[[round(float(v), 1) for v in cv.lo + H * idx.min(0)],
                                           [round(float(v), 1) for v in cv.lo + H * idx.max(0)]]))
    return lab == k, round(dropped, 1)


# ---------------------------------------------------------------------------------------------------- front
FRONT_POSTS = ((15.2, 22.6), (-22.6, -15.2))
LEFT_COLUMN = (-14.7, -SADDLE_IN)          # saddle's left wall, thickened: CAN bracket and strap inserts
RIGHT_COLUMN = (SADDLE_IN, 15.0)           # right wall, thickened: strap inserts (merges into the brake board's rail)
STRAP_Z = (282.0, 322.0)
STRAP_X = 13.1
CAN_TAB_Z = (300.0, 346.0)


def cell_features(cv, cell, prot, holes, keep_all):
    """Saddle for the tenth cell (axis z): back half ring, side walls to the front, end plates; the cell's own room and its
    way in along +y are kept clear."""
    B = np.asarray(cell.r["bounds_mm"], float)
    c = (B[0] + B[1]) / 2
    zb, zt = B[0][2], B[1][2]
    zc0, zc1 = zb + SADDLE_W, zt - SADDLE_W
    ring = cv.new()
    cv.cyl(ring, 2, c, SADDLE_IN + SADDLE_W, zb, zt)
    cv.cyl(ring, 2, c, SADDLE_IN, zc0 - 0.2, zc1 + 0.2, val=False)
    ring[:, cv.sl([-1e3, -1e3, -1e3], [1e3, c[1], 1e3])[1], :] = False        # back half only (y > centre)
    prot |= ring
    for z0, z1 in ((zb, zc0 - 0.2), (zc1 + 0.2, zt)):                 # end plates: front half box, back half disc
        cv.box(prot, [-SADDLE_IN - SADDLE_W, B[0][1], z0], [SADDLE_IN + SADDLE_W, c[1], z1])
        cv.cyl(prot, 2, c, SADDLE_IN + SADDLE_W, z0, z1)
    cv.box(prot, [LEFT_COLUMN[0], B[0][1], zb], [LEFT_COLUMN[1], c[1], 352.0])
    cv.box(prot, [RIGHT_COLUMN[0], B[0][1], zb], [RIGHT_COLUMN[1], c[1], zt])
    # the cell and its way in (along +y from the front)
    cv.cyl(keep_all, 2, c, SADDLE_IN, zc0 - 0.2, zc1 + 0.2)
    cv.box(keep_all, [-SADDLE_IN, -200, zc0 - 0.2], [SADDLE_IN, c[1], zc1 + 0.2])
    # strap and CAN-bracket inserts in the walls' front faces
    yf = B[0][1]
    for x in (-STRAP_X, STRAP_X):
        for z in STRAP_Z:
            insert_hole(cv, holes, (x, yf, z), +1)
    for z in CAN_TAB_Z:
        insert_hole(cv, holes, (-STRAP_X, yf, z), +1)


_CHASSIS = []


def chassis_meshes():
    """The kept torso parts a pad can bear on or run into: chassis, its sleeves (front-rib sleeves taken out), fins,
    cells and insulators, the kept threaded sleeves (exact meshes, for the pads' contact faces)."""
    if not _CHASSIS:
        from bodylib import load_mesh
        man = json.loads((ROOT / BASE).read_text())
        for p in man["parts"]:
            n = p["name"]
            if p["owning_link"] == "torso" and (n.startswith(("combined__stage1_center_torso_spine_chassis", "Honeycomb_"))
                                                or n in REAR_SLEEVES_KEPT):
                m = load_mesh(p["mesh"])
                if p.get("placement_offset_mm"):
                    m.apply_translation(p["placement_offset_mm"])
                _CHASSIS.append(m)
    return _CHASSIS


_SURFACE = {}


def fixed_names():
    xm = [p["name"] for p in json.loads((ROOT / BASE).read_text())["parts"]
          if p["owning_link"] == "torso" and p["name"].startswith(FIT.XM335_PARTS)]
    return json.loads(FIT_RECORD.read_text())["scenarios"][SCENARIO]["fixed_parts"] + xm + list(REAR_SLEEVES_KEPT)


def surface_points(n):
    """Dense surface samples (about one per 0.03 mm2) of a kept torso part's exact mesh, cached."""
    if n not in _SURFACE:
        from bodylib import load_mesh
        if not _SURFACE:
            _SURFACE["_man"] = {p["name"]: p for p in json.loads((ROOT / BASE).read_text())["parts"]}
        p = _SURFACE["_man"].get(n)
        if not p or not p.get("mesh"):
            _SURFACE[n] = None
            return None
        m = load_mesh(p["mesh"])
        if p.get("placement_offset_mm"):
            m.apply_translation(p["placement_offset_mm"])
        k = int(min(3_000_000, max(2000, m.area / 0.03)))
        _SURFACE[n] = np.vstack([trimesh.sample.sample_surface(m, k, seed=2)[0], m.vertices])
    return _SURFACE[n]


def near_field(cv, names, iters=2):
    """Voxels within iters x 0.25 mm of the fixed torso parts' exact surfaces: the fill keeps 0.5 mm off them, the card
    guides are scored 0.25 mm off them, where the 1 mm fit grid is too coarse."""
    out = cv.new()
    hi = cv.lo + H * (cv.n - 1)
    for n in names:
        pts = surface_points(n)
        if pts is None:
            continue
        sel = np.all((pts >= cv.lo - 1) & (pts <= hi + 1), axis=1)
        if not sel.any():
            continue
        i = np.floor((pts[sel] - cv.lo) / H + 0.5).astype(int)
        ok = np.all((i >= 0) & (i < cv.n), axis=1)
        out[i[ok, 0], i[ok, 1], i[ok, 2]] = True
    return ndimage.binary_dilation(out, iterations=iters) if iters else out


def pad(cv, m, xz, r, y_out, y_face, d):
    """A pad of radius r from its outer face y_out to the chassis, column by column: each column ends CONTACT short of
    the first chassis surface its ray meets toward d (+1: +y), or at the nominal face y_face where the ray meets none
    within 3 mm (the bore)."""
    x, z = xz
    xs = cv.ax[0][(cv.ax[0] >= x - r) & (cv.ax[0] <= x + r)]
    zs = cv.ax[2][(cv.ax[2] >= z - r) & (cv.ax[2] <= z + r)]
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    keep = (X - x) ** 2 + (Z - z) ** 2 <= r * r
    o = np.column_stack([X[keep], np.full(keep.sum(), y_out), Z[keep]])
    first = np.full(len(o), np.inf)
    for dx, dz in ((0, 0), (-H / 2, -H / 2), (-H / 2, H / 2), (H / 2, -H / 2), (H / 2, H / 2)):
        oo = o + [dx, 0, dz]
        dirs = np.tile([0.0, float(d), 0.0], (len(oo), 1))
        for mesh in chassis_meshes():
            b = mesh.bounds
            if b[1][0] < x - r - 1 or b[0][0] > x + r + 1 or b[1][2] < z - r - 1 or b[0][2] > z + r + 1:
                continue
            loc, ri, _ = mesh.ray.intersects_location(oo, dirs, multiple_hits=False)
            if len(ri):
                t = (loc[:, 1] - y_out) * d
                np.minimum.at(first, ri, t)
    nominal = (y_face - y_out) * d
    t_end = np.where(first <= nominal + 3.0, first, nominal) - CONTACT
    for (px, _, pz), te in zip(o, t_end):
        if te <= 0:
            continue
        cv.box(m, [px - H / 2, min(y_out, y_out + d * te), pz - H / 2], [px + H / 2, max(y_out, y_out + d * te), pz + H / 2])


def insert_hole(cv, holes, p, d):
    """M2 x 3 heat-set insert bore from the face point p along d (+1: +y), and the screw's run-out beyond it."""
    x, y, z = p
    cv.cyl(holes, 1, (x, 0, z), INSERT["M2"]["hole_r"], y, y + d * INSERT["M2"]["L"])
    cv.cyl(holes, 1, (x, 0, z), 1.1, y, y + d * (INSERT["M2"]["L"] + 2.0))


def front_structure(cv, prot, fill, holes, screws, tubes, inserts):
    yf = FRONT_FACE_Y
    for (x0, x1) in FRONT_POSTS:
        cv.box(fill, [x0, -13.6, 272.0], [x1, yf, 334.0])
        cv.box(fill, [x0, -20.0, 334.0], [x1, yf, 368.0])
    cv.box(fill, [-62.0, -13.6, 314.5], [62.0, -10.0, 333.5])         # beam behind the boards, above the hip-yaw cases
    cv.box(fill, [-22.6, -13.6, 338.4], [22.6, -9.0, 352.0])          # bridge over the saddle, in front of the tray
    for i, (x, z) in enumerate(FRONT_SITES):
        pad(cv, prot, (x, z), 3.4, yf - FRONT_PAD_T, yf, +1)
        cv.cyl(holes, 1, (x, 0, z), TUBE["M2"][0] + 0.1, yf - FRONT_PAD_T, yf + 1.0)
        cv.cyl(holes, 1, (x, 0, z), HEAD["M2"][0] + 0.4, yf - FRONT_PAD_T, -200.0)     # head and driver
        seat = np.array([x, yf - FRONT_PAD_T, z])
        screws.append(dict(name=f"power_carrier_front_chassis_{i}_M2x6", thread="M2", length=6, seat=seat,
                           axis=np.array([0, 1.0, 0]), part="power_carrier_front",
                           clamps="front carrier pad to the chassis rib (M2 x 3 insert in the rib's stage-3 bore)"))
        tubes.append(((x, yf - FRONT_PAD_T, z), (x, yf, z), "M2", "power_carrier_front"))
        inserts.append((((x, yf, z), (x, yf + FRONT_RIB_T, z)), "M2", "chassis"))


def front_bracket(cv, prot, fill, holes, screws, tubes, inserts, items):
    can = items[0]
    yseat = can.y(can.p0 - can.seat_t)
    ytop = can.y(can.p0 + can.tg + GAP + LIP_T)
    ylo, yhi = min(yseat, ytop), max(yseat, ytop)
    x0, x1 = can.B[0][0], can.B[1][0]
    cv.box(fill, [x0, ylo, can.B[1][2]], [x1, yhi, can.B[1][2] + 3.0])          # top bridge
    cv.box(fill, [x0, ylo, can.B[0][2] - 3.0], [x1, yhi, can.B[0][2]])          # bottom bridge
    yf = -37.85                                                                   # saddle walls' front face (fit bounds)
    for i, z in enumerate(CAN_TAB_Z):
        cv.box(prot, [can.B[1][0] - 1.0, yf - 2.0, z - 2.5], [LEFT_COLUMN[1] - 0.1, yf, z + 2.5])
        cv.box(prot, [can.B[1][0] - 1.0, ylo, z - 2.5], [can.B[1][0], yf, z + 2.5])
        cv.cyl(holes, 1, (-STRAP_X, 0, z), TUBE["M2"][0] + 0.1, yf - 2.0, yf + 0.01)
        cv.cyl(holes, 1, (-STRAP_X, 0, z), HEAD["M2"][0] + 0.4, yf - 2.0, -200)
        seat = np.array([-STRAP_X, yf - 2.0, z])
        screws.append(dict(name=f"power_carrier_front_bracket_tab_{i}_M2x6", thread="M2", length=6, seat=seat,
                           axis=np.array([0, 1.0, 0]), part="power_carrier_front_bracket",
                           clamps="CAN bracket tab to the saddle's left wall (M2 x 3 insert)"))
        tubes.append(((-STRAP_X, yf - 2.0, z), (-STRAP_X, yf, z), "M2", "power_carrier_front_bracket"))
        inserts.append((((-STRAP_X, yf, z), (-STRAP_X, yf + 3.0, z)), "M2", "power_carrier_front"))


def strap(cv, prot, holes, screws, tubes, inserts):
    yf = -37.85
    for z in STRAP_Z:
        cv.box(prot, [-STRAP_X - 1.6, yf - 2.0, z - 4.0], [STRAP_X + 1.6, yf, z + 4.0])
    cv.box(prot, [-3.0, yf - 2.0, STRAP_Z[0]], [3.0, yf, STRAP_Z[1]])
    for x in (-STRAP_X, STRAP_X):
        for i, z in enumerate(STRAP_Z):
            cv.cyl(holes, 1, (x, 0, z), TUBE["M2"][0] + 0.1, yf - 2.0, yf + 0.01)
            seat = np.array([x, yf - 2.0, z])
            screws.append(dict(name=f"power_carrier_front_cell_strap_{'L' if x < 0 else 'R'}{i}_M2x6", thread="M2",
                               length=6, seat=seat, axis=np.array([0, 1.0, 0]), part="power_carrier_front_cell_strap",
                               clamps="cell strap to the saddle wall (M2 x 3 insert)"))
            tubes.append(((x, yf - 2.0, z), (x, yf, z), "M2", "power_carrier_front_cell_strap"))
            inserts.append((((x, yf, z), (x, yf + 3.0, z)), "M2", "power_carrier_front"))


# ---------------------------------------------------------------------------------------------------- rear
REAR_POSTS = ((-36.6, -30.6), (8.2, 14.2))
POST_B = dict(box=((-44.0, 35.9, 303.5), (-38.2, None, 317.5)), screw=(-41.1, 310.5))     # bracket's left tab (XT30)
POST_D = dict(box=((-4.6, 37.0, 341.2), (0.6, None, 347.4)), screw=(-2.0, 344.4))         # bracket's top tab (ADC)


def rear_structure(cv, prot, fill, holes, screws, tubes, inserts, bracket_items):
    yf = REAR_FACE_Y
    for (x0, x1) in REAR_POSTS:
        cv.box(fill, [x0, 35.9, 290.0], [x1, 38.9, 342.2])
    cv.box(fill, [-50.0, 36.4, 335.0], [48.0, 40.0, 342.2])           # beam over the fins' tops, under the regulators
    for i, (x, z) in enumerate(REAR_SITES):
        pad(cv, prot, (x, z), 3.6, yf + REAR_PAD_T, yf, -1)
        cv.cyl(holes, 1, (x, 0, z), TUBE["M3"][0] + 0.1, yf - 1.0, yf + REAR_PAD_T)
        cv.cyl(holes, 1, (x, 0, z), HEAD["M2.5"][0] + 0.4, yf + REAR_PAD_T, 200.0)
        seat = np.array([x, yf + REAR_PAD_T, z])
        screws.append(dict(name=f"power_carrier_rear_chassis_{i}_M2p5x10", thread="M2.5", length=10, seat=seat,
                           axis=np.array([0, -1.0, 0]), part="power_carrier_rear",
                           clamps=f"rear carrier pad to the chassis ({REAR_SLEEVES_KEPT[i]})"))
        tubes.append(((x, yf, z), (x, yf + REAR_PAD_T, z), "M3", "power_carrier_rear"))
    # posts for the bracket's two tabs: their top faces meet the tabs at the bracket boards' seat level
    tab_y = bracket_tab_y(bracket_items)
    for post, key in ((POST_B, "XT30"), (POST_D, "ADC")):
        (x0, y0, z0), (x1, _, z1) = post["box"]
        top = tab_y[key]
        cv.box(fill, [x0, y0, z0], [x1, top, z1])
        x, z = post["screw"]
        cv.cyl(prot, 1, (x, 0, z), BOSS_R, top - 4.6, top)
        insert_hole(cv, holes, (x, top, z), -1)


def bracket_tab_y(items):
    out = {}
    for it in items:
        key = "XT30" if it.name.startswith("XT30") else "ADC"
        out[key] = it.y(it.p0 - it.seat_t)          # the bracket's back face at that board (rear: smallest y)
    return out


def rear_bracket(cv, prot, fill, holes, screws, tubes, inserts, items):
    by = {("XT30" if it.name.startswith("XT30") else "ADC"): it for it in items}
    xt, adc = by["XT30"], by["ADC"]
    tab_y = bracket_tab_y(items)
    # bridge between the two holders, in the gap between their envelopes (x -19.6 .. -15.2)
    y0 = min(tab_y.values())
    y1 = max(adc.y(adc.p0 + adc.tg + GAP + LIP_T), xt.y(xt.p0 + xt.tg + GAP + LIP_T))
    cv.box(fill, [xt.B[1][0] - 1.5, y0, xt.B[1][2] - 2.0], [adc.B[0][0] + 1.5, y1, adc.B[0][2] + 2.0])
    for post, key, it in ((POST_B, "XT30", xt), (POST_D, "ADC", adc)):
        (x0, _, z0), (x1, _, z1) = post["box"]
        top = tab_y[key]
        x, z = post["screw"]
        # tab from the holder to the post
        tab = cv.new()
        cv.box(tab, [x0, top, z0], [x1, top + 2.0, z1])
        if key == "XT30":
            cv.box(tab, [x0, top, z0], [it.B[0][0] + 1.5, top + 2.0, z1])
        else:
            cv.box(tab, [x0, top, it.B[1][2] - 2.0], [x1, top + 2.0, z1])
        prot |= tab
        cv.cyl(holes, 1, (x, 0, z), TUBE["M2"][0] + 0.1, top - 0.01, top + 2.0)
        cv.cyl(holes, 1, (x, 0, z), HEAD["M2"][0] + 0.4, top + 2.0, 200.0)
        seat = np.array([x, top + 2.0, z])
        screws.append(dict(name=f"power_carrier_rear_bracket_tab_{key}_M2x6", thread="M2", length=6, seat=seat,
                           axis=np.array([0, -1.0, 0]), part="power_carrier_rear_bracket",
                           clamps=f"rear bracket tab to the carrier's post (M2 x 3 insert)"))
        tubes.append(((x, top, z), (x, top + 2.0, z), "M2", "power_carrier_rear_bracket"))
        inserts.append((((x, top - 3.0, z), (x, top, z)), "M2", "power_carrier_rear"))


# ============================================================================================ rows
def row(name, role, mesh, doc, color, **extra):
    f = OUT / "parts" / f"{name}.stl"
    mesh.export(f)
    lo, hi = mesh.bounds
    r = dict(name=name, owning_link="torso", role=role, mesh=str(f.relative_to(ROOT)), mesh_units="mm",
             bounds_mm=[[round(float(v), 3) for v in lo], [round(float(v), 3) for v in hi]],
             mesh_sha256=hashlib.sha256(f.read_bytes()).hexdigest(), color=list(color), display_group="mechanism",
             display_groups=["mechanism"], parent_assembly="rs05_power_carriers", rs05_new=role.startswith("printed"), notes=doc,
             volume_mm3=round(float(abs(mesh.volume)), 1), power_carriers="robot/body/rs05/rs05_power_carriers.py (T-qkhhnx)")
    r.update(extra)
    return r


def emit(cv, solid, name, parts_dir, report, doc):
    mesh = mesh_of(cv, solid)
    vol = cv.vol(solid)
    ext = mesh.bounds[1] - mesh.bounds[0]
    p = report["parts"].setdefault(name, {})
    p.update(voxel_volume_mm3=round(vol, 1), mesh_volume_mm3=round(float(mesh.volume), 1),
             mass_g=round(float(mesh.volume) * DENSITY / 1000.0, 1), size_mm=[round(float(x), 1) for x in ext],
             watertight=bool(mesh.is_watertight), faces=len(mesh.faces),
             bed_fits_256=bool(all(x <= 256 for x in ext)))
    print(f"  {name}: {p['mass_g']} g, {p['size_mm']} mm, watertight {p['watertight']}", flush=True)
    return row(name, "printed_structural_carrier", mesh, doc, (70, 130, 220, 255),
               material="Bambu PAHT-CF (as today's torso carriers, robot/body/torso/torso_screws.bom.yaml)",
               mass_kg=round(float(mesh.volume) * DENSITY * 1e-6, 4),
               mass_basis=f"closed mesh volume x {DENSITY} g/cm3 (Bambu PAHT-CF)")


def hardware_rows(side, tag, screws, tubes, inserts, spacers, items, parts_dir, report):
    rows = []
    for s in screws:
        m = screw_mesh(s)
        rows.append(row(s["name"], "fastener", m, s["clamps"], (215, 222, 230, 255),
                        hardware_spec=dict(kind="screw", standard="ISO 7380-1", thread=s["thread"], length_mm=s["length"],
                                           head="hex socket button head", set_line=f"{s['thread']} x {s['length']}"),
                        mass_kg=round(float(m.volume) * STEEL * 1e-6, 5)))
        report["screws"].append(dict(name=s["name"], thread=s["thread"], length_mm=s["length"], part=s["part"], clamps=s["clamps"],
                                     head_seat_mm=[round(float(x), 2) for x in s["seat"]]))
    by_part = {}
    for (p0, p1, thread, part) in tubes:
        ro, ri = TUBE[thread]
        by_part.setdefault(part, []).append(tube_mesh(p0, p1, ro, ri))
    for part, ms in by_part.items():
        m = trimesh.util.concatenate(ms)
        lens = sorted({round(float(np.linalg.norm(np.subtract(a[1], a[0]))), 1) for a in tubes if a[3] == part})
        rows.append(row(f"{part}_steel_sleeves", "compression_limit_sleeves", m,
                        f"304 compression tubes of {part} (hardware set {', '.join(sorted({t[2] for t in tubes if t[3] == part}))}; "
                        f"lengths {lens} mm)", (215, 222, 230, 255),
                        mass_kg=round(float(m.volume) * STEEL * 1e-6, 5)))
    by_part = {}
    for (p0, p1, thread, part) in spacers:
        ro, ri = TUBE[thread]
        by_part.setdefault(part, []).append(tube_mesh(p0, p1, ro, ri))
    for part, ms in by_part.items():
        m = trimesh.util.concatenate(ms)
        rows.append(row(f"{part}_board_spacers", "spacer", m, f"2 mm M2 304 tubes (hardware set, the tube as a spacer) under "
                        f"the board screws' heads of {part}", (215, 222, 230, 255), mass_kg=round(float(m.volume) * STEEL * 1e-6, 5),
                        hardware_spec=dict(kind="spacer", thread="M2", outer_dia_mm=3.5, inner_dia_mm=2.1, length_mm=SPACER)))
    by_part = {}
    for (ends, thread, part) in inserts:
        a, b = ends
        by_part.setdefault(part, []).append(tube_mesh(a, b, INSERT[thread]["r"], 0.8))
    for part, ms in by_part.items():
        m = trimesh.util.concatenate(ms)
        name = f"{tag}_chassis_inserts" if part == "chassis" else f"{part}_inserts"
        rows.append(row(name, "threaded_sleeve", m, f"M2 x 3 brass heat-set inserts (hardware set) in {part}",
                        (200, 170, 90, 255), hardware_spec=dict(kind="insert", thread="M2", length_mm=3.0, outer_dia_mm=3.6),
                        mass_kg=round(float(m.volume) * 8.5e-6, 5)))
    for it in items:
        if it.cell:
            B = np.asarray(it.r["bounds_mm"], float)
            c = (B[0] + B[1]) / 2
            m = trimesh.creation.cylinder(radius=FIT.CELL_D / 2, height=FIT.CELL_L, sections=48)
            m.apply_translation(c)
            rows.append(row("Cell_10_P50B", "battery_cell", m, "tenth Molicel P50B cell (21.7 mm with wrap, 71.4 mm with end "
                            "insulators; fit item Cell_10_P50B) in the front carrier's saddle", (56, 136, 98, 255),
                            mass_kg=0.070))
            continue
        role = "source_power_board" if it.kind == "designed" else "purchased_module"
        rows.append(row(it.name, role, it.board_mesh(), f"{it.name}: board {it.r['board_mm']} mm as a box at its seat "
                        f"(fit item, {side} carrier)", (42, 134, 82, 255)))
    return rows


def write_overlay(rows, report):
    man = json.loads((ROOT / BASE).read_text())
    dropped = [p["name"] for p in man["parts"] if p["name"].startswith(DROP) and p["name"] not in REAR_SLEEVES_KEPT]
    keep = [p for p in man["parts"] if p["name"] not in dropped]
    # the chassis's four front-rib clearance sleeves give way to the M2 x 3 inserts
    sl = next(p for p in keep if p["name"] == "combined__stage1_center_torso_spine_chassis_steel_sleeves")
    sys.path.insert(0, str(ROOT / "robot/body/checks"))
    from bodylib import load_mesh
    m = load_mesh(sl["mesh"])
    cut = trimesh.util.concatenate([cyl((x, FRONT_FACE_Y - 0.5, z), (x, FRONT_FACE_Y + FRONT_RIB_T + 0.5, z), 2.0)
                                    for x, z in FRONT_SITES])
    before = float(m.volume)
    m2 = trimesh.boolean.difference([m, cut], engine="manifold")
    f = OUT / "parts" / "combined__stage1_center_torso_spine_chassis_steel_sleeves.stl"
    m2.export(f)
    new_sl = copy.deepcopy(sl)
    new_sl.update(mesh=str(f.relative_to(ROOT)), mesh_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                  volume_mm3=round(float(m2.volume), 2),
                  power_carriers="the four stage-3 front-rib sleeves (x +-17, z 288 / 338) removed for the M2 x 3 inserts")
    new_sl.pop("native_step", None)
    new_sl.pop("native_step_sha256", None)
    keep = [new_sl if p["name"] == sl["name"] else p for p in keep]
    report["chassis_sleeves_removed_mm3"] = round(before - float(m2.volume), 2)
    out = dict(man, parts=keep + rows)
    out["study_id"] = man.get("study_id")
    out["power_carriers"] = dict(builder="robot/body/rs05/rs05_power_carriers.py", task="T-qkhhnx", base=BASE,
                                 base_sha256=report["base_manifest_sha256"], fit_record=str(FIT_RECORD.relative_to(ROOT)),
                                 scenario=SCENARIO, removed=sorted(dropped), added=[r["name"] for r in rows])
    report["removed_parts"] = sorted(dropped)
    report["added_parts"] = [r["name"] for r in rows]
    OVERLAY.write_text(json.dumps(out, indent=1))


def assembly(sides, report):
    """The order the carriers and boards go in (manifest frame directions; front shell off for -y paths, back shell off
    for +y paths), and what has to be connected before a board goes where another part will cover it."""
    def board(it):
        d = "+y" if it.side == "front" else "-y"
        r = report["items"][it.name]
        slide = f"{'+' if it.shift < 0 else '-'}{'xyz'[it.ua]}"
        hold = ("cable tie through the two seat slots at its near edge" if it.tie
                else "M2 x 6 with a 2 mm M2 tube under the head through its near-end corner hole into the M2 x 3 insert")
        return dict(part=it.name, carrier=r["carrier"], direction=d,
                    how=f"lands on its seats {SLIDE} mm short of its stop (moving {d}), slides {SLIDE} mm {slide} into "
                        f"the far-end grooves; {hold}")
    fr = [it for it in sides["front"] if not it.cell]
    rr = sides["rear"]
    outer_f = [it for it in fr if report["items"][it.name]["carrier"].endswith("bracket")]
    outer_r = [it for it in rr if report["items"][it.name]["carrier"].endswith("bracket")]
    covered = lambda outer, inner: sorted({i.name for o in outer for i in inner if i not in outer and
                                           all(min(o.B[1][k], i.B[1][k]) - max(o.B[0][k], i.B[0][k]) > 0 for k in (0, 2))})
    steps = [
        dict(step="chassis prep", what="4 M2 x 3 heat-set inserts into the chassis front rib's stage-3 bores (x +-17, z 288 / "
             "338; their clearance sleeves left out), before the cells go in: the cells sit 0.25 mm behind the rib"),
        dict(step="carrier prep", what="M2 x 3 heat-set inserts into the carriers' bosses, the saddle walls and the rear "
             "posts; the steel tubes into the pads, tabs and strap. Pre-thread the six ties from behind through the "
             "paired slots before mounting the carriers and brackets. Leave them loose until each item is seated."),
        dict(step="cells and pelvis cradle", what="as today (nine cells with fins, chassis, pelvis cradle)"),
        dict(step="rear carrier", part="power_carrier_rear", direction="-y",
             what="onto the chassis back face; 4 M2.5 x 10 driven along -y through the 2 mm M3 tubes into the stage-4 "
                  "threaded sleeves 0, 1, 4, 5 (x -33.6 / 11.2, z 304 / 335)"),
        dict(step="front carrier", part="power_carrier_front", direction="+y",
             what="onto the chassis front rib; 4 M2 x 6 driven along +y through the 4 mm M2 tubes into the rib's inserts"),
        dict(step="tenth cell", part="Cell_10_P50B", direction="+y",
             what="into the saddle; its series leads and balance tap joined to the pack; the strap on, 4 M2 x 6 along +y"),
        *[dict(step="front board", **board(it)) for it in fr if it not in outer_f],
        *[dict(step="front bracket", part="power_carrier_front_bracket", direction="+y",
               before=f"wire {', '.join(covered(outer_f, fr))} completely: the bracket covers their component side",
               what=f"{', '.join(o.name for o in outer_f)} into its rails on the bench (" +
                    "; ".join(board(o)["how"] for o in outer_f) + "), then the bracket onto the saddle's left wall, "
                    "2 M2 x 6 along +y into its inserts") for _ in [0] if outer_f],
        *[dict(step="rear board", **board(it)) for it in rr if it not in outer_r],
        *[dict(step="rear bracket", part="power_carrier_rear_bracket", direction="-y",
               before=f"wire {', '.join(covered(outer_r, rr))} completely: the bracket covers their component side",
               what=f"{', '.join(o.name for o in outer_r)} into its rails on the bench (" +
                    "; ".join(board(o)["how"] for o in outer_r) + "), then the bracket onto the carrier's two posts, "
                    "2 M2 x 6 along -y into their inserts") for _ in [0] if outer_r],
        dict(step="wiring", what="the remaining connectors from the open sides; leads that run behind a board go through "
             "its plate's window before the board goes in"),
        dict(step="shells", what="Leave slack for the XT30 and XT60, then fit the front and back shells. For charging "
             "or service remove the back shell (M-m3b5bp). Release the rear bracket and ties as needed to lift the "
             "connectors out of their guides for mating."),
    ]
    return steps


# ============================================================================================ views
def views(args):
    sys.path.insert(0, str(ROOT / "robot/actuators/rs05-fit"))
    import views as V
    man = json.loads(OVERLAY.read_text())
    WORK.mkdir(parents=True, exist_ok=True)
    torso = [p for p in man["parts"] if p["owning_link"] == "torso"]
    scene = dict(man, parts=torso)
    V.VIEWS = (("front", 90, 0), ("back", -90, 0), ("side", 0, 0))
    out = WORK / "torso-carriers.png"
    V.render(scene, out, None, "clear", "[[0,0.005,0.315],0.55]", {}, args.size)
    print("render", out.relative_to(ROOT))
    out2 = WORK / "torso-carriers-shells-off.png"
    V.VIEWS = (("front", 90, 0), ("back", -90, 0), ("side", 0, 0), ("owner", 120, -35))
    V.render(scene, out2, None, "off", "[[0,0.005,0.315],0.42]", {}, args.size)
    print("render", out2.relative_to(ROOT))
    out3 = WORK / "carriers-alone.png"            # the printed carriers, brackets and strap with their hardware
    V.VIEWS = (("front", 90, 0), ("back", -90, 0), ("side", 0, 0), ("owner", 120, -35))
    V.render(scene, out3, r"^(power_carrier|combined__stage1_center_torso_spine_chassis$)", "off",
             "[[0,0.005,0.315],0.36]", {}, args.size)
    print("render", out3.relative_to(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build", "views"))
    ap.add_argument("--size", type=int, default=640)
    a = ap.parse_args()
    if a.cmd == "build":
        build(a)
    else:
        views(a)


if __name__ == "__main__":
    main()
