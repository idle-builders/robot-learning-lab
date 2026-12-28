"""What leg motors an agile APE0 needs, and how that need moves with mass, segment lengths, ankle range and lean.

A sagittal (side-view) model of the legs: foot flat on the floor, ankle, knee and hip pitch hinges, a trunk carrying
everything above the hips. Its segment lengths, masses, inertias and joint ranges come from a generated body model
(`from_model`, exact for main and RS05) and can then be varied. Both legs are merged for two-foot moves (masses,
inertias and rotor inertia doubled, torque per leg = half); for one-foot moves one leg carries the whole body.

Along a move the torso pitch is prescribed and the whole-body COM is held over the sole centre, so the joint angles
follow from the COM height z alone (IK, `Planar.path`). Joint torques are then exactly linear in the COM acceleration:
tau = A(z) z'' + B(z) z'^2 + C(z), from MuJoCo inverse dynamics on the planar model. That gives

- the demand of a prescribed move (`demand`): per joint torque, speed and mechanical power over time, the minimum-power
  torque-speed line that covers it, and whether a given motor covers it;
- the fastest push a motor set allows (`best_jump`): the largest COM acceleration at each (z, z') that keeps every joint
  inside its motor line and the centre of pressure inside the sole, integrated from the deepest crouch to takeoff.

Motor lines follow the simulator (control/common/plant/boundary.py): tau_avail = stall * (duty_max - w/w0) when the
motor drives, stall * duty_max when it brakes, both scaled by rail/12; a firmware target-rate limit caps speed.
Out of scope: foot roll and toe push, leg swing in steps, arms, contact compliance, current and heat.

  .venv/bin/python control/wbc/agility/design_space.py --out DIR
"""
import argparse
import copy
import glob
import json
from dataclasses import dataclass, field, asdict
import pathlib
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

G = 9.81
ROOT = Path(__file__).resolve().parents[3]
JOINTS = ('ankle', 'knee', 'hip')


# ---- body parameters -------------------------------------------------------------------------------------------------

@dataclass
class Body:
    name: str
    shin: float  # ankle to knee, m
    thigh: float  # knee to hip, m
    ankle_h: float  # ankle axis above the sole, m
    sole: tuple  # sole (heel x, toe x) relative to the ankle axis, m
    trunk_m: float  # everything above the hip pitch axes (both legs' hip yaw/roll parts, torso, arms, head), kg
    trunk_c: tuple  # trunk COM relative to the hip axis in the standing frame (x, z), m
    trunk_i: float  # trunk inertia about its COM, y axis, kg m^2
    thigh_m: float  # one leg
    thigh_c: tuple  # COM as (fraction along knee->hip, sideways offset in m)
    thigh_i: float
    shin_m: float
    shin_c: tuple
    shin_i: float
    foot_m: float
    foot_c: tuple  # foot COM relative to the ankle axis (x, z), m
    ranges: dict  # degrees, per joint (sign convention of the 3D model: knee flexion positive)
    motors: dict = field(default_factory=dict)  # joint -> motor dict (stall, w0, duty, rate, rail, armature, mass)

    @property
    def mass(self):
        return self.trunk_m + 2 * (self.thigh_m + self.shin_m + self.foot_m)


def _composite(m, d, bodies):
    """Mass, COM and y inertia about the COM of a set of bodies at the current pose."""
    mass = sum(m.body_mass[b] for b in bodies)
    com = sum(m.body_mass[b] * d.xipos[b] for b in bodies) / mass
    iyy = 0.
    for b in bodies:
        R = d.ximat[b].reshape(3, 3)
        I = R @ np.diag(m.body_inertia[b]) @ R.T
        r = d.xipos[b] - com
        iyy += I[1, 1] + m.body_mass[b] * (r[0] ** 2 + r[2] ** 2)
    return mass, com, iyy


def _subtree(m, root):
    out = [root]
    for b in range(m.nbody):
        p = b
        while p > 0 and p != root:
            p = m.body_parentid[p]
        if p == root and b != root:
            out.append(b)
    return out


def from_model(name, xml, dynamics=None):
    """The planar body of a generated 3D model at its zero pose (straight legs), right leg."""
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    anchor = lambda j: d.xanchor[m.joint(j).id].copy()
    hip, knee, ankle = anchor('R_hip_pitch'), anchor('R_knee'), anchor('R_ankle_pitch')
    # sole extent from the foot's collision mesh (its lowest 2 mm), as body.sole_corners and the simulator see it
    pts = []
    for g in range(m.ngeom):
        if (m.geom(g).name or '').startswith('collision_R_foot') and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            md = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[md]:m.mesh_vertadr[md] + m.mesh_vertnum[md]]
            pts.append(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    pts = np.concatenate(pts)
    sole_pts = pts[pts[:, 2] < pts[:, 2].min() + .002]
    xs = [sole_pts[:, 0].min(), sole_pts[:, 0].max()]
    sole_z = pts[:, 2].min()
    thigh_b = set(_subtree(m, m.body('R_pitch_link').id)) - set(_subtree(m, m.body('R_shin').id))
    shin_b = set(_subtree(m, m.body('R_shin').id)) - set(_subtree(m, m.body('R_ankle_pitch').id))
    foot_b = set(_subtree(m, m.body('R_ankle_pitch').id))
    legs = set()
    for s in 'RL':
        legs |= set(_subtree(m, m.body(f'{s}_pitch_link').id))
    trunk_b = set(range(1, m.nbody)) - legs
    tm, tc, ti = _composite(m, d, trunk_b)
    hm, hc, hi = _composite(m, d, thigh_b)
    sm, sc, si = _composite(m, d, shin_b)
    fm, fc, _ = _composite(m, d, foot_b)

    def along(c, a, b):  # COM as fraction along a->b and perpendicular offset (x-z plane)
        u = (b - a)[[0, 2]]
        L = np.linalg.norm(u)
        u /= L
        r = (c - a)[[0, 2]]
        return float(r @ u / L), float(u[0] * r[1] - u[1] * r[0])

    hip_mid = (anchor('R_hip_pitch') + anchor('L_hip_pitch')) / 2
    rng = lambda j: tuple(float(x) for x in np.degrees(m.jnt_range[m.joint(f'R_{j}').id]))
    motors = {}
    if dynamics:
        rail = dynamics['rail_V'] / 12
        for j, g in (('ankle', 'R_ankle_pitch'), ('knee', 'R_knee'), ('hip', 'R_hip_pitch')):
            jd = dynamics['joints'][g]
            motors[j] = dict(model=jd['model'], stall=jd['law']['stall_torque_Nm'], w0=jd['law']['no_load_speed_rad_s'],
                             rated=jd['law']['rated_torque_Nm'], duty=jd['duty']['max'], rate=jd['duty']['rate'], rail=rail,
                             armature=jd['armature'], mass=jd['mass_kg'])
    return Body(name=name, shin=float(np.linalg.norm((knee - ankle)[[0, 2]])), thigh=float(np.linalg.norm((hip - knee)[[0, 2]])),
                ankle_h=float(ankle[2] - sole_z), sole=(min(xs) - ankle[0], max(xs) - ankle[0]),
                trunk_m=float(tm), trunk_c=(float(tc[0] - hip_mid[0]), float(tc[2] - hip_mid[2])), trunk_i=float(ti),
                thigh_m=float(hm), thigh_c=along(hc, knee, hip), thigh_i=float(hi),
                shin_m=float(sm), shin_c=along(sc, ankle, knee), shin_i=float(si), foot_m=float(fm),
                foot_c=(float(fc[0] - ankle[0]), float(fc[2] - ankle[2])),
                ranges=dict(ankle=rng('ankle_pitch'), knee=rng('knee'), hip=rng('hip_pitch')), motors=motors)


def run_dynamics(body):
    path = sorted(glob.glob(str(ROOT / f'artifacts/runs/cove50-wbc-ladder-train-{body}-20261223-*/evidence/evaluate-native/report.json')))[0]
    return json.load(open(path))['dynamics']['resolved']


# ---- planar model ------------------------------------------------------------------------------------------------------

class Planar:
    """MuJoCo planar model of a Body; legs=2 merges both legs (two-foot moves), legs=1 one stance leg."""

    def __init__(self, B, legs=2):
        self.B, self.legs = B, legs
        k = legs
        swing = 0. if legs == 2 else B.thigh_m + B.shin_m + B.foot_m  # the lifted leg rides on the trunk
        # Zero pose: straight vertical leg. The chain runs foot -> trunk, the reverse of the 3D model's, so the hinges turn
        # about -y: planar joint angles then equal the 3D model's, and the trunk's forward lean is -(ankle + knee + hip).
        sx = lambda frac, off, L: (-off, frac * L)  # along +z; along() gives the offset as -x for a vertical segment
        arm = {j: B.motors.get(j, {}).get('armature', 0.) * k for j in JOINTS}
        shin_c = sx(*B.shin_c, B.shin)
        thigh_c = sx(*B.thigh_c, B.thigh)
        tx, tz = B.trunk_c
        tm = B.trunk_m + swing
        xml = f"""<mujoco><option gravity="0 0 -{G}" timestep=".001"/><compiler angle="degree"/>
<worldbody>
 <body name="foot" pos="0 0 {B.ankle_h}"><inertial pos="{B.foot_c[0]} 0 {B.foot_c[1]}" mass="{k * B.foot_m}" diaginertia="1e-4 1e-4 1e-4"/>
  <body name="shin"><joint name="ankle" type="hinge" axis="0 -1 0" armature="{arm['ankle']}"/>
   <inertial pos="{shin_c[0]} 0 {shin_c[1]}" mass="{k * B.shin_m}" diaginertia="{k * B.shin_i} {k * B.shin_i} {k * B.shin_i}"/>
   <body name="thigh" pos="0 0 {B.shin}"><joint name="knee" type="hinge" axis="0 -1 0" armature="{arm['knee']}"/>
    <inertial pos="{thigh_c[0]} 0 {thigh_c[1]}" mass="{k * B.thigh_m}" diaginertia="{k * B.thigh_i} {k * B.thigh_i} {k * B.thigh_i}"/>
    <body name="trunk" pos="0 0 {B.thigh}"><joint name="hip" type="hinge" axis="0 -1 0" armature="{arm['hip']}"/>
     <inertial pos="{tx} 0 {tz}" mass="{tm}" diaginertia="{B.trunk_i} {B.trunk_i} {B.trunk_i}"/>
    </body></body></body></body></worldbody></mujoco>"""
        self.m = mujoco.MjModel.from_xml_string(xml)
        self.d = mujoco.MjData(self.m)
        self.sole_mid = .5 * (B.sole[0] + B.sole[1])
        lo = np.radians([B.ranges[j][0] for j in JOINTS])
        hi = np.radians([B.ranges[j][1] for j in JOINTS])
        self.lo, self.hi = lo, hi
        self.mass = self.m.body_subtreemass[0]

    def com(self, q):
        self.d.qpos[:] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.subtree_com[0][[0, 2]].copy()

    def solve(self, z, pitch, seed, com_x=None):
        """Ankle and knee so the COM is at (com_x, z) with trunk lean `pitch` (forward positive) = -(ankle + knee + hip);
        None outside the joint ranges."""
        cx = self.sole_mid if com_x is None else com_x

        def res(x):
            q = np.array([x[0], x[1], -pitch - x[0] - x[1]])
            c = self.com(q)
            return [c[0] - cx, c[1] - z]

        lo, hi = self.lo[:2] - 1e-9, self.hi[:2] + 1e-9
        x0 = np.clip(seed[:2], lo + 1e-6, hi - 1e-6)
        r = least_squares(res, x0, bounds=(lo, hi), xtol=1e-14, ftol=1e-14, gtol=1e-14)
        q = np.array([r.x[0], r.x[1], -pitch - r.x[0] - r.x[1]])
        if np.abs(r.fun).max() > 2e-5 or not (self.lo[2] - 1e-9 <= q[2] <= self.hi[2] + 1e-9):
            return None
        return q

    def stand_q(self, pitch=0.):
        """A standing pose: knee bent 34 deg as the authored stance, at this trunk pitch."""
        best = None
        for knee in np.radians([34, 25, 45, 15, 55]):
            for ank in np.radians([-21, -15, -10, -25, -5, 0]):
                q0 = np.array([ank, knee, -pitch - ank - knee])
                z = self.com(q0)[1]
                q = self.solve(z, pitch, q0)
                if q is not None:
                    return q, z
        return best

    def reach(self, pitch, dz=.001):
        """(z grid, poses) from the deepest reachable crouch to the highest reachable extension at this pitch, by
        continuation from the standing pose; the COM stays over the sole centre."""
        st = self.stand_q(pitch)
        if st is None:
            return None, None
        q0, z0 = st
        out = {z0: q0}
        for step in (-dz, dz):
            q, z = q0, z0
            while True:
                z2 = z + step
                q2 = self.solve(z2, pitch, q)
                if q2 is None:
                    break
                q, z = q2, z2
                out[z] = q
        zs = np.array(sorted(out))
        return zs, np.array([out[z] for z in zs])

    def torques(self, q, qd, qdd):
        self.d.qpos[:], self.d.qvel[:], self.d.qacc[:] = q, qd, qdd
        mujoco.mj_inverse(self.m, self.d)
        return self.d.qfrc_inverse.copy()

    @property
    def moving_mass(self):
        return self.mass - self.m.body_mass[self.m.body('foot').id]

    def cop(self, tau_ankle, zdd):
        """Centre of pressure x relative to the ankle axis with the COM's fore-aft position fixed (no horizontal floor
        force): the foot's balance about the ankle gives x = tau_ankle / Fz (hinges about -y; both legs merged)."""
        return tau_ankle / (self.moving_mass * (G + zdd))


# ---- motors ------------------------------------------------------------------------------------------------------------

def available(mot, w, sign):
    """Torque the motor gives in direction sign at joint speed w (simulator law)."""
    stall, w0 = mot['stall'] * mot['rail'], mot['w0'] * mot['rail']
    if abs(w) > mot.get('rate', 1e9):
        return 0.
    drive = sign * w  # >0: motor drives the motion
    if drive >= 0:
        return max(0., stall * (mot['duty'] - drive / w0))
    return stall * mot['duty']


def min_line(tau, w, duty=1.):
    """Minimum-peak-power linear torque-speed line (stall, w0, P = stall*w0/4) covering all (tau, w) points."""
    tau, w = np.abs(tau), np.sign(tau) * w  # w>0: driving
    drv = w > 0
    hold = tau.max() / duty
    if not drv.any():
        return dict(stall=hold, w0=np.inf, power=0.)
    wmax = w[drv].max()
    best = None
    for w0 in wmax * np.geomspace(1.001, 50, 400) / duty:
        stall = max(hold, (tau[drv] / (duty - w[drv] / w0)).max())
        P = stall * w0 / 4
        if best is None or P < best['power']:
            best = dict(stall=float(stall), w0=float(w0), power=float(P))
    return best


# ---- one-dimensional paths --------------------------------------------------------------------------------------------

MARGIN = .010  # COM at least this far inside the sole (play.py's planted-move check)


class Path:
    """All poses of one stance family as a function of COM height z: the trunk leaning `lean` at standing height and
    lean_rate rad further per metre of crouch (the library's moves lean into a crouch), the COM over the sole centre at
    standing height and moving back by kappa metres per metre of crouch (the library's sit-back), so the family is
    smooth; it ends where a joint stop is reached or the COM comes within MARGIN of the sole edge. Joint torques along
    it are tau = A(z) z'' + B(z) z'^2 + C(z) (both legs merged), and the COM's fore-aft position x(z) gives the floor's
    horizontal force."""

    def __init__(self, P, lean, kappa=0., lean_rate=0., dz=.0005):
        self.P, self.lean, self.kappa, self.lean_rate = P, lean, kappa, lean_rate
        lo_x, hi_x = P.B.sole[0] + MARGIN, P.B.sole[1] - MARGIN
        st = P.stand_q(lean)
        if st is None:
            self.ok = False
            return
        q0, z0 = st
        self.x_at = lambda z: P.sole_mid + kappa * (z - z0)
        self.lean_at = lambda z: lean + lean_rate * max(0., z0 - z)  # leaning further forward as it crouches
        out = {round(z0, 6): q0}
        for step in (-dz, dz):
            q, z = q0, z0
            while True:
                z2 = z + step
                q2 = self._solve(z2, q, lo_x, hi_x)
                if q2 is None:
                    break
                q, z = q2, z2
                out[round(z, 6)] = q
        self.z = np.array(sorted(out))
        self.q = np.array([out[z] for z in self.z])
        self.ok = len(self.z) >= 7
        if not self.ok:
            return
        self.z_stand = z0
        self.dq = np.gradient(self.q, self.z, axis=0)
        self.ddq = np.gradient(self.dq, self.z, axis=0)
        n = len(self.z)
        self.A, self.Bv, self.C = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros((n, 3))
        self.x = np.zeros(n)
        for i in range(n):
            q, d1, d2 = self.q[i], self.dq[i], self.ddq[i]
            self.C[i] = P.torques(q, 0 * d1, 0 * d1)
            self.A[i] = P.torques(q, 0 * d1, d1) - self.C[i]
            self.Bv[i] = P.torques(q, d1, d2) - self.C[i]
            self.x[i] = P.com(q)[0]
        self.dx = np.gradient(self.x, self.z)
        self.ddx = np.gradient(self.dx, self.z)

    def _solve(self, z, seed, lo_x, hi_x):
        x = self.x_at(z)
        if not lo_x <= x <= hi_x:
            return None
        return self.P.solve(z, self.lean_at(z), seed, x)

    def at(self, z, zd, zdd):
        """Joint angles, speeds, per-leg torques and centre of pressure (x from the ankle) at COM height z."""
        z = np.clip(z, self.z[0], self.z[-1])
        f = lambda arr: np.array([np.interp(z, self.z, arr[:, j]) for j in range(arr.shape[1])]).T
        q, d1 = f(self.q), f(self.dq)
        A, Bv, C = f(self.A), f(self.Bv), f(self.C)
        tau = A * np.asarray(zdd)[..., None] + Bv * np.asarray(zd)[..., None] ** 2 + C
        w = d1 * np.asarray(zd)[..., None]
        x, dx, ddx = (np.interp(z, self.z, a) for a in (self.x, self.dx, self.ddx))
        M = self.P.moving_mass
        fz = M * (G + zdd)
        fx = M * (ddx * zd ** 2 + dx * zdd)
        cop = (tau[..., 0] - self.P.B.ankle_h * fx) / fz  # foot balance about the ankle (hinges about -y)
        return q, w, tau / self.P.legs, cop


# ---- moves -------------------------------------------------------------------------------------------------------------

def minjerk(s):
    s = np.clip(s, 0, 1)
    return s ** 3 * (10 - 15 * s + 6 * s * s)


def move_z(kind, p, z_stand, dt=.001):
    """COM height over time for a planted move, relative to the standing height."""
    if kind == 'bounce':  # depth p['depth'] at p['f'] Hz, 3 s
        t = np.arange(0, 3, dt)
        return z_stand - p['depth'] * .5 * (1 - np.cos(2 * np.pi * p['f'] * t)) - p.get('low', 0.)
    if kind == 'crouch':  # drop p['depth'] in p['T'], hold .3 s, rise in p['T']
        T = p['T']
        t = np.arange(0, 2 * T + .3, dt)
        s = minjerk(t / T) - minjerk((t - T - .3) / T)
        return z_stand - p['depth'] * s
    raise ValueError(kind)


def demand(P, z, pitch, dt=.001, legs=2, com_x=None, seed=None):  # pitch, com_x: scalar or per-sample array; com_x None = sole centre
    """Per joint torque (per leg) and speed along a prescribed COM height track; None if a pose leaves the ranges."""
    pitch = np.broadcast_to(np.asarray(pitch, float), np.shape(z))
    cx = np.broadcast_to(np.asarray(P.sole_mid if com_x is None else com_x, float), np.shape(z))
    st = P.stand_q(pitch[0]) if seed is None else (np.asarray(seed, float), None)
    if st is None:
        return None
    q = st[0]
    Q = []
    for zz, pp, xx in zip(z, pitch, cx):
        q = P.solve(zz, pp, q, xx)
        if q is None:
            return None
        Q.append(q)
    Q = np.array(Q)
    Qd = np.gradient(Q, dt, axis=0)
    Qdd = np.gradient(Qd, dt, axis=0)
    tau = np.array([P.torques(Q[i], Qd[i], Qdd[i]) for i in range(len(Q))]) / legs
    zdd = np.gradient(np.gradient(z, dt), dt)
    cop = P.cop(tau[:, 0] * legs, zdd) if com_x is None else None  # with a moving COM x the floor also pushes sideways
    return dict(q=Q, w=Qd, tau=tau, cop=cop, sole=P.B.sole)


def best_jump(path, mots, crouch=None, dt=2e-4):
    """Highest flight rise a motor set gives along a Path, pushing from rest at its deepest crouch (or `crouch` m below
    standing) to its highest pose: at each step the largest COM acceleration that keeps every joint inside its motor
    line and the centre of pressure at least MARGIN inside the sole. Returns rise (m), takeoff COM speed, push time,
    stroke, stroke used before takeoff and the share of push time each limit was binding. The push continues while the
    best acceleration is above -g (pushing still beats free fall); below that, or at full extension, the feet leave."""
    P = path.P
    z0 = path.z[0] if crouch is None else max(path.z[0], path.z_stand - crouch)
    z, v, t = z0, 0., 0.
    heel, toe = P.B.sole[0] + MARGIN, P.B.sole[1] - MARGIN
    M, k = P.moving_mass, P.legs
    binding = {}
    while z < path.z[-1]:
        i = min(np.searchsorted(path.z, z), len(path.z) - 1)
        lo, hi, who = -np.inf, np.inf, None
        for j, name in enumerate(JOINTS):
            w = path.dq[i, j] * v
            base = (path.Bv[i, j] * v * v + path.C[i, j]) / k
            a = path.A[i, j] / k
            up, dn = available(mots[name], w, +1), available(mots[name], w, -1)
            if abs(a) < 1e-12:
                continue
            l, h = sorted(((-dn - base) / a, (up - base) / a))
            lo = max(lo, l)
            if h < hi:
                hi, who = h, name
        # centre of pressure x_cop = (tau_a - h fx) / fz inside [heel, toe]; tau_a, fx and fz are linear in acc:
        # toe:  (Aa - h fxa - toe M) acc <= toe M g - Ca + h fx0;  heel: (-Aa + h fxa + heel M) acc <= -heel M g + Ca - h fx0
        Ca, Aa = path.Bv[i, 0] * v * v + path.C[i, 0], path.A[i, 0]
        fx0, fxa = M * path.ddx[i] * v * v, M * path.dx[i]
        hgt = P.B.ankle_h
        for coef, rhs in ((Aa - hgt * fxa - toe * M, toe * M * G - Ca + hgt * fx0),
                          (-Aa + hgt * fxa + heel * M, -heel * M * G + Ca - hgt * fx0)):
            if abs(coef) < 1e-12:
                continue
            if coef > 0 and rhs / coef < hi:
                hi, who = rhs / coef, 'balance'
            elif coef < 0:
                lo = max(lo, rhs / coef)
        if not np.isfinite(hi) or (v <= 0 and hi <= 0):
            return dict(rise=0., takeoff=0., push=t, stroke=float(path.z[-1] - z0), stuck=float(z - z0), limit=who)
        if hi <= -G:  # the legs can no longer keep the feet loaded: ballistic from here (takeoff)
            break
        binding[who] = binding.get(who, 0) + dt
        v = max(v + hi * dt, 0.)
        z += v * dt
        t += dt
        if t > 5:
            break
    u = v  # COM vertical speed at takeoff
    return dict(rise=u * u / (2 * G), takeoff=float(u), push=float(t), stroke=float(path.z[-1] - z0), used=float(z - z0),
                limit={k_: round(v_ / t, 2) for k_, v_ in binding.items()})


# ---- study -------------------------------------------------------------------------------------------------------------

# Two-foot target-like moves (playful-ape-t1 families) and stress moves past them, at their fastest target tempo. The
# library sizes a move by the torso's drop; the COM drops less (the 3D ladder moves on main: 40 -> 31 mm, 20 -> 15 mm,
# 60 -> 40 mm), so depths here are COM drops at COM_PER_TORSO of the library's torso drop.
COM_PER_TORSO = .75
_c = lambda torso_m: round(COM_PER_TORSO * torso_m, 4)
TARGET_MOVES = {
    'knee-bounce-2.5hz': dict(kind='bounce', depth=_c(.025), f=2.5),
    'ape-crouch-bounce-2.5hz': dict(kind='bounce', depth=_c(.012), low=_c(.030), f=2.5),
    'quick-crouch-0.27s': dict(kind='crouch', depth=_c(.035), T=.27),
}
STRESS_MOVES = {
    'bounce-40mm-4hz': dict(kind='bounce', depth=_c(.040), f=4.),
    'crouch-35mm-0.15s': dict(kind='crouch', depth=_c(.035), T=.15),
}
JUMP_LEANS = (15, 25, 35)


def move_check(path, spec, mots, dt=.002):
    """Per joint: peak torque, peak speed, use (largest torque over available at that speed, own motor), and the
    minimum-power line covering the move; centre-of-pressure margin. None when the move leaves the reachable path."""
    t = np.arange(0, 3 if spec['kind'] == 'bounce' else 2 * spec['T'] + .3, dt)
    z = move_z(spec['kind'], spec, path.z_stand, dt)[:len(t)]
    if z.min() < path.z[0] - 1e-9 or z.max() > path.z[-1] + 1e-9:
        return None
    zd = np.gradient(z, dt)
    zdd = np.gradient(zd, dt)
    q, w, tau, cop = path.at(z, zd, zdd)
    out = {}
    for j, name in enumerate(JOINTS):
        use = max(abs(tau[i, j]) / max(available(mots[name], w[i, j], np.sign(tau[i, j]) or 1), 1e-9) for i in range(len(t)))
        line = min_line(tau[:, j], w[:, j], mots[name].get('duty', 1.))
        out[name] = dict(peak_torque=float(np.abs(tau[:, j]).max()), peak_speed=float(np.abs(w[:, j]).max()),
                         use=float(use), line_power=line['power'], line_stall=line['stall'], line_w0=line['w0'])
    B = path.P.B
    out['cop_margin_mm'] = float(1000 * min((cop - B.sole[0]).min(), (B.sole[1] - cop).min()))
    return out


KAPPAS = (-1., -.5, 0., .25, .5, 1.)
LEANS = (0, 10, 20, 30)
LEAN_RATES = (0., 5., 10., 15., 20., 30., 40.)  # rad per metre of crouch (the 3D bounces lean about 17)


def evaluate(B, moves=None):
    """Per move, the stance (trunk lean x sit-back rate kappa) that keeps the motors least loaded among those that reach
    it with the centre of pressure inside the sole, and the best flat-footed jump over the same stances."""
    P = Planar(B, 2)
    paths = {}

    def path(lean, kappa, rate):
        if (lean, kappa, rate) not in paths:
            paths[lean, kappa, rate] = Path(P, np.radians(lean), kappa, rate)
        return paths[lean, kappa, rate]

    stances = [(l, k, r) for l in LEANS for k in KAPPAS for r in LEAN_RATES]

    res = dict(mass=B.mass, moves={}, jump=None)
    for name, spec in (moves or {**TARGET_MOVES, **STRESS_MOVES}).items():
        best = None
        for lean, kappa, rate in stances:
            pa = path(lean, kappa, rate)
            r = move_check(pa, spec, B.motors) if pa.ok else None
            if r is None or r['cop_margin_mm'] < 0:
                continue
            r.update(lean=lean, kappa=kappa, lean_rate=rate)
            r['use'] = max(r[j]['use'] for j in JOINTS)
            if best is None or r['use'] < best['use']:
                best = r
        if best is None:  # report how deep this body reaches at all
            best = dict(unreachable=True, deepest_mm=max(1000 * (pa.z_stand - pa.z[0]) for pa in paths.values() if pa.ok))
        res['moves'][name] = best
    best = None
    for lean, kappa, rate in stances:
        pa = path(lean, kappa, rate)
        if not pa.ok:
            continue
        r = best_jump(pa, B.motors)
        r.update(lean=lean, kappa=kappa, lean_rate=rate)
        if best is None or r['rise'] > best['rise']:
            best = r
    res['jump'] = best
    return res


def vary(B, **ch):
    """A copy of B with changes: scale_<field>=x multiplies a field; motor_<prop>=x multiplies that property of every
    pitch motor; ankle_dorsi=deg sets the ankle's negative stop; toe=m extends the sole's front, heel=m its back."""
    B2 = copy.deepcopy(B)
    for k, v in ch.items():
        if k.startswith('scale_'):
            f = k[6:]
            setattr(B2, f, getattr(B2, f) * v)
        elif k.startswith('motor_'):
            for mot in B2.motors.values():
                mot[k[6:]] = mot[k[6:]] * v
        elif k == 'ankle_dorsi':
            B2.ranges = dict(B2.ranges, ankle=(-v, B2.ranges['ankle'][1]))
        elif k == 'toe':
            B2.sole = (B2.sole[0], B2.sole[1] + v)
        elif k == 'heel':
            B2.sole = (B2.sole[0] - v, B2.sole[1])
        elif k == 'no_rate_limit':
            for mot in B2.motors.values():
                mot['rate'] = 1e9
        else:
            raise KeyError(k)
    return B2


# One-at-a-time changes around a body (sensitivity table). Lengths scale their segment's structure mass with them.
SENSITIVITY = {
    'baseline': {},
    'motor torque x1.5': dict(motor_stall=1.5),
    'motor speed x1.5': dict(motor_w0=1.5),
    'motor speed x2': dict(motor_w0=2.),
    'no firmware speed cap': dict(no_rate_limit=True),
    'body mass x0.8': dict(scale_trunk_m=.8),
    'body mass x1.2': dict(scale_trunk_m=1.2),
    'shin x1.25': dict(scale_shin=1.25, scale_shin_m=1.1),
    'shin x1.5': dict(scale_shin=1.5, scale_shin_m=1.2),
    'thigh x1.25': dict(scale_thigh=1.25, scale_thigh_m=1.1),
    'ankle stop -35 deg': dict(ankle_dorsi=35),
    'ankle stop -45 deg': dict(ankle_dorsi=45),
    'toe +20 mm': dict(toe=.02),
    'heel +20 mm': dict(heel=.02),
}


def summary(r):
    """One row: best jump, worst motor use on the target moves, reach of every move."""
    use = [v['use'] for k, v in r['moves'].items() if k in TARGET_MOVES and not v.get('unreachable')]
    reach = {k: not v.get('unreachable') for k, v in r['moves'].items()}
    j = r['jump'] or {}
    return dict(mass_kg=round(r['mass'], 3), jump_cm=round(100 * j.get('rise', 0), 2), jump_limit=j.get('limit'),
                jump_stance=dict(lean=j.get('lean'), kappa=j.get('kappa'), lean_rate=j.get('lean_rate')),
                target_use_max=round(max(use), 2) if use else None, reach=reach,
                target_reached=f"{sum(reach[k] for k in TARGET_MOVES)}/{len(TARGET_MOVES)}",
                stress_reached=f"{sum(reach[k] for k in STRESS_MOVES)}/{len(STRESS_MOVES)}")


# Candidate leg pitch motors (robot/actuators/category-round/catalogue.json; RS05 at 36 V from the dynamics sidecar).
# Lines at the rail factor .925 the runtime uses (3S on 12 V parts, 6S on 24 V parts, a sagging 10S for RS05 at 36 V).
# Feetech-firmware servos keep their 8.66 rad/s target-rate limit and .97 duty. Rotor inertia reflected at the output:
# catalogue or sidecar where published, otherwise the sidecar's QDD nominal .0018 kg m^2 (marked assumed).
QDD_ARMATURE = .0018
CANDIDATES = {
    'ST3025 (main)': dict(stall=3.923, w0=8.95, duty=.97, rate=8.66, armature=.0046, mass=.124, usd=76.99, supply='12 V'),
    'STS3250': dict(stall=4.903, w0=7.874, duty=.97, rate=8.66, armature=.024, mass=.0745, usd=73.99, supply='12 V'),
    'SM-80BL': dict(stall=7.845, w0=6.504, duty=.97, rate=8.66, armature=.024, mass=.0975, usd=186.0, supply='12 V',
                    assumed='armature'),
    'RS05 @36 V (RS05 body)': dict(stall=5.5, w0=37.4, duty=1., rate=1e9, armature=.0012, mass=.191, usd=110.0, supply='36 V'),
    'RS05 @24 V': dict(stall=5.5, w0=25.13, duty=1., rate=1e9, armature=.0012, mass=.191, usd=110.0, supply='24 V'),
    'EduLite05': dict(stall=6., w0=22.51, duty=1., rate=1e9, armature=QDD_ARMATURE, mass=.242, usd=78.51, supply='24 V',
                      assumed='armature'),
    'GIM4310-10': dict(stall=5.6, w0=23.88, duty=1., rate=1e9, armature=QDD_ARMATURE, mass=.227, usd=82.0, supply='24 V',
                       assumed='armature'),
    'DM-J4310': dict(stall=7., w0=20.94, duty=1., rate=1e9, armature=QDD_ARMATURE, mass=.300, usd=116.0, supply='24 V'),
    'AK45-10': dict(stall=7., w0=18.85, duty=1., rate=1e9, armature=.001573, mass=.260, usd=119.9, supply='24 V'),
    'AK40-10': dict(stall=4.1, w0=45.55, duty=1., rate=1e9, armature=.0009735, mass=.185, usd=99.9, supply='24 V'),
    'DM-J3507': dict(stall=3., w0=48.17, duty=1., rate=1e9, armature=QDD_ARMATURE, mass=.150, usd=89.0, supply='24 V',
                     assumed='armature'),
    'CyberGear': dict(stall=12., w0=31., duty=1., rate=1e9, armature=QDD_ARMATURE, mass=.317, usd=179.0, supply='24 V',
                      assumed='armature'),
}


def with_motor(B, motor, base_mass):
    """B with `motor` on all six leg pitch joints; its mass difference to `base_mass` (each joint's current motor) goes
    to the segment that carries it: hip pitch motor on the trunk, knee motor on the thigh, ankle motor on the shin."""
    B2 = copy.deepcopy(B)
    mot = dict(motor, rail=.925)
    B2.motors = {j: dict(mot) for j in JOINTS}
    dm = motor['mass'] - base_mass
    B2.trunk_m += 2 * dm
    B2.thigh_m += dm
    B2.shin_m += dm
    return B2


def search(B, base_mass):
    rows = []
    for mname, mot in CANDIDATES.items():
        for shin in (1., 1.25, 1.5):
            for dorsi in (25, 35):
                ch = dict(ankle_dorsi=dorsi)
                if shin != 1.:
                    ch.update(scale_shin=shin, scale_shin_m=1 + .4 * (shin - 1))
                B2 = vary(with_motor(B, mot, base_mass), **ch)
                row = summary(evaluate(B2))
                row.update(motor=mname, shin_x=shin, ankle_stop=-dorsi, leg_motor_usd=round(6 * mot['usd'], 2),
                           supply=mot['supply'], assumed=mot.get('assumed'))
                rows.append(row)
                print(f"{mname:24s} shin x{shin:<4} ankle -{dorsi}: {row['mass_kg']:5.2f} kg jump {row['jump_cm']:5.2f} cm "
                      f"target use {row['target_use_max']} target {row['target_reached']} stress {row['stress_reached']} "
                      f"${row['leg_motor_usd']:.0f} {mot['supply']}", flush=True)
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=pathlib.Path)
    ap.add_argument("--search", action="store_true", help="motor x shin x ankle-stop search from main's structure")
    a = ap.parse_args()
    if a.search:
        B = from_model('main', ROOT / 'artifacts/robot/model/ape0-main/ape0-rigid.xml', run_dynamics('main'))
        rows = search(B, .124)
        if a.out:
            a.out.mkdir(parents=True, exist_ok=True)
            (a.out / 'search.json').write_text(json.dumps(rows, indent=1, default=float))
        raise SystemExit
    out = {}
    for name in ('main', 'rs05'):
        B = from_model(name, ROOT / f'artifacts/robot/model/ape0-{name}/ape0-rigid.xml', run_dynamics(name))
        out[name] = dict(body=asdict(B), rows={})
        for label, ch in SENSITIVITY.items():
            if label == 'no firmware speed cap' and all(m_.get('rate', 1e9) > 100 for m_ in B.motors.values()):
                continue
            row = summary(evaluate(vary(B, **ch)))
            out[name]['rows'][label] = row
            print(f"{name:5s} {label:22s} {row['mass_kg']:5.2f} kg  jump {row['jump_cm']:5.2f} cm  target use {row['target_use_max']}  "
                  f"target {row['target_reached']} stress {row['stress_reached']}  jump limit {row['jump_limit']}", flush=True)
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / 'sensitivity.json').write_text(json.dumps(out, indent=1, default=float))
