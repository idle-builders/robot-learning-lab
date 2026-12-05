"""RS05 packaging concepts on the selected APE0 body: where the Ø46 x 47 mm drum fits, what grows, what it hits.

Design exploration, not a body change: nothing here edits a body definition. Each variant takes the selected body
manifest, removes the brick servos it replaces, places the maker's RS05 STEP at the joint (output axis on the joint
axis), adds concept links (struts, cranks, rods) where a variant moves a motor, and wraps the touched links in a
concept shell: the convex hull of the old shell plus every new part padded by a 2.5 mm wall. A hull is fuller than
a real calm shell, so shell growth reads high.

Measured per variant (mm, g):
  - envelope of each touched shell group (width x, depth y, height z), before and after;
  - clash of every placed drum with kept parts (battery cells, electronics, other limbs), as volume in cm^3, from
    points sampled inside the drum cylinder; parts the variant redesigns anyway (its connectors and shells) are listed
    apart;
  - gap between the left and right hip drums and to the pelvis cells;
  - actuator mass change per leg / arm and the leg's motor inertia about the hip pitch axis.

Renders (MuJoCo offscreen, MUJOCO_GL=cgl): front, side and three-quarter views per variant.

    MUJOCO_GL=cgl .venv/bin/python -B robot/actuators/rs05-fit/concepts.py --root MAIN_CHECKOUT --out .cache/work/rs05-fit
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import trimesh

SKIP_ROLES = {'fastener_proxy', 'nominal_hardware', 'fastener', 'standard_nominal', 'standard_fastener_reference',
              'compression_limit_sleeves', 'adhesive_allocation', 'produced_backing', 'cut_stock'}
MANIFEST = 'artifacts/robot/body/hip-shell/hip-section/assembly-parts-pelvis-core.json'   # complete_body.bom.yaml body.manifest
RS05_STEP = 'artifacts/robot/actuators/interfaces/sources/RobStride_RS05-20261109.stp'
RS05 = dict(r=23.0, z0=-13.5, z1=33.5, zc=10.0, g=191)      # candidate-parts.json frame: output +z, back face -13.5
MASS_G = dict(ST3025=124, STS3250=74.5, C047=55, RS05=191)
WALL = 2.5

COL = dict(shell=(0.86, 0.80, 0.70, 0.30), struct=(0.78, 0.78, 0.80, 1), motor=(0.25, 0.26, 0.28, 1),
           rs05=(0.95, 0.45, 0.10, 1), concept=(0.20, 0.45, 0.85, 1), hull=(0.95, 0.55, 0.20, 0.22),
           cell=(0.35, 0.65, 0.35, 1), elec=(0.55, 0.55, 0.35, 1), removed=(1, 0, 0, 0))


def category(p):
    r = p['role']
    if r == 'body_shell':
        return 'shell'
    if r in ('motor', 'actuator', 'output', 'output_horn', 'servo_output_shaft') or 'servo' in r:
        return 'motor'
    if r.startswith('battery'):
        return 'cell'
    if r in ('source_power_board', 'purchased_module', 'candidate_sensor', 'authored_harness', 'supplier_native'):
        return 'elec'
    return 'struct'


# ---------- geometry helpers ----------
def frame_to(direction):
    """Rotation taking local +z to `direction`."""
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    z = np.array([0, 0, 1.0])
    v = np.cross(z, d)
    c = float(z @ d)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1, -1, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1 / (1 + c))


def place_rs05(base, centre, out_dir):
    R = frame_to(out_dir)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(centre, float) - R @ np.array([0, 0, RS05['zc']])
    m = base.copy()
    m.apply_transform(T)
    return m, T


def drum_pad(T, pad=WALL):
    c = trimesh.creation.cylinder(radius=RS05['r'] + pad, height=RS05['z1'] - RS05['z0'] + 2 * pad, sections=48)
    c.apply_translation([0, 0, RS05['zc']])
    c.apply_transform(T)
    return c


def drum_points(T, step=2.0):
    r = RS05['r'] - 0.5
    g = np.arange(-r, r + 1e-6, step)
    zz = np.arange(RS05['z0'] + 0.5, 30.5, step)        # case body; the spigot is 19 mm and ignored
    X, Y, Z = np.meshgrid(g, g, zz, indexing='ij')
    P = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    P = P[np.hypot(P[:, 0], P[:, 1]) <= r]
    return (T[:3, :3] @ P.T).T + T[:3, 3], step ** 3


def rod(p0, p1, r=2.5):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    c = trimesh.creation.cylinder(radius=r, segment=[p0, p1], sections=20)
    return c


def box(lo, hi):
    lo, hi = np.minimum(lo, hi).astype(float), np.maximum(lo, hi).astype(float)
    b = trimesh.creation.box(extents=hi - lo)
    b.apply_translation((lo + hi) / 2)
    return b


def mirror_x(m):
    m = m.copy()
    m.apply_transform(np.diag([-1, 1, 1, 1.0]))   # trimesh flips the winding of a reflection itself
    return m


def mirror_T(T):
    M = np.diag([-1, 1, 1, 1.0])
    return M @ T


# ---------- body ----------
class Scene:
    def __init__(self, root, cache):
        self.root = Path(root)
        self.cache = Path(cache)
        (self.cache / 'dec').mkdir(parents=True, exist_ok=True)
        sys.path.insert(0, str(self.root / 'robot/body/checks'))
        sys.path.insert(0, str(self.root / 'robot/body'))
        import os
        os.chdir(self.root)
        from bodylib import load_mesh
        self._load = load_mesh
        self.man = json.loads((self.root / MANIFEST).read_text())
        self.parts = [p for p in self.man['parts'] if p.get('mesh') and p['role'] not in SKIP_ROLES]
        self.joints = {j['name']: j for j in self.man['joints']}
        self._full = {}
        self._dec = {}
        rz = np.load(self.cache / 'rs05.npz') if (self.cache / 'rs05.npz').exists() else None
        if rz is None:
            from build123d import import_step
            s = import_step(str(self.root / RS05_STEP))
            v, f = s.tessellate(0.1, 0.3)
            V = np.array([[q.X, q.Y, q.Z] for q in v])
            np.savez(self.cache / 'rs05.npz', vertices=V, faces=np.array(f))
            rz = np.load(self.cache / 'rs05.npz')
        self.rs05 = trimesh.Trimesh(rz['vertices'], rz['faces'])
        self.rs05_dec = self.rs05.simplify_quadric_decimation(face_count=6000)

    def full(self, name):
        if name not in self._full:
            p = next(q for q in self.parts if q['name'] == name)
            m = self._load(p['mesh'])
            off = p.get('placement_offset_mm')
            if off:
                m.apply_translation(off)
            self._full[name] = m
        return self._full[name]

    def dec(self, name):
        if name in self._dec:
            return self._dec[name]
        p = next(q for q in self.parts if q['name'] == name)
        key = hashlib.sha1((p['mesh'] + json.dumps(p.get('placement_offset_mm'))).encode()).hexdigest()[:16]
        f = self.cache / 'dec' / f'{key}.npz'
        if f.exists():
            z = np.load(f)
            m = trimesh.Trimesh(z['v'], z['f'], process=False)
        else:
            m = self.full(name)
            if len(m.faces) > 4000:
                try:
                    m = m.simplify_quadric_decimation(face_count=4000)
                except Exception:
                    m = None
                if m is None or len(m.faces) > 20000:     # decimation failed: show the convex hull
                    m = self.full(name).convex_hull
            np.savez(f, v=m.vertices, f=m.faces)
        self._dec[name] = m
        return m

    def part(self, name):
        return next(q for q in self.parts if q['name'] == name)


# ---------- variants ----------
def leg_variant(sc, name, title, story, hip=True, knee=True, ankle=True, coax=False, pitch_first=False):
    """Leg variants on both sides. coax: pitch-knee coaxial hip stack (roll moved above pitch), knee by rod."""
    rm, add, hulls, drums, redesign = set(), [], {}, [], set()
    for s, sgn in (('R', 1), ('L', -1)):
        def P(v):
            return np.array([sgn * v[0], v[1], v[2]])
        out = np.array([sgn, 0, 0.0])
        if hip or coax or pitch_first:
            rm |= {f'{s}_hip_pitch_ST3025_case', f'{s}_hip_pitch_ST3025_output'}
        if knee:
            rm |= {f'{s}_knee_ST3025_case', f'{s}_knee_ST3025_output'}
        if ankle:
            rm |= {f'{s}_ankle_pitch_ST3025_case', f'{s}_ankle_pitch_ST3025_output'}
        if pitch_first:
            # order pitch-roll-yaw (G1, Booster T1, K-Bot): the hip-pitch drum takes the pelvis slot of the yaw
            # servo, the roll servo hangs below it, the yaw servo stands in the upper thigh (axis vertical).
            drums.append((s, 'hip_pitch', P([35.5, 2, 262]), out, 'hip'))
            drums.append((s, 'knee', P([52, 4, 123]), out, 'thigh'))
            if ankle:
                drums.append((s, 'ankle_pitch', P([52, 4, 61]), out, 'shin'))
            rm |= {f'lower__{s}_yaw_servo_case_reference', f'{s}_yaw_upper_horn_reference', f'{s}_yaw_passive_idler_reference',
                   f'{s}_hip_yaw_to_pitch_combined', f'{s}_roll_STS3250_case', f'{s}_roll_STS3250_horn',
                   f'{s}_roll_STS3250_shaft', f'{s}_roll_STS3250_idler', f'{s}_hip_pitch_to_roll_roll_flip',
                   f'{s}_thigh_roll_flip', f'{s}_hip_cheek_shell', f'{s}_thigh_shell_front', f'{s}_thigh_shell_back'}
            lohi = lambda lo, hi: (P(lo), P(hi)) if s == 'R' else (P([hi[0], lo[1], lo[2]]), P([lo[0], hi[1], hi[2]]))
            add.append(('motor', 'hip', box(*lohi([42, -10, 200], [72, 25, 238]))))      # roll STS3250, axis y
            add.append(('motor', 'thigh', box(*lohi([38, -8, 152], [66, 17, 192]))))     # yaw C047 standing
            add.append(('concept', 'hip', box(*lohi([60, -12, 236], [66, 16, 266]))))    # pitch flange bracket
            redesign |= {f'{s}_shin_combined'}
        elif not coax:
            if hip:
                drums.append((s, 'hip_pitch', P([35.5, 2, 219]), out, 'hip'))
                redesign |= {f'{s}_hip_yaw_to_pitch_combined', f'{s}_hip_pitch_to_roll_roll_flip', f'{s}_hip_cheek_shell'}
            if knee:
                drums.append((s, 'knee', P([52, 4, 123]), out, 'thigh'))
                redesign |= {f'{s}_thigh_roll_flip', f'{s}_shin_combined', f'{s}_thigh_shell_front', f'{s}_thigh_shell_back'}
            if ankle:
                drums.append((s, 'ankle_pitch', P([52, 4, 61]), out, 'shin'))
                redesign |= {f'{s}_shin_combined', f'{s}_ankle_coupler_combined', f'{s}_shin_front_hard_cover',
                             f'{s}_shin_back_hard_cover'}
        else:
            # roll moved above pitch: pitch axis drops to z 205; hip-pitch drum inboard, knee drum outboard on the
            # thigh, crank between them, rod down the thigh to a lever on the shin.
            zp = 205.0
            drums.append((s, 'hip_pitch', P([35.5, 2, zp]), out, 'hip'))
            drums.append((s, 'knee', P([88.5, 2, zp]), -out, 'hip'))
            if ankle:
                drums.append((s, 'ankle_pitch', P([52, 4, 61]), out, 'shin'))
            rm |= {f'{s}_roll_STS3250_case', f'{s}_roll_STS3250_horn', f'{s}_roll_STS3250_shaft', f'{s}_roll_STS3250_idler',
                   f'{s}_hip_pitch_to_roll_roll_flip', f'{s}_thigh_roll_flip', f'{s}_hip_yaw_to_pitch_combined',
                   f'{s}_thigh_shell_front', f'{s}_thigh_shell_back', f'{s}_hip_cheek_shell'}
            # hip roll servo (C047 case 45 x 25 x 35) above the drums, axis along y
            add.append(('motor', 'hip', box(P([40, -10, 230]) if s == 'R' else P([71, -10, 230]),
                                               P([71, 25, 266]) if s == 'R' else P([40, 25, 266]))))
            add.append(('concept', 'thigh', box(P([52, 0, 128]) if s == 'R' else P([68, 0, 128]),
                                                P([68, 16, zp]) if s == 'R' else P([52, 16, zp]))))   # thigh strut
            add.append(('concept', 'hip', box(P([60, -4, zp - 22]) if s == 'R' else P([64, -4, zp - 22]),
                                              P([64, 6, zp + 4]) if s == 'R' else P([60, 6, zp + 4]))))  # crank
            add.append(('concept', 'thigh', rod(P([62, 1, zp - 20]), P([62, -14, 136]), 2.5)))   # push rod
            add.append(('concept', 'thigh', box(P([58, -18, 120]) if s == 'R' else P([66, -18, 120]),
                                                P([66, -10, 140]) if s == 'R' else P([58, -10, 140]))))  # shin lever
            if not ankle:
                pass
            redesign |= {f'{s}_shin_combined'}
    return dict(id=name, title=title, story=story, remove=rm, add=add, drums=drums, redesign=redesign, limb='leg',
                shell_groups=leg_shell_groups(coax))


def leg_shell_groups(coax):
    g = dict(hip=['{s}_hip_cheek_shell'], thigh=['{s}_thigh_shell_front', '{s}_thigh_shell_back'],
             shin=['{s}_shin_front_hard_cover', '{s}_shin_back_hard_cover'])
    return g


def arm_variant(sc, name, title, story, roll=False, lower_cells=0.0):
    rm, add, drums, redesign = set(), [], [], set()
    for s, sgn in (('R', 1), ('L', -1)):
        def P(v):
            return np.array([sgn * v[0], v[1], v[2]])
        rm |= {f'upper__{s}_pitch_C047_case', f'upper__{s}_pitch_C047_main_horn', f'upper__{s}_pitch_C047_rear_idler'}
        drums.append((s, 'shoulder_pitch', P([59.5, 9, 352]), np.array([sgn, 0, 0.0]), 'chest'))
        redesign |= {'combined__stage1_center_torso_spine_chassis', f'{s}_shoulder_pitch_to_roll_combined'}
        if roll:
            rm |= {f'upper__{s}_roll_C047_case', f'upper__{s}_roll_C047_main_horn', f'upper__{s}_roll_C047_rear_idler'}
            drums.append((s, 'shoulder_roll', P([106, 0.5, 360]), np.array([0, 1, 0.0]), 'upper_arm'))
            redesign |= {f'{s}_shoulder_roll_to_yaw_combined'}
    return dict(id=name, title=title, story=story, remove=rm, add=add, drums=drums, redesign=redesign, limb='arm',
                lower_cells=lower_cells,
                shell_groups=dict(upper_arm=['{s}_upper_arm_front_hard_cover', '{s}_upper_arm_back_hard_cover'],
                                  chest=['pelvis_core_front', 'pelvis_core_back']))


def variants(sc):
    return [
        dict(id='v0-current', title='Current body (locked brick set)', story='Reference.', remove=set(), add=[], drums=[],
             redesign=set(), limb='leg', shell_groups=leg_shell_groups(False)),
        leg_variant(sc, 'v1-legs-dropin', 'Legs: RS05 drop-in at hip pitch, knee, ankle pitch',
                    'Each drum coaxial on its joint axis, lying across the leg where the ST3025 lay; case on the parent '
                    'link, output flange on the lateral face. Joint positions unchanged.'),
        leg_variant(sc, 'v2-legs-lean', 'Legs: RS05 at hip pitch and knee only, ST3025 ankle',
                    'As v1 but the ankle pitch keeps its ST3025 (smallest gain on the target tape, most distal mass).',
                    ankle=False),
        leg_variant(sc, 'v3-legs-coax-hip', 'Legs: hip pitch and knee coaxial at the hip (knee by rod)',
                    'Mini-Cheetah style: hip roll moves above hip pitch (order yaw-roll-pitch), the knee drum sits '
                    'coaxial outboard of the hip-pitch drum and drives the knee by a crank and push rod; the thigh '
                    'becomes a slim strut. Ankle pitch RS05 coaxial at the ankle.', coax=True),
        leg_variant(sc, 'v4-legs-pitch-first', 'Legs: hip pitch first, drum buried in the pelvis',
                    'Hip order pitch-roll-yaw as on Unitree G1, Booster T1 and K-Bot: the hip-pitch drum takes the '
                    'pelvis slot of the hip-yaw servo (axis 43 mm higher), roll hangs below it and the yaw servo stands '
                    'in the upper thigh; knee and ankle drums coaxial as in v1. Thigh from hip pitch to knee grows '
                    '96 -> 139 mm at the same standing height.', pitch_first=True),
        arm_variant(sc, 'a1-shoulder-pitch', 'Arms: RS05 at shoulder pitch only (in the chest)',
                    'Drum coaxial on the shoulder pitch axis, case inside the chest, flange at the current connector '
                    'face. Rest of the arm unchanged (STS3250).'),
        arm_variant(sc, 'a2-shoulder-pitch-roll', 'Arms: RS05 at shoulder pitch and roll',
                    'a1 plus a roll drum in the deltoid, coaxial on the roll axis (y), flange where the C047 main horn '
                    'was.', roll=True),
        combine('h1-combined', 'Combined: legs drop-in (hip pitch, knee, ankle pitch) + shoulder pitch',
                'The packaging this study points to: v1 legs and a1 shoulders on one body.',
                leg_variant(sc, '_', '', '', ), arm_variant(sc, '_', '', '')),
    ]


def combine(vid, title, story, a, b):
    sg = dict(a['shell_groups'])
    sg.update(b['shell_groups'])
    return dict(id=vid, title=title, story=story, remove=a['remove'] | b['remove'], add=a['add'] + b['add'],
                drums=a['drums'] + b['drums'], redesign=a['redesign'] | b['redesign'], limb='full', shell_groups=sg)


# ---------- evaluation ----------
def bbox_dims(meshes):
    V = np.vstack([m.vertices for m in meshes])
    lo, hi = V.min(0), V.max(0)
    return lo, hi


def evaluate(sc, v):
    res = dict(id=v['id'], title=v['title'], story=v['story'], drums=[], clashes=[], groups={})
    placed = []
    lower = v.get('lower_cells', 0.0)
    for side, joint, centre, out, group in v['drums']:
        m, T = place_rs05(sc.rs05_dec, centre, out)
        placed.append((side, joint, group, m, T))
        res['drums'].append(dict(side=side, joint=joint, centre_mm=[round(float(c), 1) for c in centre],
                                 out=[float(o) for o in out], bounds_mm=np.round(m.bounds, 1).tolist()))
    # clashes with kept parts
    kept = [p for p in sc.parts if p['name'] not in v['remove']]
    for side, joint, group, m, T in placed:
        pts, dv = drum_points(T)
        lo, hi = pts.min(0), pts.max(0)
        for p in kept:
            b = np.array(p['bounds_mm'])
            if (b[1] < lo).any() or (b[0] > hi).any():
                continue
            if p['role'] == 'body_shell':
                continue          # shells are rebuilt around the drum (shell growth is measured below)
            full = sc.full(p['name'])
            sel = pts[np.all((pts >= b[0]) & (pts <= b[1]), axis=1)]
            if not len(sel):
                continue
            inside = full.contains(sel) if full.is_watertight else np.zeros(len(sel), bool)
            vol = float(inside.sum() * dv / 1000)
            if vol <= 0 and full.is_watertight:
                continue
            res['clashes'].append(dict(side=side, joint=joint, part=p['name'], role=p['role'], link=p['owning_link'],
                                       cm3=round(vol, 2), watertight=bool(full.is_watertight),
                                       redesigned=p['name'] in v['redesign'] or p['role'] == 'printed_structural_connector'
                                       or p['role'] == 'printed_structural_carrier'))
    # shell groups: before / after (hull of old shell + padded new parts that belong to the group)
    for g, names in v['shell_groups'].items():
        for side in ('R',):
            nm = [n.format(s=side) for n in names]
            old = [sc.dec(n) for n in nm if any(q['name'] == n for q in sc.parts)]
            if not old:
                continue
            new_parts = [drum_pad(T) for s_, j, grp, m, T in placed if s_ == side and grp == g]
            new_parts += [a[2] for a in v['add'] if a[1] == g and np.mean(a[2].vertices[:, 0]) > 0]
            if g == 'chest':
                if not new_parts:
                    continue
            lo0, hi0 = bbox_dims(old)
            kept_old = [sc.dec(n) for n in nm if n not in v['remove'] and any(q['name'] == n for q in sc.parts)]
            if new_parts:
                hull = trimesh.convex.convex_hull(np.vstack([m.vertices for m in kept_old + new_parts]))
                lo1, hi1 = hull.bounds
            else:
                hull, (lo1, hi1) = None, (lo0, hi0)
            res['groups'][g] = dict(before=dict(lo=np.round(lo0, 1).tolist(), hi=np.round(hi0, 1).tolist(),
                                                size=np.round(hi0 - lo0, 1).tolist()),
                                    after=dict(lo=np.round(lo1, 1).tolist(), hi=np.round(hi1, 1).tolist(),
                                               size=np.round(hi1 - lo1, 1).tolist()))
            v.setdefault('_hulls', []).append((g, hull))
    # hip gap
    hips = {s: m for s, j, g, m, T in placed if j == 'hip_pitch'}
    if len(hips) == 2:
        res['hip_drum_gap_mm'] = round(float(hips['R'].bounds[0][0] - hips['L'].bounds[1][0]), 1)
    # mass and hip-pitch motor inertia (motors as point masses at their centres), right leg / arm
    res['mass'] = mass_summary(sc, v, placed)
    v['_placed'] = placed
    return res


def mass_summary(sc, v, placed):
    """Actuator mass change per limb, and the leg's actuator inertia about its own hip-pitch axis (point masses)."""
    hip = np.array(sc.joints['R_hip_pitch']['origin_world_mm'], float)
    for s_, j, g, m, T in placed:
        if s_ == 'R' and j == 'hip_pitch':
            hip = T[:3, 3] + T[:3, :3] @ np.array([0, 0, RS05['zc']])
    def g_of(name):
        return MASS_G['ST3025'] if 'ST3025' in name else MASS_G['STS3250'] if ('STS3250' in name or 'pitch_C047' in name
                                                                            or 'roll_C047' in name) else MASS_G['C047']
    removed = [p for p in sc.parts if p['name'] in v['remove'] and ('R_' in p['name'][:9]) and
               p['role'] in ('motor', 'purchased_servo_case_family_reference')]
    dm = -sum(g_of(p['name']) for p in removed) + MASS_G['RS05'] * sum(1 for d in placed if d[0] == 'R')
    moved = []                                   # brick servos a variant re-places (concept boxes), right side
    if v['id'] == 'v3-legs-coax-hip':
        moved = [(MASS_G['STS3250'], None)]      # roll above the pitch axis: parent link, no swing inertia
    if v['id'] == 'v4-legs-pitch-first':
        moved = [(MASS_G['STS3250'], np.array([57, 7, 219.0])), (MASS_G['C047'], np.array([52, 4, 172.0]))]
    dm += sum(g for g, _ in moved)
    out = dict(actuator_mass_change_g_per_limb=round(dm, 1))
    if v['limb'] in ('leg', 'full'):
        I = 0.0
        swing_links = ('R_pitch_link', 'R_roll_link', 'R_shin', 'R_ankle_pitch', 'R_foot')
        if v['id'] == 'v4-legs-pitch-first':
            swing_links += ('R_yaw_link',)
        for p in sc.parts:
            if p['owning_link'] in swing_links and p['role'] in ('motor', 'actuator', 'purchased_servo_case_family_reference') \
                    and p['name'] not in v['remove'] and 'hip_pitch' not in p['name']:
                c = np.mean(p['bounds_mm'], axis=0)
                I += g_of(p['name']) * ((c[1] - hip[1]) ** 2 + (c[2] - hip[2]) ** 2)
        for s_, j, grp, m, T in placed:
            if s_ != 'R' or j == 'hip_pitch':
                continue
            c = T[:3, 3] + T[:3, :3] @ np.array([0, 0, RS05['zc']])
            I += MASS_G['RS05'] * ((c[1] - hip[1]) ** 2 + (c[2] - hip[2]) ** 2)
        for g, c in moved:
            if c is not None:
                I += g * ((c[1] - hip[1]) ** 2 + (c[2] - hip[2]) ** 2)
        out['leg_actuator_inertia_about_hip_pitch_kg_cm2'] = round(I / 1e5, 1)   # g mm^2 -> kg cm^2
        out['hip_pitch_axis_z_mm'] = round(float(hip[2]), 1)
    return out


# ---------- render ----------
def write_mjcf(sc, v, d):
    d.mkdir(parents=True, exist_ok=True)
    assets, geoms = [], []

    def add(mesh, cat, key):
        f = d / f'{key}.stl'
        m = mesh.copy()
        m.apply_scale(0.001)
        m.export(f)
        assets.append(f'<mesh name="{key}" file="{f.name}"/>')
        r, g, b, a = COL[cat]
        geoms.append(f'<geom type="mesh" mesh="{key}" rgba="{r} {g} {b} {a}" contype="0" conaffinity="0"/>')

    batch = {}
    for p in sc.parts:
        if p['name'] in v['remove']:
            continue
        cat = category(p)
        if p['owning_link'] == 'torso' and cat == 'shell' and v['limb'] == 'leg':
            pass
        batch.setdefault(cat, []).append(sc.dec(p['name']))
    for cat, ms in batch.items():          # MuJoCo reads at most 200k faces per STL
        chunk, n, k = [], 0, 0
        for m in ms + [None]:
            if m is None or (n + len(m.faces) > 150000 and chunk):
                add(trimesh.util.concatenate(chunk), cat, f'base_{cat}_{k}')
                chunk, n, k = [], 0, k + 1
            if m is not None:
                chunk.append(m)
                n += len(m.faces)
    for i, (s, j, g, m, T) in enumerate(v.get('_placed', [])):
        add(m, 'rs05', f'rs05_{i}')
    for i, (cat, grp, m) in enumerate(v['add']):
        add(m, cat, f'add_{i}')
    for i, (g, h) in enumerate(v.get('_hulls', [])):
        if h is not None:
            add(h, 'hull', f'hull_{i}')
            add(mirror_x(h), 'hull', f'hullL_{i}')
    xml = f"""<mujoco><compiler meshdir="."/><visual><global offwidth="1400" offheight="1400"/>
<headlight ambient="0.35 0.35 0.35" diffuse="0.6 0.6 0.6" specular="0.1 0.1 0.1"/><quality shadowsize="0"/></visual>
<asset><texture name="sky" type="skybox" builtin="flat" rgb1="1 1 1" rgb2="1 1 1" width="8" height="8"/>{''.join(assets)}</asset><worldbody><light pos="0.4 -0.8 1.2" dir="-0.3 0.6 -0.8" diffuse="0.5 0.5 0.5"/>
<light pos="-0.5 0.6 0.9" dir="0.4 -0.5 -0.6" diffuse="0.25 0.25 0.25"/>{''.join(geoms)}</worldbody></mujoco>"""
    (d / 'scene.xml').write_text(xml)
    return d / 'scene.xml'


def render(xml, out_png, views, size=(900, 900)):
    import mujoco
    from PIL import Image
    m = mujoco.MjModel.from_xml_path(str(xml))
    m.vis.global_.fovy = 30
    dd = mujoco.MjData(m)
    mujoco.mj_forward(m, dd)
    r = mujoco.Renderer(m, size[1], size[0])
    imgs = []
    for lookat, dist, az, el in views:
        cam = mujoco.MjvCamera()
        cam.lookat[:] = lookat
        cam.distance, cam.azimuth, cam.elevation = dist, az, el
        r.update_scene(dd, cam)
        imgs.append(Image.fromarray(r.render()))
    W = sum(i.width for i in imgs)
    canvas = Image.new('RGB', (W, imgs[0].height), 'white')
    x = 0
    for i in imgs:
        canvas.paste(i, (x, 0))
        x += i.width
    canvas.save(out_png)
    return out_png


VIEWS = dict(
    leg=[([0, 0, 0.15], 0.95, 90, 0), ([0.05, 0, 0.15], 0.85, 0, 0), ([0, 0, 0.16], 1.0, 125, -18)],
    arm=[([0, 0, 0.32], 0.95, 90, 0), ([0.10, 0, 0.32], 0.85, 0, 0), ([0, 0, 0.31], 1.0, 125, -18)],
    full=[([0, 0, 0.25], 1.55, 90, 0), ([0, 0, 0.25], 1.55, 0, 0), ([0, 0, 0.25], 1.55, 125, -12)],
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True, help='checkout that holds the body artifacts (read only)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--only', nargs='*')
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    sc = Scene(a.root, out)
    report = []
    for v in variants(sc):
        if a.only and v['id'] not in a.only:
            continue
        r = evaluate(sc, v)
        xml = write_mjcf(sc, v, out / 'scenes' / v['id'])
        if v['limb'] != 'full':
            r['render'] = str(render(xml, out / f"{v['id']}.png", VIEWS[v['limb']]))
        r['render_full'] = str(render(xml, out / f"{v['id']}-full.png", VIEWS['full'], size=(700, 900)))
        report.append(r)
        print(json.dumps({k: r[k] for k in ('id', 'groups', 'mass')}, default=str))
        print('  hip gap', r.get('hip_drum_gap_mm'), '| clashes:',
              [(c['part'], c['cm3'], 'redesign' if c['redesigned'] else 'KEPT') for c in r['clashes'] if c['side'] == 'R'])
    (out / 'concepts.json').write_text(json.dumps(report, indent=1, default=str))


if __name__ == '__main__':
    main()
