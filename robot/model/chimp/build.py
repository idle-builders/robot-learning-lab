"""APE0 with chimp proportions: APE0 main's simulation model with its joints moved to the segment lengths of the tracked
chimp clips (control/wbc/agility/ape_demand.py, docs/research/movement-set.md), at 50 cm standing height.

Owner 2026-12-24: the body should follow the chimp clips exactly; a 3D chimp body in simulation comes before any CAD.
Same body tree, joint and actuator names and order, sensors, sites, contact excludes and segment masses as the source
model (artifacts/robot/model/ape0-main), so the WBC pipeline runs unchanged. What changes:
- joint positions: thigh, shin, ankle height, trunk (hip to shoulder line), upper arm and forearm at the chimp lengths;
- collision and visual shapes: one convex box per segment (thigh, shin, sole, trunk, upper arm, forearm, the folded hand, a
  round head), written as meshes named collision_<body>_<n> so the sole-corner, knuckle and lowest-point code works;
- inertia: from those boxes at the source segment masses (the motors dominate a hobby robot's mass layout);
- contact: the thigh may fold against the trunk (a chimp's against its belly), so thigh-torso contact is excluded;
- ranges: chimp-like (hip flexion 145 deg, knee 130 deg, ankle pitch +-50 deg, wider shoulder and elbow), declared in
  actuators.json and the XML; model.json says ranges_from_model, so the r4 sidecar's hip ranges do not override them.
No CAD, no clearance claim: a design-space model for tracking the chimp clips and sizing motors.

    .venv/bin/python -B robot/model/chimp/build.py [--source artifacts/robot/model/ape0-main] [--out artifacts/robot/model/ape0-chimp]
"""
import argparse
import copy
import hashlib
import json
import math
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
# chimp segments at 50 cm standing (ape_demand.chimp_body over the 12 clean clips, 2026-12-24), metres
CHIMP = dict(trunk=.181, thigh=.080, shin=.093, ankle_h=.014, heel=.022, toe=.044, upper=.092, fore=.108, head_r=.053,
             neck=.027, hand=.035)
# hand: wrist to knuckles of the folded hand a chimp walks on. The tracked wrist stays 0.2 leg lengths above the ground
# in the knuckle-walks (knuckle-walk-bounce-b, near arm, median 0.21), and 0.2 x 0.173 m = 0.035 m
# source model (ape0-main) geometry the scaling starts from, metres
SRC = dict(trunk=.133, thigh_z=-.096, shin_z=-.062, arm_z=-.140)
RANGES_DEG = dict(hip_pitch=(-145., 45.), knee=(0., 130.), ankle_pitch=(-50., 50.), shoulder_pitch=(-60., 180.),
                  elbow=(0., 135.), hip_roll=(-45., 45.))
ROLL_DROP = .004  # ankle roll axis below the ankle pitch axis
SOLE_T = .008  # sole box thickness
HALF = dict(thigh=(.02, .022), shin=(.018, .018), upper=(.016, .016), fore=(.015, .015), foot_y=.022, fist=.018)


def box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def rod(a, b, hx, hy):
    """Box hull around the segment a -> b (body frame), cross-section 2hx x 2hy."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    lo = np.minimum(a, b) - [hx, hy, 0]
    hi = np.maximum(a, b) + [hx, hy, 0]
    return box(lo, hi)


def ball(c, r, n=40):
    k = np.arange(n) + .5
    phi, th = np.arccos(1 - 2 * k / n), math.pi * (1 + 5 ** .5) * k
    return np.asarray(c) + r * np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


def write_stl(path, pts):
    """Binary STL of the convex hull of pts (MuJoCo takes the hull of a mesh for collision anyway)."""
    from scipy.spatial import ConvexHull
    h = ConvexHull(pts)
    with open(path, 'wb') as f:
        f.write(b'\0' * 80 + struct.pack('<I', len(h.simplices)))
        c = pts.mean(0)
        for s in h.simplices:
            p = pts[s]
            n = np.cross(p[1] - p[0], p[2] - p[0])
            if n @ (p[0] - c) < 0:
                p, n = p[[0, 2, 1]], -n
            f.write(struct.pack('<12fH', *(n / (np.linalg.norm(n) + 1e-12)), *p.ravel(), 0))


def box_inertia(pts, mass):
    """COM and diagonal inertia of the solid box spanning pts (axis-aligned, body frame)."""
    lo, hi = pts.min(0), pts.max(0)
    d = hi - lo
    return (lo + hi) / 2, mass / 12 * np.array([d[1] ** 2 + d[2] ** 2, d[0] ** 2 + d[2] ** 2, d[0] ** 2 + d[1] ** 2])


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fmt(v):
    return ' '.join(f'{x:.6g}' for x in v)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--source', type=Path, default=ROOT / 'artifacts/robot/model/ape0-main')
    ap.add_argument('--out', type=Path, default=ROOT / 'artifacts/robot/model/ape0-chimp')
    a = ap.parse_args()
    C = CHIMP
    tree = ET.parse(a.source / 'ape0-rigid.xml')
    root = tree.getroot()
    bodies = {b.get('name'): b for b in root.iter('body')}
    kt, ks = C['thigh'] / -SRC['thigh_z'], C['shin'] / -SRC['shin_z']
    ku = (C['upper'] + .008) / -SRC['arm_z']  # the shoulder roll link sits 8 mm above the shoulder pitch axis
    dtrunk = C['trunk'] - SRC['trunk']
    pos = lambda b: np.array([float(x) for x in bodies[b].get('pos').split()])
    setpos = lambda b, p: bodies[b].set('pos', fmt(p))
    for S in 'RL':
        p = pos(f'{S}_roll_link'); setpos(f'{S}_roll_link', [p[0] * kt, p[1], p[2] * kt])
        p = pos(f'{S}_shin'); setpos(f'{S}_shin', [p[0] * kt, p[1], p[2] * kt])
        p = pos(f'{S}_ankle_pitch'); setpos(f'{S}_ankle_pitch', [0., p[1], -C['shin']])
        p = pos(f'{S}_foot'); setpos(f'{S}_foot', [0., p[1], -ROLL_DROP])
        p = pos(f'{S}_shoulder_pitch_link'); setpos(f'{S}_shoulder_pitch_link', [p[0], p[1], p[2] + dtrunk])
        p = pos(f'{S}_upper_arm'); setpos(f'{S}_upper_arm', [p[0], p[1], p[2] * ku])
        p = pos(f'{S}_forearm'); setpos(f'{S}_forearm', [p[0], p[1], p[2] * ku])
    p = pos('neck_yaw'); setpos('neck_yaw', [p[0], p[1], p[2] + dtrunk])
    sole_z = -(C['ankle_h'] - ROLL_DROP)  # in the foot frame
    shapes = {'torso': [box([-.045, -.06, -.05], [.045, .06, .052 + dtrunk + .01])],
              'head': [ball([0, .014, C['neck'] + C['head_r'] - .062], C['head_r'])]}
    for S in 'RL':
        shapes[f'{S}_roll_link'] = [rod([0, 0, 0], pos(f'{S}_shin'), *HALF['thigh'])]
        shapes[f'{S}_shin'] = [rod([0, 0, 0], pos(f'{S}_ankle_pitch'), *HALF['shin'])]
        shapes[f'{S}_foot'] = [box([-C['heel'], -HALF['foot_y'], sole_z], [C['toe'], HALF['foot_y'], sole_z + SOLE_T])]
        shapes[f'{S}_upper_arm'] = [rod([0, 0, 0], pos(f'{S}_forearm'), *HALF['upper'])]
        f = HALF['fist']
        shapes[f'{S}_forearm'] = [rod([0, 0, 0], [0, 0, -C['fore']], *HALF['fore']),
                                  box([-f, -f, -C['fore'] - C['hand']], [f, f, -C['fore']])]  # the folded hand
    out = a.out
    (out / 'meshes').mkdir(parents=True, exist_ok=True)
    for old in (out / 'meshes').glob('*.stl'):
        old.unlink()
    asset = root.find('asset')
    for m in list(asset):
        if m.tag == 'mesh':
            asset.remove(m)
    for b in root.iter('body'):
        for g in [g for g in b.findall('geom')]:
            b.remove(g)
        name = b.get('name')
        if name not in shapes:
            continue
        inert = b.find('inertial')
        mass = float(inert.get('mass'))
        coms, Is, vols = [], [], []
        for i, pts in enumerate(shapes[name]):
            mesh = f'c_{name}_{i:02d}'
            write_stl(out / 'meshes' / f'{mesh}.stl', pts)
            ET.SubElement(asset, 'mesh', name=mesh, file=f'meshes/{mesh}.stl')
            ET.SubElement(b, 'geom', name=f'{name}_visual_{i}', type='mesh', mesh=mesh, contype='0', conaffinity='0', group='1',
                          density='0', rgba='.82 .78 .7 1')
            ET.SubElement(b, 'geom', name=f'collision_{name}_{i}', type='mesh', mesh=mesh, group='3', density='0',
                          rgba='.5 .6 .8 .3')
            vols.append(np.prod(pts.max(0) - pts.min(0)))
        w = np.array(vols) / sum(vols)
        for i, pts in enumerate(shapes[name]):
            c, I = box_inertia(pts, mass * w[i])
            coms.append(c), Is.append(I)
        com = sum(wi * c for wi, c in zip(w, coms))
        I = sum(Ii + mass * wi * (np.sum((c - com) ** 2) - (c - com) ** 2) for Ii, wi, c in zip(Is, w, coms))
        for k in ('fullinertia', 'diaginertia'):
            inert.attrib.pop(k, None)
        inert.set('pos', fmt(com))
        inert.set('diaginertia', fmt(I))
        # move the geoms right after the inertial/joints, as MJCF lists them
    # a chimp folds its thigh against the belly (hip flexion 145 deg): the thigh may meet the trunk without contact
    contact = root.find('contact')
    for S in 'RL':
        ET.SubElement(contact, 'exclude', body1=f'{S}_roll_link', body2='torso')
    # ranges
    for j in root.iter('joint'):
        n = j.get('name', '')
        for k, (lo, hi) in RANGES_DEG.items():
            if n in (f'R_{k}', f'L_{k}'):
                j.set('range', f'{math.radians(lo):.8f} {math.radians(hi):.8f}')
    # sites on the new sole
    for s in root.iter('site'):
        n = s.get('name', '')
        p = np.array([float(x) for x in s.get('pos').split()])
        if n.endswith('toe_lateral_contact'):
            s.set('pos', fmt([.85 * C['toe'], p[1], sole_z + .0035]))
        elif n.endswith('heel_lateral_contact'):
            s.set('pos', fmt([-.85 * C['heel'], p[1], sole_z + .0035]))
        elif n.endswith('mid_medial_contact'):
            s.set('pos', fmt([(C['toe'] - C['heel']) / 2, p[1], sole_z + .0035]))
        elif n.endswith('sole_contact_frame'):
            s.set('pos', fmt([(C['toe'] - C['heel']) / 2, p[1], sole_z]))
        elif n == 'foot_adc_board':
            pass
    root.set('model', 'ape0_chimp')
    xml = out / 'ape0-rigid.xml'
    tree.write(xml, encoding='utf-8', xml_declaration=True)
    # neutral height: soles on the floor in the zero pose
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    low = min(d.geom_xpos[g][2] + (m.mesh_vert[m.mesh_vertadr[m.geom_dataid[g]]:][:m.mesh_vertnum[m.geom_dataid[g]]]
                                   @ d.geom_xmat[g].reshape(3, 3).T)[:, 2].min()
              for g in range(m.ngeom) if m.geom_group[g] == 3)
    z0 = float(d.xpos[1][2] - low)
    bodies['torso'].set('pos', fmt([0, 0, z0]))
    for k in root.iter('key'):
        q = k.get('qpos')
        if q:
            v = q.split(); v[2] = f'{z0:.6g}'; k.set('qpos', ' '.join(v))
    tree.write(xml, encoding='utf-8', xml_declaration=True)
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    top = max(d.geom_xpos[g][2] + (m.mesh_vert[m.mesh_vertadr[m.geom_dataid[g]]:][:m.mesh_vertnum[m.geom_dataid[g]]]
                                   @ d.geom_xmat[g].reshape(3, 3).T)[:, 2].max()
              for g in range(m.ngeom) if m.geom_group[g] == 3)
    # actuators.json: same axes with the chimp ranges
    acts = json.loads((a.source / 'actuators.json').read_text())
    for ax in acts['actuators']:
        for k, r in RANGES_DEG.items():
            if ax['joint'] in (f'R_{k}', f'L_{k}'):
                ax['source_axis']['range_deg'] = list(r)
    (out / 'actuators.json').write_text(json.dumps(acts, indent=1) + '\n')
    for f in ('sensors.json', 'timing.json'):
        (out / f).write_bytes((a.source / f).read_bytes())
    src = json.loads((a.source / 'model.json').read_text())
    info = dict(schema=src['schema'], name='ape0_chimp',
                generator=dict(path='robot/model/chimp/build.py', sha256=sha(Path(__file__))),
                source_model=dict(path=str(a.source.relative_to(ROOT)), sha256=sha(a.source / 'ape0-rigid.xml')),
                chimp_segments_m=C, ranges_deg=RANGES_DEG, ranges_from_model=True,
                frame=src['frame'], neutral_root_z_m=round(z0, 4), standing_height_m=round(float(top), 4),
                total_mass_kg=round(float(m.body_mass.sum()), 6), nq=m.nq, nv=m.nv, nu=m.nu,
                welded_joints=src.get('welded_joints', []), sites=src.get('sites', {}),
                collision='one convex box per segment (head: a sphere hull), no CAD; contact approximation',
                inertia='solid boxes at the source model segment masses',
                files={n: sha(out / n) for n in ('ape0-rigid.xml', 'actuators.json', 'sensors.json', 'timing.json')})
    (out / 'model.json').write_text(json.dumps(info, indent=1) + '\n')
    print(f'{out}: standing {top:.3f} m, neutral root z {z0:.3f} m, mass {m.body_mass.sum():.3f} kg, {m.ngeom} geoms')


if __name__ == '__main__':
    main()
