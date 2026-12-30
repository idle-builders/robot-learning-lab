"""APE0 simulation model generated from a body manifest: native MJCF (`ape0-rigid.xml`), a URDF (`ape0.urdf`) and the
contract files the plant boundary reads (`actuators.json`, `sensors.json`, `timing.json`), in one folder.

    .venv/bin/python -B robot/model/ape0/build.py --manifest PATH [--body-root DIR] --out artifacts/robot/model/ape0-rs05-legs

Inputs, all read, none edited:
- the body manifest (its `parts`: owning link, mesh, mass; its `joints`: CAD origin, axis, range), resolved with the part
  meshes under --body-root (the checkout that built the manifest), this checkout, or the local blob index;
- the controller interface of today's model (artifacts/robot/model/timestep: R3 `actuators.json`, `sensors.json`,
  `timing.json`, `cove50-rigid.xml`): which joints are actuated and in what order, the motor slots (`c047` / `xm335`) the
  plant's per-joint allocation replaces, sensor names and kinds. Same names and order, so a policy for one runs on the
  other and every plant, trainer and evaluator reads either folder.

What the model takes from where:
- links, joint frames, axes and ranges: the manifest's joints (CAD mm -> model m, model x = -CAD y, y = CAD x, z up,
  frames.json); joints the interface does not actuate (the fingers) are welded and their links merged into the parent;
- mass: each part's manifest mass_kg (the body's own measured masses: printed parts from solid volume x material
  density, bought parts from their catalogue); a part without one gets an explicit estimate (CATALOGUE below, else
  the R3 builder's material-density rule, robot/model/build/collect.py estimate_mass) and is listed per link in
  model.json as estimated;
- centre of mass and inertia: per part from its mesh (solid if watertight, else as a thin shell over its surface) scaled
  to that mass, summed per link;
- collision: V-HACD convex hulls of each link's merged part meshes (24 per link, 64 for the torso), as R3
  (robot/model/build/collisions.py); geoms `collision_<link>_<i>`;
- sensors: R3's sensor sites moved with their parts (the part's bounds centre in this manifest minus in R3's), sole
  contact frames at the centre of each foot's lowest 2 mm.

Writes model.json: inputs with sha256, per-link mass (declared / estimated) with every estimated part and its basis,
the neutral standing root height, and the files with their sha256 (the boundary's contract check reads it).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
INTERFACE = ROOT / 'artifacts/robot/model/timestep'
R_MODEL_CAD = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])  # frames.json: model x = -CAD y, y = CAD x
TORSO_ORIGIN_MM = np.array([0., 0., 300.])  # R3 base_link: CAD [0, 0, 300] mm
HULLS = dict(torso=64)  # V-HACD hulls per link, as R3; default 24
DEFAULT_HULLS = 24
VISUAL_FACES = 60000  # per link, visual mesh only
# Masses for parts the manifest leaves without one. Each cites where the figure is recorded in this repository.
CATALOGUE = (
    (lambda p: p['role'] == 'battery_cell', .071,
     'Molicel INR-21700-P50B, robot/electronics/power/battery.json maximum_cell_mass_g 639 for 9 cells'),
    (lambda p: 'XM335' in p['name'] and p['role'] == 'motor', .027,
     'ROBOTIS XM335-T323-T 27 g, R3 actuators.json models.xm335.mass_kg (ROBOTIS e-manual)'),
    (lambda p: p.get('rs05_kind') == 'actuator_output' or p['role'] in (
        'output', 'output_horn', 'servo_output_shaft', 'purchased_servo_output_family_reference'), 0.,
     'rotating member of a bought actuator: inside its catalogue mass, which the actuator body carries'),
    (lambda p: not p.get('mesh'), 0., 'no geometry: torsion springs and line in the hand, below 1 g each (not weighed)'),
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=1) + '\n')


def _estimate_mass():
    spec = importlib.util.spec_from_file_location('r3_collect', ROOT / 'robot/model/build/collect.py')
    sys.path.insert(0, str(ROOT / 'robot/model/build'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.estimate_mass


class Files:
    """A manifest path resolved the way the body tools find it: the checkout that built the manifest, this checkout,
    then the local blob index (materialized into this checkout)."""

    def __init__(self, body_root):
        self.roots = [Path(body_root).resolve()] if body_root else []
        self.roots.append(ROOT)

    def path(self, rel):
        for r in self.roots:
            if (r / rel).is_file():
                return r / rel
        from infra.storage.blob_store import ensure
        p = Path(ensure(ROOT / rel))
        if not p.is_file():
            raise FileNotFoundError(rel)
        return p

    def mesh(self, part):
        p = self.path(part['mesh'])
        if p.suffix == '.npz':
            z = np.load(p)
            m = trimesh.Trimesh(z['vertices'], z['faces'], process=False)
        else:
            m = trimesh.load(p, force='mesh', process=False)
        scale = 1e-3 if part.get('mesh_units', 'mm') == 'mm' else 1.
        m.apply_scale(scale)
        return m, p


def to_model(p_cad_m):
    """CAD metres (world, neutral) -> model metres relative to the torso origin."""
    return (np.asarray(p_cad_m) - TORSO_ORIGIN_MM * 1e-3) @ R_MODEL_CAD.T


def mass_props(mesh, mass):
    """(com, inertia about com) in the mesh frame for `mass` spread over the mesh: solid when watertight, else a thin
    shell over its surface (area-weighted triangles)."""
    if mass <= 0:
        return np.zeros(3), np.zeros((3, 3)), 'none'
    if mesh.is_watertight and mesh.volume > 1e-12:
        return np.asarray(mesh.center_mass), np.asarray(mesh.moment_inertia) * mass / mesh.volume, 'solid'
    tri = mesh.triangles
    area = mesh.area_faces
    if area.sum() <= 0:
        c = mesh.bounds.mean(0)
        return c, np.zeros((3, 3)), 'point'
    w = area / area.sum() * mass
    # each triangle as three point masses at its vertex midpoints (exact second moment of a uniform triangle)
    mids = np.concatenate([(tri[:, 0] + tri[:, 1]) / 2, (tri[:, 1] + tri[:, 2]) / 2, (tri[:, 2] + tri[:, 0]) / 2])
    wm = np.tile(w / 3, 3)
    c = wm @ mids / mass
    r = mids - c
    inertia = (np.einsum('i,i', wm, (r * r).sum(1)) * np.eye(3) - np.einsum('i,ij,ik->jk', wm, r, r))
    return c, inertia, 'shell'


def shift(inertia, mass, d):
    """Parallel axis: inertia about the com -> about a point at -d from the com (d = com - point)."""
    return inertia + mass * (d @ d * np.eye(3) - np.outer(d, d))


def decompose(mesh, hulls, cache):
    """V-HACD hulls of `mesh` (R3's parameters), cached by mesh bytes and parameters."""
    import vhacdx
    key = hashlib.sha256(mesh.vertices.astype(np.float64).tobytes() + mesh.faces.astype(np.int64).tobytes()
                         + f'{hulls}'.encode()).hexdigest()[:24]
    f = cache / f'{key}.npz'
    if f.exists():
        z = np.load(f, allow_pickle=True)
        return [(v, fc) for v, fc in z['hulls']]
    if len(mesh.faces) > 100000:
        mesh = mesh.simplify_quadric_decimation(face_count=100000)
    centre, scale = mesh.bounds.mean(0), max(mesh.extents)
    faces = np.column_stack([np.full(len(mesh.faces), 3), mesh.faces]).ravel().astype(np.uint32)
    out = vhacdx.compute_vhacd(np.asarray((mesh.vertices - centre) / scale, np.float64), faces, maxConvexHulls=hulls,
        resolution=400000, minimumVolumePercentErrorAllowed=.5, maxRecursionDepth=10, shrinkWrap=True, fillMode='surface',
        maxNumVerticesPerCH=64, asyncACD=True)
    res = []
    for v, fc in out:
        try:
            h = trimesh.convex.convex_hull(v * scale + centre)
        except ZeroDivisionError:  # a hull on a line or a point (no area, no contact surface): left out
            continue
        if h.volume < 1e-12:  # a planar sliver: keep its footprint as a 0.1 mm prism, as R3
            c = h.vertices - h.vertices.mean(0)
            n = np.linalg.svd(c, full_matrices=False)[2][-1]
            h = trimesh.convex.convex_hull(np.r_[h.vertices + n * 5e-5, h.vertices - n * 5e-5])
        res.append((np.asarray(h.vertices), np.asarray(h.faces)))
    cache.mkdir(parents=True, exist_ok=True)
    arr = np.empty(len(res), dtype=object)
    arr[:] = res
    np.savez(f, hulls=arr)
    return res


def reduce(mesh, faces):
    """The mesh at about `faces` faces, for display. Where the quadric reduction stalls (finely filleted CAD meshes stop at 10-30 times the
    target), its vertices are merged on a grid of 0.3 mm, coarser until the mesh is at most twice the target."""
    out, cell = mesh.simplify_quadric_decimation(face_count=faces), 3e-4
    start = out
    while len(out.faces) > 2 * faces and cell < 5e-3:
        _, at = np.unique(np.floor(start.vertices / cell).astype(np.int64), axis=0, return_inverse=True)
        at = at.ravel()
        n = np.bincount(at)
        v = np.column_stack([np.bincount(at, start.vertices[:, k]) / n for k in range(3)])
        f = at[start.faces]
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
        f = f[np.unique(np.sort(f, axis=1), axis=0, return_index=True)[1]]
        out, cell = trimesh.Trimesh(v, f, process=False), cell * 1.4
    return out


def fmt(v, digits=9):
    return ' '.join(f'{float(x):.{digits}g}' for x in np.ravel(v))


def build(args):
    files = Files(args.body_root)
    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text())
    out = Path(args.out)
    (out / 'meshes').mkdir(parents=True, exist_ok=True)
    cache = ROOT / '.cache/work/ape0-model/vhacd'
    estimate_mass = _estimate_mass()
    interface = {n: json.loads((INTERFACE / n).read_text()) for n in ('actuators.json', 'sensors.json', 'timing.json')}
    r3_xml = ET.parse(INTERFACE / 'cove50-rigid.xml').getroot()
    actuated = [a['joint'] for a in interface['actuators.json']['actuators']]

    # ---- kinematic tree: actuated joints keep their child link, others weld into their parent
    joints = {j['name']: j for j in manifest['joints']}
    missing = [n for n in actuated if n not in joints]
    if missing:
        raise ValueError(f'manifest lacks interface joints {missing}')
    parent_of = {j['child']: j['parent'] for j in manifest['joints']}
    joint_of = {j['child']: j for j in manifest['joints']}
    root = manifest['root_link']

    def body_link(link):  # the link a manifest link's parts belong to in the model
        while link != root and joint_of[link]['name'] not in actuated:
            link = parent_of[link]
        return link
    links = [root] + [joints[n]['child'] for n in actuated]
    welded = sorted(j['name'] for j in manifest['joints'] if j['name'] not in actuated)

    def origin_mm(link):
        return TORSO_ORIGIN_MM if link == root else np.asarray(joint_of[link]['origin_world_mm'], float)

    # ---- parts: mass, mass properties, meshes per model link
    rows = {l: [] for l in links}
    meshes = {l: [] for l in links}
    inputs = {}
    for p in manifest['parts']:
        link = body_link(p['owning_link'])
        mass, basis, kind = p.get('mass_kg'), p.get('mass_basis') or 'manifest mass_kg', 'declared'
        mesh = None
        if p.get('mesh'):
            mesh, mpath = files.mesh(p)
            inputs[p['mesh']] = str(mpath)
        if mass is None:
            rule = next((r for r in CATALOGUE if r[0](p)), None)
            if rule:
                mass, basis, kind = rule[1], rule[2], 'catalogue'
            else:
                vol = abs(mesh.volume) if mesh.is_watertight else float(mesh.convex_hull.volume)
                mass, _, basis, _ = estimate_mass(p, vol)
                basis, kind = f'{basis} (R3 builder rule; {"solid" if mesh.is_watertight else "convex hull"} volume)', 'estimate'
        mass = float(mass)
        if mesh is not None:
            meshes[link].append(mesh)
            com, inertia, how = mass_props(mesh, mass)
        else:
            com, inertia, how = origin_mm(link) * 1e-3, np.zeros((3, 3)), 'none'
        rows[link].append(dict(name=p['name'], role=p['role'], source_link=p['owning_link'], mass_kg=mass, kind=kind,
                               basis=basis, com_cad_m=com, inertia_cad=inertia, distribution=how))

    # ---- per link inertial in the model frame about the link origin's com
    inertial, table = {}, {}
    for l in links:
        M = sum(r['mass_kg'] for r in rows[l])
        com_cad = sum(r['mass_kg'] * r['com_cad_m'] for r in rows[l]) / M
        I = sum(shift(r['inertia_cad'], r['mass_kg'], r['com_cad_m'] - com_cad) for r in rows[l])
        I_model = R_MODEL_CAD @ I @ R_MODEL_CAD.T
        com_link = (com_cad - origin_mm(l) * 1e-3) @ R_MODEL_CAD.T
        ev = np.linalg.eigvalsh(I_model)
        if ev.min() <= 0 or ev.max() > ev.sum() - ev.max() + 1e-12:
            raise ValueError(f'{l}: inertia not physical {ev}')
        inertial[l] = (M, com_link, I_model)
        declared = sum(r['mass_kg'] for r in rows[l] if r['kind'] == 'declared')
        table[l] = dict(mass_kg=round(M, 6), declared_kg=round(declared, 6), estimated_kg=round(M - declared, 6),
            com_link_m=np.round(com_link, 6).tolist(), parts=len(rows[l]),
            merged_links=sorted({r['source_link'] for r in rows[l]} - {l}),
            estimated=[dict(part=r['name'], role=r['role'], mass_g=round(r['mass_kg'] * 1e3, 2), kind=r['kind'], basis=r['basis'])
                       for r in rows[l] if r['kind'] != 'declared' and r['mass_kg'] > 0])

    # ---- collision hulls and one visual mesh per link, in link-local model coordinates
    def local(mesh, l):
        m = mesh.copy()
        m.vertices = to_model(np.asarray(m.vertices)) - to_model(origin_mm(l) * 1e-3)
        return m
    geoms, files_out = {}, {}
    for l in links:
        merged = trimesh.util.concatenate([local(m, l) for m in meshes[l]])
        hulls = decompose(merged, HULLS.get(l, DEFAULT_HULLS), cache)
        names = []
        for i, (v, f) in enumerate(hulls):
            name = f'c_{l}_{i:02d}'
            path = out / 'meshes' / f'{name}.stl'
            trimesh.Trimesh(v, f, process=False).export(path)
            names.append(name)
        # Visual only: each part reduced on its own (reducing the merged link shreds its many separate pieces).
        total = sum(len(m.faces) for m in meshes[l])
        ratio = min(1., VISUAL_FACES / max(total, 1))
        parts = [local(m, l) for m in meshes[l]]
        parts = [p if ratio == 1. or len(p.faces) < 400 else reduce(p, max(200, int(len(p.faces) * ratio))) for p in parts]
        trimesh.util.concatenate(parts).export(out / 'meshes' / f'v_{l}.stl')
        geoms[l] = names
        table[l]['collision_hulls'] = len(names)

    # ---- sensor sites: R3's sites moved with their parts
    r3_cad = json.loads((ROOT / json.loads((INTERFACE / 'frames.json').read_text())['selected_CAD']['path']).read_text())
    r3_bounds = {p['name']: np.asarray(p['bounds_mm']).mean(0) for p in r3_cad['parts'] if p.get('bounds_mm')}
    now_bounds = {p['name']: np.asarray(p['bounds_mm']).mean(0) for p in manifest['parts'] if p.get('bounds_mm')}
    sensors = json.loads(json.dumps(interface['sensors.json']))
    site_notes = {}
    for s in sensors['sensors']:
        link = s['owning_link']
        part = s.get('part_name')
        if s['kind'] == 'contact_frame':
            side = link[0]
            pts = np.concatenate([np.asarray(m.vertices) for m in meshes[link]]) * 1e3
            low = pts[pts[:, 2] < pts[:, 2].min() + 2.]
            o = np.r_[low[:, :2].mean(0), pts[:, 2].min()]
            how = 'centre of the foot parts\' lowest 2 mm'
        elif part in r3_bounds and part in now_bounds:
            o = np.asarray(s['origin_CAD_mm']) + now_bounds[part] - r3_bounds[part]
            how = f'R3 site moved with {part} ({np.round(now_bounds[part] - r3_bounds[part], 2).tolist()} mm)'
        else:
            o = np.asarray(s['origin_CAD_mm'])
            how = 'R3 site kept: part not in both manifests'
        s['origin_CAD_mm'] = np.round(o, 4).tolist()
        s['origin_link_m'] = np.round((o - origin_mm(link)) * 1e-3 @ R_MODEL_CAD.T, 7).tolist()
        site_notes[s['name']] = how
    sensors['schema'] = 'ape0.sensors.v1'
    sensors['generated_by'] = 'robot/model/ape0/build.py (R3 sensors moved with their parts)'

    # ---- standing height: the lowest foot point on the floor
    sole_z = min(np.asarray(m.vertices)[:, 2].min() for l in ('R_foot', 'L_foot') for m in meshes[l])
    root_z = round(float(TORSO_ORIGIN_MM[2] * 1e-3 - sole_z), 5)

    # ---- actuators.json: R3 contract, this body's joint frames and ranges, and its motors
    actuators = json.loads(json.dumps(interface['actuators.json']))
    motor_parts = {}
    for p in manifest['parts']:
        if p['role'] in ('motor', 'actuator', 'purchased_servo_case_family_reference') and p.get('mass_kg') is not None:
            motor_parts.setdefault(body_link(p['owning_link']), []).append(p['name'])
    for a in actuators['actuators']:
        j = joints[a['joint']]
        a['source_axis'].update(parent=j['parent'], child=j['child'], origin_world_mm=j['origin_world_mm'],
            axis_world_neutral=j['axis_world_neutral'], range_deg=j['range_deg'])
        a['simulation_axis_model'] = np.round(R_MODEL_CAD @ np.asarray(j['axis_world_neutral'], float), 9).tolist()
    actuators['schema'] = 'ape0.actuators.v1'
    actuators['masses_include_actuators'] = True
    actuators['note'] = ('Motor slots (`model`: c047 / xm335) are R3 interface slots the plant\'s per-joint allocation fills '
        '(control/common/plant/dynamics.py ALLOCATIONS); every actuator\'s mass is already in its link (model.json), so a '
        'trainer adds none. Joint frames and ranges are this body\'s manifest joints.')

    # ---- MJCF
    order = links  # root first, then interface order (parents precede children in R3's order)
    child_bodies = {l: [] for l in links}
    for l in links[1:]:
        child_bodies[body_link(parent_of[l])].append(l)
    mj = ET.Element('mujoco', model=args.name)
    ET.SubElement(mj, 'compiler', angle='radian', inertiafromgeom='false', autolimits='true', fusestatic='false')
    ET.SubElement(mj, 'size', nuser_actuator='4')
    opt = r3_xml.find('option')
    ET.SubElement(mj, 'option', dict(opt.attrib))
    vis = ET.SubElement(mj, 'visual')
    ET.SubElement(vis, 'global', offwidth='1280', offheight='960')
    ET.SubElement(vis, 'map', znear='.01', zfar='20')
    asset = ET.SubElement(mj, 'asset')
    for l in links:
        ET.SubElement(asset, 'mesh', name=f'v_{l}', file=f'meshes/v_{l}.stl')
        for g in geoms[l]:
            ET.SubElement(asset, 'mesh', name=g, file=f'meshes/{g}.stl')
    world = ET.SubElement(mj, 'worldbody')
    ET.SubElement(world, 'light', pos='1 -1 2', dir='-1 1 -2', diffuse='.8 .8 .8')
    floor = r3_xml.find('worldbody/geom')
    ET.SubElement(world, 'geom', dict(floor.attrib))
    sites_by_link = {}
    for s in sensors['sensors']:
        sites_by_link.setdefault(s['owning_link'], []).append(s)
    r3_sites = {s.get('name'): s for s in r3_xml.iter('site')}
    r3_joint = {j.get('name'): j for j in r3_xml.iter('joint')}

    def emit(parent_el, l):
        pos = np.zeros(3) if l == root else to_model(origin_mm(l) * 1e-3) - to_model(origin_mm(body_link(parent_of[l])) * 1e-3)
        b = ET.SubElement(parent_el, 'body', name=l, pos=fmt(np.round(pos, 9) if l != root else [0, 0, root_z]))
        M, com, I = inertial[l]
        ET.SubElement(b, 'inertial', pos=fmt(com), mass=f'{M:.9g}', fullinertia=fmt([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]))
        if l == root:
            ET.SubElement(b, 'freejoint', name='root')
        else:
            j = joint_of[l]
            r3 = r3_joint[j['name']]
            lo, hi = (math.radians(x) for x in j['range_deg'])
            ET.SubElement(b, 'joint', name=j['name'], type='hinge', axis=fmt(R_MODEL_CAD @ np.asarray(j['axis_world_neutral'], float)),
                range=f'{lo:.9g} {hi:.9g}', limited='true', damping=r3.get('damping'), armature=r3.get('armature'))
        ET.SubElement(b, 'geom', name=f'{l}_visual', type='mesh', mesh=f'v_{l}', contype='0', conaffinity='0', group='1',
                      density='0', rgba='.82 .78 .7 1')
        for i, g in enumerate(geoms[l]):
            ET.SubElement(b, 'geom', name=f'collision_{l}_{i}', type='mesh', mesh=g, group='3', density='0', rgba='.5 .6 .8 .3')
        for s in sites_by_link.get(l, []):
            r3 = r3_sites[s['name']]
            ET.SubElement(b, 'site', name=s['name'], pos=fmt(s['origin_link_m']), quat=r3.get('quat'), size='.002',
                          rgba='0 .7 .8 .7', group='4')
        for c in child_bodies[l]:
            emit(b, c)
    emit(world, root)
    ET.SubElement(mj, 'tendon')
    contact = ET.SubElement(mj, 'contact')
    for l in links[1:]:  # each link with its parent and grandparent, as R3
        p = body_link(parent_of[l])
        ET.SubElement(contact, 'exclude', body1=l, body2=p)
        if p != root:
            ET.SubElement(contact, 'exclude', body1=l, body2=body_link(parent_of[p]))
    act = ET.SubElement(mj, 'actuator')
    for a in r3_xml.find('actuator'):
        ET.SubElement(act, a.tag, dict(a.attrib))
    sens = ET.SubElement(mj, 'sensor')
    for s in r3_xml.find('sensor'):
        ET.SubElement(sens, s.tag, dict(s.attrib))
    ET.indent(mj)
    xml_path = out / 'ape0-rigid.xml'
    ET.ElementTree(mj).write(xml_path, encoding='utf-8', xml_declaration=True)

    # ---- URDF (portable rigid reference; same links, inertials, joints and meshes)
    ur = ET.Element('robot', name=args.name)
    for l in links:
        M, com, I = inertial[l]
        le = ET.SubElement(ur, 'link', name=l)
        ine = ET.SubElement(le, 'inertial')
        ET.SubElement(ine, 'origin', xyz=fmt(com), rpy='0 0 0')
        ET.SubElement(ine, 'mass', value=f'{M:.9g}')
        ET.SubElement(ine, 'inertia', ixx=f'{I[0, 0]:.9g}', iyy=f'{I[1, 1]:.9g}', izz=f'{I[2, 2]:.9g}', ixy=f'{I[0, 1]:.9g}',
                      ixz=f'{I[0, 2]:.9g}', iyz=f'{I[1, 2]:.9g}')
        v = ET.SubElement(le, 'visual')
        ET.SubElement(ET.SubElement(v, 'geometry'), 'mesh', filename=f'meshes/v_{l}.stl')
        for g in geoms[l]:
            c = ET.SubElement(le, 'collision')
            ET.SubElement(ET.SubElement(c, 'geometry'), 'mesh', filename=f'meshes/{g}.stl')
    for l in links[1:]:
        j = joint_of[l]
        p = body_link(parent_of[l])
        je = ET.SubElement(ur, 'joint', name=j['name'], type='revolute')
        ET.SubElement(je, 'parent', link=p)
        ET.SubElement(je, 'child', link=l)
        ET.SubElement(je, 'origin', xyz=fmt(to_model(origin_mm(l) * 1e-3) - to_model(origin_mm(p) * 1e-3)), rpy='0 0 0')
        ET.SubElement(je, 'axis', xyz=fmt(R_MODEL_CAD @ np.asarray(j['axis_world_neutral'], float)))
        lo, hi = (math.radians(x) for x in j['range_deg'])
        a = next(x for x in actuators['actuators'] if x['joint'] == j['name'])
        r3a = next(x for x in r3_xml.find('actuator') if x.get('joint') == j['name'])
        ET.SubElement(je, 'limit', lower=f'{lo:.9g}', upper=f'{hi:.9g}', effort=r3a.get('ctrlrange').split()[1],
                      velocity='10')
    ET.indent(ur)
    ET.ElementTree(ur).write(out / 'ape0.urdf', encoding='utf-8', xml_declaration=True)

    write_json(out / 'actuators.json', actuators)
    write_json(out / 'sensors.json', sensors)
    timing = dict(interface['timing.json'], schema='ape0.timing.v1')
    write_json(out / 'timing.json', timing)

    # ---- check: compile, masses as tabled
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    total = math.fsum(mass for mass, _, _ in inertial.values())
    if abs(m.body_subtreemass[1] - total) > 1e-6:
        raise ValueError('compiled mass differs from the assembled link masses')
    source_joints = [j.get('name') for j in r3_xml.findall('worldbody//joint')]
    source_actuators = [a.get('name') for a in r3_xml.find('actuator')]
    if ([m.joint(i).name for i in range(1, m.njnt)] != source_joints
            or [m.actuator(i).name for i in range(m.nu)] != source_actuators):
        raise ValueError('generated joint or actuator order differs from the R3 controller interface')
    declared_manifest = sum(p['mass_kg'] for p in manifest['parts'] if p.get('mass_kg') is not None)
    record = dict(schema='ape0.model.v1', name=args.name,
        generator=dict(path='robot/model/ape0/build.py', sha256=sha(__file__)),
        manifest=dict(path=str(args.manifest_label or manifest_path), sha256=sha(manifest_path), study_id=manifest.get('study_id'),
                      schema=manifest.get('schema')),
        interface=dict(path=str(INTERFACE.relative_to(ROOT)), files={n: sha(INTERFACE / n) for n in
                       ('actuators.json', 'sensors.json', 'timing.json', 'cove50-rigid.xml')}),
        frame='p_model = R_model_CAD @ (p_CAD - [0, 0, 300] mm); R_model_CAD = [[0,-1,0],[1,0,0],[0,0,1]] (R3 frames.json)',
        neutral_root_z_m=root_z, total_mass_kg=round(total, 6), manifest_declared_mass_kg=round(declared_manifest, 6),
        estimated_mass_kg=round(total - declared_manifest, 6), nq=int(m.nq), nv=int(m.nv), nu=int(m.nu),
        welded_joints=welded, links=table, sites=site_notes,
        collision='V-HACD per link (24 hulls, torso 64), surface fill, as R3; contact approximation, no clearance claim',
        inertia='per part from its mesh scaled to its mass: solid when watertight, else a thin shell over its surface',
        files={n: sha(out / n) for n in ('ape0-rigid.xml', 'ape0.urdf', 'actuators.json', 'sensors.json', 'timing.json')})
    write_json(out / 'model.json', record)
    print(f'{xml_path}: nq {m.nq} nv {m.nv} nu {m.nu}, {total:.3f} kg ({declared_manifest:.3f} declared in the manifest), '
          f'standing root z {root_z} m')
    for l in links:
        t = table[l]
        print(f'  {l:24s} {t["mass_kg"] * 1e3:8.1f} g  declared {t["declared_kg"] * 1e3:7.1f}  estimated {t["estimated_kg"] * 1e3:6.1f}'
              f'  hulls {t["collision_hulls"]}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--manifest-label', help='repository path recorded for the manifest (default: as given)')
    ap.add_argument('--body-root', help='checkout that built the manifest (its part meshes resolve there first)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--name', default='ape0_rs05')
    build(ap.parse_args())


if __name__ == '__main__':
    main()
