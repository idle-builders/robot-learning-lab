"""Blender script: a rigged ape walks through a simple scene; writes the depth video and the exact joints for repaint.py.

    HOME=OUT sandbox-exec -f jail.sb Blender -b --factory-startup --disable-autoexec -P ape_scene.py -- \
        --source gorilla.glb --action loopWalk [--body chimp.glb --bones chimp] --out DIR

Without --body the source ape is shown. With it, the source's movement is put on the other body: every limb segment takes
the source's direction, each body keeps its own segment lengths, the trunk pitches until hands and feet share the ground.
Forward speed is read off the planted feet. Joints are bone positions in the posed skeleton, in metres-like body units and pixels.
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

FPS, N, W, H = 16, 81, 832, 480
JOINTS = 'neck head l_shoulder l_elbow l_wrist l_hand r_shoulder r_elbow r_wrist r_hand l_hip l_knee l_ankle l_toe r_hip r_knee r_ankle r_toe'.split()
MAPS = {  # joint -> bone name without its trailing number; the joint is the bone's head
    'gorilla': dict(neck='Neck', head='Head', l_shoulder='LeftArm', l_elbow='LeftForeArm', l_wrist='LeftHand', l_hand='Left__Finger',
                    r_shoulder='RightArm', r_elbow='RightForeArm', r_wrist='RightHand', r_hand='Rhit_Finger', l_hip='LeftUpLeg', l_knee='LeftLeg',
                    l_ankle='LeftFoot', l_toe='LeftToeBase', r_hip='RightUpLeg', r_knee='RightLeg', r_ankle='RightFoot', r_toe='RightToeBase',
                    pelvis='Hips', spine=['Spine'], chest='Spine1'),
    'chimp': dict(neck='neck_J', head='head_J', l_shoulder='L_shoulder_J', l_elbow='L_elbow_J', l_wrist='L_wrist_J', l_hand=None,
                  r_shoulder='R_shoulder_J', r_elbow='R_elbow_J', r_wrist='R_wrist_J', r_hand=None, l_hip='L_hip_J', l_knee='L_kneel_J',
                  l_ankle='L_ankle_J', l_toe='L_toe_J', r_hip='R_hip_J', r_knee='R_kneel_J', r_ankle='R_ankle_J', r_toe='R_toe_J',
                  pelvis='COG_J', spine=['waist_J', 'chest_lo_J'], chest='chest_hi_J'),
    'slim': dict(neck='mixamorig:Neck', head='mixamorig:Head', l_shoulder='mixamorig:LeftArm', l_elbow='mixamorig:LeftForeArm',
                 l_wrist='mixamorig:LeftHand', l_hand='mixamorig:LeftHandMiddle1', r_shoulder='mixamorig:RightArm', r_elbow='mixamorig:RightForeArm',
                 r_wrist='mixamorig:RightHand', r_hand='mixamorig:RightHandMiddle1', l_hip='mixamorig:LeftUpLeg', l_knee='mixamorig:LeftLeg',
                 l_ankle='mixamorig:LeftFoot', l_toe='mixamorig:LeftToeBase', r_hip='mixamorig:RightUpLeg', r_knee='mixamorig:RightLeg',
                 r_ankle='mixamorig:RightFoot', r_toe='mixamorig:RightToeBase', pelvis='mixamorig:Hips',
                 spine=['mixamorig:Spine', 'mixamorig:Spine1'], chest='mixamorig:Spine2')}
# stand-in body: how far the coat stands off the skin per bone, in body heights
COAT = dict(pelvis=.05, spine=.04, chest=.04, neck=.035, head=.006, shoulder=.05, elbow=.042, wrist=.012, hip=.065, knee=.035, ankle=.004, toe=0.)
CHAINS = [(f'{s}_{a}', f'{s}_{b}') for s in 'lr' for a, b in (('shoulder', 'elbow'), ('elbow', 'wrist'), ('wrist', 'hand'), ('hip', 'knee'), ('knee', 'ankle'), ('ankle', 'toe'))]


class Ape:
    def __init__(self, path, kind):
        old = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=str(path))
        new = [o for o in bpy.data.objects if o not in old]
        for o in [o for o in new if o.name.startswith('Icosphere')]:
            new.remove(o)
            bpy.data.objects.remove(o)
        self.arm = next(o for o in new if o.type == 'ARMATURE')
        self.meshes = [o for o in new if o.type == 'MESH']
        strip = {b.name.rsplit('_', 1)[0]: b.name for b in self.arm.data.bones}
        self.map = {k: ([strip[x] for x in v] if isinstance(v, list) else v and strip[v]) for k, v in MAPS[kind].items()}
        self.tip = {}
        self.root = bpy.data.objects.new('root_' + kind, None)
        bpy.context.scene.collection.objects.link(self.root)
        top = self.arm
        while top.parent:
            top = top.parent
        for o in new:
            if o.parent is None:
                o.parent = self.root
        bpy.context.view_layer.update()

    def points(self):
        """Joint positions in the world for the current frame."""
        bpy.context.view_layer.update()
        m, pb, out = self.arm.matrix_world, self.arm.pose.bones, []
        for j in JOINTS:
            b = self.map[j]
            if b is None:  # no hand bone: 45 % of the forearm past the wrist, or the stand-in's knuckles
                s = j[0]
                w, e = pb[self.map[f'{s}_wrist']], pb[self.map[f'{s}_elbow']]
                rest = self.tip.get(s, (w.bone.head_local - e.bone.head_local) * .45)
                out.append(m @ (w.matrix @ w.bone.matrix_local.inverted() @ (w.bone.head_local + rest)))
            else:
                out.append(m @ pb[b].head)
        return np.array(out)

    def stand_in(self):
        """Plain body for the painter to dress: smooth, room for a coat, open fingers closed to a fist. Joints stay where they are."""
        rest = dict(zip(JOINTS, (Vector(q) for q in self.points())))
        size = np.ptp(self.verts()[:, 2])
        of = {b: (k, None) for k in ('pelvis', 'chest', 'neck', 'head') for b in [self.map[k]]}
        of.update({b: ('spine', None) for b in self.map['spine']})
        of.update({self.map[j]: (j[2:], j[0]) for j in JOINTS if j[1] == '_' and self.map[j]})

        def region(bone):  # helper bones belong to the nearest mapped bone above them
            while bone and bone.name not in of:
                bone = bone.parent
            return of[bone.name] if bone else ('pelvis', None)

        for o in self.meshes:
            M, bm = o.matrix_world, bmesh.new()
            bm.from_mesh(o.data)
            bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=size * 1e-4 / M.median_scale)  # seams of the skin picture
            names = [region(self.arm.data.bones.get(g.name)) for g in o.vertex_groups]
            deform = bm.verts.layers.deform.verify()
            share = [{names[g]: 0. for g in v[deform].keys()} for v in bm.verts]
            for v, d in zip(bm.verts, share):
                for g, w in v[deform].items():
                    d[names[g]] += w
            hands = {}
            for s in 'lr':
                w, e = rest[f'{s}_wrist'], rest[f'{s}_elbow']
                own = [v for v, d in zip(bm.verts, share) if d.get(('wrist', s), 0) > .5]
                if own:
                    x = (sum((M @ v.co for v in own), Vector()) / len(own) - w).normalized()  # the open hand hangs at an angle to the forearm
                    hands[s] = (w, x, (w - e).length, max((M @ v.co - w).dot(x) for v in own))
                    self.tip[s] = self.arm.matrix_world.to_3x3().inverted() @ (x * .36 * (w - e).length)
            for v, d in zip(bm.verts, share):
                for s, (w, x, fore, reach) in hands.items():
                    q = M @ v.co - w
                    along = q.dot(x)
                    if d.get(('wrist', s), 0) > .5 and along > 0:
                        v.co = M.inverted() @ (w + x * along * min(1, .42 * fore / reach) + (q - x * along) * .9)
            soft = [v for v, d in zip(bm.verts, share) if sum(w for (k, _), w in d.items() if k in ('head', 'ankle', 'toe')) < .5]
            for _ in range(2):
                bmesh.ops.smooth_vert(bm, verts=soft, factor=.5, use_axis_x=True, use_axis_y=True, use_axis_z=True)
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            bm.normal_update()
            push = [v.normal * sum(COAT[k] * w for (k, _), w in d.items()) * size / M.median_scale for v, d in zip(bm.verts, share)]
            for v, x in zip(bm.verts, push):
                v.co += x
            for _ in range(1):
                bmesh.ops.smooth_vert(bm, verts=soft, factor=.5, use_axis_x=True, use_axis_y=True, use_axis_z=True)
            bm.to_mesh(o.data)
            bm.free()

    def verts(self):
        dg = bpy.context.evaluated_depsgraph_get()
        out = []
        for o in self.meshes:
            e = o.evaluated_get(dg)
            me = e.to_mesh()
            a = np.empty(len(me.vertices) * 3)
            me.vertices.foreach_get('co', a)
            a = a.reshape(-1, 3)
            M = np.array(e.matrix_world)
            out.append(a @ M[:3, :3].T + M[:3, 3])
            e.to_mesh_clear()
        return np.concatenate(out)


def frame(x, z):
    z = z.normalized()
    y = z.cross(x).normalized()
    return Matrix((y.cross(z), y, z)).transposed()


def trunk(p):
    """Rotation frames of pelvis and chest: across the hips or shoulders, and from mid-hips to mid-shoulders."""
    v = {j: Vector(p[i]) for i, j in enumerate(JOINTS)}
    up = (v['l_shoulder'] + v['r_shoulder'] - v['l_hip'] - v['r_hip']) / 2
    return frame(v['l_hip'] - v['r_hip'], up), frame(v['l_shoulder'] - v['r_shoulder'], up), v


def pose_like(body, rest, src, pitch):
    """World rotation of every mapped bone away from its rest pose, written as local bone rotations."""
    a, b = trunk(rest), trunk(src)
    tilt = Matrix.Rotation(pitch, 3, 'X')
    dp, dc = (tilt @ b[0]) @ a[0].inverted(), (tilt @ b[1]) @ a[1].inverted()
    delta = {body.map['pelvis']: dp, body.map['chest']: dc}
    for k, s in enumerate(body.map['spine']):
        delta[s] = dp.to_quaternion().slerp(dc.to_quaternion(), (k + 1) / (len(body.map['spine']) + 1)).to_matrix()
    head0, head1 = a[2]['head'] - a[2]['neck'], b[2]['head'] - b[2]['neck']
    delta[body.map['neck']] = (dc @ head0).rotation_difference(head1).to_matrix() @ dc
    # the head keeps looking ahead: only half of the trunk's pitch reaches it
    delta[body.map['head']] = Quaternion().slerp(dc.to_quaternion(), .25).to_matrix()
    for p, c in CHAINS:
        up = {'shoulder': dc, 'hip': dp}.get(p[2:]) or delta[body.map[prev]]
        d0, d1 = a[2][c] - a[2][p], b[2][c] - b[2][p]
        delta[body.map[p]] = (up @ d0).rotation_difference(d1).to_matrix() @ up
        prev = p
    R = body.arm.matrix_world.to_3x3().normalized()
    world = {}
    for pb in body.arm.pose.bones:  # parents come first
        restm = pb.bone.matrix_local.to_3x3()
        parent = world[pb.parent.name] @ pb.parent.bone.matrix_local.to_3x3().inverted() @ restm if pb.parent else restm
        want = (R.inverted() @ delta[pb.name] @ R) @ restm if pb.name in delta else parent
        world[pb.name] = want
        pb.rotation_mode = 'QUATERNION'
        pb.rotation_quaternion = (parent.inverted() @ want).to_quaternion()
        pb.location, pb.scale = (0, 0, 0), (1, 1, 1)
    bpy.context.view_layer.update()


def emission(ape):
    """Red = 1 / distance along the view, green = 1 on the ape."""
    m = bpy.data.materials.new('depth')
    m.use_nodes = True
    t = m.node_tree
    t.nodes.clear()
    cam, inv, info, col, em, out = [t.nodes.new('ShaderNode' + k) for k in ('CameraData', 'Math', 'ObjectInfo', 'CombineColor', 'Emission', 'OutputMaterial')]
    inv.operation = 'DIVIDE'
    inv.inputs[0].default_value = 1
    t.links.new(cam.outputs['View Z Depth'], inv.inputs[1])
    t.links.new(inv.outputs[0], col.inputs[0])
    t.links.new(info.outputs['Object Index'], col.inputs[1])
    t.links.new(col.outputs[0], em.inputs[0])
    t.links.new(em.outputs[0], out.inputs[0])
    for o in bpy.data.objects:
        o.pass_index = 0
    for o in ape.meshes:
        o.pass_index = 1
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', required=True)
    ap.add_argument('--action', required=True)
    ap.add_argument('--body')
    ap.add_argument('--bones', choices=[k for k in MAPS if k != 'gorilla'])
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--yaw', type=float, default=20, help='camera turn from a pure side view, degrees, towards the front')
    ap.add_argument('--distance', type=float, default=3.6, help='camera distance; 2.7 lets the ape fill the picture')
    ap.add_argument('--stand-in', action='store_true', help='plain, thicker body with fists instead of the model\'s own surface')
    ap.add_argument('--bare', action='store_true', help='ground only, no stones or trunks')
    ap.add_argument('--photo', action='store_true', help='write photo.npy, the ape with its own skin in plain light, instead of depth and joints')
    a = ap.parse_args(sys.argv[sys.argv.index('--') + 1:])
    a.out.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    src = Ape(a.source, 'gorilla')
    act = bpy.data.actions[a.action]
    for t in list(src.arm.animation_data.nla_tracks):
        src.arm.animation_data.nla_tracks.remove(t)
    src.arm.animation_data.action = act
    if act.slots:
        src.arm.animation_data.action_slot = act.slots[0]
    f0, f1 = act.frame_range
    period = (f1 - f0) / sc.render.fps  # the importer writes keys at the scene rate
    n = 48  # samples of one cycle

    def at(k):
        f = f0 + (f1 - f0) * k / n
        sc.frame_set(int(f), subframe=f % 1)

    S = []
    for k in range(n):
        at(k)
        S.append(src.points())
    S = np.array(S)
    S -= S[:, [JOINTS.index('l_hip'), JOINTS.index('r_hip')]].mean(1, keepdims=True) * [1, 1, 0]  # walk on the spot

    ape = src
    if a.body:
        for o in src.meshes:
            o.hide_render = True
        ape = Ape(a.body, a.bones)
        ape.arm.animation_data_clear()
        for pb in ape.arm.pose.bones:
            pb.matrix_basis.identity()
        if a.stand_in:
            ape.stand_in()
        rest = ape.points()
    tips = [[JOINTS.index(f'{s}_{e}') for s in 'lr'] for e in ('hand', 'toe')]
    pitch = 0.

    def show(k):
        if a.body:
            pose_like(ape, rest, S[k], pitch)
        else:
            at(k)
        ape.root.location = (0, 0, 0)

    if a.body:  # trunk pitch at which the hands' lowest point is as low, relative to the feet, as on the source
        leg = lambda p: np.linalg.norm(p[:, tips[1][0] - 1] - p[:, tips[1][0] - 2], axis=1).mean()
        gap = lambda p: (p[:, tips[0], 2].min() - p[:, tips[1], 2].min()) / leg(p)
        lo, hi, goal = -.6, .6, gap(S)
        for _ in range(9):
            pitch = (lo + hi) / 2
            P = []
            for k in range(0, n, 4):
                show(k)
                P.append(ape.points())
            lo, hi = (pitch, hi) if gap(np.array(P)) > goal else (lo, pitch)
    P, low = [], []
    for k in range(n):
        show(k)
        P.append(ape.points())
        low.append(ape.verts()[:, 2].min())
    P, low = np.array(P), np.array(low)
    size = np.ptp(ape.verts()[:, 2])
    hips = P[:, [JOINTS.index('l_hip'), JOINTS.index('r_hip')]].mean(1)
    Q = P - hips[:, None] * [1, 1, 0] - low[:, None, None] * [0, 0, 1]
    v = (np.roll(Q, -1, 0) - Q) * n / period  # planted feet move backwards (+y; the apes face -y)
    toe = tips[1]
    planted = Q[:, toe, 2] < np.quantile(Q[:, toe, 2], .35)
    speed = float(np.median(v[:, toe, 1][planted]))
    print('period', round(period, 3), 's  pitch', round(math.degrees(pitch), 1), 'deg  height', round(size, 3), ' speed', round(speed / size, 2), 'heights/s')

    # scene: ground, stones, bushes and trunks that make the forward movement visible
    unit = size / .9
    for o in list(bpy.data.objects):
        if o.type in ('LIGHT', 'CAMERA'):
            bpy.data.objects.remove(o)
    bpy.ops.mesh.primitive_plane_add(size=200 * unit)
    rnd = random.Random(1)
    span = abs(speed) * N / FPS
    for i in range(0 if a.bare else 170):
        x = rnd.uniform(-22, 1.6) * unit  # the camera stands on the +x side
        y = rnd.uniform(-span - 14 * unit, 14 * unit)
        far = x < -3 * unit
        if abs(x) < .8 * unit:
            continue
        r = unit * (rnd.uniform(.3, 1.1) if far else rnd.uniform(.03, .1))
        if far and i % 3 == 0:
            bpy.ops.mesh.primitive_cylinder_add(radius=unit * rnd.uniform(.12, .3), depth=14 * unit, location=(x - 3 * unit, y, 6 * unit))
        else:
            bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=r, location=(x, y, r * .15))
            for q in bpy.context.object.data.vertices:
                q.co *= rnd.uniform(.8, 1.2)
    cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam'))
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.data.lens, cam.data.clip_start, cam.data.clip_end = 50, .05 * unit, 400 * unit
    yaw = math.radians(a.yaw)
    offset = Vector((math.cos(yaw), -math.sin(yaw), 0)) * a.distance * unit
    sc.render.resolution_x, sc.render.resolution_y = W, H
    engines = [e.identifier for e in sc.render.bl_rna.properties['engine'].enum_items]
    sc.render.engine = 'BLENDER_EEVEE' if 'BLENDER_EEVEE' in engines else engines[0]
    sc.eevee.taa_render_samples = 1
    sc.render.filter_size = 0
    sc.world = bpy.data.worlds.new('w')
    sc.world.use_nodes = True
    sc.world.node_tree.nodes['Background'].inputs[0].default_value = (0, 0, 0, 1)
    if a.photo:
        sc.world.node_tree.nodes['Background'].inputs[0].default_value = (.6, .7, .8, 1)
        sun = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN'))
        sun.data.energy, sun.rotation_euler = 3, (.5, .6, 0)
        sc.collection.objects.link(sun)
        ground = bpy.data.materials.new('ground')
        ground.use_nodes = True
        ground.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (.35, .33, .2, 1)
        for o in sc.objects:
            if o.type == 'MESH' and o not in src.meshes + ape.meshes:
                o.data.materials.append(ground)
        sc.eevee.taa_render_samples = 8
        sc.view_settings.view_transform = 'Standard'
        photo = []
    else:
        sc.view_settings.view_transform = 'Raw'
    sc.render.image_settings.file_format = 'PNG' if a.photo else 'OPEN_EXR'
    sc.render.image_settings.color_depth = '8' if a.photo else '32'
    if not a.photo:
        bpy.context.view_layer.material_override = emission(ape)

    inv, mask, J3, J2, vis = [], [], [], [], []
    for i in range(N):
        t = i / FPS
        k = t / period * n % n
        if a.body:
            u, k0 = k % 1, int(k)
            p = S[k0] * (1 - u) + S[(k0 + 1) % n] * u
            pose_like(ape, rest, p, pitch)
        else:
            at(k)
        ape.root.location = (0, 0, 0)
        p = ape.points()
        c = (p[JOINTS.index('l_hip')] + p[JOINTS.index('r_hip')]) / 2
        ape.root.location = (-c[0], -c[1] - speed * t, -ape.verts()[:, 2].min())
        J3.append(ape.points())
        look = Vector((0, -speed * t - .25 * unit, .45 * unit))
        cam.location = look + offset + Vector((0, 0, .35 * unit))
        cam.rotation_euler = (look - cam.location).to_track_quat('-Z', 'Y').to_euler()
        bpy.context.view_layer.update()
        f = W * cam.data.lens / cam.data.sensor_width
        q = np.array([cam.matrix_world.inverted() @ Vector(x) for x in J3[-1]])
        J2.append(np.stack([W / 2 + f * q[:, 0] / -q[:, 2], H / 2 - f * q[:, 1] / -q[:, 2]], 1))
        path = str(a.out / ('frame.png' if a.photo else 'frame.exr'))
        sc.render.filepath = path
        # frame_set would reset the pose of an animated source, so the still is rendered at the current frame
        bpy.ops.render.render(write_still=True)
        im = bpy.data.images.load(path)
        px = np.empty(W * H * 4, np.float32)
        im.pixels.foreach_get(px)
        bpy.data.images.remove(im)
        px = px.reshape(H, W, 4)[::-1]
        if a.photo:
            photo.append((px[..., :3] * 255).round().astype(np.uint8))
            continue
        inv.append(px[..., 0].copy())
        mask.append(px[..., 1] > .5)
        x, y = J2[-1].round().astype(int).T
        ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        surface = 1 / np.maximum(inv[-1][y.clip(0, H - 1), x.clip(0, W - 1)], 1e-6)
        vis.append(ok & (-q[:, 2] - surface < .16 * unit))  # nothing of the ape or scene well in front of the joint
    Path(path).unlink()
    if a.photo:
        np.save(a.out / 'photo.npy', np.array(photo))
        print('done photo')
        return
    inv = np.array(inv)
    np.save(a.out / 'depth.npy', (inv / inv.max() * 255).round().astype(np.uint8))
    np.savez_compressed(a.out / 'truth.npz', joints=JOINTS, xyz=np.array(J3) / unit, px=np.array(J2), visible=np.array(vis), mask=np.array(mask), fps=FPS)
    seg = {f'{p[2:]}-{c[2:]}': round(float(np.linalg.norm(np.array(J3)[:, JOINTS.index(p)] - np.array(J3)[:, JOINTS.index(c)], axis=1).mean()), 4) for p, c in CHAINS[:6]}
    (a.out / 'scene.json').write_text(json.dumps(dict(source=Path(a.source).name, action=a.action, body=a.body and Path(a.body).name, period_s=period,
                                                     pitch_deg=math.degrees(pitch), speed_heights_per_s=speed / size, segments=seg, height=float(size)), indent=1))
    print('done', seg)


main()
