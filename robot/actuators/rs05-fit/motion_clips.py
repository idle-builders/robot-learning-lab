"""Side-by-side movement clips: today's body and the RS05 body, each playing a motion family at the fastest tempo its
actuators carry (every joint within 2 % of frames past its torque-speed line in the inverse-dynamics check).

Kinematic playback of the agility references on the CAD bodies themselves (a body manifest becomes a MuJoCo model: one
body per link, hinge joints at the manifest joint origins and axes, the link's part meshes as geoms). No physics and no
controller: what each actuator set can carry comes from the allocation runs (control/wbc/agility/allocation.py,
robot/actuators/rs05-fit/per_joint.py); the clip shows the motion at that tempo, labelled with the share of frames past
the motor line on the worst joint.

    MUJOCO_GL=cgl .venv/bin/python -B robot/actuators/rs05-fit/motion_clips.py --runs .cache/work/rs05-alloc \
        --motions DIR [DIR ...] --today MANIFEST --rs05 MANIFEST --out DIR

Root motion: the references' torso path is mapped from the R3 frame (faces +x, R_ links on the anatomical left) to the
manifest frame (faces -y, R_ links on +x, the anatomical left): x_m = y_r3, y_m = -x_r3, about a pivot at hip height.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import views as V  # noqa: E402
from per_joint import family_tempo  # noqa: E402

M = np.array([[0, 1.0, 0], [-1.0, 0, 0], [0, 0, 1.0]])     # R3 world -> manifest world
PIVOT_MM = np.array([0.0, 2.0, 296.0])                      # torso pivot of the root motion: the R3 root height (feet stay within 2 mm)
BEYOND = 0.02
LOCKED, RS05 = 'tier3-st3025-sts3250-c047', 'tier3-rs05-legs-shoulder'
FAMILIES = ('knee-bounce', 'quick-crouch', 'march', 'side-shuffle', 'arm-display', 'hop')
FPS_OUT = 50
R3_JOINTS = ['R_shoulder_pitch', 'R_shoulder_roll', 'R_shoulder_yaw', 'R_elbow', 'L_shoulder_pitch', 'L_shoulder_roll',
             'L_shoulder_yaw', 'L_elbow', 'neck_yaw', 'neck_pitch', 'R_hip_yaw', 'R_hip_pitch', 'R_hip_roll', 'R_knee',
             'R_ankle_pitch', 'R_ankle_roll', 'L_hip_yaw', 'L_hip_pitch', 'L_hip_roll', 'L_knee', 'L_ankle_pitch',
             'L_ankle_roll']   # qpos[7:] order of artifacts/robot/model/timestep/cove50-rigid.xml


def manifest_model(man, xml_dir):
    """MJCF of a manifest: torso on a free joint at PIVOT, each link a body at its joint origin with a hinge."""
    import mujoco
    joints = [j for j in man['joints'] if j.get('origin_world_mm') and j.get('axis_world_neutral')]
    by_child = {j['child']: j for j in joints}
    kids = {}
    for j in joints:
        kids.setdefault(j['parent'], []).append(j)
    origin = {man.get('root_link', 'torso'): PIVOT_MM}
    for j in joints:
        origin[j['child']] = np.array(j['origin_world_mm'], float)
    groups = {}
    for p in man['parts']:
        if not p.get('mesh') or p['role'] in V.SKIP_ROLES or p['owning_link'] not in origin:
            continue
        groups.setdefault((p['owning_link'], V.category(p)), []).append(V.load(p))
    xml_dir.mkdir(parents=True, exist_ok=True)
    assets, link_geoms = [], {}
    for (link, cat), ms in groups.items():
        m = trimesh.util.concatenate(ms)
        if len(m.faces) > 150000:
            m = m.simplify_quadric_decimation(face_count=150000)
        m.apply_translation(-origin[link])
        m.apply_scale(0.001)
        name = f'{link}__{cat}'
        m.export(xml_dir / f'{name}.stl')
        assets.append(f'<mesh name="{name}" file="{name}.stl"/>')
        r, g, b = V.COL[cat]
        link_geoms.setdefault(link, []).append(f'<geom type="mesh" mesh="{name}" rgba="{r} {g} {b} 1" contype="0" conaffinity="0"/>')

    def body(link, parent_origin, joint=None):
        pos = (origin[link] - parent_origin) / 1000.0
        j = ''
        if joint is not None:
            ax = joint['axis_world_neutral']
            j = f'<joint name="{joint["name"]}" type="hinge" axis="{ax[0]} {ax[1]} {ax[2]}" limited="false"/>'
        inner = ''.join(body(c['child'], origin[link], c) for c in kids.get(link, []))
        return f'<body name="{link}" pos="{pos[0]} {pos[1]} {pos[2]}">{j}{"".join(link_geoms.get(link, []))}{inner}</body>'
    root = man.get('root_link', 'torso')
    tree = body(root, np.zeros(3)).replace(f'<body name="{root}" pos', f'<body name="{root}" pos', 1)
    tree = tree.replace('>', '><freejoint name="root"/>', 1)
    xml = f"""<mujoco><compiler meshdir="."/><visual><global offwidth="900" offheight="900"/>
<headlight ambient="0.38 0.38 0.38" diffuse="0.55 0.55 0.55" specular="0.08 0.08 0.08"/></visual>
<asset><texture name="sky" type="skybox" builtin="flat" rgb1="1 1 1" rgb2="1 1 1" width="8" height="8"/>
<texture name="grid" type="2d" builtin="checker" rgb1="0.93 0.93 0.92" rgb2="0.86 0.86 0.85" width="64" height="64"/>
<material name="floor" texture="grid" texrepeat="12 12" emission="0.55"/>{''.join(assets)}</asset>
<worldbody><light pos="0.4 -0.8 1.2" dir="-0.3 0.6 -0.8" diffuse="0.45 0.45 0.45"/>
<geom type="plane" size="2 2 0.01" material="floor" contype="0" conaffinity="0"/>{tree}</worldbody></mujoco>"""
    (xml_dir / 'scene.xml').write_text(xml)
    return mujoco.MjModel.from_xml_path(str(xml_dir / 'scene.xml'))


def quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_quat(R):
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.ravel())
    return q


def frames(model, motion, names, fps):
    """qpos per output frame for a reference motion (root + joints by name)."""
    q = motion['qpos']
    step = max(1, int(round(fps / FPS_OUT)))
    p0, R0 = q[0, :3], quat_mat(q[0, 3:7])
    out = []
    jadr = {}
    import mujoco
    for i, n in enumerate(names):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
        if jid >= 0:
            jadr[i] = model.jnt_qposadr[jid]
    for k in range(0, len(q), step):
        qp = model.qpos0.copy()
        qp[:3] = (PIVOT_MM + M @ ((q[k, :3] - p0) * 1000.0)) / 1000.0
        Rrel = quat_mat(q[k, 3:7]) @ R0.T
        qp[3:7] = mat_quat(M @ Rrel @ M.T)
        for i, a in jadr.items():
            qp[a] = q[k, 7 + i]
        out.append(qp)
    return out


def render_clip(models, motions, labels, out, seconds=6.0, size=480):
    import imageio.v2 as imageio
    import mujoco
    from PIL import Image, ImageDraw, ImageFont
    seqs = [frames(m, mo['npz'], mo['names'], mo['fps']) for m, mo in zip(models, motions)]
    n = int(seconds * FPS_OUT)
    rend = [mujoco.Renderer(m, size, size) for m in models]
    data = [mujoco.MjData(m) for m in models]
    try:
        font = ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc', 18)
    except Exception:
        font = ImageFont.load_default()
    with imageio.get_writer(out, fps=FPS_OUT, codec='libx264', quality=7, macro_block_size=8) as w:
        for k in range(n):
            tiles = []
            for i in range(2):
                s = seqs[i]
                data[i].qpos[:] = s[k % len(s)]
                mujoco.mj_kinematics(models[i], data[i])
                cam = mujoco.MjvCamera()
                cam.lookat[:] = [data[i].qpos[0], data[i].qpos[1], 0.22]
                cam.distance, cam.azimuth, cam.elevation = 1.05, 125, -14
                rend[i].update_scene(data[i], cam)
                im = Image.fromarray(rend[i].render())
                d = ImageDraw.Draw(im)
                for j, line in enumerate(labels[i]):
                    d.text((12, 10 + 22 * j), line, fill=(30, 33, 38), font=font)
                tiles.append(im)
            canvas = Image.new('RGB', (2 * size + 6, size), 'white')
            canvas.paste(tiles[0], (0, 0)); canvas.paste(tiles[1], (size + 6, 0))
            w.append_data(np.asarray(canvas))
    return out


def fastest(runs, rs05=RS05, kinds=('target', 'stress'), families=FAMILIES):
    """Per family: the fastest motion each set carries (worst-joint share past the line <= 2 %), with that share."""
    def table(alloc):
        out = {}
        for kind in kinds:
            f = Path(runs) / kind / alloc / 'report.json'
            if not f.exists():
                continue
            rep = json.loads(f.read_text())
            for row in rep['rows']:
                worst = max(row['joints'].items(), key=lambda kv: kv[1]['beyond_share'])
                out[row['motion']] = (worst[1]['beyond_share'], worst[0])
        return out
    A, B = table(LOCKED), table(rs05)
    res = {}
    for f in families:
        ladder = sorted((family_tempo(m)[1], m) for m in A if family_tempo(m)[0] == f and m in B)
        a = [m for _, m in ladder if A[m][0] <= BEYOND]
        b = [m for _, m in ladder if B[m][0] <= BEYOND]
        res[f] = dict(ladder=[m for _, m in ladder], today=a[-1] if a else None, rs05=b[-1] if b else None,
                      today_slowest_past=None if a else min(ladder)[1], share={m: (A[m], B[m]) for _, m in ladder})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True)
    ap.add_argument('--motions', nargs='+', required=True)
    ap.add_argument('--today', required=True)
    ap.add_argument('--rs05', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--seconds', type=float, default=6.0)
    ap.add_argument('--rs05-alloc', default=RS05)
    ap.add_argument('--kinds', nargs='+', default=['target', 'stress'])
    ap.add_argument('--families', nargs='+', default=list(FAMILIES))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    V.PLAIN = True
    models = [manifest_model(json.loads(Path(f).read_text()), out / 'model' / k) for k, f in (('today', a.today), ('rs05', a.rs05))]
    lib = {}
    for d in a.motions:
        meta = json.loads((Path(d) / 'motions.json').read_text())
        for m in meta['motions']:   # qpos follows the R3 model's joint order (motions.json joint_names is another order)
            lib.setdefault(m['name'], dict(path=Path(d) / f"{m['name']}.npz", names=R3_JOINTS, fps=m.get('fps', 200)))
    plan = fastest(a.runs, a.rs05_alloc, a.kinds, a.families)
    summary = {}
    for f, p in plan.items():
        if a.only and f not in a.only:
            continue
        left = p['today'] or p['today_slowest_past']
        right = p['rs05']
        mos = []
        for m in (left, right):
            z = np.load(lib[m]['path'])
            mos.append(dict(npz=z, names=lib[m]['names'], fps=int(np.asarray(z['fps']).ravel()[0]) if 'fps' in z.files else lib[m]['fps']))
        sa, sb = p['share'][left][0], p['share'][right][1]
        labels = [[f'today: {left}', f'worst joint {100 * sa[0]:.1f} % of frames past its line' + ('' if p['today'] else ' (beyond it)')],
                  [f'RS05: {right}', f'worst joint {100 * sb[0]:.1f} % of frames past its line']]
        clip = render_clip(models, mos, labels, out / f'{f}.mp4', seconds=a.seconds)
        summary[f] = dict(today=left, today_within=bool(p['today']), today_worst=[round(sa[0], 4), sa[1]], rs05=right,
                          rs05_worst=[round(sb[0], 4), sb[1]], ladder=p['ladder'], clip=str(clip))
        print(f, '->', clip, flush=True)
    old = json.loads((out / 'clips.json').read_text()) if (out / 'clips.json').exists() else {}
    old.update(summary)
    (out / 'clips.json').write_text(json.dumps(old, indent=1))


if __name__ == '__main__':
    main()
