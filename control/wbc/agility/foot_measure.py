"""How well each foot holds through the motions, per arm of a paired foot evaluation (stage.py --foot-contacts).

    .venv/bin/python -B control/wbc/agility/foot_measure.py OUT.json RUN FEET.json [ARM ...]

RUN is a restored foot-evaluation run (evidence/evaluate-ARM: report.json and traces); FEET.json is the feet.py variant
(footprints and FSR sites of both arms). ARM defaults to baseline, sole, baseline-repeat, baseline-stress, sole-stress;
an arm whose name contains 'sole' is measured against the sole footprint, the others against today's.

Per motion, 16 worlds, each foot, from 0.5 s after the reset (the reset's joint draws drop the robot onto the floor).
'Planted' frames are those where the reference keeps the foot within 5 mm of its
lowest height (the foot-contact band of reward set v3); 'loaded' frames carry more than 5% of the robot's weight.
- slip: horizontal speed of the foot's material point at the centre of pressure on planted, loaded frames (mm/s, p95
  over frames) and the distance it slides over one planted interval (mm, the largest interval per world; median and
  worst world);
- planted-foot lift: on planted frames, the foot origin's peak height above its 5th-percentile height over the measured
  window (mm; median world, as the target's "planted contact" measure, reference 5 mm, lower is better);
- centre-of-pressure margin: signed distance from the centre of pressure (from the net ground wrench, in the foot
  frame) to the edge of that arm's footprint (mm, min and p5 over supporting frames, those carrying more than 20% of
  the weight: at touchdown and lift-off a lightly loaded foot stands on one or two contact points and its centre of
  pressure sits on the edge by construction); an edge event is a planted interval with the margin under 2 mm on two
  or more supporting control frames, and the edge share is the share of supporting frames with the margin under 2 mm
  (a rigid sole tilted by a degree already stands on its edge);
- friction use: tangential over normal ground force on loaded frames (p95 and max; the cone is 0.8);
- landing peaks: the largest normal force of one foot and of both feet over every 2 ms substep (N);
- FSR site loads, a MODEL: the simulation treats the sole as rigid and does not resolve pressure inside it. The load
  at each FSR 402 site is the pressure of a rigid sole on an elastic floor that carries no tension (a plane through the
  measured normal force and centre of pressure, cut at zero, over the arm's footprint) times the 10 mm actuator disc,
  on supporting frames with a converged fit; 'unloaded share' uses only those frames. The report counts both fitted
  and unfitted supporting foot-frames;
- falls: worlds reaching a native fall condition (anchor height or orientation, end effector height).
Leg and arm joint RMS error ride along to show whether the foot changed the tracking.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DT = .02
SETTLE = 25  # control frames (0.5 s) after the reset left out: the reset's joint draws (+-0.1 rad) drop a foot up to ~9 mm
BAND = .005
WEIGHT_SHARE = .05
SUPPORT_SHARE = .2  # margin, edge events and FSR loads: frames where the foot carries real load, not touchdown or lift-off
EDGE_MM, EDGE_FRAMES = 2.0, 2
MU = .8
ARMS = ('baseline', 'sole', 'baseline-repeat', 'baseline-stress', 'sole-stress')


def joint_groups():
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(ROOT / 'artifacts/robot/model/timestep/cove50-rigid.xml'))
    names = [m.joint(i).name for i in range(m.njnt) if m.jnt_type[i] != 0]
    legs = [i for i, a in enumerate(names) if any(k in a for k in ('hip', 'knee', 'ankle'))]
    arms = [i for i, a in enumerate(names) if any(k in a for k in ('shoulder', 'elbow'))]
    return legs, arms


def quat_rot(q):
    """[..., 4] (w, x, y, z) -> [..., 3, 3]."""
    w, x, y, z = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def runs(mask):
    """[T] bool -> list of (start, stop) of True runs."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


class Footprint:
    """A footprint polygon (foot frame, m): signed edge distance and the no-tension elastic-floor pressure."""

    def __init__(self, xy, sites, disc_d_mm, cell=.003):
        import shapely
        from shapely.geometry import Polygon
        self.shapely, self.poly = shapely, Polygon(xy)
        x0, y0, x1, y1 = self.poly.bounds
        gx, gy = np.meshgrid(np.arange(x0 + cell / 2, x1, cell), np.arange(y0 + cell / 2, y1, cell))
        inside = shapely.contains_xy(self.poly, gx.ravel(), gy.ravel())
        self.grid = np.c_[gx.ravel()[inside], gy.ravel()[inside]]
        self.cell_area = cell * cell
        self.sites = {k: np.asarray(v, float) for k, v in sites.items()}
        self.disc = np.pi * (disc_d_mm / 2000) ** 2

    def margin(self, xy):
        """Signed distance to the edge (m, positive inside)."""
        s = self.shapely
        d = s.distance(self.poly.exterior, s.points(xy))
        return np.where(s.contains_xy(self.poly, xy[:, 0], xy[:, 1]), d, -d)

    def site_force(self, F, cop, iters=50):
        """Site forces (N) on fitted samples and a convergence mask for the input samples."""
        out = {k: np.zeros(len(F)) for k in self.sites}
        if not len(F):
            return out, np.zeros(0, bool)
        X = np.c_[np.ones(len(self.grid)), self.grid]                         # [G, 3]
        XX = np.stack([X[:, i] * X[:, j] for i in range(3) for j in range(3)], 1) * self.cell_area  # [G, 9]
        target = F[:, None] * np.c_[np.ones(len(F)), cop]                     # [N, 3]: force and first moments
        c = np.linalg.solve(X.T @ X * self.cell_area, target.T).T              # no uplift: the linear solution
        todo = np.flatnonzero((X @ c.T < 0).any(0))                            # only where part of the sole lifts
        for i in range(iters + 1):
            if not len(todo):
                break
            active = (X @ c[todo].T > 0).astype(float)                         # [G, n]
            p = np.maximum(X @ c[todo].T, 0)
            r = (p.T @ X) * self.cell_area - target[todo]
            done = np.abs(r).max(1) < 1e-4 * np.maximum(F[todo], 1)
            todo = todo[~done]
            if not len(todo) or i == iters:
                break
            J = (active[:, ~done].T @ XX).reshape(-1, 3, 3) + 1e-12 * np.eye(3)
            c[todo] -= np.linalg.solve(J, r[~done][..., None])[..., 0]
        converged = np.ones(len(F), bool)
        converged[todo] = False
        for k, s in self.sites.items():
            out[k] = np.maximum(c[converged] @ np.r_[1, s], 0) * self.disc
        return out, converged


def pct(v, q):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(np.percentile(v, q)) if len(v) else None


def measure_trace(t, prints, weight_n, legs, arms):
    T = len(t['foot_force']) - 1                                               # the last row's reference has wrapped
    flags = t['flag_anchor_pos'][:T] | t['flag_anchor_ori'][:T] | t['flag_end_pos'][:T]
    t = {k: t[k][SETTLE:T] for k in t.files if k != 'push_velocity_xy'}         # after the reset has settled
    T -= SETTLE
    F, tau, cpos = t['foot_force'][:T], t['foot_torque'][:T], t['foot_cpos'][:T]
    W = F.shape[1]
    Fz = F[..., 2]
    Fn = np.abs(Fz)
    Ft = np.linalg.norm(F[..., :2], axis=-1)
    sub = np.abs(t['foot_force_substeps'][:T][..., 2])                         # [T, W, 2, H]
    pos, R = t['foot_pos'][:T], quat_rot(t['foot_quat'][:T])
    safe = np.where(np.abs(Fz) > 1e-6, Fz, 1e-6)
    cop = cpos.copy()
    cop[..., 0] -= tau[..., 1] / safe
    cop[..., 1] += tau[..., 0] / safe
    rel = cop - pos
    cop_foot = np.einsum('twfji,twfj->twfi', R, rel)[..., :2]                  # R^T (p - x)
    v = t['foot_lin_vel'][:T] + np.cross(t['foot_ang_vel'][:T], rel)
    slip_speed = np.linalg.norm(v[..., :2], axis=-1)
    ref_z = t['ref_end_z'][:T, :, :2]
    planted = ref_z <= ref_z.min(0, keepdims=True) + BAND
    loaded = Fn > WEIGHT_SHARE * weight_n
    support = Fn > SUPPORT_SHARE * weight_n
    held = planted & loaded
    z = pos[..., 2]
    lift = z - np.percentile(z, 5, axis=0, keepdims=True)
    out = dict(frames=int(T), worlds=int(W))
    # slip
    speeds, margins, use = [], [], []
    edge_events, nonconv = 0, 0
    fsr = {k: [] for k in prints[0].sites}
    world_slip, world_lift = [], []
    for w in range(W):
        worst_slide, worst_lift = 0., 0.
        for f in range(2):
            m = held[:, w, f]
            speeds.append(slip_speed[m, w, f])
            for a, b in runs(m):
                slide = float(slip_speed[a:b, w, f].sum() * DT)
                worst_slide = max(worst_slide, slide)
                sup = support[a:b, w, f]
                mg = prints[f].margin(cop_foot[a:b, w, f])
                if np.any(np.convolve((mg < EDGE_MM / 1000) & sup, np.ones(EDGE_FRAMES), 'valid') >= EDGE_FRAMES):
                    edge_events += 1
            if planted[:, w, f].any():
                worst_lift = max(worst_lift, float(lift[planted[:, w, f], w, f].max()))
            L, S = loaded[:, w, f], support[:, w, f]
            if L.any():
                use.append(Ft[L, w, f] / Fn[L, w, f])
            if S.any():
                margins.append(prints[f].margin(cop_foot[S, w, f]))
                site, conv = prints[f].site_force(Fn[S, w, f], cop_foot[S, w, f])
                nonconv += int((~conv).sum())
                for k, vk in site.items():
                    if len(vk):
                        fsr[k].append(vk)
        world_slip.append(worst_slide)
        world_lift.append(worst_lift)
    speeds, margins, use = (np.concatenate(x) if x else np.zeros(0) for x in (speeds, margins, use))
    q, ref = t['qpos'][:T, :, 7:], t['ref_joint_pos'][:T]
    rms = lambda idx: float(np.median(np.sqrt(((q[:, :, idx] - ref[:, :, idx]) ** 2).mean((0, 2)))))
    out.update(
        slip_speed_p95_mm_s=pct(speeds * 1000, 95), slip_speed_p50_mm_s=pct(speeds * 1000, 50),
        slide_per_interval_mm=dict(median_world=float(np.median(world_slip)) * 1000, worst_world=float(np.max(world_slip)) * 1000),
        planted_lift_mm=dict(median_world=float(np.median(world_lift)) * 1000, worst_world=float(np.max(world_lift)) * 1000,
            worlds_over_5mm=int(np.sum(np.array(world_lift) > .005))),
        cop_margin_mm=dict(min=pct(margins * 1000, 0), p5=pct(margins * 1000, 5), p50=pct(margins * 1000, 50)),
        edge_share=float((margins * 1000 < EDGE_MM).mean()) if len(margins) else None,
        edge_events=edge_events,
        friction_use=dict(p95=pct(use, 95), max=pct(use, 100), frames_over_0_7=int((use > .7).sum()), loaded_frames=int(len(use))),
        peak_force_n=dict(one_foot_median_world=float(np.median(sub.max(axis=(0, 2, 3)))), one_foot_max=float(sub.max()),
            both_feet_max=float(sub.sum(2).max()), body_weight_n=weight_n),
        fsr_model_n={k: dict(p50=pct(np.concatenate(v), 50), p95=pct(np.concatenate(v), 95), max=pct(np.concatenate(v), 100),
            unloaded_share=float((np.concatenate(v) <= 1e-6).mean())) for k, v in fsr.items() if v},
        fsr_model_support_frames=int(support.sum()), fsr_model_unconverged_frames=nonconv,
        falls=int(flags.any(0).sum()), first_fall_s=[float(np.argmax(flags[:, w]) * DT) for w in range(W) if flags[:, w].any()],
        leg_rms_err_rad=rms(legs), arm_rms_err_rad=rms(arms),
        planted_loaded_share=float(held.sum() / max(planted.sum(), 1)))
    return out


def measure(run, feet_json, arms=ARMS):
    doc = json.loads(Path(feet_json).read_text())
    legs, armj = joint_groups()
    result = dict(run=str(run), feet=str(feet_json), sole_sha256=doc['sole_sha256'], arms={})
    for arm in arms:
        ev = Path(run) / 'evidence' / f'evaluate-{arm}'
        if not (ev / 'report.json').exists():
            continue
        rep = json.loads((ev / 'report.json').read_text())
        kind = 'sole' if 'sole' in arm else 'baseline'
        expected_hash = doc['sole_sha256'] if kind == 'sole' else None
        if rep['feet']['sole_sha256'] != expected_hash:
            raise ValueError(f'{arm}: report and footprint describe different sole variants')
        order = rep['feet']['sensor_order']
        if order != ['R_foot', 'L_foot']:
            raise ValueError(f'{arm}: sensor order {order}')
        sites = {s: doc['sides'][s]['fsr_sites'] for s in 'RL'}
        prints = [Footprint(doc['arms'][kind][s]['footprint'], sites[s], doc['fsr_actuator_d_mm']) for s in 'RL']
        rows = {}
        for row in rep['rows']:
            if row['segment'] in rows:
                raise ValueError(f"{arm}: multiple evaluation rows for {row['segment']}")
            with np.load(ev / row['trace']) as t:
                rows[row['segment']] = measure_trace(t, prints, weight_n=float(rep.get('weight_n', 4.5785 * 9.80665)), legs=legs, arms=armj)
            print(arm, row['segment'], round(rows[row['segment']]['slip_speed_p95_mm_s'] or 0, 1),
                round(rows[row['segment']]['planted_lift_mm']['median_world'], 2), flush=True)
        result['arms'][arm] = dict(footprint=kind, rows=rows)
    return result


if __name__ == '__main__':
    out, run, feet = sys.argv[1:4]
    arms = sys.argv[4:] or ARMS
    res = measure(ROOT / run if not Path(run).is_absolute() else Path(run), feet, arms)
    Path(out).write_text(json.dumps(res, indent=1) + '\n')
