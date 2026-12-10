"""Do the two soles cross over each other in the turns? Ground-plane overlap of the two footprints, per world.

    .venv/bin/python -B control/wbc/agility/foot_overlap.py OUT.json FEET.json RUN:ARM:KIND [RUN:ARM:KIND ...]

RUN is a restored foot-evaluation run, ARM its evaluate-ARM folder, KIND 'baseline' or 'sole' (which footprint of
FEET.json, a feet.py variant, the arm stands on). Each control frame, both feet's footprints (their sole bottom
outlines, foot frame) are placed by the logged foot pose and projected onto the ground; per world, up to its first
native fall: the largest overlap area (mm2), the share of frames with any overlap, and the smallest gap between the
outlines on the frames they are apart (mm). An overlap is a sole above the other one, or one standing on it
(the swing foot landing on the stance sole).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from foot_measure import SETTLE, quat_rot  # noqa: E402

TURNS = ('turn-30dps', 'turn-30dps-clockwise', 'turn-45dps', 'turn-60dps', 'turn-30dps-with-arm-display-0.5hz')


def overlap(trace, prints, z_bottom):
    import shapely
    from shapely.geometry import Polygon
    t = np.load(trace)
    T = len(t['foot_pos']) - 1
    pos, R = t['foot_pos'][SETTLE:T], quat_rot(t['foot_quat'][SETTLE:T])     # [T, W, 2, 3], [T, W, 2, 3, 3]
    flags = (t['flag_anchor_pos'] | t['flag_anchor_ori'] | t['flag_end_pos'])[SETTLE:T]
    rows = []
    for w in range(pos.shape[1]):
        end = int(np.argmax(flags[:, w])) if flags[:, w].any() else len(pos)
        areas, gaps = [], []
        for k in range(end):
            polys = []
            for f in range(2):
                local = np.c_[prints[f], np.full(len(prints[f]), z_bottom)]
                world = pos[k, w, f] + local @ R[k, w, f].T
                polys.append(Polygon(world[:, :2]))
            a = polys[0].intersection(polys[1]).area
            areas.append(a)
            if a == 0:
                gaps.append(shapely.distance(polys[0], polys[1]))
        areas, gaps = np.array(areas) * 1e6, np.array(gaps) * 1e3
        rows.append(dict(frames=int(end), fell=bool(flags[:, w].any()), max_overlap_mm2=round(float(areas.max()), 1) if len(areas) else None,
            overlap_frame_share=round(float((areas > 0).mean()), 4) if len(areas) else None,
            min_gap_mm=round(float(gaps.min()), 2) if len(gaps) else None))  # while apart
    mx = [r['max_overlap_mm2'] for r in rows if r['max_overlap_mm2'] is not None]
    return dict(worlds=rows, worlds_with_overlap=int(sum(1 for r in rows if (r['max_overlap_mm2'] or 0) > 0)),
        max_overlap_mm2=dict(median_world=float(np.median(mx)), worst_world=float(np.max(mx))),
        min_gap_mm=dict(median_world=float(np.median(g)), worst_world=float(np.min(g))) if (g := [r['min_gap_mm'] for r in rows if r['min_gap_mm'] is not None]) else None,
        falls=int(sum(r['fell'] for r in rows)))


if __name__ == '__main__':
    out_path, feet_json = Path(sys.argv[1]), Path(sys.argv[2])
    doc = json.loads(feet_json.read_text())
    out = dict(feet=str(feet_json), sole_sha256=doc['sole_sha256'], arms={})
    for spec in sys.argv[3:]:
        run, arm, kind = spec.split(':')
        prints = [np.array(doc['arms'][kind][s]['footprint']) for s in 'RL']
        z = doc['arms'][kind]['R']['bottom_z_m']
        res = {}
        for name in TURNS:
            trace = Path(run) / 'evidence' / f'evaluate-{arm}' / f'{name}-nominal-teacher.npz'
            if trace.exists():
                res[name] = overlap(trace, prints, z)
                r = res[name]
                print(f"{Path(run).name[:40]:40s} {arm:16s} {name:36s} overlap worlds {r['worlds_with_overlap']:2d}/16  "
                      f"max {r['max_overlap_mm2']['median_world']:7.1f} / {r['max_overlap_mm2']['worst_world']:7.1f} mm2  "
                      f"min gap {r['min_gap_mm']['median_world']:6.2f} / {r['min_gap_mm']['worst_world']:6.2f} mm  falls {r['falls']}")  # median / worst world
        out['arms'][f'{run}:{arm}'] = res
    out_path.write_text(json.dumps(out, indent=1) + '\n')
