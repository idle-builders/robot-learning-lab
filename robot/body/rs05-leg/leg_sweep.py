"""Quick kinematic screen of the RS05 leg while designing: the connectors, their screws and the actuators as closed meshes, every pair on
different links over the joints between them. Overlap in mm3 and the smallest sampled distance, worst pose per pair. The body checks
(robot/body/checks/run.py) judge the assembled body; this answers in under a minute without one.

    .venv/bin/python -B robot/body/rs05-leg/leg_sweep.py [--final] [--ranges declared|wide] [--render OUT.png]"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT / "robot/body")]
import leg_connectors as C  # noqa: E402
import leg_layout as L  # noqa: E402
from design_kit import shell as KS  # noqa: E402

RANGES = dict(declared=dict(hip_yaw=(-40, 40), hip_pitch=(-85, 45), hip_roll=(-45, 25), knee=(0, 95), ankle_pitch=(-25, 25), ankle_roll=(-20, 20)),
              wide=dict(hip_yaw=(-40, 40), hip_pitch=(-105, 45), hip_roll=(-45, 25), knee=(0, 105), ankle_pitch=(-40, 25), ankle_roll=(-20, 20)))
CHAIN = ["torso", "yaw", "pitch", "roll", "shin", "ankle", "foot"]
JOINT = ["hip_yaw", "hip_pitch", "hip_roll", "knee", "ankle_pitch", "ankle_roll"]     # JOINT[i] turns CHAIN[i + 1] on CHAIN[i]
AXIS = dict(hip_yaw=((59.0, 2.0, 0.0), (0, 0, 1)), hip_pitch=(L.JOINTS["hip_pitch"], (1, 0, 0)), hip_roll=(L.JOINTS["hip_roll"], (0, 1, 0)),
            knee=(L.JOINTS["knee"], (1, 0, 0)), ankle_pitch=(L.JOINTS["ankle_pitch"], (1, 0, 0)), ankle_roll=(L.JOINTS["ankle_roll"], (0, 1, 0)))
LINK = dict(hip_yaw="yaw", pitch_roll="pitch", thigh="roll", shin="shin", ankle="ankle")


def mesh(solid, tol=0.05):
    v, f = solid.tessellate(tol, 0.2)
    m = trimesh.Trimesh([(p.X, p.Y, p.Z) for p in v], f, process=True)
    return m


def step_members(step, T=None):
    from build123d import import_step
    out = [mesh(s, 0.08) for s in import_step(str(ROOT / step)).solids()]
    for m in out:
        if T is not None:
            m.apply_transform(T)
    return out


def drum():
    """The RS05 as its envelope (one face of the maker STEP does not triangulate): case with the housing ring, output flange with dowels."""
    cy = lambda r, a, b, x=0.0, y=0.0: trimesh.creation.cylinder(radius=r, segment=[[x, y, a], [x, y, b]], sections=96)  # noqa: E731
    ring = trimesh.creation.annulus(r_min=L.RING_R0, r_max=L.CASE_R, segment=[[0, 0, 28.5], [0, 0, L.FACE]], sections=96)
    case = trimesh.boolean.union([cy(L.CASE_R, L.BACK, 29.0), ring], engine="manifold")
    fl = trimesh.boolean.union([cy(L.FLANGE_R, 29.2, L.FACE)] + [cy(2.0, 30.0, 33.5, x, y) for x, y in ((-8.23, 4.75), (8.23, 4.75), (0.0, -9.5))], engine="manifold")
    return case, fl


def scene(level):
    """[(name, link, mesh)] of the right leg."""
    out = []
    for n, f in C.PARTS.items():
        r = f(level)
        out.append((n, LINK[n], mesh(r["body"])))
        sc, _, _ = C.solids_of(r["screws"])
        out.append((f"{n} screws", LINK[n], trimesh.util.concatenate([mesh(s, 0.1) for s in sc.values()])))
    case_of, out_of = dict(hip_pitch="yaw", knee="roll", ankle_pitch="shin"), dict(hip_pitch="pitch", knee="shin", ankle_pitch="ankle")
    for j in L.DRUMS:
        cs, fl = drum()
        cs.apply_transform(L.drum_T(j)); fl.apply_transform(L.drum_T(j, "output"))
        out += [(f"{j} RS05", case_of[j], cs), (f"{j} RS05 output", out_of[j], fl)]
        d, s = L.DRUMS[j], L.SOCKET                                    # the plug's allowance: a block out of the socket
        u = np.array([0.0, *L.az(d["socket_deg"]["R"])]); w = np.cross([1.0, 0, 0], u)
        xb = L.faces(j)[1]; b = trimesh.creation.box(extents=[8.0, s["plug_r"] - 22.0, 2 * s["half_w"]])
        T = np.eye(4); T[:3, 0], T[:3, 1], T[:3, 2] = (1, 0, 0), u, w
        T[:3, 3] = np.array([xb + d["out"] * np.mean(s["back"]), *d["axis"]]) + u * 0.5 * (s["plug_r"] + 22.0)
        b.apply_transform(T); out.append((f"{j} plug", case_of[j], b))
    inp = ROOT / "artifacts/robot/body/inputs/parts"
    for m, link in (("case", "roll"), ("horn", "pitch"), ("idler", "pitch")):
        q = trimesh.util.concatenate(step_members(inp.relative_to(ROOT) / f"R_roll_STS3250_{m}.step")); q.apply_translation([0, 0, L.ROLL_DZ])
        out.append((f"roll servo {m}", link, q))
    import json
    sk = json.loads((ROOT / "robot/body/skeleton/foot-roll-servo.json").read_text())["transforms"]
    d = json.loads(L.DEFS.read_text())["motors"]["ST3215"]
    members = step_members(d["step"])
    turn = np.eye(4); turn[:2, :2] = -np.eye(2); turn[:2, 3] = 2 * L.FOOT_TURN
    for m, link in (("case", "foot"), ("horn", "ankle"), ("idler", "ankle")):
        idx = d["case_exterior"] if m == "case" else d["members"][m]
        q = trimesh.util.concatenate([members[i] for i in idx]); T = np.array(sk[f"R|{m}"])
        q.apply_transform(turn @ T if T[0, 3] > 60 or m == "case" and T[0, 3] < 42 else T)
        out.append((f"foot servo {m}", link, q))
    out.append(("yaw servo", "torso", trimesh.util.concatenate(step_members("artifacts/robot/body/inputs/parts/lower__R_yaw_servo_case_reference.step"))
                if (inp / "lower__R_yaw_servo_case_reference.step").exists() else trimesh.creation.box(bounds=[[23.9, -10.4, 276.25], [69.1, 14.4, 312.0]])))
    return out


def torso():
    import json
    m = json.loads((ROOT / ".cache/work/body/manifest.json").read_text())
    from checks import bodylib as BL
    keep = ("pelvis_core_front", "pelvis_core_back", "combined__stage1_center_torso_spine_chassis", "combined__stage2_lower_pelvis_battery_cradle",
            "Honeycomb_Cell_08_Lower_Pelvis_L", "Honeycomb_Cell_09_Lower_Pelvis_R")
    return [(p["name"], "torso", BL.load_mesh(p["mesh"])) for p in m["parts"] if p["name"] in keep]


def rot(j, deg):
    o, a = AXIS[j]
    return trimesh.transformations.rotation_matrix(np.radians(deg), a, o)


def steps(j, R):
    lo, hi = R[j]
    n = max(2, int(np.ceil((hi - lo) / 9.0)) + 1)
    return np.unique(np.r_[np.linspace(lo, hi, n), 0.0])


def sweep(parts, R, log=print):
    man = {n: KS.to_manifold(m) for n, _, m in parts}
    rows = []
    for (n1, l1, m1), (n2, l2, m2) in itertools.combinations(parts, 2):
        i, k = sorted((CHAIN.index(l1), CHAIN.index(l2)))
        if i == k or k - i > 3:
            continue
        if CHAIN.index(l1) > CHAIN.index(l2):
            n1, n2 = n2, n1; m1, m2 = m2, m1
        js = JOINT[i:k]
        poses = itertools.product(*[steps(j, R) if len(js) < 3 else sorted({*R[j], 0.0, np.mean(R[j])}) for j in js])
        worst = (0.0, None)
        for q in poses:
            T = np.eye(4)
            for j, a in zip(js, q):
                T = T @ rot(j, a)
            b = trimesh.transform_points(m2.bounds[list(itertools.product((0, 1), repeat=3)), [0, 1, 2]], T)
            if (b.min(0) > m1.bounds[1]).any() or (b.max(0) < m1.bounds[0]).any():
                continue
            v = float((man[n1] ^ man[n2].transform(T[:3])).volume())
            if v > worst[0]:
                worst = (v, dict(zip(js, np.round(q, 1).tolist())))
        if worst[0] > 0.05:
            rows.append((worst[0], n1, n2, worst[1]))
    for v, a, b, q in sorted(rows, key=lambda r: -r[0]):
        log(f"  {v:8.1f} mm3  {a} x {b}  at {q}")
    return rows


def static(parts, log=print):
    man = {n: KS.to_manifold(m) for n, _, m in parts}
    for (n1, l1, _), (n2, l2, _) in itertools.combinations(parts, 2):
        v = float((man[n1] ^ man[n2]).volume())
        if v > 0.5:
            log(f"  {v:8.1f} mm3  {n1} ({l1}) x {n2} ({l2})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true"); ap.add_argument("--ranges", default="declared"); ap.add_argument("--save")
    a = ap.parse_args()
    P = scene("final" if a.final else "draft")
    if a.save:
        Path(a.save).mkdir(parents=True, exist_ok=True)
        for n, l, m in P:
            m.export(Path(a.save) / f"{l}__{n.replace(' ', '_')}.stl")
    print("standing:"); static(P + torso())
    print(f"over the {a.ranges} ranges:"); sweep(P + torso(), RANGES[a.ranges])
