"""FEM of the RS05 design-kit patterns (patterns.py) on their two actuators, to rank the options of each pair
(owner 2026-12-08: "run simulations and FEM to decide which shapes work the best").

Each part is meshed straight from its distance field: linear tets from a voxel fill at PITCH (six per cube, conforming;
the same as leg_flush_fem.py, so every option of a pair is meshed alike and compared at one pitch). The driving side
is held on its screw bores (the sleeve walls), the driven side is a rigid load patch on its screw bores, loaded at the
driven actuator's centre:

  A shin        held on the knee output's 6 M4 bores; load on the ankle drum's bores
  B thigh       held on the roll case cheeks' 4 M2 bores; load on the knee drum's bores
  C hip Y       held on the hip-pitch output's 6 M4 bores; load on the roll horn and idler bores (8 M3)
  D upper arm   held on the yaw horn's 4 M3 bores; load on the elbow drum's bores

Load cases (N, N mm, the body frame: x lateral, y back, z up), as leg_flush_fem.py:
  stall        5.5 N m about the joint axis of the drum the part grips (RS05 peak torque)
  landing      stall plus 160 N up (5.45 kg at 3 g on one leg); the arm (D) takes the same as a stand-in for a fall onto
               the hands
  fall_side    160 N along x (a side fall onto the limb)
  knock_fore   60 N along y
  roll_stall   (C only) 4.9 N m about the roll axis (STS3250 stall)

Material Bambu PAHT-CF solved (layers normal to x: each part prints on its x face); PETG-CF ratios are the PAHT-CF
ratios times the strength ratio of the two (59 / 88 in plane), the stress field being nearly the same. Writes
robot/body/rs05/kit/patterns-fem.json: p99 strength and layer ratios, the largest displacement and the load patch's
mean displacement per case. Measurements only; nothing accepts or rejects.

    python3 infra/tools/memguard.py --timeout-s 5400 -- .venv/bin/python -B robot/body/rs05/kit/patterns_fem.py [--only A1 ...] [--pitch 0.6]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "robot/body"))
sys.path.insert(0, str(ROOT / "robot/body/checks"))
import patterns as PT  # noqa: E402
import sdf as S  # noqa: E402

OUT = HERE / "patterns-fem.json"
MAT = "Bambu PAHT-CF"
PETG_SCALE = 59.0 / 88.0          # PETG-CF / PAHT-CF in-plane strength (materials.json)
KUHN = [(0, 1, 3, 7), (0, 1, 5, 7), (0, 2, 3, 7), (0, 2, 6, 7), (0, 4, 5, 7), (0, 4, 6, 7)]


def voxel_mesh(f, lo, hi, pitch):
    """Linear tets from the cells whose centre is inside f (largest connected body), and the boundary triangles."""
    from scipy.ndimage import label
    lo = np.asarray(lo, float)
    n = np.ceil((np.asarray(hi, float) - lo) / pitch).astype(int)
    V, _ = S.grid_eval(f, lo + 0.5 * pitch, lo + (n - 0.5) * pitch, pitch)
    occ = V < 0
    lab, _ = label(occ)
    cnt = np.bincount(lab.ravel())[1:]
    occ = lab == (np.argmax(cnt) + 1)
    cells = np.argwhere(occ)
    corner = np.array([[(c >> 0) & 1, (c >> 1) & 1, (c >> 2) & 1] for c in range(8)])
    allc = (cells[:, None, :] + corner[None]).reshape(-1, 3)
    uniq, inv = np.unique(allc, axis=0, return_inverse=True)
    cid = inv.reshape(-1, 8)
    tet = np.concatenate([cid[:, list(t)] for t in KUHN])
    pts = lo + uniq * pitch
    v = pts[tet]
    neg = np.einsum("ij,ij->i", np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), v[:, 3] - v[:, 0]) < 0
    tet[neg] = tet[neg][:, [0, 2, 1, 3]]
    pad = np.pad(occ, 1)
    tri = []
    for ax in range(3):
        for sgn in (-1, 1):
            sh = np.roll(pad, -sgn, axis=ax)[1:-1, 1:-1, 1:-1]
            open_ = ~sh[tuple(cells.T)]
            quad = [c for c in range(8) if ((c >> ax) & 1) == (1 if sgn > 0 else 0)]
            q = cid[np.flatnonzero(open_)][:, quad]
            tri += [q[:, [0, 1, 3]], q[:, [0, 3, 2]]]
    return dict(points=pts, tet=tet.astype(np.int64), tri=np.concatenate(tri).astype(np.int64),
                mat_ids=np.ones(len(tet), np.int64), volume_mm3=round(len(cells) * pitch ** 3, 0))


def on_bores(screws, tol):
    """Boundary facets on the sleeve bore walls of these screws (within tol of the bore radius, along the bore)."""
    def pred(c, _v):
        hit = np.zeros(len(c), bool)
        for s in screws:
            o = s["out"] / np.linalg.norm(s["out"])
            d = c - s["p"]
            t = d @ o
            r = np.linalg.norm(d - t[:, None] * o, axis=1)
            hit |= (np.abs(r - PT.SLEEVE[s["thread"]][0]) < tol) & (t > -0.6) & (t < s["t"] + 0.6)
        return hit
    return pred


def pick(screws, spec):
    act, member = spec
    out = [s for s in screws if s["act"] == act]
    if member == "output":
        out = [s for s in out if s["id"].startswith("RS05.horn")]
    return out


def wrenches(fem):
    a = np.asarray(fem["axis"], float) / np.linalg.norm(fem["axis"])
    stall = [0, 0, 0, *(5500.0 * a)]
    w = dict(stall=stall, landing=[0, 0, 160.0, *(5500.0 * a)], fall_side=[160.0, 0, 0, 0, 0, 0], knock_fore=[0, 60.0, 0, 0, 0, 0])
    w.update(fem.get("extra", {}))
    return {k: np.asarray(v, float) for k, v in w.items()}


def run(option, pitch):
    from checks import fem_core as FC
    from checks import fem_lib as FL
    t0 = time.time()
    fn = PT.PAIRS[option[0]][0]
    P, acts, motion, (lo, hi), fem = fn(option)
    f = P.sdf()
    mesh = voxel_mesh(f, lo, hi, pitch)
    tol = 0.35 + 0.5 * pitch
    sup, lod = pick(P.screws, fem["support"]), pick(P.screws, fem["load"])
    w_sup = FL.select_patch_weights(mesh["points"], mesh["tri"], on_bores(sup, tol))
    w_load = FL.select_patch_weights(mesh["points"], mesh["tri"], on_bores(lod, tol))
    if (w_load > 0).sum() < 10 or (w_sup > 0).sum() < 10:
        raise RuntimeError(f"{option}: patch too small (load {(w_load > 0).sum()}, support {(w_sup > 0).sum()})")
    wr = wrenches(fem)
    rows = FC.solve(mesh, [w_sup], w_load, np.asarray(fem["origin"], float), wr, MAT, 0, rigid_load=True)
    keys = ("p99_strength_ratio", "p99_layer_ratio", "p99_vm_MPa", "peak_vm_MPa", "max_displacement_mm", "peak_vm_location_mm")
    cases = {}
    for c, r in rows.items():
        row = {k: r[k] for k in keys if k in r}
        row["PETG-CF_p99_strength_ratio_est"] = round(r["p99_strength_ratio"] * PETG_SCALE, 2)
        cases[c] = row
    worst = min(cases, key=lambda c: cases[c]["p99_strength_ratio"])
    return dict(option=option, name=PT.NAMES[option], pitch_mm=pitch, voxel_volume_mm3=mesh["volume_mm3"],
                nodes=int(len(mesh["points"])), tets=int(len(mesh["tet"])), support=f"{fem['support'][0]} bores "
                f"({len(sup)} screws, {(w_sup > 0).sum()} nodes)", load=f"{fem['load'][0]} bores ({len(lod)} screws, "
                f"{(w_load > 0).sum()} nodes)", origin_mm=np.round(fem["origin"], 1).tolist(), cases=cases,
                worst_case=worst, worst_p99_strength_ratio=cases[worst]["p99_strength_ratio"], seconds=round(time.time() - t0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--pitch", type=float, default=0.6)
    a = ap.parse_args()
    opts = [o for k, (_, os_, _) in PT.PAIRS.items() for o in os_]
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    out["_doc"] = __doc__.strip().splitlines()[0]
    for o in a.only or opts:
        print(f"== {o}", flush=True)
        try:
            r = run(o, a.pitch)
        except RuntimeError as e:
            out[o] = dict(error=str(e)); print(" ", e, flush=True)
            OUT.write_text(json.dumps(out, indent=1, default=float) + "\n")
            continue
        out[o] = r
        OUT.write_text(json.dumps(out, indent=1, default=float) + "\n")
        print(f"  {r['tets']} tets {r['seconds']} s  " + "  ".join(
            f"{c} s{v['p99_strength_ratio']} d{v['max_displacement_mm']}" for c, v in r["cases"].items()), flush=True)


if __name__ == "__main__":
    main()
