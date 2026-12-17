"""FEM of the RS05 design-kit patterns (patterns.py) on their two actuators, to rank the options of each pair
(owner 2026-12-08: "run simulations and FEM to decide which shapes work the best").

Each part is meshed straight from its distance field: linear tets from a voxel fill at PITCH (six per cube, conforming;
the same as leg_flush_fem.py, so every option of a pair is meshed alike and compared at one pitch). The driving side
is held on its screw bores (the sleeve walls), the driven side is a rigid load patch on its screw bores, loaded at the
    driven drum centre or the midpoint between the servo's horn and idler seats:

  A shin        held on the knee output's 6 M4 bores; load on the ankle drum's bores
  B thigh       held on the roll case cheeks' 4 M2 bores; load on the knee drum's bores
  F shoulder    held on the chassis inserts' bores (F5: on the bonded tray footprint); load on the drum's
                back-face bores
  G shoulder    as C, on the shoulder-pitch output and the shoulder-roll horn and idler
  C hip Y       held on the hip-pitch output's 6 M4 bores; load on the roll horn and idler bores (8 M3)
  D upper arm   held on the yaw horn's 4 M3 bores; load on the elbow drum's bores
  E ankle Y     held on the ankle output's 6 M4 bores; load on the foot-roll horn and idler bores (8 M3)
  H hip yaw     held on the yaw horn's 4 M3 bores; load on the hip-pitch drum's back-face bores
  I forearm     held on the elbow output's 6 M4 bores; load on the bonded seam to the kept forearm column (z 196)
  J turned arm  held on the yaw horn's 4 M3 bores; load on the turned drum's back-face bores at the elbow axis (stall
                about the drum's axis: the motor case's reaction)
  K bevel fore  K3: held on the 3 M3 insert bores (the screws through the spigot and the gear); load on the bonded seam to
                the column (z 192)
  K3H           the built forearm part (rs05_body.py: K3 with its bridge over the hand servo and the kept mount's cheeks,
                voxelized from artifacts/robot/body/rs05/parts/R_forearm_elbow_bevel.stl): held as K3; load on the 4 M2
                case screws' sleeve bores in the cheeks that carry the hand servo, at their centre (the hand load path)
  L gearbox     L4: held on the RS05 front ring's 4 M3 bores; load on the 688's and the 6704's seats as one rigid patch at
                the elbow axis. Its stall case (5.5 N m about the elbow axis through the bearing seats) stands in for the
                bevel mesh's reaction, which in the real housing closes between the pinion (the motor's ring) and the gear (the
                bearings)

The C, E and G idlers can rotate about the roll axis, so the horn carries the roll torque.

Load cases (N, N mm, the body frame: x lateral, y back, z up), as leg_flush_fem.py:
  stall        5.5 N m about the joint axis of the drum the part grips (RS05 peak torque)
  landing      stall plus 160 N up (5.45 kg at 3 g on one leg); the arm (D) takes the same as a stand-in for a fall onto
               the hands
  fall_side    160 N along x (a side fall onto the limb)
  knock_fore   60 N along y
  roll_stall   4.9 N m on C and G (STS3250) and 1.9 N m on E (ST3215-C047), about the horn axis

Material Bambu PAHT-CF solved with a common x layer normal for comparisons. The print study chooses the build
direction separately by support area. PETG-CF strength ratios are estimated by scaling the PAHT-CF strength ratios
by 59 / 88 (in-plane material strengths). Writes robot/body/rs05/kit/patterns-fem.json: p99 strength and layer ratios,
stress and maximum displacement per case. Measurements only; nothing accepts or rejects.

    python3 infra/tools/memguard.py --timeout-s 5400 -- .venv/bin/python -B robot/body/rs05/kit/patterns_fem.py [--only A1 ...] [--pitch 0.5]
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
MAT_FOR = {"J3": "Aluminium 6061-T6"}   # J3, the horn adapter, is milled: printed, its 2.2 mm flanges break in a side fall (0.75)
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
    dropped = sorted((round(float(c) * pitch ** 3) for i, c in enumerate(cnt) if i != np.argmax(cnt) and c * pitch ** 3 >= 1.0),
                     reverse=True)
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
                mat_ids=np.ones(len(tet), np.int64), volume_mm3=round(len(cells) * pitch ** 3, 0), dropped_mm3=dropped)


def on_bores(screws, tol):
    """Boundary facets on the sleeve bore walls of these screws (within tol of the bore radius, along the bore)."""
    def pred(c, v):
        if v.shape[1] != 3:  # the generic selector's fallback has no boundary face normals
            return np.zeros(len(c), bool)
        normal = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        hit = np.zeros(len(c), bool)
        for s in screws:
            o = s["out"] / np.linalg.norm(s["out"])
            d = c - s["p"]
            t = d @ o
            r = np.linalg.norm(d - t[:, None] * o, axis=1)
            # Voxel walls are stair-stepped. Exclude the mating and head-seat faces,
            # while keeping the wall facets of the tilted shoulder screw bores.
            hit |= ((np.abs(r - PT.SLEEVE[s["thread"]][0]) < tol)
                    & (t > 0) & (t < s["t"]) & (np.abs(normal @ o) < 0.5))
        return hit
    return pred


def on_faces(regions, tol):
    """Boundary facets aligned with each bond plane and within its footprint. Allow voxel tolerance only in depth."""
    def pred(c, v):
        if v.shape[1] != 3:
            return np.zeros(len(c), bool)
        normal = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        hit = np.zeros(len(c), bool)
        for r in regions:
            axis = r["axis"]
            tangent = [i for i in range(3) if i != axis]
            lo, hi = np.asarray(r["lo"])[tangent], np.asarray(r["hi"])[tangent]
            inside = np.all((c[:, tangent] >= lo) & (c[:, tangent] <= hi), axis=1)
            hit |= inside & (np.abs(c[:, axis] - r["plane"]) <= tol) & (np.abs(normal[:, axis]) > 0.9)
        return hit
    return pred


def on_cyls(cyls, tol):
    """Boundary facets on cylinder walls {p, axis, r, t0, t1} (a shaft or bearing bore)."""
    def pred(c, v):
        if v.shape[1] != 3:
            return np.zeros(len(c), bool)
        hit = np.zeros(len(c), bool)
        for cy in cyls:
            a = np.asarray(cy["axis"], float) / np.linalg.norm(cy["axis"])
            d = c - np.asarray(cy["p"], float)
            t = d @ a
            r = np.linalg.norm(d - t[:, None] * a, axis=1)
            hit |= (np.abs(r - cy["r"]) < tol) & (t > cy["t0"]) & (t < cy["t1"])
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
    if "roll" in fem:
        axis, torque = fem["roll"]
        w["roll_stall"] = [0, 0, 0, *(torque * axis)]
    return {k: np.asarray(v, float) for k, v in w.items()}


def built_k3h(pitch):
    """K3H: the built forearm part as an occupancy field, K3's insert screws as support, the hand case screws as load."""
    sys.path.insert(0, str(ROOT / "robot/body/bom"))
    from bodylib import Body

    manifest = ROOT / "artifacts/robot/body/rs05/assembly-parts-rs05.json"
    body = Body(json.loads(manifest.read_text()))
    name = "R_forearm_elbow_bevel"
    m = body.mesh(name)
    # Use the actual ends of the four x-axis sleeves to select the bore walls.
    tubes = body.mesh(f"{name}_steel_sleeves").split()
    if len(tubes) != 4:
        raise RuntimeError(f"K3H: expected four hand case sleeves, found {len(tubes)}")
    bounds_by_bore = sorted((tube.bounds for tube in tubes), key=lambda b: (b[:, 0].mean(), b[:, 1].mean()))
    split_x = np.mean([b[:, 0].mean() for b in bounds_by_bore])
    hand_screws = []
    for i, bounds in enumerate(bounds_by_bore):
        p = bounds.mean(axis=0)
        medial = p[0] < split_x
        p[0] = bounds[int(medial), 0]
        hand_screws.append(dict(id=f"hand.case.{i + 1}", act="hand", thread="M2", p=p,
                                out=np.array([-1.0 if medial else 1.0, 0, 0]), t=float(np.ptp(bounds[:, 0]))))
    if len(m.faces) > 80000:             # the built mesh has ~400k faces; voxelizing it whole runs past 24 GB
        m = m.simplify_quadric_decimation(face_count=80000)
    vg = m.voxelized(pitch).fill()
    P, _, _, _, _ = PT.pair_K("K3")
    P.screws = [s for s in P.screws if s["act"] == "bevel_gear"] + hand_screws
    c = np.mean([bounds.mean(axis=0) for bounds in bounds_by_bore], axis=0)
    fem = dict(support=("bevel_gear", None), load=("hand", None), origin=c, axis=np.array([1.0, 0, 0]))
    return P, (lambda Q: np.where(vg.is_filled(np.asarray(Q, float).reshape(-1, 3)), -1.0, 1.0).reshape(np.shape(Q)[:-1])), \
        (m.bounds[0] - 1.0, m.bounds[1] + 1.0), fem


def run(option, pitch):
    from checks import fem_core as FC
    from checks import fem_lib as FL
    t0 = time.time()
    if option == "K3H":
        P, f, (lo, hi), fem = built_k3h(pitch)
    else:
        fn = PT.PAIRS[option[0]][0]
        P, acts, motion, (lo, hi), fem = fn(option)
        f = P.sdf()
    mesh = voxel_mesh(f, lo, hi, pitch)
    tol = 0.35 + 0.5 * pitch
    sup, lod = pick(P.screws, fem["support"]), pick(P.screws, fem["load"])
    if "seat" in fem:   # held on faces bonded to the neighbour (a grip printed as part of it)
        w_sup = FL.select_patch_weights(mesh["points"], mesh["tri"], on_faces(fem["seat"], 0.5 * pitch + 0.1))
    else:
        w_sup = FL.select_patch_weights(mesh["points"], mesh["tri"], on_bores(sup, tol))
    if "support_cyl" in fem:   # K: also held on the shaft's bore
        w_sup = w_sup + FL.select_patch_weights(mesh["points"], mesh["tri"], on_cyls(fem["support_cyl"], tol))
    points, tri = mesh["points"], mesh["tri"]
    release = []
    if "roll" in fem:
        idler = FL.select_patch_weights(points, tri, on_bores([s for s in lod if ".idler-" in s["id"]], tol))
        horn = FL.select_patch_weights(points, tri, on_bores([s for s in lod if ".horn+" in s["id"]], tol))
        if not idler.any() or not horn.any():
            raise RuntimeError(f"{option}: missing horn or idler bore patch")
        release.append(dict(nodes=np.flatnonzero(idler), axis=fem["roll"][0], point=fem["origin"]))
        w_load = idler + horn
    elif "load_seat" in fem:   # loaded through a face bonded to the part it joins (I: the kept forearm column)
        w_load = FL.select_patch_weights(points, tri, on_faces(fem["load_seat"], 0.5 * pitch + 0.1))
    elif option == "K3H":
        bore_patches = [FL.select_patch_weights(points, tri, on_bores([s], tol)) for s in lod]
        hand_bore_nodes = [int(np.count_nonzero(patch)) for patch in bore_patches]
        if min(hand_bore_nodes) < 10:
            raise RuntimeError(f"K3H: hand bore patch too small (nodes per bore: {hand_bore_nodes})")
        w_load = sum(bore_patches)
    else:
        w_load = FL.select_patch_weights(points, tri, on_bores(lod, tol))
    if "load_cyl" in fem:      # L: bearing seats and insert holes as (part of) the rigid load patch
        w_load = w_load + FL.select_patch_weights(points, tri, on_cyls(fem["load_cyl"], tol))
    if (w_load > 0).sum() < 10 or (w_sup > 0).sum() < 10:
        raise RuntimeError(f"{option}: patch too small (load {(w_load > 0).sum()}, support {(w_sup > 0).sum()})")
    wr = wrenches(fem)
    mat = MAT_FOR.get(option, MAT)
    rows = FC.solve(mesh, [w_sup], w_load, np.asarray(fem["origin"], float), wr, mat, 0, rigid_load=True, release=release)
    keys = ("p99_strength_ratio", "p99_layer_ratio", "p99_vm_MPa", "peak_vm_MPa", "max_displacement_mm", "peak_vm_location_mm")
    cases = {}
    for c, r in rows.items():
        row = {k: r[k] for k in keys if k in r}
        if mat == MAT:
            row["PETG-CF_p99_strength_ratio_est"] = round(r["p99_strength_ratio"] * PETG_SCALE, 2)
        cases[c] = row
    worst = min(cases, key=lambda c: cases[c]["p99_strength_ratio"])
    if mesh["dropped_mm3"]:
        print(f"  {option}: separate bodies left out of the solve: {mesh['dropped_mm3']} mm3", flush=True)
    return dict(option=option, name=PT.NAMES.get(option, "K3 as built: with its bridge and the kept hand mount's cheeks"), material=mat, pitch_mm=pitch, voxel_volume_mm3=mesh["volume_mm3"],
                separate_bodies_left_out_mm3=mesh["dropped_mm3"],
                nodes=int(len(mesh["points"])), tets=int(len(mesh["tet"])),
                support=(f"bonded faces ({(w_sup > 0).sum()} nodes)" if "seat" in fem else
                         f"{fem['support'][0]} bores ({len(sup)} screws, {(w_sup > 0).sum()} nodes)"), load=f"{fem['load'][0]} bores ({len(lod)} screws, "
                f"{(w_load > 0).sum()} nodes)" + (" on the bonded seam" if "load_seat" in fem else ""), origin_mm=np.round(fem["origin"], 1).tolist(), cases=cases,
                **({"hand_bore_nodes": hand_bore_nodes} if option == "K3H" else {}),
                worst_case=worst, worst_p99_strength_ratio=cases[worst]["p99_strength_ratio"], seconds=round(time.time() - t0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--pitch", type=float, default=0.5)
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
