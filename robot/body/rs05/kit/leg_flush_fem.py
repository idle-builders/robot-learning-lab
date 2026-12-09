"""RS05 flush leg (APE0_LEG_FLUSH=1): FEM of the built knee and ankle connectors, alone and joined to their shell walls.

The kit test pieces (connector_fem.py) clamp a straight 60 mm link. This takes the parts the builder made, in the body
frame, and loads them where the next RS05 loads them:

  shin        R_shin_rs05: the lateral flush plate from the knee flange to the ankle drum. Clamped on the knee horn bores
              (6 x M4: the knee output drives it); the ankle drum is a rigid load patch on its 4 back-face M3 bores.
  shin_shell  the same plate joined to both shin covers along its seat (the 0.1 mm seat gap closes in the voxel fill): the
              shell-connector channel of pattern P1, as if the covers were bonded to the plate.
  thigh       R_thigh_rs05: the medial knee cap and web on today's roll cage. Clamped on the cage top (its z >= top - 3 mm
              band: the hip roll side); the knee drum is a rigid load patch on its 4 back-face M3 bores.
  thigh_shell the same joined to both thigh shells along its seat.
  coupler     R_ankle_coupler_rs05: the medial ankle flange plate and bridge into today's foot-roll grip. Clamped on the
              grip bottom (z <= bottom + 3 mm: the foot roll side); the ankle output is a rigid load patch on its 6 M4 bores.
              As built (2026-12-08) the foot boot's roll sweep cuts the bridge, so plate and grip are two bodies (the RS05
              body's U coupler too) and the setup records that instead of a result.

Load cases (wrench on the patch, at the loading drum's centre, N and N mm; the body frame: x lateral, y back, z up):
    stall        RS05 peak torque 5.5 N m about the joint axis (x)
    landing      stall plus 160 N up the leg (5.45 kg at 3 g on one leg)
    fall_side    160 N along the joint axis (a side fall onto the leg)
    knock_fore   60 N fore-aft

Mesh: linear tets made straight from a voxel fill of the parts (PITCH, six per cube), for every setup alike. The covers
are open meshes of many pieces whose fused surface gmsh rejects, and a surface mesh at h 1.5 mm locks in bending: on the
bare shin plate it gave a side-fall displacement of 4.1 mm against 5.3 / 6.1 / 5.66 / 5.74 mm for voxels of 0.6 / 0.45 /
0.35 / 0.28 mm (strength ratio 2.41 against 1.98 / 1.96 at 0.35 / 0.28). The default PITCH is 0.5: at 0.35 the joined
thigh needs over 2 h, and the mean load-patch displacement moves about 20 % between 0.35, 0.5 and 0.7 mm anyway, so
compare setups at one pitch. A voxel fill is about 4 % more volume than the parts (a skin up to half a cell proud).

Writes robot/body/rs05/kit/leg-flush-fem.json: mass, p99 strength and layer ratios (layers normal to x: every part prints
flat on its plate) and the largest displacement per material and case. Measurements only.

    APE0_ELBOW_MOTOR=rs05 APE0_ELBOW_SLIM=1 APE0_LEG_FLUSH=1 python3 infra/tools/memguard.py --timeout-s 3000 -- \
        .venv/bin/python -B robot/body/rs05/kit/leg_flush_fem.py --parts DIR [--only NAME ...]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "robot/body"))
sys.path.insert(0, str(ROOT / "robot/body/checks"))
sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("APE0_LEG_FLUSH", "1")
import rs05_cheek_body as B  # noqa: E402
from design_kit import connector as KC  # noqa: E402
from design_kit import shell as KS  # noqa: E402

OUT = HERE / "leg-flush-fem.json"
MATERIALS = ["Bambu PAHT-CF", "Bambu PETG-CF"]
DENSITY = {"Bambu PAHT-CF": 1.20e-3, "Bambu PETG-CF": 1.29e-3}
M3 = KC.SLEEVES["M3"][0]


def wrenches():
    return dict(stall=[0, 0, 0, 5500.0, 0, 0], landing=[0, 0, 160.0, 5500.0, 0, 0],
                fall_side=[160.0, 0, 0, 0, 0, 0], knock_fore=[0, 60.0, 0, 0, 0, 0])


def bores(key, kind, r):
    """Bore axes (y, z) of drum `key`'s `kind` holes in the body frame, with radius r (all bores run along x)."""
    P = B.local_to_world(B.drum_T(key), B.holes(kind))
    return P[:, 1:], r


BORE_TOL = [0.35]   # how far a patch facet's centroid may lie off a bore wall, mm (a voxel skin needs about the cell size)


def on_bores(spec, x0=-1e9, x1=1e9):
    P, r = spec
    def pred(c, _v):
        d = np.min(np.hypot(c[:, 1, None] - P[None, :, 0], c[:, 2, None] - P[None, :, 1]), axis=1)
        return (np.abs(d - r) < BORE_TOL[0]) & (c[:, 0] > x0) & (c[:, 0] < x1)
    return pred


def rasterize(U, b0, n, pitch):
    """Occupancy of manifold U at the cell centres of the grid (b0, n, pitch): even-odd over each z slice's outlines."""
    from skimage.draw import polygon2mask
    occ = np.zeros(n, bool)
    for k in range(n[2]):
        for poly in U.slice(b0[2] + (k + 0.5) * pitch).to_polygons():
            occ[:, :, k] ^= polygon2mask(n[:2], (np.asarray(poly) - b0[:2]) / pitch - 0.5)
    return occ


def voxel_fill(parts, pitch):
    """Occupancy of the union of `parts` on a `pitch` grid, the largest connected body only (the covers carry loose
    fragments where the old covers were cut round the knee; their volumes are returned). Also which cells are the first
    part's (the connector). Returns occ, conn, grid origin (cell corner), the union's volume and the dropped volumes."""
    from scipy.ndimage import label
    U = sum((KS.to_manifold(p) for p in parts[1:]), KS.to_manifold(parts[0]))
    b0 = np.asarray(U.bounding_box()[:3]) - pitch
    n = np.ceil((np.asarray(U.bounding_box()[3:]) + pitch - b0) / pitch).astype(int)
    occ = rasterize(U, b0, n, pitch)
    lab, nb = label(occ)
    cnt = np.bincount(lab.ravel())[1:]
    keep = np.argmax(cnt) + 1
    dropped = sorted((round(float(c) * pitch ** 3, 0) for i, c in enumerate(cnt) if i + 1 != keep and c * pitch ** 3 >= 1.0), reverse=True)
    occ = lab == keep
    conn = rasterize(KS.to_manifold(parts[0]), b0, n, pitch) & occ if len(parts) > 1 else occ
    return occ, conn, b0, float(U.volume()), dropped


KUHN = [(0, 1, 3, 7), (0, 1, 5, 7), (0, 2, 3, 7), (0, 2, 6, 7), (0, 4, 5, 7), (0, 4, 6, 7)]   # cube corners, bit i = axis i


def voxel_mesh(parts, pitch=0.5):
    """Linear tets straight from the voxel fill of `parts` (six per cube along its main diagonal: conforming between cubes)
    and the boundary squares as triangles. No surface meshing, so a fused shell and its connector need no clean surface;
    the skin is stair-stepped at `pitch` (walls of 2.1 mm are about 4 cells)."""
    occ, conn, b0, vol, dropped = voxel_fill(parts, pitch)
    cells = np.argwhere(occ)
    corner = np.array([[(c >> 0) & 1, (c >> 1) & 1, (c >> 2) & 1] for c in range(8)])
    allc = (cells[:, None, :] + corner[None]).reshape(-1, 3)
    uniq, inv = np.unique(allc, axis=0, return_inverse=True)
    cid = inv.reshape(-1, 8)
    tet = np.concatenate([cid[:, list(t)] for t in KUHN])
    pts = b0 + uniq * pitch
    v = pts[tet]
    neg = np.einsum("ij,ij->i", np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), v[:, 3] - v[:, 0]) < 0
    tet[neg] = tet[neg][:, [0, 2, 1, 3]]
    pad = np.pad(occ, 1)
    tri = []
    for ax in range(3):
        for sgn in (-1, 1):
            sh = np.roll(pad, -sgn, axis=ax)[1:-1, 1:-1, 1:-1]
            f = cells[~sh[tuple(cells.T)]]
            quad = [c for c in range(8) if ((c >> ax) & 1) == (1 if sgn > 0 else 0)]
            q = cid[np.flatnonzero(~sh[tuple(cells.T)])][:, quad]
            tri += [q[:, [0, 1, 3]], q[:, [0, 3, 2]]]
    tri = np.concatenate(tri)
    in_conn = np.tile(conn[tuple(cells.T)], len(KUHN))   # tet i lies in cell i % len(cells)
    return dict(points=pts, tet=tet.astype(np.int64), tri=tri.astype(np.int64), mat_ids=np.ones(len(tet), np.int64),
                in_conn=in_conn, volume_mm3=round(len(cells) * pitch ** 3, 0), union_mm3=round(vol, 0), dropped_mm3=dropped)


def setups(parts):
    def load(n):
        return trimesh.load(parts / f"{n}.stl", force="mesh")
    kn, an = B.DRUMS["knee"], B.DRUMS["ankle_pitch"]
    knee_c = np.array([kn["face_x"] - 0.5 * (B.FACE_Z - B.BACK_Z), *kn["yz"]])
    ankle_c = np.array([an["face_x"] - 0.5 * (B.FACE_Z - B.BACK_Z) * an.get("out", 1), *an["yz"]])
    shin, thigh, coup = load("R_shin_rs05"), load("R_thigh_rs05"), load("R_ankle_coupler_rs05")
    shin_cov = [load("R_shin_front_hard_cover"), load("R_shin_back_hard_cover")]
    thigh_cov = [load("R_thigh_shell_front"), load("R_thigh_shell_back")]
    sx = (shin.bounds[0][0] - 0.5, shin.bounds[1][0] + 0.5)
    tx = (thigh.bounds[0][0] - 0.5, B.L_X_MED + B.PLATE_T + 0.5)

    def shin_case(*m):
        return dict(parts=list(m), origin=ankle_c, support=on_bores(bores("knee", "horn", 2.2), *sx),
                    load=on_bores(bores("ankle_pitch", "back", M3), *sx))

    def thigh_case(*m):
        top = thigh.bounds[1][2]
        return dict(parts=list(m), origin=knee_c, support=lambda c, _v: c[:, 2] > top - 3.0,
                    load=on_bores(bores("knee", "back", M3), *tx))
    bot = coup.bounds[0][2]
    return {
        "shin": lambda: shin_case(shin),
        "shin_shell": lambda: shin_case(shin, *shin_cov),
        "thigh": lambda: thigh_case(thigh),
        "thigh_shell": lambda: thigh_case(thigh, *thigh_cov),
        "coupler": lambda: dict(parts=[coup], origin=ankle_c, support=lambda c, _v: c[:, 2] < bot + 3.0,
                                load=on_bores(bores("ankle_pitch", "horn", 2.2))),
    }


def run(name, st, pitch):
    from checks import fem_core as FC
    from checks import fem_lib as FL
    t0 = time.time()
    BORE_TOL[0] = 0.35 + 0.5 * pitch
    mesh = voxel_mesh(st["parts"], pitch)
    pts, tri = mesh["points"], mesh["tri"]
    w_load = FL.select_patch_weights(pts, tri, st["load"])
    w_sup = FL.select_patch_weights(pts, tri, st["support"])
    on_conn = np.zeros(len(pts), bool)   # hold and load the connector's own walls only: a cover wall that happens to lie on a
    on_conn[mesh["tet"][mesh["in_conn"]].ravel()] = True   # bore circle must not move the joined case's boundary
    w_load, w_sup = w_load * on_conn, w_sup * on_conn
    if (w_load > 0).sum() < 10 or (w_sup > 0).sum() < 10:
        raise RuntimeError(f"{name}: patch too small (load {(w_load > 0).sum()}, support {(w_sup > 0).sum()} nodes) on the largest "
                           f"connected body; left out as separate bodies: {mesh['dropped_mm3']} mm3")
    wr = {k: np.asarray(v, float) for k, v in wrenches().items()}
    vol = mesh["union_mm3"]
    res = dict(volume_mm3=vol, voxel_volume_mm3=mesh["volume_mm3"], loose_fragments_left_out_mm3=mesh["dropped_mm3"],
               pitch_mm=pitch, nodes=int(len(pts)), tets=int(len(mesh["tet"])), load_patch_nodes=int((w_load > 0).sum()),
               support_nodes=int((w_sup > 0).sum()), origin_mm=np.round(st["origin"], 2).tolist(), materials={})
    keys = ("p99_strength_ratio", "p99_layer_ratio", "p99_vm_MPa", "peak_vm_MPa", "max_displacement_mm", "peak_vm_location_mm")
    lp = w_load > 0
    regions = dict(connector=mesh["in_conn"], shell=~mesh["in_conn"])
    ref = {m: FC.materials()[m]["fem"]["tensile_XY_MPa"] for m in MATERIALS}
    m0 = MATERIALS[0]
    cases0 = {}
    with tempfile.TemporaryDirectory() as td:
        for case, w in wr.items():    # one solve per case: its fields give the patch's motion and each region's stress
            fp = Path(td) / f"{case}.npz"
            row = FC.solve(mesh, [w_sup], w_load, st["origin"], {case: w}, m0, 0, rigid_load=True, field_path=fp, field_case=case)[case]
            f = np.load(fp)
            c = {k: row[k] for k in keys}
            c["load_patch_displacement_mm"] = round(float(np.linalg.norm(f["displacement_mm"][lp], axis=1).mean()), 4)
            for rn, sel in regions.items():
                if sel.any():
                    p99 = float(np.percentile(f["von_mises_MPa"][sel], 99))
                    c[f"{rn}_p99_vm_MPa"] = round(p99, 3)
                    c[f"{rn}_p99_strength_ratio"] = round(ref[m0] / max(p99, 1e-6), 2)
            cases0[case] = c
    res["materials"][m0] = dict(mass_g=round(vol * DENSITY[m0], 1), cases=cases0)
    for mat in MATERIALS[1:]:         # whole-body rows solved; patch and region values scaled by this case's whole-body ratios
        rows = FC.solve(mesh, [w_sup], w_load, st["origin"], wr, mat, 0, rigid_load=True)
        cs = {}
        for case, r in rows.items():
            c = {k: r[k] for k in keys}
            a, b = cases0[case], r
            c["load_patch_displacement_mm"] = round(a["load_patch_displacement_mm"] * b["max_displacement_mm"] / a["max_displacement_mm"], 4)
            for rn in regions:
                if f"{rn}_p99_vm_MPa" in a:
                    p99 = a[f"{rn}_p99_vm_MPa"] * b["p99_vm_MPa"] / a["p99_vm_MPa"]
                    c[f"{rn}_p99_vm_MPa"] = round(p99, 3)
                    c[f"{rn}_p99_strength_ratio"] = round(ref[mat] / max(p99, 1e-6), 2)
            cs[case] = c
        res["materials"][mat] = dict(mass_g=round(vol * DENSITY[mat], 1), cases=cs, scaled="load patch and region values: "
                                     f"{m0}'s fields times this material's whole-body ratio for the same case")
    res["seconds"] = round(time.time() - t0, 0)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", required=True, help="the flush build's parts directory")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--pitch", type=float, default=0.5)
    a = ap.parse_args()
    S = setups(Path(a.parts))
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    out["_doc"] = (__doc__.split("\n\n")[0] + " Setups and load cases: the script's docstring. Ratios: material strength "
                   "(in-plane 88 / 59 MPa, layer 64 / 38 MPa for PAHT-CF / PETG-CF) over the p99 stress.")
    out.pop("mesh_h_mm", None)
    out["voxel_pitch_mm"] = a.pitch
    out.setdefault("setups", {})
    for name in a.only or S:
        print(f"== {name}", flush=True)
        try:
            out["setups"][name] = run(name, S[name](), a.pitch)
        except RuntimeError as e:     # recorded, not fatal: the next setups still run
            out["setups"][name] = dict(error=str(e))
            OUT.write_text(json.dumps(out, indent=1))
            print(f"  {e}", flush=True)
            continue
        OUT.write_text(json.dumps(out, indent=1))
        r = out["setups"][name]
        for mat, m in r["materials"].items():
            print(f"  {mat:14s} {m['mass_g']:6.1f} g  " + "  ".join(
                f"{k} conn s{c.get('connector_p99_strength_ratio')} shell s{c.get('shell_p99_strength_ratio')} patch {c['load_patch_displacement_mm']}mm"
                for k, c in m["cases"].items()), flush=True)


if __name__ == "__main__":
    main()
