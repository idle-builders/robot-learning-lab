"""Pictures of every part contact at given joint angles: the owner sees each collision before a range is changed.

For each case (manifest, JOINT=deg, ...) every part the moving joints carry is posed and intersected exactly with every
other part of the body (manifold boolean, mm3); each pair that overlaps by more than MIN_MM3 gets one PNG: the limb in
grey for context, the two parts coloured, the shared volume in red, two close-ups beside it, and the overlap and its
mean thickness (2 V / A) in the title. Parts that already overlap at neutral are reported as such (static overlaps are not motion contacts).

    .venv/bin/python -B robot/body/checks/contact_views.py --manifest PATH --label NAME --out DIR R_knee=105 [R_elbow=95 ...]

Writes DIR/<label>-<joint>-<deg>-<partA>__<partB>.png and DIR/<label>-<joint>-<deg>.json (pairs, mm3, depth).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import trimesh

# CONTACT_VIEWS_BODY: another checkout's robot/body, so its manifest's meshes resolve there (a worktree's body)
sys.path.insert(0, os.environ.get("CONTACT_VIEWS_BODY", str(Path(__file__).resolve().parents[1])))
from checks import bodylib as BL  # noqa: E402

MIN_MM3 = 0.5
DRAW_FACES = 6000


def moved_links(body, joints):
    """Links downstream of any of the joints."""
    kids = {}
    for j in body.joints.values():
        kids.setdefault(j["parent"], []).append(j["child"])
    out, todo = set(), [body.joints[j]["child"] for j in joints]
    while todo:
        link = todo.pop()
        if link not in out:
            out.add(link)
            todo += kids.get(link, [])
    return out


def posed(body, name, q):
    m = body.mesh(name).copy()
    m.apply_transform(body.link_T(body.parts[name]["owning_link"], q))
    return m


def overlap(a, b):
    """(shared volume as a Trimesh or None, note). Exact manifold boolean through the checks' own reader (bodylib.to_mf,
    which takes meshes trimesh calls open); a pair it cannot read is reported with its closest approach, never dropped."""
    if not (np.all(a.bounds[0] <= b.bounds[1]) and np.all(b.bounds[0] <= a.bounds[1])):
        return None, None
    ma, mb = BL.to_mf(a), BL.to_mf(b)
    if ma is None or mb is None:
        d = float(trimesh.proximity.closest_point(b, a.sample(4000))[1].min())
        return None, (f"not measurable ({'moving' if ma is None else 'fixed'} mesh not a closed manifold), closest {d:.2f} mm"
                      if d < 1. else None)
    x = (ma ^ mb).to_mesh()
    if not len(x.tri_verts):
        return None, None
    x = trimesh.Trimesh(np.asarray(x.vert_properties)[:, :3], np.asarray(x.tri_verts), process=True)
    return (x, None) if x.volume > MIN_MM3 else (None, None)


def light(m):
    return m.simplify_quadric_decimation(face_count=DRAW_FACES) if len(m.faces) > DRAW_FACES else m


def draw(ax, m, color, alpha):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    m = light(m)
    pc = Poly3DCollection(m.vertices[m.faces], facecolor=color, edgecolor="none", alpha=alpha)
    ax.add_collection3d(pc)


def frame(ax, lo, hi, elev, azim):
    c, r = (lo + hi) / 2, max(hi - lo) / 2
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("x mm"); ax.set_ylabel("y mm"); ax.set_zlabel("z mm")


def picture(path, title, context, a, b, x, na, nb):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(16, 6))
    lo = np.min([m.bounds[0] for m in context + [a, b]], 0)
    hi = np.max([m.bounds[1] for m in context + [a, b]], 0)
    c = x.bounds.mean(0)
    zr = max(20., float(max(x.extents)) * .7)
    for i, (elev, azim, close) in enumerate(((15, -60, False), (10, -90, True), (10, 0, True))):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        if not close:
            for m in context:
                draw(ax, m, "#bbbbbb", .15)
        draw(ax, a, "#3b75af", .35 if close else .5)
        draw(ax, b, "#e0a030", .35 if close else .5)
        draw(ax, x, "#d62728", .9)
        pts = x.sample(1500)
        ax.scatter(*pts.T, s=1.5, c="#d62728", depthshade=False, zorder=10)
        if close:
            frame(ax, c - zr, c + zr, elev, azim)
        else:
            frame(ax, lo, hi, elev, azim)
        ax.set_title(["limb at this angle", "close-up from the side (looking along +y)", "close-up from the front (looking along -x)"][i], fontsize=10)
    fig.suptitle(f"{title}\nblue {na}  x  orange {nb}  -  red: shared volume", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("pose", nargs="+", help="JOINT=deg")
    a = ap.parse_args()
    man = json.loads(Path(a.manifest).read_text())
    body = BL.Body(man)
    q = {k: float(v) for k, v in (p.split("=") for p in a.pose)}
    moving = moved_links(body, q)
    mov = sorted(n for n, p in body.parts.items() if p["owning_link"] in moving)
    fix = sorted(n for n in body.parts if n not in mov)
    a.out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.label}-" + "-".join(f"{k}{v:g}" for k, v in q.items())
    rows = []
    for n in mov:
        A, A0 = posed(body, n, q), posed(body, n, {})
        for f in fix:
            B = posed(body, f, {})
            x, note = overlap(A, B)
            if note:
                rows.append(dict(moving=n, fixed=f, note=note))
                print(f"{n} x {f}: {note}", flush=True)
            if x is None:
                continue
            x0, _ = overlap(A0, B)
            static = float(x0.volume) if x0 is not None else 0.
            depth = float(2 * x.volume / x.area)  # mean thickness of the shared volume
            rows.append(dict(moving=n, fixed=f, overlap_mm3=round(float(x.volume), 1), neutral_overlap_mm3=round(static, 1),
                             mean_thickness_mm=round(depth, 2)))
            if x.volume - static <= MIN_MM3:
                continue
            ctx = [posed(body, m, q) for m in mov if m != n][:40]
            png = a.out / f"{tag}-{n}__{f}.png"
            picture(png, f"{a.label}: {', '.join(f'{k} {v:g} deg' for k, v in q.items())}; overlap {x.volume:.0f} mm3, "
                    f"mean thickness {depth:.2f} mm (neutral {static:.0f} mm3)", ctx, A, B, x, n, f)
            rows[-1]["png"] = str(png)
            print(f"{n} x {f}: {x.volume:.1f} mm3 -> {png}", flush=True)
    (a.out / f"{tag}.json").write_text(json.dumps(dict(manifest=a.manifest, pose_deg=q, pairs=rows), indent=1) + "\n")
    print(f"{sum(1 for r in rows if 'overlap_mm3' in r)} overlapping pairs ({sum(1 for r in rows if 'png' in r)} new with motion), "
          f"{sum(1 for r in rows if 'note' in r)} not measurable")


if __name__ == "__main__":
    main()
