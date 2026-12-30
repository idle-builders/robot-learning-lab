"""One section of the declared body as a Claude 3D Builds design folder (named parts, covers, declared joints and ranges).

  Put the body together first: robot/body/components/README.md, 'The whole body'.
  .venv/bin/python -B robot/body/bom/build_3d_page.py --section Shoulder,Elbow,"Hand / wrist" --side R --cad CAD [--sweep]

The body manifest and definitions stay the source; the folder and the page made from it are disposable output, regenerated
here and never edited. CAD is the checksum-verified command of the 3D Builds artifact type (how to get it and how to
publish the folder: .agents/skills/ape-cad/references/claude-3d-builds.md). Writes OUT/NAME/ (default OUT:
.cache/work/3d-builds): project/ (the design), files.json (the publish call's `files`), look.png and build.log.

Printed parts and their sleeves go in as solids (STEP), other bought parts as one mesh each, and the fasteners of a link as
one mesh. A joint whose parent link has no part in the selection turns about a fixed frame. A driven joint (the neck linkage)
follows its driver at a constant ratio, or is held where that is too far from its table (printed as a note)."""
from __future__ import annotations

import argparse
import collections
import fnmatch
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "robot/body"), str(ROOT / "robot/body/bom")]

import build123d as bd  # noqa: E402
import trimesh  # noqa: E402

import bom_config  # noqa: E402
import definitions as DEF  # noqa: E402
from checks import bodylib as BL  # noqa: E402

FASTENER_ROLES = ("fastener", "fastener_proxy", "standard_fastener_reference", "nominal_hardware", "standard_nominal", "case_mount_spacer", "insert", "compression_limit_sleeves", "spacer")
HARDWARE_COLOR = [150, 155, 160]
SPLIT_ROLES = ("output", "battery_heatsink_fin", "cut_material", "cut_stock")      # one manifest part, separate pieces: a servo's shaft, horn and idler, ...
FRAME_TOL_MM = 0.6        # a native STEP whose box differs more from the manifest's is in another frame: the mesh is used
FOLLOW_TOL = 0.5          # deg or mm: a driven joint this close to a constant ratio follows its driver
SIMPLIFY_MM = 0.02        # bought parts' meshes are thinned until their surface has moved this far (page size); on the smooth
                          # printed covers it leaves visible flat triangles, so those keep every triangle
IMPORT_TRIANGLES, THINNED_TRIANGLES = 80000, 40000       # a mesh with more than the first may not import (a board of 116,000 did not): it is thinned to the second
OVERVIEW_EDGE_MM = 4.0    # whole-robot page: triangle size of the covers
SAME_SHAPE_MM = 0.4       # whole-robot page: bought parts this close share one file
LIGHT = {"printed": 5000, "bought": 2000, "hardware": 300}      # whole-robot page: most triangles of a part
LOCK_HOLD, FREE_HOLD = 50, {"N*m": 1, "hand": 0.3, "N": 20}      # Try it tab: what keeps a locked joint, and one a swipe may move
LIMBS = ("torso", "neck_and_head", "right_arm", "left_arm", "right_leg", "left_leg")
JOINT_LINE = r"^  joint (\w+) = \w+\(.*?limit: ([-\d.]+)\.\.([-\d.]+)( deg)?"      # a free joint of an assembly text
PUBLISH_MB, PUBLISH_FILES = 64, 255   # limits of one publish call
FIXED_TIME = "2026-12-24T12:00:00"      # written into the files instead of now, so an unchanged part gives an unchanged file
PAGE_FILES = 512          # most files of its own that a page may hold


def ident(name, taken):
    """A 3D Builds name: lower-case letters, digits and underscores, unique."""
    s = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "part"
    s = s if s[0].isalpha() else "p_" + s
    n, k = s, 2
    while n in taken:
        n, k = f"{s}_{k}", k + 1
    taken.add(n)
    return n


def native_solid(p):
    f = p.get("native_step")
    if not f or not BL.src(f).exists():
        return None
    s = bd.import_step(str(BL.src(f)))
    b, m = s.bounding_box(), p.get("bounds_mm")
    if m and max(abs(x - y) for x, y in zip((*b.min, *b.max), (*m[0], *m[1]))) > FRAME_TOL_MM:
        return None
    c = bd.Compound([*s.solids()])
    c.label, c.color = p["name"], bd.Color(*[x / 255 for x in (p.get("color") or [140, 140, 150])[:3]])
    return c


def thinned(m):
    """The mesh with fewer triangles (surface within SIMPLIFY_MM; or to THINNED_TRIANGLES), or as it is when it is no closed manifold."""
    import manifold3d as mf
    import numpy as np
    m = m.copy()
    m.merge_vertices()
    s = mf.Manifold(mf.Mesh(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32)))
    if s.status() != mf.Error.NoError or s.is_empty():
        return m
    s = s.simplify(SIMPLIFY_MM).to_mesh()
    m = trimesh.Trimesh(s.vert_properties[:, :3], s.tri_verts, process=False)
    return m if len(m.faces) <= IMPORT_TRIANGLES else fewer(m, THINNED_TRIANGLES)       # a detailed circuit board


def separate(m):
    """The separate solids of a mesh (a set of sleeves is one manifest part)."""
    import manifold3d as mf
    import numpy as np
    m = m.copy()
    m.merge_vertices()
    s = mf.Manifold(mf.Mesh(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32)))
    if s.status() != mf.Error.NoError or s.is_empty():
        return [m]
    out = [q.to_mesh() for q in s.decompose() if q.volume() > 0.05]
    return [trimesh.Trimesh(q.vert_properties[:, :3], q.tri_verts, process=False) for q in out] or [m]


def round_frame(m):
    """(frame, key) of a turned or hexagonal piece: its centre, z along its axis (a screw's head end up), x to a corner; the key is equal
    for equal pieces. (None, None) for another shape (a spring)."""
    import numpy as np
    w, v = np.linalg.eigh(m.moment_inertia)
    pair = min(((0, 1, 2), (1, 2, 0)), key=lambda p: abs(w[p[0]] - w[p[1]]))
    if abs(w[pair[0]] - w[pair[1]]) > 0.03 * w[2]:
        return None, None
    z, c = v[:, pair[2]], m.center_mass
    h = (m.vertices - c) @ z
    if abs(h.max() + h.min()) > 0.02:
        z = z * (1 if h.max() < -h.min() else -1)          # the centre of mass lies toward the head
        h = (m.vertices - c) @ z
    x = np.cross(z, [1, 0, 0] if abs(z[0]) < 0.8 else [0, 1, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    u, t = (m.vertices - c) @ x, (m.vertices - c) @ y
    rad = np.hypot(u, t)
    far = rad > 0.985 * rad.max()
    turn = np.angle(np.exp(6j * np.arctan2(t[far], u[far])).mean()) / 6
    x, y = x * np.cos(turn) + y * np.sin(turn), y * np.cos(turn) - x * np.sin(turn)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.column_stack([x, y, z]), c
    return T, (round(float(m.volume), 1), round(float(h.max() - h.min()), 1), round(float(2 * rad.max()), 1))


def unstacked(m, lengths):
    """[(length, mesh)] of a post of touching sleeves, cut where they meet: the longest of `lengths` (mm) first."""
    import manifold3d as mf
    import numpy as np
    T, key = round_frame(m)
    left, cuts = round(key[1], 1), []
    for n in lengths:
        while n and left >= n - 0.1:
            cuts.append(n)
            left -= n
    if abs(left) > 0.1:
        sys.exit(f"a post of {key[1]} mm is no stack of {lengths}")
    z, at = T[:3, 2], float(((m.vertices - T[:3, 3]) @ T[:3, 2]).min() + T[:3, 3] @ T[:3, 2])
    h = m.vertices @ z - at
    joints = lambda order: sum(int((abs(h - q) < 0.02).sum()) for q in np.cumsum(order)[:-1])      # noqa: E731  (the mesh has corners where two sleeves meet)
    cuts = max(cuts, cuts[::-1], key=joints)
    body, out = mf.Manifold(mf.Mesh(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32))), []
    for n in cuts:
        part = body.trim_by_plane(tuple(z), at).trim_by_plane(tuple(-z), -(at + n)).to_mesh()
        out.append((n, trimesh.Trimesh(part.vert_properties[:, :3], part.tri_verts, process=False)))
        at += n
    return out


def pieces(p, claim):
    """[(name, mesh)] of a hardware part, one per physical piece. A set names its pieces in its definition's `contains`; each solid takes the
    line whose size it has."""
    solids = separate(BL.load_mesh(p["mesh"]))
    lines = [c for c in claim.get("contains") or [] if not c.get("part") or c["part"] == p["name"]
             for _ in range(int(c.get("quantity") or 1))]
    short = lambda c: re.sub(r"^304 steel( compression)? sleeve", "Sleeve", re.sub(r"\s*\(.*\)$", "", str(c.get("name") or c.get("line")))).strip()      # noqa: E731
    if not lines:
        return [(short(claim), q) for q in solids]
    if len(lines) != len(solids) and p.get("role") == "spacer":
        sizes = {float((c.get("spec") or {}).get("length_mm") or 0): c for c in lines}
        stack = [piece for m in solids for piece in unstacked(m, sorted(sizes, reverse=True))]
        if collections.Counter(n for n, _ in stack) != collections.Counter(c["spec"]["length_mm"] for c in lines):
            print(f"note: {p['name']}: sleeve lengths differ from its definition")
        return [(short(sizes[n]), q) for n, q in stack]
    if len(lines) != len(solids):
        print(f"note: {p['name']}: {len(solids)} solids, its definition lists {len(lines)}")
    from scipy.optimize import linear_sum_assignment
    import numpy as np

    def volume(c):
        k = c.get("spec") or {}
        d, i = k.get("outer_dia_mm"), k.get("inner_dia_mm")
        h = k.get("length_mm") or k.get("thickness_mm")
        return np.pi / 4 * (d * d - i * i) * h if d and i and h else None
    want = [volume(c) for c in lines]
    # Inserts are modelled at the hole diameter, so match their axial length instead of knurl volume.
    cost = []
    for q in solids:
        key = round_frame(q)[1] if None in want else None
        cost.append([abs(abs(q.volume) - w) if w else
                     abs(key[1] - c["spec"]["length_mm"]) if key and (c.get("spec") or {}).get("length_mm") else 5.0
                     for c, w in zip(lines, want)])
    who = dict(zip(*linear_sum_assignment(cost)))
    return [(short(lines[who[i]]) if i in who else short(claim), q) for i, q in enumerate(solids)]


def part_file(title, color, stl):
    return (f'partdown 2\npart "{title}" {{\n  color "#{"".join(f"{int(x):02x}" for x in color[:3])}"\n  body = import("{stl}.stl")\n'
            "  frame base = place(origin: [0, 0, 0], z: [0, 0, 1], x: [1, 0, 0])\n}\n")


def joint_frame(name, j):
    ax = [float(x) for x in j["axis_world_neutral"]]
    ref = [1, 0, 0] if abs(ax[0]) < 0.8 else [0, 1, 0]
    return f"  frame {name} = place(origin: {[round(float(x), 5) for x in j['origin_world_mm']]}, z: {ax}, x: {ref})"


def drive_of(j):
    """(driver, ratio, largest error) of a driven joint, None for a free one."""
    d = j.get("driven_by")
    if not d:
        return None
    if "linear" in d:
        (dof, k), = d["linear"].items()
        return dof, float(k), 0.0
    t = [(float(x), float(y)) for x, y in d["table_deg"]]
    k = sum(x * y for x, y in t) / sum(x * x for x, _ in t)
    return d["dof"], k, max(abs(y - k * x) for x, y in t)


def motion(j, present, leaders):
    """(3D Builds joint, its options, note) of a manifest joint. A driven joint follows its driver at the best constant ratio
    where that is within FOLLOW_TOL of its table, else it is held at 0. A driver that is no joint (the hand's one servo) is
    stood in for by the first joint it drives (leaders), which the others then follow."""
    slide, drive = j.get("type") == "prismatic", drive_of(j)
    kind, u = ("prismatic", "") if slide else ("revolute", " deg")
    if drive and leaders.get(drive[0], (j["name"],))[0] != j["name"]:
        dof, k, err = drive
        lead, k0 = leaders[dof]
        if lead in present and err <= FOLLOW_TOL:
            return kind, f"follows: {ident(lead, set())}, " + (f"per_turn: {360 * k / k0:.4f}" if slide else f"ratio: {k / k0:.5f}"), ""
        why = f"off a constant ratio by up to {err:.1f}{u or ' mm'}" if lead in present else "not in the selection"
        return "fixed", "", f"{j['name']} held at 0: its driver {dof} is {why}"
    lo, hi = j["range_deg"]
    return kind, f"limit: {lo:g}..{hi:g}{u}, at: {min(max(0.0, lo), hi):g}{u}", ""


def select(man, sections, side, globs):
    claims = DEF.load().claims([p["name"] for p in man["parts"]])
    known = sorted({c.get("section") for c in claims.values() if c.get("section")})
    bad = [s for s in sections if s not in known]
    if bad:
        sys.exit(f"no section {bad}; sections: {known}")
    keep = [p for p in man["parts"]
            if (not sections or claims.get(p["name"], {}).get("section") in sections)
            and (not globs or any(fnmatch.fnmatch(p["name"], g) for g in globs))
            and (not side or not {"L": "R", "R": "L"}[side] + "_" == (p["owning_link"] + "_")[:2])]
    return keep, claims


def write_mesh(out, name, color, mesh, taken):
    n = ident(name, taken)
    mesh.export(out / "in" / f"{n}.stl")
    (out / "project" / f"{n}.part.txt").write_text(part_file(name, color, n))
    return n


def place_link(out, link, parts, claims, taken, shared, count, light=False):
    """[(instance, use line, base frame, its place)] of a link's parts, the first one carrying the link's joint: printed ones as solids, bought
    ones as a mesh each, every screw, washer, nut, sleeve and pin as its own part (equal ones share a file). light: for the whole robot, every
    part as a mesh of few triangles."""
    placed, solids, single, small, made_of = [], [], [], [], []
    for p in parts:
        printed = claims.get(p["name"], {}).get("kind") == "printed"
        color = p.get("color") or [140, 140, 150]
        s = native_solid(p) if printed else None
        if s is not None and not light:
            solids.append(s)
            made_of += [p["name"], hashlib.sha256(BL.src(p["native_step"]).read_bytes()).hexdigest(), color]
        elif s is None and p.get("role") in FASTENER_ROLES:
            small.append(p)
        else:
            m = BL.load_mesh(p["mesh"]) if s is None else None
            split = separate(m) if p.get("role") in SPLIT_ROLES else [m]
            for i, q in enumerate(split, 1):
                q = light_mesh(q, s, printed) if light else q if printed else thinned(q)
                single.append((p["name"] + (f" {i}" if len(split) > 1 else ""), color, q))
    if solids:
        n = ident(link, taken)
        bd.export_step(bd.Compound(label=n, children=solids), str(out / "in" / f"{n}.step"), timestamp=FIXED_TIME)
        shared.setdefault("stamps", {})[n] = hashlib.sha256(json.dumps(made_of).encode()).hexdigest()
        placed.append((n, f'  use {n} = assembly("{n}.step")', "world"))
    for name, color, mesh in single:
        file, T = same_shape(mesh, tuple(color[:3]), shared) if light and placed else (None, None)      # left and right servos, battery cells, ...
        if file:
            n = ident(name, taken)
            placed.append((n, f'  use {n} = part("{file}.part")', "base", T))
            continue
        n = write_mesh(out, name, color, mesh, taken)
        shared.setdefault("shapes", []).append((n, tuple(color[:3]), mesh))
        placed.append((n, f'  use {n} = part("{n}.part")', "base"))
    hardware = [x for p in small for x in pieces(p, claims.get(p["name"], {}))]
    for name, m in hardware:
        slim = lambda q: fewer(thinned(q), LIGHT["hardware"]) if light else thinned(q)      # noqa: E731
        T, key = round_frame(m)
        if T is not None and light:         # the builders' few models of one screw differ by hundredths: one file for them all
            key = next((k for n, k in (x for x in shared if isinstance(x, tuple)) if n == name and max(abs(a - b) for a, b in zip(k[1:], key[1:])) < 0.35), key)
        if T is None or not placed:         # the link's first part carries its joint, so it stays in the body's axes
            n = write_mesh(out, name, HARDWARE_COLOR, slim(m), taken)
            placed.append((n, f'  use {n} = part("{n}.part")', "base"))
            continue
        if (name, key) not in shared:
            m = m.copy()
            m.apply_transform(trimesh.transformations.inverse_matrix(T))
            shared[name, key] = write_mesh(out, name, HARDWARE_COLOR, slim(m), taken)
        n = ident(shared[name, key], taken)
        placed.append((n, f'  use {n} = part("{shared[name, key]}.part")', "base", T))
    count.update(solids=len(solids), meshes=len(single), hardware=len(hardware))
    return placed


def generate(out, title, keep, claims, man):
    """The selected parts in full detail."""
    taken, count, shared = {"world", "ground"}, collections.Counter(), {}
    by_link = collections.defaultdict(list)
    for p in keep:
        by_link[p["owning_link"]].append(p)
    asm, notes = assembly(title, {link: place_link(out, link, parts, claims, taken, shared, count) for link, parts in by_link.items()}, man, taken)
    # a STEP export of the same solids lists its colors in another order each time: what it was made of tells whether it changed (pages_3d.py)
    (out / "stamps.json").write_text(json.dumps(shared.get("stamps", {})) + "\n")
    return {"main": asm}, count, notes


def overview(out, title, keep, claims, man):
    """The whole robot, every part on its own but light enough for a phone; a sub-assembly per limb, so that a limb can be shown alone."""
    count, parent = collections.Counter(), {j["child"]: j["parent"] for j in man["joints"]}
    taken, shared, groups = {"world", "ground", "base"}, {}, collections.defaultdict(dict)
    by_link = collections.defaultdict(list)
    for p in keep:
        by_link[p["owning_link"]].append(p)
    for link, parts in sorted(by_link.items()):
        top = link
        while parent.get(top, man["root_link"]) != man["root_link"]:
            top = parent[top]
        side = {"R_": "right_", "L_": "left_"}.get(top[:2], "")
        limb = "torso" if top == man["root_link"] else side + ("arm" if "shoulder" in top else "leg") if side else "neck_and_head"
        groups[limb][link] = place_link(out, link, parts, claims, taken, shared, count, light=True)
    files, notes = {}, []
    groups = dict(sorted(groups.items(), key=lambda g: LIMBS.index(g[0])))
    for limb, placed in groups.items():
        files[limb], more = assembly(limb.replace("_", " ").capitalize(), placed, man, set(taken))
        notes += more
    files["main"] = "\n".join(["partdown 2", f'assembly "{title}" {{', *[f'  use {g} = assembly("{g}.asm")' for g in groups],
                               *[f"  joint {g}_place = fixed(world, {g}.base, same_way: true)" for g in groups], "}"]) + "\n"
    return files, count, notes


def same_shape(m, color, shared):
    """(part file, place) of an earlier part with this shape and color, turned and moved but not mirrored; (None, None) without one."""
    import numpy as np
    for file, c, q in shared.get("shapes", []):
        if c != color or abs(q.volume - m.volume) > 0.02 * abs(q.volume) or abs(q.area - m.area) > 0.03 * q.area:
            continue
        a, b = (np.linalg.eigh(x.moment_inertia)[1] for x in (q, m))
        frames = lambda v, sign=(1, 1): np.column_stack([v[:, 0] * sign[0], v[:, 1] * sign[1], np.cross(v[:, 0] * sign[0], v[:, 1] * sign[1])])      # noqa: E731
        turns = [frames(b, k) @ frames(a).T for k in ((1, 1), (1, -1), (-1, 1), (-1, -1))]
        (P, _), (Q, _) = round_frame(q), round_frame(m)
        if P is not None and Q is not None:       # a horn or idler: at any angle about its axis
            turns += [Q[:3, :3] @ trimesh.transformations.rotation_matrix(k * np.pi / 12, [0, 0, 1])[:3, :3] @ P[:3, :3].T for k in range(24)]
        for R in turns:
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, m.center_mass - R @ q.center_mass
            pick = m.vertices[:: max(1, len(m.vertices) // 300)]
            if np.abs(trimesh.proximity.closest_point(q, (pick - T[:3, 3]) @ R)[1]).max() < SAME_SHAPE_MM:
                return file, T
    return None, None


def light_mesh(m, solid, printed):
    """A part for the whole robot: a printed one from its solid or in even triangles, a bought one with few triangles."""
    if solid is not None:
        v, t = solid.tessellate(0.3, 0.9)
        return fewer(trimesh.Trimesh([(q.X, q.Y, q.Z) for q in v], t), LIGHT["printed"])
    return remeshed(m, OVERVIEW_EDGE_MM) if printed else fewer(thinned(m), LIGHT["bought"])


def fewer(m, triangles):
    """The mesh with at most so many triangles."""
    if len(m.faces) <= triangles:
        return m
    import pymeshlab as ml
    ms = ml.MeshSet()
    ms.add_mesh(ml.Mesh(m.vertices, m.faces))
    ms.meshing_decimation_quadric_edge_collapse(targetfacenum=triangles, preservetopology=True, planarquadric=True)
    r = ms.current_mesh()
    return trimesh.Trimesh(r.vertex_matrix(), r.face_matrix(), process=False)


def remeshed(m, edge):
    """Even triangles of about `edge` mm (long thin ones show as marks on the smooth covers)."""
    import pymeshlab as ml
    ms = ml.MeshSet()
    ms.add_mesh(ml.Mesh(m.vertices, m.faces))
    ms.meshing_remove_duplicate_vertices()
    ms.meshing_isotropic_explicit_remeshing(iterations=4, targetlen=ml.PureValue(edge), featuredeg=30, checksurfdist=True, maxsurfdist=ml.PureValue(edge / 10))
    r = ms.current_mesh()
    return trimesh.Trimesh(r.vertex_matrix(), r.face_matrix(), process=False)


def assembly(title, placed, man, taken):
    """(assembly text, notes) of the links in `placed`, each on its joint; a joint whose parent is elsewhere turns about a fixed frame."""
    jof = {j["child"]: j for j in man["joints"]}
    order = {link: i for i, link in enumerate(jof)}          # joints from the body outwards, as the manifest lists them
    placed = dict(sorted(placed.items(), key=lambda x: order.get(x[0], -1)))
    anchor = {link: (inst[0][0], inst[0][2]) for link, inst in placed.items()}
    leaders = {j["name"]: (j["name"], 1.0) for j in man["joints"]}
    for j in man["joints"]:
        if drive_of(j) and j["child"] in anchor:
            leaders.setdefault(drive_of(j)[0], (j["name"], drive_of(j)[1]))
    frames, joints, notes = ["  frame base = place(origin: [0, 0, 0], z: [0, 0, 1], x: [1, 0, 0])"], [], []
    for link, (inst, base) in anchor.items():
        if link not in jof:       # the root link: fixed where the manifest has it
            joints.append((False, f"  joint {ident(link + '_ground', taken)} = fixed(base, {inst}.{base}, same_way: true)"))
            continue
        j, up = jof[link], jof[link]["parent"]
        while up not in anchor and up in jof:
            notes.append(f"{jof[up]['name']} held at 0 below {j['name']} (no part of {up} selected)")
            up = jof[up]["parent"]
        f, n = ident(j["name"] + "_axis", taken), ident(j["name"], taken)
        frames.append(joint_frame(f, j))
        # a frame written in the assembly is also a frame of each STEP used there; a mesh part takes it as an offset from its base
        end = lambda i, b: f"{i}.{f}" if b == "world" else f"{i}.{b}"      # noqa: E731
        place = joint_frame(f, j).split("= ", 1)[1]
        a = (f, "") if up not in anchor else (end(*anchor[up]), f", offset_a: {place}" if anchor[up][1] == "base" else "")
        b = (end(inst, base), f", offset_b: {place}" if base == "base" else "")
        kind, move, note = motion(j, {jof[x]["name"] for x in anchor if x in jof}, leaders)
        notes += [note] if note else []
        joints.append((bool(move.startswith("follows")), f"  joint {n} = {kind}({a[0]}, {b[0]}, same_way: true{', ' + move if move else ''}{a[1]}{b[1]})"))
    num = lambda q: str([round(float(x), 5) for x in q])      # noqa: E731
    at = lambda T=None: "" if T is None else f", offset_a: place(origin: {num(T[:3, 3])}, z: {num(T[:3, 2])}, x: {num(T[:3, 0])})"      # noqa: E731
    for link, inst in placed.items():
        i, b = anchor[link]
        joints += [(True, f"  joint {ident(n + '_on', taken)} = fixed({i}.{b}, {n}.{w}, same_way: true{at(*T)})") for n, _, w, *T in inst[1:]]
    joints = [x for _, x in sorted(joints, key=lambda x: x[0])]          # a follower stands below the joint it follows
    return "\n".join(["partdown 2", f'assembly "{title}" {{', *[u for inst in placed.values() for _, u, *_ in inst], *frames, *joints, "}"]) + "\n", notes


def front_of(keep):
    """f(x, z): the frontmost y of the robot's surface round a point of the front view."""
    def f(x, z, r=9.0):
        y = []
        for p in keep:
            lo, hi = p.get("bounds_mm") or ([1e9] * 3, [-1e9] * 3)
            if p.get("role") not in FASTENER_ROLES and lo[0] - r < x < hi[0] + r and lo[2] - r < z < hi[2] + r:
                v = BL.load_mesh(p["mesh"]).vertices
                v = v[(v[:, 0] - x) ** 2 + (v[:, 2] - z) ** 2 < r * r]
                y += [float(v[:, 1].min())] if len(v) else []
        return min(y, default=0.0)
    return f


def move_tab(asms, box, front):
    """The Try it tab: tap the dot on a joint, then drag; every other joint is locked, and all keep their angles (owner 2026-12-24). A
    scene can have 12 sensors, hence 12 dots: the whole robot has a scene for the legs and one for the rest, and a pose lasts
    within its scene."""
    limbs = [k for k in LIMBS if k in asms] or ["main"]
    limbs = [x for x in limbs if re.search(JOINT_LINE, asms[x], re.M)]
    legs = [x for x in limbs if x.endswith("leg")]
    groups = {"Pose it": limbs} if len(limbs) == 1 else {"Arms and head": [x for x in limbs if x not in legs], "Legs": legs}
    size = max(hi - lo for lo, hi in zip(*box))
    return {"title": "Try it", "show": "world", "format": "3.0", "physics": 7, "result": "illustrated",
            "design": {"fixed": True, "flexible": ["all"], "standIns": {"all": []}}, "scaleProp": False,      # parts pass through each other and the dots
            "floor": {"z": -round(size)},      # out of reach: a limb must not swing into it
            "scenes": [pose_scene(title, group, asms, box, front) for title, group in groups.items() if group]}


def pose_scene(title, limbs, asms, box, front):
    """One scene: a dot per free joint, fixed to the link it moves. The contacts are left to the design checks and --sweep."""
    sensors, loop, outputs, props, at = {}, {}, [{"screen": "sign", "text": "Tap a dot, then drag"}], {}, []
    size = max(hi - lo for lo, hi in zip(*box))
    d = round(max(18.0, 0.05 * size))
    names = collections.defaultdict(list)
    for limb in limbs:
        text = asms[limb]
        for n, lo, hi, u in re.findall(JOINT_LINE, text, re.M):
            k = len(sensors) + 1
            inst = re.search(rf"^  joint {n} = \w+\([\w.]+, (\w+)\.", text, re.M)[1]
            on = re.search(rf"^  joint \w+_on = fixed\({inst}\.\w+, (\w+)\.base, same_way: true\)", text, re.M)       # a mesh part of the link has the body's axes
            on = on[1] if on and f'use {inst} = part(' not in text else inst
            axis = n if f"  frame {n}_axis = " in text else re.sub(r"_\d+$", "", n)       # a joint named like a part got a number
            x, _, z = json.loads(re.search(rf"^  frame {axis}_axis = place\(origin: (\[[^]]+\])", text, re.M)[1])
            y = front(x, z)
            at.append((x, y, z))
            here = "" if limb == "main" else f"{limb}."
            props[f"dot{k}"] = {"on": here + on, "at": [round(x, 1), round(y - 0.2 * d, 1), round(z, 1)], "color": "#2f7bff", "material": "PLA", "shapes": [{"ball": d}]}
            sensors[f"t{k}"] = {"touch": f"dot{k}"}
            names[re.sub(r"^[rl] | \d+$", "", n.replace("_", " ")).replace("finger front mcp", "hand").capitalize()].append(k)
            hold = FREE_HOLD["N*m" if u else "N"] if "finger" not in n else FREE_HOLD["hand"]
            outputs += [{"motor": here + n, "speed": 0, "most": f"if(is(chosen, {k}), {hold}, {LOCK_HOLD}) * 1 {'N*m' if u else 'N'}"},
                        {"change": f"dot{k}", "when": f"is(chosen, {k})", "color": "#ff8a1f", "glow": 1}]
    loop["chosen"] = "chosen"
    for k in range(len(sensors), 0, -1):
        loop["chosen"] = f"if(rose(t{k} > 1), {k}, {loop['chosen']})"
    outputs += [{"screen": "sign", "text": label, "when": " + ".join(f"is(chosen, {k})" for k in ks)} for label, ks in names.items()]
    lo, hi = ([f(p[i] for p in at) for i in range(3)] for f in (min, max))
    low, sign = lo[2] - 0.12 * size, (hi[2] if title == "Legs" else box[1][2]) + 0.1 * size
    width = max(1.5 * (hi[0] - lo[0]), 1.6 * (sign + 0.1 * size - low), 0.5 * size)      # a view is span / 1.6 high
    middle = [(p + q) / 2 for p, q in zip(lo, hi)][:2] + [(low + sign + 0.1 * size) / 2]
    still = {f"{limb}.{n}": {"friction": f"{LOCK_HOLD} {'N*m' if u else 'N'}"}            # the other scene's limbs
             for limb in asms if limb != "main" and limb not in limbs for n, _, _, u in re.findall(JOINT_LINE, asms[limb], re.M)}
    return {"title": title, "seconds": 3, "expect": [], "inputs": [],
            "camera": {"from": [-12, 6], "at": ["design", *[round(x, 1) for x in middle]], "span": round(width)},
            "props": {**props, "sign": {"at": ["design", round(middle[0]), round(lo[1] - 10), round(sign)], "turn": [90, 0, 0], "fixed": True,
                                        "shapes": [{"box": [round(0.5 * width), round(0.06 * width), 4], "text": " ", "color": "#14212b", "ink": "#ffffff"}]}},
            "electronics": {"sensors": sensors, "outputs": outputs, "loop": loop}, "joints": still, "steps": []}


def cad(cmd, call, proj, **given):
    """One call of the 3D Builds command (`CAD --help CALL` lists what it takes); its log, with an ERROR line if it failed."""
    r = subprocess.run([str(cmd), call, str(proj), "-"], input=json.dumps(given), capture_output=True, text=True, timeout=1800)
    log = r.stdout + "\n" + r.stderr + "\n"
    if r.returncode:
        log += f"ERROR CAD command exited {r.returncode}: {call}\n"
    return log


def stale():
    """The components that moved on since the body was put together."""
    sys.path.insert(0, str(ROOT / "robot/body/components"))
    import body_manifest as BM
    return ", ".join(BM.stale(json.loads((ROOT / bom_config.body_manifest()).read_text())))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--section", default="", help="comma-separated section names of the definitions")
    ap.add_argument("--parts", default="", help="comma-separated part names or globs (with or instead of --section)")
    ap.add_argument("--overview", action="store_true", help="the whole robot as one light page, every part simplified, grouped by limb")
    ap.add_argument("--side", choices=("L", "R"), help="leave out the links of the other side")
    ap.add_argument("--title")
    ap.add_argument("--cad", required=True, type=Path, help="the 3D Builds command (checksum-verified wrapper)")
    ap.add_argument("--out", type=Path, default=ROOT / ".cache/work/3d-builds",
                    help="parent folder; the Artifact tool publishes only from the session's working directory or scratchpad")
    ap.add_argument("--sweep", action="store_true", help="also move each joint through its range and list the overlaps")
    a = ap.parse_args()
    split = lambda s: [x.strip() for x in s.split(",") if x.strip()]      # noqa: E731
    if not (a.overview or split(a.section) or split(a.parts)):
        ap.error("give --section, --parts or --overview")
    if a.overview and a.sweep:
        ap.error("--sweep needs the real parts: the overview has simplified ones")
    t0 = time.time()
    path = Path(bom_config.body_manifest())
    man = json.loads(BL.src(path).read_text())
    keep, claims = select(man, split(a.section), a.side, split(a.parts))
    if not keep:
        sys.exit("no part selected")
    title = a.title or "APE0 " + " ".join(filter(None, [a.side, a.section or a.parts or "robot"]))
    out = a.out.resolve() / ident(title, set()).replace("_", "-")
    marker = out / ".ape0-3d-page"
    if out.exists():
        if out.is_symlink() or not marker.is_file():
            ap.error(f"refusing to replace an unmarked output directory: {out}")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    marker.touch()
    proj = out / "project"
    proj.mkdir()
    (out / "in").mkdir()
    bounds = [p["bounds_mm"] for p in keep if p.get("bounds_mm")]
    box = [[min(b[0][i] for b in bounds) for i in range(3)], [max(b[1][i] for b in bounds) for i in range(3)]]
    asms, count, notes = (overview if a.overview else generate)(out, title, keep, claims, man)
    log = cad(a.cad, "design.start", proj, title=title, units="engineering", up="z", couldInjure=True, risks=[])
    if (design := proj / "design.json").is_file():       # the same file every time, so that an unchanged page sends nothing
        d = json.loads(design.read_text())
        d["createdOnFiles"]["at"] = FIXED_TIME + "Z"
        design.write_text(json.dumps(d) + "\n")
    steps, stls = (sorted((out / "in").glob(g)) for g in ("*.step", "*.stl"))
    log += cad(a.cad, "imports.add", proj, files=[str(f) for f in (*steps, *stls)])
    for name, text in asms.items():                  # after the import, which writes a main file of its own
        (proj / f"{name}.asm.txt").write_text(text)
    if (tab := move_tab(asms, box, front_of(keep)))["scenes"]:       # the torso alone has no joint
        (proj / "try_it.tab.txt").write_text(json.dumps(tab, indent=1) + "\n")
    if not any(x.startswith("ERROR") for x in log.splitlines()):
        log += cad(a.cad, "model.build", proj, picture={"file": str(out / "look.png"), "views": ["iso", "front", "right", "back"]}, minutes=20)
        if not (out / "look.png").is_file():
            log += "ERROR CAD produced no look.png\n"
    errors = [x for x in log.splitlines() if x.startswith("ERROR")]
    bodies = re.search(r"^TOTAL bodies: ([1-9]\d*)", log, re.M)
    if a.sweep and bodies and not errors:
        s = cad(a.cad, "model.check", proj, move=True, minutes=10)
        log += s
        errors.extend(x for x in s.splitlines() if x.startswith("ERROR"))
        if not errors:
            hits = [x for x in s.splitlines() if x.startswith("OVERLAPS [") and x.split(" | ")[-1].strip()]      # its last column: the joint's angle
            print(f"sweep: {len(re.findall(r'^MOVED ', s, re.M))} joints, {len(hits)} overlaps while moving")
            print("\n".join("  " + x[:220] for x in hits[:20]))
    (out / "build.log").write_text(log)
    shutil.rmtree(out / "in")
    names = sorted(f.name for f in proj.iterdir())
    (out / "files.json").write_text(json.dumps([{"path": f"project/{n}"} for n in names if n != "main.asm.txt"]) + "\n")
    mb = sum(f.stat().st_size for f in proj.iterdir()) / 1e6
    print(f"{title}: {len(keep)} parts ({dict(count)}) -> {bodies.group(1) if bodies else '?'} bodies, {len(names)} files, {mb:.0f} MB, {time.time() - t0:.0f} s")
    if (old := stale()):
        print(f"note: the page shows the last built body: {old} changed since (components/parts.py build, then body_manifest.py)")
    for n in dict.fromkeys(notes):
        print("note:", n)
    if len(names) > PAGE_FILES:
        print(f"ERROR a page holds at most {PAGE_FILES} files: select less")
        return 1
    if mb > PUBLISH_MB or len(names) > PUBLISH_FILES:
        print(f"note: over one publish call ({PUBLISH_MB} MB, {PUBLISH_FILES} files): publish in several calls, main.asm.txt last, or select less")
    print(out)
    print("\n".join(e[:300] for e in errors[:8]))
    return 1 if errors or not bodies else 0


if __name__ == "__main__":
    sys.exit(main())
