"""Foot components on the skeleton (docs/research/build-and-landing.md "A different paradigm"; recipe in README.md here).

Four generators make the foot today, each reading the whole-body manifests and other builders' outputs:
  foot-roll-servo       robot/body/leg/foot_roll_servo.py: the ankle-roll ST3215 members of the vendor STEP, placed with
                        transforms registered on the shell-pass manifest's old C047 rows (registration)
  foot-screws           robot/body/leg/foot_screws.py: the foot plate edited at the servo case's defined holes (the
                        registered instances' holes), its ears clipped by the servo members (their STEPs), the boot bosses
                        at the shell pass's boot sites, every free edge rounded except against the neighbours at standing
  ankle-coupler-screws  robot/body/motor-refit/ankle_coupler_screws.py: the coupler edited at the roll horn's and the
                        ankle-pitch wheel's holes, its bosses on faces measured on the wheel mesh, clipped to the shin's bore,
                        rounded as above
  foot-shell            robot/body/leg/foot_shell.py: the boot (toe part, heel cap) and TPU sole, a sweep with a medial heel
                        taper fitted to the foot's parts, retention at the plate's boss sites, the toe part's slide channel past
                        the plate, the sole recessed by the bond film, pockets at the FSR sites
`extract` runs each builder once on today's body with recorders on those reads and writes what they returned into the
foot skeleton (robot/body/skeleton/foot-<component>.json); `install` points the builder at it, so a foot component reads
its skeleton and its own code, never the manifests (reading them fails loudly) or another generator's outputs.

The neighbours at standing decide which edges of the plate and the coupler stay sharp (rf_round_part's mating-face job, a
neighbour within 0.3 mm of a convex edge, 0.8 mm of a concave one). The skeleton keeps them as the classifier's own
neighbour point cloud (the meshes sampled as it samples them), cut to the points within NEIGHBOUR_REACH of the part's
edges before rounding; the component hands that cloud back to the classifier. An edge a later builder edit moves further
than that from where it was finds no neighbour there and is rounded: re-extract after such an edit.

Components (R built, L mirrored; the servo's L is its own placement, as the builder does):
  foot.roll-servo   R/L_foot_roll_ST3215_{case,horn,shaft,idler}: vendor STEP members on the skeleton's transforms (bought;
                    a component because the plate's ears are clipped against these solids); the same at both levels
  foot.plate        R/L_foot_monocoque_combined, its steel sleeves, M2 washers and heat-set inserts
  foot.coupler      R/L_ankle_coupler_combined, its steel sleeves and M3 washers
  foot.shell        R/L_foot_boot_toe, _boot_heel, _sole_tpu and the boot retention screws and sleeves; mesh booleans
                    (Manifold), the same at both levels
Levels: draft (the rounds, the coupler's ear-junction fillets and its pockets' floor fillets skipped) and final (the builders
unchanged).

Left in the builders: the base STEPs the plate and the coupler edit (the TopOpt foot of ape-proportions, its sleeves of
section-build-combined, the refit coupler of motor-refit) are read where the builders read them, and the final rounds
import robot/body/leg/build_upper_hip_connectors.py (rf_round_part)."""
from __future__ import annotations

import base64
import json
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for p in ("robot/body/leg", "robot/body/motor-refit", "robot/body/fastening", "robot/body/standard-hardware", "robot/body",
          "robot/body/bom"):
    if str(ROOT / p) not in sys.path:
        sys.path.insert(0, str(ROOT / p))

SOURCES = ["robot/body/leg/foot_roll_servo.py", "robot/body/leg/foot_roll_servo.bom.yaml", "robot/body/leg/foot_screws.py",
           "robot/body/leg/foot_screws.bom.yaml", "robot/body/leg/foot_shell.py", "robot/body/leg/foot_shell.bom.yaml",
           "robot/body/motor-refit/ankle_coupler_screws.py", "robot/body/motor-refit/ankle_coupler_screws.bom.yaml"]
SKELETON_DIR = ROOT / "robot/body/skeleton"
COMPONENTS = {
    "foot.roll-servo": "roll-servo",
    "foot.plate": "plate",
    "foot.coupler": "coupler",
    "foot.shell": "shell",
}
FINAL_TIMEOUT_S = 7200   # the plate's final rounds alone took 2616 s in the chain (foot-screws, 2026-12-18), more on a busy laptop
NEIGHBOUR_REACH = 0.85    # mm: neighbour cloud points kept within this of the part's edges (the classifier asks 0.3 / 0.8)
BED_BAND = 1.05           # mm: an edge wholly this close to the bed is kept sharp before any neighbour is asked (rf_edge_classifier)
SHELL_PASS = ROOT / "artifacts/robot/body/ape-proportions/shell-pass/assembly-parts.json"
VARIANT = SHELL_PASS.with_name("assembly-parts-roll-flip.json")
NOTE = ("Frame: body frame of the selected manifest (+x R side, -y face, +z up), mm; L = mirror x unless stated. Extracted from "
        "today's body by robot/body/components/foot.py extract; the foot components read only this.")


def skeleton_of(component: str) -> Path:
    return SKELETON_DIR / f"foot-{COMPONENTS[component]}.json"


def _rel(p) -> str:
    return str(Path(p).resolve().relative_to(ROOT))


def _arr(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, dict):
        return {str(k): _arr(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_arr(x) for x in v]
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def _pack(a, dtype="<f8") -> dict:
    """An array as JSON: dtype, shape and its zlib-compressed bytes in base64 (meshes and point clouds)."""
    a = np.ascontiguousarray(a, dtype)
    return dict(dtype=dtype, shape=list(a.shape), zlib_b64=base64.b64encode(zlib.compress(a.tobytes(), 9)).decode())


def _unpack(d) -> np.ndarray:
    return np.frombuffer(zlib.decompress(base64.b64decode(d["zlib_b64"])), d["dtype"]).reshape(d["shape"]).copy()


def _write(component: str, sk: dict):
    f = skeleton_of(component)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(dict(schema="ape0-skeleton/0", section="foot", component=component, note=NOTE, **sk), indent=1) + "\n")
    print("wrote", _rel(f), f"{f.stat().st_size / 1e3:.0f} kB", flush=True)


def _sk(component: str) -> dict:
    return json.loads(skeleton_of(component).read_text())


class _NoManifest(type(SHELL_PASS)):
    """A manifest path whose read fails: a foot component must take the body from its skeleton."""
    def open(self, *a, **k):
        raise RuntimeError(f"foot component read {self}: add what it needs to the foot skeleton")

    def read_text(self, *a, **k):
        self.open()

    def read_bytes(self, *a, **k):
        self.open()


class _Given:
    """Stands for a manifest path in a builder: read_text gives the skeleton's excerpt of it."""
    def __init__(self, text: str):
        self._t = text

    def read_text(self, *a, **k):
        return self._t


def _holes(raw):
    out = []
    for h in raw:
        h = dict(h)
        for f in ("opening", "axis_out"):
            if isinstance(h.get(f), list):
                h[f] = np.array(h[f], float)
        out.append(h)
    return out


# ------------------------------------------------------------------------------------------------ neighbour clouds
def _sample(m):
    """rf_edge_classifier's neighbour cloud of one mesh (build_upper_hip_connectors.rf_edge_classifier.cloud)."""
    import trimesh
    return np.vstack([trimesh.sample.sample_surface_even(m, max(int(m.area / 0.1 ** 2), 100), seed=1)[0], m.vertices])


def _edge_points(shape, up, step=0.2):
    """Points every `step` mm along every edge of an OCC shape, but the edges wholly in the bed band (up: the print
    direction; the classifier keeps those sharp before it asks the neighbours)."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    from OCP.BRep import BRep_Tool
    pts = []
    up = np.asarray(up, float) / np.linalg.norm(up)
    ex = TopExp_Explorer(shape, TopAbs_EDGE)
    while ex.More():
        e = TopoDS.Edge_s(ex.Current())
        ex.Next()
        if BRep_Tool.Degenerated_s(e):
            continue
        g = GProp_GProps()
        BRepGProp.LinearProperties_s(e, g)
        c = BRepAdaptor_Curve(e)
        pts.append(np.array([(q.X(), q.Y(), q.Z()) for q in (c.Value(t) for t in np.linspace(
            c.FirstParameter(), c.LastParameter(), max(5, int(g.Mass() / step) + 2)))]))
    bed = min(float((p @ up).min()) for p in pts)
    return np.vstack([p for p in pts if not np.all(p @ up - bed < BED_BAND)])


def _clouds(P, up, body, names) -> dict:
    """{name: {bounds_mm, cloud}} of the neighbours `names` (body's meshes): the classifier's cloud of each, the points
    within NEIGHBOUR_REACH of P's edges."""
    from scipy.spatial import cKDTree
    tree = cKDTree(_edge_points(P, up))
    out = {}
    for n in names:
        c = _sample(body.mesh(n))
        d, _ = tree.query(c, distance_upper_bound=NEIGHBOUR_REACH + 1e-9)
        keep = c[d <= NEIGHBOUR_REACH]
        out[n] = dict(bounds_mm=_arr(body.parts[n]["bounds_mm"]), points=len(keep), cloud=_pack(keep, "<f4"))
        print(f"  neighbour {n}: {len(keep)} of {len(c)} cloud points within {NEIGHBOUR_REACH} mm of the edges", flush=True)
    return out


def _cloud_mesh(points, sections=None):
    """A neighbour given as its cloud: an empty trimesh carrying the points (and, for a mesh the builder also cuts,
    the recorded sections by plane)."""
    import trimesh

    class CloudMesh(trimesh.Trimesh):
        def section(self, plane_origin, plane_normal, **k):
            from types import SimpleNamespace
            key = _k(*plane_origin, *plane_normal)
            if not sections or key not in sections:
                raise KeyError(f"foot skeleton: no section at {key}; re-extract")
            return SimpleNamespace(vertices=np.array(sections[key], float))
    m = CloudMesh(vertices=np.zeros((0, 3)), faces=np.zeros((0, 3), int), process=False)
    m.metadata["skeleton_cloud"] = points
    return m


def _serve_clouds():
    """trimesh.sample.sample_surface_even gives a skeleton cloud mesh its points (the classifier's own sample of the
    neighbour, kept at extraction); every other mesh is sampled as before."""
    import trimesh
    orig = trimesh.sample.sample_surface_even
    if getattr(orig, "_foot", False):
        return

    def sample(mesh, count, *a, **k):
        pts = getattr(mesh, "metadata", {}).get("skeleton_cloud")
        if pts is not None:
            return pts, np.zeros(len(pts), int)
        return orig(mesh, count, *a, **k)
    sample._foot = True
    trimesh.sample.sample_surface_even = sample


class _SkeletonBody:
    """The body a builder's rounds and measurements see: the neighbours' boxes and clouds, and `extra` meshes by name."""

    def __init__(self, neighbours: dict, extra: dict | None = None, sections: dict | None = None):
        self.parts = {n: dict(bounds_mm=v["bounds_mm"]) for n, v in neighbours.items()}
        self._nb = neighbours
        self._extra = extra or {}
        self._sections = sections or {}

    def mesh(self, name):
        if name in self._nb:
            return _cloud_mesh(_unpack(self._nb[name]["cloud"]).astype(float), self._sections.get(name))
        if name in self._extra:
            return self._extra[name]
        raise KeyError(f"foot skeleton has no mesh {name}: re-extract")


def _restricted_body(man: dict, names, fallback: dict | None = None):
    """A bodylib.Body of only the parts `names` (rows from `man`, else from `fallback`)."""
    from checks import bodylib as F
    by = {p["name"]: p for p in man["parts"]}
    fb = {p["name"]: p for p in (fallback or {}).get("parts", [])}
    rows = [by.get(n) or fb[n] for n in names]
    return F.Body(dict(parts=rows, joints=man.get("joints", [])))


def _capture_rounds():
    """build_upper_hip_connectors.rf_round_part replaced by one that keeps its shape (before rounds) and returns it
    unrounded; returns the dict it fills."""
    import build_upper_hip_connectors as RF
    got = {}

    def capture(shape, neighbours, up, sleeves, *a, **k):
        got.update(shape=shape, up=up)
        return shape, []
    RF.rf_round_part = capture
    return got


# ------------------------------------------------------------------------------------------------ roll servo
def extract_roll_servo() -> dict:
    """The ST3215 members' transforms (foot_roll_servo.transforms on the shell-pass manifest's registration)."""
    import foot_roll_servo as FRS
    T = FRS.transforms()
    sk = dict(source_manifest=_rel(FRS.SHELL_PASS),
              transforms={f"{s}|{m}": _arr(np.asarray(v)) for (s, m), v in ((k, v) for k, v in T.items() if k != "_registration")})
    _write("foot.roll-servo", sk)
    return sk


def _install_servo():
    import foot_roll_servo as FRS
    sk = _sk("foot.roll-servo")
    T = {tuple(k.split("|")): np.array(v, float) for k, v in sk["transforms"].items()}
    FRS._T.clear()
    FRS._T.update(T)
    FRS.transforms = lambda: T
    FRS.registration = lambda: (_ for _ in ()).throw(RuntimeError("foot component asked for the servo registration"))
    FRS.SHELL_PASS = _NoManifest(str(FRS.SHELL_PASS))
    return FRS


# ------------------------------------------------------------------------------------------------ plate
def extract_plate() -> dict:
    """The foot plate's reads: the servo case's defined holes (after foot_roll_servo.snap_iface), the source rows it edits,
    the boot boss sites, and the neighbours of its rounds as the classifier's cloud near the plate's edges."""
    import interfaces as I
    import foot_roll_servo as FRS
    import foot_screws as FSC
    import screw_plan as SP
    got = _capture_rounds()
    holes = {}
    full = SP.hole_positions

    def rec_holes(iface, sp, labels):
        out = full(iface, sp, labels)
        for h in out:
            holes[h["hole_id"]] = {k: _arr(v) for k, v in h.items()}
        return out
    SP.hole_positions = rec_holes
    man = json.loads(FSC.SHELL_PASS.read_text())
    man["parts"] = FRS.swap_parts(man["parts"])
    rec = json.loads((FSC.OUT / "records.json").read_text())["plan"]["rounds"]["neighbours"]   # the set today's plate was rounded against
    round_orig = FSC.round_free_edges
    used = {}

    def rounds(P, body, sleeves, others, keep_boxes=()):
        b = _restricted_body(man, rec)
        out = round_orig(P, b, sleeves, others, keep_boxes)
        used.update(names=out[1]["neighbours"], body=b)
        return out
    FSC.round_free_edges = rounds
    FSC.build_right()
    assert used["names"] == rec, (used["names"], rec)
    by = {p["name"]: p for p in man["parts"]}
    rows = [dict(name=n, native_step=by[n]["native_step"], native_step_offset_mm=by[n].get("native_step_offset_mm"))
            for n in ("R_" + FSC.PART, "R_" + FSC.SLEEVES)]
    rows += [dict(name="R_" + n, native_step=f"skeleton:servo:{n.rsplit('_', 1)[1]}") for n in FSC.KEEP_OUT]
    sk = dict(source_manifest=_rel(FSC.SHELL_PASS), servo_skeleton=_rel(skeleton_of("foot.roll-servo")),
              holes=list(holes.values()), parts=rows,
              boot_screws=man.get("shell_pass", {}).get("boot", {}).get("screws"),
              neighbour_reach_mm=NEIGHBOUR_REACH, neighbours=_clouds(got["shape"], got["up"], used["body"], rec))
    _write("foot.plate", sk)
    return sk


def _servo_step(FRS):
    """motor_refit.load_step for the skeleton's servo rows: the members built here from the vendor STEP (foot.roll-servo)."""
    import motor_refit as MR
    orig, cache = MR.load_step, {}

    def load(path):
        if str(path).startswith("skeleton:servo:"):
            mem = str(path).rsplit(":", 1)[1]
            if "R" not in cache:
                cache["R"] = FRS.solids("R")
            return MR.compound([s.wrapped for s in cache["R"][mem]])
        return orig(path)
    MR.load_step = load


def _install_plate(level):
    import interfaces as I
    import foot_screws as FSC
    from checks import bodylib as F
    FRS = _install_servo()
    sk = _sk("foot.plate")
    iface = dict(holes=_holes(sk["holes"]))
    I.instances = lambda body, man: iface
    FRS.snap_iface = lambda i: i
    FRS.swap_parts = lambda parts: parts
    FSC.SHELL_PASS = _Given(json.dumps(dict(parts=sk["parts"], shell_pass=dict(boot=dict(screws=sk["boot_screws"])))))
    FSC.VARIANT = _NoManifest(str(FSC.VARIANT))
    F.Body = lambda man: _SkeletonBody(sk["neighbours"])
    _servo_step(FRS)
    if level == "draft":
        FSC.round_free_edges = lambda P, body, sleeves, others, keep_boxes=(): (P, {})
    else:
        _serve_clouds()
    return FSC


def _occ_parts(parts):
    """{name: [build123d solids]} of (name, OCC shape) for R and their x mirror for L."""
    import cad_ops as C
    from build123d import Solid
    out = {}
    for side in ("R", "L"):
        for base, shape in parts:
            sh = shape if side == "R" else C.mirror_x(shape)
            out[f"{side}_{base}"] = [Solid(s) for s in C.solids(sh)]
    return out


def _build_plate(level):
    FSC = _install_plate(level)
    r = FSC.build_right()
    parts = [(FSC.PART, r["part"]), (FSC.SLEEVES, r["sleeves"])]
    parts += [(f"{FSC.WASHER_PART}_{i}", w) for i, w in enumerate(r["washers"])]
    parts += [(f"{FSC.INSERT_PART}_{h}", w) for h, w in sorted(r["inserts"].items())]
    return _occ_parts(parts)


# ------------------------------------------------------------------------------------------------ coupler
def extract_coupler() -> dict:
    """The coupler's reads: the roll horn's and the wheel's defined holes, the source rows, the wheel's faces, flange
    backs, disc radii and hub section the builder measures on its mesh, the shin's bore radius, and the neighbours of its
    rounds (the set today's coupler was rounded against: its records, rows from the roll-flip manifest, else the shell
    pass's, where the foot shell has since replaced them) as the classifier's cloud near the coupler's edges."""
    import ankle_coupler_screws as AC
    import screw_plan as SP
    got = _capture_rounds()
    holes = {}
    full = SP.hole_positions

    def rec_holes(iface, sp, labels):
        out = full(iface, sp, labels)
        for h in out:
            holes[h["hole_id"]] = {k: _arr(v) for k, v in h.items()}
        return out
    SP.hole_positions = rec_holes
    meas = dict(wheel_face={}, flange_back={}, disc_radius={}, section={})
    wf, fb, dr, sb = AC.wheel_face, AC.flange_back, AC.disc_radius, AC.shin_bore_r

    def wheel_face(mesh, h, ring=3.0, n=8):
        v = wf(mesh, h, ring, n)
        meas["wheel_face"][_hkey(h)] = v
        return v

    def flange_back(mesh, base, s, cy, cz):
        v = fb(mesh, base, s, cy, cz)
        meas["flange_back"][_k(base, s, cy, cz)] = v
        return v

    def disc_radius(mesh, xa, xb, cy, cz):
        v = dr(mesh, xa, xb, cy, cz)
        meas["disc_radius"][_k(xa, xb, cy, cz)] = v
        return v

    def shin_bore_r(shin, cy, cz, x0=72.0, x1=80.0):
        v = sb(shin, cy, cz, x0, x1)
        meas["shin_bore_r"] = dict(cy=cy, cz=cz, x0=x0, x1=x1, r=v)
        return v
    AC.wheel_face, AC.flange_back, AC.disc_radius, AC.shin_bore_r = wheel_face, flange_back, disc_radius, shin_bore_r
    from checks import bodylib as F
    wheel = "R_" + AC.WHEEL

    class _Sections:
        def __init__(self, m):
            self._m = m

        def __getattr__(self, k):
            return getattr(self._m, k)

        def section(self, plane_origin, plane_normal):
            sec = self._m.section(plane_origin=plane_origin, plane_normal=plane_normal)
            meas["section"][_k(*plane_origin, *plane_normal)] = _arr(np.asarray(sec.vertices))
            return sec
    mesh_orig = F.Body.mesh
    F.Body.mesh = lambda self, n: _Sections(mesh_orig(self, n)) if n == wheel else mesh_orig(self, n)
    var, sp = json.loads(AC.VARIANT.read_text()), json.loads(AC.SHELL_PASS.read_text())
    rec = json.loads((AC.OUT / "records.json").read_text())["plan"]["rounds"]["neighbours"]
    round_orig = AC.round_free_edges
    used = {}

    def rounds(P, body, sleeves, washers):
        b = _restricted_body(var, rec, sp)
        out = round_orig(P, b, sleeves, washers)
        used.update(names=out[1]["neighbours"], body=b)
        return out
    AC.round_free_edges = rounds
    AC.build_right()
    F.Body.mesh = mesh_orig
    assert used["names"] == rec, (used["names"], rec)
    by = {p["name"]: p for p in sp["parts"]}
    rows = [dict(name=n, native_step=by[n]["native_step"], native_step_offset_mm=by[n].get("native_step_offset_mm"))
            for n in ("R_" + AC.PART, "R_" + AC.SLEEVES)]
    sk = dict(source_manifest=_rel(AC.VARIANT), source_rows_manifest=_rel(AC.SHELL_PASS), holes=list(holes.values()),
              parts=rows, wheel=_arr(meas), neighbour_reach_mm=NEIGHBOUR_REACH, neighbours=_clouds(got["shape"], got["up"], used["body"], rec))
    _write("foot.coupler", sk)
    return sk


def _k(*v) -> str:
    return "|".join(f"{float(x):.4f}" for x in v)


def _hkey(h) -> str:
    return _k(*np.asarray(h["opening"], float), *np.asarray(h["axis_out"], float))


def _install_coupler(level):
    import interfaces as I
    import ankle_coupler_screws as AC
    import cad_ops as C
    from checks import bodylib as F
    import foot_roll_servo as FRS
    sk = _sk("foot.coupler")
    iface = dict(holes=_holes(sk["holes"]))
    I.instances = lambda body, man: iface
    FRS.snap_iface = lambda i: i
    FRS.SHELL_PASS = _NoManifest(str(FRS.SHELL_PASS))
    AC.VARIANT = _Given(json.dumps(dict(parts=[], joints=[])))
    AC.SHELL_PASS = _Given(json.dumps(dict(parts=sk["parts"])))
    m = sk["wheel"]

    def look(table, key):
        if key not in m[table]:
            raise KeyError(f"foot skeleton: no wheel {table} at {key}; re-extract (python -B robot/body/components/foot.py extract coupler)")
        return m[table][key]
    AC.wheel_face = lambda mesh, h, ring=3.0, n=8: look("wheel_face", _hkey(h))
    AC.flange_back = lambda mesh, base, s, cy, cz: look("flange_back", _k(base, s, cy, cz))
    AC.disc_radius = lambda mesh, xa, xb, cy, cz: look("disc_radius", _k(xa, xb, cy, cz))
    sb = m["shin_bore_r"]

    def shin_bore_r(shin, cy, cz, x0=72.0, x1=80.0):
        assert abs(cy - sb["cy"]) < 1e-6 and abs(cz - sb["cz"]) < 1e-6 and (x0, x1) == (sb["x0"], sb["x1"]), "shin bore asked elsewhere: re-extract"
        return sb["r"]
    AC.shin_bore_r = shin_bore_r

    wheel = "R_" + AC.WHEEL          # a neighbour too: its cloud, and the hub section wheel_side cuts
    F.Body = lambda man: _SkeletonBody(sk["neighbours"], {"R_" + AC.PART: None, "R_shin_combined": None}, {wheel: m["section"]})
    if level == "draft":
        AC.round_free_edges = lambda P, body, sleeves, washers: (P, {})
        AC.fillet_ear_junctions = lambda P, *a, **k: P
        AC.rounded_pocket = lambda x, y0, z, y1, r, fr: C.cylinder((x, y0, z), (x, y1, z), r)
        AC.pocket_along_x = lambda x_seat, s, y, z, x_end, r, fr: C.cylinder((x_seat, y, z), (x_end, y, z), r)
    else:
        _serve_clouds()
    return AC


def _build_coupler(level):
    AC = _install_coupler(level)
    r = AC.build_right()
    parts = [(AC.PART, r["part"]), (AC.SLEEVES, r["sleeves"])]
    parts += [(f"{AC.WASHER_PART}_{i}", w) for i, w in enumerate(r["washers"])]
    return _occ_parts(parts)


# ------------------------------------------------------------------------------------------------ shell
def extract_shell() -> dict:
    """The foot shell's reads, by foot_shell.py's own functions on the manifest its build reads: the heel taper's nodes,
    the boss sites, the plate's top under each retention pad, the FSR sites, the bond film's mesh and the plate's lateral
    strip the toe part slides past."""
    import trimesh
    import foot_shell as FS
    FS.MANIFEST, FS._MAN = FS.BUILD_MANIFEST, None
    FS._MESH.clear()
    T = FS.heel_taper()
    sites = FS.retention_sites()
    top = {h: dict(r=FS.pad_r(h), z=FS._plate_top_under(s, FS.pad_r(h))) for h, s in sites.items()}
    geo = {k: dict(c=_arr(v["c"]), d=_arr(v["d"])) for k, v in FS.site_geometry().items()}
    bond = f"R_{FS.BOND}"
    has_bond = bond in FS.body().parts
    import manifold3d as M
    pl = FS.mesh(FS.PLATE_PART)
    hi = pl.bounds[1]
    strip = FS.K.to_trimesh(FS._mf(pl) ^ FS._box([hi[0] - FS.SLIDE_BAND, -300, -50], [300, 300, 200]))
    assert isinstance(strip, trimesh.Trimesh) and len(strip.faces)
    sk = dict(source_manifest=_rel(FS.BUILD_MANIFEST), taper=dict(y=_arr(T.y), w=_arr(T.w)), boot_screws=_arr(list(sites.values())),
              plate_top_under_pad=top, fsr_sites=geo,
              bond=dict(name=bond, vertices=_pack(FS.mesh(bond).vertices), faces=_pack(FS.mesh(bond).faces, "<i8")) if has_bond else None,
              plate_strip=dict(vertices=_pack(strip.vertices), faces=_pack(strip.faces, "<i8"), band_mm=FS.SLIDE_BAND))
    _write("foot.shell", sk)
    return sk


def _install_shell():
    import trimesh
    import foot_shell as FS
    sk = _sk("foot.shell")
    FS.BUILD_MANIFEST = _NoManifest(str(FS.BUILD_MANIFEST))
    FS.MANIFEST = _NoManifest(str(ROOT / "artifacts/robot/body/hip-shell/hip-section/assembly-parts-pelvis-core.json"))
    FS.manifest = lambda: (_ for _ in ()).throw(RuntimeError("foot.shell read the body manifest: add what it needs to the foot skeleton"))
    T = FS.Taper(np.array(sk["taper"]["y"], float), np.array(sk["taper"]["w"], float))
    FS._TAPER = T
    FS.heel_taper = lambda verbose=False, today_y=None, slack=None: T
    sites = {s["half"]: s for s in sk["boot_screws"]}
    FS.retention_sites = lambda: sites

    def plate_top(s, r, reach=8.0):
        t = sk["plate_top_under_pad"][s["half"]]
        assert abs(r - t["r"]) < 1e-9 and reach == 8.0, "plate top asked for another pad: re-extract"
        return t["z"]
    FS._plate_top_under = plate_top
    FS.site_geometry = lambda: {k: dict(c=np.array(v["c"], float), d=np.array(v["d"], float)) for k, v in sk["fsr_sites"].items()}
    meshes = {FS.PLATE_PART: trimesh.Trimesh(_unpack(sk["plate_strip"]["vertices"]), _unpack(sk["plate_strip"]["faces"]), process=False)}
    parts = {}
    if sk["bond"]:
        b = sk["bond"]
        meshes[b["name"]] = trimesh.Trimesh(_unpack(b["vertices"]), _unpack(b["faces"]), process=False)
        parts[b["name"]] = {}

    def mesh(name):
        if name not in meshes:
            raise KeyError(f"foot.shell asked for {name}: add it to the foot skeleton")
        return meshes[name]
    FS.mesh = mesh
    FS.body = lambda: type("SkeletonBody", (), dict(parts=parts))()
    return FS


def _build_shell(level):
    FS = _install_shell()
    out = {}
    for k, m in FS.parts().items():
        m = FS.print_clean(m)
        out[k] = m
        out["L" + k[1:]] = FS.mirror_x(m)
    for half in ("toe", "heel"):
        sc, sl = FS.retention_hardware(half)
        for kind, m in ((FS.RET["screw"]["name"], sc), ("steel_sleeve", sl)):
            out[f"R_foot_boot_{half}_{kind}"] = m
            out[f"L_foot_boot_{half}_{kind}"] = FS.mirror_x(m)
    return out


# ------------------------------------------------------------------------------------------------ the section
def build(component: str, level: str) -> dict:
    """{part name: [solids] or trimesh} for the component, R and L."""
    stage = COMPONENTS[component]
    if stage == "roll-servo":
        FRS = _install_servo()
        out = {}
        for side in ("R", "L"):
            sv = FRS.solids(side)
            for m in FRS.MEMBERS:
                out[FRS.name(side, m)] = list(sv[m])
        return out
    if stage == "plate":
        return _build_plate(level)
    if stage == "coupler":
        return _build_coupler(level)
    return _build_shell(level)


EXTRACT = {"roll-servo": extract_roll_servo, "plate": extract_plate, "coupler": extract_coupler, "shell": extract_shell}

if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "extract" and sys.argv[2] in EXTRACT:
        EXTRACT[sys.argv[2]]()
    else:
        sys.exit("usage: foot.py extract " + "|".join(EXTRACT))
