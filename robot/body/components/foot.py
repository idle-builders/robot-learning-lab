"""Foot components on the skeleton (docs/research/build-and-landing.md "A different paradigm"; recipe in README.md here).

Four generators make the foot today, each reading the whole-body manifests and other builders' outputs:
  foot-roll-servo       robot/body/leg/foot_roll_servo.py: the ankle-roll ST3215 members of the vendor STEP, placed with
                        transforms registered on the shell-pass manifest's old C047 rows (registration)
  foot-screws           robot/body/leg/foot_screws.py: the parametric plate at the registered servo holes and boot boss
                        sites, rounded as it is built by foot_plate.py
  ankle-coupler-screws  robot/body/motor-refit/ankle_coupler_screws.py: the parametric coupler at the roll horn's and the
                        ankle-pitch wheel's holes and faces measured on the wheel mesh, inside the shin's bore, rounded as
                        it is built by ankle_coupler.py
  foot-shell            robot/body/leg/foot_shell.py: the boot (toe part, heel cap) and TPU sole, a sweep with a medial heel
                        taper fitted to the foot's parts, retention at the plate's boss sites, the toe part's slide channel past
                        the plate, the sole recessed by the bond film, pockets at the FSR sites
`extract` runs each builder once on today's body with recorders on those reads and writes what they returned into the
foot skeleton (robot/body/skeleton/foot-<component>.json); `install` points the builder at it, so a foot component reads
its skeleton and its own code, never the manifests (reading them fails loudly) or another generator's outputs.

Components (R built, L mirrored; the servo's L is its own placement, as the builder does):
  foot.roll-servo   R/L_foot_roll_ST3215_{case,horn,shaft,idler}: vendor STEP members on the skeleton's transforms (bought;
                    the same at both levels)
  foot.plate        R/L_foot_monocoque_combined, its steel sleeves, M2 washers and heat-set inserts
  foot.coupler      R/L_ankle_coupler_combined, its steel sleeves and M3 washers
  foot.shell        R/L_foot_boot_toe, _boot_heel, _sole_tpu and the boot retention screws and sleeves; mesh booleans
                    (Manifold), the same at both levels
Levels: draft (the plate's and the coupler's 3D rounds skipped) and final (the builders unchanged)."""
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

SOURCES = ["robot/body/leg/foot_roll_servo.py", "robot/body/leg/foot_roll_servo.bom.yaml", "robot/body/leg/foot_screws.py", "robot/body/leg/foot_plate.py",
           "robot/body/leg/foot_screws.bom.yaml", "robot/body/leg/foot_shell.py", "robot/body/leg/foot_shell.bom.yaml",
           "robot/body/motor-refit/ankle_coupler_screws.py", "robot/body/motor-refit/ankle_coupler_screws.bom.yaml",
           "robot/body/motor-refit/ankle_coupler.py", "robot/body/design_kit/rounding.py"]
SKELETON_DIR = ROOT / "robot/body/skeleton"
COMPONENTS = {
    "foot.roll-servo": "roll-servo",
    "foot.plate": "plate",
    "foot.coupler": "coupler",
    "foot.shell": "shell",
}
FINAL_TIMEOUT_S = 7200   # the coupler still runs the legacy rounding search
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


class _NoBody:
    """The body a builder asks for, when every read it makes of it is served from the skeleton."""
    parts = {}

    def mesh(self, name):
        return None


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
    """Capture the registered case holes, sleeve bounds and boot boss sites."""
    import foot_screws as FSC

    iface, sleeve_bounds, sites = FSC.plate_inputs()
    sk = dict(source_manifest=_rel(FSC.SHELL_PASS),
              holes=[_arr(h) for _, h in FSC.case_holes(iface)],
              sleeve_bounds_mm=[_arr(b) for b in sleeve_bounds], boot_screws=sites)
    _write("foot.plate", sk)
    return sk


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
    import foot_screws as FSC

    sk = _sk("foot.plate")
    iface = dict(holes=_holes(sk["holes"]))
    r = FSC.build_plate(iface, sk["sleeve_bounds_mm"], sk["boot_screws"], level=level)
    parts = [(FSC.PART, r["part"]), (FSC.SLEEVES, r["sleeves"])]
    parts += [(f"{FSC.WASHER_PART}_{i}", w) for i, w in enumerate(r["washers"])]
    parts += [(f"{FSC.INSERT_PART}_{h}", w) for h, w in sorted(r["inserts"].items())]
    return _occ_parts(parts)


# ------------------------------------------------------------------------------------------------ coupler
def extract_coupler() -> dict:
    """The coupler's reads: the roll horn's and the wheel's defined holes, the refit's old sleeve row (it sets the stacks),
    and the wheel faces, flange backs, disc radii and the shin's bore radius the builder measures on the meshes. The coupler
    is round by design (ankle_coupler.py): no rounding neighbours."""
    import ankle_coupler_screws as AC
    import screw_plan as SP
    holes = {}
    full = SP.hole_positions

    def rec_holes(iface, sp, labels):
        out = full(iface, sp, labels)
        for h in out:
            holes[h["hole_id"]] = {k: _arr(v) for k, v in h.items()}
        return out
    SP.hole_positions = rec_holes
    meas = dict(wheel_face={}, flange_back={}, disc_radius={})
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
    sp = json.loads(AC.SHELL_PASS.read_text())
    AC.build_right()
    by = {p["name"]: p for p in sp["parts"]}
    rows = [dict(name=n, native_step=by[n]["native_step"], native_step_offset_mm=by[n].get("native_step_offset_mm"))
            for n in ("R_" + AC.SLEEVES,)]
    sk = dict(source_manifest=_rel(AC.VARIANT), source_rows_manifest=_rel(AC.SHELL_PASS), holes=list(holes.values()),
              parts=rows, wheel=_arr(meas))
    _write("foot.coupler", sk)
    return sk


def _k(*v) -> str:
    return "|".join(f"{float(x):.4f}" for x in v)


def _hkey(h) -> str:
    return _k(*np.asarray(h["opening"], float), *np.asarray(h["axis_out"], float))


def _install_coupler(level):
    import interfaces as I
    import ankle_coupler_screws as AC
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
    F.Body = lambda man: _NoBody()
    AC.LEVEL = level                              # draft: ankle_coupler.build skips the 3D rounds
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
