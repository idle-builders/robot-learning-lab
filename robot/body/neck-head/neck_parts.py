"""Neck / head printed connectors and their screws in the body manifest (Idle T-6dvwjq).

  connectors CONNECTOR...   rebuild the selected-family solid and the sleeves of the connectors (names of
                            connector_screws.json), write the native STEP + NPZ and update their manifest entries
  screws [CONNECTOR...]     generate the screws of the connectors from the defined holes they land in
                            (robot/body/fastening/screw_plan.py, connector_screws.json here) and put them into the
                            manifest in place of the legacy neck screws and washers (names stay); the cradle also gets
                            its 2 torso anchor screws into the chassis inserts (neck_anchor.json, T-jxshhv)

  python3 infra/tools/memguard.py --limit-gb 6 -- .venv/bin/python -B robot/body/neck-head/neck_parts.py connectors neck_yaw_to_pitch_link
The manifest is the declared body manifest (bom_config.body_manifest(); an artifact: run this after the manifest is rebuilt). Every number is a
measurement in mm; nothing here accepts or rejects."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "robot/body/bom"))
import bom_config as BOM_CONFIG  # noqa: E402
CFG = BOM_CONFIG.section("build-neck-head-connectors")   # configured values: robot/body/neck-head/build_neck_head_connectors.bom.yaml config:

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def _own(name: str, alias: str):
    """This folder's module by file path under a unique name: other body folders also have a `common.py`, and when
    roll_flip_checks.build_manifest imports this file the leg's `common` is already in sys.modules."""
    import importlib.util
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


C = _own("common", "neck_head_common")
DH = _own("defined_holes", "neck_head_defined_holes")

ROOT = C.ROOT
STAGE = CFG["STAGE"]
STEEL_G_MM3 = BOM_CONFIG.density_g_mm3(CFG["HARDWARE_MATERIAL"])   # steel screws, washers and sleeves
BRASS_G_MM3 = BOM_CONFIG.density_g_mm3(CFG["INSERT_MATERIAL"])     # heat-set inserts
LEGACY = {"neck_root_cradle": ("neck_root_M2x6_", "neck_root_M2_washer_"),
          "neck_yaw_to_pitch_link": ("neck_yaw_horn_M2x5_", "neck_pitch_horn_M2x5_"),
          "neck_pitch_to_head_cradle": ("neck_head_M2x5_", "neck_head_M2_washer_"),
          "head_sensor_compute_carrier": ()}


XM335_CONNECTORS = ("neck_root_cradle", "neck_yaw_to_pitch_link", "neck_pitch_to_head_cradle")


def _sha(f: Path) -> str:
    return hashlib.sha256(f.read_bytes()).hexdigest()


def _rel(f: Path) -> str:
    return str(f.relative_to(ROOT))


def _entry(man: dict, name: str) -> dict:
    return next(p for p in man["parts"] if p["name"] == name)


def _npz(m, f: Path):
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, vertices=np.asarray(m.vertices, np.float32), faces=np.asarray(m.faces, np.int32))


def printed_g_cm3(name: str) -> float:
    """Density of a printed connector from its declared material (its definition entry's process.material; the
    definition's PRINTED_MATERIAL when no entry claims it), robot/body/checks/data/materials.json."""
    return BOM_CONFIG.density_kg_mm3(name, "build-neck-head-connectors") * 1e6


def rebuild(connector: str, man: dict) -> None:
    import trimesh
    from build123d import Compound, export_step
    import build_neck_head_connectors as B
    stage = STAGE[connector]
    bname = C.STAGE_PART_BASENAMES[stage]
    fam = json.loads((C.ART / "combined/manifest.json").read_text())["stages"][stage]["selected_family"]
    sol = B.BUILDERS[stage](fam)
    name = f"combined__{bname}"
    step, npz = C.ART / "parts" / f"{name}.step", C.ART / "parts" / f"{name}.npz"
    export_step(sol, str(step))
    C.save_solid_npz(sol, npz, tol=0.05)
    z = np.load(npz); mesh = trimesh.Trimesh(z["vertices"], z["faces"], process=False)
    rho = printed_g_cm3(name)
    e = _entry(man, name)
    e.update(native_step=_rel(step), native_step_sha256=_sha(step), mesh=_rel(npz), mesh_sha256=_sha(npz),
             bounds_mm=[np.round(mesh.bounds[0], 3).tolist(), np.round(mesh.bounds[1], 3).tolist()],
             volume_mm3=round(float(sol.volume), 2), mass_kg=round(float(sol.volume) * rho * 1e-6, 6))
    slv = C.build_stage_sleeves(stage)
    sstep, snpz = C.ART / "combined" / f"{bname}_sleeves.step", C.ART / "combined" / f"{bname}_sleeves.npz"
    export_step(Compound(children=[s["solid"] for s in slv]), str(sstep))
    parts = []
    for s in slv:
        v, f = C.solid_to_watertight_arrays(s["solid"], tol=0.04)
        parts.append(trimesh.Trimesh(v, f, process=False))
    allm = trimesh.util.concatenate(parts)
    _npz(allm, snpz)
    es = _entry(man, f"{name}_steel_sleeves")
    es.update(native_step=_rel(sstep), native_step_sha256=_sha(sstep), mesh=_rel(snpz), mesh_sha256=_sha(snpz),
              bounds_mm=[np.round(allm.bounds[0], 3).tolist(), np.round(allm.bounds[1], 3).tolist()],
              native_solid_count=len(slv), native_validity=[True] * len(slv),
              mass_kg=round(sum(s["mass_g"] for s in slv) / 1000.0, 6))
    if connector == "head_sensor_compute_carrier":
        carrier_sleeve_entry(es, allm)
    elif connector == "neck_pitch_to_head_cradle":
        cradle_sleeve_entry(es, allm)
    print(f"{connector}: {fam} volume {sol.volume:.1f} mm3, {len(slv)} sleeves of {slv[0]['length_mm']} .. {slv[-1]['length_mm']} mm")


def apply(man: dict) -> list[str]:
    """Point the manifest's neck connector + sleeve entries at the files `connectors` built (artifacts/robot/body/neck-head)
    and generate their screws; called by robot/body/leg/roll_flip_checks.py build_manifest so a rebuild keeps them.
    Connectors whose files are not built here are left as they are, with a warning (run `neck_parts.py connectors ...`)."""
    import trimesh
    log, built = [], []
    for conn, stage in STAGE.items():
        if conn in XM335_CONNECTORS:      # the XM335 neck left the body (T-v7bxz9): neck_core.py apply drops these connectors and
            continue                      # their screws, and their defined holes are no longer in the body manifest
        bname = C.STAGE_PART_BASENAMES[stage]
        name = f"combined__{bname}"
        rho = printed_g_cm3(name)
        files = (C.ART / "parts" / f"{name}.step", C.ART / "parts" / f"{name}.npz",
                 C.ART / "combined" / f"{bname}_sleeves.step", C.ART / "combined" / f"{bname}_sleeves.npz")
        if not all(f.exists() for f in files):
            print(f"WARNING neck: {conn} not built in {_rel(C.ART)}, the unedited connector and its legacy screws stay; "
                  f"run `.venv/bin/python -B robot/body/neck-head/neck_parts.py connectors {conn}` (T-6dvwjq) first")
            continue
        for (step, npz), ename, dens in (((files[0], files[1]), name, rho), ((files[2], files[3]), f"{name}_steel_sleeves", STEEL_G_MM3 * 1e3)):
            z = np.load(npz); m = trimesh.Trimesh(z["vertices"], z["faces"], process=False)
            _entry(man, ename).update(native_step=_rel(step), native_step_sha256=_sha(step), mesh=_rel(npz), mesh_sha256=_sha(npz),
                                      bounds_mm=[np.round(m.bounds[0], 3).tolist(), np.round(m.bounds[1], 3).tolist()],
                                      mass_kg=round(abs(float(m.volume)) * dens * 1e-6, 6),
                                      neck_parts="built by robot/body/neck-head/neck_parts.py connectors (T-6dvwjq)")
            if ename == name:            # the recorded volume follows the rebuilt part (it kept the volume of an earlier build)
                _entry(man, ename)["volume_mm3"] = round(abs(float(m.volume)), 2)
            if conn == "head_sensor_compute_carrier" and ename.endswith("_steel_sleeves"):
                carrier_sleeve_entry(_entry(man, ename), m)
            elif conn == "neck_pitch_to_head_cradle" and ename.endswith("_steel_sleeves"):
                cradle_sleeve_entry(_entry(man, ename), m)
        built.append(conn)
        log.append(f"{name}: rebuilt neck connector + sleeves (neck_parts.py)")
    if built:
        log += [f"{p['name']}: {p['thread_label']}x{p['length_mm']:g} into {p['hole_id']}" for p in screws(built, man, None)]
    return log


def screws(connectors: list[str], man: dict, path: Path) -> list[dict]:
    """Replace the legacy neck screws and washers by the screws generated from the defined holes."""
    from checks import bodylib
    import interfaces as I
    import screw_plan as SP
    drop = {p["name"] for p in man["parts"] if any(p["name"].endswith(k + str(i)) for c in connectors for k in LEGACY[c] for i in range(8))
            and p["name"].startswith("upper__neck_")}
    man["parts"] = [p for p in man["parts"] if p["name"] not in drop]
    if "neck_pitch_to_head_cradle" in connectors:
        pitch_case_washers(man)
    body = bodylib.Body(man)
    iface = I.instances(body, man)
    for h in iface["holes"]:     # a hole is tapped as deep as the drawing says (the modelled bore of some case holes runs on to 18.6 mm)
        if h.get("drawing_max_tap_depth_mm"):
            h["depth_mm"] = min(h["depth_mm"], h["drawing_max_tap_depth_mm"])
    plans = []
    for conn in connectors:
        if conn == "head_sensor_compute_carrier":
            plans += head_screws(man)
            continue
        for pl in SP.plan_connector(body, iface, conn, "", spec=DH.connectors()[conn]):
            plans.append(_add_screw(man, pl))
        if conn == "neck_root_cradle":
            plans += anchor_screws(man)
    return plans


def pitch_case_washers(man: dict) -> None:
    """The 4 ISO 7089 M2 washers under the cradle's pitch case screws (T-acpw7j, pitch_case_joint.json): on the rear plate's rear face (the
    case's seat plane + the plate thickness along the hole axis), toward the head. In the connector's clamped stack (connector_screws.json),
    so the generated screws stand on them; the legacy washer names they reuse are dropped with the legacy screws first."""
    pj = C.pitch_case_joint()
    w = pj["washer"]
    sites = [x for x in DH.seat_sites("neck_pitch_to_head_cradle") if x["group"] == "pitch_case_rear"]
    man["parts"] = [p for p in man["parts"] if p["name"] not in set(w["names"])]
    for x, nm in zip(sites, w["names"]):
        ax = np.asarray(x["axis_out"], float)
        base = np.asarray(x["centre"], float) + float(pj["plate_t_mm"]) * ax
        _add_hardware(man, nm, _ring(base, ax, float(w["d1"]) / 2, float(w["d2"]) / 2, float(w["h"])), "washer",
                      f"{w['standard']} {w['thread']} washer d1 {w['d1']} / d2 {w['d2']} x {w['h']} under the pitch case screw into {x['hole_id'].split(':')[1]} (T-acpw7j)")


def anchor_plans() -> list[dict]:
    """The 2 neck anchor screws (T-jxshhv, neck_anchor.json): ISO 7380-1 M3 head on the cradle spine plate's rear face, through its plain hole
    into the brass M3 x 4 heat-set insert that fills the chassis pad from its rear face (the plate's seat) inward; the smallest standard length
    that reaches the 1 d reference with its thread ending inside the insert (screw_plan.choose_length; the 0.5 mm point stands in the tip
    bore behind the insert)."""
    import head_holes as HH
    import screw_plan as SP
    na = C.neck_anchor()
    st = SP.standards()
    h = na["head"]
    std = st["head_types"][h["standard"]][h["thread"]]
    ins = na["insert"]
    pt, depth = float(st["point_mm"]), float(ins["length"])
    ref = float(ins["engagement_x_d"]) * float(HH.thread(ins["thread"])["major"])
    face, rear = float(na["face_y_mm"]), float(na["plate_rear_y_mm"])
    stack = rear - face
    out = []
    for i, (x, z) in enumerate(na["sites_xz_mm"]):
        pick = SP.choose_length(stack, depth, ref, [float(L) for L in sorted(std["lengths"])], pt)
        L = float(pick["length_mm"])
        pick.update(engagement_mm=round(min(L - pt - stack, depth), 3), tip_past_insert_mm=round(L - stack - depth, 3))
        out.append(dict(name=HH.named(na["screws"][i], h["thread"], L), group="neck_anchor", thread=h["thread"], thread_label=h["thread"],
                        head_standard=h["standard"], head_dia_mm=std["dk"], head_height_mm=std["k"], countersunk=False, terminal_material="brass",
                        opening=np.array([float(x), face, float(z)]), axis_out=np.array([0.0, 1.0, 0.0]), stack_mm=stack, hole_depth_mm=depth,
                        reference_engagement_mm=ref, point_mm=pt, hole_id=f"neck_anchor_insert_{i}:thread", owning_link="torso", head_gap_mm=0.0,
                        **pick))
    return out


def anchor_screws(man: dict) -> list[dict]:
    """Put the 2 neck anchor screws into the manifest in place of the v21 M3x16 countersunk screws, their washers and nuts (T-jxshhv; the
    brass inserts they end in belong to the chassis sleeve part, robot/body/torso/torso_screws.py); an earlier generated length is dropped."""
    import re
    na = C.neck_anchor()
    plans = anchor_plans()
    stale = [re.compile(re.escape(b).replace("_M3_", r"_M3(?:x[0-9p.]+)?_") + "$") for b in na["screws"]]
    man["parts"] = [p for p in man["parts"] if p["name"] not in set(na["legacy_parts"]) and not any(r.match(p["name"]) for r in stale)]
    for pl in plans:
        pl["bom_group"] = f"{pl['group']}_{pl['thread_label']}x{pl['length_mm']:g}"
        _add_screw(man, pl)
    return plans


def head_screws(man: dict) -> list[dict]:
    """The head carrier's 4 compute, 8 camera, 1 mic and 2 neck-root screws generated from the supplier spacers / nuts / shims, the catalogue
    inserts and the connector specs (head_holes.py, measured on the shell-pass manifest), with the ISO 7092 washers of the compute posts (the
    neck-root screws end in the cradle tongue's heat-set inserts, T-9wjdqc; the ISO 4032 nuts before them are dropped); the legacy screws they replace are dropped, and so are the camera standoffs and washers, the mic shims and the
    compute spacers a printed column replaces (T-5bqc3m)."""
    import re
    import head_holes as HH
    st4 = C.stage_interface_specs()["stage4_head_sensor_compute_carrier"]
    s3 = C.stage_interface_specs()["stage3_neck_pitch_to_head_cradle"]["load"]
    tongue_rear = float(s3["centres"][0][1])        # the cradle tongue's rear face: the heat-set inserts' screw end (T-9wjdqc)
    rear = HH.plate_faces()[1]
    comp = HH.compute_posts()
    root = HH.root_plans(st4["support"]["centres"], rear, tongue_rear)
    plans = HH.screw_plans() + root
    drop = {n for g in HH.POSTS.values() if g is not HH.POSTS["compute"] for n in g.get("spacers", []) + g.get("washers", []) + g.get("drop", [])}
    drop |= {r["spacer"] for r in comp if r["kind"] == "column"}
    extra = list(HH.POSTS["compute"]["washer"]["names"]) + list(HH.POSTS["neck_root"].get("legacy", []))
    names = {p["name"] for p in plans} | {n for g in HH.POSTS.values() for n in g.get("legacy_screws", [])} | drop | set(extra)
    # an earlier generated length of the same post: B0410_camera_M2_0 is stored as B0410_camera_M2x<L>_0
    stale = []
    for g in HH.POSTS.values():
        tok = HH.thread_token(g["head"]["thread"])
        stale += [re.compile(re.escape(b).replace(f"_{tok}_", rf"_{tok}(?:x[0-9p.]+)?_") + "$") for b in g["screws"]]
    man["parts"] = [p for p in man["parts"] if p["name"] not in names and not any(r.match(p["name"]) for r in stale)]
    for pl in plans:
        pl["bom_group"] = f"{pl['group']}_{pl['thread_label']}x{pl['length_mm']:g}"
        _add_screw(man, pl)
    w = HH.POSTS["compute"]["washer"]
    for r in comp:              # the washer: plate-side face on the washer floor (plate front or counterbore floor), toward the head
        ax = -np.asarray(r["plan"]["axis_out"], float)          # +y, into the plate
        base = np.array(r["centre"], float); base[1] = r["floor"]
        _add_hardware(man, r["washer"], _ring(base, -ax, float(w["d1"]) / 2, float(w["d2"]) / 2, float(w["h"])), "washer",
                      f"{w['standard']} {w['thread']} small washer d1 {w['d1']} / d2 {w['d2']} x {w['h']} under {r['plan']['name']} (T-5bqc3m)")
    return plans


def _ring(base, axis, ri: float, ro: float, h: float):
    """Washer envelope: an annulus from `base` along `axis` for h (mm)."""
    import trimesh
    m = trimesh.creation.annulus(r_min=ri, r_max=ro, height=h, sections=64)
    m.apply_translation([0, 0, h / 2])
    return _to_axis(m, base, axis)


def _to_axis(m, base, axis):
    a = np.asarray(axis, float); a /= np.linalg.norm(a)
    u = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0]); u /= np.linalg.norm(u)
    T = np.eye(4); T[:3, :3] = np.c_[u, np.cross(a, u), a]; T[:3, 3] = np.asarray(base, float)
    m.apply_transform(T)
    if m.volume < 0:
        m.invert()
    return m


def _add_hardware(man: dict, name: str, m, kind: str, material: str) -> None:
    f = C.ART / "parts" / f"{name}.npz"
    _npz(m, f)
    man["parts"].append(dict(
        name=name, physical_part_id=name, owning_link="head", role="standard_nominal", mesh=_rel(f), mesh_sha256=_sha(f), mesh_units="mm",
        bounds_mm=[np.round(m.bounds[0], 3).tolist(), np.round(m.bounds[1], 3).tolist()], volume_mm3=round(float(m.volume), 3),
        mass_kg=round(float(m.volume) * STEEL_G_MM3 / 1000.0, 7), material=material, color=[128, 136, 146, 255], display_group="mechanism",
        display_groups=["mechanism"], overlay_id="actuators_and_hardware", parent_assembly="complete_fdm_ape_body_assembly",
        inspection_reference=False, mass_basis=f"mesh volume x {STEEL_G_MM3 * 1e3:g} g/cm3 ({CFG['HARDWARE_MATERIAL']})", hardware_kind=kind))
    print(f"{name}: {material}")


def _load_mesh(path: str):
    from checks import bodylib as BL
    return BL.load_mesh(path)


def carrier_sleeve_entry(e: dict, mesh) -> None:
    """Material, mass and note of the carrier's sleeve part from what it holds (head_holes.py): the brass camera / mic heat-set inserts (the neck
    root and compute posts have plain holes, T-5bqc3m K2); a component whose extents are the insert's length and twice its modelled radius
    (0.15 mm) is an insert, any other component is counted as 304 steel and named in the material."""
    import head_holes as HH
    ins = HH.sleeve("camera")
    n_cam, n_mic = len(HH.POSTS["camera"]["screws"]), len(HH.POSTS["mic"]["screws"])
    mass, n_brass, n_steel = 0.0, 0, 0
    for c in mesh.split(only_watertight=False):
        brass = bool(np.allclose(np.sort(c.extents), np.sort([float(ins["length"]), 2 * float(ins["ro"]), 2 * float(ins["ro"])]), atol=0.15))
        mass += abs(float(c.volume)) * (BRASS_G_MM3 * 1e-3 if brass else STEEL_G_MM3 * 1e-3)
        n_brass += brass; n_steel += not brass
    steel = f" + {n_steel} x unrecognised component counted as {CFG['HARDWARE_MATERIAL']} ({STEEL_G_MM3 * 1e3:g} g/cm3)" if n_steel else ""
    e.update(material=f"{n_brass} x brass M2 x {ins['length']:g} knurled heat-set inserts ({n_cam} camera, {n_mic} mic; {BRASS_G_MM3 * 1e3:g} g/cm3; modelled at the "
                      f"{2 * ins['ro']:g} mm hole, catalogue knurl OD {ins['catalogue_od']:g}){steel}",
             mass_kg=round(mass, 6), mass_basis=f"per component: inserts x {BRASS_G_MM3 * 1e3:g} g/cm3 ({CFG['INSERT_MATERIAL']})" + (f", other x {STEEL_G_MM3 * 1e3:g} g/cm3 ({CFG['HARDWARE_MATERIAL']})" if n_steel else ""),
             neck_parts=f"built by robot/body/neck-head/neck_parts.py connectors (T-6dvwjq); {n_brass} brass heat-set inserts, no steel sleeves (T-5bqc3m)")


def cradle_sleeve_entry(e: dict, mesh) -> None:
    """Material and mass of the cradle's sleeve part (T-9wjdqc): the 2 brass M3 heat-set inserts of the carrier tongue (a component whose
    extents are the insert's length and hole diameter, 0.15 mm); the pitch case screws have plain holes and ISO 7089 washers since T-acpw7j,
    any other component is counted as 304 steel and named."""
    import head_holes as HH
    ins = HH.root_insert()
    mass, n_brass, n_steel = 0.0, 0, 0
    for c in mesh.split(only_watertight=False):
        brass = bool(np.allclose(np.sort(c.extents), np.sort([float(ins["length"]), 2 * float(ins["ro"]), 2 * float(ins["ro"])]), atol=0.15))
        mass += abs(float(c.volume)) * (BRASS_G_MM3 * 1e-3 if brass else STEEL_G_MM3 * 1e-3)
        n_brass += brass; n_steel += not brass
    steel = f" + {n_steel} x unrecognised component counted as {CFG['HARDWARE_MATERIAL']} ({STEEL_G_MM3 * 1e3:g} g/cm3)" if n_steel else ""
    e.update(material=f"{n_brass} x brass {ins['thread']} x {ins['length']:g} knurled heat-set inserts ({BRASS_G_MM3 * 1e3:g} g/cm3; modelled at the "
                      f"{2 * ins['ro']:g} mm hole, carrier tongue, T-9wjdqc){steel}; the pitch case M2 holes are plain (T-acpw7j)",
             mass_kg=round(mass, 6), mass_basis=f"per component: inserts x {BRASS_G_MM3 * 1e3:g} g/cm3 ({CFG['INSERT_MATERIAL']})" + (f", other x {STEEL_G_MM3 * 1e3:g} g/cm3 ({CFG['HARDWARE_MATERIAL']})" if n_steel else ""),
             neck_parts=f"built by robot/body/neck-head/neck_parts.py connectors (T-6dvwjq); {n_brass} brass heat-set inserts, no steel sleeves (T-acpw7j)")


def _add_screw(man: dict, pl: dict) -> dict:
    import screw_plan as SP
    m = SP.screw_mesh(pl)
    nm = pl["name"]
    f = C.ART / "parts" / f"{nm}.npz"
    _npz(m, f)
    lbl = f"{pl['thread_label']}x{pl['length_mm']:g}"
    man["parts"].append(dict(
        name=nm, physical_part_id=nm, bom_group=pl["bom_group"], owning_link=pl["owning_link"], role="fastener_proxy",
        mesh=_rel(f), mesh_sha256=_sha(f), mesh_units="mm",
        bounds_mm=[np.round(m.bounds[0], 3).tolist(), np.round(m.bounds[1], 3).tolist()],
        volume_mm3=round(float(m.volume), 3), mass_kg=round(float(m.volume) * STEEL_G_MM3 / 1000.0, 7),
        material=f"{pl['head_standard']} {lbl} into {pl['hole_id'].split(':')[1]} ({pl['terminal_material']}); head dia "
                 f"{pl['head_dia_mm']} x {pl['head_height_mm']}, shank dia {pl['thread'].lstrip('M')}, {pl['point_mm']} mm point (envelope)",
        color=[195, 204, 214, 255], display_group="mechanism", display_groups=["mechanism"],
        overlay_id="actuators_and_hardware", parent_assembly="complete_fdm_ape_body_assembly", inspection_reference=False,
        mass_basis=f"mesh volume x {STEEL_G_MM3 * 1e3:g} g/cm3 ({CFG['HARDWARE_MATERIAL']})",
        screw_plan={k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v) for k, v in pl.items()
                    if k in ("hole_id", "thread_label", "head_standard", "length_mm", "stack_mm", "head_gap_mm", "engagement_mm",
                             "reference_engagement_mm", "hole_depth_mm", "tip_margin_mm", "shortfall_mm", "overrun_mm",
                             "stack_change_to_fit_mm")}))
    print(f"{nm}: {lbl} into {pl['hole_id']}: stack {pl['stack_mm']:.3f}, engagement {pl['engagement_mm']} of {pl['reference_engagement_mm']}, tip margin {pl['tip_margin_mm']}")
    return pl


def main() -> None:
    cmd, names = sys.argv[1], sys.argv[2:]
    path = DH.manifest_path()
    man = json.loads(path.read_text())
    if cmd == "connectors":
        for n in names:
            rebuild(n, man)
    elif cmd == "screws":
        screws(names or list(DH.connectors()), man, path)
    path.write_text(json.dumps(man, indent=1) + "\n")
    print("wrote", _rel(path))


if __name__ == "__main__":
    main()
