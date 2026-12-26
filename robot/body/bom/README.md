# Robot BOM and assembly order: start here for hardware

Everything needed to build the selected APE0 body starts here: what to print and buy, from which scripts and files,
with which print setup, and in which order it goes together (owner 2026-11-20 / 2026-11-22, Idle T-4jjry4, T-ghvncz).

**The BOM tool knows no part.** What goes into the BOM is decided by the agents working on the body, in one annotated
definition file per builder, next to its script: `robot/**/<builder>.bom.yaml` (schema [schema.json](schema.json)). The
tool only finds those files, resolves them against the body manifest (`body.manifest`, declared once in
[robot/body/complete_body.bom.yaml](../complete_body.bom.yaml), read through `bom_config.body_manifest()`), adds what it can read from files, writes the BOM, and reports what is missing,
naming the definition file to fix. Nothing is filled in for you.

## Standard fastening hardware

The [36-item hardware set](../standard-hardware/hardware-set.json) is every small bought part of the body: 11 screws, 6 sleeve
tubes (2 / 3 / 4 mm; longer spans stand end to end, `hardware_set.split`), 3 nuts, 3 washers, 2 shims, 2 inserts, 6 dowel
pins (3 x 10 / 16 / 20, 2 x 8 / 10 / 14), 2 torsion springs and 1 bearing (owner 2026-12-26). A part outside it is a finding
(`hardware_outside_set`); adding one needs the owner. Five sizes of the power-board stacks are outside, on hold with electronics.

Where to buy each item, with article, pack and price, is [hardware-shops.json](../standard-hardware/hardware-shops.json); its shop
wins over a definition's `supplier`. Entries marked `not_found` are leads only and excluded from orders. `BOM.md` ends with the shopping list per shop. Prices are of the day named in the file.

ISO 7380-1 covers M3 to M16. For M2 and M2.5 the same label identifies the BOM and CAD head style. For purchasing,
use fully threaded hex-socket button heads with the vendor dimensions in [hardware.json](../checks/data/hardware.json).
The M2.5 × 25 length is catalogued as Aspen ME274-25045X25. [ISO 7380-1 scope](https://www.iso.org/standard/78699.html),
[Aspen M2.5 × 25 catalogue entry](https://www.aspenfasteners.com/m2-5-0-45-x-25mm-iso-7380-1-metric-button-head-hex-socket-cap-screws-class-10-9-steel-plain/).

## Regenerate

```bash
.venv/bin/python -B robot/body/bom/build.py            # seconds
python3 infra/tools/memguard.py --timeout-s 1800 -- .venv/bin/python -B robot/body/checks/run.py --checks assembly --label assembly
python3 infra/tools/memguard.py --timeout-s 900 -- .venv/bin/python -B robot/body/checks/run.py --checks bom --label bom
```

## Bring the body up to date

```bash
.venv/bin/python -B robot/body/components/parts.py build arm foot hand hip leg neck sensing torso --level final --jobs 5
.venv/bin/python -B robot/body/components/body_manifest.py
```

Only parts whose inputs changed are rebuilt ([components README](../components/README.md)).

## Outputs and pages

Outputs (derived, `.cache/work/bom/`): `BOM.md` (the builder's page, findings first), `ASSEMBLY.md` (build sequence per
subassembly, with the assembly check's measurement per step), `findings.json`, `bom.json`, `assembly.json`, `bom.csv`.

## The definition file

```yaml
# robot/body/leg/foot_screws.bom.yaml: comments are welcome; the owner of foot_screws.py maintains it
schema: cove50-body-definition/1
definition: foot-screws            # unique id
owner: leg screws session (T-rptay5)
# body: {manifest: ..., study: ...}  # declared once (robot/body/complete_body.bom.yaml): the body every tool uses by default
parts:                             # which manifest parts this builder owns, and what each is
- match: [R_foot_monocoque_combined, L_foot_monocoque_combined]    # names or globs
  kind: printed                    # printed | purchased | hardware | included | made | other
  line: print:foot-monocoque       # BOM line id; the same id in several files is one line (quantities add)
  make_buy: make
  quantity: 2                      # what you expect the manifest to hold (checked)
  # process: {printer: bambu-x2d, material: bambu-paht-cf, up: [0, 0, 1]}   # phase 2: print setup lives here
- match: "*_foot_monocoque_combined_steel_sleeves"
  kind: hardware
  line: steel-sleeve-sets
  make_buy: context
  contains:                        # bought items inside each matched CAD part (checked against the STEP's solids)
  - {line: "sleeve:4.5x3.2x5", quantity: 4, make_buy: buy, spec: {kind: sleeve, outer_dia_mm: 4.5, inner_dia_mm: 3.2, length_mm: 5.0},
     supplier: unknown, part_number: unknown}
- match: "*_foot_M3x8_*"
  kind: hardware
  line: "hw:M3-x-8-ISO-7380-1"
  make_buy: buy
  spec: {kind: screw, thread: M3, family: M, length_mm: 8, standard: ISO 7380-1}
  supplier: unknown                # from a repo source (say which in notes), else unknown; never guessed
  part_number: M3 x 8 ISO 7380-1
assembly:
  subassemblies:                   # declared once, in the file that owns the subassembly
  - name: right_leg
    after: [torso]                 # built in place on these
    plan: {links: [R_yaw_link, R_pitch_link, R_roll_link, R_shin, R_ankle_pitch, R_foot]}   # for the proposer
  steps:
  - id: right_leg:p050             # unique over all files
    subassembly: right_leg
    part: [R_foot_monocoque_combined, R_foot_monocoque_combined_steel_sleeves]   # a printed part with its pressed sleeves
    direction: [0, 0, 1]           # manifest-frame vector it travels going in (+X the R_ side, -Y the face, +Z up)
    after: [right_leg:s049]        # the step(s) before it, in any file
    status: designer               # designer (your order) | seeded (a draft)
  - id: right_leg:s051
    subassembly: right_leg
    screw: "R_foot_M3x8_*"
    with: ["R_foot_M3_nut_*"]      # nuts, washers, spacers, inserts that go in with it
    direction: screw axis
    after: [right_leg:p050]
defects:                           # what is known to be wrong with these parts and what fixing it takes
- {id: foot-fsr-backings, parts: "*_backing", kind: no_scripted_step, fix: script the backing, task: T-54avce}
```

## Configured values: joint ranges and builder values (single source)

Owner 2026-11-23: every configured value (a joint range, a clearance, a count, a material choice) is set in the
definitions, and the builders, the design checks and the 3D Builds pages read it from there. No second copy in a
script, or a JSON side file, and no silent default: an undeclared value is an error or a finding.
A definition holds robot information only (owner 2026-11-24): dimensions, joints and their frames, materials, hardware,
the motion the body must clear (the pose library), print orientations and part colours. A tool's own settings stay in
its code: mesh and voxel sampling, solver steps and tolerances, plot colours that colour no part, role filters, task ids,
legacy part-name lists and export provenance (as the checks keep their measurement parameters).

```yaml
joints:                            # the joints this builder owns: each joint is declared in exactly one definition
- match: [R_knee, L_knee]          # exact joint (or control) names of the body manifest; both sides may share one entry
  range_deg: [0.0, 95.0]           # [lower, upper], manifest sign convention, lower < upper
  doc: Knee flexion; the A-11 pose library reaches 95.
  decision: owner 2026-11-23       # optional: who / which decision set it
config:                            # this builder's other configured values, one key each
  SHELL_GAP_MM: {value: 1.5, unit: mm, doc: running gap between the shell and the moving link}
```

Reading them: [bom_config.py](bom_config.py), `joint_ranges()`, `joint_range(name)` (raises naming where to declare
it), `value(definition, NAME)`, `values(definition)`, `apply_joint_ranges(manifest)` (writes `joints[]` / `controls[]`
`range_deg`). In a component
build the reads are recorded as the values asked for (`values:joints`, `values:config:<definition>`), not as every
definition's bytes, so editing one definition reruns only the builders whose values changed. build.py exports them
(`bom.json` `joints`, `config`).

Where the joint ranges live today: legs `robot/body/leg/package_complete_leg_hip.bom.yaml`, arms
`robot/body/arm/build_arm_connectors.bom.yaml`, neck `robot/body/neck-head/build_neck_head_connectors.bom.yaml`, hand
opening `robot/body/assembly/assemble_complete_fdm_body.bom.yaml`. Findings: `joint_declared_twice`, `joint_range_empty`,
`joint_range_undeclared` (an undriven manifest joint or control nobody declares), `joint_not_in_manifest`,
`joint_range_differs` (the layout, `robot/body/skeleton/body-layout.json`, holds another range: change it there).

## What the checks report (each finding names the file to fix)

`bom` and `BOM.md`: manifest parts no definition claims; entries or globs that match nothing; parts claimed twice;
declared quantity against the manifest count; declared sleeve contents against the solids of each sleeve STEP; files that
resolve nowhere (or only in the bucket); hardware without a declared spec; printed parts without a print setup; lines whose
name, spec or supplier disagree between files; parts without an
assembly step; steps whose `part` / `screw` / `with` match nothing (stale) or whose `after` names no step; defects that
name no part. `assembly`: walks the declared order and measures each step (insertion path, driver path); ASSEMBLY.md shows
per step whether the measurement supports it.

## Keeping it current (every agent)

- Start hardware work from `BOM.md` / `ASSEMBLY.md`.
- When you add, rename or remove a part or screw, : edit your builder's `.bom.yaml` only (parts, spec,
  supplier, assembly steps), rerun `build.py` and the bom check, and work the findings that name your file down.
  Nothing under `robot/body/bom/` needs an edit for a design change.
- Drafting aids (they never edit a definition): `PYTHONPATH=robot/body .venv/bin/python -B robot/body/checks/assembly_seed.py
  propose [--names right_leg] [--search]` (under memguard, about 1 min / 4 GB) writes proposed steps per file into
  `.cache/work/bom/assembly-proposals/`; `robot/body/standard-hardware/propose_specs.py --only GLOB` proposes hardware specs from names
  and meshes.
- A new builder: a new `<script>.bom.yaml` next to it, and a component that runs it ([components README](../components/README.md)).
- Design findings (a part that cannot go in, a screw no driver reaches) go to an Idle task for the part's owner with the
  measurement.

## Files here (tools only)

| File | What |
|---|---|
| `schema.json` | the definition schema |
| `definitions.py` | finds, validates and resolves the definitions; derives the assembly order; findings |
| `build.py` | the BOM and build sequence from the definitions plus file facts |
| `files.py` | how a manifest file resolves (disk, regenerable, blob index, path moves, bucket records) |
| (moved) | standard hardware STEP / STL: `robot/body/standard-hardware/generate.py`; spec drafting aid `propose_specs.py` next to it |
| `bom_config.py` | read the declared joint ranges and configured values (`joints:`, `config:`) for builders and checks |
| `pages_3d.py`, `pages_3d.json` | update the owner's 3D Builds pages with a body change, before landing |
| `build_3d_page.py` | a section or the whole robot as a Claude 3D Builds page ([guide](../../../.agents/skills/ape-cad/references/claude-3d-builds.md)) |

## State

The dated summary is in [docs/research/design-checks.md](../../../docs/research/design-checks.md) (BOM against the CAD;
Assembly sequence).
