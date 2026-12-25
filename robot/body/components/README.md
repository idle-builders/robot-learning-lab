# Body components

The body is built as versioned components on a skeleton, and assembled when it is viewed (owner 2026-12-19: a change to
one component rebuilds that component in seconds to a minute; the body is an on-the-fly assembly one layer up).
Background and measurements: [docs/research/build-and-landing.md](../../../docs/research/build-and-landing.md).

- **Skeleton** `robot/body/skeleton/<section>.json`: what a section's components need from the rest of the body (frames,
  servo transforms, hole positions, mount points, envelopes). A component reads its skeleton and its own code, never
  another section's outputs or the whole-body manifest.
- **Component** `<section>.<name>`: one part family (R built, L mirrored), built by `parts.py` in a child process into
  the part store `<main checkout>/.cache/work/parts/<component>/<version>/` (GLB per part in metres, STEP at final, npz for
  mesh-built parts, `version.json` with every file the build read). A version is immutable and its id is a hash of what it
  read; nothing changed means reused in about a second.
- **Levels**: `draft` skips 3D fillets and edge rounding (shape and interfaces, seconds); `final` is the builder unchanged.
  A draft build starts the final in the background; `latest` pins show the final once it lands.
- **Pins** `robot/body/pins.yaml`: component -> version or `latest`. Change them with `parts.py pin`.

```bash
.venv/bin/python -B robot/body/components/parts.py build arm             # a section, or one component: arm.forearm
.venv/bin/python -B robot/body/components/parts.py status
.venv/bin/python -B robot/body/components/parts.py pin arm.forearm latest
```

**The whole body** (2026-12-24): build every component, then put the body manifest together from them (`body_manifest.py`): the
layout `robot/body/skeleton/body-layout.json` (joints, bought parts with their geometry in `artifacts/robot/body/inputs/`, each
part's metadata), every component's newest final, and the screws and washers moved to the connectors' tubes. The sleeves and
screws of the shin covers and thigh shells, the wrist and the shoulder roll case are placed in the layout by hand; a component's
tube that changes under such a screw stops the assembly. The frozen geometry is not in Git: a worktree copies it from the main
checkout, which restores it from the private Drive archive (`.venv/bin/python -m infra.storage.blob_store restore
artifacts/robot/body/inputs`, 626 files, uploaded 2026-12-25). From scratch 3-5 min
for the 43 components with 5 jobs and about 20 s for the manifest; only what changed is rebuilt. It replaced the make.py chain,
removed the same day (owner): that ran the builders one after another, and a stale manifest of its had given wrong FEM margins
(T-8xkzgx). `skeleton/` files are sources now; the whole-body manifests their `extract` functions read are not made any more.

```bash
.venv/bin/python -B robot/body/components/parts.py build arm foot hand hip leg neck sensing torso --level final --jobs 5
.venv/bin/python -B robot/body/components/body_manifest.py
.venv/bin/python -B robot/body/checks/run.py --parts NAME --checks light
```

## Converting a section

One module per section, `robot/body/components/<section>.py` (see [arm.py](arm.py)); `parts.py` finds it. It keeps:

| Name | What |
|---|---|
| `COMPONENTS` | `{"<section>.<name>": stage}` |
| `SOURCES` | repository folders of its builders (for the uncommitted-edits flag) |
| `skeleton_of(component)` | the skeleton file the component reads; its `source_manifest` must never be read |
| `build(component, level)` | `{part name: [build123d solids] or trimesh}`, R and L, names as in the body manifest |
| `extract...()` | writes the skeleton entries once, with the builder's own functions on today's body |

Steps, each checked before the next:

1. **Find what the builder reads from the body.** The component version's `version.json` lists every file it read; the reads under `artifacts/` from other generators, and the
   manifest(s) it loads, are what the skeleton must replace. Find the few functions that turn them into numbers (servo
   transforms, hole positions, mount points, axes).
2. **Extract** those functions' results into the section skeleton (`extract`). Do not change the builders: the module
   replaces those functions with skeleton values at build time (`install`), and makes any read of the source manifest
   raise (`_NoManifest` in arm.py). Measurements against neighbours (clearances, enclosures) are checks, not geometry:
   leave them out of the component.
3. **Draft level**: stub the builder's 3D fillet and rounding calls so the shape builds in seconds; 2D fillets stay.
4. **Load per component only what it uses**, so an edit to one builder file does not mark the others out of date
   (arm.py loads arm_shell.py only for arm.shell and stage4_y.py only for forearm and wrist).
5. **Verify**, and write the numbers into the research doc:
   - draft and final build times per component (`parts.py build <section>`; final with `--level final`);
   - every part equals today's: volume and bounds against the body manifest's mesh (final within 0.1 %, bounds
     within 0.1 mm; draft bounds within about a fillet radius); final parts valid solids, mesh parts watertight;
   - `version.json` reads: nothing under `artifacts/` from another section's generators, no `robot/body/<other section>/`;
   - isolation: an edit to one builder file marks only its own components out of date (`parts.py status`);
   - the parts land in the right place: their bounds against the body manifest's.

CAD builds run locally under memguard (parts.py does this); keep at most two or three in parallel on the laptop.
