# Body

The robot body is the sum of the parts its definitions declare: one `<builder>.bom.yaml` next to each builder script
(schema [bom/schema.json](bom/schema.json)), with the parts it owns, its values and its assembly steps. The builders run as
components ([components/README.md](components/README.md)): each part family is built on its own into a shared store, and
`components/body_manifest.py` puts the body manifest (`body:` of [complete_body.bom.yaml](complete_body.bom.yaml)) together from them.

| Folder | Builders |
|---|---|
| `assembly/` | Held parts (fan bridge, compute hardware) |
| `motor-refit/` | Refit to the locked three-tier servos (ST3025, STS3250, ST3215-C047), hip-yaw and ankle-coupler screws |
| `leg/`, `arm/`, `neck-head/`, `torso/` | Section connectors and shells |
| `hip-shell/`, `design_kit/` | Hip shell work and the shared shell / connector kit |
| `components/`, `skeleton/` | How every part is built and the body put together; what each section takes from the rest |
| `fastening/`, `standard-hardware/` | Screw measurement and generated standard hardware |
| `checks/` | The shared design check (`run.py`) |
| `bom/` | **The BOM tooling, start here for hardware** ([bom/README.md](bom/README.md)): definitions, BOM, 3D pages |

CAD verification runs locally under `infra/tools/memguard.py`. The body is shown on 3D Builds pages
(`bom/build_3d_page.py`).
