# Electronics

The electronics are parts of the body: the boards, cells, IMU, ADC, cameras, microphone and fan sit in the body manifest
(overlay `electronics_and_battery`), each claimed by a body definition (`robot/**/<builder>.bom.yaml`). Their geometry comes
from the frozen composition `artifacts/cove50-electronics-integration/r1-20261026/assembly-parts.json`, a `pinned` input of
`robot/body/assembly/assemble_complete_fdm_body.bom.yaml` (its producer's inputs are gone; the pin says which).

Kept here as sources the definitions cite: `sensing/selection.json` (sensor suppliers), `power/battery.json` (cells),
`power/design.json`, `head.json`, `selection.json` (read by `robot/model/build`), and the one native electronics builder,
`sensing/fsr_pucks.py` with its definition. `power/cad/zbuffer_renderer.cpp` is the renderer the assembly's figures compile.

RS05 body (leg set `rs05`; T-56bwsw, T-areh8f; a design, nothing bought): `power/rs05_layout.py` writes `power/rs05-layout.json` (maker figures with
sources, buses, 12 V rails, current budget, protection, compute links, parts list) and the block diagram `power/rs05-layout.svg`;
`power/rs05_boards.py` sizes the custom boards from their components into `power/rs05-boards.json`. Where the boards and the tenth cell sit, and
the printed carriers that hold them, are body parts: `robot/body/rs05-torso/`. `power/rs05_fit.py` measures them on the built body into
`power/rs05-fit.json`.
