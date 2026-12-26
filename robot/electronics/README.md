# Electronics

The electronics are parts of the body: the boards, cells, IMU, ADC, cameras, microphone and fan sit in the body manifest
(overlay `electronics_and_battery`), each claimed by a body definition (`robot/**/<builder>.bom.yaml`). Their geometry comes
from the frozen composition `artifacts/cove50-electronics-integration/r1-20261026/assembly-parts.json`, a `pinned` input of
`robot/body/assembly/assemble_complete_fdm_body.bom.yaml` (its producer's inputs are gone; the pin says which).

Kept here as sources the definitions cite: `sensing/selection.json` (sensor suppliers), `power/battery.json` (cells),
`power/design.json`, `head.json`, `selection.json` (read by `robot/model/build`), and the one native electronics builder,
`sensing/fsr_pucks.py` with its definition. `power/cad/zbuffer_renderer.cpp` is the renderer the assembly's figures compile.

RS05 body draft (T-56bwsw, not selected): `power/rs05_layout.py` writes `power/rs05-layout.json` (maker figures with sources,
buses, 12 V rails, current budget, protection, compute links, parts list) and the block diagram `power/rs05-layout.svg`.
A 10S1P pack feeds the 10 RS05 on four fused limb branches and three 12 V regulators (right, left, head and neck) for the 14 bus servos and the head.
Its RS05 torso study (T-6857fs) saves four placement scenarios and screening measurements in `power/rs05-fit.json`.
`power/rs05_fit.py` generates the record and renders to `.cache/work/rs05-fit/`. The custom boards (BMS, distribution,
brake clamp with the supervisor) are sized from their components by `power/rs05_boards.py` into `power/rs05-boards.json`
(T-qkhhnx). `power/rs05_head_fit.py` fits the parts that move to the head into `power/rs05-head-fit.json`.
`robot/body/rs05/rs05_power_carriers.py` (in Git at `5e6acc4ea`) built the torso's printed power carriers from the fit, and
`power/rs05_fit.py built` reruns the fit on them into `power/rs05-carriers-fit.json`.
