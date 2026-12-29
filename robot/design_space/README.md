# Design space: which robot is possible

A map of thousands of whole robots, calculated roughly: size, weight, price, motors by class, movements and their speed. It is for exploring what a decision opens up and costs.

**Parked, movements outdated (owner, 2026-12-29).** The way of calculating is kept; every movement fed into it so far was rejected. Findings, doubts and how to continue: [docs/research/ape-space.md](../../docs/research/ape-space.md). Idle: T-zwyeyv, after T-szfhjs.

| file | what it does | state |
|---|---|---|
| `robot_map.py` | the map: loads per movement, search over robots, check of the shortcut, data of the page | kept, takes any movements |
| `page/index.html` | the page; `robot_map.py web` puts it beside its data | kept |
| `torques.py` | torque, speed and balance of a movement on the robot; the list of motors from `robot/actuators/` | kept |
| `hand_check.py` | two cases worked out by hand against `torques.py` | kept |
| `onto_robot.py` | puts a movement on the robot's body | helpers kept, its nine ape animations outdated |
| `planned_moves.py` | five movements planned for the robot by formula | outdated, never used in the map |
| `motor_tables.py` | tables of the [superseded motor study](../../docs/research/motor-selection.md); the map uses its names | outdated otherwise |

It also reads `control/ape_movement/` (the old animations) and `control/wbc/agility/ape_motor_fit.py` (motor data).

## Data

Nothing calculated is in Git. It lies in the main folder under `artifacts/design-space/`:

| folder | what |
|---|---|
| `map/` | input `motions.pkl` and everything `robot_map.py` writes; empty until proper movements exist |
| `rejected-movements/` | the old movements, the map calculated with them, the published page, the film of the five planned ones |
| `motor-study/` | results behind the superseded motor study |

A worktree has its own `artifacts/`: pass `--work` and `--model` with the main folder's paths there.
