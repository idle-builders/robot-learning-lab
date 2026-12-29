# The space of possible apes

> **Parked, movements outdated (owner, 2026-12-29).** Every value on this page that depends on what an ape can do comes from nine movements the owner rejected, so nothing here decides a size, a motor or a price. The calculation itself is kept and takes any movements. We come back to it when proper movements exist.
>
> - **Outdated:** the nine animated ape movements (`ape_moves_body.py`), the five planned ones made after them (`robot_moves.py`, never used in the map), the table and findings in the next section, the "same speed in 98%" check, the published page.
> - **Still good:** the way of calculating, the list of motors and the 14 classes, the frame formula with the doubts named below.
> - **To go on:** see "How to continue" at the end (Idle task T-kkyj3q).

Intention (owner, 2026-12-29): a small, light ape that moves playfully like a real one, for hobby money. Nothing else is a requirement yet: not the size, not the movements, not the motors. This map shows what each decision costs and what it opens up, so that requirements can be fixed one by one. Interactive: https://claude.ai/artifact/6gfqNGsXck1xj27bv2wgHf (private). Replaces [motor-selection.md](motor-selection.md), which judged motors inside one assumed heavy body.

Rough calculation: no physics rollout, no controller, nothing measured.

## What the map showed with the outdated movements

Lightest weight / cheapest motors for some wishes, each at half speed or faster. The two values usually belong to different apes. Allowed: up to 1.5 times as packed as today's body, motors up to 60 mm wide at 50 cm.

| wish | 40 cm | 45 cm | 50 cm | 55 cm | 60 cm |
|---|---|---|---|---|---|
| walk on knuckles | 3.3 kg / $1,241 | 3.7 kg / $1,075 | 4.1 kg / $1,010 | 4.6 kg / $1,091 | 5.4 kg / $1,096 |
| + climb a pole | - | 4.4 kg / $1,410 | 5.3 kg / $1,501 | 6.2 kg / $1,559 | 7.2 kg / $1,636 |
| + swing along a branch | - | 4.5 kg / $1,572 | 6.0 kg / $1,734 | 7.2 kg / $1,766 | 8.9 kg / $1,959 |
| + stand up and reach | - | 4.7 kg / $1,689 | 6.6 kg / $1,889 | 7.5 kg / $1,960 | - |
| gallop alone | - | - | 5.6 kg / $1,463 | 7.9 kg / $2,005 | - |

- **How tightly an ape can be packed matters more than any motor.** Motors do not shrink with the ape. At today's packing no size climbs at half speed below 60 cm and 7.2 kg; at 1.5 times today's, 45 cm and 4.4 kg do. At 2 times, 40 cm and 4.0 kg do. Without a limit the smallest ape always wins, which is not real.
- **Smaller is better until the motors no longer fit.** Weight and price both rise with size for nearly every wish.
- **Real apes are far lighter.** A 40 kg male chimp shrunk to 50 cm would weigh 1.2 kg, today's body weighs 4.5 kg.

## How it is calculated

- **Loads.** For nine movements (sit and scratch, reach up, knuckle walk, upright walk, climb, swing along, chest beat, squat jump, gallop) at 30, 50, 70, 100 and 130% speed, inverse dynamics gives how much torque a kilogram in the trunk, in the limbs or at each pair of joints costs every joint, moment by moment. An ape's torques are the sum. No ape is assumed.
- **Size.** In proportion, movements at equal Froude number: torque per kilogram grows with length, joint speed falls with its square root.
- **Frame.** Covers grow with length squared, load-bearing parts with length x (load / today's load)^(2/3) (constant stress in bending; load is the stronger of motor torque and body weight), the battery with weight x speed, electronics hardly shrink (0.4 fixed, 0.6 with length). Fixed by today's body: 2.78 kg without the 20 joint motors, of it 0.47 kg load-bearing parts and 9 cells of 21700; 0.60 kg for electronics with neck motors is an estimate.
- **Motors.** 104 motors with a price, grouped by torque, speed, weight, price and width into the 14 classes below. An ape uses the middle values of a class.
- **Search.** 60,000 random wishes (size, joints, movements, speeds, classes on the shelf, what a kilogram is worth), then changing one to three motors, the size or the joints of the apes found: 985,000 tries, 657,639 different apes. Apes that another one of the same size and joints beats in everything are left out (price to 4%, weight to 3%). Going from 865,000 to 985,000 tries changed four of the values looked at, all by one movement or less than 1%.
- **Managed** as in motor-selection.md: about 99% of the frames of every joint within the motor's straight torque-speed line.

| class | torque, N m | speed, rad/s | weight, g | width, mm | price, $ | motors |
|---|---|---|---|---|---|---|
| Tiny cheap servo | 0.6 | 9 | 21 | 26 | 20 | 6 |
| Tiny brand servo | 0.9 | 8 | 23 | 26 | 90 | 6 |
| Small weak servo | 1.6 | 6 | 56 | 36 | 18 | 16 |
| Small cheap servo | 2.7 | 5 | 62 | 40 | 21 | 14 |
| Small brand servo | 2.0 | 6 | 64 | 35 | 120 | 10 |
| Medium servo | 4.4 | 7 | 86 | 40 | 77 | 11 |
| Strong light servo | 7.8 | 8 | 95 | 36 | 159 | 4 |
| Fast light servo | 2.3 | 13 | 99 | 40 | 112 | 4 |
| Small fast gear motor | 4.1 | 46 | 185 | 46 | 110 | 7 |
| Heavy slow servo | 8.0 | 5 | 205 | 47 | 129 | 8 |
| Very strong slow motor | 18.1 | 6 | 240 | 50 | 181 | 7 |
| Medium gear motor | 7.0 | 21 | 262 | 53 | 120 | 3 |
| Large fast gear motor, slim | 14.0 | 42 | 325 | 57 | 136 | 3 |
| Large fast gear motor, wide | 12.0 | 34 | 380 | 79 | 145 | 5 |

## How sure this is

- **The shortcut is good:** 120 random apes calculated in full gave the same speed in 98% of the cases and one step slower or faster in the rest. That tests the sum, not the real world.
- **The frame is the weakest number.** One switch on the page shows which apes still work with everything but the motors 30% heavier.
- **What fits is unknown.** The two limits at the start of the map (1.5 times as packed, 60 mm) are guesses.
- **The movements never turn or walk a curve,** and use hip yaw, hip roll and ankle roll for less than 22 degrees. Leaving those joints out looks easier than it is.
- **Not in it:** heat, voltages, control, falls. Price is the motors only. Figures are the makers'.

## Run it again

    M=/Users/tg/Development/robot-learning-lab; W=.cache/work/space; S=control/wbc/agility/ape_space.py   # W/motions.pkl from ape_moves_needs.py
    .venv-control/bin/python -B $S loads --model $M/artifacts/robot/model/ape0-chimp --work $W        # --moves NAME ... for some of them only
    .venv-control/bin/python -B $S apes --work $W        # about half an hour on a free laptop; --resume goes on
    .venv-control/bin/python -B $S check --model $M/artifacts/robot/model/ape0-chimp --work $W
    .venv-control/bin/python -B $S web --work $W --out $W/page; cp control/wbc/agility/ape-space.html $W/page/index.html

## How to continue once proper movements exist

**Start when** the owner has approved movements on the review page (Idle T-szfhjs). One approved movement is enough to build and try steps 1 to 3; the map itself (step 5) waits until the set is agreed.

**What to have in mind.** The owner wants a small, light robot that moves playfully, for hobby money; inspired by apes, not a copy of one. Size, weight, arm and leg length, motors, price and number of joints are all open. The map is for exploring: take one decision, see where it leads and what it costs. It does not name a winner.

1. **Agree on the set with the owner.** The owner's five reference movements: walk upright (the base), squat and rest the arms, knuckle walk, jump, chest beat. Climbing is out of scope for the robot. The 16 movements planned for the videos (`movements/plan.json`, branch `ape-gorilla-walk`) cover knuckle walk and chest beat, have only a gibbon walking upright and a leap instead of the jump, and nothing for squat and rest. Ask what fills the gaps; do not animate them by formula, both attempts at that were rejected.
2. **Write the missing piece: from an approved movement to the robot.** Input is `built/ID/motion.npz` and `entry.json` (format: `control/ape_movement/movements/README.md`, on the ape branches until merged). Nothing reads them yet. `ape_moves_body.Fit` puts a movement on the robot but takes the old skeleton, `ape_moves_needs.motion` balances it but calls the old `source()` and `touching()`. Replace only those two:
   - body points: `ape_body.load(species, scale).joints(qpos)` gives the same 18 names; `Fit.targets` also needs the trunk's directions, the middle of the hips and how the soles are turned, all in the body model;
   - contacts: read `contacts` of `entry.json` instead of guessing from height: hands `floor` or `grip`, toes `floor` or `pole`, seat `floor`. Lying on the back, a sloping floor and moving ropes have no counterpart in the calculation yet;
   - time: resample from `fps` to 120 per second; `rt` = square root of (robot's leg / animal's leg), with the animal's real `scale`;
   - the new bodies bend their backs and close their hands, the robot does neither: look at what gets lost.
   Balance each movement for every speed in `KS` (30, 50, 70, 100, 130%) and write `motions.pkl` (fields: top of `ape_space.py`). The old way in, `ape_moves_needs.py --clips painted.npz`, is for the old animations only; that file is gone.
3. **Look before calculating further.** Film every movement on the robot's body and show the owner. Print what `motion()` reports: `gap`, the share of frames the floor cannot explain, and how far the hips were moved. Run `ape_moves_check.py`, two cases worked out by hand; it must end with "all checks pass". A movement that is not balanced asks for wrong torques, so leave it out and say so.
4. **Add what the owner wants open and the map lacks:** arm and leg length, and walking with bent or straighter legs. Both change the loads, so `loads` has to run once per body shape: shapes come from the `CHIMP` lengths in `robot/model/chimp/build.py`; the walking style is simply a second movement. Two or three lengths each are enough for a rough map. A first hint that style matters: in the rejected walks bent legs asked the hip and knee for two to three times the torque.
5. **Calculate and publish.** Run the four steps above in a new folder, not in `.cache/work/space`. `check` must again give the same speed for nearly all designs (98% last time). Run `apes --resume` until the best values stop changing. Set `OUTDATED = False` in `ape_space.py`, name new movements in `KIND` of `ape-space.html` (an unnamed one still shows), try the page in the browser, then publish `index.html` and `data.json` to the same address.
6. **Write the results here,** replacing the outdated table and this section's finished steps, and delete `robot_moves.py` and the old animations' code once nothing uses them.

**Do not repeat:**

- Judging a motor inside one assumed body. The first study did (7.4 kg, $1,800) and made light motors look bad. Judge whole robots.
- Hiding a guess in a constant. My limit on motor width alone created a "best size" of 40 to 50 cm. Guesses are rows on the page that can be taken back: packing (1.5 times today) and widest motor (60 mm).
- Choosing movements alone. Agree on them with the owner first, then calculate.
- Talking about apes where the robot is meant: the page still says "ape" and draws a line for a shrunken chimp; change both.

**What is where:** `ape_space.py` the map (loads, search, check, page data), `ape-space.html` the page, `ape_moves_needs.py` torques, balance and the list of motors, `ape_moves_body.py` movement onto the robot, `ape_moves_check.py` the hand-worked cases, `ape_moves_table.py` tables of the superseded motor study (the map uses its names only), `robot_moves.py` the five rejected planned movements, all in `control/wbc/agility/`. Working data was in `.cache/` and may be gone; all of it can be made again, except that new movements have to exist first.
