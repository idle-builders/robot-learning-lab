# Motors for the ape movements

Which motor on the market can move the 50 cm robot through the 19 ape movements we animated, for each of four joint groups, at every speed from 10 to 130% (2026-12-29). Interactive version: https://claude.ai/artifact/6gfqNGsXck1xj27bv2wgHf (private). Calculation only: no physics rollout, no controller, nothing measured on a motor.

The owner specified source animations on 2026-12-28 (see the scope recorded in movement-set.md at 870968c84). These results do not test the 27 video-derived tracks or their frame rates.

## The answer

The joints fall into four groups by what they do, not into legs and arms. One motor per group, the cheapest that manages all 19 movements at half speed:

| group | joints | motor | price | movements at 50% | at 100% |
|---|---|---|---|---|---|
| Loaded benders | hip pitch, knee, shoulder pitch | RS00 | $125 | 19 | 11 |
| Light benders | ankle pitch, elbow | EduLite 05 | $80 | 19 | 9 |
| Loaded turners | shoulder roll, shoulder yaw, hip yaw | Makiina 38:1 | $90 | 19 | 17 |
| Light turners | hip roll, ankle roll | HX8-U45H-M | $49 | 19 | 12 |

1. **Together: 20 motors, $1,807, 7.4 kg, all 19 movements at half speed.** Today's set ($1,204) manages 4. The HTD-45H ($13) would also do for the light turners, but its maker's figures contradict each other.
2. **Under $100 is enough for three of the four groups.** Only the loaded benders need more: the best there under $100 are Makiina with 14 and EduLite 05 with 13 of 19.
3. **Servos fit the light turners.** STS3250 manages 19 there, ST3215 15. On the benders no ST3xxx servo gets past 6 of 19 at half speed.
4. **Full speed stays hard.** The loaded benders decide it: no motor on the list manages more than 14 of 19 there. In the whole body the best set checked (GIM4315-8 at the benders, Makiina at the turners, $2,258) manages 10, or 17 without the moments in which the body would tip.

**What I would do:** test one EduLite 05 and one Makiina on a bench before anything else, because the result rests on their makers' figures. If heat turns out to be the limit, take RS00 for the light benders too and Makiina for the light turners ($2,150).

## Which joints belong together

Two joints belong in one group when the same motors manage both. Checked over all 125 motors and 19 movements at half speed: of the cases in which one of two joints fails, how often do both fail?

- **Any two benders** (hip pitch, knee, shoulder pitch, ankle pitch, elbow): 62-89%.
- **A bender and a turner:** 15-34%.
- **Turners:** shoulder roll and yaw 70%; hip yaw, hip roll and ankle roll 52-57%; a shoulder turner and a leg turner only 9-22%.

|  | hip pitch | knee | shoulder pitch | ankle pitch | elbow | hip yaw | hip roll | ankle roll | shoulder roll | shoulder yaw |
|---|---|---|---|---|---|---|---|---|---|---|
| hip pitch | 1.00 | 0.84 | 0.76 | 0.75 | 0.70 | 0.28 | 0.23 | 0.19 | 0.24 | 0.24 |
| knee | 0.84 | 1.00 | 0.72 | 0.78 | 0.67 | 0.30 | 0.25 | 0.21 | 0.27 | 0.28 |
| shoulder pitch | 0.76 | 0.72 | 1.00 | 0.66 | 0.89 | 0.24 | 0.19 | 0.16 | 0.34 | 0.32 |
| ankle pitch | 0.75 | 0.78 | 0.66 | 1.00 | 0.62 | 0.34 | 0.28 | 0.24 | 0.28 | 0.26 |
| elbow | 0.70 | 0.67 | 0.89 | 0.62 | 1.00 | 0.22 | 0.18 | 0.15 | 0.31 | 0.31 |
| hip yaw | 0.28 | 0.30 | 0.24 | 0.34 | 0.22 | 1.00 | 0.55 | 0.57 | 0.19 | 0.22 |
| hip roll | 0.23 | 0.25 | 0.19 | 0.28 | 0.18 | 0.55 | 1.00 | 0.52 | 0.11 | 0.13 |
| ankle roll | 0.19 | 0.21 | 0.16 | 0.24 | 0.15 | 0.57 | 0.52 | 1.00 | 0.09 | 0.10 |
| shoulder roll | 0.24 | 0.27 | 0.34 | 0.28 | 0.31 | 0.19 | 0.11 | 0.09 | 1.00 | 0.70 |
| shoulder yaw | 0.24 | 0.28 | 0.32 | 0.26 | 0.31 | 0.22 | 0.13 | 0.10 | 0.70 | 1.00 |

The first cut is therefore bending against turning. Benders swing the limb along the direction of travel while it carries weight: strong and fast at once. Turners tilt or twist the limb: slow, and some of them loaded. The second cut is how much load:

| group | hardest at half speed, 4.5 kg body | what the motor must be |
|---|---|---|
| Loaded benders | 7.4 N m, 25 rad/s, 38 W | big, low gear ratio |
| Light benders | 3.5 N m, 25 rad/s, 18 W | smaller, low gear ratio |
| Loaded turners | 6.2 N m, 6 rad/s, 5 W | high gear ratio |
| Light turners | 2.2 N m, 4 rad/s, 3 W | servo |

Torque, speed and power are each the highest of the group; they do not occur in the same moment. EduLite 05 and Makiina have the same power, 68 and 67 W, and differ in the gear: one is fast, the other nearly four times as strong. That is the difference between bender and turner.

**Hip yaw is a judgement.** By which motors fail it resembles hip roll and ankle roll. It is with the shoulder turners because of the carry walk, where HX8-U45H-M and STS3250 are too weak for it once the body has its real weight.

## Fastest speed per movement and joint group

The number is the fastest speed at which every joint of the group has the torque it needs; "no" means at no speed from 10 to 130%. Motors shown: the cheapest ones step by step for each group at half and at full speed, and those used on the robot or in the sets. All 125 are on the interactive page ("show all motors").

| movement | joint group | HTS-16L $14 | LX-824 $14 | HL3625 $15 | HTS-21H $16 | SC15 $18 | HX-30HM $20 | HTD-30H $20 | ST3215 $21 | ST3215-HS $21 | CF12-6 $22 | HTD-85H $46 | HTS-30HS $46 | HX8-U45H-M $49 | HL3950 $63 | STS3250 $64 | HL3960 $77 | ST3025 $80 | EduLite 05 $80 | Makiina 38:1 $90 | GIM6010-8 $105 | RS00 $125 | RS01 $130 | GIM4315-8 $136 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **knuckle walk** | loaded benders | no | no | no | no | no | no | no | no | no | no | 10% | no | no | no | no | 10% | no | 80% | 60% | 110% | 110% | 120% | 130% |
|  | light benders | no | no | 10% | 10% | no | 10% | 20% | 10% | no | no | 10% | 30% | 30% | 20% | 10% | 10% | 20% | 80% | 40% | 90% | 80% | 90% | 130% |
|  | loaded turners | 60% | 60% | 60% | 60% | 60% | 80% | 70% | 60% | 60% | 60% | 120% | 70% | 100% | 120% | 100% | 130% | 90% | 130% | 130% | 130% | 130% | 130% | 130% |
|  | light turners | no | no | 70% | no | no | 90% | 70% | 90% | no | no | 110% | 90% | 100% | 110% | 100% | 130% | 90% | 130% | 130% | 130% | 130% | 130% | 130% |
| **arm hang** | loaded benders | no | no | no | no | no | no | no | no | no | no | 10% | no | 20% | 20% | 20% | 10% | 20% | 100% | 40% | 110% | 110% | 110% | 110% |
|  | light benders | no | no | no | no | no | 10% | 10% | no | no | no | 10% | 10% | 30% | 20% | 10% | 10% | 10% | 100% | 40% | 100% | 100% | 130% | 130% |
|  | loaded turners | no | no | no | no | no | no | no | no | no | no | no | no | no | no | no | no | no | no | 100% | 60% | 90% | 90% | 90% |
|  | light turners | 100% | 100% | 110% | 110% | 130% | 110% | 130% | 100% | 130% | 130% | 100% | 130% | 130% | 130% | 110% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% |
| **carry walk** | loaded benders | no | no | no | no | no | no | no | no | no | no | no | no | no | no | no | no | no | no | 10% | 90% | 90% | 110% | 130% |
|  | light benders | no | no | no | no | no | 10% | no | no | no | no | 10% | no | 30% | 20% | 20% | 10% | 20% | 130% | 40% | 130% | 110% | 120% | 130% |
|  | loaded turners | no | no | no | no | no | no | no | no | no | no | 10% | no | 20% | 130% | 10% | 130% | 10% | 130% | 130% | 130% | 130% | 130% | 130% |
|  | light turners | no | no | no | no | no | no | no | no | no | no | 100% | no | 130% | 130% | 130% | 130% | 10% | 130% | 130% | 130% | 130% | 130% | 130% |
| **chest beat** | loaded benders | no | no | no | no | no | no | no | no | no | no | 10% | no | no | no | no | no | no | no | 40% | 60% | 60% | 70% | 60% |
|  | light benders | no | no | 10% | no | no | 10% | 20% | 10% | no | no | 10% | 20% | 20% | 10% | 10% | 10% | 20% | 70% | 30% | 100% | 60% | 60% | 130% |
|  | loaded turners | 30% | 30% | 40% | 40% | 30% | 40% | 60% | 30% | 60% | 30% | 30% | 70% | 80% | 90% | 40% | 80% | 70% | 100% | 130% | 130% | 130% | 130% | 130% |
|  | light turners | 30% | 30% | 60% | 60% | 30% | 80% | 60% | 70% | 40% | 30% | 90% | 70% | 90% | 100% | 90% | 100% | 90% | 110% | 130% | 130% | 130% | 130% | 130% |
| **climb** | loaded benders | no | no | no | no | no | no | no | no | no | no | 20% | no | no | no | no | 20% | no | 50% | 50% | 130% | 120% | 130% | 130% |
|  | light benders | no | no | no | no | no | no | no | no | no | no | 20% | no | no | 40% | no | 50% | no | 90% | 90% | 130% | 130% | 130% | 130% |
|  | loaded turners | no | no | no | no | no | no | no | no | no | no | 40% | no | no | 10% | 10% | 50% | no | 60% | 130% | 130% | 130% | 130% | 130% |
|  | light turners | 60% | 60% | 70% | 70% | 60% | 80% | 130% | 70% | 70% | 60% | 60% | 130% | 130% | 130% | 90% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% |
| **climb down** | loaded benders | no | no | no | no | no | no | no | no | no | no | 10% | no | no | no | no | 30% | no | 60% | 60% | 110% | 130% | 130% | 130% |
|  | light benders | no | no | no | no | no | no | no | no | no | no | 20% | no | no | no | no | 40% | no | 70% | 100% | 110% | 130% | 130% | 130% |
|  | loaded turners | no | no | no | no | no | no | no | no | no | no | 20% | no | no | 40% | 20% | 40% | no | 60% | 80% | 90% | 100% | 110% | 120% |
|  | light turners | 60% | 50% | 70% | 80% | 40% | 80% | 130% | 60% | 80% | 60% | 50% | 130% | 130% | 130% | 90% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% |
| **drink** | loaded benders | 70% | 70% | 90% | 90% | 90% | 90% | 130% | 70% | 120% | 130% | 90% | 130% | 130% | 130% | 120% | 110% | 130% | 130% | 130% | 130% | 130% | 130% | 130% |
|  | light benders | 30% | 30% | 50% | 50% | 20% | 60% | 80% | 40% | 70% | 40% | 70% | 100% | 110% | 100% | 90% | 80% | 100% | 130% | 130% | 130% | 130% | 130% | 130% |
|  | loaded turners | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% |
|  | light turners | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% |
| **forage** | loaded benders | 70% | 60% | 80% | 90% | 50% | 90% | 130% | 60% | 110% | 60% | 60% | 130% | 130% | 130% | 100% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% |
|  | light benders | no | 30% | 60% | 70% | no | 60% | 90% | 50% | 70% | no | 50% | 110% | 100% | 90% | 80% | 70% | 100% | 130% | 130% | 130% | 130% | 130% | 130% |
|  | loaded turners | 90% | 80% | 90% | 100% | 130% | 100% | 130% | 80% | 130% | 130% | 80% | 130% | 130% | 130% | 120% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% |
|  | light turners | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% |
| **gallop** | loaded benders | no | no | no | no | no | no | no | no | no | no | no | no | no | no | no | no | no | no | no | 40% | 80% | 100% | 110% |
|  | light benders | no | no | no | no | no | no | no | no | no | no | no | no | no | no | no | no | no | 60% | 10% | 80% | 50% | 80% | 100% |
|  | loaded turners | no | no | no | no | no | no | no | no | no | no | no | no | no | no | no | no | no | no | 130% | 110% | 130% | 130% | 130% |
|  | light turners | no | no | no | no | no | no | no | no | no | no | no | no | 130% | 130% | 90% | 130% | 40% | 130% | 130% | 130% | 130% | 130% | 130% |
| **look around** | loaded benders | no | no | no | no | no | no | no | no | no | no | 10% | no | no | no | no | no | no | no | 80% | 60% | 60% | 70% | 70% |
|  | light benders | no | no | 10% | no | no | 20% | 20% | 10% | no | no | 10% | 40% | 40% | 40% | 20% | 20% | 30% | 70% | 70% | 100% | 100% | 100% | 130% |
|  | loaded turners | 60% | 60% | 70% | 60% | 60% | 70% | 70% | 70% | 60% | 60% | 90% | 70% | 80% | 90% | 110% | 120% | 70% | 120% | 130% | 130% | 130% | 130% | 130% |
|  | light turners | 30% | 40% | 60% | 60% | 20% | 70% | 60% | 70% | 40% | 20% | 120% | 70% | 80% | 120% | 120% | 120% | 80% | 120% | 130% | 130% | 130% | 130% | 130% |
| **reach up** | loaded benders | no | no | no | no | no | no | no | no | no | no | 10% | no | no | no | no | no | no | no | 50% | 50% | 60% | 70% | 60% |
|  | light benders | no | no | 10% | no | no | 10% | 20% | 10% | no | no | 10% | 30% | 30% | 20% | 10% | 10% | 30% | 80% | 40% | 100% | 90% | 90% | 130% |
|  | loaded turners | 40% | 40% | 60% | 50% | 40% | 60% | 60% | 60% | 50% | 40% | 80% | 60% | 80% | 90% | 90% | 110% | 60% | 90% | 130% | 130% | 130% | 130% | 130% |
|  | light turners | 40% | 40% | 60% | 50% | 40% | 60% | 60% | 60% | 50% | 30% | 100% | 60% | 90% | 100% | 100% | 120% | 90% | 130% | 130% | 130% | 130% | 130% | 130% |
| **sit beg** | loaded benders | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% |
|  | light benders | 110% | 100% | 110% | 130% | 130% | 120% | 130% | 90% | 130% | 130% | 100% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% |
|  | loaded turners | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% |
|  | light turners | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% |
| **sit down** | loaded benders | no | no | no | no | no | no | no | no | no | no | 20% | no | no | 30% | no | 30% | no | 60% | 70% | 120% | 120% | 120% | 130% |
|  | light benders | no | no | 20% | 20% | no | 20% | 30% | 10% | 30% | no | 10% | 30% | 30% | 30% | 30% | 30% | 30% | 120% | 50% | 120% | 120% | 120% | 130% |
|  | loaded turners | 90% | 90% | 130% | 120% | 90% | 130% | 130% | 120% | 100% | 90% | 120% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% |
|  | light turners | 80% | 100% | 110% | 100% | 80% | 130% | 130% | 110% | 110% | 80% | 120% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% |
| **sit eat** | loaded benders | 30% | 20% | 30% | 30% | 50% | 40% | 60% | 30% | 60% | 80% | 30% | 80% | 70% | 60% | 40% | 50% | 60% | 120% | 110% | 130% | 130% | 130% | 130% |
|  | light benders | 30% | 30% | 30% | 30% | 30% | 30% | 40% | 20% | 50% | 60% | 20% | 50% | 50% | 40% | 40% | 30% | 50% | 130% | 70% | 130% | 130% | 130% | 130% |
|  | loaded turners | 60% | 50% | 60% | 70% | 90% | 70% | 110% | 50% | 100% | 120% | 50% | 130% | 120% | 110% | 80% | 90% | 110% | 130% | 130% | 130% | 130% | 130% | 130% |
|  | light turners | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% |
| **sit scratch** | loaded benders | 50% | 40% | 50% | 60% | 70% | 60% | 90% | 50% | 80% | 70% | 40% | 100% | 100% | 80% | 70% | 70% | 100% | 130% | 130% | 130% | 130% | 130% | 130% |
|  | light benders | 50% | 40% | 50% | 50% | 60% | 50% | 70% | 40% | 90% | 100% | 40% | 90% | 80% | 60% | 60% | 50% | 70% | 130% | 110% | 130% | 130% | 130% | 130% |
|  | loaded turners | 60% | 50% | 60% | 70% | 90% | 70% | 130% | 60% | 90% | 120% | 50% | 130% | 130% | 130% | 80% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% |
|  | light turners | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% |
| **squat jump** | loaded benders | no | no | no | no | no | no | 10% | no | no | no | 10% | 10% | 20% | 10% | 10% | 10% | 10% | 60% | 20% | 60% | 60% | 60% | 60% |
|  | light benders | no | 10% | 10% | 10% | no | 10% | 20% | 10% | 10% | no | 10% | 20% | 20% | 20% | 10% | 10% | 20% | 70% | 30% | 80% | 70% | 80% | 110% |
|  | loaded turners | 40% | 30% | 40% | 60% | 50% | 60% | 60% | 40% | 60% | 50% | 30% | 60% | 80% | 80% | 60% | 80% | 80% | 110% | 130% | 130% | 130% | 130% | 130% |
|  | light turners | 30% | 30% | 40% | 40% | 40% | 50% | 60% | 40% | 40% | 40% | 30% | 60% | 60% | 60% | 60% | 80% | 60% | 130% | 130% | 130% | 130% | 130% | 130% |
| **swagger** | loaded benders | no | no | no | no | no | no | no | no | no | no | 10% | no | no | no | no | no | no | no | 60% | 40% | 70% | 70% | 70% |
|  | light benders | no | no | 10% | no | no | 10% | 20% | 10% | no | no | 10% | 30% | 30% | 20% | 20% | 20% | 20% | 80% | 30% | 130% | 120% | 120% | 130% |
|  | loaded turners | 30% | 30% | 60% | 60% | 30% | 70% | 60% | 50% | 40% | 30% | 50% | 60% | 80% | 80% | 80% | 90% | 70% | 110% | 130% | 130% | 130% | 130% | 130% |
|  | light turners | 40% | 40% | 70% | 50% | 30% | 70% | 70% | 70% | 40% | 30% | 130% | 70% | 80% | 110% | 110% | 120% | 80% | 120% | 130% | 130% | 130% | 130% | 130% |
| **swing along** | loaded benders | no | no | no | no | no | no | no | no | no | no | no | no | 10% | 10% | 10% | no | 10% | 90% | 60% | 110% | 90% | 110% | 120% |
|  | light benders | no | no | no | no | no | 10% | 10% | no | no | no | 10% | 10% | 10% | 10% | 10% | 10% | 10% | 90% | 20% | 90% | 90% | 90% | 120% |
|  | loaded turners | no | no | no | no | no | no | no | no | no | no | 20% | no | no | no | no | no | no | no | 90% | 40% | 90% | 100% | 90% |
|  | light turners | 110% | 90% | 110% | 110% | 130% | 110% | 130% | 110% | 130% | 130% | 90% | 130% | 130% | 130% | 110% | 130% | 130% | 130% | 130% | 130% | 130% | 130% | 130% |
| **upright walk** | loaded benders | no | no | no | no | no | no | no | no | no | no | no | no | no | no | no | no | no | 50% | 50% | 90% | 110% | 110% | 110% |
|  | light benders | no | no | no | no | no | 10% | 10% | no | no | no | 10% | 20% | 50% | 50% | 10% | 10% | 50% | 110% | 60% | 120% | 120% | 120% | 130% |
|  | loaded turners | no | no | 50% | no | no | 50% | 50% | 10% | no | no | 20% | 70% | 90% | 110% | 70% | 90% | 80% | 130% | 130% | 130% | 130% | 130% | 130% |
|  | light turners | no | no | no | no | no | no | no | no | no | no | 10% | no | 70% | 70% | 50% | 80% | no | 130% | 130% | 130% | 130% | 130% | 130% |

## Why it comes out this way

**A joint needs power, and power is what servos lack.** Power is torque times speed. A motor gives the most at half its top speed: a quarter of standstill torque times top speed.

| motor | price | standstill torque | top speed | most power | W per $ |
|---|---|---|---|---|---|
| ST3215 | $21 | 2.7 N m | 4 rad/s | 3 W | 0.14 |
| ST3215-HS | $21 | 1.8 N m | 10 rad/s | 5 W | 0.23 |
| STS3250 | $64 | 4.5 N m | 7 rad/s | 8 W | 0.13 |
| ST3025 | $80 | 3.6 N m | 8 rad/s | 7 W | 0.09 |
| HX8-U45H-M | $49 | 4.1 N m | 9 rad/s | 9 W | 0.18 |
| OCS-851BLA | $155 | 8.3 N m | 10 rad/s | 20 W | 0.13 |
| DM-J3507 | $89 | 3.0 N m | 48 rad/s | 36 W | 0.41 |
| EduLite 05 | $80 | 6.0 N m | 45 rad/s | 68 W | 0.84 |
| Makiina 38:1 | $90 | 22.0 N m | 12 rad/s | 67 W | 0.75 |
| RS00 | $125 | 14.0 N m | 33 rad/s | 116 W | 0.92 |

The ST3xxx servos hold as much torque per gram as most gear motors, the STS3250 more than RS00 per gram, so on paper they look strong enough. They buy that torque with a gear ratio around 345:1, and the ratio takes the speed away. The gear can trade speed for torque, it cannot add power.
Per dollar the EduLite 05 delivers roughly four to nine times what the ST3xxx servos do.

**Slower helps against speed, not against weight.** Halving the speed halves the joint speed and quarters the forces from acceleration, but gravity stays. What the hardest joints ask for (N m / rad/s, 99 of 100 frames stay below each):

| joint, movement | at 10% | at 50% | at 100% |
|---|---|---|---|
| hip pitch, knuckle walk | 3.2 / 1 | 2.7 / 7 | 5.8 / 12 |
| hip pitch, reaching up | 4.0 / 1 | 6.5 / 5 | 13.6 / 10 |
| knee, carry walk | 2.2 / 3 | 2.7 / 15 | 2.8 / 22 |
| shoulder pitch, climbing | 3.6 / 2 | 3.6 / 11 | 4.5 / 22 |
| shoulder roll, hanging by the arms | 6.3 / 1 | 5.9 / 3 | 9.3 / 5 |
| elbow, knuckle walk | 1.3 / 3 | 1.5 / 11 | 1.4 / 18 |
| elbow, climbing down | 3.5 / 1 | 3.3 / 3 | 3.8 / 7 |

So there are two ways to fail. *Too slow* is cured by slowing down: Makiina at the light benders goes from 5 movements at 100% to 10 at 50% and 19 at 10%. *Too weak* is not: at the loaded turners AK40-10, GIM4305-10 and DM-J3507 stay at 13 or 14 of 19 however slow, because hanging, swinging, climbing and the gallop load the shoulder with body weight.

**Weight comes back.** EduLite 05 manages the loaded benders in 13 of 19 in a body with the $1,807 set, but on every joint of today's lighter body it looked better (17 on the legs). Light servos at the light turners help twice: they are cheap and they unload the hips.

**Where the ground cannot hold the body.** Some animations ask for moments no floor could support: at 100% the standing movements, the swing and the gallop would tip or slip in 20-60% of their frames. Those frames are kept in every number here, because leaving them out would hide the hardest moments.
Without them the loaded benders at 100% go from 14 to 19 with GIM4315-8 and from 11 to 15 with RS00. That is an estimate of how sensitive the result is, not a limit of what a controller could achieve. The page has a switch for it.

## Movements managed per joint group

Number of movements, of 19, managed at exactly that speed.

**Loaded benders**

| motor | weight | price | torque | speed | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% | 110% | 120% | 130% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HTS-16L | 60 g | $14 | 1.6 N m | 7 rad/s | 5 | 5 | 5 | 4 | 4 | 3 | 3 | 1 | 1 | 1 | 1 | 1 | 1 |
| LX-824 | 57 g | $14 | 1.7 N m | 5 rad/s | 5 | 5 | 4 | 4 | 3 | 3 | 2 | 1 | 1 | 1 | 1 | 1 | 1 |
| HL3625 | 55 g | $15 | 2.5 N m | 5 rad/s | 5 | 5 | 5 | 4 | 4 | 3 | 3 | 3 | 2 | 1 | 1 | 1 | 1 |
| HTS-21H | 60 g | $16 | 2.1 N m | 7 rad/s | 5 | 5 | 5 | 4 | 4 | 4 | 3 | 3 | 3 | 1 | 1 | 1 | 1 |
| SC15 | 70 g | $18 | 1.5 N m | 7 rad/s | 5 | 5 | 5 | 5 | 5 | 3 | 3 | 2 | 2 | 1 | 1 | 1 | 1 |
| HX-30HM | 52 g | $20 | 2.9 N m | 6 rad/s | 5 | 5 | 5 | 5 | 4 | 4 | 3 | 3 | 3 | 1 | 1 | 1 | 1 |
| HTD-30H | 63 g | $20 | 2.6 N m | 8 rad/s | 6 | 5 | 5 | 5 | 5 | 5 | 4 | 4 | 4 | 3 | 3 | 3 | 3 |
| ST3215 | 55 g | $21 | 2.7 N m | 4 rad/s | 5 | 5 | 5 | 4 | 4 | 3 | 2 | 1 | 1 | 1 | 1 | 1 | 1 |
| ST3215-HS | 55 g | $21 | 1.8 N m | 10 rad/s | 5 | 5 | 5 | 5 | 5 | 5 | 4 | 4 | 3 | 3 | 3 | 2 | 1 |
| CF12-6 | 21 g | $22 | 1.5 N m | 12 rad/s | 5 | 5 | 5 | 5 | 5 | 5 | 4 | 3 | 2 | 2 | 2 | 2 | 2 |
| HTD-85H | 153 g | $46 | 8.3 N m | 5 rad/s | 15 | 7 | 5 | 4 | 3 | 3 | 2 | 2 | 2 | 1 | 1 | 1 | 1 |
| HTS-30HS | 64 g | $46 | 2.7 N m | 10 rad/s | 6 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 4 | 4 | 3 | 3 | 3 |
| HX8-U45H-M | 78 g | $49 | 4.1 N m | 9 rad/s | 8 | 7 | 5 | 5 | 5 | 5 | 5 | 4 | 4 | 4 | 3 | 3 | 3 |
| HL3950 | 74 g | $63 | 4.5 N m | 7 rad/s | 8 | 7 | 6 | 5 | 5 | 5 | 4 | 4 | 3 | 3 | 3 | 3 | 3 |
| STS3250 | 74 g | $64 | 4.5 N m | 7 rad/s | 8 | 6 | 5 | 5 | 4 | 4 | 4 | 3 | 3 | 3 | 2 | 2 | 1 |
| HL3960 | 103 g | $77 | 6.1 N m | 6 rad/s | 11 | 8 | 7 | 5 | 5 | 4 | 4 | 3 | 3 | 3 | 3 | 2 | 2 |
| ST3025 | 124 g | $80 | 3.6 N m | 8 rad/s | 8 | 6 | 5 | 5 | 5 | 5 | 4 | 4 | 4 | 4 | 3 | 3 | 3 |
| EduLite 05 | 242 g | $80 | 6.0 N m | 45 rad/s | 13 | 13 | 13 | 12 | 13 | 11 | 8 | 8 | 7 | 6 | 5 | 5 | 4 |
| Makiina 38:1 | 240 g | $90 | 22.0 N m | 12 rad/s | 18 | 16 | 15 | 14 | 14 | 11 | 7 | 6 | 5 | 5 | 5 | 4 | 4 |
| GIM6010-8 | 388 g | $105 | 11.0 N m | 44 rad/s | 19 | 19 | 18 | 18 | 16 | 14 | 12 | 13 | 13 | 11 | 11 | 7 | 6 |
| RS00 | 310 g | $125 | 14.0 N m | 33 rad/s | 19 | 19 | 18 | 18 | 19 | 18 | 15 | 14 | 13 | 11 | 10 | 8 | 6 |
| RS01 | 380 g | $130 | 17.0 N m | 33 rad/s | 19 | 19 | 18 | 18 | 19 | 18 | 18 | 14 | 14 | 14 | 13 | 9 | 7 |
| GIM4315-8 | 372 g | $136 | 14.2 N m | 42 rad/s | 19 | 19 | 19 | 18 | 19 | 18 | 16 | 14 | 14 | 14 | 14 | 11 | 10 |

**Light benders**

| motor | weight | price | torque | speed | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% | 110% | 120% | 130% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HTS-16L | 60 g | $14 | 1.6 N m | 7 rad/s | 4 | 4 | 4 | 2 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 0 |
| LX-824 | 57 g | $14 | 1.7 N m | 5 rad/s | 6 | 5 | 5 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 0 | 0 |
| HL3625 | 55 g | $15 | 2.5 N m | 5 rad/s | 12 | 6 | 5 | 4 | 4 | 2 | 1 | 1 | 1 | 1 | 1 | 0 | 0 |
| HTS-21H | 60 g | $16 | 2.1 N m | 7 rad/s | 8 | 6 | 5 | 4 | 4 | 2 | 2 | 1 | 1 | 1 | 1 | 1 | 1 |
| SC15 | 70 g | $18 | 1.5 N m | 7 rad/s | 4 | 4 | 3 | 2 | 2 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| HX-30HM | 52 g | $20 | 2.9 N m | 6 rad/s | 16 | 7 | 5 | 4 | 4 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| HTD-30H | 63 g | $20 | 2.6 N m | 8 rad/s | 15 | 12 | 6 | 5 | 4 | 4 | 4 | 3 | 2 | 1 | 1 | 1 | 1 |
| ST3215 | 55 g | $21 | 2.7 N m | 4 rad/s | 12 | 5 | 4 | 4 | 2 | 1 | 1 | 1 | 1 | 0 | 0 | 0 | 0 |
| ST3215-HS | 55 g | $21 | 1.8 N m | 10 rad/s | 7 | 6 | 6 | 5 | 5 | 4 | 4 | 2 | 2 | 1 | 1 | 1 | 1 |
| CF12-6 | 21 g | $22 | 1.5 N m | 12 rad/s | 4 | 4 | 4 | 4 | 3 | 3 | 2 | 2 | 2 | 2 | 1 | 1 | 1 |
| HTD-85H | 153 g | $46 | 8.3 N m | 5 rad/s | 18 | 7 | 4 | 4 | 3 | 2 | 2 | 1 | 1 | 1 | 0 | 0 | 0 |
| HTS-30HS | 64 g | $46 | 2.7 N m | 10 rad/s | 15 | 13 | 10 | 6 | 5 | 4 | 4 | 4 | 4 | 3 | 2 | 1 | 1 |
| HX8-U45H-M | 78 g | $49 | 4.1 N m | 9 rad/s | 16 | 15 | 12 | 6 | 6 | 4 | 4 | 4 | 3 | 3 | 2 | 1 | 1 |
| HL3950 | 74 g | $63 | 4.5 N m | 7 rad/s | 16 | 13 | 7 | 7 | 5 | 4 | 3 | 3 | 3 | 2 | 1 | 1 | 1 |
| STS3250 | 74 g | $64 | 4.5 N m | 7 rad/s | 16 | 9 | 6 | 5 | 4 | 4 | 3 | 3 | 2 | 1 | 1 | 1 | 1 |
| HL3960 | 103 g | $77 | 6.1 N m | 6 rad/s | 18 | 10 | 8 | 6 | 5 | 3 | 3 | 2 | 1 | 1 | 1 | 1 | 1 |
| ST3025 | 124 g | $80 | 3.6 N m | 8 rad/s | 16 | 13 | 8 | 5 | 6 | 4 | 4 | 3 | 3 | 3 | 1 | 1 | 1 |
| EduLite 05 | 242 g | $80 | 6.0 N m | 45 rad/s | 19 | 19 | 19 | 19 | 19 | 19 | 18 | 14 | 10 | 9 | 6 | 6 | 6 |
| Makiina 38:1 | 240 g | $90 | 22.0 N m | 12 rad/s | 19 | 18 | 17 | 14 | 10 | 9 | 8 | 6 | 6 | 5 | 4 | 3 | 3 |
| GIM6010-8 | 388 g | $105 | 11.0 N m | 44 rad/s | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 16 | 15 | 11 | 10 | 8 |
| RS00 | 310 g | $125 | 14.0 N m | 33 rad/s | 19 | 19 | 19 | 19 | 19 | 18 | 17 | 16 | 14 | 12 | 9 | 10 | 7 |
| RS01 | 380 g | $130 | 17.0 N m | 33 rad/s | 19 | 19 | 19 | 19 | 19 | 18 | 18 | 18 | 16 | 13 | 10 | 11 | 8 |
| GIM4315-8 | 372 g | $136 | 14.2 N m | 42 rad/s | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 18 | 18 | 18 | 16 | 16 |

**Loaded turners**

| motor | weight | price | torque | speed | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% | 110% | 120% | 130% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HTS-16L | 60 g | $14 | 1.6 N m | 7 rad/s | 12 | 12 | 12 | 10 | 7 | 8 | 4 | 4 | 4 | 2 | 2 | 2 | 2 |
| LX-824 | 57 g | $14 | 1.7 N m | 5 rad/s | 12 | 12 | 12 | 9 | 7 | 6 | 4 | 4 | 3 | 2 | 2 | 2 | 2 |
| HL3625 | 55 g | $15 | 2.5 N m | 5 rad/s | 13 | 12 | 12 | 12 | 11 | 10 | 5 | 4 | 4 | 3 | 3 | 3 | 3 |
| HTS-21H | 60 g | $16 | 2.1 N m | 7 rad/s | 12 | 12 | 12 | 12 | 8 | 10 | 6 | 4 | 4 | 4 | 2 | 3 | 2 |
| SC15 | 70 g | $18 | 1.5 N m | 7 rad/s | 12 | 12 | 12 | 10 | 8 | 8 | 6 | 6 | 6 | 3 | 3 | 3 | 3 |
| HX-30HM | 52 g | $20 | 2.9 N m | 6 rad/s | 13 | 13 | 12 | 13 | 12 | 11 | 9 | 5 | 4 | 4 | 3 | 3 | 3 |
| HTD-30H | 63 g | $20 | 2.6 N m | 8 rad/s | 13 | 12 | 12 | 12 | 13 | 12 | 8 | 6 | 6 | 6 | 6 | 5 | 5 |
| ST3215 | 55 g | $21 | 2.7 N m | 4 rad/s | 13 | 12 | 12 | 11 | 10 | 8 | 5 | 4 | 3 | 3 | 3 | 3 | 2 |
| ST3215-HS | 55 g | $21 | 1.8 N m | 10 rad/s | 12 | 12 | 12 | 11 | 10 | 10 | 6 | 6 | 6 | 5 | 3 | 3 | 3 |
| CF12-6 | 21 g | $22 | 1.5 N m | 12 rad/s | 12 | 12 | 12 | 10 | 8 | 8 | 6 | 6 | 6 | 5 | 5 | 5 | 3 |
| HTD-85H | 153 g | $46 | 8.3 N m | 5 rad/s | 17 | 16 | 13 | 11 | 10 | 7 | 7 | 7 | 5 | 4 | 4 | 4 | 2 |
| HTS-30HS | 64 g | $46 | 2.7 N m | 10 rad/s | 13 | 13 | 13 | 12 | 13 | 12 | 10 | 6 | 6 | 6 | 6 | 6 | 6 |
| HX8-U45H-M | 78 g | $49 | 4.1 N m | 9 rad/s | 14 | 14 | 13 | 13 | 13 | 13 | 12 | 13 | 8 | 7 | 6 | 6 | 5 |
| HL3950 | 74 g | $63 | 4.5 N m | 7 rad/s | 16 | 15 | 14 | 14 | 13 | 13 | 13 | 13 | 11 | 7 | 7 | 6 | 6 |
| STS3250 | 74 g | $64 | 4.5 N m | 7 rad/s | 16 | 14 | 13 | 13 | 12 | 11 | 11 | 10 | 7 | 5 | 5 | 4 | 3 |
| HL3960 | 103 g | $77 | 6.1 N m | 6 rad/s | 16 | 16 | 15 | 16 | 15 | 14 | 13 | 14 | 12 | 9 | 9 | 8 | 7 |
| ST3025 | 124 g | $80 | 3.6 N m | 8 rad/s | 14 | 13 | 13 | 13 | 13 | 13 | 11 | 9 | 7 | 6 | 6 | 5 | 5 |
| EduLite 05 | 242 g | $80 | 6.0 N m | 45 rad/s | 16 | 16 | 16 | 16 | 15 | 15 | 13 | 14 | 13 | 11 | 12 | 9 | 9 |
| Makiina 38:1 | 240 g | $90 | 22.0 N m | 12 rad/s | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 18 | 17 | 16 | 16 | 16 |
| GIM6010-8 | 388 g | $105 | 11.0 N m | 44 rad/s | 18 | 19 | 18 | 18 | 17 | 17 | 16 | 17 | 17 | 15 | 16 | 14 | 15 |
| RS00 | 310 g | $125 | 14.0 N m | 33 rad/s | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 17 | 16 | 16 | 16 |
| RS01 | 380 g | $130 | 17.0 N m | 33 rad/s | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 18 | 17 | 16 | 16 |
| GIM4315-8 | 372 g | $136 | 14.2 N m | 42 rad/s | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 17 | 17 | 17 | 16 |

**Light turners**

| motor | weight | price | torque | speed | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% | 110% | 120% | 130% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HTS-16L | 60 g | $14 | 1.6 N m | 7 rad/s | 15 | 15 | 15 | 12 | 10 | 10 | 8 | 8 | 7 | 6 | 6 | 5 | 5 |
| LX-824 | 57 g | $14 | 1.7 N m | 5 rad/s | 15 | 15 | 15 | 13 | 10 | 9 | 8 | 8 | 7 | 7 | 5 | 5 | 5 |
| HL3625 | 55 g | $15 | 2.5 N m | 5 rad/s | 15 | 15 | 15 | 16 | 15 | 15 | 12 | 8 | 8 | 8 | 8 | 5 | 5 |
| HTS-21H | 60 g | $16 | 2.1 N m | 7 rad/s | 15 | 15 | 15 | 15 | 14 | 12 | 10 | 9 | 8 | 8 | 7 | 5 | 5 |
| SC15 | 70 g | $18 | 1.5 N m | 7 rad/s | 15 | 15 | 14 | 12 | 9 | 9 | 8 | 8 | 7 | 7 | 7 | 6 | 7 |
| HX-30HM | 52 g | $20 | 2.9 N m | 6 rad/s | 16 | 16 | 16 | 16 | 16 | 15 | 14 | 12 | 9 | 8 | 8 | 6 | 6 |
| HTD-30H | 63 g | $20 | 2.6 N m | 8 rad/s | 16 | 16 | 16 | 16 | 16 | 16 | 12 | 10 | 10 | 10 | 10 | 9 | 10 |
| ST3215 | 55 g | $21 | 2.7 N m | 4 rad/s | 16 | 16 | 16 | 16 | 15 | 15 | 13 | 8 | 9 | 7 | 7 | 5 | 5 |
| ST3215-HS | 55 g | $21 | 1.8 N m | 10 rad/s | 15 | 15 | 15 | 15 | 11 | 10 | 10 | 9 | 8 | 8 | 8 | 6 | 7 |
| CF12-6 | 21 g | $22 | 1.5 N m | 12 rad/s | 15 | 15 | 14 | 11 | 9 | 10 | 8 | 8 | 7 | 7 | 7 | 7 | 7 |
| HTD-85H | 153 g | $46 | 8.3 N m | 5 rad/s | 18 | 17 | 17 | 16 | 16 | 15 | 14 | 14 | 14 | 12 | 9 | 8 | 6 |
| HTS-30HS | 64 g | $46 | 2.7 N m | 10 rad/s | 16 | 16 | 16 | 16 | 16 | 16 | 14 | 11 | 11 | 10 | 10 | 10 | 10 |
| HX8-U45H-M | 78 g | $49 | 4.1 N m | 9 rad/s | 17 | 17 | 18 | 18 | 19 | 17 | 16 | 16 | 14 | 12 | 11 | 11 | 12 |
| HL3950 | 74 g | $63 | 4.5 N m | 7 rad/s | 18 | 18 | 18 | 18 | 19 | 17 | 17 | 17 | 17 | 16 | 14 | 12 | 12 |
| STS3250 | 74 g | $64 | 4.5 N m | 7 rad/s | 18 | 17 | 17 | 18 | 19 | 17 | 15 | 17 | 17 | 11 | 10 | 7 | 7 |
| HL3960 | 103 g | $77 | 6.1 N m | 6 rad/s | 18 | 17 | 17 | 18 | 19 | 18 | 18 | 19 | 17 | 17 | 16 | 15 | 13 |
| ST3025 | 124 g | $80 | 3.6 N m | 8 rad/s | 17 | 16 | 16 | 17 | 16 | 16 | 15 | 15 | 13 | 10 | 10 | 9 | 10 |
| EduLite 05 | 242 g | $80 | 6.0 N m | 45 rad/s | 18 | 19 | 19 | 19 | 19 | 18 | 19 | 19 | 18 | 18 | 19 | 16 | 16 |
| Makiina 38:1 | 240 g | $90 | 22.0 N m | 12 rad/s | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 18 | 18 | 19 | 18 | 19 |
| GIM6010-8 | 388 g | $105 | 11.0 N m | 44 rad/s | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 18 | 19 | 18 | 19 |
| RS00 | 310 g | $125 | 14.0 N m | 33 rad/s | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 18 | 19 |
| RS01 | 380 g | $130 | 17.0 N m | 33 rad/s | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 |
| GIM4315-8 | 372 g | $136 | 14.2 N m | 42 rad/s | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 |

## Whole sets

Every motor's own weight in its place; movements managed by the whole body at exactly that speed.

| set | price | body | 10% | 30% | 50% | 70% | 100% | 50%, 10% torque to spare | 50%, 20% to spare | 50% within rated torque | 100% without the moments the body would tip |
|---|---|---|---|---|---|---|---|---|---|---|---|
| today | $1204 | 4.5 kg | 10 | 7 | 4 | 3 | 2 | 4 | 4 | 4 | 2 |
| Cheapest for calm on the ground at 50% | $1062 | 5.7 kg | 12 | 11 | 10 | 7 | 3 | 10 | 10 | 6 | 3 |
| EduLite 05 everywhere | $1600 | 7.6 kg | 12 | 11 | 7 | 7 | 5 | 7 | 7 | 7 | 7 |
| RS00 everywhere | $2500 | 9.0 kg | 19 | 18 | 18 | 14 | 7 | 18 | 15 | 16 | 11 |
| 2 groups: RS00 benders, Makiina turners | $2150 | 8.3 kg | 19 | 18 | 19 | 14 | 8 | 18 | 17 | 19 | 12 |
| 2 groups: GIM4315-8 benders, Makiina turners | $2258 | 8.9 kg | 19 | 19 | 19 | 15 | 10 | 18 | 17 | 6 | 17 |
| 3 groups: RS00 benders, Makiina loaded turners, HX8-U45H-M light turners | $1987 | 7.6 kg | 17 | 17 | 19 | 11 | 7 | 17 | 16 | 15 | 11 |
| 4 groups: RS00 loaded benders, EduLite 05 light benders, Makiina loaded turners, HX8-U45H-M light turners | $1807 | 7.4 kg | 17 | 18 | 19 | 13 | 7 | 18 | 15 | 12 | 11 |
| 4 groups, STS3250 at the light turners | $1867 | 7.3 kg | 18 | 17 | 19 | 12 | 7 | 17 | 14 | 14 | 11 |
| 4 groups, ST3215 at the light turners | $1693 | 7.3 kg | 16 | 16 | 15 | 11 | 7 | 15 | 13 | 12 | 10 |
| 4 groups, STS3250 at all turners | $1712 | 6.4 kg | 16 | 13 | 12 | 11 | 4 | 11 | 11 | 11 | 7 |
| By body half: RS00 legs, EduLite 05 arms | $2140 | 8.4 kg | 14 | 13 | 14 | 13 | 7 | 13 | 13 | 14 | 11 |
| Bus servos only: ST3215-HS light benders, STS3250 loaded joints, ST3215 light turners | $935 | 4.1 kg | 13 | 6 | 4 | 4 | 3 | 4 | 4 | 2 | 3 |
- today: loaded benders ST3025, STS3250; light benders ST3025, STS3250; loaded turners ST3215, STS3250; light turners ST3215, STS3250
- Cheapest for calm on the ground at 50%: loaded benders Makiina 38:1; light benders EduLite 05; loaded turners HX-30HM; light turners HA8-U35H-M
- EduLite 05 everywhere: loaded benders EduLite 05; light benders EduLite 05; loaded turners EduLite 05; light turners EduLite 05
- RS00 everywhere: loaded benders RS00; light benders RS00; loaded turners RS00; light turners RS00
- 2 groups: RS00 benders, Makiina turners: loaded benders RS00; light benders RS00; loaded turners Makiina 38:1; light turners Makiina 38:1
- 2 groups: GIM4315-8 benders, Makiina turners: loaded benders GIM4315-8; light benders GIM4315-8; loaded turners Makiina 38:1; light turners Makiina 38:1
- 3 groups: RS00 benders, Makiina loaded turners, HX8-U45H-M light turners: loaded benders RS00; light benders RS00; loaded turners Makiina 38:1; light turners HX8-U45H-M
- 4 groups: RS00 loaded benders, EduLite 05 light benders, Makiina loaded turners, HX8-U45H-M light turners: loaded benders RS00; light benders EduLite 05; loaded turners Makiina 38:1; light turners HX8-U45H-M
- 4 groups, STS3250 at the light turners: loaded benders RS00; light benders EduLite 05; loaded turners Makiina 38:1; light turners STS3250
- 4 groups, ST3215 at the light turners: loaded benders RS00; light benders EduLite 05; loaded turners Makiina 38:1; light turners ST3215
- 4 groups, STS3250 at all turners: loaded benders RS00; light benders EduLite 05; loaded turners STS3250; light turners STS3250
- By body half: RS00 legs, EduLite 05 arms: loaded benders EduLite 05, RS00; light benders EduLite 05, RS00; loaded turners EduLite 05, RS00; light turners RS00
- Bus servos only: ST3215-HS light benders, STS3250 loaded joints, ST3215 light turners: loaded benders STS3250; light benders ST3215-HS; loaded turners STS3250; light turners ST3215

- **Two groups are simpler and cooler:** RS00 at all benders and Makiina at all turners cost $343 and 0.9 kg more than four groups, need only 48 and 24 V, have more torque to spare and stay within the rated torque in all 19 movements when repeated without a pause; the four groups do in 12.
- **GIM4315-8 is the fastest and the hottest:** 14.2 N m at its peak but rated for only 1.6 N m.
- **Splitting by legs and arms** costs as much as the two groups and manages 14 instead of 19.
- **Heat** compares RMS torque with the rated torque; real temperatures depend on cooling.
- **Supplies.** The four groups need 48 V for RS00 and EduLite 05, 24 V for the Makiina and nominally 11.1 V for the servos. Converters are not in price or weight.

## Which motors were looked at

Every motor of our three lists (`robot/actuators/parts.csv`, `category-round/catalogue.json`, `brick-survey/actuators.csv` with 242 rows) that has its driver and position sensor built in, publishes torque, speed and weight, holds at least 1.4 N m (what the elbow needs in the knuckle walk), weighs at most 410 g and costs at most $200.
125 are left, 46 of them under $100; for 42 no price was found, they are calculated too. The limits are mine, not the owner's.

The first version of this study looked at 15 motors. It had thrown out everything slower than 16 rad/s, which removed all ST3xxx servos and the Makiina before the speed sweep could show how slow they would have to go. It also hid movements above a speed at which a third of the frames could not be balanced. Both rules are gone.

What is left out of the 242 rows of the brick survey:

- **Under 1.4 N m** (39): feetech-hl2909-c001 (0.87 N m), kondo-krs-3301-ics (0.59 N m), hiwonder-hx-06l (0.59 N m), hiwonder-hx-12h (1.2 N m), hiwonder-hx-10hm (0.98 N m), robotis-xl330-m077-t (0.21 N m), robotis-xl330-m288-t (0.52 N m), robotis-xl-320 (0.39 N m), feetech-hl3915-c001 (1.4 N m), feetech-st3032-c001 (0.44 N m), feetech-hd1910-c001 (0.88 N m), tiptap (1.2 N m), lynxmotion-lss-st1 (1.4 N m), robotis-xc330-m181-t (0.6 N m), robotis-xc330-m288-t (0.93 N m), robotis-xc330-t181-t (0.8 N m), robotis-xc330-t288-t (1 N m), robotis-xm335-t323 (1.1 N m), feetech-st3009-c001 (1.1 N m), feetech-st3032-c036 (0.44 N m), feetech-st3036 (0.44 N m), feetech-hl2915-c001 (1.4 N m), feetech-hl3606 (0.59 N m), feetech-hl3604-c001 (0.43 N m), feetech-sc1025-c001 (1 N m), feetech-sc0018-c001 (0.73 N m), feetech-sc0017-c001 (0.61 N m), feetech-sc2332-c001 (0.44 N m), kondo-krs-3304r2-ics (1.4 N m), lynxmotion-lss-hs1 (0.79 N m), herkulex-drs-0101 (1.2 N m), fashionstar-rp6-u12h-m (1.2 N m), fashionstar-rx6-u12h-m (1.2 N m), futaba-rs303mr (0.64 N m), futaba-rs304md (0.49 N m), kpower-rc08p (0.59 N m), kpower-rc05p (0.54 N m), hitec-hsr-8498hb (0.88 N m), ubtech-ubt-12hc (1.2 N m).
- **Represented by another variant or similar torque and speed** (mass, price and rotor inertia can differ) (37): hiwonder-hts-35h, feetech-st3215-c047, hiwonder-hts-20l, feetech-st3215-c001, waveshare-st3215-hs, waveshare-st3215-12v, feetech-st3215-c018, hiwonder-lx-224hv, hiwonder-hx-35h, waveshare-st3235, feetech-sts3250, waveshare-cf35-12, feetech-hl3930-c001, fashionstar-hp8-u45h-m, waveshare-st3025, robstride-05, robotis-xc430-t150bb-t, robotis-xc430-t240bb-t, robstride-00, robstride-01, cubemars-ak40-10-v3-kv170, robstride-02, waveshare-rsbl85-12, damiao-dm-j3507-2ec, fashionstar-hx8-u28h-m, damiao-dm-j4310-2ec, xiaomi-cybergear, fashionstar-hx8-u29h-m, damiao-dm-j4340-2ec, feetech-hl3620-c002, feetech-hl3640-c001, feetech-sc4000-c003, feetech-sc2150-c001, kondo-pmx-scr-5204hv, fashionstar-hx8-u51h-m, fashionstar-hx8-r50h-m, steadywin-gim4305-10.
- **Figures missing or not one joint** (15): waveshare-st3215-7-4v (no weight published), ocservo-robs-301 (no speed published), hiwonder-lx-1501 (no torque or speed published), hiwonder-hts-30hm (no speed or weight published), feetech-st3215-c046 (no speed published), xiaorgeek-rm-xiao-014 (no speed or weight published), ocservo-robs-802 (no speed published), robotis-2xl430-w250-t (two joints in one case), feetech-sm-2924-c001 (no speed published), kondo-krs-6104fhv-ics (no speed published), ocservo-robs-601 (no speed published), ocservo-ocs-351bla (no weight published), yahboom-yb-sd15m (no speed or weight published), noname-aliexpress-1005012304082139 (no speed or weight published), dji-m2006-c610 (no speed published).
- **A design to build, not a product** (17): sabet-bldc-servo, kraft-ironless, diy-gm4108-8to1-moteus-c1, odri-am-v1, bhl-5010-actuator, opentorque, diy-5010-8to1-moteus-c1, bhl-6512-actuator, umich-qdd75, umich-qdd15, openqdd-v1, mit-minicheetah, sprydrive, opencycloid, krc-actuator, jeong-cqdd, nomad.
- **Over 410 g** (10): feetech-sm120bl (485 g), myactuator-rmd-x6-p8-8 (490 g), unitree-go-m8010-6 (530 g), cubemars-ak70-10-kv100 (621 g), cubemars-ak10-9-v3-kv60 (940 g), feetech-sm-260b-c001 (455 g), feetech-sm-1000-c001 (860 g), feetech-sm-1500-c001 (860 g), capstan-teststand (852 g), strainwave-compact (1241 g).
- **Over $200** (23): feetech-st3200-c001 ($260), cubemars-ak60-6-v3-kv80 ($230), fashionstar-rx18-u100h-m ($246), robotis-xm430-w210 ($251), robotis-2xc430-w250-t ($260), robotis-xm430-w350 ($270), robotis-mx-28-2 ($299), robotis-xh430-w210-t ($360), robotis-xh430-w350-t ($360), herkulex-drs-0601 ($363), herkulex-drs-0402 ($398), myactuator-rmd-x4-p36-36 ($400), robotis-xd430-t350-r ($413), robotis-xh430-v210 ($414), robotis-xh430-v350 ($414), robotis-mx-64-2 ($414), robotis-xm540-w150 ($420), robotis-xm540-w270 ($483), herkulex-drs-0602 ($486), robotis-mx-106-2 ($590), robotis-xh540-v150 ($632), robotis-xh540-v270 ($632), myactuator-rmd-x4-p12-10-e-l ($393 (category-round/catalogue.json)).

From the other two lists: no torque, speed or weight published for the ATAR, Vaxor, Realman, Plapivot and Makon joints (rated values only); harmonic joints, AK60-6, AKE60-8, RMD-X2 and X4, RS03, RS04, RS06, AK70 are over $200 or 410 g; GIM3505-8 holds 1.27 N m. Bare motors need a gearbox, driver and housing built around them.

## How it was calculated

- **Movement.** The source animations (`moves.py`, `plain_ape.py`) of the 50 kept clips: 19 movements, 32 different motions of chimpanzee, bonobo and gorilla. Feet and knuckles are matched to millimetres on the 4.49 kg body `ape0-chimp`. The hips may follow a small smooth extra path (up to 6-10 cm) so that floor or branch can carry the body.
- **Forces.** Inverse dynamics; of all ways the contacts can carry the body the one with the least joint torque. Every motor also carries its own weight at its joint and turns its own rotor and friction.
- **One group at a time.** The motor sits on every joint of one group, left and right. The other three groups carry the $1,807 set, so the body weighs what a finished robot would (7.4 kg with that set).
- **Managed** means: on every joint of the group, at least 231 of 234 frames per side and ape meet the torque margin (98.7%, using the fourth-lowest margin rounded to three decimals). Driving torque falls linearly to zero at no-load speed. Braking allows standstill torque up to that speed. The matrix gives the fastest speed managed, so single slower steps can fail; the counts are for exactly the speed named; the page shows each step.
- *True speed at robot size* (main): lengths shrink to the robot's 17.3 cm leg, time by the square root of that (equal Froude number): 1.8x faster than the ape, gorilla 2.0x. It is the main one because gravity
  does not shrink: only then does a small body fall, swing and jump as the ape does.
- *The ape's clock*, as the clips play: 55% (chimp), 56% (bonobo), 51% (gorilla) on the same scale. This is section 8's "never faster or slower". Flights and swings do not work there: a jump would hang in the air.
- **Voltages.** 12 V servos at the 11.1 V of a three-cell battery, all others at the voltage their maker rates them at.
- **Checks.** A still crouch by hand 0.927 N m at the knee, calculated 0.926; a swinging arm within 0.1%. The Makiina's own curve instead of the straight line changed the earlier count for legs and arms by at most two movements. Each 5 g mass bin uses the first motor’s weight for inverse dynamics. Full sets use individual weights.

## How sure this is

- **All motor figures are the makers' or sellers'.** None was measured here. The Hiwonder HTD-35H and HTD-45H claim 35 and 45 kg cm at the same current and speed, so one of them is wrong; they are in the tables but not in the sets. Rated torque of servos is taken as a third of standstill unless the maker says less.
- **Rotor inertia** of nearly all motors is estimated: the servos from the two that were identified (STS3215, ST3025), the Makiina guessed.
- **Prices** are the cheapest single offer found in October to December 2026, without shipping and tax; some come from one AliExpress listing. OCS-851, HL3955, ST3025BL, SM105B and STS3095 were read at [aifitlab](https://aifitlab.com/collections/feetech) on 2026-12-28; the Makiina at [makiina.com](https://makiina.com/actuator), which calls its figures preliminary.
  The STS3200 (18 N m, $260) is over the limit.
- **With 30% torque to spare** for pushes and errors, half speed drops from 19 to 15 for RS00 at the loaded benders, to 15 for EduLite 05 at the light benders and to 16 for HX8-U45H-M at the light turners. Makiina at the loaded turners stays at 19.
- **Bus servos follow positions, they do not take torque commands.** That matters for a springy, playful gait and is not in the counts.
- **Timing** is measured for the knuckle walk, upright walk, climbing up, the squat jump and the chest beat's rate; the other 14 movements are our assumption. The gallop's trunk path is invented.
- **Joint ranges**, whatever the motor: at true speed the hip folds past today's 85° stop in 31 of 32 motions, the knee past 95° in 24, the ankle past 25° in all.

## Every motor

Movements managed at exactly 10 / 50 / 100 / 130% speed, per joint group. Sorted by their sum.

| motor | weight | price | torque | speed | supply | loaded benders | light benders | loaded turners | light turners |
|---|---|---|---|---|---|---|---|---|---|
| GIM4315-8 | 372 g | $136 | 14.2 N m | 42 rad/s | 24 V | 19 / 19 / 14 / 10 | 19 / 19 / 18 / 16 | 19 / 19 / 17 / 16 | 19 / 19 / 19 / 19 |
| DM-J4310P | 325 g | $155 | 12.5 N m | 47 rad/s | 48 V | 19 / 19 / 13 / 6 | 19 / 19 / 17 / 12 | 19 / 19 / 17 / 15 | 19 / 19 / 19 / 19 |
| RS02 | 405 g | $145 | 17.0 N m | 43 rad/s | 48 V | 19 / 19 / 14 / 7 | 19 / 19 / 16 / 10 | 19 / 19 / 17 / 16 | 19 / 19 / 19 / 19 |
| RS01 | 380 g | $130 | 17.0 N m | 33 rad/s | 36 V | 19 / 19 / 14 / 7 | 19 / 19 / 13 / 8 | 19 / 19 / 18 / 16 | 19 / 19 / 19 / 19 |
| RS00 | 310 g | $125 | 14.0 N m | 33 rad/s | 48 V | 19 / 19 / 11 / 6 | 19 / 19 / 12 / 7 | 19 / 19 / 17 / 16 | 19 / 19 / 19 / 19 |
| GIM6010-8 | 388 g | $105 | 11.0 N m | 44 rad/s | 24 V | 19 / 16 / 11 / 6 | 19 / 19 / 15 / 8 | 18 / 17 / 15 / 15 | 19 / 19 / 18 / 19 |
| CyberGear | 317 g | $179 | 12.0 N m | 31 rad/s | 24 V | 19 / 18 / 11 / 5 | 19 / 19 / 11 / 6 | 19 / 19 / 15 / 15 | 19 / 19 / 19 / 19 |
| GIM4310-10 | 227 g | $147 | 8.0 N m | 22 rad/s | 24 V | 18 / 12 / 5 / 5 | 19 / 18 / 10 / 6 | 16 / 16 / 14 / 12 | 19 / 19 / 18 / 18 |
| Makiina 38:1 | 240 g | $90 | 22.0 N m | 12 rad/s | 24 V | 18 / 14 / 5 / 4 | 19 / 10 / 5 / 3 | 19 / 19 / 17 / 16 | 19 / 19 / 18 / 19 |
| GIM3510-8 | 260 g | $146 | 6.3 N m | 62 rad/s | 24 V | 14 / 13 / 6 / 4 | 19 / 19 / 11 / 9 | 16 / 15 / 11 / 9 | 19 / 19 / 18 / 17 |
| DM-J4310 | 300 g | $116 | 7.0 N m | 21 rad/s | 24 V | 18 / 12 / 5 / 4 | 19 / 18 / 7 / 5 | 16 / 16 / 12 / 9 | 19 / 19 / 18 / 18 |
| AK45-10 | 262 g | $120 | 7.0 N m | 19 rad/s | 24 V | 18 / 12 / 5 / 4 | 19 / 17 / 6 / 4 | 16 / 16 / 13 / 9 | 19 / 19 / 18 / 18 |
| EduLite 05 | 242 g | $80 | 6.0 N m | 45 rad/s | 48 V | 13 / 13 / 6 / 4 | 19 / 19 / 9 / 6 | 16 / 15 / 11 / 9 | 18 / 19 / 18 / 16 |
| RS05 | 191 g | $110 | 5.5 N m | 50 rad/s | 48 V | 11 / 11 / 6 / 4 | 19 / 19 / 9 / 5 | 16 / 15 / 10 / 9 | 18 / 19 / 18 / 14 |
| OCS-851BLA | 92 g | $155 | 8.3 N m | 10 rad/s | 16.8 V | 17 / 7 / 4 / 3 | 18 / 8 / 3 / 2 | 18 / 17 / 14 / 13 | 19 / 19 / 18 / 18 |
| OCS-751BLA | 88 g | $155 | 7.4 N m | 10 rad/s | 8.4 V | 17 / 7 / 4 / 3 | 18 / 8 / 3 / 2 | 16 / 16 / 13 / 12 | 19 / 19 / 18 / 16 |
| SM-80BL-C002 | 98 g | $186 | 8.3 N m | 7 rad/s | 24 V | 17 / 5 / 3 / 3 | 18 / 7 / 2 / 1 | 18 / 17 / 12 / 10 | 19 / 19 / 18 / 16 |
| SM-70BL | 92 g | none found | 6.9 N m | 8 rad/s | 24 V | 17 / 5 / 4 / 3 | 18 / 8 / 3 / 1 | 16 / 16 / 13 / 8 | 19 / 19 / 18 / 15 |
| SM105B | 200 g | $188 | 14.7 N m | 6 rad/s | 24 V | 17 / 5 / 3 / 2 | 18 / 6 / 2 / 1 | 19 / 18 / 12 / 10 | 18 / 19 / 17 / 16 |
| AK45-36 | 340 g | $150 | 24.0 N m | 5 rad/s | 24 V | 16 / 5 / 3 / 2 | 18 / 4 / 1 / 0 | 19 / 18 / 12 / 11 | 18 / 19 / 17 / 17 |
| DM-J4340 | 362 g | $155 | 27.0 N m | 6 rad/s | 24 V | 16 / 5 / 3 / 2 | 18 / 4 / 1 / 0 | 19 / 18 / 11 / 11 | 18 / 19 / 17 / 17 |
| SM160B | 211 g | none found | 15.7 N m | 6 rad/s | 24 V | 16 / 5 / 3 / 2 | 18 / 5 / 1 / 1 | 19 / 18 / 11 / 10 | 18 / 19 / 17 / 15 |
| SM-105B | 200 g | $181 | 13.6 N m | 6 rad/s | 11.1 V | 16 / 5 / 3 / 2 | 18 / 5 / 1 / 1 | 19 / 18 / 11 / 9 | 18 / 19 / 17 / 15 |
| SM8524BL | 215 g | $150 | 8.3 N m | 7 rad/s | 24 V | 17 / 5 / 3 / 3 | 18 / 7 / 2 / 1 | 16 / 15 / 10 / 7 | 18 / 19 / 17 / 14 |
| SM-80BL | 98 g | $162 | 7.3 N m | 6 rad/s | 11.1 V | 16 / 5 / 3 / 2 | 18 / 6 / 1 / 1 | 16 / 15 / 10 / 9 | 18 / 19 / 17 / 15 |
| GIM4305-10 | 150 g | $128 | 3.8 N m | 42 rad/s | 24 V | 8 / 7 / 5 / 3 | 17 / 15 / 8 / 5 | 14 / 13 / 6 / 6 | 17 / 19 / 11 / 11 |
| AK40-10 | 185 g | $100 | 4.1 N m | 46 rad/s | 24 V | 8 / 7 / 5 / 3 | 17 / 15 / 7 / 5 | 14 / 13 / 6 / 6 | 17 / 19 / 11 / 12 |
| KRS-5034HV | 81 g | none found | 5.7 N m | 6 rad/s | 11.1 V | 11 / 5 / 3 / 2 | 18 / 6 / 1 / 1 | 16 / 15 / 9 / 7 | 18 / 19 / 17 / 13 |
| HL3960 | 103 g | $77 | 6.1 N m | 6 rad/s | 11.1 V | 11 / 5 / 3 / 2 | 18 / 5 / 1 / 1 | 16 / 15 / 9 / 7 | 18 / 19 / 17 / 13 |
| PMX-SCR-9204HV | 112 g | none found | 9.0 N m | 5 rad/s | 11.1 V | 14 / 4 / 2 / 1 | 18 / 3 / 1 / 0 | 17 / 16 / 9 / 7 | 18 / 18 / 16 / 14 |
| SM-8512 | 215 g | $131 | 7.7 N m | 6 rad/s | 11.1 V | 16 / 4 / 3 / 1 | 18 / 4 / 1 / 1 | 16 / 15 / 9 / 5 | 18 / 19 / 17 / 11 |
| KRS-9004HV | 104 g | none found | 8.9 N m | 5 rad/s | 11.1 V | 14 / 4 / 2 / 1 | 18 / 3 / 1 / 0 | 17 / 15 / 9 / 7 | 18 / 18 / 16 / 14 |
| OCS-451BLA | 77 g | none found | 4.4 N m | 10 rad/s | 8.4 V | 8 / 5 / 4 / 3 | 17 / 7 / 3 / 3 | 14 / 13 / 7 / 7 | 18 / 19 / 15 / 12 |
| B3M-SC-1170-A | 105 g | none found | 7.0 N m | 5 rad/s | 11.1 V | 14 / 4 / 2 / 1 | 18 / 3 / 1 / 0 | 16 / 15 / 9 / 5 | 18 / 18 / 16 / 13 |
| HP8-U45-M | 73 g | none found | 4.4 N m | 9 rad/s | 7.4 V | 8 / 5 / 4 / 3 | 16 / 6 / 3 / 1 | 14 / 13 / 7 / 7 | 18 / 19 / 15 / 12 |
| HL3950 | 74 g | $63 | 4.5 N m | 7 rad/s | 11.1 V | 8 / 5 / 3 / 3 | 16 / 5 / 2 / 1 | 16 / 13 / 7 / 6 | 18 / 19 / 16 / 12 |
| KRS-6003R2HV | 103 g | none found | 6.6 N m | 5 rad/s | 11.1 V | 11 / 4 / 2 / 1 | 18 / 3 / 1 / 0 | 16 / 15 / 9 / 5 | 18 / 18 / 16 / 12 |
| DM-J3507 | 150 g | $89 | 3.0 N m | 48 rad/s | 24 V | 6 / 6 / 5 / 3 | 15 / 12 / 5 / 5 | 13 / 13 / 6 / 6 | 16 / 16 / 10 / 10 |
| Axion R1 | 160 g | $193 | 3.0 N m | 34 rad/s | 24 V | 6 / 6 / 5 / 3 | 15 / 12 / 5 / 5 | 13 / 13 / 6 / 6 | 16 / 16 / 10 / 10 |
| SM45BL | 100 g | $153 | 4.4 N m | 7 rad/s | 24 V | 8 / 5 / 3 / 3 | 16 / 5 / 2 / 1 | 14 / 13 / 7 / 6 | 18 / 19 / 14 / 12 |
| HX8-U45H-M | 78 g | $49 | 4.1 N m | 9 rad/s | 11.1 V | 8 / 5 / 4 / 3 | 16 / 6 / 3 / 1 | 14 / 13 / 7 / 5 | 17 / 19 / 12 / 12 |
| HL3955 | 85 g | $90 | 5.0 N m | 5 rad/s | 11.1 V | 9 / 5 / 3 / 2 | 17 / 4 / 1 / 0 | 16 / 13 / 6 / 5 | 18 / 19 / 16 / 11 |
| HX8-U50H-M | 86 g | $120 | 4.5 N m | 6 rad/s | 11.1 V | 7 / 5 / 3 / 2 | 16 / 4 / 1 / 1 | 15 / 13 / 7 / 6 | 18 / 19 / 15 / 12 |
| KRS-5053HV-HC | 86 g | none found | 3.8 N m | 10 rad/s | 11.1 V | 8 / 5 / 4 / 3 | 16 / 6 / 3 / 1 | 14 / 13 / 6 / 6 | 17 / 18 / 11 / 11 |
| FUTABA-RS405CB | 67 g | none found | 4.7 N m | 5 rad/s | 11.1 V | 7 / 4 / 2 / 2 | 16 / 3 / 1 / 0 | 16 / 13 / 6 / 5 | 18 / 19 / 15 / 11 |
| KRS-4034HV | 61 g | none found | 4.1 N m | 6 rad/s | 11.1 V | 7 / 5 / 3 / 2 | 16 / 4 / 1 / 1 | 14 / 13 / 6 / 5 | 17 / 19 / 12 / 12 |
| ST3025 | 124 g | $80 | 3.6 N m | 8 rad/s | 11.1 V | 8 / 5 / 4 / 3 | 16 / 6 / 3 / 1 | 14 / 13 / 6 / 5 | 17 / 16 / 10 / 10 |
| RSBL35-24-HS | 190 g | $97 | 3.4 N m | 12 rad/s | 24 V | 8 / 5 / 4 / 3 | 16 / 6 / 4 / 3 | 13 / 13 / 6 / 4 | 16 / 16 / 10 / 10 |
| KRS-4033HV | 61 g | none found | 3.0 N m | 9 rad/s | 11.1 V | 8 / 5 / 4 / 3 | 16 / 6 / 3 / 1 | 13 / 13 / 6 / 5 | 16 / 16 / 10 / 10 |
| B3M-SC-1040-A | 82 g | none found | 4.3 N m | 5 rad/s | 11.1 V | 7 / 5 / 3 / 2 | 16 / 4 / 1 / 0 | 14 / 13 / 6 / 3 | 18 / 19 / 13 / 10 |
| HL3935 | 85 g | $68 | 3.2 N m | 8 rad/s | 11.1 V | 8 / 5 / 4 / 3 | 16 / 6 / 2 / 1 | 13 / 13 / 6 / 5 | 16 / 16 / 10 / 10 |
| HX8-R28H-M | 96 g | $139 | 2.5 N m | 14 rad/s | 11.1 V | 5 / 5 / 3 / 3 | 14 / 7 / 4 / 3 | 13 / 13 / 6 / 6 | 16 / 16 / 10 / 10 |
| HTS-30HS | 64 g | $46 | 2.7 N m | 10 rad/s | 11.1 V | 6 / 5 / 4 / 3 | 15 / 5 / 3 / 1 | 13 / 13 / 6 / 6 | 16 / 16 / 10 / 10 |
| FUTABA-RS406CB | 67 g | none found | 2.7 N m | 10 rad/s | 11.1 V | 6 / 5 / 4 / 3 | 15 / 5 / 3 / 1 | 13 / 13 / 6 / 6 | 16 / 16 / 10 / 10 |
| STS3250 | 74 g | $64 | 4.5 N m | 7 rad/s | 11.1 V | 8 / 4 / 3 / 1 | 16 / 4 / 1 / 1 | 16 / 12 / 5 / 3 | 18 / 19 / 11 / 7 |
| HX8-U26H-M | 78 g | none found | 2.4 N m | 14 rad/s | 11.1 V | 5 / 5 / 3 / 3 | 13 / 7 / 4 / 2 | 12 / 12 / 6 / 6 | 15 / 16 / 10 / 9 |
| HTD-30H | 63 g | $20 | 2.6 N m | 8 rad/s | 11.1 V | 6 / 5 / 3 / 3 | 15 / 4 / 1 / 1 | 13 / 13 / 6 / 5 | 16 / 16 / 10 / 10 |
| HTD-45H | 64 g | $13 | 4.4 N m | 6 rad/s | 11.1 V | 7 / 4 / 2 / 1 | 16 / 4 / 1 / 0 | 15 / 13 / 5 / 3 | 18 / 19 / 12 / 7 |
| ST5420 | 66 g | none found | 2.5 N m | 9 rad/s | 7.4 V | 5 / 5 / 3 / 3 | 14 / 5 / 2 / 1 | 13 / 13 / 6 / 6 | 15 / 16 / 10 / 10 |
| SM-24BL | 90 g | none found | 2.4 N m | 13 rad/s | 24 V | 5 / 5 / 3 / 3 | 13 / 5 / 4 / 2 | 12 / 12 / 6 / 6 | 16 / 16 / 10 / 9 |
| SM-40BL | 100 g | $90 | 3.6 N m | 6 rad/s | 11.1 V | 7 / 5 / 3 / 2 | 16 / 4 / 1 / 1 | 14 / 13 / 5 / 4 | 17 / 16 / 10 / 9 |
| SM-2930 | 106 g | none found | 2.9 N m | 13 rad/s | 24 V | 7 / 5 / 3 / 3 | 15 / 5 / 3 / 1 | 13 / 13 / 5 / 4 | 16 / 16 / 10 / 8 |
| HTD-85H | 153 g | $46 | 8.3 N m | 5 rad/s | 11.1 V | 15 / 3 / 1 / 1 | 18 / 3 / 1 / 0 | 17 / 10 / 4 / 2 | 18 / 16 / 12 / 6 |
| DSPOWER-DS-R006 | 165 g | none found | 5.4 N m | 4 rad/s | 11.1 V | 8 / 4 / 1 / 1 | 17 / 3 / 0 / 0 | 16 / 12 / 4 / 4 | 18 / 18 / 13 / 8 |
| SM-30BL | 102 g | $73 | 2.7 N m | 7 rad/s | 11.1 V | 6 / 5 / 3 / 2 | 15 / 4 / 1 / 1 | 13 / 13 / 6 / 4 | 16 / 16 / 10 / 10 |
| SM-85CL | 215 g | $128 | 7.7 N m | 4 rad/s | 11.1 V | 14 / 3 / 1 / 1 | 15 / 2 / 0 / 0 | 16 / 10 / 6 / 4 | 17 / 16 / 12 / 8 |
| KRS-2572R2HV | 48 g | none found | 2.5 N m | 8 rad/s | 11.1 V | 5 / 5 / 3 / 3 | 14 / 4 / 1 / 1 | 13 / 13 / 6 / 5 | 15 / 16 / 10 / 10 |
| KPOWER-RC40R | 80 g | none found | 4.1 N m | 5 rad/s | 11.1 V | 6 / 4 / 2 / 1 | 16 / 3 / 1 / 0 | 14 / 13 / 6 / 3 | 17 / 16 / 12 / 10 |
| LSS-HT1 | 63 g | $114 | 2.6 N m | 6 rad/s | 11.1 V | 5 / 5 / 3 / 2 | 15 / 4 / 1 / 1 | 13 / 13 / 5 / 4 | 16 / 16 / 10 / 10 |
| ST3046 | 89 g | none found | 3.9 N m | 5 rad/s | 7.4 V | 6 / 4 / 2 / 1 | 16 / 3 / 1 / 0 | 14 / 13 / 6 / 3 | 17 / 16 / 9 / 9 |
| HERKULEX-DRS-0401 | 123 g | none found | 3.9 N m | 5 rad/s | 11.1 V | 6 / 4 / 2 / 1 | 16 / 3 / 1 / 0 | 14 / 13 / 5 / 3 | 17 / 16 / 10 / 9 |
| HERKULEX-DRS-0201 | 60 g | $170 | 2.4 N m | 7 rad/s | 7.4 V | 5 / 5 / 3 / 3 | 13 / 4 / 1 / 1 | 12 / 13 / 6 / 4 | 15 / 15 / 10 / 9 |
| SC4000 | 70 g | none found | 3.8 N m | 7 rad/s | 6 V | 7 / 4 / 3 / 1 | 16 / 4 / 1 / 1 | 14 / 12 / 5 / 3 | 17 / 16 / 8 / 7 |
| B3M-SB-1040-A | 88 g | none found | 3.8 N m | 4 rad/s | 11.1 V | 6 / 4 / 1 / 1 | 16 / 3 / 1 / 0 | 14 / 13 / 5 / 3 | 17 / 16 / 9 / 9 |
| ROBS-401 | 82 g | none found | 3.6 N m | 4 rad/s | 11.1 V | 6 / 4 / 1 / 1 | 16 / 3 / 1 / 0 | 14 / 13 / 5 / 3 | 17 / 16 / 9 / 8 |
| HX-65HM | 144 g | $50 | 5.6 N m | 6 rad/s | 11.1 V | 10 / 3 / 1 / 1 | 18 / 3 / 0 / 0 | 16 / 9 / 4 / 2 | 18 / 16 / 9 / 5 |
| HTD-35H | 64 g | $12 | 3.4 N m | 6 rad/s | 11.1 V | 7 / 4 / 2 / 1 | 16 / 4 / 1 / 0 | 14 / 12 / 4 / 3 | 17 / 15 / 8 / 6 |
| HL3620 | 62 g | none found | 2.5 N m | 8 rad/s | 8.4 V | 5 / 4 / 3 / 1 | 13 / 4 / 1 / 1 | 13 / 13 / 4 / 4 | 16 / 15 / 9 / 7 |
| HX-35HM | 71 g | $36 | 3.4 N m | 6 rad/s | 11.1 V | 7 / 4 / 1 / 1 | 16 / 4 / 1 / 0 | 14 / 11 / 4 / 3 | 17 / 15 / 8 / 5 |
| SM-60CL | 180 g | $127 | 5.4 N m | 3 rad/s | 11.1 V | 8 / 3 / 1 / 1 | 14 / 1 / 0 / 0 | 16 / 9 / 4 / 3 | 17 / 16 / 11 / 7 |
| HX-30HM | 52 g | $20 | 2.9 N m | 6 rad/s | 11.1 V | 5 / 4 / 1 / 1 | 16 / 4 / 1 / 0 | 13 / 12 / 4 / 3 | 16 / 16 / 8 / 6 |
| SM2912 | 102 g | $114 | 2.0 N m | 11 rad/s | 11.1 V | 5 / 5 / 3 / 3 | 8 / 5 / 2 / 1 | 12 / 10 / 6 / 3 | 15 / 15 / 8 / 7 |
| SC1250 | 64 g | none found | 2.5 N m | 7 rad/s | 7.4 V | 5 / 4 / 2 / 1 | 13 / 4 / 1 / 1 | 13 / 12 / 4 / 3 | 15 / 15 / 8 / 5 |
| SC4600-C005 | 88 g | none found | 4.0 N m | 5 rad/s | 7.4 V | 6 / 3 / 1 / 1 | 16 / 3 / 1 / 0 | 14 / 10 / 4 / 2 | 17 / 15 / 8 / 5 |
| ST2000 | 63 g | none found | 2.4 N m | 7 rad/s | 8.4 V | 5 / 4 / 2 / 1 | 13 / 4 / 1 / 1 | 12 / 12 / 4 / 3 | 15 / 15 / 8 / 5 |
| ST3025BL (fast) | 89 g | $110 | 1.8 N m | 16 rad/s | 11.1 V | 5 / 5 / 3 / 2 | 7 / 5 / 2 / 2 | 12 / 10 / 6 / 4 | 15 / 12 / 7 / 7 |
| SC4600 | 89 g | none found | 4.0 N m | 5 rad/s | 7.4 V | 6 / 3 / 1 / 1 | 16 / 3 / 0 / 0 | 14 / 10 / 3 / 2 | 17 / 15 / 8 / 5 |
| ST3095 | 194 g | $136 | 10.3 N m | 4 rad/s | 8.4 V | 14 / 2 / 1 / 0 | 14 / 2 / 0 / 0 | 18 / 7 / 2 / 2 | 17 / 15 / 6 / 4 |
| XYZROBOT-A1-16 | 60 g | none found | 2.3 N m | 7 rad/s | 11.1 V | 5 / 4 / 2 / 1 | 12 / 4 / 1 / 1 | 12 / 11 / 4 / 3 | 15 / 14 / 8 / 5 |
| ST3035 | 62 g | $30 | 3.2 N m | 4 rad/s | 11.1 V | 6 / 4 / 1 / 1 | 15 / 3 / 0 / 0 | 13 / 10 / 3 / 3 | 16 / 15 / 7 / 5 |
| XD430-T210-R | 85 g | none found | 2.3 N m | 5 rad/s | 11.1 V | 5 / 4 / 1 / 1 | 12 / 2 / 1 / 0 | 12 / 12 / 4 / 3 | 15 / 15 / 8 / 7 |
| HL3625 | 55 g | $15 | 2.5 N m | 5 rad/s | 7.4 V | 5 / 4 / 1 / 1 | 12 / 4 / 1 / 0 | 13 / 11 / 3 / 3 | 15 / 15 / 8 / 5 |
| ST3215-HS | 55 g | $21 | 1.8 N m | 10 rad/s | 11.1 V | 5 / 5 / 3 / 1 | 7 / 5 / 1 / 1 | 12 / 10 / 5 / 3 | 15 / 11 / 8 / 7 |
| ST3020 | 62 g | $20 | 2.3 N m | 6 rad/s | 11.1 V | 5 / 4 / 1 / 1 | 12 / 4 / 1 / 0 | 12 / 10 / 3 / 3 | 15 / 14 / 8 / 5 |
| DSPOWER-DS-R003D | 68 g | $45 | 3.2 N m | 4 rad/s | 11.1 V | 6 / 3 / 1 / 1 | 14 / 2 / 0 / 0 | 13 / 10 / 3 / 2 | 16 / 15 / 7 / 5 |
| AX-18A | 56 g | $110 | 1.7 N m | 9 rad/s | 11.1 V | 5 / 5 / 2 / 2 | 7 / 4 / 1 / 1 | 12 / 10 / 6 / 3 | 15 / 10 / 7 / 7 |
| LX-16A | 54 g | $36 | 2.0 N m | 7 rad/s | 7.4 V | 5 / 4 / 3 / 1 | 8 / 4 / 1 / 1 | 12 / 9 / 4 / 2 | 15 / 14 / 8 / 5 |
| ST3215 | 55 g | $21 | 2.7 N m | 4 rad/s | 11.1 V | 5 / 4 / 1 / 1 | 12 / 2 / 0 / 0 | 13 / 10 / 3 / 2 | 16 / 15 / 7 / 5 |
| LX-225 | 63 g | $18 | 2.5 N m | 5 rad/s | 7.4 V | 5 / 4 / 1 / 1 | 12 / 3 / 1 / 0 | 12 / 10 / 3 / 2 | 15 / 15 / 7 / 5 |
| XC430-W240 | 65 g | $120 | 1.8 N m | 7 rad/s | 11.1 V | 5 / 5 / 3 / 1 | 7 / 2 / 1 / 1 | 12 / 10 / 6 / 3 | 15 / 11 / 7 / 7 |
| HA8-U25-M | 65 g | none found | 2.5 N m | 5 rad/s | 7.4 V | 5 / 4 / 1 / 1 | 12 / 3 / 1 / 0 | 12 / 10 / 3 / 2 | 15 / 15 / 7 / 5 |
| RP6-U18H-M | 45 g | none found | 1.6 N m | 8 rad/s | 11.1 V | 5 / 5 / 2 / 2 | 7 / 3 / 1 / 1 | 12 / 9 / 6 / 3 | 15 / 10 / 7 / 7 |
| HA8-U35-M | 55 g | $35 | 3.4 N m | 4 rad/s | 7.4 V | 6 / 3 / 1 / 0 | 12 / 1 / 0 / 0 | 14 / 8 / 3 / 2 | 17 / 15 / 7 / 5 |
| HL3925 | 62 g | none found | 2.3 N m | 5 rad/s | 11.1 V | 5 / 4 / 1 / 1 | 12 / 2 / 1 / 0 | 12 / 10 / 3 / 2 | 15 / 14 / 7 / 5 |
| HA8-U25H-M | 65 g | $19 | 2.3 N m | 5 rad/s | 11.1 V | 5 / 4 / 1 / 1 | 12 / 2 / 1 / 0 | 12 / 10 / 3 / 2 | 15 / 14 / 7 / 5 |
| HTS-21H | 60 g | $16 | 2.1 N m | 7 rad/s | 11.1 V | 5 / 4 / 1 / 1 | 8 / 4 / 1 / 1 | 12 / 8 / 4 / 2 | 15 / 14 / 8 / 5 |
| CF12-6 | 21 g | $22 | 1.5 N m | 12 rad/s | 7.4 V | 5 / 5 / 2 / 2 | 4 / 3 / 2 / 1 | 12 / 8 / 5 / 3 | 15 / 9 / 7 / 7 |
| HA8-U35H-M | 55 g | $21 | 3.2 N m | 3 rad/s | 11.1 V | 6 / 3 / 1 / 0 | 10 / 1 / 0 / 0 | 13 / 8 / 3 / 2 | 16 / 14 / 7 / 5 |
| HTS-20H | 58 g | $23 | 2.0 N m | 6 rad/s | 11.1 V | 5 / 4 / 1 / 1 | 8 / 3 / 1 / 0 | 12 / 8 / 3 / 2 | 15 / 14 / 7 / 5 |
| ST3120 | 210 g | none found | 10.9 N m | 2 rad/s | 11.1 V | 7 / 1 / 0 / 0 | 8 / 0 / 0 / 0 | 16 / 6 / 4 / 2 | 17 / 15 / 7 / 6 |
| HX-20L | 54 g | $17 | 1.9 N m | 6 rad/s | 7.4 V | 5 / 4 / 1 / 1 | 8 / 3 / 1 / 0 | 12 / 8 / 2 / 2 | 15 / 14 / 7 / 5 |
| XC430-W150 | 65 g | $120 | 1.5 N m | 10 rad/s | 11.1 V | 5 / 5 / 2 / 1 | 4 / 3 / 1 / 1 | 12 / 8 / 5 / 3 | 15 / 9 / 7 / 7 |
| ST3215-C044 | 55 g | $20 | 1.6 N m | 9 rad/s | 7.4 V | 5 / 4 / 2 / 1 | 5 / 3 / 1 / 1 | 12 / 9 / 3 / 3 | 15 / 10 / 7 / 6 |
| HP6-U15H-M | 42 g | none found | 1.4 N m | 10 rad/s | 11.1 V | 5 / 4 / 2 / 1 | 3 / 3 / 1 / 1 | 12 / 8 / 5 / 3 | 15 / 9 / 7 / 7 |
| LX-224 | 63 g | $16 | 2.0 N m | 5 rad/s | 7.4 V | 5 / 3 / 1 / 1 | 8 / 2 / 1 / 0 | 12 / 8 / 2 / 2 | 15 / 14 / 7 / 5 |
| SC15 | 70 g | $18 | 1.5 N m | 7 rad/s | 6 V | 5 / 5 / 1 / 1 | 4 / 2 / 1 / 1 | 12 / 8 / 3 / 3 | 15 / 9 / 7 / 7 |
| HL3612 | 38 g | none found | 1.5 N m | 7 rad/s | 7.4 V | 5 / 4 / 1 / 1 | 4 / 2 / 1 / 1 | 12 / 8 / 3 / 2 | 15 / 9 / 7 / 6 |
| LX-15D | 43 g | $17 | 1.7 N m | 5 rad/s | 7.4 V | 5 / 4 / 1 / 1 | 7 / 1 / 1 / 0 | 12 / 7 / 2 / 2 | 15 / 10 / 6 / 5 |
| LX-824 | 57 g | $14 | 1.7 N m | 5 rad/s | 7.4 V | 5 / 3 / 1 / 1 | 6 / 1 / 1 / 0 | 12 / 7 / 2 / 2 | 15 / 10 / 7 / 5 |
| LX-824HV | 57 g | $24 | 1.7 N m | 5 rad/s | 11.1 V | 5 / 3 / 1 / 1 | 6 / 1 / 1 / 0 | 12 / 7 / 2 / 2 | 15 / 10 / 7 / 5 |
| SC1500-C022 | 58 g | none found | 1.5 N m | 7 rad/s | 7.4 V | 5 / 4 / 1 / 1 | 4 / 2 / 1 / 0 | 12 / 7 / 2 / 2 | 15 / 10 / 6 / 5 |
| HTS-16L | 60 g | $14 | 1.6 N m | 7 rad/s | 7.4 V | 5 / 4 / 1 / 1 | 4 / 2 / 1 / 0 | 12 / 7 / 2 / 2 | 15 / 10 / 6 / 5 |
| ROBS-201 | 82 g | none found | 2.3 N m | 4 rad/s | 11.1 V | 5 / 2 / 0 / 0 | 8 / 1 / 0 / 0 | 12 / 7 / 2 / 2 | 15 / 14 / 5 / 3 |
| AX-12A | 55 g | $50 | 1.4 N m | 6 rad/s | 11.1 V | 5 / 3 / 1 / 1 | 3 / 2 / 1 / 0 | 12 / 7 / 2 / 2 | 15 / 9 / 6 / 5 |
| XL430-W250-T | 57 g | $24 | 1.4 N m | 6 rad/s | 11.1 V | 5 / 3 / 1 / 1 | 3 / 2 / 1 / 0 | 12 / 7 / 2 / 2 | 15 / 9 / 6 / 5 |

Share of frames in % in which floor or branch can hold the body, worst ape:

| movement | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% | 110% | 120% | 130% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| knuckle walk | 100 | 100 | 100 | 100 | 100 | 99 | 97 | 93 | 88 | 88 | 85 | 82 | 83 |
| arm hang | 72 | 72 | 72 | 73 | 70 | 71 | 64 | 87 | 83 | 77 | 69 | 58 | 44 |
| carry walk | 85 | 85 | 87 | 90 | 89 | 92 | 91 | 91 | 89 | 88 | 85 | 77 | 76 |
| chest beat | 87 | 90 | 91 | 88 | 86 | 87 | 88 | 44 | 43 | 40 | 15 | 3 | 19 |
| climb | 100 | 100 | 100 | 100 | 100 | 100 | 99 | 93 | 87 | 82 | 71 | 67 | 66 |
| climb down | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 98 | 93 | 91 | 88 | 77 |
| drink | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| forage | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| gallop | 7 | 24 | 29 | 61 | 70 | 66 | 58 | 53 | 47 | 44 | 40 | 35 | 30 |
| look around | 88 | 90 | 90 | 89 | 90 | 87 | 84 | 88 | 88 | 80 | 79 | 85 | 63 |
| reach up | 82 | 82 | 82 | 82 | 81 | 81 | 81 | 78 | 78 | 76 | 65 | 66 | 65 |
| sit beg | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| sit down | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 99 | 97 | 94 | 91 | 85 | 85 |
| sit eat | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 98 | 97 |
| sit scratch | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| squat jump | 100 | 92 | 91 | 88 | 85 | 83 | 76 | 79 | 76 | 74 | 68 | 62 | 60 |
| swagger | 83 | 83 | 83 | 83 | 84 | 82 | 83 | 80 | 78 | 80 | 79 | 79 | 71 |
| swing along | 34 | 25 | 24 | 44 | 83 | 88 | 90 | 71 | 62 | 43 | 31 | 21 | 25 |
| upright walk | 95 | 95 | 78 | 64 | 53 | 70 | 83 | 78 | 77 | 66 | 46 | 32 | 24 |

## Run it again

    M=/Users/tg/Development/robot-learning-lab; O=.cache/work/ape-motors   # about 15 min on 9 cores for the motors once the movements are cached, 15 more without; NAMES.npz: painted.npz of the painted clips (clip, move, ape, xyz, names), no longer at its old place in .cache; with the movements cached only clip, move and ape are read
    .venv-control/bin/python -B control/wbc/agility/ape_moves_needs.py --model $M/artifacts/robot/model/ape0-chimp --clips NAMES.npz --out $O
    .venv-control/bin/python -B control/wbc/agility/ape_moves_table.py $O                    # picks sets -> $O/sets.json
    (first command again with --sets $O/sets.json)
    .venv-control/bin/python -B control/wbc/agility/ape_moves_table.py $O > tables.md
    .venv-control/bin/python -B control/wbc/agility/ape_moves_table.py $O --web WEB; cp control/wbc/agility/motor-explorer.html WEB/index.html
