# Motors for the ape movements

Which motor on the market can move the 50 cm robot through the 19 ape movements we animated, legs and arms apart, at every speed from 10 to 130% (2026-12-28). Interactive version: https://claude.ai/artifact/6gfqNGsXck1xj27bv2wgHf (private). Calculation only: no physics rollout, no controller, nothing measured on a motor.

The owner specified source animations on 2026-12-28 (see the scope recorded in movement-set.md at 870968c84). These results do not test the 27 video-derived tracks or their frame rates.

## The answer

1. **Four joint types can take a cheap servo.** Hip yaw, hip roll, ankle roll and shoulder yaw turn slowly. At half speed a bus servo for $20-50 manages them in nearly every movement.
2. **Five bending joints need more power.** Hip pitch, knee, ankle pitch, shoulder pitch and elbow have to be strong and fast at once. No servo under $100 manages more than 10 of 19 movements in the legs or 8 in the arms at half speed.
3. **Under $100 the EduLite 05 ($80) is the one to have:** 17 of 19 in the legs, 16 in the arms at half speed. The Makiina 38:1 ($90) is nearly four times as strong and nearly four times as slow: right for lifting the arm sideways, wrong for elbow and shoulder pitch.
4. **Group the joints by task, not by legs and arms:** benders and turners, each split by load (see "Which joints belong together"). With one motor per group, 20 motors for $1,807 (7.4 kg) manage all 19 movements at exactly half speed.
   Splitting by body half costs more and manages fewer: RS00 legs with EduLite 05 arms, $2,140, 14 of 19. Today's set ($1,204) manages 4, RS00 on every joint ($2,500, 9.0 kg) 18.
5. **Full speed (100%) stays hard for the whole body**: at most 10 of 19 in any set checked, with GIM4315-8 at the benders and Makiina at the turners ($2,258, 8.9 kg). The same set manages 17 if the moments are left out in which the body would tip; every other set stays at 12 or below.

The summary and explorer slider count the exact speed. The tables below count movements reaching **at least** each speed unless marked exact. For example, the carry walk misses 50% with EduLite legs but works at a faster step, bringing the cumulative count to 18. The same distinction gives RS00 everywhere 19 at 50% or faster.

**What I would do:** choose one motor per joint group, and test one EduLite 05 and one Makiina on a bench before anything else, because the result rests on their makers' figures.

## Which joints belong together

Two joints belong in one group when the same motors manage both. Checked over all 125 motors and 19 movements at half speed: of the cases in which one of two joints fails, how often do both fail?

- **Any two benders** (hip pitch, knee, ankle pitch, shoulder pitch, elbow): 59-88%. A leg joint and an arm joint can be the closest of relatives: hip pitch and shoulder pitch 74%.
- **A bender and a turner** (hip yaw, hip roll, ankle roll, shoulder roll, shoulder yaw): 7-31%.
- **Turners among each other:** shoulder roll and yaw 61%, the others 6-33%. They agree less because each has its own hard movement, not because they need another kind of motor.

So the first cut is bending against turning. Benders swing the limb along the direction of travel while it carries weight: strong and fast at once. Turners tilt or twist the limb: slow, and some of them loaded. The second cut is how much load:

| group | joints | hardest at half speed, today's body | what the motor must be | example |
|---|---|---|---|---|
| Loaded benders | hip pitch, knee, shoulder pitch | 7.4 N m, 25 rad/s, 38 W | big, low gear ratio | RS00 ($125) |
| Light benders | ankle pitch, elbow | 3.5 N m, 25 rad/s, 18 W | smaller, low gear ratio | EduLite 05 ($80) |
| Loaded turners | shoulder roll, shoulder yaw, hip yaw | 6.2 N m, 6 rad/s, 5 W | high gear ratio | Makiina 38:1 ($90) |
| Light turners | hip roll, ankle roll | 2.2 N m, 4 rad/s, 3 W | servo | HX8-U45H-M ($49) |

Torque, speed and power are each the highest of the group; they do not occur in the same moment.

EduLite 05 and Makiina have the same power, 68 and 67 W. They differ in the gear: one is fast, the other nearly four times as strong. That is the difference between bender and turner.

Whole body, one motor per group, every motor's weight in place, movements managed at exactly that speed:

| split | motors | price | body | 10% | 30% | 50% | 70% | 100% | at 50% with 10 / 20% torque to spare | at 50% within rated torque |
|---|---|---|---|---|---|---|---|---|---|---|
| legs / arms | RS00 / EduLite 05 | $2,140 | 8.4 kg | 14 | 13 | 14 | 13 | 7 | 13 / 13 | 14 |
| 2 groups | RS00 benders, Makiina turners | $2,150 | 8.3 kg | 19 | 18 | 19 | 14 | 8 | 18 / 17 | 19 |
| 2 groups | GIM4315-8 benders, Makiina turners | $2,258 | 8.9 kg | 19 | 19 | 19 | 15 | 10 | 18 / 17 | 6 |
| 3 groups | RS00 and Makiina, servo at the light turners | $1,987 | 7.6 kg | 17 | 17 | 19 | 11 | 7 | 17 / 16 | 15 |
| 4 groups | the table above | $1,807 | 7.4 kg | 17 | 18 | 19 | 13 | 7 | 18 / 15 | 12 |

- **Two groups are the simplest good answer:** two kinds of motor, two voltages (48 and 24 V), the most reserve. GIM4315-8 at the benders goes faster but gets too hot when repeated without a pause (rated for only 1.6 N m); RS00 stays within its rating in all 19. Compared with RS00 and Makiina, four groups save $343 and 0.9 kg and give up reserve and cooling.
- **Hip yaw belongs to the loaded turners.** On its own a servo manages it, but once the stronger motors add their weight the HX8-U45H-M has only 0.7 times the torque the carry walk needs. That is why the earlier $1,635 set stopped at 17.
- **Knee and shoulder pitch are the borderline cases.** EduLite 05 manages each of them alone; in the whole body the knee lacks 1-2% in the squat jump and the shoulder pitch 20% in the gallop. Without those two movements they can move to the light benders ($1,627, 17 of 19).
- **Without hanging, climbing, gallop and jump** the shoulder turners need almost nothing and join the light turners.
- **The groups are mine, the split is not:** bender against turner follows from the numbers, the load limit inside each depends on which movements count.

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

So there are two ways to fail. *Too slow* is cured by slowing down: the Makiina arms go from 4 movements at 100% to 10 at 50% and 19 at 10%. *Too weak* is not: GIM4305-10, AK40-10 and DM-J3507 arms stay at 14 of 19 however slow, because hanging, swinging, both climbs and the gallop
load the shoulder with 4-6 N m of body weight.

**Joints fall into three kinds.** Movements managed at 50% or faster by selected motors:

| joint | asks for | cheapest that does nearly all |
|---|---|---|
| hip roll, ankle roll, hip yaw | up to 2-4 N m, up to 4 rad/s | $12 servo: 19, 19 and 18 of 19 |
| shoulder yaw | up to 5 N m, 4 rad/s | $12 servo 17, HL3950 ($63) 19 |
| shoulder roll | under 1 N m on the ground, 6 N m hanging | $12 servo 14, Makiina ($90) 19 |
| hip pitch | 7 N m, or 13 rad/s | HX8-U45H-M ($49) 10, EduLite 05 18, GIM6010-8 ($105, but 80 mm wide) 19 |
| knee, ankle pitch | 3.6 N m, or 18 rad/s | HX8-U45H-M 12 at the knee, HTS-30HS ($46) 16 at the ankle, EduLite 05 19 at both |
| shoulder pitch, elbow | 3-5 N m, or 25 rad/s | CF12-6 ($22) 11 and 8, EduLite 05 19 at both |

**Where the ST3xxx servos fit.** Movements managed at 50% speed or faster when the servo sits on that joint:

| servo | hip yaw | hip roll | ankle roll | shoulder yaw | shoulder roll |
|---|---|---|---|---|---|
| ST3215 ($21) | 13 | 18 | 17 | 13 | 13 |
| STS3250 ($64) | 19 | 19 | 19 | 18 | 15 |
| for comparison HX-30HM ($20) | 17 | 19 | 19 | 16 | 14 |
| for comparison HX8-U45H-M ($49) | 19 | 19 | 19 | 18 | 16 |

On the bending joints they fail: with ST3025 on all leg joints 7 of 19 movements work at exactly half speed, 16 at 10%.

**Weight comes back.** The single-motor sweep groups similar weights. EduLite 05 on the legs alone manages 17 of 19 at exactly half speed. With EduLite 05 on the arms as well, 1.3 kg more hangs on the legs and they fall to 11. Light servos on the twisting joints therefore help twice: they are cheap and they unload the hips.

**Where the ground cannot hold the body.** Some animations ask for moments no floor could support: at 100% the standing movements, the swing and the gallop would tip or slip in 20-60% of their frames. Those frames are kept in every number here, because leaving them out would hide the hardest moments.
Restricting torque to frames explained on the original body gives a sensitivity estimate: EduLite 05 legs 16 instead of 11 at 100%, RS00 legs 18 instead of 16. Neither figure bounds what a controller could achieve. The page has a switch for it.

## Legs

Shortlist comparison allows up to 10% extra weight and price for a motor matching or exceeding every cumulative count. Number of movements, of 19, managed at that speed or faster; the motor sits on all 12 leg joints, today's motors on the arms.

| motor | weight | price | torque | speed | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% | 110% | 120% | 130% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HTD-45H | 64 g | $13 | 4.4 N m | 6 rad/s | 13 | 10 | 8 | 8 | 7 | 7 | 7 | 7 | 6 | 6 | 3 | 2 | 2 |
| LX-15D | 43 g | $17 | 1.7 N m | 5 rad/s | 8 | 6 | 6 | 6 | 6 | 6 | 6 | 4 | 3 | 2 | 2 | 2 | 2 |
| SC15 | 70 g | $18 | 1.5 N m | 7 rad/s | 9 | 9 | 8 | 7 | 7 | 7 | 7 | 7 | 4 | 4 | 4 | 2 | 2 |
| HX-30HM | 52 g | $20 | 2.9 N m | 6 rad/s | 10 | 9 | 7 | 7 | 7 | 7 | 7 | 6 | 6 | 5 | 2 | 2 | 2 |
| HTD-30H | 63 g | $20 | 2.6 N m | 8 rad/s | 10 | 10 | 9 | 8 | 7 | 7 | 7 | 7 | 7 | 6 | 5 | 3 | 3 |
| ST3215-HS | 55 g | $21 | 1.8 N m | 10 rad/s | 10 | 9 | 9 | 9 | 7 | 7 | 7 | 7 | 6 | 4 | 4 | 3 | 3 |
| CF12-6 | 21 g | $22 | 1.5 N m | 12 rad/s | 9 | 9 | 9 | 9 | 9 | 8 | 7 | 7 | 5 | 5 | 5 | 3 | 3 |
| HTD-85H | 153 g | $46 | 8.3 N m | 5 rad/s | 16 | 12 | 11 | 7 | 6 | 6 | 6 | 6 | 5 | 2 | 2 | 2 | 2 |
| HTS-30HS | 64 g | $46 | 2.7 N m | 10 rad/s | 10 | 10 | 9 | 9 | 8 | 7 | 7 | 7 | 7 | 7 | 7 | 3 | 3 |
| HX8-U45H-M | 78 g | $49 | 4.1 N m | 9 rad/s | 12 | 12 | 11 | 10 | 8 | 8 | 7 | 7 | 7 | 7 | 6 | 4 | 4 |
| HL3950 | 74 g | $63 | 4.5 N m | 7 rad/s | 17 | 11 | 10 | 9 | 8 | 8 | 7 | 7 | 7 | 6 | 6 | 5 | 4 |
| HL3960 | 103 g | $77 | 6.1 N m | 6 rad/s | 17 | 15 | 13 | 8 | 8 | 7 | 7 | 7 | 6 | 6 | 6 | 4 | 3 |
| ST3025 | 124 g | $80 | 3.6 N m | 8 rad/s | 16 | 15 | 11 | 9 | 8 | 7 | 7 | 7 | 7 | 6 | 6 | 4 | 4 |
| EduLite 05 | 242 g | $80 | 6.0 N m | 45 rad/s | 19 | 19 | 18 | 18 | 18 | 17 | 15 | 12 | 11 | 11 | 11 | 10 | 9 |
| DM-J3507 | 150 g | $89 | 3.0 N m | 48 rad/s | 16 | 16 | 12 | 12 | 11 | 11 | 9 | 9 | 9 | 9 | 8 | 6 | 5 |
| Makiina 38:1 | 240 g | $90 | 22.0 N m | 12 rad/s | 18 | 18 | 18 | 16 | 16 | 14 | 13 | 12 | 12 | 11 | 10 | 8 | 5 |
| AK40-10 | 185 g | $100 | 4.1 N m | 46 rad/s | 17 | 17 | 17 | 16 | 14 | 12 | 11 | 11 | 11 | 11 | 11 | 7 | 5 |
| GIM6010-8 | 388 g | $105 | 11.0 N m | 44 rad/s | 19 | 19 | 19 | 19 | 19 | 19 | 18 | 16 | 16 | 15 | 14 | 12 | 11 |
| AX-18A | 56 g | $110 | 1.7 N m | 9 rad/s | 9 | 9 | 9 | 9 | 8 | 7 | 7 | 7 | 6 | 5 | 5 | 3 | 3 |
| RS05 | 191 g | $110 | 5.5 N m | 50 rad/s | 18 | 18 | 18 | 18 | 18 | 17 | 12 | 12 | 11 | 11 | 11 | 10 | 10 |
| ST3025BL (fast) | 89 g | $110 | 1.8 N m | 16 rad/s | 9 | 9 | 9 | 9 | 9 | 9 | 7 | 7 | 7 | 6 | 5 | 4 | 4 |
| RS00 | 310 g | $125 | 14.0 N m | 33 rad/s | 19 | 19 | 19 | 19 | 19 | 19 | 18 | 18 | 17 | 16 | 13 | 12 | 11 |
| GIM4305-10 | 150 g | $128 | 3.8 N m | 42 rad/s | 17 | 17 | 17 | 15 | 12 | 12 | 11 | 10 | 9 | 9 | 9 | 9 | 6 |
| RS01 | 380 g | $130 | 17.0 N m | 33 rad/s | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 17 | 17 | 14 | 14 | 14 |
| GIM4315-8 | 372 g | $136 | 14.2 N m | 42 rad/s | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 18 | 18 | 15 | 14 | 13 |
| HX8-R28H-M | 96 g | $139 | 2.5 N m | 14 rad/s | 10 | 10 | 10 | 9 | 9 | 9 | 8 | 7 | 7 | 7 | 7 | 4 | 4 |
| GIM3510-8 | 260 g | $146 | 6.3 N m | 62 rad/s | 19 | 19 | 18 | 18 | 18 | 17 | 16 | 13 | 12 | 11 | 11 | 11 | 11 |
| GIM4310-10 | 227 g | $147 | 8.0 N m | 22 rad/s | 19 | 19 | 19 | 19 | 17 | 16 | 16 | 12 | 11 | 11 | 11 | 9 | 8 |
| DM-J4310P | 325 g | $155 | 12.5 N m | 47 rad/s | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 18 | 16 | 14 | 13 | 12 |
| OCS-851BLA | 92 g | $155 | 8.3 N m | 10 rad/s | 17 | 17 | 15 | 15 | 14 | 10 | 8 | 8 | 8 | 8 | 7 | 5 | 5 |

Fastest speed in % per movement ("no": not even at 10%):

| movement | HTD-45H | LX-15D | SC15 | HX-30HM | HTD-30H | ST3215-HS | CF12-6 | HTD-85H | HTS-30HS | HX8-U45H-M | HL3950 | HL3960 | ST3025 | EduLite 05 | DM-J3507 | Makiina 38:1 | AK40-10 | GIM6010-8 | AX-18A | RS05 | ST3025BL (fast) | RS00 | GIM4305-10 | RS01 | GIM4315-8 | HX8-R28H-M | GIM3510-8 | GIM4310-10 | DM-J4310P | OCS-851BLA |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| knuckle walk | 10 | no | no | no | no | no | no | 10 | no | 30 | 20 | 20 | 30 | 130 | 60 | 70 | 110 | 130 | no | 130 | no | 130 | 70 | 130 | 130 | no | 130 | 130 | 130 | 50 |
| arm hang | 100 | 90 | 110 | 100 | 110 | 110 | 110 | 80 | 110 | 110 | 110 | 110 | 110 | 110 | 110 | 110 | 110 | 130 | 110 | 130 | 110 | 130 | 130 | 130 | 130 | 110 | 130 | 110 | 130 | 110 |
| carry walk | no | no | no | no | no | no | no | 10 | no | no | 10 | 10 | no | 80 | no | 30 | no | 110 | no | 80 | no | 100 | no | 130 | 130 | no | 90 | 40 | 130 | 20 |
| chest beat | no | no | no | no | no | no | no | 30 | no | no | 10 | 30 | 20 | 60 | 20 | 90 | 40 | 90 | no | 60 | no | 90 | 40 | 100 | 110 | no | 70 | 70 | 90 | 60 |
| climb | 20 | 10 | 20 | 20 | 30 | 40 | 50 | 20 | 40 | 40 | 30 | 20 | 30 | 130 | 110 | 50 | 120 | 130 | 40 | 130 | 60 | 130 | 120 | 130 | 130 | 60 | 130 | 110 | 130 | 40 |
| climb down | 20 | 10 | 30 | 20 | 40 | 40 | 60 | 10 | 50 | 40 | 40 | 30 | 40 | 120 | 100 | 60 | 110 | 130 | 50 | 130 | 60 | 130 | 120 | 130 | 130 | 70 | 130 | 120 | 130 | 50 |
| drink | 100 | 80 | 110 | 100 | 130 | 130 | 130 | 90 | 130 | 130 | 130 | 110 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 |
| forage | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 |
| gallop | no | no | no | no | no | no | no | no | no | no | no | no | no | 20 | no | no | no | 70 | no | no | no | 80 | no | 80 | 100 | no | 20 | 40 | 100 | no |
| look around | no | no | no | no | no | no | no | 30 | no | no | 10 | 30 | 20 | 70 | 20 | 120 | 50 | 100 | no | 60 | no | 100 | 40 | 100 | 100 | no | 70 | 70 | 100 | 60 |
| reach up | no | no | no | no | no | no | no | 30 | no | no | 10 | 30 | 20 | 70 | 20 | 100 | 50 | 120 | no | 60 | no | 120 | 40 | 130 | 130 | no | 70 | 70 | 120 | 50 |
| sit beg | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 |
| sit down | 40 | no | no | no | no | no | no | 40 | no | 60 | 60 | 50 | 50 | 130 | 60 | 120 | 110 | 130 | no | 110 | no | 130 | 80 | 130 | 130 | no | 130 | 130 | 130 | 100 |
| sit eat | 100 | 70 | 80 | 90 | 100 | 80 | 80 | 90 | 110 | 110 | 120 | 120 | 110 | 130 | 120 | 130 | 120 | 130 | 80 | 130 | 90 | 130 | 120 | 130 | 130 | 110 | 130 | 130 | 130 | 130 |
| sit scratch | 110 | 70 | 80 | 100 | 110 | 90 | 80 | 90 | 110 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 90 | 130 | 100 | 130 | 130 | 130 | 130 | 110 | 130 | 130 | 130 | 130 |
| squat jump | 10 | no | no | 10 | 20 | 10 | no | 10 | 20 | 20 | 10 | 10 | 20 | 60 | 40 | 30 | 60 | 60 | no | 60 | no | 60 | 60 | 80 | 80 | 30 | 60 | 50 | 80 | 20 |
| swagger | 10 | no | no | no | no | no | no | 30 | no | no | 10 | 30 | 10 | 70 | 20 | 120 | 40 | 110 | no | 60 | no | 110 | 30 | 130 | 120 | no | 80 | 80 | 110 | 50 |
| swing along | 80 | no | 80 | 70 | 90 | 90 | 110 | no | 110 | 100 | 90 | 80 | 90 | 130 | 130 | 110 | 130 | 130 | 110 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 110 |
| upright walk | no | no | no | no | no | no | no | no | no | no | no | no | no | 50 | no | 50 | 30 | 70 | no | 50 | no | 100 | 30 | 100 | 100 | no | 50 | 70 | 90 | no |

## Arms

The motor sits on all 8 arm joints, today's motors on the legs.

| motor | weight | price | torque | speed | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% | 110% | 120% | 130% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HTD-45H | 64 g | $13 | 4.4 N m | 6 rad/s | 16 | 9 | 7 | 4 | 4 | 3 | 3 | 2 | 1 | 1 | 1 | 1 | 0 |
| HTS-21H | 60 g | $16 | 2.1 N m | 7 rad/s | 14 | 7 | 5 | 4 | 4 | 3 | 3 | 1 | 1 | 1 | 1 | 1 | 1 |
| LX-15D | 43 g | $17 | 1.7 N m | 5 rad/s | 12 | 5 | 4 | 4 | 3 | 1 | 1 | 1 | 1 | 1 | 0 | 0 | 0 |
| SC15 | 70 g | $18 | 1.5 N m | 7 rad/s | 14 | 10 | 6 | 4 | 4 | 4 | 2 | 1 | 1 | 1 | 1 | 1 | 1 |
| HTD-30H | 63 g | $20 | 2.6 N m | 8 rad/s | 14 | 12 | 8 | 7 | 5 | 4 | 4 | 3 | 3 | 2 | 1 | 1 | 1 |
| CF12-6 | 21 g | $22 | 1.5 N m | 12 rad/s | 14 | 13 | 11 | 10 | 8 | 6 | 5 | 4 | 4 | 4 | 3 | 3 | 2 |
| HTD-85H | 153 g | $46 | 8.3 N m | 5 rad/s | 17 | 7 | 4 | 4 | 3 | 2 | 2 | 1 | 1 | 1 | 0 | 0 | 0 |
| HX8-U45H-M | 78 g | $49 | 4.1 N m | 9 rad/s | 16 | 15 | 12 | 8 | 6 | 4 | 4 | 4 | 3 | 3 | 2 | 2 | 2 |
| HL3960 | 103 g | $77 | 6.1 N m | 6 rad/s | 17 | 10 | 7 | 5 | 4 | 3 | 3 | 2 | 2 | 1 | 1 | 1 | 1 |
| EduLite 05 | 242 g | $80 | 6.0 N m | 45 rad/s | 16 | 16 | 16 | 16 | 16 | 16 | 14 | 12 | 10 | 9 | 7 | 6 | 5 |
| DM-J3507 | 150 g | $89 | 3.0 N m | 48 rad/s | 14 | 14 | 14 | 14 | 14 | 13 | 13 | 12 | 11 | 8 | 7 | 6 | 5 |
| Makiina 38:1 | 240 g | $90 | 22.0 N m | 12 rad/s | 19 | 17 | 15 | 13 | 10 | 8 | 7 | 4 | 4 | 4 | 4 | 3 | 3 |
| AK40-10 | 185 g | $100 | 4.1 N m | 46 rad/s | 14 | 14 | 14 | 14 | 14 | 13 | 13 | 12 | 11 | 9 | 7 | 6 | 5 |
| GIM6010-8 | 388 g | $105 | 11.0 N m | 44 rad/s | 19 | 19 | 19 | 19 | 19 | 19 | 17 | 17 | 15 | 13 | 11 | 8 | 6 |
| RS05 | 191 g | $110 | 5.5 N m | 50 rad/s | 16 | 16 | 16 | 16 | 16 | 16 | 15 | 14 | 14 | 11 | 9 | 7 | 6 |
| ST3025BL (fast) | 89 g | $110 | 1.8 N m | 16 rad/s | 14 | 14 | 13 | 13 | 11 | 7 | 6 | 5 | 5 | 4 | 4 | 4 | 4 |
| AK45-10 | 262 g | $120 | 7.0 N m | 19 rad/s | 18 | 18 | 17 | 15 | 14 | 14 | 13 | 7 | 6 | 5 | 5 | 4 | 4 |
| RS00 | 310 g | $125 | 14.0 N m | 33 rad/s | 19 | 19 | 19 | 19 | 19 | 18 | 16 | 16 | 14 | 12 | 10 | 8 | 5 |
| GIM4305-10 | 150 g | $128 | 3.8 N m | 42 rad/s | 14 | 14 | 14 | 14 | 14 | 14 | 13 | 13 | 13 | 12 | 9 | 7 | 6 |
| SM-8512 | 215 g | $131 | 7.7 N m | 6 rad/s | 18 | 9 | 7 | 4 | 4 | 3 | 3 | 2 | 1 | 1 | 1 | 1 | 1 |
| GIM4315-8 | 372 g | $136 | 14.2 N m | 42 rad/s | 19 | 19 | 19 | 19 | 19 | 19 | 18 | 18 | 18 | 16 | 15 | 13 | 11 |
| GIM3510-8 | 260 g | $146 | 6.3 N m | 62 rad/s | 16 | 16 | 16 | 16 | 16 | 16 | 16 | 13 | 13 | 13 | 11 | 9 | 6 |
| GIM4310-10 | 227 g | $147 | 8.0 N m | 22 rad/s | 19 | 19 | 18 | 18 | 17 | 15 | 15 | 14 | 12 | 8 | 6 | 5 | 5 |
| DM-J4310P | 325 g | $155 | 12.5 N m | 47 rad/s | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 18 | 17 | 16 | 13 | 12 | 9 |
| OCS-751BLA | 88 g | $155 | 7.4 N m | 10 rad/s | 18 | 17 | 14 | 9 | 7 | 5 | 4 | 4 | 3 | 3 | 3 | 3 | 2 |

| movement | HTD-45H | HTS-21H | LX-15D | SC15 | HTD-30H | CF12-6 | HTD-85H | HX8-U45H-M | HL3960 | EduLite 05 | DM-J3507 | Makiina 38:1 | AK40-10 | GIM6010-8 | RS05 | ST3025BL (fast) | AK45-10 | RS00 | GIM4305-10 | SM-8512 | GIM4315-8 | GIM3510-8 | GIM4310-10 | DM-J4310P | OCS-751BLA |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| knuckle walk | 10 | 10 | 10 | 20 | 20 | 40 | 10 | 30 | 10 | 80 | 90 | 40 | 90 | 90 | 90 | 50 | 70 | 80 | 100 | 10 | 130 | 110 | 100 | 110 | 30 |
| arm hang | no | no | no | no | no | no | 10 | no | no | no | no | 40 | no | 80 | no | no | 30 | 80 | no | 10 | 90 | no | 70 | 90 | 30 |
| carry walk | 10 | 10 | no | 10 | 10 | 10 | no | 10 | 10 | 110 | 110 | 10 | 110 | 130 | 130 | 40 | 70 | 110 | 130 | 10 | 130 | 130 | 90 | 130 | 10 |
| chest beat | 10 | 10 | 10 | 10 | 20 | 20 | 10 | 20 | 10 | 70 | 70 | 30 | 70 | 90 | 90 | 40 | 40 | 60 | 90 | 10 | 110 | 100 | 50 | 100 | 20 |
| climb | 20 | no | no | no | no | no | 20 | 20 | 20 | 70 | no | 50 | no | 120 | 90 | no | 70 | 120 | no | 20 | 130 | 70 | 80 | 130 | 40 |
| climb down | 30 | no | no | no | no | no | 20 | 40 | 40 | 60 | no | 70 | no | 80 | 70 | no | 70 | 100 | no | 30 | 110 | 70 | 90 | 100 | 60 |
| drink | 80 | 70 | 50 | 60 | 100 | 120 | 70 | 130 | 90 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 80 | 130 | 130 | 130 | 130 | 130 |
| forage | 70 | 70 | 50 | 70 | 90 | 130 | 50 | 100 | 70 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 70 | 130 | 130 | 130 | 130 | 120 |
| gallop | no | no | no | no | no | no | no | no | no | no | no | 10 | no | 110 | no | no | no | 50 | no | no | 130 | no | 20 | 130 | no |
| look around | 20 | 20 | 10 | 20 | 40 | 70 | 10 | 40 | 20 | 100 | 100 | 70 | 100 | 100 | 100 | 70 | 70 | 100 | 100 | 20 | 120 | 120 | 90 | 120 | 40 |
| reach up | 10 | 10 | 10 | 20 | 20 | 40 | 10 | 30 | 10 | 80 | 80 | 40 | 80 | 100 | 100 | 50 | 70 | 90 | 100 | 10 | 100 | 100 | 90 | 100 | 30 |
| sit beg | 120 | 130 | 100 | 130 | 130 | 130 | 100 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 130 |
| sit down | 30 | 20 | 10 | 30 | 30 | 50 | 10 | 30 | 30 | 120 | 120 | 50 | 120 | 120 | 120 | 50 | 80 | 120 | 120 | 30 | 120 | 120 | 100 | 120 | 30 |
| sit eat | 30 | 30 | 20 | 30 | 40 | 60 | 20 | 50 | 30 | 130 | 130 | 70 | 130 | 130 | 130 | 90 | 110 | 130 | 130 | 30 | 130 | 130 | 130 | 130 | 50 |
| sit scratch | 50 | 50 | 40 | 60 | 70 | 100 | 40 | 80 | 50 | 130 | 130 | 110 | 130 | 130 | 130 | 130 | 130 | 130 | 130 | 50 | 130 | 130 | 130 | 130 | 80 |
| squat jump | 10 | 10 | no | 10 | 10 | 20 | 10 | 20 | 10 | 60 | 50 | 20 | 50 | 60 | 60 | 20 | 30 | 60 | 60 | 10 | 60 | 70 | 40 | 70 | 20 |
| swagger | 10 | 10 | 10 | 20 | 20 | 30 | 10 | 30 | 20 | 90 | 90 | 30 | 90 | 110 | 110 | 50 | 60 | 120 | 110 | 10 | 130 | 120 | 80 | 130 | 30 |
| swing along | no | no | no | no | no | no | 10 | no | 10 | no | no | 20 | no | 60 | no | no | 20 | 90 | no | 10 | 90 | no | 50 | 80 | 20 |
| upright walk | 10 | 10 | 10 | 10 | 50 | 50 | 10 | 50 | 10 | 100 | 90 | 60 | 100 | 110 | 110 | 60 | 90 | 110 | 110 | 10 | 130 | 110 | 110 | 120 | 50 |

## Whole sets

Calculated with every motor's weight in its place. Movements reaching at least 30 / 50 / 80 / 100 / 130% speed; "legs and arms" needs both at once. The "cheapest" sets come from a search joint by joint over at most three kinds of motor per half; the search does not see the weight of the other joints' motors, so they are good sets, not proven cheapest ones.

| set | body | legs + arms | legs 30/50/80/100/130% | arms | legs and arms |
|---|---|---|---|---|---|
| today | 4.5 kg | $691 + 513 | 10 / 7 / 7 / 6 / 4 | 7 / 4 / 3 / 2 / 1 | 7 / 4 / 3 / 2 / 1 |
| Cheapest for everything at 50% | 6.9 kg | $865 + 770 | 17 / 17 / 12 / 10 / 8 | 19 / 19 / 18 / 12 / 6 | 17 / 17 / 12 / 8 / 5 |
| Cheapest for all but gallop and jump at 80% | 7.2 kg | $810 + 750 | 16 / 16 / 10 / 10 / 9 | 18 / 18 / 15 / 11 / 6 | 16 / 16 / 8 / 7 / 5 |
| Cheapest for calm on the ground at 50% | 5.4 kg | $537 + 376 | 13 / 11 / 8 / 7 / 5 | 14 / 13 / 8 / 5 / 2 | 9 / 7 / 4 / 2 / 2 |
| Cheapest for calm on the ground at 100% | 6.8 kg | $1114 + 607 | 17 / 15 / 12 / 9 / 6 | 14 / 14 / 14 / 12 / 8 | 13 / 11 / 10 / 7 / 5 |
| EduLite 05 everywhere | 7.6 kg | $960 + 640 | 16 / 11 / 10 / 10 / 6 | 14 / 14 / 12 / 9 / 5 | 12 / 7 / 6 / 5 / 4 |
| RS00 everywhere | 9.0 kg | $1500 + 1000 | 19 / 19 / 13 / 11 / 11 | 19 / 19 / 15 / 11 / 5 | 19 / 19 / 12 / 7 / 5 |
| EduLite 05 on pitch joints, knee and elbow, ST3215 on the rest | 5.7 kg | $604 + 403 | 15 / 9 / 8 / 7 / 5 | 13 / 12 / 8 / 4 / 2 | 11 / 7 / 4 / 2 / 2 |
| EduLite 05 on pitch joints, knee and elbow, STS3250 on the rest | 5.9 kg | $865 + 577 | 15 / 13 / 9 / 7 / 5 | 16 / 13 / 12 / 8 / 2 | 13 / 9 / 7 / 3 / 2 |
| EduLite 05 on pitch joints, knee and elbow, Makiina shoulder roll, STS3250 on the rest | 6.3 kg | $865 + 628 | 13 / 13 / 9 / 7 / 4 | 17 / 16 / 12 / 9 / 3 | 12 / 11 / 7 / 4 / 3 |
| RS00 leg pitch joints and knee, EduLite 05 shoulder pitch and elbow, STS3250 on the rest | 6.4 kg | $1135 + 577 | 17 / 17 / 10 / 9 / 6 | 15 / 13 / 12 / 8 / 2 | 14 / 12 / 7 / 4 / 2 |
| Bus servos only: ST3215-HS and STS3250 | 4.0 kg | $509 + 165 | 9 / 7 / 7 / 6 / 3 | 11 / 6 / 3 / 2 / 1 | 6 / 5 / 3 / 2 / 1 |
| 2 groups: RS00 benders, Makiina turners | 8.3 kg | $1290 + 860 | 19 / 19 / 13 / 12 / 11 | 19 / 19 / 16 / 11 / 5 | 19 / 19 / 13 / 8 / 5 |
| 2 groups: GIM4315-8 benders, Makiina turners | 8.9 kg | $1355 + 903 | 19 / 19 / 14 / 13 / 12 | 19 / 19 / 18 / 15 / 10 | 19 / 19 / 14 / 10 / 8 |
| 3 groups: RS00 benders, Makiina loaded turners, HX8-U45H-M at hip roll and ankle roll | 7.6 kg | $1127 + 860 | 19 / 19 / 12 / 10 / 9 | 19 / 19 / 16 / 11 / 5 | 19 / 19 / 11 / 7 / 5 |
| 4 groups: the same, EduLite 05 at ankle pitch and elbow | 7.4 kg | $1037 + 770 | 19 / 19 / 11 / 11 / 9 | 19 / 19 / 17 / 11 / 6 | 19 / 19 / 10 / 7 / 5 |
| By body half: RS00 legs, EduLite 05 arms | 8.4 kg | $1500 + 640 | 19 / 19 / 15 / 12 / 11 | 14 / 14 / 12 / 9 / 5 | 14 / 14 / 10 / 7 / 5 |
- today: hip yaw ST3215, hip pitch ST3025, hip roll STS3250, knee ST3025, ankle pitch ST3025, ankle roll ST3215, shoulder pitch STS3250, shoulder roll STS3250, shoulder yaw STS3250, elbow STS3250
- Cheapest for everything at 50%: hip yaw HX8-U45H-M, hip pitch RS00, hip roll HX8-U45H-M, knee EduLite 05, ankle pitch EduLite 05, ankle roll HX8-U45H-M, shoulder pitch RS00, shoulder roll Makiina 38:1, shoulder yaw Makiina 38:1, elbow EduLite 05
- Cheapest for all but gallop and jump at 80%: hip yaw EduLite 05, hip pitch RS00, hip roll HTD-30H, knee EduLite 05, ankle pitch EduLite 05, ankle roll HTD-30H, shoulder pitch RS00, shoulder roll Makiina 38:1, shoulder yaw EduLite 05, elbow EduLite 05
- Cheapest for calm on the ground at 50%: hip yaw HX-30HM, hip pitch EduLite 05, hip roll HX-30HM, knee EduLite 05, ankle pitch HX8-U45H-M, ankle roll HX-30HM, shoulder pitch EduLite 05, shoulder roll HTS-16L, shoulder yaw HTS-16L, elbow EduLite 05
- Cheapest for calm on the ground at 100%: hip yaw HL3960, hip pitch GIM4315-8, hip roll HX-35HM, knee GIM4315-8, ankle pitch GIM4315-8, ankle roll HX-35HM, shoulder pitch GIM4315-8, shoulder roll HTD-30H, shoulder yaw HTD-30H, elbow GIM4305-10
- EduLite 05 everywhere: hip yaw EduLite 05, hip pitch EduLite 05, hip roll EduLite 05, knee EduLite 05, ankle pitch EduLite 05, ankle roll EduLite 05, shoulder pitch EduLite 05, shoulder roll EduLite 05, shoulder yaw EduLite 05, elbow EduLite 05
- RS00 everywhere: hip yaw RS00, hip pitch RS00, hip roll RS00, knee RS00, ankle pitch RS00, ankle roll RS00, shoulder pitch RS00, shoulder roll RS00, shoulder yaw RS00, elbow RS00
- EduLite 05 on pitch joints, knee and elbow, ST3215 on the rest: hip yaw ST3215, hip pitch EduLite 05, hip roll ST3215, knee EduLite 05, ankle pitch EduLite 05, ankle roll ST3215, shoulder pitch EduLite 05, shoulder roll ST3215, shoulder yaw ST3215, elbow EduLite 05
- EduLite 05 on pitch joints, knee and elbow, STS3250 on the rest: hip yaw STS3250, hip pitch EduLite 05, hip roll STS3250, knee EduLite 05, ankle pitch EduLite 05, ankle roll STS3250, shoulder pitch EduLite 05, shoulder roll STS3250, shoulder yaw STS3250, elbow EduLite 05
- EduLite 05 on pitch joints, knee and elbow, Makiina shoulder roll, STS3250 on the rest: hip yaw STS3250, hip pitch EduLite 05, hip roll STS3250, knee EduLite 05, ankle pitch EduLite 05, ankle roll STS3250, shoulder pitch EduLite 05, shoulder roll Makiina 38:1, shoulder yaw STS3250, elbow EduLite 05
- RS00 leg pitch joints and knee, EduLite 05 shoulder pitch and elbow, STS3250 on the rest: hip yaw STS3250, hip pitch RS00, hip roll STS3250, knee RS00, ankle pitch RS00, ankle roll STS3250, shoulder pitch EduLite 05, shoulder roll STS3250, shoulder yaw STS3250, elbow EduLite 05
- Bus servos only: ST3215-HS and STS3250: hip yaw ST3215, hip pitch STS3250, hip roll ST3215, knee STS3250, ankle pitch STS3250, ankle roll ST3215, shoulder pitch ST3215-HS, shoulder roll ST3215, shoulder yaw ST3215, elbow ST3215-HS

- **Heat.** At exactly half speed, the $1,635 set covers 13 of 19 within rating instead of 17, RS00 everywhere 16 instead of 18, EduLite 05 everywhere 7. This compares RMS torque with the rated torque; real temperatures depend on cooling.
- **Supplies.** The $1,635 set needs 48 V for RS00 and EduLite 05, 24 V for the Makiina and nominally 11.1 V for the servos. Converters are not in price or weight.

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
- **Managed** means: on every joint of that half, at least 231 of 234 frames per side and ape meet the torque margin (98.7%, using the fourth-lowest margin rounded to three decimals). Driving torque falls linearly to zero at no-load speed. Braking allows standstill torque up to that speed. The count takes the fastest speed managed, so single slower steps can fail; the page shows each step.
- *True speed at robot size* (main): lengths shrink to the robot's 17.3 cm leg, time by the square root of that (equal Froude number): 1.8x faster than the ape, gorilla 2.0x. It is the main one because gravity
  does not shrink: only then does a small body fall, swing and jump as the ape does.
- *The ape's clock*, as the clips play: 55% (chimp), 56% (bonobo), 51% (gorilla) on the same scale. This is section 8's "never faster or slower". Flights and swings do not work there: a jump would hang in the air.
- **Voltages.** 12 V servos at the 11.1 V of a three-cell battery, all others at the voltage their maker rates them at.
- **Checks.** A still crouch by hand 0.927 N m at the knee, calculated 0.926; a swinging arm within 0.1%. The Makiina's own curve instead of the straight line changes it by at most two movements. Each 5 g mass bin uses the first motor’s weight for inverse dynamics. Full sets use individual weights.

## How sure this is

- **All motor figures are the makers' or sellers'.** None was measured here. The Hiwonder HTD-35H and HTD-45H claim 35 and 45 kg cm at the same current and speed, so one of them is wrong; they are in the tables but not in the sets. Rated torque of servos is taken as a third of standstill unless the maker says less.
- **Rotor inertia** of nearly all motors is estimated: the servos from the two that were identified (STS3215, ST3025), the Makiina guessed.
- **Prices** are the cheapest single offer found in October to December 2026, without shipping and tax; some come from one AliExpress listing. OCS-851, HL3955, ST3025BL, SM105B and STS3095 were read at [aifitlab](https://aifitlab.com/collections/feetech) on 2026-12-28; the Makiina at [makiina.com](https://makiina.com/actuator), which calls its figures preliminary.
  The STS3200 (18 N m, $260) is over the limit.
- **A 30% reserve for pushes and errors** costs EduLite 05 legs one movement at exactly half speed (17 to 16) and none of the RS00 legs' 19; at 100% RS00 legs drop from 16 to 12.
- **Bus servos follow positions, they do not take torque commands.** That matters for a springy, playful gait and is not in the counts.
- **Timing** is measured for the knuckle walk, upright walk, climbing up, the squat jump and the chest beat's rate; the other 14 movements are our assumption. The gallop's trunk path is invented.
- **Joint ranges**, whatever the motor: at true speed the hip folds past today's 85° stop in 31 of 32 motions, the knee past 95° in 24, the ankle past 25° in all.

## Every motor

Sorted by movements managed over all speeds. "Stopped by": the joint and what it lacks, for movements that never reach 100% or faster.

**Legs**

| motor | weight | price | torque | speed | supply | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% | 110% | 120% | 130% | at 100% stopped by |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GIM4315-8 | 372 g | $136 | 14.2 N m | 42 rad/s | 24 V | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 18 | 18 | 15 | 14 | 13 | ankle pitch speed 1 |
| RS02 | 405 g | $145 | 17.0 N m | 43 rad/s | 48 V | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 18 | 17 | 15 | 14 | 13 | ankle pitch speed 1, ankle pitch torque 1 |
| RS01 | 380 g | $130 | 17.0 N m | 33 rad/s | 36 V | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 17 | 17 | 14 | 14 | 14 | ankle pitch speed 1, ankle pitch torque 1 |
| DM-J4310P | 325 g | $155 | 12.5 N m | 47 rad/s | 48 V | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 18 | 16 | 14 | 13 | 12 | hip pitch torque 1, ankle pitch speed 1, hip pitch speed 1 |
| RS00 | 310 g | $125 | 14.0 N m | 33 rad/s | 48 V | 19 | 19 | 19 | 19 | 19 | 19 | 18 | 18 | 17 | 16 | 13 | 12 | 11 | hip pitch torque 1, ankle pitch speed 1, ankle pitch torque 1 |
| GIM6010-8 | 388 g | $105 | 11.0 N m | 44 rad/s | 24 V | 19 | 19 | 19 | 19 | 19 | 19 | 18 | 16 | 16 | 15 | 14 | 12 | 11 | hip pitch torque 2, ankle pitch speed 1, ankle pitch torque 1 |
| CyberGear | 317 g | $179 | 12.0 N m | 31 rad/s | 24 V | 19 | 19 | 19 | 19 | 19 | 19 | 18 | 17 | 15 | 13 | 13 | 11 | 9 | hip pitch torque 3, knee speed 1, ankle pitch speed 1 |
| GIM3510-8 | 260 g | $146 | 6.3 N m | 62 rad/s | 24 V | 19 | 19 | 18 | 18 | 18 | 17 | 16 | 13 | 12 | 11 | 11 | 11 | 11 | hip pitch torque 6, hip pitch speed 1, knee torque 1 |
| EduLite 05 | 242 g | $80 | 6.0 N m | 45 rad/s | 48 V | 19 | 19 | 18 | 18 | 18 | 17 | 15 | 12 | 11 | 11 | 11 | 10 | 9 | hip pitch torque 5, ankle pitch torque 2, knee speed 1 |
| GIM4310-10 | 227 g | $147 | 8.0 N m | 22 rad/s | 24 V | 19 | 19 | 19 | 19 | 17 | 16 | 16 | 12 | 11 | 11 | 11 | 9 | 8 | hip pitch torque 5, knee speed 3 |
| RS05 | 191 g | $110 | 5.5 N m | 50 rad/s | 48 V | 18 | 18 | 18 | 18 | 18 | 17 | 12 | 12 | 11 | 11 | 11 | 10 | 10 | hip pitch torque 7, ankle pitch torque 1 |
| DM-J4310 | 300 g | $116 | 7.0 N m | 21 rad/s | 24 V | 19 | 19 | 17 | 17 | 16 | 15 | 15 | 12 | 11 | 10 | 10 | 8 | 6 | hip pitch torque 5, knee speed 4 |
| Makiina 38:1 | 240 g | $90 | 22.0 N m | 12 rad/s | 24 V | 18 | 18 | 18 | 16 | 16 | 14 | 13 | 12 | 12 | 11 | 10 | 8 | 5 | hip pitch speed 5, knee speed 2, hip pitch torque 1 |
| AK45-10 | 262 g | $120 | 7.0 N m | 19 rad/s | 24 V | 19 | 19 | 18 | 17 | 16 | 15 | 15 | 11 | 10 | 10 | 9 | 6 | 6 | hip pitch torque 6, knee speed 2, hip pitch speed 1 |
| AK40-10 | 185 g | $100 | 4.1 N m | 46 rad/s | 24 V | 17 | 17 | 17 | 16 | 14 | 12 | 11 | 11 | 11 | 11 | 11 | 7 | 5 | hip pitch torque 7, ankle pitch torque 1 |
| GIM4305-10 | 150 g | $128 | 3.8 N m | 42 rad/s | 24 V | 17 | 17 | 17 | 15 | 12 | 12 | 11 | 10 | 9 | 9 | 9 | 9 | 6 | hip pitch torque 9, ankle pitch torque 1 |
| OCS-851BLA | 92 g | $155 | 8.3 N m | 10 rad/s | 16.8 V | 17 | 17 | 15 | 15 | 14 | 10 | 8 | 8 | 8 | 8 | 7 | 5 | 5 | hip pitch speed 6, hip pitch torque 5 |
| OCS-751BLA | 88 g | $155 | 7.4 N m | 10 rad/s | 8.4 V | 17 | 16 | 15 | 15 | 14 | 8 | 8 | 8 | 8 | 8 | 7 | 5 | 5 | hip pitch speed 6, hip pitch torque 5 |
| DM-J3507 | 150 g | $89 | 3.0 N m | 48 rad/s | 24 V | 16 | 16 | 12 | 12 | 11 | 11 | 9 | 9 | 9 | 9 | 8 | 6 | 5 | hip pitch torque 9, ankle pitch torque 1 |
| Axion R1 | 160 g | $193 | 3.0 N m | 34 rad/s | 24 V | 16 | 16 | 12 | 12 | 11 | 11 | 9 | 9 | 9 | 7 | 7 | 6 | 5 | hip pitch torque 8, ankle pitch torque 2, knee speed 1 |
| SM-70BL | 92 g | none found | 6.9 N m | 8 rad/s | 24 V | 17 | 16 | 15 | 14 | 11 | 8 | 8 | 8 | 7 | 6 | 6 | 5 | 5 | hip pitch speed 6, hip pitch torque 6, ankle pitch speed 1 |
| SM-80BL-C002 | 98 g | $186 | 8.3 N m | 7 rad/s | 24 V | 17 | 15 | 15 | 13 | 12 | 9 | 8 | 7 | 7 | 6 | 6 | 5 | 5 | hip pitch speed 7, hip pitch torque 5, ankle pitch speed 1 |
| SM105B | 200 g | $188 | 14.7 N m | 6 rad/s | 24 V | 17 | 15 | 14 | 12 | 12 | 9 | 8 | 7 | 6 | 6 | 6 | 5 | 4 | hip pitch torque 7, hip pitch speed 4, hip yaw speed 2 |
| SM8524BL | 215 g | $150 | 8.3 N m | 7 rad/s | 24 V | 17 | 15 | 15 | 12 | 12 | 8 | 7 | 7 | 7 | 6 | 6 | 5 | 4 | hip pitch torque 8, hip pitch speed 2, hip yaw speed 2 |
| RSBL35-24-HS | 190 g | $97 | 3.4 N m | 12 rad/s | 24 V | 16 | 16 | 16 | 11 | 10 | 7 | 7 | 7 | 7 | 7 | 7 | 4 | 4 | hip pitch torque 10, knee torque 2 |
| SM-105B | 200 g | $181 | 13.6 N m | 6 rad/s | 11.1 V | 17 | 15 | 13 | 12 | 12 | 8 | 7 | 7 | 6 | 6 | 6 | 4 | 4 | hip pitch torque 8, hip pitch speed 3, hip yaw speed 2 |
| SM160B | 211 g | none found | 15.7 N m | 6 rad/s | 24 V | 17 | 15 | 13 | 12 | 12 | 8 | 7 | 7 | 6 | 6 | 6 | 4 | 4 | hip pitch torque 8, hip pitch speed 3, hip yaw speed 2 |
| AK45-36 | 340 g | $150 | 24.0 N m | 5 rad/s | 24 V | 17 | 15 | 13 | 12 | 12 | 7 | 7 | 7 | 6 | 6 | 5 | 4 | 4 | hip pitch speed 10, hip yaw speed 2, hip pitch torque 1 |
| DM-J4340 | 362 g | $155 | 27.0 N m | 6 rad/s | 24 V | 17 | 15 | 13 | 12 | 12 | 7 | 7 | 7 | 6 | 6 | 5 | 4 | 4 | hip pitch speed 8, hip pitch torque 3, hip yaw speed 2 |
| OCS-451BLA | 77 g | none found | 4.4 N m | 10 rad/s | 8.4 V | 17 | 12 | 12 | 11 | 10 | 8 | 7 | 7 | 7 | 7 | 7 | 5 | 4 | hip pitch torque 10, hip pitch speed 2 |
| SM-80BL | 98 g | $162 | 7.3 N m | 6 rad/s | 11.1 V | 17 | 15 | 13 | 12 | 8 | 8 | 7 | 7 | 6 | 6 | 6 | 4 | 4 | hip pitch torque 7, hip pitch speed 4, hip yaw speed 2 |
| HP8-U45-M | 73 g | none found | 4.4 N m | 9 rad/s | 7.4 V | 17 | 12 | 11 | 10 | 9 | 8 | 7 | 7 | 7 | 7 | 7 | 5 | 4 | hip pitch torque 10, hip pitch speed 2 |
| SM-8512 | 215 g | $131 | 7.7 N m | 6 rad/s | 11.1 V | 17 | 15 | 12 | 12 | 8 | 7 | 7 | 7 | 6 | 6 | 5 | 4 | 3 | hip pitch torque 9, hip yaw torque 2, hip pitch speed 2 |
| KRS-5034HV | 81 g | none found | 5.7 N m | 6 rad/s | 11.1 V | 17 | 15 | 12 | 8 | 8 | 8 | 7 | 7 | 6 | 6 | 6 | 5 | 3 | hip pitch torque 8, hip pitch speed 3, hip yaw speed 2 |
| HL3960 | 103 g | $77 | 6.1 N m | 6 rad/s | 11.1 V | 17 | 15 | 13 | 8 | 8 | 7 | 7 | 7 | 6 | 6 | 6 | 4 | 3 | hip pitch torque 8, hip pitch speed 3, hip yaw speed 2 |
| ST3025 | 124 g | $80 | 3.6 N m | 8 rad/s | 11.1 V | 16 | 15 | 11 | 9 | 8 | 7 | 7 | 7 | 7 | 6 | 6 | 4 | 4 | hip pitch torque 10, hip pitch speed 2, ankle pitch speed 1 |
| HL3950 | 74 g | $63 | 4.5 N m | 7 rad/s | 11.1 V | 17 | 11 | 10 | 9 | 8 | 8 | 7 | 7 | 7 | 6 | 6 | 5 | 4 | hip pitch torque 10, hip pitch speed 2, ankle pitch speed 1 |
| KRS-5053HV-HC | 86 g | none found | 3.8 N m | 10 rad/s | 11.1 V | 12 | 12 | 11 | 10 | 9 | 7 | 7 | 7 | 7 | 7 | 7 | 4 | 4 | hip pitch torque 10, hip pitch speed 2 |
| HX8-U45H-M | 78 g | $49 | 4.1 N m | 9 rad/s | 11.1 V | 12 | 12 | 11 | 10 | 8 | 8 | 7 | 7 | 7 | 7 | 6 | 4 | 4 | hip pitch torque 10, hip pitch speed 2 |
| SM45BL | 100 g | $153 | 4.4 N m | 7 rad/s | 24 V | 15 | 11 | 11 | 9 | 8 | 8 | 7 | 7 | 7 | 6 | 6 | 4 | 4 | hip pitch torque 10, hip pitch speed 2, ankle pitch speed 1 |
| PMX-SCR-9204HV | 112 g | none found | 9.0 N m | 5 rad/s | 11.1 V | 17 | 15 | 12 | 9 | 7 | 7 | 7 | 6 | 6 | 5 | 4 | 4 | 4 | hip pitch torque 7, hip pitch speed 4, hip yaw speed 2 |
| HX8-R28H-M | 96 g | $139 | 2.5 N m | 14 rad/s | 11.1 V | 10 | 10 | 10 | 9 | 9 | 9 | 8 | 7 | 7 | 7 | 7 | 4 | 4 | hip pitch torque 7, knee torque 4, hip pitch speed 1 |
| KRS-6003R2HV | 103 g | none found | 6.6 N m | 5 rad/s | 11.1 V | 17 | 15 | 11 | 8 | 7 | 7 | 7 | 6 | 6 | 5 | 5 | 4 | 3 | hip pitch torque 8, hip pitch speed 3, hip yaw speed 2 |
| KRS-9004HV | 104 g | none found | 8.9 N m | 5 rad/s | 11.1 V | 17 | 14 | 12 | 9 | 7 | 7 | 7 | 6 | 5 | 5 | 4 | 4 | 4 | hip pitch torque 8, hip pitch speed 3, hip yaw speed 2 |
| HX8-U50H-M | 86 g | $120 | 4.5 N m | 6 rad/s | 11.1 V | 16 | 11 | 10 | 8 | 8 | 8 | 7 | 7 | 6 | 6 | 6 | 4 | 3 | hip pitch torque 9, hip pitch speed 2, hip yaw speed 2 |
| HX8-U26H-M | 78 g | none found | 2.4 N m | 14 rad/s | 11.1 V | 10 | 10 | 9 | 9 | 9 | 9 | 8 | 7 | 7 | 7 | 6 | 4 | 4 | hip pitch torque 7, knee torque 4, hip pitch speed 1 |
| B3M-SC-1170-A | 105 g | none found | 7.0 N m | 5 rad/s | 11.1 V | 17 | 14 | 11 | 8 | 7 | 7 | 7 | 6 | 5 | 5 | 4 | 4 | 4 | hip pitch torque 8, hip pitch speed 3, hip yaw speed 2 |
| SM-2930 | 106 g | none found | 2.9 N m | 13 rad/s | 24 V | 12 | 12 | 11 | 9 | 7 | 7 | 7 | 7 | 7 | 6 | 6 | 3 | 3 | hip pitch torque 10, knee torque 2, hip pitch speed 1 |
| HL3955 | 85 g | $90 | 5.0 N m | 5 rad/s | 11.1 V | 16 | 11 | 8 | 8 | 8 | 7 | 7 | 7 | 6 | 6 | 5 | 4 | 3 | hip pitch torque 9, hip pitch speed 2, hip yaw speed 2 |
| STS3250 | 74 g | $64 | 4.5 N m | 7 rad/s | 11.1 V | 17 | 11 | 9 | 8 | 7 | 7 | 7 | 7 | 6 | 6 | 4 | 3 | 3 | hip pitch torque 12, ankle pitch speed 1 |
| SM-24BL | 90 g | none found | 2.4 N m | 13 rad/s | 24 V | 10 | 10 | 9 | 9 | 9 | 8 | 7 | 7 | 7 | 7 | 6 | 3 | 3 | hip pitch torque 9, knee torque 2, hip pitch speed 1 |
| HTS-30HS | 64 g | $46 | 2.7 N m | 10 rad/s | 11.1 V | 10 | 10 | 9 | 9 | 8 | 7 | 7 | 7 | 7 | 7 | 7 | 3 | 3 | hip pitch torque 10, hip pitch speed 2 |
| FUTABA-RS406CB | 67 g | none found | 2.7 N m | 10 rad/s | 11.1 V | 10 | 10 | 9 | 9 | 8 | 7 | 7 | 7 | 7 | 7 | 7 | 3 | 3 | hip pitch torque 11, hip pitch speed 1 |
| HL3935 | 85 g | $68 | 3.2 N m | 8 rad/s | 11.1 V | 11 | 11 | 10 | 8 | 7 | 7 | 7 | 7 | 7 | 6 | 6 | 4 | 3 | hip pitch torque 11, hip pitch speed 1, ankle pitch speed 1 |
| ST3025BL (fast) | 89 g | $110 | 1.8 N m | 16 rad/s | 11.1 V | 9 | 9 | 9 | 9 | 9 | 9 | 7 | 7 | 7 | 6 | 5 | 4 | 4 | hip pitch torque 10, knee torque 3 |
| KRS-4033HV | 61 g | none found | 3.0 N m | 9 rad/s | 11.1 V | 10 | 10 | 9 | 9 | 7 | 7 | 7 | 7 | 7 | 7 | 6 | 4 | 3 | hip pitch torque 10, hip pitch speed 2 |
| ST5420 | 66 g | none found | 2.5 N m | 9 rad/s | 7.4 V | 10 | 10 | 9 | 9 | 8 | 7 | 7 | 7 | 7 | 7 | 6 | 3 | 3 | hip pitch torque 11, hip pitch speed 1 |
| FUTABA-RS405CB | 67 g | none found | 4.7 N m | 5 rad/s | 11.1 V | 16 | 10 | 8 | 8 | 7 | 7 | 7 | 6 | 6 | 5 | 5 | 4 | 3 | hip pitch torque 9, hip pitch speed 2, hip yaw speed 2 |
| HERKULEX-DRS-0401 | 123 g | none found | 3.9 N m | 5 rad/s | 11.1 V | 16 | 13 | 8 | 8 | 7 | 7 | 7 | 6 | 6 | 5 | 4 | 3 | 2 | hip pitch torque 10, hip yaw speed 2, knee speed 1 |
| KRS-4034HV | 61 g | none found | 4.1 N m | 6 rad/s | 11.1 V | 12 | 10 | 9 | 8 | 7 | 7 | 7 | 7 | 6 | 6 | 6 | 3 | 3 | hip pitch torque 10, hip yaw speed 2, hip pitch speed 1 |
| SM-40BL | 100 g | $90 | 3.6 N m | 6 rad/s | 11.1 V | 12 | 11 | 9 | 8 | 7 | 7 | 7 | 7 | 6 | 6 | 6 | 3 | 2 | hip pitch torque 10, hip yaw speed 2, hip pitch speed 1 |
| HTD-30H | 63 g | $20 | 2.6 N m | 8 rad/s | 11.1 V | 10 | 10 | 9 | 8 | 7 | 7 | 7 | 7 | 7 | 6 | 5 | 3 | 3 | hip pitch torque 11, hip pitch speed 1, ankle pitch speed 1 |
| B3M-SC-1040-A | 82 g | none found | 4.3 N m | 5 rad/s | 11.1 V | 12 | 10 | 8 | 8 | 7 | 7 | 7 | 7 | 6 | 6 | 5 | 3 | 3 | hip pitch torque 9, hip pitch speed 2, hip yaw speed 2 |
| SM-30BL | 102 g | $73 | 2.7 N m | 7 rad/s | 11.1 V | 11 | 10 | 9 | 7 | 7 | 7 | 7 | 7 | 7 | 6 | 5 | 3 | 3 | hip pitch torque 12, ankle pitch speed 1 |
| SM2912 | 102 g | $114 | 2.0 N m | 11 rad/s | 11.1 V | 10 | 9 | 9 | 9 | 7 | 7 | 7 | 7 | 7 | 6 | 5 | 3 | 3 | hip pitch torque 13 |
| CF12-6 | 21 g | $22 | 1.5 N m | 12 rad/s | 7.4 V | 9 | 9 | 9 | 9 | 9 | 8 | 7 | 7 | 5 | 5 | 5 | 3 | 3 | hip pitch torque 10, knee torque 2, hip pitch speed 2 |
| KRS-2572R2HV | 48 g | none found | 2.5 N m | 8 rad/s | 11.1 V | 10 | 10 | 9 | 8 | 7 | 7 | 7 | 7 | 7 | 5 | 5 | 3 | 3 | hip pitch torque 10, hip pitch speed 3, ankle pitch speed 1 |
| AX-18A | 56 g | $110 | 1.7 N m | 9 rad/s | 11.1 V | 9 | 9 | 9 | 9 | 8 | 7 | 7 | 7 | 6 | 5 | 5 | 3 | 3 | hip pitch torque 13, hip pitch speed 1 |
| HTD-45H | 64 g | $13 | 4.4 N m | 6 rad/s | 11.1 V | 13 | 10 | 8 | 8 | 7 | 7 | 7 | 7 | 6 | 6 | 3 | 2 | 2 | hip pitch torque 11, hip yaw torque 2 |
| XC430-W150 | 65 g | $120 | 1.5 N m | 10 rad/s | 11.1 V | 9 | 9 | 9 | 9 | 7 | 7 | 7 | 7 | 6 | 5 | 5 | 3 | 3 | hip pitch torque 14 |
| HP6-U15H-M | 42 g | none found | 1.4 N m | 10 rad/s | 11.1 V | 9 | 9 | 9 | 9 | 7 | 7 | 7 | 7 | 5 | 5 | 5 | 3 | 3 | hip pitch torque 14 |
| ST3215-HS | 55 g | $21 | 1.8 N m | 10 rad/s | 11.1 V | 10 | 9 | 9 | 9 | 7 | 7 | 7 | 7 | 6 | 4 | 4 | 3 | 3 | hip pitch torque 14, hip pitch speed 1 |
| HERKULEX-DRS-0201 | 60 g | $170 | 2.4 N m | 7 rad/s | 7.4 V | 10 | 9 | 9 | 7 | 7 | 7 | 7 | 7 | 7 | 5 | 4 | 3 | 3 | hip pitch torque 12, hip pitch speed 1, ankle pitch speed 1 |
| ST3046 | 89 g | none found | 3.9 N m | 5 rad/s | 7.4 V | 12 | 10 | 8 | 8 | 7 | 7 | 7 | 6 | 6 | 5 | 4 | 3 | 2 | hip pitch torque 10, hip yaw speed 2, knee speed 1 |
| SC4000 | 70 g | none found | 3.8 N m | 7 rad/s | 6 V | 11 | 10 | 8 | 8 | 7 | 7 | 7 | 7 | 6 | 5 | 4 | 2 | 2 | hip pitch torque 11, hip yaw torque 2, hip pitch speed 1 |
| RP6-U18H-M | 45 g | none found | 1.6 N m | 8 rad/s | 11.1 V | 9 | 9 | 9 | 8 | 7 | 7 | 7 | 7 | 6 | 4 | 4 | 3 | 3 | hip pitch torque 13, hip pitch speed 1, ankle pitch speed 1 |
| HL3620 | 62 g | none found | 2.5 N m | 8 rad/s | 8.4 V | 10 | 9 | 8 | 7 | 7 | 7 | 7 | 7 | 7 | 5 | 3 | 3 | 3 | hip pitch torque 13, ankle pitch speed 1 |
| KPOWER-RC40R | 80 g | none found | 4.1 N m | 5 rad/s | 11.1 V | 12 | 10 | 8 | 8 | 7 | 7 | 7 | 6 | 5 | 5 | 3 | 3 | 2 | hip pitch torque 9, hip pitch speed 2, hip yaw speed 2 |
| HTD-85H | 153 g | $46 | 8.3 N m | 5 rad/s | 11.1 V | 16 | 12 | 11 | 7 | 6 | 6 | 6 | 6 | 5 | 2 | 2 | 2 | 2 | hip pitch torque 12, hip yaw torque 2, knee torque 1 |
| LSS-HT1 | 63 g | $114 | 2.6 N m | 6 rad/s | 11.1 V | 10 | 9 | 8 | 7 | 7 | 7 | 7 | 7 | 6 | 6 | 4 | 2 | 2 | hip pitch torque 10, hip yaw speed 2, hip pitch speed 1 |
| HTD-35H | 64 g | $12 | 3.4 N m | 6 rad/s | 11.1 V | 11 | 10 | 8 | 7 | 7 | 7 | 7 | 7 | 6 | 5 | 2 | 2 | 2 | hip pitch torque 12, hip yaw torque 2 |
| B3M-SB-1040-A | 88 g | none found | 3.8 N m | 4 rad/s | 11.1 V | 12 | 10 | 8 | 7 | 7 | 7 | 7 | 6 | 5 | 5 | 3 | 2 | 2 | hip pitch torque 9, hip yaw speed 3, knee speed 1 |
| DSPOWER-DS-R006 | 165 g | none found | 5.4 N m | 4 rad/s | 11.1 V | 15 | 12 | 8 | 6 | 6 | 6 | 6 | 5 | 5 | 5 | 3 | 2 | 2 | hip pitch torque 10, hip yaw torque 3, knee speed 1 |
| LX-16A | 54 g | $36 | 2.0 N m | 7 rad/s | 7.4 V | 10 | 9 | 8 | 7 | 7 | 7 | 7 | 7 | 6 | 4 | 3 | 3 | 2 | hip pitch torque 14, ankle pitch speed 1 |
| XC430-W240 | 65 g | $120 | 1.8 N m | 7 rad/s | 11.1 V | 9 | 9 | 8 | 7 | 7 | 7 | 7 | 7 | 6 | 4 | 4 | 3 | 2 | hip pitch torque 12, hip yaw speed 2, ankle pitch speed 1 |
| ROBS-401 | 82 g | none found | 3.6 N m | 4 rad/s | 11.1 V | 11 | 10 | 8 | 7 | 7 | 7 | 7 | 6 | 5 | 5 | 3 | 2 | 2 | hip pitch torque 9, hip yaw speed 3, knee speed 1 |
| ST2000 | 63 g | none found | 2.4 N m | 7 rad/s | 8.4 V | 10 | 9 | 7 | 7 | 7 | 7 | 7 | 7 | 5 | 4 | 3 | 3 | 2 | hip pitch torque 14, ankle pitch speed 1 |
| SC1250 | 64 g | none found | 2.5 N m | 7 rad/s | 7.4 V | 10 | 9 | 7 | 7 | 7 | 7 | 7 | 7 | 5 | 4 | 3 | 3 | 2 | hip pitch torque 13, hip yaw torque 1, ankle pitch speed 1 |
| HX-30HM | 52 g | $20 | 2.9 N m | 6 rad/s | 11.1 V | 10 | 9 | 7 | 7 | 7 | 7 | 7 | 6 | 6 | 5 | 2 | 2 | 2 | hip pitch torque 12, hip yaw torque 2 |
| ST3215-C044 | 55 g | $20 | 1.6 N m | 9 rad/s | 7.4 V | 9 | 9 | 8 | 7 | 7 | 7 | 7 | 6 | 5 | 4 | 3 | 3 | 2 | hip pitch torque 15 |
| XYZROBOT-A1-16 | 60 g | none found | 2.3 N m | 7 rad/s | 11.1 V | 10 | 9 | 7 | 7 | 7 | 7 | 7 | 7 | 5 | 4 | 3 | 2 | 2 | hip pitch torque 12, hip yaw torque 2, ankle pitch speed 1 |
| SC15 | 70 g | $18 | 1.5 N m | 7 rad/s | 6 V | 9 | 9 | 8 | 7 | 7 | 7 | 7 | 7 | 4 | 4 | 4 | 2 | 2 | hip pitch torque 12, hip yaw torque 2, hip pitch speed 1 |
| HL3612 | 38 g | none found | 1.5 N m | 7 rad/s | 7.4 V | 9 | 9 | 7 | 7 | 7 | 7 | 7 | 6 | 5 | 4 | 3 | 3 | 2 | hip pitch torque 14, ankle pitch speed 1 |
| HTS-21H | 60 g | $16 | 2.1 N m | 7 rad/s | 11.1 V | 10 | 9 | 7 | 7 | 7 | 7 | 7 | 7 | 4 | 4 | 3 | 2 | 2 | hip pitch torque 13, hip yaw torque 2 |
| SM-85CL | 215 g | $128 | 7.7 N m | 4 rad/s | 11.1 V | 15 | 11 | 7 | 6 | 6 | 6 | 5 | 5 | 4 | 3 | 3 | 2 | 2 | hip pitch torque 8, hip yaw torque 4, hip pitch speed 2 |
| ST3020 | 62 g | $20 | 2.3 N m | 6 rad/s | 11.1 V | 10 | 9 | 7 | 7 | 7 | 7 | 7 | 6 | 4 | 4 | 2 | 2 | 2 | hip pitch torque 13, hip yaw torque 2 |
| XD430-T210-R | 85 g | none found | 2.3 N m | 5 rad/s | 11.1 V | 10 | 9 | 7 | 7 | 7 | 7 | 7 | 6 | 5 | 3 | 2 | 2 | 2 | hip pitch torque 11, hip yaw torque 2, hip pitch speed 2 |
| HL3625 | 55 g | $15 | 2.5 N m | 5 rad/s | 7.4 V | 10 | 9 | 7 | 7 | 7 | 7 | 7 | 6 | 4 | 3 | 2 | 2 | 2 | hip pitch torque 13, hip yaw torque 2, knee speed 1 |
| SM-60CL | 180 g | $127 | 5.4 N m | 3 rad/s | 11.1 V | 15 | 11 | 6 | 6 | 6 | 6 | 5 | 5 | 4 | 2 | 2 | 2 | 2 | hip pitch torque 8, hip yaw torque 5, hip pitch speed 2 |
| SC1500-C022 | 58 g | none found | 1.5 N m | 7 rad/s | 7.4 V | 9 | 9 | 7 | 7 | 7 | 7 | 7 | 5 | 4 | 2 | 2 | 2 | 2 | hip pitch torque 13, hip yaw torque 2, knee speed 1 |
| HX-35HM | 71 g | $36 | 3.4 N m | 6 rad/s | 11.1 V | 10 | 9 | 7 | 6 | 6 | 6 | 6 | 6 | 6 | 2 | 2 | 2 | 2 | hip pitch torque 12, knee speed 2, hip yaw torque 2 |
| HX-65HM | 144 g | $50 | 5.6 N m | 6 rad/s | 11.1 V | 15 | 12 | 7 | 5 | 5 | 5 | 5 | 5 | 3 | 2 | 2 | 2 | 2 | hip pitch torque 13, hip yaw torque 2, knee torque 1 |
| HTS-16L | 60 g | $14 | 1.6 N m | 7 rad/s | 7.4 V | 9 | 9 | 7 | 7 | 7 | 7 | 6 | 5 | 4 | 2 | 2 | 2 | 2 | hip pitch torque 13, hip yaw torque 2, knee speed 1 |
| SC4600-C005 | 88 g | none found | 4.0 N m | 5 rad/s | 7.4 V | 11 | 8 | 7 | 6 | 6 | 6 | 6 | 6 | 3 | 2 | 2 | 2 | 2 | hip pitch torque 13, hip yaw torque 2, knee torque 1 |
| SC4600 | 89 g | none found | 4.0 N m | 5 rad/s | 7.4 V | 11 | 8 | 7 | 6 | 6 | 6 | 6 | 6 | 2 | 2 | 2 | 2 | 2 | hip pitch torque 13, hip yaw torque 2, knee torque 1 |
| HX-20L | 54 g | $17 | 1.9 N m | 6 rad/s | 7.4 V | 9 | 8 | 6 | 6 | 6 | 6 | 6 | 5 | 4 | 2 | 2 | 2 | 2 | hip pitch torque 13, knee speed 2, hip yaw torque 2 |
| HTS-20H | 58 g | $23 | 2.0 N m | 6 rad/s | 11.1 V | 9 | 8 | 6 | 6 | 6 | 6 | 6 | 5 | 4 | 2 | 2 | 2 | 2 | hip pitch torque 13, knee speed 2, hip yaw torque 2 |
| HL3925 | 62 g | none found | 2.3 N m | 5 rad/s | 11.1 V | 9 | 8 | 6 | 6 | 6 | 6 | 6 | 5 | 4 | 2 | 2 | 2 | 2 | hip pitch torque 13, knee speed 2, hip yaw torque 2 |
| ST3035 | 62 g | $30 | 3.2 N m | 4 rad/s | 11.1 V | 9 | 6 | 6 | 6 | 6 | 6 | 6 | 6 | 4 | 2 | 2 | 2 | 2 | hip pitch torque 12, hip yaw torque 3, knee speed 2 |
| LX-225 | 63 g | $18 | 2.5 N m | 5 rad/s | 7.4 V | 9 | 7 | 6 | 6 | 6 | 6 | 6 | 5 | 4 | 2 | 2 | 2 | 2 | hip pitch torque 13, hip yaw torque 2, knee torque 1 |
| HA8-U25-M | 65 g | none found | 2.5 N m | 5 rad/s | 7.4 V | 9 | 7 | 6 | 6 | 6 | 6 | 6 | 5 | 4 | 2 | 2 | 2 | 2 | hip pitch torque 13, hip yaw torque 2, knee torque 1 |
| ST3095 | 194 g | $136 | 10.3 N m | 4 rad/s | 8.4 V | 15 | 11 | 6 | 5 | 5 | 5 | 4 | 2 | 2 | 2 | 2 | 2 | 2 | hip pitch torque 12, hip yaw torque 3, knee torque 2 |
| HA8-U25H-M | 65 g | $19 | 2.3 N m | 5 rad/s | 11.1 V | 9 | 7 | 6 | 6 | 6 | 6 | 6 | 5 | 3 | 2 | 2 | 2 | 2 | hip pitch torque 13, hip yaw torque 2, knee torque 1 |
| ST3215 | 55 g | $21 | 2.7 N m | 4 rad/s | 11.1 V | 9 | 6 | 6 | 6 | 6 | 6 | 6 | 5 | 3 | 2 | 2 | 2 | 2 | hip pitch torque 12, hip yaw torque 3, knee speed 2 |
| DSPOWER-DS-R003D | 68 g | $45 | 3.2 N m | 4 rad/s | 11.1 V | 10 | 6 | 6 | 6 | 6 | 6 | 6 | 5 | 2 | 2 | 2 | 2 | 2 | hip pitch torque 12, hip yaw torque 3, knee torque 1 |
| HA8-U35-M | 55 g | $35 | 3.4 N m | 4 rad/s | 7.4 V | 10 | 7 | 6 | 6 | 6 | 6 | 5 | 4 | 2 | 2 | 2 | 2 | 2 | hip pitch torque 10, hip yaw torque 5, ankle pitch speed 1 |
| LX-224 | 63 g | $16 | 2.0 N m | 5 rad/s | 7.4 V | 9 | 7 | 6 | 6 | 6 | 6 | 6 | 4 | 2 | 2 | 2 | 2 | 2 | hip pitch torque 13, hip yaw torque 2, knee torque 1 |
| LX-15D | 43 g | $17 | 1.7 N m | 5 rad/s | 7.4 V | 8 | 6 | 6 | 6 | 6 | 6 | 6 | 4 | 3 | 2 | 2 | 2 | 2 | hip pitch torque 13, hip yaw torque 2, knee torque 1 |
| AX-12A | 55 g | $50 | 1.4 N m | 6 rad/s | 11.1 V | 8 | 8 | 6 | 6 | 6 | 6 | 5 | 4 | 3 | 2 | 2 | 2 | 1 | hip pitch torque 13, hip yaw torque 2, knee torque 1 |
| XL430-W250-T | 57 g | $24 | 1.4 N m | 6 rad/s | 11.1 V | 8 | 8 | 6 | 6 | 6 | 6 | 5 | 4 | 3 | 2 | 2 | 2 | 1 | hip pitch torque 13, hip yaw torque 2, knee torque 1 |
| LX-824 | 57 g | $14 | 1.7 N m | 5 rad/s | 7.4 V | 8 | 7 | 6 | 6 | 6 | 6 | 5 | 4 | 2 | 2 | 2 | 2 | 2 | hip pitch torque 13, hip yaw torque 2, knee torque 1 |
| LX-824HV | 57 g | $24 | 1.7 N m | 5 rad/s | 11.1 V | 8 | 7 | 6 | 6 | 6 | 6 | 5 | 4 | 2 | 2 | 2 | 2 | 2 | hip pitch torque 13, hip yaw torque 2, knee torque 1 |
| HA8-U35H-M | 55 g | $21 | 3.2 N m | 3 rad/s | 11.1 V | 9 | 6 | 5 | 5 | 5 | 5 | 4 | 3 | 2 | 2 | 2 | 2 | 2 | hip pitch torque 9, hip yaw torque 6, ankle pitch speed 1 |
| ST3120 | 210 g | none found | 10.9 N m | 2 rad/s | 11.1 V | 12 | 5 | 5 | 5 | 4 | 4 | 4 | 3 | 2 | 2 | 2 | 2 | 2 | hip pitch torque 9, hip yaw torque 6, knee torque 1 |
| ROBS-201 | 82 g | none found | 2.3 N m | 4 rad/s | 11.1 V | 8 | 6 | 5 | 5 | 5 | 4 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | hip pitch torque 13, hip yaw torque 3, ankle pitch torque 1 |

**Arms**

| motor | weight | price | torque | speed | supply | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% | 110% | 120% | 130% | at 100% stopped by |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GIM4315-8 | 372 g | $136 | 14.2 N m | 42 rad/s | 24 V | 19 | 19 | 19 | 19 | 19 | 19 | 18 | 18 | 18 | 16 | 15 | 13 | 11 | shoulder roll torque 2, shoulder pitch torque 1 |
| DM-J4310P | 325 g | $155 | 12.5 N m | 47 rad/s | 48 V | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 18 | 17 | 16 | 13 | 12 | 9 | shoulder roll torque 2, shoulder pitch torque 1 |
| RS02 | 405 g | $145 | 17.0 N m | 43 rad/s | 48 V | 19 | 19 | 19 | 19 | 19 | 19 | 18 | 18 | 18 | 15 | 11 | 11 | 7 | shoulder roll torque 1, shoulder pitch speed 1, shoulder pitch torque 1 |
| RS01 | 380 g | $130 | 17.0 N m | 33 rad/s | 36 V | 19 | 19 | 19 | 19 | 19 | 19 | 17 | 17 | 17 | 13 | 10 | 10 | 5 | elbow speed 4, shoulder roll torque 1, shoulder pitch torque 1 |
| GIM6010-8 | 388 g | $105 | 11.0 N m | 44 rad/s | 24 V | 19 | 19 | 19 | 19 | 19 | 19 | 17 | 17 | 15 | 13 | 11 | 8 | 6 | shoulder roll torque 3, elbow speed 1, shoulder pitch speed 1 |
| RS00 | 310 g | $125 | 14.0 N m | 33 rad/s | 48 V | 19 | 19 | 19 | 19 | 19 | 18 | 16 | 16 | 14 | 12 | 10 | 8 | 5 | elbow speed 4, shoulder roll torque 1, shoulder pitch torque 1 |
| CyberGear | 317 g | $179 | 12.0 N m | 31 rad/s | 24 V | 19 | 19 | 19 | 19 | 19 | 16 | 16 | 16 | 13 | 10 | 8 | 6 | 5 | elbow speed 5, shoulder roll torque 2, shoulder pitch torque 1 |
| GIM3510-8 | 260 g | $146 | 6.3 N m | 62 rad/s | 24 V | 16 | 16 | 16 | 16 | 16 | 16 | 16 | 13 | 13 | 13 | 11 | 9 | 6 | shoulder roll torque 4, shoulder pitch speed 1, shoulder pitch torque 1 |
| RS05 | 191 g | $110 | 5.5 N m | 50 rad/s | 48 V | 16 | 16 | 16 | 16 | 16 | 16 | 15 | 14 | 14 | 11 | 9 | 7 | 6 | shoulder roll torque 4, shoulder pitch speed 2, elbow speed 1 |
| GIM4310-10 | 227 g | $147 | 8.0 N m | 22 rad/s | 24 V | 19 | 19 | 18 | 18 | 17 | 15 | 15 | 14 | 12 | 8 | 6 | 5 | 5 | shoulder pitch speed 5, elbow speed 4, shoulder roll torque 1 |
| EduLite 05 | 242 g | $80 | 6.0 N m | 45 rad/s | 48 V | 16 | 16 | 16 | 16 | 16 | 16 | 14 | 12 | 10 | 9 | 7 | 6 | 5 | shoulder roll torque 4, shoulder pitch torque 3, shoulder pitch speed 2 |
| GIM4305-10 | 150 g | $128 | 3.8 N m | 42 rad/s | 24 V | 14 | 14 | 14 | 14 | 14 | 14 | 13 | 13 | 13 | 12 | 9 | 7 | 6 | shoulder roll torque 4, shoulder pitch speed 1, shoulder yaw torque 1 |
| AK40-10 | 185 g | $100 | 4.1 N m | 46 rad/s | 24 V | 14 | 14 | 14 | 14 | 14 | 13 | 13 | 12 | 11 | 9 | 7 | 6 | 5 | shoulder roll torque 4, shoulder pitch torque 4, elbow torque 1 |
| DM-J3507 | 150 g | $89 | 3.0 N m | 48 rad/s | 24 V | 14 | 14 | 14 | 14 | 14 | 13 | 13 | 12 | 11 | 8 | 7 | 6 | 5 | shoulder roll torque 4, shoulder pitch torque 3, shoulder pitch speed 2 |
| DM-J4310 | 300 g | $116 | 7.0 N m | 21 rad/s | 24 V | 17 | 17 | 16 | 15 | 15 | 14 | 13 | 8 | 6 | 5 | 5 | 5 | 5 | shoulder pitch speed 6, elbow speed 5, shoulder pitch torque 2 |
| AK45-10 | 262 g | $120 | 7.0 N m | 19 rad/s | 24 V | 18 | 18 | 17 | 15 | 14 | 14 | 13 | 7 | 6 | 5 | 5 | 4 | 4 | shoulder pitch speed 6, elbow speed 5, shoulder pitch torque 2 |
| Axion R1 | 160 g | $193 | 3.0 N m | 34 rad/s | 24 V | 14 | 14 | 14 | 14 | 13 | 13 | 12 | 12 | 9 | 6 | 6 | 5 | 5 | shoulder roll torque 4, shoulder pitch speed 4, shoulder pitch torque 3 |
| Makiina 38:1 | 240 g | $90 | 22.0 N m | 12 rad/s | 24 V | 19 | 17 | 15 | 13 | 10 | 8 | 7 | 4 | 4 | 4 | 4 | 3 | 3 | shoulder pitch speed 13, elbow speed 1, shoulder pitch torque 1 |
| ST3025BL (fast) | 89 g | $110 | 1.8 N m | 16 rad/s | 11.1 V | 14 | 14 | 13 | 13 | 11 | 7 | 6 | 5 | 5 | 4 | 4 | 4 | 4 | shoulder pitch torque 9, elbow speed 4, elbow torque 1 |
| HX8-U26H-M | 78 g | none found | 2.4 N m | 14 rad/s | 11.1 V | 14 | 13 | 12 | 11 | 10 | 7 | 6 | 5 | 4 | 4 | 4 | 4 | 3 | shoulder pitch torque 7, shoulder pitch speed 6, shoulder roll torque 1 |
| HX8-R28H-M | 96 g | $139 | 2.5 N m | 14 rad/s | 11.1 V | 14 | 13 | 12 | 11 | 10 | 7 | 6 | 5 | 4 | 4 | 4 | 4 | 3 | shoulder pitch torque 10, shoulder pitch speed 3, shoulder roll torque 1 |
| OCS-451BLA | 77 g | none found | 4.4 N m | 10 rad/s | 8.4 V | 16 | 15 | 13 | 12 | 8 | 7 | 5 | 4 | 4 | 3 | 3 | 3 | 3 | shoulder pitch speed 9, shoulder pitch torque 5, elbow speed 2 |
| OCS-751BLA | 88 g | $155 | 7.4 N m | 10 rad/s | 8.4 V | 18 | 17 | 14 | 9 | 7 | 5 | 4 | 4 | 3 | 3 | 3 | 3 | 2 | shoulder pitch speed 13, elbow speed 2, shoulder pitch torque 1 |
| OCS-851BLA | 92 g | $155 | 8.3 N m | 10 rad/s | 16.8 V | 18 | 17 | 14 | 9 | 7 | 5 | 4 | 4 | 3 | 3 | 3 | 3 | 2 | shoulder pitch speed 13, elbow speed 2, shoulder pitch torque 1 |
| SM-24BL | 90 g | none found | 2.4 N m | 13 rad/s | 24 V | 14 | 13 | 12 | 10 | 7 | 6 | 6 | 4 | 4 | 4 | 4 | 3 | 3 | shoulder pitch torque 12, shoulder pitch speed 2, elbow speed 1 |
| CF12-6 | 21 g | $22 | 1.5 N m | 12 rad/s | 7.4 V | 14 | 13 | 11 | 10 | 8 | 6 | 5 | 4 | 4 | 4 | 3 | 3 | 2 | shoulder pitch torque 9, shoulder pitch speed 5, elbow speed 1 |
| HP8-U45-M | 73 g | none found | 4.4 N m | 9 rad/s | 7.4 V | 16 | 15 | 13 | 8 | 7 | 5 | 4 | 4 | 3 | 3 | 3 | 2 | 2 | shoulder pitch speed 9, shoulder pitch torque 5, elbow speed 2 |
| RSBL35-24-HS | 190 g | $97 | 3.4 N m | 12 rad/s | 24 V | 14 | 13 | 11 | 9 | 6 | 5 | 4 | 4 | 4 | 4 | 4 | 3 | 3 | shoulder pitch torque 14, elbow speed 1 |
| HX8-U45H-M | 78 g | $49 | 4.1 N m | 9 rad/s | 11.1 V | 16 | 15 | 12 | 8 | 6 | 4 | 4 | 4 | 3 | 3 | 2 | 2 | 2 | shoulder pitch speed 8, shoulder pitch torque 7, elbow speed 1 |
| SM-70BL | 92 g | none found | 6.9 N m | 8 rad/s | 24 V | 18 | 15 | 12 | 8 | 6 | 4 | 4 | 3 | 3 | 3 | 2 | 2 | 1 | shoulder pitch speed 13, shoulder pitch torque 2, elbow speed 1 |
| KRS-5053HV-HC | 86 g | none found | 3.8 N m | 10 rad/s | 11.1 V | 15 | 14 | 12 | 7 | 6 | 4 | 4 | 4 | 3 | 3 | 3 | 2 | 2 | shoulder pitch torque 8, shoulder pitch speed 6, elbow speed 2 |
| HTS-30HS | 64 g | $46 | 2.7 N m | 10 rad/s | 11.1 V | 14 | 13 | 11 | 8 | 6 | 4 | 4 | 4 | 4 | 3 | 3 | 2 | 2 | shoulder pitch speed 7, shoulder pitch torque 7, elbow speed 2 |
| SM2912 | 102 g | $114 | 2.0 N m | 11 rad/s | 11.1 V | 14 | 13 | 11 | 8 | 6 | 5 | 4 | 4 | 4 | 3 | 3 | 2 | 1 | shoulder pitch torque 14, elbow speed 2 |
| SM-2930 | 106 g | none found | 2.9 N m | 13 rad/s | 24 V | 14 | 13 | 11 | 6 | 6 | 4 | 4 | 4 | 4 | 3 | 3 | 3 | 2 | shoulder pitch torque 15, elbow torque 1 |
| FUTABA-RS406CB | 67 g | none found | 2.7 N m | 10 rad/s | 11.1 V | 14 | 13 | 11 | 7 | 6 | 4 | 4 | 4 | 3 | 3 | 3 | 2 | 2 | shoulder pitch torque 10, shoulder pitch speed 4, elbow speed 2 |
| ST5420 | 66 g | none found | 2.5 N m | 9 rad/s | 7.4 V | 14 | 13 | 11 | 7 | 6 | 4 | 4 | 4 | 3 | 3 | 3 | 2 | 1 | shoulder pitch torque 11, shoulder pitch speed 3, elbow speed 2 |
| KRS-4033HV | 61 g | none found | 3.0 N m | 9 rad/s | 11.1 V | 14 | 13 | 11 | 7 | 6 | 4 | 4 | 4 | 3 | 3 | 2 | 2 | 1 | shoulder pitch speed 8, shoulder pitch torque 7, elbow speed 1 |
| XC430-W150 | 65 g | $120 | 1.5 N m | 10 rad/s | 11.1 V | 14 | 13 | 11 | 7 | 6 | 4 | 4 | 4 | 4 | 3 | 2 | 1 | 1 | shoulder pitch torque 14, elbow speed 2 |
| SM-80BL-C002 | 98 g | $186 | 8.3 N m | 7 rad/s | 24 V | 18 | 14 | 10 | 8 | 5 | 4 | 3 | 3 | 3 | 2 | 2 | 1 | 1 | shoulder pitch speed 14, shoulder pitch torque 2, elbow speed 1 |
| ST3215-HS | 55 g | $21 | 1.8 N m | 10 rad/s | 11.1 V | 14 | 12 | 11 | 6 | 6 | 4 | 4 | 4 | 4 | 3 | 3 | 1 | 1 | shoulder pitch torque 14, elbow torque 1, elbow speed 1 |
| AX-18A | 56 g | $110 | 1.7 N m | 9 rad/s | 11.1 V | 14 | 13 | 11 | 7 | 6 | 4 | 4 | 4 | 3 | 3 | 2 | 1 | 1 | shoulder pitch torque 14, elbow speed 2 |
| HP6-U15H-M | 42 g | none found | 1.4 N m | 10 rad/s | 11.1 V | 14 | 13 | 11 | 7 | 6 | 4 | 4 | 4 | 3 | 2 | 2 | 1 | 1 | shoulder pitch torque 14, elbow speed 3 |
| HL3950 | 74 g | $63 | 4.5 N m | 7 rad/s | 11.1 V | 16 | 13 | 10 | 8 | 5 | 4 | 3 | 3 | 3 | 2 | 2 | 1 | 1 | shoulder pitch speed 9, shoulder pitch torque 7, elbow speed 1 |
| SM8524BL | 215 g | $150 | 8.3 N m | 7 rad/s | 24 V | 18 | 14 | 10 | 7 | 5 | 4 | 3 | 3 | 2 | 2 | 1 | 1 | 1 | shoulder pitch torque 15, elbow speed 1, shoulder pitch speed 1 |
| HL3935 | 85 g | $68 | 3.2 N m | 8 rad/s | 11.1 V | 14 | 12 | 9 | 7 | 6 | 4 | 4 | 3 | 3 | 3 | 2 | 1 | 1 | shoulder pitch torque 13, shoulder pitch speed 2, elbow speed 1 |
| SM45BL | 100 g | $153 | 4.4 N m | 7 rad/s | 24 V | 16 | 13 | 9 | 7 | 5 | 4 | 3 | 3 | 3 | 2 | 2 | 1 | 1 | shoulder pitch torque 14, shoulder pitch speed 2, elbow speed 1 |
| ST3025 | 124 g | $80 | 3.6 N m | 8 rad/s | 11.1 V | 14 | 12 | 9 | 6 | 6 | 4 | 4 | 3 | 3 | 3 | 2 | 1 | 1 | shoulder pitch torque 14, shoulder pitch speed 1, elbow speed 1 |
| RP6-U18H-M | 45 g | none found | 1.6 N m | 8 rad/s | 11.1 V | 14 | 12 | 10 | 7 | 5 | 4 | 4 | 3 | 3 | 1 | 1 | 1 | 1 | shoulder pitch torque 14, elbow speed 3, shoulder pitch speed 1 |
| KRS-2572R2HV | 48 g | none found | 2.5 N m | 8 rad/s | 11.1 V | 14 | 12 | 9 | 7 | 5 | 4 | 4 | 3 | 3 | 2 | 1 | 1 | 1 | shoulder pitch torque 9, shoulder pitch speed 6, elbow speed 2 |
| HTD-30H | 63 g | $20 | 2.6 N m | 8 rad/s | 11.1 V | 14 | 12 | 8 | 7 | 5 | 4 | 4 | 3 | 3 | 2 | 1 | 1 | 1 | shoulder pitch torque 11, shoulder pitch speed 5, elbow speed 1 |
| SM105B | 200 g | $188 | 14.7 N m | 6 rad/s | 24 V | 18 | 12 | 8 | 5 | 4 | 3 | 3 | 3 | 2 | 2 | 1 | 1 | 1 | shoulder pitch torque 12, shoulder pitch speed 4, elbow speed 1 |
| ST3215-C044 | 55 g | $20 | 1.6 N m | 9 rad/s | 7.4 V | 14 | 12 | 7 | 6 | 6 | 4 | 4 | 3 | 2 | 1 | 1 | 1 | 1 | shoulder pitch torque 14, elbow speed 2, elbow torque 2 |
| HX8-U50H-M | 86 g | $120 | 4.5 N m | 6 rad/s | 11.1 V | 16 | 12 | 8 | 5 | 4 | 4 | 3 | 3 | 2 | 1 | 1 | 1 | 1 | shoulder pitch torque 13, shoulder pitch speed 3, elbow speed 2 |
| HERKULEX-DRS-0201 | 60 g | $170 | 2.4 N m | 7 rad/s | 7.4 V | 14 | 11 | 8 | 6 | 5 | 4 | 3 | 3 | 2 | 1 | 1 | 1 | 1 | shoulder pitch torque 14, elbow speed 2, shoulder pitch speed 2 |
| HL3620 | 62 g | none found | 2.5 N m | 8 rad/s | 8.4 V | 14 | 11 | 7 | 6 | 5 | 4 | 4 | 3 | 2 | 1 | 1 | 1 | 1 | shoulder pitch torque 16, elbow speed 2 |
| KRS-5034HV | 81 g | none found | 5.7 N m | 6 rad/s | 11.1 V | 17 | 12 | 8 | 5 | 4 | 3 | 3 | 2 | 2 | 1 | 1 | 1 | 1 | shoulder pitch torque 9, shoulder pitch speed 7, elbow speed 2 |
| SM-80BL | 98 g | $162 | 7.3 N m | 6 rad/s | 11.1 V | 18 | 12 | 7 | 5 | 4 | 3 | 3 | 2 | 2 | 1 | 1 | 1 | 1 | shoulder pitch speed 9, shoulder pitch torque 7, elbow speed 2 |
| SM-30BL | 102 g | $73 | 2.7 N m | 7 rad/s | 11.1 V | 14 | 11 | 8 | 6 | 5 | 4 | 3 | 3 | 2 | 1 | 1 | 1 | 1 | shoulder pitch torque 15, elbow speed 2, shoulder pitch speed 1 |
| KRS-4034HV | 61 g | none found | 4.1 N m | 6 rad/s | 11.1 V | 16 | 12 | 8 | 5 | 4 | 3 | 3 | 2 | 2 | 1 | 1 | 1 | 1 | shoulder pitch torque 9, shoulder pitch speed 7, elbow speed 2 |
| STS3250 | 74 g | $64 | 4.5 N m | 7 rad/s | 11.1 V | 16 | 10 | 7 | 5 | 4 | 4 | 3 | 3 | 2 | 2 | 1 | 1 | 1 | shoulder pitch torque 16, elbow speed 1 |
| SM-105B | 200 g | $181 | 13.6 N m | 6 rad/s | 11.1 V | 18 | 11 | 7 | 5 | 4 | 3 | 3 | 2 | 2 | 1 | 1 | 1 | 1 | shoulder pitch torque 13, shoulder pitch speed 3, elbow speed 2 |
| SM160B | 211 g | none found | 15.7 N m | 6 rad/s | 24 V | 18 | 10 | 7 | 5 | 4 | 3 | 3 | 2 | 2 | 1 | 1 | 1 | 1 | shoulder pitch torque 14, shoulder pitch speed 2, elbow speed 2 |
| XC430-W240 | 65 g | $120 | 1.8 N m | 7 rad/s | 11.1 V | 14 | 11 | 8 | 5 | 5 | 4 | 3 | 2 | 1 | 1 | 1 | 1 | 1 | shoulder pitch torque 15, elbow speed 2, shoulder pitch speed 1 |
| HL3960 | 103 g | $77 | 6.1 N m | 6 rad/s | 11.1 V | 17 | 10 | 7 | 5 | 4 | 3 | 3 | 2 | 2 | 1 | 1 | 1 | 1 | shoulder pitch torque 12, shoulder pitch speed 4, elbow speed 2 |
| AK45-36 | 340 g | $150 | 24.0 N m | 5 rad/s | 24 V | 18 | 9 | 7 | 5 | 4 | 3 | 3 | 2 | 2 | 1 | 1 | 1 | 0 | shoulder pitch speed 9, shoulder pitch torque 7, elbow speed 2 |
| DM-J4340 | 362 g | $155 | 27.0 N m | 6 rad/s | 24 V | 18 | 9 | 7 | 5 | 4 | 3 | 3 | 2 | 2 | 1 | 1 | 1 | 0 | shoulder pitch torque 11, shoulder pitch speed 5, elbow speed 2 |
| SM-8512 | 215 g | $131 | 7.7 N m | 6 rad/s | 11.1 V | 18 | 9 | 7 | 4 | 4 | 3 | 3 | 2 | 1 | 1 | 1 | 1 | 1 | shoulder pitch torque 16, elbow speed 2 |
| SC4000 | 70 g | none found | 3.8 N m | 7 rad/s | 6 V | 16 | 8 | 6 | 4 | 4 | 4 | 3 | 2 | 2 | 1 | 1 | 1 | 1 | shoulder pitch torque 16, elbow speed 2 |
| LX-16A | 54 g | $36 | 2.0 N m | 7 rad/s | 7.4 V | 14 | 8 | 6 | 5 | 4 | 4 | 3 | 3 | 1 | 1 | 1 | 1 | 1 | shoulder pitch torque 16, elbow speed 2 |
| HTD-45H | 64 g | $13 | 4.4 N m | 6 rad/s | 11.1 V | 16 | 9 | 7 | 4 | 4 | 3 | 3 | 2 | 1 | 1 | 1 | 1 | 0 | shoulder pitch torque 16, elbow speed 2 |
| B3M-SC-1040-A | 82 g | none found | 4.3 N m | 5 rad/s | 11.1 V | 16 | 9 | 7 | 5 | 4 | 3 | 2 | 2 | 1 | 1 | 1 | 1 | 0 | shoulder pitch torque 14, elbow speed 2, shoulder pitch speed 2 |
| HL3955 | 85 g | $90 | 5.0 N m | 5 rad/s | 11.1 V | 16 | 9 | 7 | 5 | 4 | 3 | 2 | 2 | 1 | 1 | 1 | 1 | 0 | shoulder pitch torque 13, shoulder pitch speed 3, elbow speed 2 |
| SM-40BL | 100 g | $90 | 3.6 N m | 6 rad/s | 11.1 V | 14 | 9 | 7 | 4 | 4 | 3 | 3 | 2 | 2 | 1 | 1 | 1 | 1 | shoulder pitch torque 15, elbow speed 2, shoulder pitch speed 1 |
| HL3612 | 38 g | none found | 1.5 N m | 7 rad/s | 7.4 V | 14 | 9 | 6 | 5 | 4 | 4 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | shoulder pitch torque 16, elbow speed 2 |
| ST2000 | 63 g | none found | 2.4 N m | 7 rad/s | 8.4 V | 14 | 7 | 6 | 5 | 4 | 4 | 3 | 3 | 1 | 1 | 1 | 1 | 1 | shoulder pitch torque 16, elbow speed 2 |
| SC15 | 70 g | $18 | 1.5 N m | 7 rad/s | 6 V | 14 | 10 | 6 | 4 | 4 | 4 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | shoulder pitch torque 15, elbow speed 2, shoulder pitch speed 1 |
| XYZROBOT-A1-16 | 60 g | none found | 2.3 N m | 7 rad/s | 11.1 V | 14 | 7 | 6 | 4 | 4 | 4 | 3 | 2 | 1 | 1 | 1 | 1 | 1 | shoulder pitch torque 16, elbow speed 2 |
| SC1250 | 64 g | none found | 2.5 N m | 7 rad/s | 7.4 V | 14 | 7 | 6 | 4 | 4 | 4 | 3 | 2 | 1 | 1 | 1 | 1 | 1 | shoulder pitch torque 16, elbow speed 2 |
| LSS-HT1 | 63 g | $114 | 2.6 N m | 6 rad/s | 11.1 V | 14 | 7 | 6 | 4 | 4 | 3 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | shoulder pitch torque 14, elbow speed 2, shoulder pitch speed 2 |
| HTS-21H | 60 g | $16 | 2.1 N m | 7 rad/s | 11.1 V | 14 | 7 | 5 | 4 | 4 | 3 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | shoulder pitch torque 16, elbow speed 1, elbow torque 1 |
| KRS-6003R2HV | 103 g | none found | 6.6 N m | 5 rad/s | 11.1 V | 16 | 9 | 5 | 4 | 3 | 3 | 2 | 1 | 1 | 1 | 1 | 0 | 0 | shoulder pitch torque 15, elbow speed 2, shoulder pitch speed 1 |
| HTD-35H | 64 g | $12 | 3.4 N m | 6 rad/s | 11.1 V | 14 | 7 | 5 | 4 | 4 | 3 | 2 | 2 | 1 | 1 | 1 | 1 | 0 | shoulder pitch torque 16, elbow speed 2 |
| FUTABA-RS405CB | 67 g | none found | 4.7 N m | 5 rad/s | 11.1 V | 14 | 9 | 6 | 4 | 3 | 3 | 2 | 1 | 1 | 1 | 1 | 0 | 0 | shoulder pitch torque 13, shoulder pitch speed 3, elbow speed 2 |
| SC1500-C022 | 58 g | none found | 1.5 N m | 7 rad/s | 7.4 V | 14 | 7 | 5 | 4 | 4 | 3 | 2 | 1 | 1 | 1 | 1 | 1 | 0 | shoulder pitch torque 16, elbow speed 1, elbow torque 1 |
| ST3020 | 62 g | $20 | 2.3 N m | 6 rad/s | 11.1 V | 14 | 7 | 5 | 4 | 4 | 3 | 2 | 1 | 1 | 1 | 1 | 1 | 0 | shoulder pitch torque 16, elbow speed 1, elbow torque 1 |
| KRS-9004HV | 104 g | none found | 8.9 N m | 5 rad/s | 11.1 V | 16 | 9 | 5 | 4 | 3 | 2 | 2 | 1 | 1 | 1 | 0 | 0 | 0 | shoulder pitch torque 12, shoulder pitch speed 4, elbow speed 2 |
| B3M-SC-1170-A | 105 g | none found | 7.0 N m | 5 rad/s | 11.1 V | 16 | 9 | 5 | 4 | 3 | 2 | 2 | 1 | 1 | 1 | 0 | 0 | 0 | shoulder pitch torque 14, shoulder pitch speed 2, elbow speed 2 |
| PMX-SCR-9204HV | 112 g | none found | 9.0 N m | 5 rad/s | 11.1 V | 16 | 9 | 5 | 4 | 3 | 2 | 2 | 1 | 1 | 1 | 0 | 0 | 0 | shoulder pitch torque 12, shoulder pitch speed 4, elbow speed 2 |
| HX-30HM | 52 g | $20 | 2.9 N m | 6 rad/s | 11.1 V | 13 | 7 | 5 | 4 | 4 | 3 | 2 | 1 | 1 | 1 | 1 | 1 | 0 | shoulder pitch torque 16, elbow speed 2 |
| HX-35HM | 71 g | $36 | 3.4 N m | 6 rad/s | 11.1 V | 13 | 7 | 5 | 4 | 4 | 3 | 2 | 1 | 1 | 1 | 1 | 0 | 0 | shoulder pitch torque 16, elbow speed 1, elbow torque 1 |
| HTD-85H | 153 g | $46 | 8.3 N m | 5 rad/s | 11.1 V | 17 | 7 | 4 | 4 | 3 | 2 | 2 | 1 | 1 | 1 | 0 | 0 | 0 | shoulder pitch torque 16, elbow speed 1, elbow torque 1 |
| HL3625 | 55 g | $15 | 2.5 N m | 5 rad/s | 7.4 V | 13 | 7 | 5 | 4 | 4 | 3 | 1 | 1 | 1 | 1 | 1 | 0 | 0 | shoulder pitch torque 16, elbow speed 1, elbow torque 1 |
| HTS-20H | 58 g | $23 | 2.0 N m | 6 rad/s | 11.1 V | 14 | 6 | 5 | 4 | 4 | 3 | 1 | 1 | 1 | 1 | 1 | 0 | 0 | shoulder pitch torque 16, elbow speed 1, elbow torque 1 |
| HTS-16L | 60 g | $14 | 1.6 N m | 7 rad/s | 7.4 V | 14 | 6 | 5 | 4 | 4 | 3 | 1 | 1 | 1 | 1 | 1 | 0 | 0 | shoulder pitch torque 16, elbow speed 1, elbow torque 1 |
| KPOWER-RC40R | 80 g | none found | 4.1 N m | 5 rad/s | 11.1 V | 14 | 8 | 5 | 4 | 3 | 2 | 1 | 1 | 1 | 1 | 0 | 0 | 0 | shoulder pitch torque 15, elbow speed 2, shoulder pitch speed 1 |
| ST3046 | 89 g | none found | 3.9 N m | 5 rad/s | 7.4 V | 13 | 8 | 4 | 4 | 3 | 2 | 1 | 1 | 1 | 1 | 1 | 0 | 0 | shoulder pitch torque 15, elbow speed 2, shoulder pitch speed 1 |
| HX-65HM | 144 g | $50 | 5.6 N m | 6 rad/s | 11.1 V | 15 | 7 | 4 | 4 | 3 | 2 | 2 | 1 | 1 | 0 | 0 | 0 | 0 | shoulder pitch torque 16, elbow speed 2, elbow torque 1 |
| HX-20L | 54 g | $17 | 1.9 N m | 6 rad/s | 7.4 V | 12 | 5 | 5 | 4 | 4 | 3 | 1 | 1 | 1 | 1 | 1 | 0 | 0 | shoulder pitch torque 16, elbow speed 1, elbow torque 1 |
| HERKULEX-DRS-0401 | 123 g | none found | 3.9 N m | 5 rad/s | 11.1 V | 12 | 7 | 4 | 4 | 3 | 3 | 1 | 1 | 1 | 1 | 1 | 0 | 0 | shoulder pitch torque 15, elbow speed 2, shoulder pitch speed 1 |
| XL430-W250-T | 57 g | $24 | 1.4 N m | 6 rad/s | 11.1 V | 12 | 5 | 5 | 4 | 4 | 2 | 1 | 1 | 1 | 1 | 1 | 0 | 0 | shoulder pitch torque 16, elbow speed 1, elbow torque 1 |
| HL3925 | 62 g | none found | 2.3 N m | 5 rad/s | 11.1 V | 12 | 5 | 5 | 4 | 3 | 3 | 1 | 1 | 1 | 1 | 1 | 0 | 0 | shoulder pitch torque 16, elbow speed 1, elbow torque 1 |
| HA8-U25-M | 65 g | none found | 2.5 N m | 5 rad/s | 7.4 V | 13 | 5 | 5 | 4 | 3 | 3 | 1 | 1 | 1 | 1 | 0 | 0 | 0 | shoulder pitch torque 16, elbow speed 1, elbow torque 1 |
| XD430-T210-R | 85 g | none found | 2.3 N m | 5 rad/s | 11.1 V | 12 | 7 | 4 | 4 | 3 | 2 | 1 | 1 | 1 | 1 | 1 | 0 | 0 | shoulder pitch torque 16, elbow speed 2 |
| SC4600-C005 | 88 g | none found | 4.0 N m | 5 rad/s | 7.4 V | 15 | 5 | 4 | 4 | 3 | 2 | 1 | 1 | 1 | 1 | 0 | 0 | 0 | shoulder pitch torque 16, elbow speed 1, elbow torque 1 |
| AX-12A | 55 g | $50 | 1.4 N m | 6 rad/s | 11.1 V | 12 | 5 | 5 | 4 | 4 | 2 | 1 | 1 | 1 | 1 | 0 | 0 | 0 | shoulder pitch torque 16, elbow speed 1, elbow torque 1 |
| B3M-SB-1040-A | 88 g | none found | 3.8 N m | 4 rad/s | 11.1 V | 13 | 6 | 4 | 4 | 3 | 2 | 1 | 1 | 1 | 1 | 0 | 0 | 0 | shoulder pitch torque 15, elbow speed 2, shoulder pitch speed 1 |
| LX-225 | 63 g | $18 | 2.5 N m | 5 rad/s | 7.4 V | 12 | 5 | 5 | 4 | 3 | 2 | 1 | 1 | 1 | 1 | 0 | 0 | 0 | shoulder pitch torque 16, elbow speed 1, elbow torque 1 |
| ROBS-401 | 82 g | none found | 3.6 N m | 4 rad/s | 11.1 V | 12 | 6 | 4 | 4 | 3 | 2 | 1 | 1 | 1 | 1 | 0 | 0 | 0 | shoulder pitch torque 15, elbow speed 2, shoulder pitch speed 1 |
| SC4600 | 89 g | none found | 4.0 N m | 5 rad/s | 7.4 V | 14 | 5 | 4 | 4 | 3 | 2 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | shoulder pitch torque 16, elbow speed 2, elbow torque 1 |
| LX-824 | 57 g | $14 | 1.7 N m | 5 rad/s | 7.4 V | 12 | 5 | 5 | 4 | 3 | 1 | 1 | 1 | 1 | 1 | 0 | 0 | 0 | shoulder pitch torque 16, elbow speed 1, elbow torque 1 |
| LX-824HV | 57 g | $24 | 1.7 N m | 5 rad/s | 11.1 V | 12 | 5 | 5 | 4 | 3 | 1 | 1 | 1 | 1 | 1 | 0 | 0 | 0 | shoulder pitch torque 16, elbow speed 1, elbow torque 1 |
| LX-224 | 63 g | $16 | 2.0 N m | 5 rad/s | 7.4 V | 12 | 5 | 5 | 4 | 3 | 1 | 1 | 1 | 1 | 1 | 0 | 0 | 0 | shoulder pitch torque 16, elbow speed 1, elbow torque 1 |
| DSPOWER-DS-R006 | 165 g | none found | 5.4 N m | 4 rad/s | 11.1 V | 13 | 6 | 4 | 3 | 3 | 2 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | shoulder pitch torque 16, elbow speed 3 |
| LX-15D | 43 g | $17 | 1.7 N m | 5 rad/s | 7.4 V | 12 | 5 | 4 | 4 | 3 | 1 | 1 | 1 | 1 | 1 | 0 | 0 | 0 | shoulder pitch torque 16, elbow speed 1, elbow torque 1 |
| HA8-U25H-M | 65 g | $19 | 2.3 N m | 5 rad/s | 11.1 V | 12 | 5 | 4 | 4 | 3 | 1 | 1 | 1 | 1 | 1 | 0 | 0 | 0 | shoulder pitch torque 16, elbow speed 1, elbow torque 1 |
| ST3035 | 62 g | $30 | 3.2 N m | 4 rad/s | 11.1 V | 11 | 5 | 4 | 4 | 3 | 2 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | shoulder pitch torque 16, elbow speed 2, elbow torque 1 |
| ST3215 | 55 g | $21 | 2.7 N m | 4 rad/s | 11.1 V | 11 | 5 | 4 | 4 | 3 | 1 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | shoulder pitch torque 16, elbow speed 2, elbow torque 1 |
| SM-85CL | 215 g | $128 | 7.7 N m | 4 rad/s | 11.1 V | 13 | 6 | 4 | 3 | 2 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | shoulder pitch torque 16, elbow speed 2, shoulder pitch speed 1 |
| DSPOWER-DS-R003D | 68 g | $45 | 3.2 N m | 4 rad/s | 11.1 V | 11 | 5 | 4 | 3 | 3 | 1 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | shoulder pitch torque 16, elbow speed 2, elbow torque 1 |
| ST3095 | 194 g | $136 | 10.3 N m | 4 rad/s | 8.4 V | 13 | 5 | 4 | 3 | 2 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | shoulder pitch torque 16, elbow torque 3 |
| SM-60CL | 180 g | $127 | 5.4 N m | 3 rad/s | 11.1 V | 12 | 6 | 4 | 3 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | shoulder pitch torque 16, elbow speed 2, shoulder pitch speed 1 |
| HA8-U35-M | 55 g | $35 | 3.4 N m | 4 rad/s | 7.4 V | 9 | 5 | 4 | 3 | 2 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | shoulder pitch torque 17, elbow speed 2 |
| ROBS-201 | 82 g | none found | 2.3 N m | 4 rad/s | 11.1 V | 9 | 5 | 4 | 3 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | shoulder pitch torque 17, elbow torque 2 |
| HA8-U35H-M | 55 g | $21 | 3.2 N m | 3 rad/s | 11.1 V | 9 | 4 | 4 | 2 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | shoulder pitch torque 17, elbow speed 2 |
| ST3120 | 210 g | none found | 10.9 N m | 2 rad/s | 11.1 V | 6 | 4 | 2 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | shoulder pitch torque 17, shoulder pitch speed 2 |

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

    M=/Users/tg/Development/robot-learning-lab; O=.cache/work/ape-motors   # about 20 min on 9 cores once the movements are cached, 15 more without
    .venv-control/bin/python -B control/wbc/agility/ape_moves_needs.py --model $M/artifacts/robot/model/ape0-chimp --clips $M/.cache/work/worldmodel/reader/job/data/painted.npz --out $O
    .venv-control/bin/python -B control/wbc/agility/ape_moves_table.py $O                    # picks sets -> $O/sets.json
    (first command again with --sets $O/sets.json)
    .venv-control/bin/python -B control/wbc/agility/ape_moves_table.py $O > tables.md
    .venv-control/bin/python -B control/wbc/agility/ape_moves_table.py $O --web WEB; cp control/wbc/agility/motor-explorer.html WEB/index.html
