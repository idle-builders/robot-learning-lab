# RS05 legs: what we know

The `parallel/rs05` body is main's body with RobStride RS05 drums at hip pitch, knee and ankle pitch (owner 2026-12-26: "rs05
motors for the legs and st3x for upper body"). The legs' connectors and shells restart from main's design kit (`design-kit.md`,
which sets the look, the U / H / I / Y vocabulary and the print, sleeve and gap rules); "the shells and connectors for the rs05
branch were never designed in detail so we can just restart and take inspiration of the current design". This file holds what the
first round taught. Its code, records and the RS05 upper body (shoulder grips F / G, turned elbow J / K / L) are in Git at
`5e6acc4ea` (`robot/body/rs05/`, `robot/actuators/rs05-fit/`).

## 1. The actuator

Maker STEP and terminals: `robot/actuators/interfaces/` (`standard_parts.py`). 191 g, 5.5 N m peak, 1.6 N m rated on a heat sink.

| Face | Holes | What fixes to it |
|---|---|---|
| Output flange (front, r 15.2) | 6 x M4 on dia 24, 3.5 mm deep; 3 dowels dia 4 on dia 19, 3 mm proud | the driven link, a **hub** |
| Housing ring (front, r 17.5-23, in the flange's plane) | 8 x M3 on dia 41.5 | the parent link, a **collar** |
| Back face | 4 x M3 on dia 38.5, 7-10 mm deep | the parent link, a **back disc** |

- The case is a 46 x 44 mm aluminium drum. Its round side carries no terminal (the 8 radial holes are the housing's own
  screws), and a housing detail reaches r 23.58, so a skirt needs r 23.7 or more there.
- No rear output. A second support for the driven link is a pin in the parent's back cheek.
- The maker rates neither axial, radial nor tilting load on the output bearing. Its moment capacity is unknown until measured.
- The STEP is one fused solid: the rotating flange is not a separate body, so a drum always "overlaps" its own driven hub's seat.
- The four back holes are clocked off the STEP's axes: a mirrored left part needs the left case turned to match.
- Left and right need the same screws: M4 output, M3 case. The hardware set (main) has no M4: it needs the output's screw and a
  tube (304, 4.1 x 6 mm, in half-mm lengths, `shop_sleeves.json`), 36 of each for six drums.
- The dowels are no torque path into a print (about 190 N each on 12 mm2); the 6 M4 on tubes carry the stall at 76 N each.

## 2. Loads and shapes

Test loads: stall 5.5 N m; landing, stall + 160 N along the leg; side fall, 160 N across it; knock, 60 N fore-aft; foot-roll and
hip-roll servo stall 1.9 / 4.9 N m. p99 strength ratios in PAHT-CF.

- **Torque is not the design load.** Every grip carried the stall at 7 or more. The side fall and the landing force beside the
  drum bend one-sided plates: a bare 4 mm plate read 0.97 with 27 mm of deflection, 6 mm 2.0.
- **Depth, not thickness.** Rolling a plate's outline into a 13 mm rim (a channel) took the shin from 1.61 to 3.61 in a side fall
  for 10 g. Joining covers to a grip added 30 % at the shin, 9 % at the thigh.
- **Two-sided is strongest** (back disc + collar or pin: 5.3-7.3, 1 mm) but costs a second 8-10 mm stack across the leg.
- **Case side wraps, output side hubs.** The link that holds the case may hug the drum (0.4 gap + 2.4 wall, no more than the
  shell's own wall and gap); the driven link takes the hub (r 17) and leaves in the sector the case's link leaves free. A joint
  is then 44 + 4 + 4.5 mm wide. A collar beside the output pushes the hub out by 6 mm.
- **Flat members beat round bars**: round legs, bars and columns failed the side fall or the roll stall (0.84-1.78) where flat
  blades and tangent-hull plates of the same mass held (1.7-2.8).
- Round corners that stand out beside a hub ("wings") are rejected; a 12 mm blend took them away at no loss.

Forms the owner approved as renders (2026-12-09), as inspiration, with their lowest ratio:

| Link | Form | Mass | Lowest |
|---|---|---|---|
| Hip yaw to hip drum | horn hub r 12 x 11, two flat fore / aft blades and a medial web to a skirt over the drum + medial back disc | 27 g | 5.15 landing |
| Hip drum to roll servo | lateral Y: one plate, the tangent hull of the hub and two ears, arms on horn and idler | 11 g | 1.70 roll stall |
| Thigh (roll case to knee drum) | medial back disc + top skirt, a flat cheek each side of the roll case | 20 g | 7.4 landing |
| Shin (knee output to ankle drum) | lateral stadium channel, ankle back disc and cup | 42 g | 3.2 side fall |
| Ankle drum to foot-roll servo | medial Y, as the hip's | 10 g | 2.55 landing |

## 3. The leg's layout

Right side, body frame, mm. Against main: hip pitch +7, hip roll -5, because the roll case turns right under the hip drum.

| Joint | Actuator | Axis through | Output |
|---|---|---|---|
| Hip yaw | ST3215-C047 on the torso (main's) | x 59, y 2, horn face z 274.75 | down |
| Hip pitch | RS05, case on the yaw link | y 2, z 226, drum x 22-66 | lateral |
| Hip roll | STS3250, case on the thigh | x 56, z 185 | horn front |
| Knee | RS05, case on the thigh | y 4, z 123, drum x 31-75 | lateral |
| Ankle pitch | RS05, case on the shin, turned round | y 4, z 61, drum x 31-75 | medial |
| Ankle roll | ST3215-C047, case on the foot, turned 180 deg about the vertical through x 54.5, y -1.65 | x 42, z 19 | horn front |

Turning the foot servo put its output beside the ankle's (arms 15 mm instead of 40, landing 1.57 -> 2.57) and moved the
ankle-roll axis from x 67 to x 42.

Neighbours that decided the shapes:
- The yaw link turns under the torso: pelvis floor z 255 at 20 mm from the yaw axis down to 248 at 45 mm, the chassis' yaw mount
  z 266 from 12.3 mm. Its hub stays inside r 12 there. Fit it to the yaw horn before the hip drum.
- The hip drum's face stays at x 66: further in, its inner end meets the midline cells over yaw +-40.
- The roll case's top corners sweep r 16 about the roll axis; its idler face has lugs 1.9 mm above the screw lands.
- The shin's rim crosses the thigh's cheek from knee 30 deg; both give way to the other's sweep.
- Every plate on a servo horn needs a 6.7 mm hole over the horn's centre screw; an idler plate clears the 3 mm centre boss.

## 4. Open defects of the first round

- **Ankle roll:** the foot servo's case met the shin from -5 deg and the ankle drum from -12.5 (302 + 237 mm3 at the declared
  -20). The gap between the ankle drum (bottom z 38) and the servo's case (top about z 31) is too small for the turn (T-dbbd6z).
- **No shell was fastened:** the thigh, shin and hip shells lost their mounts with the old connectors.
- The shells were today's, pushed out by up to 4 mm at the thigh and 13 mm at the shin. The slim leg to beat is main's
  69 mm at knee and ankle; flush discs in the skin reached 66 mm.
- Tubes in lengths outside main's set (4.5, 5 mm), no press, driver or assembly order proven on the whole leg.

## 5. Range wanted

Main's stops are hip pitch -85..45, roll -45..25, yaw +-40, knee 0..95, ankle pitch +-25, roll +-20. A fresh leg should reach
further where it is free (`docs/research/mechanical-design.md`, joint ranges): ankle pitch -35 and knee 105 unlock squats, turns
and side shuffles; ankle -40 and hip pitch -105 the all-fours walk.
