# Actuators, power and electronics

Results for the 50 cm ape (APE0). Every number is a catalogue value, a public listing price or a simulation unless
it says "measured". **Nothing in this topic has been measured on a physical servo, battery, rail or board.** Prices
are single-unit public listings before tax and shipping, not quotes. Purchases are the owner's decision; none has been
made. Sensors and the camera stack are in `perception-and-sensing.md`; the frame and servo pockets in
`mechanical-design.md`.

## 1. Current state (2026-11-20)

**Servos: the locked three-tier brick set** (owner, 2026-11-08, Idle M-44khpr; `robot/actuators/tier-pick/README.md`,
`robot/model/motor-map/motor-map.json`). All on one Feetech TTL bus, in the two pockets the body already has.

| Tier | Part | Joints | Case, mass | Stall / rated at 12 V | No-load | Price seen |
|---|---|---|---|---|---|---|
| Fast leg | Waveshare ST3025 (Feetech ST-3025-C002), brushless, rotor 0.0046 kg m² (identified) | hip pitch, knee, ankle pitch (6) | 40 x 20 x 40 mm, 124 g | 3.92 / 1.32 N·m | 8.9 rad/s | $74.95 at 4+ (Waveshare, 2026-11-08) |
| Strong | Feetech STS3250 (ST-3250-C001), 1:345 | hip roll, shoulder pitch / roll / yaw, elbow (10) | 45.2 x 24.7 x 35 mm, 74.5 g | 4.90 / 1.63 N·m | 7.9 rad/s | $45.67 (1 per buyer), $64.18 qty-20, $73.99 OpenELAB |
| Light | Feetech ST-3215-C047 / Waveshare ST3215 12 V, 1:345 | hip yaw, ankle roll (4) | 45.2 x 24.7 x 35 mm, 55 g | 2.94 / 0.98 N·m | 4.7 rad/s | $20.63 at 12+ (Waveshare) |
| Neck | ROBOTIS XM335 pair (kept, owner M-revtdr, 2026-11-12) | neck yaw, pitch (2) | - | - | - | - |

- Cost for 22 joints (with the neck on the light tier, as the tier pick priced it): $1,031 at the checked STS3250
  price, $1,216 at qty-20, $1,314 at OpenELAB. The neck XM335 pair is a second bus protocol and is not in that sum.
- Grades from the tier pick (inverse dynamics of the 59 target motions, each grade 2.5 at its reference: motor-line
  share 2%, heat 0.7x rated RMS, overload 1.6x rated RMS in the hardest motion): weakest group 3.1, mean 3.5.
  Hip roll moved to the STS3250 because it needs torque at low speed (2.3-2.7 N·m p95-p99 below 2 rad/s): 3.2 there
  against 2.5 on the ST3025.
- Trained check (WBC on the tier-3 plant, 18 target segments, 32 worlds, about 0.95 GPU-hours; table in
  `robot/model/motor-map/README.md`): tape RMS over rated 0.21-0.63 by group, hip roll highest (0.63, 0.98 in the worst
  segment); 0 falls in 1,152 episodes. Single-segment peaks are evidence of where motion degrades, not requirements.
- Where the tiers run past their motor line (share of a motion's frames): ST3025 hip pitch 4.4% (0.45 s knuckle drop),
  knee 3.9% (0.5 s march); STS3250 elbow 5.4% (0.8 s knuckle walk); C047 hip yaw 3.9% (forward walk x1.1).

**Power: 3S3P of Molicel INR-21700-P50B** (owner, 2026-10-26, Idle M-vb8vf4; `robot/electronics/power/battery.json`).
15 Ah, 162 Wh nominal, nine cells up to 639 g (supplier maximum). Runtime intent about one hour per charge (owner: half
an hour is too short). Electronics output reserve 28 W sustained / 45 W peak. Distribution, converters, fuses,
service and charge ports and the connected pack wiring are not placed yet (Idle T-42fga9).

**Electronics: integrated composition r1** (owner, 2026-10-26, Idle M-s77afy; `robot/electronics/`): sensing V24,
compute head R23 (ROCK 4D with a local 12 V regulator in the head), torso power R33. The body-to-head 12 V endpoint,
branch protection, moving neck loop, full data and power harness, supervisor and motor interfaces, and every loaded,
thermal and EMI observation are open (`robot/electronics/head.json`).

Open, in order of value:
1. Loaded torque-speed and thermal duty of one STS3250 and one ST3025 on a restrained bench at 12 V and 10 V.
2. Rail voltage: a 3S pack is 12.6 V full. An older note gives 6-12 V for the ST-3250-C001; check each tier's maximum
   supply against 12.6 V before the first power-up.
3. Rail sag and branch current: 10 STS3250 at 1.4 A rated already draw 14 A; stall is three times that. No workload
   trace on a rail exists.
4. Neck: XM335 (selected) against the light tier (motor map and tier pick). The motor map file still lists the neck on
   the light tier.
5. HLS line price: Feetech HL-3960 (C047 case, 6.5 N·m, current control) grades 3.7-3.9 on hip pitch, knee and hip roll
   at a search price of about $77; if real, it could remove the 40 x 20 x 40 pocket. Not verified.

## 2. Catalogue facts and traps

- **Torque labels mean different things.** Rated, stall, peak, locked rotor, maximum and static are not interchangeable.
  Waveshare "locked rotor" values are stall-type. ROBOTIS gives rated as 20% of stall as a selection estimate.
  Lynxmotion publishes dynamic torque at about 25% of static. Plan with rated (or stall / 3 where none is published);
  stall is a transient.
- **A family name is not a part.** "ST3215" covers Waveshare, Feetech C018, C001 (7.4 V, 0.49 N·m rated), C046 (1:147),
  C047 and clones. Check voltage, ratio, connector, firmware and supplier revision per unit. The early CAD proxy was a
  Waveshare ST3215 STEP (root `SCS215_v5`), not the Feetech part; the case datum matched, the horn and screw pattern did
  not. `robot/body/fastening/interfaces.py` now registers each servo case to its official definition.
- **Telemetry is not torque.** The bus "load" value is not a calibrated torque, and current through a lossy gearbox is
  only an estimate. A hanging mass on a lever is a gravity proxy that still includes friction.
- **No-load speed is not speed at rated torque.** No Feetech sheet gives impedance, latency, a loaded torque-speed law
  or thermal duty.
- Feetech (12 V TTL, own protocol) and Dynamixel (Protocol 2.0) are not bus-compatible: separate packet handling and,
  for XL / XM parts, their own rail.
- Feetech STS3215 turns torque off above 70 °C internal; STS3250 is rated -20..60 °C ambient (heat check input in
  `design-checks.md`).

## 3. Actuator landscape (search map, not a BOM)

Register of 267 model, family and build-route leads (2026-10-08): `robot/actuators/parts.csv`; price ledger
`robot/actuators/source-geometry/catalog-price-refresh/observations.csv`; brick survey for the tier pick (204 variants,
282 offers) `robot/actuators/brick-survey/`.

| Category | Leads | What it means for us |
|---|---:|---|
| Serial smart servos (Feetech, Waveshare, Hiwonder, Lynxmotion, Kondo) | 57 | The selected class: encoder and bus feedback in one brick |
| PWM / RC servos | 19 | No joint-state bus; expression or low-load only |
| DYNAMIXEL | 26 | Good docs and current modes, dearer (XM430 $269.90) |
| Integrated brushless joints (CubeMars, RobStride, SteadyWin, MyActuator, CyberGear) | 86 | Higher rated torque per gram, but 190-350 g, $110-186, 24-48 V and CAN |
| Bare motors, DIY QDD, linear, other | 79 | Need a drive built around them; builder BOMs $70-255 |

Reference points (2026-10-08 single-unit listings):
- RobStride 05: 46 x 46 x 44 mm, 191 g, 1.6 N·m rated at 48 V, $110. RobStride 00: 57 x 57 x 51 mm, 310 g, 5 N·m
  rated, $125. CubeMars AK40-10: D53 x 40.2 mm, 190 g, 1.3 N·m rated, $135.90. A QDD hip pair adds about 471 g over two
  STS3250 and needs a 48 V rail.
- Round actuators of our torque class are drums about the size of one brick (AK40-10, AK45-36 D55 x 57, GIM4310-36
  D55 x 47; $136-186 plus CAN), so pancake actuators do not by themselves make a slimmer hip.
- Slim alternatives: Waveshare ST3020 40.2 x 20.2 x 40 mm, 2.45 N·m locked rotor, $19.99 (cheaper light tier);
  Feetech FT-3332 34 x 15 x 36.5 mm, PWM; SteadyWin GIM3505-8 D43 x 23.6 mm, 0.65 N·m nominal, 24 V CAN.
- Hiwonder bus servos ($14-50) are cheaper on the survey frontier but bring a second protocol, potentiometer feedback on
  some and larger cases; they stay outside the pick. Their torque fields disagree between page sections.
- Clone servos (private-label "ST3215", LX-16A, DS3218 clones): identity unresolved; inspect on arrival.

## 3a. Torque-controlled actuators (survey 2026-11-25)

The owner asked what it would take to get full-size-humanoid features: torque commands, per-step stiffness and damping
(MIT-style kp/kd + feed-forward torque), joints that can be pushed back, and more speed headroom. Commercial and
open / DIY routes are both covered. This is information for the owner, not a hardware proposal; the locked r5-tier3 set is
unchanged.

The rows are in `robot/actuators/brick-survey/actuators.csv` and `offers.csv` (notes start with "Torque survey
2026-11-25"). The table is `python3 robot/actuators/torque-survey/compare.py` (ids in `torque-survey/ids.txt`). Prices
are read from shop pages, Shopify JSON or search snippets, as each offer row says, never in a browser. No seller showed
real 20-unit tiers. Specs are from datasheets except where a row says seller, snippet or estimate.

What the metrics in the table mean:
- **torque ratio** = peak torque / (body mass × g × half height). Today's knee (ST3025) is 0.36.
- **speed ratio** = no-load speed / √(g / half height). Today's knee is 1.4.
- **legs-only** = the 12 leg joints use the actuator, arms and neck keep their servos, body mass recomputed. Wiring,
  drivers, the 24–48 V rail and bigger brackets are not counted.

| Actuator | g | Peak N·m | rad/s | N·m/kg | Legs-only kg | Legs-only torque ratio | Speed ratio | $ qty 1 | $ 12 legs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ST3025 (today, knee) | 124 | 3.9 | 8.9 | 32 | 4.9 | 0.33 | 1.4 | 77 | 924 |
| Dynamixel XM540-W150 (current mode, 152:1) | 165 | 7.3 | 5.5 | 44 | 5.4 | 0.56 | 0.9 | 420 | 5,039 |
| Damiao DM-J3507 | 150 | 3.0 | 48 | 20 | 5.2 | 0.24 | 7.7 | 154 | 1,848 |
| ODRI module v1 (open, belt 9:1, driver extra) | 150 | 2.5 | 84 est | 17 | 5.2 | 0.20 | 13 | 130 est | 1,560 |
| CubeMars AK40-10 | 190 | 4.1 | 46 | 22 | 5.7 | 0.30 | 7.3 | 136 | 1,631 |
| RobStride 05 | 191 | 5.5 | 50 | 29 | 5.7 | 0.40 | 8.0 | 110 | 1,320 |
| DIY 5010 + printed 8:1 + moteus-c1 (estimate) | 260 | 5 est | 35 | 19 | 6.5 | 0.31 | 5.5 | 183 | 2,196 |
| Damiao DM-J4310 V1.1 | 300 | 7.0 | 21 | 23 | 7.0 | 0.41 | 3.3 | 167 | 2,004 |
| RobStride 00 | 310 | 14 | 33 | 45 | 7.1 | 0.80 | 5.3 | 125 | 1,500 |
| RobStride 01 / 02 | 380 | 17 | 33 / 43 | 45 | 7.9 | 0.87 | 5.3 / 6.9 | 130 / 145 | 1,560 / 1,740 |
| U. Michigan printed QDD 7.5:1 (open, paper) | 482 | 19 | 21 | 40 | 9.2 | 0.85 | 3.4 | 200 | 2,400 |
| Unitree GO-M8010-6 | 530 | 24 | 30 | 45 | 9.7 | 0.99 | 4.8 | 369 | 4,428 |

Findings:
- **Size is the main constraint.** Small torque-controlled units (150–260 g) give 17–29 N·m/kg. The ST3025 gives 32
  and the STS3250 66. In this class, density only reaches the ST3025's level again at about 300 g (RobStride 00–02,
  Unitree: about 45 N·m/kg). So on our 50 cm frame, torque control costs either torque or mass:
  - The 150–190 g units keep about today's leg torque ratio (0.20–0.40 against 0.33) for +0.3 to +0.8 kg of body.
  - The 300–380 g units double it (0.80–0.87) but take the body to 7–8 kg.
- **Speed headroom comes with every one of them.** Low-ratio actuators give 5–13 times the body's pendulum rate,
  against 1.4 today, so the 3× speed gap to full-size robots closes in all of them.
- **Smallest full-feature commercial units:** RobStride 05 (46 × 44 mm, 191 g, 5.5 N·m, 50 rad/s, 48 V CAN, $110),
  CubeMars AK40-10 (190 g, 4.1 N·m, 24 V, $136) and Damiao DM-J3507 (150 g, 3.0 N·m, 24 V, $154).
  - These are round 46–53 mm drums against the 45 × 25 × 35 mm brick, so every leg pocket would be new CAD.
  - They also need a CAN bus and a 24–48 V rail.
- **Open / DIY** (first pass; the wider census in §3b supersedes it). No open design at or under 200 g with
  *published* torque matches the ST3025 with torque control.
  - **ODRI module** (BSD-3, build-ready, used on Solo and the Bolt biped): 150 g and 2.5 N·m, plus its driver and a
    160 mm belt segment.
  - **TipTap** (MIT, inactive): a 47 mm printed cube with a gimbal motor, about 1.2 N·m.
  - **A self-built 5010 + 8:1 printed gearbox + moteus-c1:** estimated at 4–7 N·m, 220–300 g, about $123–183. Unbuilt.
  - **Gimbal-motor routes:** under 2 N·m.
  - **Printed QDDs with measured data** (U. Michigan 7.5:1, 420k strides; Berkeley Humanoid Lite's printed cycloidal
    15:1; OpenQDD; Kraft) are 480–1150 g, sized for 8–16 kg robots. Berkeley does not publish its actuators' peak torque.
  - Printed gears show wear, backlash growth and breakage in several projects. Several repos have no license.
- **Middle routes keep the brick and the gearing.**
  - Dynamixel X current modes: about $250–480 per joint. Torque is inferred from motor current through 150–290:1
    gears, so the joint still cannot be pushed back.
  - Feetech STS firmware has no current mode, only position, speed, PWM and stepper. No open board is a drop-in for
    the STS3215 or ST3025.
  - Feetech's own HLS series lists a constant-current mode, not checked further.
  - What these routes give: torque limiting, contact sensing and crude compliance. What they don't: impedance
    control or force sensing.
- **The gap in the survey:** a 50 cm biped built on torque-controlled actuators. ToddlerBot (0.56 m, 3.4 kg) uses
  Dynamixels; Open Duck Mini uses STS servos in position mode. No small humanoid with QDDs was found.

### RS05 detail (maker manual and spec sheet, read 2026-11-25)

Sources: RobStride `Product_Information` on GitHub, `Product Literature/CAN2.0/RS05/RS05User Manual260713.pdf`. A CAN-FD
variant manual and a STEP model (`RS05-20261109.stp`) sit in the same repository.

**Electrical and mechanical**
- 48 V rated, 15–60 V allowed.
- 5.5 N·m peak and 1.6 N·m rated (100 rpm, on a 70 × 70 mm aluminium heat sink).
- 480 rpm no-load at 48 V, about 50 rad/s.
- 11 A peak phase current. Torque constant 0.94 N·m/Arms.
- Line resistance 2.72 Ω, back-EMF 7.4 Vrms/krpm.
- 7.75:1 gearbox. 191 g. Two 14-bit magnetic encoders.
- One XT30(2+2) connector carries power and CAN together.
- The DIP switch on the board connects a 120 Ω terminator.

**Overload times** from the spec-sheet curve (the PDF text is garbled, so these are my reading of it): about 300 s at
2 N·m, 41 s at 3 N·m, 12 s at 4 N·m and a few seconds at 5.5 N·m. The firmware computes winding temperature per phase
and protects at 145 °C. At stall, one phase heats about 1.41× more than when turning.

**Supply voltage sets torque at speed.** Most of the phase voltage goes into the 2.72 Ω winding at high current. A
simple steady-state model (back-EMF + I·R; inductance and field weakening ignored; it reads about 15 % fast against
the 50 rad/s spec) gives the peak torque available:

| Bus | 5 rad/s | 10 rad/s | 20 rad/s | 30 rad/s | No-load (model) |
|---|---:|---:|---:|---:|---:|
| 6S, 22.2 V | 3.6 | 2.8 | 1.2 | 0 | about 27 rad/s |
| 8S, 29.6 V | 5.2 | 4.3 | 2.7 | 1.0 | about 36 rad/s |
| 36 V (10S) | 5.5 | 5.5 | 4.0 | 2.3 | about 44 rad/s |
| 48 V | 5.5 | 5.5 | 5.5 | 4.8 | about 59 rad/s |

So the 15 V minimum is only a turn-on figure. On 6S the RS05 cannot reach its peak torque even at stall. For
comparison, the ST3025 has about 1.7 N·m left at 5 rad/s and none at 9 rad/s. A real RS05 leg wants 10S–12S (36–44 V).
That means a second battery voltage, or a 12 V converter for the Feetech arms.

**Protocol (CAN 2.0, extended 29-bit ID, 1 Mbps default)**
- **Control command (type 1):** one 8-byte frame per joint carries:
  - target angle (16 bit over ±4π rad)
  - target velocity (±50 rad/s)
  - Kp (0–500 N·m/rad)
  - Kd (0–5 N·m·s/rad)
  - feed-forward torque (±5.5 N·m, carried in the ID field)
- **Reply (type 2):** angle, velocity, torque, temperature, fault bits (undervoltage, overcurrent, overtemperature,
  encoder, stall overload, uncalibrated) and mode.
- **Active reporting:** a type-2 report on a timer, off by default, every 10 ms when on.
- **Other modes:** current, velocity, position (PP and CSP).
- **Other protocols:** a standard-frame MIT protocol and CANopen, switched by command plus a reboot.
- **Bus speed:** 1 Mbps, 500 k, 250 k or 125 k.
- The command maps directly onto the impedance law τ = Kp·(q* − q) + Kd·(q̇* − q̇) + τff, so the policy interface can
  be the same as on full-size robots.

**Manual inconsistencies:**
- The parameter table lists `limit_torque` 17 and `limit_cur` 23, which look copied from the RS01 template.
- The manual warns not to change the torque limit, protection temperature or overtemperature time.
- Several table-of-contents entries are broken links: post-power-off anti-backdrive protection, zero calibration,
  CANopen ID.

**Bus load:** 12 joints × command + reply ≈ 24 frames × about 0.13 ms ≈ 3 ms per cycle at 1 Mbps. That's fine for
50 Hz policies. One bus per leg leaves headroom for 300 Hz or more.

**CAD for studies.** The RS05 is a candidate entry in `robot/actuators/interfaces/standard_parts.py` (`CANDIDATES`).
`standard_parts.py --candidates` writes `candidate-parts.json`, which has the same fields as `standard-parts.json`.
- **STEP:** pinned by URL and sha256; `fetch_sources()` downloads it again if missing.
- **Frame:** output axis +z through the origin; output flange face at z 30.5 with three Ø4 dowel pins on Ø19 up to z 33.5 (the drawing's "spigot dia 19" is that dowel circle); back
  face at z −13.5.
- **Mount holes read from the B-rep,** matching the maker drawing:
  - 6 × M4 on Ø24 on the output flange (`horn`), 3.5 deep.
  - 8 × M3 on Ø41.5 on the front housing, 7 deep.
  - 4 × M3 on Ø38.5 on the back, 10 deep.
- **Mass:** `mass_g` is 191. The STEP is solid inside, so never take mass from volume × density.
- **Limits:** the STEP is one fused solid, so the rotating flange is not a separate body; a clearance study must model
  the output member itself.
- **Not wired into the body:** the body generators and the mount check read only `standard-parts.json`, so the RS05
  is not in the selected body or the motor map.

**Re-read 2026-12-19 for the power layout** (CAN 2.0 manual v1.0 2025-11-25; spec document 2025-06-26; README):
- Rated phase current 2.4 Apk at 1.6 N·m, no-load 0.14 Arms, 17 W rated output, inductance 0.813 mH, driver standby
  ≤ 18 mA. RobStride gives phase currents only, never a DC supply current.
- Faults: undervoltage below 12 V, overvoltage above 60 V, board over 135 °C. `canTimeout` stops a motor whose host goes
  quiet (20000 = 1 s; off by default). `limit_cur` 0-11 A is writable.
- Connector: AMASS XT30PB(2+2)-M on the board, XT30(2+2)-F on the lead. The 120 Ω DIP terminator the manual names sits
  on RobStride's USB-CAN tool, not on the motor.
- Back-driven in damping mode the motor generates power and "requires power supply to prevent overvoltage".
- The README (figures from the 2026-07-13 spec) now lists 1.8 N·m rated; the manual keeps 1.6 N·m.
- Layout and current budget built on these: `robot/electronics/power/rs05_layout.py` (T-56bwsw).
- The 2026-12-20 RS05 torso fit study (`robot/electronics/power/rs05-fit.json`, T-6857fs) used 1 mm voxels, nominal
  margins of 1 mm to fixed parts and 2 mm to sampled moving groups, and main's ST3215 neck (M-y6jmrq). With today's
  chassis and carriers, the search placed a tenth cell in front of the left hip yaw case and left 12 of 22 board
  and port envelopes unplaced. With the carriers removed and today's nine cells retained, the bought-board scenario
  placed the tenth cell, five regulators, two Waveshare adapters at planning height, two CANable 2.0 planning
  envelopes, the IMU and the ADC. The search also placed four spare envelopes of 80 x 50 x 10, 60 x 60 x 8 and
  twice 30 x 30 x 20 mm. In the separate all-board scenario, eight envelopes remained unplaced. They were the
  94 x 68 x 9.8 mm supervisor, 70 x 50 x 15 mm RS05 branch board, XT90 disconnect, XT30 charge port, one dump
  resistor and three bulk capacitors. Across the seven welded pack forms tried, the best result placed nine cells
  in blocks of 5 + 2 + 2. Insertion paths clear fixed parts, earlier placements and the moving hardware at the
  zero-joint pose; mesh Booleans give 0 mm3 overlap for every placed part and spare envelope against fixed parts, the
  sampled moving poses and each other (nearest sampled distances of 1.01 mm fixed and 2.55 mm moving in the
  bought-board scenario). The composed ST3215 neck still interferes with the RS05 shoulder drums. These measurements
  describe the electronics against the study geometry. Custom board design, mounts, wiring, connector access and the
  shell installation sequence carry forward to T-qkhhnx. The ROCK 4D stays in the head.
- Custom boards sized from their components, 2026-12-20 (`robot/electronics/power/rs05_boards.py`, T-qkhhnx; datasheet
  sizes, 1 mm between courtyards, 1.5 mm edge, M3 corner keep-outs, parts on at most 60 % of the board, not routed):
  BMS 58 x 28 mm (BQ76952; its CHG/DSG FETs, 2 + 2 BSC027N10NS5, are the main switch and its SI2325DS P-FETs the
  precharge), distribution 58 x 34 (1025HC40 main fuse, nine 0679L branch and rail fuses, 2 x 470 uF 63 V), brake
  clamp 44 x 30 (TLV3012, one N-FET, LTO50 50 W on a 3 mm plate, the supervisor's D36V28F5) and supervisor 38 x 30
  (RP2040-Zero). The per-branch reverse blockers and limb clamps go: regenerated energy returns to the pack through the
  CHG FET and one central clamp catches it when the pack is full or the main is open. With the ten cells, the bought
  boards, these four, an XT60 service pair and an XT30PW charge port, the torso fit places everything (scenario
  today_plus_one_designed: 0 mm3 overlap, nearest 0.74 mm fixed, 2.55 mm moving, 862 cm3 still free).
- That scenario also took out the spine chassis, which carries the shoulder grips, neck cradle and hip mounts, and
  packed boards 1 mm apart in any orientation. Redone on 2026-12-21 (`rs05-fit.json`, T-qkhhnx):
  - Keeping today's chassis and pelvis cradle and replacing only the front and rear carriers places everything with
    the boards packed loose (chassis_cradle_kept_designed).
  - The mounting allowances changed how many boards the search placed.
    - On plate patches facing the shell openings (2.5 mm plate, 2-3 mm standoffs, 1.5-3 mm band), 7-8 of 17 items
      stayed out.
    - In printed card guides (2 mm rails on the long edges, a 1.5 mm wire band on the short ones),
      the saved `carriers_planned` run left out the 12 V head and 5 V compute regulators.
    - A beam three times as wide changed nothing.
    - The supervisor on the BMS board (74 mm long) made it worse.
    - The supervisor on the brake-clamp board, which already holds its 5 V regulator, made it no worse
      (56 x 42 mm, kept).
  - Owner 2026-12-21, after the measured options: "Move them to the head" (the ROCK 4D's four USB bus adapters and its
    5 V regulator).
  - The head (`rs05_head_fit.py`, `rs05-head-fit.json`; main's head, open maker meshes filled as their convex hulls,
    the neck-yaw link swept over the neck pitch range) has room for one CAN and one servo-bus adapter plus a
    D24V50F5, and not for the other pair.
  - The head the owner accepted in October (M-f78pta) already makes the ROCK 4D's 5 V with a Pololu 2851 (D24V50F5) on
    the 12 V head feed. So the torso's r33 D42V110F5 is dropped, and the distribution board loses a 10 A fuse
    (44 x 44 mm).
  - Result (carriers_final): the tenth cell and the twelve remaining boards and ports fit the torso in card guides
    (0 mm3 overlap; nearest sampled 0.56 mm fixed, 1.68 mm to the neck idler at -60 deg yaw, 1.0 mm between items).
  - The right CAN and servo-bus adapters and the D24V50F5 fit the head (0 mm3, also against the convex hulls; nearest
    0.54 mm to the head skin).
  - The left pair's two USB cables run through the neck.
  - Built (`robot/body/rs05/rs05_power_carriers.py`, overlay manifest and `report.json` under
    `artifacts/robot/body/rs05/carriers/`):
    - A front carrier (cell saddle and strap, four boards, a bracket for the CAN adapter) and a rear carrier (five
      boards and ports, a bracket for the ADC and XT30).
    - 61.5 g printed, against 29.5 g for stage 3 and 4, plus 13.4 g of hardware.
    - Fastened to today's chassis: 4 M2.5 x 10 into four of the six stage-4 sleeves, and 4 M2 x 6 into M2 x 3 inserts
      that replace the front rib's stage-3 clearance sleeves.
    - Boards land 1.3 mm short of their stop and slide into far-end grooves, each held by one M2 x 6 into an insert. Six
      boards and ports with no room for a boss, or no hole, use a cable tie, which is not in the hardware set.
  - The fit rerun on the carriers as built (`rs05_fit.py built`, `rs05-carriers-fit.json`):
    - Every board and the tenth cell sits at 0 to 0.15 mm3 against the carriers (contact at the rails).
    - The 13 insertion prisms had 0 mm³ of occupied voxels. Each starts at the seated outer face and omits
      1.5 mm on all four edges. The check excludes the 1.3 mm slide, bracket installation, strap and board screws.
    - Nearest moving part: 3.57 mm (TTL_L to the neck idler at -60 deg yaw).
    - This assumes components stay 1.2 mm in from each board's long edges, where the rails sit.
  - Head bracket (`robot/body/rs05/rs05_head_power_bracket.py`, overlay manifest and `report.json` under
    `artifacts/robot/body/rs05/head-power/`):
    - One printed part, 11.3 g, holds the right CAN and servo-bus adapters and the D24V50F5 in card guides at their
      head-fit positions.
    - Mounting: the head's compute carrier has no structure behind the ROCK 4D, so the bracket hangs on the fan's three
      M3 x 16 screws, through M3 x 4 inserts that replace the fan's three nuts and washers. That changes main's fan-unit
      step.
    - Clearances: 1.0 mm to the head parts and skin; 12.1 mm to the neck-yaw link over the pitch range.
    - Open:
      - The servo-bus adapter sits 4.9 mm behind the fan, and airflow there is unverified.
      - The adapters need right-angle USB plugs.
      - Four adapters use all four Type-A ports listed in `rs05-layout.json`. Other head USB needs remain open.
  - Owner 2026-12-21 (M-m9wj6t, delegated "whatever you recommend"): the limbs keep four 20 A fuses with one
    shared brake clamp, one dump resistor and two shared bulk capacitors, in place of the brief's four reverse
    blockers and local clamps. Risk carried to the electronics round: a limb whose fuse has opened has no path to the
    clamp, so back-driven energy lands only in that limb's driver capacitors.
  - Owner 2026-12-21 (M-m3b5bp): charging (XT30PW on the rear bracket, 2-5.5 mm behind the back shell's inside face)
    and the XT60 service disconnect (4-10 mm behind it) are reached with the back shell off. No shell opening for
    now; any later opening is shown as renders first. Plug mating clearance with the shell off is not measured: the
    1.5 mm wire bands are allowances only.
  - Open:
    - The front chassis screws engage 1.5 mm (2.95 mm reference), because the cells sit 0.25 mm behind the rib.
    - 15 sleeves have under 90 % spacer support.
    - 8 boss walls are under two lines (worst 0.50 mm).
    - No FEM yet.

### Narrower than the RS05, complete and on an existing rail (read 2026-12-05 / 06)

The RS05 elbow grew the arm mostly in width (its 44 mm length across a 55 mm arm), so the elbow search asked for a
complete actuator (motor, gearbox, encoder, driver) clearly shorter than 44 mm that runs on one of the two rails the
robot has: 36 V (10S, the RS05s) or the 11.1 V 3S pack (the bus servos). No extra rail (owner 2026-12-06).

- **RS05 is RobStride's smallest.** The RS00 is 57 × 57 × 51 mm, 310 g; the EL05 is 46 × 46 × 44 mm, 242 g.
- **Damiao DM-J3507-2EC, 48 V version: the one complete fit.** Ø46 × 37.9 mm (36.9 without the Ø30 × 1 output boss),
  about 150 g, 7:1, 3 / 0.8 N·m peak / rated, 24-48 V, 900 rpm no-load at 48 V (about 675 rpm at 36 V, scaled). Driver
  and two 14-bit encoders built in, CAN. Output: 6 × M3 on Ø24, Ø25 locating, one Ø3 dowel; case: 4 × M3 on Ø41 on the
  output face, 4 × M3 on about Ø38 on the back. The 24 V version's driver stops at 32 V. Damiao 2025 selection manual
  pp. 6, 7, 25; damiaokeji.com product page and drawing. Our sidecar entry `dm-j3507` is the 24 V line (48 rad/s), a
  conservative stand-in for the 48 V version on 36 V.
- **CubeMars AKE40-6 KV90 is a motor kit, not an actuator.** Ø51 × 24.5 mm, 140 g, 6:1, 5.5 / 1.8 N·m, 330 rpm at 24 V,
  ships with a rear magnet only; both mounts (6 × M2.5 on Ø32 case, 6 × M2.5 on Ø16 output) on the front face. CubeMars'
  only listed driver (AK48-2405-2D-A2, Ø48 × 9.5 mm, encoder chip facing the rear magnet) is 15-28 V, and no CubeMars
  board above 28 V fits it. On 36 V it needs a third-party board such as the moteus-c1 (10-51 V, 38 × 38 × 9 mm, on-axis
  AS5047P), which makes it about Ø51 × 36-40 mm: no narrower than the DM-J3507. Dropped.
- **Nothing complete is specified for the 11.1 V rail** (Damiao's small driver starts at 4S, CubeMars at 15 V).
- Others checked: CubeMars AK40-10 (Ø53 × 40.2, 24 V only), SteadyWin GIM3505-8 (reseller data only, peak under 3 N·m
  likely), MyActuator RMD-X2 (28:1, not QDD).

### Deal survey for the RS05 set (2026-12-06)

Shop pages read in a browser (product page or the store's Shopify variant JSON), no purchase, no sign-in; prices
before shipping and duty unless stated. Amazon, Alibaba, Waveshare and RobotShop could not be read (blocked, CAPTCHA,
bot check); none of RobStride, Damiao or Feetech runs a priced web store.

| Motor | Best page price | Next offers |
|---|---|---|
| RobStride RS05 | AIFitLab $103 at 5+ ($110 at 1), ships DDU from China | Seeed $110 (US/DE stock); AliExpress CHF 89.32 + CHF 25.61 to CH; OpenELAB EU EUR 131.38 incl. VAT (Munich stock) |
| Damiao DM-J3507 48 V | AIFitLab / TorqueMicro $130 | OpenELAB US $160.99 (duties and US shipping included); cheaper listings are the 24 V version |
| Feetech STS3250 | WowRobo C002 $43 (far under the others: unconfirmed) | AliExpress 2-packs CHF 54.15 each, free to CH; resellers $85-89 |
| Feetech ST3215-C047 12 V | Seeed $22 (exact SKU 108090003) | Bot'n Roll EUR 19.43; Tinytronics EUR 23 incl. VAT; C018 listings are a different servo |

The DM-J3507 48 V costing more than the RS05 ended its elbow role (owner 2026-12-06: drop it, and use each actuator
type several times).

### RS05-class alternatives, bought and DIY (2026-12-06)

Bought (complete actuators; reseller pages unless marked maker): nothing is both shorter than the RS05 and at least
4 N·m within Ø50.
- **SteadyWin GIM4305-10:** Ø53 × 26 mm, 150 g, 3.82 N·m stall / 1.05 rated, 10:1, about 63 rad/s at 36 V (16.75 rpm/V),
  12-40 V (a full 10S pack is 42 V), CAN / RS-485, $70 backordered (roboticscenter.ai). The one short option.
- **CubeMars AK40-10:** Ø53 × 37 mm, 185 g, 4.1 / 1.3 N·m, 24 V rated (maker page).
- **RobStride EduLite 05:** the RS05's Ø46 × 44 mm body, 242 g, 6 / 1.8 N·m, 9:1, 15-60 V, speed not published, $80
  (Seeed). A cheaper stand-in at RS05 joints if its speed holds.
- Too slow, heavy or driverless: HighTorque HTDW-4438-30 (8 rad/s), CubeMars AK45-10 (19 rad/s), SteadyWin GIM3510-8
  (Ø46 × 51.5, 260 g), MyActuator RMD-X2 (28:1), Unitree GO-M8010, Encos EC-A4310, CubeMars AKE (no driver).

DIY (gaps of §3b): no open design has measured numbers inside 3-7 N·m, 220 g, Ø55 × 45 mm.
- **YHorizon-JM** is the closest measured one: Ø58 × 58 mm, 360 g, 5 N·m held over 5 minutes at 32 V, 5 arcmin, CNC gears,
  24 V design, CERN-OHL-S / GPLv3. A template (two MT6701 vernier encoders, firmware), not a fit.
- **Drivers on 36 V behind a Ø40-50 motor:** moteus-c1 (10-51 V, 20 A, 38 × 38 × 9 mm, encoder on board, $69, open
  KiCad) and probably KRC FOC v2.6 (60 V parts, tested at 25.2 V, $26 at JLC, MIT). ODrive Micro (31 V max) and
  B-G431B-ESC1 (6S) do not run on 36 V.
- **Shortest motor:** WK4310 frameless Ø49 × 13.5 mm, 78 g; its gimbal winding is too slow, a lower-turn winding (WK4310H,
  specs not found) is needed. A one-stage printed planetary or cycloid adds about 12-16 mm.
- **Estimate for a 4310 short joint** (WK4310H, printed 8:1, moteus-c1): Ø52-55 × 36-42 mm, 170-210 g, about 5 N·m
  peak, $118 a unit at qty 10 ($75 with a KRC board), plus 40-80 h of design and about 3 h of build per unit.
  Shorter than the RS05 but wider, not lighter, and cheaper only with a self-made board.

## 3b. DIY and open actuator census (2026-11-25)

The owner pointed out that the first pass in §3a missed most DIY work, especially on YouTube. A wider census now
covers four sources:

| Source | Rows | File |
|---|---:|---|
| GitHub (about 95 API queries, about 900 repos screened) | 54 | `github.csv` |
| Maker sites and Hackaday (Hackaday.io, Instructables, Printables, MakerWorld, Thingiverse, Cults3D) | 52 | `maker-sites.csv` |
| Chinese open hardware (OSHWHub, Gitee, Bilibili, CSDN) and papers | 57 | `chinese-and-papers.csv` |
| YouTube (about 35 searches read in the owner's Chrome, plus the owner's six videos) | 65 | `youtube.csv` |

All four files are in `robot/actuators/torque-survey/diy-census/`. Projects repeat across sources. Numbers are quoted
as each page states them; "est" marks inference. Many rows come from search snippets because MakerWorld, Printables
and OSHWHub block automated fetches. No design has been built or measured by us.

### Findings

- **DIY brushless actuators are plentiful, but most are large.** The typical build is an 8308/8318 pancake motor with
  a printed 7–20:1 planetary or cycloid on an ODrive or moteus driver: 450–1700 g and 10–80 N·m, made for 8–16 kg
  robots. Examples: OpenTorque, OpenQDD, Aaed Musa's internal cycloid and capstan, Caden Kraft, U. Michigan, KRC,
  Berkeley Humanoid Lite 6512, WOLF.
- **Small designs (about 300 g or under, about 60 mm or under) exist but rarely publish torque.** The few that state
  numbers:
  - ODRI module: 150 g and 2.5 N·m at 12 A, 9:1 belt. Proven on Solo and the Bolt biped.
  - Dagor biped (an ODRI / Bolt remix): 188 g hip module, 8:1 belt on 4004 motors, ESP32 Dagor FOC board.
  - YHorizon-JM: 4310 motor with a CNC-machined 8:1 planetary, 57 mm, about 300 g, 3 N·m rated and 6 N·m peak, full
    files. Licence wording changed between sources; check before use.
  - FICO-44: fully printed 30:1, about 1 N·m (author's estimate), about 80 CNY.
- **Small designs with no published mass or torque.** These are templates, not data:
  - 5010 motor: Berkeley Humanoid Lite's 5010 cycloid, N.B.Studio (Berkeley 10:1 cycloid with a 5010 260 KV motor),
    SIROJU's 19:1 cycloid.
  - 4008 motor: Dongil Choi's 8:1 planetary and 27:1 cycloid, SOMA's 40:1 cycloid.
  - Others: TipTap (3506 gimbal motor, 8:1), SeoJin Jeong's X4108 build, Paul Gould's 44 mm cycloid, MakerWorld
    3510 22:1.
- **FOC driver cost ladder.** This decides the price of a DIY joint:
  - Mini_ODrive_AT32F435 (EEWorld / OSHWHub reference design): about 50, CNY assumed. 42 × 42 mm, 12 A peak, encoder
    included. Used in N.B.Studio's "under $20" actuator.
  - Chinese 2804/4310 gimbal-motor boards: ¥30–80. At 1.6–2.5 A they are too weak for leg joints.
  - B-G431B-ESC1: $20–40. Berkeley Humanoid Lite's driver.
  - KRC FOC v2.6: $26.33 for PCB and assembly (the author's on-video cost). STM32G431 + DRV8323RS + MT6816, MIT
    licence, JLC BOM and placement files in the repo.
  - moteus-c1: $69, 20 A peak.
  - ODrive Micro: $81–89.
- **What this means for a printed 4108- or 5010-class joint.** Our own estimate (§3a and the 2026-11-25 notes), not
  measured: parts come to about CHF 60–80 with a KRC-class board, or under $30 with the Mini_ODrive board. Peak torque
  is set by the driver's current limit:
  - About 3.2–3.3 N·m at 12 A (Mini_ODrive), at 10–15:1.
  - About 5.5 N·m at 20 A (moteus-c1 class), at 15:1.
- **Small brushless walkers found.** QihaoGuo's miniature biped uses hobby brushless motors and an ESP32 FOC board;
  no files. Also the Dagor biped, the TipTap biped and the ODRI Bolt. None publishes joint torque data at our scale.
  ToddlerBot (0.56 m, 3.4 kg) and Open Duck Mini (about 42 cm) stay on servos.

## 4. How actuator limits shaped simulated motion

Earlier bodies (35 cm ape and the 21-axis Direct Frame), catalogue curves, rated torque as a hard sustained bound.
These set the training rule; the numbers belong to retired bodies.
- A policy tuned on ideal servos lost about a fifth (35 cm, forward 1.02-1.08 → 0.81-0.85 m in 4 s) to more than half
  (50 cm, 3.45 → 1.48 m in 8 s, yaw drift +0.19 → +0.94 rad) of its forward progress under the catalogue envelope. 50
  PPO updates under the envelope restored 2.56 m and -0.11 rad. Train with the motor envelope in the loop.
- Mass moves alone did not cause the loss; the drive law did (mass-only change: 1.03-1.11 m).
- Quasi-static gait screen (2026-10-08, 3.2 kg in single support): about 1.88 N·m at a 60 mm knee arm and 3.77 N·m at
  a 120 mm hip arm, against 1.57 N·m rated for the STS3250. A 2:1 or 3:1 reduction at an assumed 70% efficiency gives
  2.20 or 3.29 N·m at the rated point; 4:1 gives 4.39 N·m but about 1.97 rad/s no-load. Arithmetic, not duty: the tier
  pick's inverse-dynamics traces of the target motions replace it, and the body is now 4.5 kg.
- Leg joints sat at rated torque on 85-99% of walking frames. A stronger ankle moved the limiter to hip roll (any leg
  at rated 91.8% → 87.6% forward; hip roll 26.3% → 39.6%). Stance load and foot placement drive it, not one motor.
- Sim actuator coupling worth having (2026-09-21 proposal, now in the training plant in part): command delay
  (0-40 ms, 100 ms as a stress case), slew and overspeed guard, voltage-aware four-quadrant torque cap
  (tau_cap = tau_stall x (1 - |dq| / dq_no_load) x clamp(V / 12, 0, 1), a proxy, not a datasheet law), and a pack RC
  voltage update. Friction, backlash, winding resistance, thermal constants and bus delay are unmeasured; keep them as
  named sensitivities until a bench gives data.

## 5. First bench (prepared, not run)

Purpose: whether the rated torques used in training hold on a real joint, and real delay, response and
voltage-dependent speed for the plant.
- Kit: one servo per tier with horn and lead; Feetech FE-URT-2 USB-to-TTL adapter; a current-limited 12 V supply with
  voltage and current readout and an all-source disconnect; the servo restrained on a 100 mm lever with known masses
  and an independent angle reference.
- Steps: ID discovery at 1 Mbps, then read voltage, temperature, position and error status, no motion first. Small
  reversible steps at 12 V then 10 V, then gravity loads of about 0.3 / 0.6 / 0.9 N·m. Log command time, external
  angle, reported state, terminal voltage and current and case temperature on one clock. Torque =
  9.80665 x (m_payload x r + m_lever x r_com) x cos(angle).
- Interface cautions: connect only the adapter's TTL 3-pin port, never RS485. Pin order from the C018 spec is GND, Vcc,
  signal; meter the connector end to end before power. The adapter's USB power path is unresolved, and a USB cable is
  not a disconnect. The pack must never feed a servo directly during bench work.
- Sole friction on the same rig: TPU sole coupons at about 5, 11 and 22 N normal load, three pulls each, as breakaway
  and sliding ranges.

## 6. Servo protocol

- Manufacturer FTServo_Python is the protocol reference and first bench SDK; LeRobot's motor layer for datasets later.
  Do not write another decoder. An offline cross-check (2026-09, synthetic packets, no hardware) found the
  manufacturer helpers, LeRobot and our own C framing agreeing on every read, write and sync-write case and on all
  65,536 raw words for sign conversion.
- Register map used: position / speed / load at 56 / 58 / 60, voltage / temperature 62 / 63, status / moving 65 / 66,
  current 69. Position and speed sign bit 15, load sign bit 10. The manufacturer SDK caps packets at 250 bytes; our two
  buses stay under 30 rows.
- Unverified per part: LeRobot `sts3215` expects model number 777 and 4096 counts; the C018 spec writes 360° / 4095
  with midpoint 2047; velocity units are unverified. LeRobot calibration routines write registers: do not run them for a
  read-only identity check. Record identity, firmware, mode and original settings before any configuration change.
- **Hand servo (survey 2026-12-07, shop pages, nothing measured):**
  - No micro servo on the Feetech protocol runs at 12.6 V. SCS0009, Waveshare SC09 and STS3032 are 6 V parts. The 12 V
    parts found are arm-servo sized, such as the STS3020 at 40 x 20 x 40 mm and 62 g.
  - Lead: Feetech STS3032. 23.2 x 12.1 x 28.5 mm, 20 g, 4.8-6 V, stall 4.5 / rated 1.5 kg·cm at 6 V, 12-bit magnetic
    encoder, about $40 ([aifitlab](https://aifitlab.com/collections/feetech/products/feetech-sts3032-servo-motor)).
  - It needs its own 6 V buck on the bus, sharing the data line. Waveshare sells a 9-36 V to 6 V / 7.2 V serial-bus buck
    adapter for this ([waveshare](https://www.waveshare.com/product/modules/dc-buck-adapter-7.2v.htm)). Its data
    pass-through is not yet confirmed from a pinout.
  - Cheaper fallback: SCS0009, 2.3 kg·cm, potentiometer, about $9.
  - Robotis XC330 / XL330 would bring a second protocol and are rated to 12.0 V / 6 V.
  - The ear and shaft dimensions of the STS3032 are not confirmed. Read a Feetech drawing before detail CAD.

## 7. Power and energy

- Sizing model (2026-09-27, still the method): battery_kg = t x (P_fixed + p x dry_kg) / (e - t x p), with p about
  15 W/kg walking (ToddlerBot: 50 W at 3.4 kg, not a law), e = 160 usable Wh/kg (80% of nominal). [inferred] For the
  4.5 kg body at 15 W/kg plus the 28 W electronics reserve, about 95 W walking: 162 Wh nominal (about 130 Wh usable)
  gives roughly 1.3-1.4 h. A real duty trace replaces this.
- One energy hour is not one walking hour: ToddlerBot's longest uninterrupted walk was 19 min before motor heating
  changed behaviour.
- A pack must also deliver peak current and tolerate sag and heat; Wh and a C-rate label are not evidence that the
  rail or wiring is adequate.
- Regulator and connector lessons from the 2026-09 logic-board study (that board is superseded by the R33 power
  design): a buck converter's current limit can exceed the inductor's Irms rating, so the inductor rating is not a
  fault guarantee; ceramic capacitance falls with DC bias (a 10 µF 50 V X7R 1210 read about 7.2 µF at 12.6 V);
  1% feedback resistors can push a 5 V rail past 5.25 V at worst case; JST PH (2 A at AWG24) does not carry a 2.6 A
  camera-inclusive 5 V peak, JST XH (3 A, AWG22) does; low-insertion-force crimp contacts (JST SPH-002T-P0.5L) are less
  vibration-resistant and do not belong in a robot harness.

## 8. Rules that held up

1. Plan with rated, not stall.
2. Match voltage first: full-charge pack voltage must sit inside every servo's range; 7.4 V and 12 V variants are
   different parts.
3. Retail prices are comparison points. Compute cost per item and show the owner when one or two items drive the total.
   The early production-volume framing (a $1,000 robot at 1,000 units, 2026-09) is retired by the hobby-build intent.
4. Train with the actuator envelope in the loop.
5. Check identity, spline, connector and CAD per unit; never trust a family name.
6. Read before energising: meter the connector, check the adapter's power path, limit the current, start unloaded and
   restrained.
- **Moving the RS05 slim elbow axis back** (owner's look, 2026-12-06): with today's axis at y −3 the slim RS05 elbow
  grows the arm +9.1 mm wide / +7.7 mm deep; 2 mm back gives +11.3 / +8.7, 4 mm back +13.7 / +10.1. The covers
  follow the drum and the bending cut, so the shift adds size on both axes; it was dropped from the builder.
- **GIM4305-10 at the elbow, measured** (maker page: Ø53 × 32 mm with its driver, not 26; 1.05 / 3.82 N·m; 402 rpm at
  24 V, about 63 rad/s at 36 V by its speed constant; 12-40 V): with the four RS05, elbow grade 4.39 (RS05 4.58,
  STS3250 3.83), elbow heat 0.13× rated over the tapes (RS05 0.09×), worst motion 0.27× (RS05 0.18×), 0 % of the
  knuckle walk past the line, body 5.37 kg (RS05 5.45 kg). Fit not built: it is 12 mm shorter and 7 mm wider in
  diameter than the RS05, and it needs the pack under 40 V.
