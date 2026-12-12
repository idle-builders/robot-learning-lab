# Torso and waist / pelvis: design-check ledger

Where the body's core stands against the owner's goal (Idle T-j4yf5h, M-92z2jd, M-8ggjn3): every check of the parts in
sections `Torso` and `Waist / pelvis` reads clean and the BOM is fully correct. One document, updated in place. Classes as in
`hip-section-design-checks.md`: DEFECT, BY-DESIGN (one line with its measurement in the part's definition notes), TOOLING
(the check reads something it should not count; reported to the design-verification tooling session, M-97jz3x) and OTHER
(another section's file).

Scope: the spine chassis (stage 1), the battery cradle (stage 2), the front power carrier (stage 3), the rear IMU / ADC
carrier (stage 4), their sleeves, screws and threaded sleeves, the front spacers, the cells, fins and insulators. The pelvis
core halves and the chest accent are in section Torso but are Hip's (pelvis_form.py); the neck servo pockets in the chassis
are Neck's (neck_core.py, M-hnkamg).

## Reports

Branch `torso`, `.cache/work/cad-speed/checks/<label>/report.json` in the torso worktree.

| Label | What ran | Scope |
|---|---|---|
| `torso-base` | candidate, library poses, on the body built 2026-12-12 (main d5f593db2) | section Torso, 37 parts |
| `waist-base` | candidate, library poses | section Waist / pelvis, 7 parts |

## Baseline (2026-12-12)

Four legacy printed parts carry nearly every count. Each was built as a union of boxes and cylinders (build_torso_carriers.py,
the cove50 blank-slate builders), then edited by later tasks (torso_screws.py, neck_core.py, a convex-hull cut for the cradle).
Rounding the chassis in place fails: OCC refuses its edges (`ChFi3d_Builder: only 2 faces`, non-manifold edges from the legacy
booleans).

| Part | Free sharp edges | Other main counts |
|---|---|---|
| spine chassis | 945 (7117 mm), 422 corners | walls 0.05 mm (5990 mm2 under 1 line); 93 micro-edges; 50 mm bridge; 4 partial bores (shoulder pitch sleeves break out, 247 deg wrap); 2 x 289 deg (retired back shell); press support 39-57 % on 21 sleeves |
| cradle (stage 2) | 925 (3493 mm), 307 corners | 395 micro-edges, 8 sliver faces; 6 features under 1 line (0.07 mm); walls 0.05 mm |
| front power carrier (stage 3) | 263 (3858 mm) | 84 mm bridge; 12.9 mm3 overlap with the chassis; boss wall 0.71 mm |
| rear IMU / ADC carrier (stage 4) | 48 (678 mm) | boss wall 0.81 mm; unchamfered mating bed edge |

Assembly gaps (real, first logged in `design-checks.md` 2026-11-19, still open):

- The hip yaw servos (ST3215, each carries a whole leg) sit in chassis pockets with none of their 8 M2 case holes screwed. The
  chassis' 8 vertical sleeves for them (z 273.75) are 1.1 mm off the case holes in x.
- The front power carrier has 4 sleeves to the chassis and the chassis 4 opposite, no screws: the chassis sleeve at x +-17,
  y -4.15 runs into the core cells' pockets, so torso_screws.py skips those joints.
- The cradle's 2 front sleeves (x +-17) have no screw; the chassis keeps 3 sleeves of the retired back shell (x +-49.9 and
  x 10.1) with nothing in them.
- Shoulder pitch PA2x10 (8): 1.8 of 3.0 mm engagement; their driver path runs through the chassis (25 mm from the head).

Other counts (pelvis core, accent, neck mounts, front spacers without process) are listed by check below once the rebuild
lands.

## Plan

Rebuild the four printed parts from clean, rounded-by-construction geometry (design kit), keeping every interface: cells and
fins, hip yaw cases (now screwed on both faces), shoulder pitch cheeks, the neck anchor pad, the pelvis core posts, the stage
interface joints, and the yaw bore. Then the front spacers' process, the shoulder pitch screw length and the BOM.
