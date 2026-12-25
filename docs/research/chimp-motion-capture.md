# Chimp motion capture

How we get a chimpanzee's 3D motion per move, with a confidence per frame, from which APE0's proportions and motor
needs follow. Owner's direction (2026-12-25): a realistic chimp skeleton model whose joint curves are physically
possible; tracking is an optimization of that model against the videos; reason about what cannot change in a real
skeleton, separate physics from AI artifacts and tracking errors; bring several sources together (generated multi-view
video, CGI-style re-tracking with a 3D chimp model, world models, real chimp footage) and fuse them by how far each can
be trusted; cross-examine each piece with Gemini Neon (`agy`) and iterate.

## 1. What cannot change (the invariants)

| scope | invariant | how it enters |
|---|---|---|
| one video | bone lengths, joint structure (hinge vs ball), joint limits, left = right | one skeleton per video, hard joint bounds |
| one video set (views generated together) | the same chimp: same skeleton, same motion at the same time, static cameras, one floor | one skeleton per set; views share states; per-view camera and time offset |
| all sets | the same species: proportions within growth and individual variation | per-set skeleton pulled to one consensus; consensus pulled to the literature |
| physics | gravity: in flight the centre of mass falls at g and angular momentum is constant; no floor penetration; a supporting foot or hand does not slide; contact forces push only, inside friction; joint speed and acceleration within what muscle can make | soft terms in the fit; their residuals are the artifact detectors |

Literature skeleton: Schoonaert et al. 2007 (J Anat 210:518, PMC2375742), Table 2, 53 chimpanzees, immature (n = 14,
under 12 years) separate: segment lengths as % of stature (trunk + thigh + shank): trunk (acromion to greater
trochanter) 48.8, upper arm 27.1, forearm 27.8, hand 23.6, thigh 26.2, shank 25.0, foot 23.0, head 23.2; segment masses
(% body mass): trunk 55.8, head 6.6, thigh 6.3, upper arm 3.5, shank 2.9, forearm 2.7, foot 1.8, hand 1.6. No breadths
(shoulder, hip) found yet; joint ranges of motion: no chimpanzee table found (PMC4023689: apes' hips abduct and rotate
more), so the limits are anatomical guesses and an open question.

## 2. Where errors come from, and how each shows

| source | examples | signature in the fit |
|---|---|---|
| tracker | left/right swap, occluded joint guessed, jitter, human-model joint offsets on a chimp | one joint, one view, often low confidence, high frequency; the other view disagrees |
| AI video generator | slow or floating flight, a limb that stretches or morphs, views that do not show the same instant, sliding feet, impossible contacts | the views agree with each other but break an invariant: bone length, gravity, no-slip |
| our model | wrong limits, wrong joint structure, wrong proportions | systematic across clips and sets; joints parked at a limit |

The measure is tracking error (model against each view, per frame and joint, in % of the leg's image length), with
each large residual attributed to one of these three by its signature, not a single pass/fail count.

## 3. Sources and what each can be trusted for

| source | strong at | weak at |
|---|---|---|
| generated split-screen video (2-3 views) | any move on demand, views of one instant, 3D | AI artifacts, time (slow motion), physics |
| CGI re-tracking (3D chimp model rendered and compared, silhouettes as well as joints) | dense evidence (whole outline), self-occlusion handled | needs a rigged chimp model (download, ask first) and a renderer (Blender: not installed) |
| synthetic ground truth (our skeleton rendered with known motion) | measuring the tracker's and solver's own error | only as realistic as the render |
| world models (2D, 3D or joints out) | to be found out | to be found out |
| real chimp footage and datasets | real physics and timing | one view, uncontrolled, rights; availability to be checked |

## 4. Stages

Each stage: build, run on the test sets, cross-examine with Gemini Neon (`agy --mode plan --model gemini-4-neon-xhigh`,
read-only) on code and results, fix, rerun. After two rounds without progress, change the setup, not the parameters.

1. Solver with the invariants: per-video skeleton, per-set skeleton, consensus, literature prior, limits, smoothness,
   floor (`control/wbc/agility/chimp_mocap.py`). Exit: converges, tracking error per view reported per frame.
2. Ground truth: render a known skeleton motion from the same cameras, track it, solve it; the recovered error is what
   the pipeline itself costs. Exit: error per joint and view known.
3. Physics terms (gravity in flight, no-slip, contact forces) and residual attribution: tracker vs AI vs model.
4. More evidence per frame: silhouettes (SAM masks we already compute), CGI re-tracking with a chimp model.
5. More sources: several video sets per move in different scenes, a third raised view, real footage, world models.
6. Fusion: every source a likelihood weighted by its measured trust (stage 2), one estimate with a confidence per frame.

## 5. Results

### Stage 1, first runs (2026-12-25)

Three split-screen sets (biped hops, knuckle-walk bounce, chest beat; 4 s, side and front view). Fitting one clip to
convergence (biped hops, 76 s): median tracking error 3.9% of the leg (side 11.6 px, front 7.0 px of a 231 px leg), no
frame over 10%. Earlier runs stopped after effectively one step (150 evaluations) and are void.
