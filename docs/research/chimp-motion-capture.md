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
| real chimp footage and datasets (below) | real physics and timing; ape-trained trackers | one view, no camera calibration, 2D labels only |

Real-chimp datasets (pages read 2026-12-25; all 2D, none calibrated):

| dataset | what it is | use for us | terms and access |
|---|---|---|---|
| ChimpACT (arXiv 2310.16447) | 163 zoo clips of about 1,000 frames, 25 fps; 16 points, labelled every 10th frame (about 16,000 frames), behaviour labels | real timing: speeds, contact times, flight; measure our trackers on real chimps | CC BY-NC 4.0; request form; about 5 GB release, 12 GB processed |
| OpenApePose (eLife 86873) | 71,868 photos (18,010 chimpanzee), 16 points; a trained HRNet-w48 model in the archive | an ape-trained third tracker; ground truth for the 2D error of our two | MIT; 175 GB on Dryad (login) or Google Drive |
| DeepWild (Zenodo 7414432) | DeepLabCut model for wild Pan, 18 points | a fourth tracker | Zenodo "Other (Open)", GitHub MIT; 57 MB; some training frames not public |
| SynPanZ (arXiv 2611.18674) | 83 Blender clips from a self-made rigged chimp, 2D labels | the rig would serve the CGI route | no download, rig or 3D release found |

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

### Solver on known motion (`chimp_mocap_check.py`, 2026-12-25)

Three scripted motions, tracker-like faults (about 2% of a leg noise, 5% missing, 5% left/right swaps), 72 frames.
Error of the recovered 3D points, % of the leg, median / 90th percentile:

| cameras | hops, arms raised sideways | knuckle-walk, .9 leg/s | chest beat |
|---|---|---|---|
| no perspective (as the solver assumed) | 3.3 / 5.3 | 3.4 / 6.2 | 2.8 / 4.6 |
| real perspective, 8 legs away | 6.6 / 23.3 | 22.2 / 56.8 (not converged) | 5.6 / 10.3 |

This is the solver's own cost, not the trackers' on chimp images. What the test and the reviews changed: tracking
error divided by the fitted camera scale let the skeleton shrink (Gemini); three-angle shoulders and hips lock in poses
the ape uses, now ball joints; one mislabelled frame could start a full spin; body and cameras could tilt together.

### Three split-screen sets (2026-12-25, one skeleton per set, no perspective yet)

Tracking error of the human-model points, % of the leg, median / 90th percentile: hops side 4.3 / 16.7, front 4.2 /
10.5; knuckle-walk 4.7 / 10.4 and 5.7 / 13.9; chest beat 4.3 / 9.8 and 4.6 / 11.5.

- **Generator artifact, proven without any skeleton:** in the hops set the wrists' height above the neck differs
  between the panels by 50-80% of a leg from about frame 35 to 85, in both trackers, and the images show it: hands above
  the head from the side, beside it from the front at the same instant. Split-screen views are not one motion for the
  arms there; section 11 of movement-set.md checked timing only and missed it.
- Knuckle-walk and chest beat have large but steady height gaps between panels: camera perspective and elevation, the
  next change.
- The earlier single-clip figure (3.9%) came from the version whose skeleton could shrink, and is void.
