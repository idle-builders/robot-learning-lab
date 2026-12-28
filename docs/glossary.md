# Glossary

Draft, 2026-12-28, waiting for the owner's approval. Rule (owner): every working word is explained here in plain language, and no abbreviation is used with the owner unless they have seen and approved it here.

| Word | What it means | Says no longer |
|---|---|---|
| Ground truth | Joint positions we know to be right, from a source other than our own program, and accepted by the owner's own eyes | |
| Joints | The 18 body points we follow: hips, knees, ankles, shoulders, elbows, wrists, head and so on | keypoints, pose |
| Flat joints (2D) | Where a joint is in the picture: left-right and up-down only | uv |
| Joints in space (3D) | The same with depth, towards or away from the camera. This is what the robot needs | xyz |
| Joint finder | Our program that looks at an ape video and writes down where the joints are, flat and in space. It guesses; it can be wrong. A published picture-understanding model does the looking, and a small part we trained turns that into joints | reader, tracker |
| Ready-made joint finder | The same kind of program, made and published by someone else | tracker, CAST-L, ActionMesh |
| Video maker | The program that makes an ape video from a first picture and a sentence. Ours is Cosmos 3 Super by NVIDIA, used as published | Super, world model, base model |
| Made-up video | A video from the video maker. Nobody knows its true joints | generated clip |
| Painted video | A video where we animated an ape ourselves, so we know its joints, and a program painted fur and forest over it | painted clip, repaint |
| Hand marks | Joints a person clicked on real ape videos. Always flat | labels, annotations |
| Held back | Kept away from the joint finder while it learned, so that testing on it is fair | test set, held-out |
| Checker | Whoever judges whether joints are right. Always say who: the owner, another person, or an AI | viewer, reviewer, evaluator |
| True speed | How fast a video must be played for the movement to be as fast as in reality | clock |
| Bone length change | How much a bone grows or shrinks during a video. Real bones do not, so it shows errors, but a steady bone does not prove a right one | bone variation |
| Idle | Our task list | |
| Codex | The other AI, by OpenAI, that checks the work | |
| Colab | Google's rented computers, included in the owner's subscription | |
| RunPod | Rented computers paid by the hour | |

Abbreviations waiting for approval: 2D, 3D, AI, GPU (the graphics card that does the heavy computing), CAD (computer drawings of parts). All others are written out.
