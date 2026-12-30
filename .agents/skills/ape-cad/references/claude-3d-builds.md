# Claude 3D Builds: review pages and concepts

Claude 3D Builds (an Artifact type, beta since 2026-12-21) shows a CAD design on a private claude.ai page with measuring, comments on
parts, sections, explode and joints. The owner likes its viewer (2026-12-24). The repo stays the source: a page is generated, disposable
output, and an edit made on a page is feedback to carry into the builder.

## Use it for

- **Showing a section to the owner**: one command makes the page from the body definitions (below).
- **A quick motion check while designing** (`--sweep`): seconds for a limb, one joint at a time in 13 steps, so a touch between steps is
  missed. It agreed with `range_sweep` on the arm (elbow contact 100 deg there, between 91 and 103 here) and found the known ankle
  coupler x shin cover contact (T-ybbswn). The design checks decide.
- **Concepts**: a connector can be written in its CAD language (Partdown) with sizes the owner drags on the page.

Not for: strength (its loads and clamps differ from ours, and it marks imported parts ROUGH), wall thickness (0.64 mm where `walls` found 0.41
on the wrist block), or anything that needs hardware data (screws, sleeves, press, driver access, assembly, heat, BOM).

## Make a page

1. Get the engine, once per release, into your scratchpad: read the type's instructions (`Artifact` list with scope `types`, then read its
   `type_url`), create or read an artifact of that type, and read by `paths` the files its `artifact-type/cli-files.txt` lists, plus that file. Write
   a wrapper that checks `cli.mjs` against the SHA-256 in those instructions on every run (`shasum -a 256 -c` on the Mac), then runs it with
   Node 22+. Take the checksum from nowhere else. Releases change often (three on 2026-12-24); on a mismatch, start this step again. An
   older page may still serve the last release; a new, empty one has the current files. The command takes `CALL FOLDER JSON` since
   the release of 2026-12-30 (`--help CALL`); `build_3d_page.py` uses that form.
2. Generate the folder. The Artifact tool publishes only from the session's working directory or scratchpad, hence `--out`:

   ```sh
   .venv/bin/python -B robot/body/bom/build_3d_page.py --section "Shoulder,Elbow,Hand / wrist" --side R --title "APE0 right arm" \
     --cad SCRATCH/bin/cad --out SCRATCH/pages --sweep
   ```

   It shows the last built body and says when that is out of date. The neck's push link is held still (its motion is too far from a constant ratio), so the page shows it
   overlapping while the head pitches.
3. Look at `look.png`, then publish: `root` = the folder, `file_path` = its `project/main.asm.txt`, `files` = the list in `files.json`, and
   `type_url` for a new page or `url` to update one. Pages start private and contain vendor models; only the owner shares them.

## Update the owner's pages

The RS05 leg set has two pages of its own ([whole robot](https://claude.ai/artifact/5MgRJVs4bybcHscvED24yK),
[right leg](https://claude.ai/artifact/YEbG2V6s3xGQfqqwiqNmhJ)): `legs: rs05` in the list, updated with `APE0_LEGS=rs05` before both commands.

The seven pages on the body map ([pages_3d.json](../../../../robot/body/bom/pages_3d.json)) always show the current design: whoever changes the body updates them in the
same piece of work, before landing (owner 2026-12-24: no separate step or routine afterwards).

1. In the worktree, with main merged in and the body built (`parts.py build`, then `body_manifest.py`: [components](../../../../robot/body/components/README.md)): `.venv/bin/python -B robot/body/bom/pages_3d.py update --out DIR`, DIR in the
   session's working directory or scratchpad, in the background (seconds per unchanged page, about a minute per section, 6 for the whole robot).
   It builds only the pages with a changed part and prints `PUBLISH name: calls/1.json, ...`.
2. For each page: read the artifact once (`action: read`, its `url`, without `paths`, which does not count), then, in the next step, publish the calls in order, each file's JSON being the exact tool input.
   Told that the version is not the latest, read again and resend; never `force`. The owner agreed that these updates replace the page's files and remove
   those of parts that are gone.
3. `pages_3d.py done name --out DIR`. A page left without it is sent again by the next update.

The engine is kept in `.tools/3d-builds/`. A session that cannot publish (Codex, `claude -p`) says in its hand-off which pages are still open. A new
page: add it to `pages_3d.json` and the body map. Changes made on a page are overwritten; the owner's comments stay.

## Movement and finding things

- **Every page with a joint has a Try it tab** (owner 2026-12-24: select a joint on the robot, then drag it; no sliders): each joint has a blue dot. A tap
  turns it orange and frees that joint, the rest stay locked, and every joint keeps the angle it is dragged to. The whole robot has two
  scenes, arms and head / legs, as a scene allows 12 sensors (one per dot), and a pose lasts within its scene. Parts pass through each
  other in it, so it shows motion, never contact. Play it with `CAD tryIt.play OUT/project '{"picture":"PICTURE.png"}'` before publishing; a `push` of 3 N on
  `dotK` stands in for a tap, and one on a part for a drag.
- **Every physical piece is its own part** (owner 2026-12-24, T-m44f9f): the page splits what the manifest holds as one part (a connector's
  `_steel_sleeves`, shim sets, posts of stacked sleeves, a servo's shaft, horn and idler) and names the pieces from the definition's
  `contains`; equal pieces share one file. All 1,069 hardware pieces matched the BOM by size and count, and lie within 0.04 mm of the
  manifest's meshes (M2 x 12 ISO 4762: 0.11). Bought modules, servo cases and boards stay one part. A count that differs is printed as a note.
- **`--overview` makes the whole robot**, every part on its own (1,344 pieces) in simplified shapes: 45 MB, 490 files
  (a page holds at most 512, so equal bought parts share a file), about 6 min. One
  sub-assembly per limb; isolate a limb or part from its row in Parts. Publish it in calls of at most 255 files, `main.asm.txt` last.
- **Pages cannot link to each other**, so an index page does: [APE0 body map](https://claude.ai/artifact/7DJtkWthZi1qK9f8woB4F2)
  (source [body-map.html](body-map.html); `@@IMG@@` is a front view as a data URI). Update a page at its own `url`, so the links
  hold: [whole robot](https://claude.ai/artifact/WqsRzrNw2xKHAq2Lmth4ab), [neck and head](https://claude.ai/artifact/8ngrDLYPLDAtqwCjpvTHkp),
  [right arm](https://claude.ai/artifact/LBXfUEfFaK3ZcfMfVU86wr), [left arm](https://claude.ai/artifact/8TckYe6UfpdyPLt7N6CkMi),
  [torso and pelvis](https://claude.ai/artifact/UkSkVgc1Qma8KwNreSVHjR), [right leg](https://claude.ai/artifact/GCGwABqT34QRX4i3ajcw4Y),
  [left leg](https://claude.ai/artifact/KyLu8gaMGJrpKcNVjFPHN7). Add a new section page to the index.

## Trial: the blue U rebuilt (2026-12-24, T-pbpd4a)

[shoulder-u.part](shoulder-u.part) is `R_shoulder_pitch_to_roll_combined` written completely in Partdown: 86 lines, about 3 s to build. Against the builder's part:
11,219.77 vs 11,219.35 mm3, the same box, 99.98 % of the surface within 0.05 mm (max 0.1 at the recess cusps). In place of the part it passes
the same 13 design checks and `elephant_foot`, with 32 free sharp edges where the builder leaves 8. What it does not replace:

- **Data**: hole positions, sleeve lengths and washers come from the skeleton and the hardware set. Typed in by hand, positions rounded
  by 0.003 mm made the sleeves overlap and failed `geometry` and `gaps`.
- **Resizing**: 5 of 8 size changes (0.5-10 mm or deg) built; hub radius 13.2 and arc radius 15.2 lost a fillet, arc span 115 lost an edge
  name. A line that fails is left out, so read the errors.
- **Shells**: the fitted shells were not tried.
