# Documentation

## Operations

- [Repository structure](operations/repository-structure.md): what lives where, how versions and history work, fresh clone.
- [Working rules](operations/working-rules.md): procedures every agent follows, including the CAD design check.
- [Git and bookkeeping](operations/git-and-bookkeeping.md): versions in Git, process records in `.bookkeeping/`, research by topic, history tags.
- [Public repository and private evidence](operations/public-upstream.md): what may be tracked, the guards, the archive configuration.
- [Storage lifecycle](operations/storage-lifecycle.md): scratch, evidence, offload to Google Drive (`drive_store.py`), catalog backup, fresh clone.
- [Results hub](operations/results-hub.md): the learning dashboard, publishing results, Archive, the remote read-only view.
- [Design studio process](operations/design-studio-process.md): rounds, roles and round cards for a joint design studio.
- [Colab infrastructure](operations/colab-infrastructure.md): Google Colab GPU runtimes (included AI Ultra usage), bounded GPU jobs, Google Drive & S3 transport, teardown.

## Research, by topic

Current best results, numbers, limits and open questions:

- [Landscape and references](research/landscape-and-references.md)
- [Actuators, power and electronics](research/actuators-power-and-electronics.md)
- [Mechanical design](research/mechanical-design.md)
- [Hip shell covering](research/hip-shell-covering.md)
- [Design checks](research/design-checks.md)
- [Low-level control](research/low-level-control.md)
- Map of possible robots (parked), code in [`robot/design_space/`](../robot/design_space/README.md): [the map](research/ape-space.md), [motor study, superseded](research/motor-selection.md)
- Ape movement, code in [`control/ape_movement/`](../control/ape_movement/README.md): [data sources](research/ape-data-sources.md), [movement and physics](research/ape-movement-physics.md), [video generation](research/ape-video-generation.md), [pose trackers](research/ape-pose-trackers.md), [Cosmos](research/ape-cosmos.md)
- [Movement set](research/movement-set.md): ape movements copied onto the robot, and the motors they need
- [Perception and sensing](research/perception-and-sensing.md)
- [High-level behaviour](research/high-level-behaviour.md)

## Design references

- [Design kit](design/design-kit.md): how shells and connectors look and are built (calm parametric shells, two-sided U / H / I / Y connectors); read before any shell or connector work.
- [Evaluation principles](design/evaluation-principles.md): scores, not verdicts; the 0–5 distance-to-viable scale.
- [Artifact storage](design/artifact-storage.md): content store, private archive, cold files, restore.
- [Finished designs](design/finished-designs.md): earlier accepted designs kept in Git history.
