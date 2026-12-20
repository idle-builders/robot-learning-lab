# Google Colab GPU infrastructure

GPU simulation, training, evaluation, and smoke tests run on Google Colab runtimes via `google-colab-cli` (`infra/compute/colab_infra.py`) using the Google AI Ultra Compute Unit allowance (2,000 Compute Units/month, priority access to `T4`, `L4`, `G4`, `A100`, and `H100` accelerators, and up to 24-hour background execution).

Because Colab Compute Units are included usage in the Google AI Ultra subscription rather than out-of-pocket per-hour pod charges, GPU smoke checks, evaluations, and training pilots can be used liberally without paid-pod gating, provided each job uses the bounded lifecycle below and releases its runtime on completion.

## Local client environment

Run these commands from the repository root. The bootstrap script
`infra/tools/bootstrap.py` creates `.venv-colab` from
`infra/requirements/colab-macos-arm64.lock`.

```sh
.venv-colab/bin/python infra/compute/colab_infra.py auth-url
.venv-colab/bin/python infra/compute/colab_infra.py auth-exchange --code-file CODE_PATH
.venv-colab/bin/python infra/compute/colab_infra.py status
.venv-colab/bin/python infra/compute/colab_infra.py usage
.venv-colab/bin/python infra/compute/colab_infra.py sessions
.venv-colab/bin/python infra/compute/colab_infra.py output
.venv-colab/bin/python infra/compute/colab_infra.py stop --session NAME_OR_ENDPOINT
```

OAuth2 tokens are stored in the macOS Keychain by `google-colab-cli` (`service_name="google-colab-cli"`), covering both Google Colab (`colaboratory`) and Google Drive (`drive.file`). Keys and tokens must never enter Git, receipts, or worker logs. Session metadata lives in `~/.config/colab-cli/sessions.json`.

## Google Drive archive and worker transport

`infra/compute/colab_infra.py output` (and `transport_s3()`) writes the Git-ignored `infra/compute/serverless/storage_config.py` pointing at the configured private archive (`data/private-archive.json` or `ROBOTLAB_ARCHIVE_*` environment variables).

When `"provider": "gdrive"` is configured (`infra/storage/drive_store.py`), both the long-term cold blob archive (`robot-learning-lab-archive`) and Colab GPU job transport use Google Drive (`https://www.googleapis.com/drive/v3`) with the `quota_project` set in `data/private-archive.json`.

At submission, `presign_job_urls()` pre-creates private placeholder objects under a unique ephemeral `<prefix>` folder on Drive (with no public or link-shared permissions) and issues single-use/bounded pre-authenticated resumable upload session URIs (`uploadType=resumable&upload_id=...`) wrapped in loopback capability URLs (`http://127.0.0.1:<port>/<token>/...`) for the worker payload (`0o600`), while `submit_colab_job()` stages `input.tar.gz` directly onto `/content/colab_job/staged_input.bin` through Colab's `ContentsClient` with SHA-256 verification before starting `runner.py`:

- `input.tar.gz` (`GET` served locally from verified `staged_input.bin`)
- `progress.json` (`GET`, `claim_put`, `put`, `put_urls`)
- `completion.json` (`GET`, `PUT`)
- `runner-result.json` (`GET`, `PUT`)
- `startup-failure.json` (`GET`, `PUT`)
- `evidence.tar.gz` (`GET`, `PUT`)
- `packs/<stage>.tar` and `packs/<stage>.tar.gz` (`GET`, `PUT`)
- `partial/<stage>.pt` (`GET`, `put_urls`)

Zero OAuth access tokens, refresh tokens, or client secrets are ever dispatched to Colab VMs. Workers stream artifacts through the loopback proxy (for Drive) or presigned HTTPS endpoints (for S3) with SHA-256 readback verification, and redact all capability/presigned URLs, proxy tokens, and `upload_id` parameters from retained logs and error tracebacks. On verified terminal restore/fetch (or confirmed unassignment after a pre-dispatch submit failure), the temporary `<prefix>` folder and all objects inside it are deleted from Google Drive; on explicit cancellation or ambiguous allocation failure, transport objects are retained so partial progress and packs remain restorable.

## Bounded GPU job lifecycle

1. **Bundle**: `.venv-colab/bin/python control/wbc/compute/launch.py --pilot PILOT bundle --work DIR` creates a deterministic `input.tar.gz` capsule and `bundle.json`.
2. **Submit**: `.venv-colab/bin/python control/wbc/compute/launch.py --pilot PILOT submit --work DIR [--gpu L4]` records a spend reflection (`infra/storage/spend_guard.py`), uploads and readback-verifies `input.tar.gz`, allocates one Colab GPU VM (default `L4`, or `T4`/`G4`/`A100`/`H100`), stages `input.tar.gz` onto `/content/colab_job/staged_input.bin` via `ContentsClient`, launches `/content/colab_job/runner.py` inside a busy kernel cell tagged as a Colab notebook cell (see below), waits up to 60s for `COLAB_JOB_STARTED`, and disconnects the local WebSocket (`shutdown_kernel=False`).
3. **Self-unassign & deadline watchdog**: Inside the Colab VM, `runner.py` enforces a `hard_deadline_s + 180` watchdog timer; once claim ownership is acquired, its `finally` block uploads `runner-result.json` and sends `POST http://$TBE_RUNTIME_ADDR/unassign` so the VM releases immediately upon job completion or failure. Non-owner pre-claim failures record `PRE_CLAIM_FAILED` (and `startup-failure.json`) only when no peer holds the claim, never releasing a claim owner's runtime.
4. **Sparse status**: `.venv-colab/bin/python control/wbc/compute/launch.py --pilot PILOT status` requires at least 5 minutes between queries and never polls in a background loop. It checks `runner-result.json`, `completion.json`, `progress.json`, `startup-failure.json`, supervisor state, and `list_assignments()`, automatically calling `unassign` when a finished, timed-out, or pre-claim-failed VM is still assigned.
5. **Restore & cleanup**: `infra/lab storage run NAME -- .venv-colab/bin/python control/wbc/compute/launch.py --pilot PILOT restore --evidence '{evidence}' --work '{work}'` downloads and SHA-256 verifies every stage pack, ensures the VM is unassigned, and deletes the temporary job objects (including unused placeholders) under `output_prefix` from Google Drive. Explicit `cancel` leaves transport objects in place for partial-progress restore.

## How long a detached job stays alive

Detached GPU jobs are designed to stay assigned while the tagged launch cell runs, with no local process, browser or keep-alive attached. The runner releases the runtime on completion and has a watchdog at `hard_deadline_s + 180` seconds. The probes below measured 39–45 minutes with a tagged cell. The planned 1.5–2.5 h range uses the same launch path and remains unmeasured.

This depends on one detail: the launch cell is sent with `metadata.colab.cell_id`, as the Colab web page sends every cell (`_execute_as_colab_cell` in `colab_infra.py`). The Colab kernel proxy on the VM counts only tagged cells as running executions (`colab.active_executions` at `http://172.28.0.12:6000/debug/vars` inside the VM), and Colab reclaims a GPU runtime that has no running execution and no client attached. An untagged cell, which is what `google-colab-cli` 0.8.1 sends, looks idle even while it is busy.

Evidence (2026-12-19, T-8gx52z). The direct cell probes were set to call `/unassign` after 45 min. The launcher soak requested 40 min and used the runner's self-unassignment path.

| Runtime | Cell | Client after start | Result |
|---|---|---|---|
| CPU | untagged | disconnected | ran 45 min |
| T4 | untagged, GPU busy | disconnected | reclaimed after 18-21 min (as the RS05 L4 job after ~20 min) |
| T4 | untagged, prints every 60 s | disconnected | reclaimed after 21-24 min |
| T4 | untagged, plus an in-VM WebSocket to the kernel | disconnected | reclaimed after 18-21 min |
| T4 | untagged | local WebSocket held open | ran 45 min |
| T4 | tagged `colab.cell_id` | disconnected | ran 45 min |
| T4 | `colab_infra.py soak --minutes 40` (tagged, via `submit_colab_job`) | disconnected | assigned 39-42 min, then released itself; 0.88 CU |

Google removed client keep-alive pings from `google-colab-cli` and the Colab VS Code extension on 2026-09-25 (`googlecolab/google-colab-cli` PR 144, `googlecolab/colab-vscode` PR 718): the backend now decides liveness from kernel activity and connections, so there is no ping to send. Colab does not publish its idle timeouts; the FAQ says idle timeouts apply only once code execution terminates.

To recheck liveness after a Colab change, run one detached soak job. It records a spend reflection and runs GPU bursts over the requested duration before releasing itself. The submitted timeout includes a 10-minute buffer and must fit the per-job limit in `infra/config/spend-limits.json`.

```sh
.venv-colab/bin/python infra/compute/colab_infra.py soak --minutes 40 --gpu T4
.venv-colab/bin/python infra/compute/colab_infra.py sessions
```

Record the endpoint ID returned by `soak`. Use sparse foreground `sessions` checks to bracket when that endpoint disappears. Assignment status alone cannot distinguish completion, runner failure and provider reclamation. `usage` reports account-wide assignment counts and balance, so a before-and-after balance change measures the soak's consumption only when it is the sole billable activity.

Never create or launch background Colab polling loops, launchd watchdogs, cron jobs, or automatic retry daemons. Stop on HTTP 429 / quota errors and inspect `colab_infra.py status` before making another request.
