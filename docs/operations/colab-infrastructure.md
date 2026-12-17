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
2. **Submit**: `.venv-colab/bin/python control/wbc/compute/launch.py --pilot PILOT submit --work DIR [--gpu L4]` records a spend reflection (`infra/storage/spend_guard.py`), uploads and readback-verifies `input.tar.gz`, allocates one Colab GPU VM (default `L4`, or `T4`/`G4`/`A100`/`H100`), stages `input.tar.gz` onto `/content/colab_job/staged_input.bin` via `ContentsClient`, launches `/content/colab_job/runner.py` inside a busy kernel cell to maintain Colab activity-based liveness, waits up to 60s for `COLAB_JOB_STARTED`, and disconnects the local WebSocket (`shutdown_kernel=False`).
3. **Self-unassign & deadline watchdog**: Inside the Colab VM, `runner.py` enforces a `hard_deadline_s + 180` watchdog timer; once claim ownership is acquired, its `finally` block uploads `runner-result.json` and sends `POST http://$TBE_RUNTIME_ADDR/unassign` so the VM releases immediately upon job completion or failure. Non-owner pre-claim failures record `PRE_CLAIM_FAILED` (and `startup-failure.json`) only when no peer holds the claim, never releasing a claim owner's runtime.
4. **Sparse status**: `.venv-colab/bin/python control/wbc/compute/launch.py --pilot PILOT status` requires at least 5 minutes between queries and never polls in a background loop. It checks `runner-result.json`, `completion.json`, `progress.json`, `startup-failure.json`, supervisor state, and `list_assignments()`, automatically calling `unassign` when a finished, timed-out, or pre-claim-failed VM is still assigned.
5. **Restore & cleanup**: `infra/lab storage run NAME -- .venv-colab/bin/python control/wbc/compute/launch.py --pilot PILOT restore --evidence '{evidence}' --work '{work}'` downloads and SHA-256 verifies every stage pack, ensures the VM is unassigned, and deletes the temporary job objects (including unused placeholders) under `output_prefix` from Google Drive. Explicit `cancel` leaves transport objects in place for partial-progress restore.

Never create or launch background Colab polling loops, launchd watchdogs, cron jobs, or automatic retry daemons. Stop on HTTP 429 / quota errors and inspect `colab_infra.py status` before making another request.
