# Infrastructure

| Folder | Contents |
|---|---|
| `dashboard/` | Results hub server (`results_hub.py serve`, port 8805) and UI, design BOM, session inspector |
| `storage/` | Python package `infra.storage`: Google Drive archive (`drive_store.py`), blob store, storage lifecycle, catalog backup, `move_paths.py`, restore tools |
| `compute/` | Google Colab GPU launcher (`colab_infra.py`, included AI Ultra usage), Drive capability & presigned S3 transport (`s3_artifacts.py`) |
| `tools/` | `bootstrap.py` (environments), `check_repo_names.py` (pre-commit), `memguard.py`, `public_source.py` |
| `config/` | Spend limits, targets, public-source policy |
| `requirements/` | Pinned environments |
| `lab` | `infra/lab storage run|finish|status|sync|clean` |
