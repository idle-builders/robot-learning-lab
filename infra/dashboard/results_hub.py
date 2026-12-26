"""Table-backed results viewer and verified video publisher.

Usage: python infra/dashboard/results_hub.py publish RUN.json|upload|serve
The database is the presentation index. Original native reports remain scientific evidence.
The robot body is not here: it is on 3D Builds pages (robot/body/bom/build_3d_page.py; owner 2026-12-24).
"""

from __future__ import annotations

import argparse
from functools import lru_cache
import gzip
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
from pathlib import Path
import sqlite3
import subprocess
import sys
import mimetypes
from urllib.parse import parse_qs, quote, urlsplit
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout's infra, whatever is installed
from session_inspector import catalog
from infra.storage.archive_config import settings as archive_settings, client as archive_client

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "data" / "results.sqlite"
UI = ROOT / "infra" / "dashboard" / "ui"
CATALOG = ROOT / "data" / "legacy-results-source" / "skill-results.json.gz"
QUALITATIVE = ROOT / "data" / "legacy-results-source" / "qualitative-assessments.json.gz"
BUCKET = archive_settings()["bucket"]
ENDPOINT = archive_settings()["endpoint"]
PREFIX = "robot-learning-lab/results/videos/sha256"
BODY_MAP = "https://claude.ai/artifact/7DJtkWthZi1qK9f8woB4F2"      # the robot body, on 3D Builds pages (ape-cad: references/claude-3d-builds.md)


def git_text(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def source_paths(row):
    value = row.get("source") or []
    return [value] if isinstance(value, str) else list(value)


def source_version(row):
    """Git holds versions: a published version is the commit that holds its sources ('+dirty' when they are uncommitted)."""
    paths = source_paths(row)
    for path in paths:
        if Path(path).is_absolute() or ".." in Path(path).parts or not (ROOT / path).exists():
            raise ValueError(f"source must name existing repository paths: {path}")
    dirty = git_text("status", "--porcelain", "--", *paths) if paths else ""
    commit = git_text("log", "-1", "--format=%H", "--", *paths) if paths else git_text("rev-parse", "HEAD")
    return (commit or git_text("rev-parse", "HEAD")) + ("+dirty" if dirty else "")


def resolve_result_id(db, key):
    if db.execute("SELECT 1 FROM results WHERE id=?", (key,)).fetchone():
        return key
    alias = db.execute("SELECT new_id FROM result_aliases WHERE old_id=?", (key,)).fetchone()
    return alias[0] if alias else key


def design_retirements():
    """Explicit user-directed cleanup, separate from engineering assessment."""
    path = ROOT / "data" / "design-study-retirements.json"
    return json.loads(path.read_text()) if path.exists() else {}


def dashboard_for(row):
    """Keep body records out of learning even when a publisher sets the default dashboard explicitly."""
    if row.get("dashboard") == "design":
        return "design"
    if (row.get("workspace") or "").strip().lower() in {"body", "design", "engineering", "electronics"}:
        return "design"
    if any(isinstance(s.get("payload"), dict) and s["payload"].get("kind") in ("design_catalog", "body_view")
           for s in row.get("sections", [])):
        return "design"
    return "learning"


def archive_dashboard(row):
    name = row["id"]
    if re.search(r"policy|training|learning|rollout|perception|planning|walk|gait|imitation|teacher|balance|control", name, re.I):
        return "learning"
    if re.search(r"engineering|cad|actuator|morphology|mechanical|shell|skin|rated-leg|torso|deltoid", name, re.I):
        return "design"
    if row["kind"] == "Engineering":
        return "design"
    if row["kind"] in {"Learning", "Reference", "Perception and planning"}:
        return "learning"
    # Old unlabelled morphology/package studies belong with mechanical evidence.
    return "design" if re.search(
        r"morphology|torso|deltoid|shell|skin|rated-leg|compact-relocated|architecture|serial-scale|engineering|cad|actuator",
        row["id"], re.I) else "learning"


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def connect() -> sqlite3.Connection:
    DB.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript("""
    CREATE TABLE IF NOT EXISTS results (
      id TEXT PRIMARY KEY, title TEXT NOT NULL, area TEXT NOT NULL DEFAULT '',
      status TEXT NOT NULL DEFAULT '', summary TEXT NOT NULL DEFAULT '',
      observation TEXT NOT NULL DEFAULT '', measurements TEXT NOT NULL DEFAULT '',
      limitations TEXT NOT NULL DEFAULT '', body TEXT NOT NULL DEFAULT '',
      provenance TEXT NOT NULL DEFAULT '', matrix_json TEXT,
      updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    );
    CREATE TABLE IF NOT EXISTS clips (
      id TEXT PRIMARY KEY, result_id TEXT NOT NULL REFERENCES results(id) ON DELETE CASCADE,
      title TEXT NOT NULL, role TEXT NOT NULL DEFAULT '', body TEXT NOT NULL DEFAULT '',
      observation TEXT NOT NULL DEFAULT '', source_path TEXT NOT NULL,
      report_path TEXT, trace_path TEXT, sha256 TEXT NOT NULL,
      bytes INTEGER NOT NULL, bucket_key TEXT, verified_at TEXT
    );
    CREATE INDEX IF NOT EXISTS clips_result_idx ON clips(result_id);
    CREATE TABLE IF NOT EXISTS sections (
      result_id TEXT NOT NULL REFERENCES results(id) ON DELETE CASCADE,
      position INTEGER NOT NULL, title TEXT NOT NULL, note TEXT NOT NULL DEFAULT '',
      payload_json TEXT NOT NULL, PRIMARY KEY(result_id,position)
    );
    CREATE TABLE IF NOT EXISTS source_payload (
      result_id TEXT PRIMARY KEY REFERENCES results(id) ON DELETE CASCADE,
      payload_json TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS assets (
      result_id TEXT NOT NULL REFERENCES results(id) ON DELETE CASCADE,
      id TEXT NOT NULL, title TEXT NOT NULL, kind TEXT NOT NULL,
      path TEXT NOT NULL, sha256 TEXT NOT NULL, bytes INTEGER NOT NULL,
      PRIMARY KEY(result_id,id)
    );
    CREATE TABLE IF NOT EXISTS design_study_clips (
      result_id TEXT NOT NULL REFERENCES results(id), clip_id TEXT NOT NULL REFERENCES clips(id),
      PRIMARY KEY(result_id,clip_id)
    );
    """)
    columns = {row[1] for row in db.execute("PRAGMA table_info(results)")}
    if "workspace" not in columns:
        db.execute("ALTER TABLE results ADD COLUMN workspace TEXT NOT NULL DEFAULT 'Control'")
    if "grades_json" not in columns:
        db.execute("ALTER TABLE results ADD COLUMN grades_json TEXT")
    if "dashboard" not in columns:
        db.execute("ALTER TABLE results ADD COLUMN dashboard TEXT NOT NULL DEFAULT 'learning'")
        for result in db.execute("SELECT id,workspace FROM results").fetchall():
            record = dict(result)
            record["sections"] = [{"payload": json.loads(s[0])} for s in db.execute(
                "SELECT payload_json FROM sections WHERE result_id=?", (result["id"],))]
            db.execute("UPDATE results SET dashboard=? WHERE id=?", (dashboard_for(record), result["id"]))
    if "robot_sections_json" not in columns:
        db.execute("ALTER TABLE results ADD COLUMN robot_sections_json TEXT")
    for name in ("study_id", "study_version", "collection_id", "skill_title", "primary_clip_id", "version_at",
                 "source_commit", "legacy_version", "source_path", "history_tag"):
        if name not in columns:
            db.execute(f"ALTER TABLE results ADD COLUMN {name} TEXT")
    for int_col in ("skill_order", "skill_id", "version_id", "version_num"):
        if int_col not in columns:
            db.execute(f"ALTER TABLE results ADD COLUMN {int_col} INTEGER")
    clip_columns = {row[1] for row in db.execute("PRAGMA table_info(clips)")}
    if "clip_num" not in clip_columns:
        db.execute("ALTER TABLE clips ADD COLUMN clip_num INTEGER")
    if "record_kind" not in columns:
        db.execute("ALTER TABLE results ADD COLUMN record_kind TEXT NOT NULL DEFAULT 'result'")
    if "archived_at" not in columns:
        db.execute("ALTER TABLE results ADD COLUMN archived_at TEXT")
    if "archive_reason" not in columns:
        db.execute("ALTER TABLE results ADD COLUMN archive_reason TEXT NOT NULL DEFAULT ''")
    db.execute("CREATE TABLE IF NOT EXISTS result_aliases (old_id TEXT PRIMARY KEY, new_id TEXT NOT NULL)")
    db.commit()
    return db


def normalize_grades(value):
    """Graded assessment (docs/design/evaluation-principles.md): no pass/fail. Accepts a list of
    dimension rows or {"overall": text, "dimensions": [...], "requirement_challenges": [...]}.
    Each dimension row: dimension, grade 0-5 (0 = unknown), optional confidence, trend, reason."""
    if value is None:
        return None
    if isinstance(value, list):
        value = {"dimensions": value}
    if not isinstance(value, dict):
        raise ValueError("grades must be a list of dimension rows or an object")
    dims = value.get("dimensions", [])
    if not isinstance(dims, list):
        raise ValueError("grades.dimensions must be a list")
    for d in dims:
        if not isinstance(d, dict) or not isinstance(d.get("dimension"), str) or not d["dimension"]:
            raise ValueError("each grade needs a nonempty dimension name")
        g = d.get("grade")
        if not isinstance(g, (int, float)) or isinstance(g, bool) or not 0 <= g <= 5:
            raise ValueError(f"grade for {d['dimension']} must be a number from 0 (unknown) to 5 (viable)")
        if d.get("confidence") not in (None, "low", "medium", "high"):
            raise ValueError("confidence must be low, medium or high")
        if d.get("trend") not in (None, "improving", "flat", "regressing", "new"):
            raise ValueError("trend must be improving, flat, regressing or new")
    return {"overall": value.get("overall", ""), "dimensions": dims,
            "requirement_challenges": value.get("requirement_challenges", [])}


def safe_source(name: str, require_exists: bool = True) -> Path:
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or not name.startswith(("artifacts/", ".cache/work/")):
        raise ValueError(f"Invalid clip path: {name}")
    absolute = ROOT / path
    if (require_exists and not absolute.is_file()) or not absolute.resolve().is_relative_to(ROOT):
        raise FileNotFoundError(absolute)
    return absolute


def save_result(db: sqlite3.Connection, row: dict, clips: list[dict]) -> None:
    row = dict(row)
    if dashboard_for(row) == "design":
        raise ValueError("This dashboard is for robot learning; the body is shown on 3D Builds pages "
                         "(robot/body/bom/build_3d_page.py, .agents/skills/ape-cad/references/claude-3d-builds.md)")
    row["source_commit"] = source_version(row)
    required = ("id", "title")
    if any(not isinstance(row.get(k), str) or not row[k] for k in required):
        raise ValueError("Result needs a nonempty id and title")
    if db.execute("SELECT 1 FROM results WHERE id=? AND dashboard='design'", (row["id"],)).fetchone():
        raise ValueError("This id belongs to a retained design record. Choose a different learning result id.")
    db.execute("""INSERT INTO results
      (id,title,area,status,summary,observation,measurements,limitations,body,provenance,matrix_json)
      VALUES (?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET
      title=excluded.title,area=excluded.area,status=excluded.status,
      summary=excluded.summary,observation=excluded.observation,
      measurements=excluded.measurements,limitations=excluded.limitations,
      body=excluded.body,provenance=excluded.provenance,matrix_json=excluded.matrix_json,
      updated_at=CURRENT_TIMESTAMP""",
      (row["id"], row["title"], row.get("area", ""), row.get("status", ""),
       row.get("summary", ""), row.get("observation", ""), row.get("measurements", ""),
       row.get("limitations", ""), row.get("body", ""),
       json.dumps(row.get("provenance", [])), json.dumps(row.get("matrix")) if row.get("matrix") is not None else None))
    for clip in clips:
        source = safe_source(clip["source_path"], require_exists=False)
        if source.is_file():
            size = source.stat().st_size
            digest = digest_file(source)
            if source.stat().st_size != size:
                raise ValueError(f"Clip changed during inventory: {source}")
        else:
            archived = db.execute("""SELECT sha256,bytes FROM clips
                WHERE id=? AND source_path=? AND verified_at IS NOT NULL""",
                (clip["id"], clip["source_path"])).fetchone()
            if archived is None:
                raise FileNotFoundError(source)
            digest, size = archived
        previous = db.execute("SELECT source_path,sha256,result_id FROM clips WHERE id=?", (clip["id"],)).fetchone()
        if previous and (previous["source_path"] != clip["source_path"] or previous["sha256"] != digest):
            raise ValueError(f"Clip ID is immutable; publish a new ID for {clip['id']}")
        db.execute("""INSERT INTO clips
          (id,result_id,title,role,body,observation,source_path,report_path,trace_path,sha256,bytes)
          VALUES (?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET
          title=excluded.title,role=excluded.role,
          body=excluded.body,observation=excluded.observation,
          source_path=excluded.source_path,report_path=excluded.report_path,
          trace_path=excluded.trace_path,sha256=excluded.sha256,bytes=excluded.bytes,
          bucket_key=CASE WHEN clips.sha256=excluded.sha256 THEN clips.bucket_key ELSE NULL END,
          verified_at=CASE WHEN clips.sha256=excluded.sha256 THEN clips.verified_at ELSE NULL END""",
          (clip["id"], row["id"], clip.get("title", clip["id"]), clip.get("role", ""),
           clip.get("body", ""), clip.get("observation", ""), clip["source_path"],
           clip.get("report_path"), clip.get("trace_path"), digest, size))
        # A retained recording can support another inspection revision without
        # taking it away from the version that originally published it.
        if previous and previous["result_id"] != row["id"]:
            db.execute("INSERT OR IGNORE INTO design_study_clips (result_id,clip_id) VALUES (?,?)",
                       (row["id"], clip["id"]))
        else:
            db.execute("DELETE FROM design_study_clips WHERE result_id=? AND clip_id=?",
                       (row["id"], clip["id"]))
    db.execute("DELETE FROM sections WHERE result_id=?", (row["id"],))
    for position, section in enumerate(row.get("sections", [])):
        db.execute("INSERT INTO sections VALUES (?,?,?,?,?)",
                   (row["id"], position, section["title"], section.get("note", ""),
                    json.dumps(section.get("payload"), ensure_ascii=False)))
    db.execute("INSERT OR REPLACE INTO source_payload VALUES (?,?)",
               (row["id"], json.dumps(row.get("source_payload", row), ensure_ascii=False)))
    grades = normalize_grades(row.get("grades"))
    db.execute("UPDATE results SET grades_json=? WHERE id=?",
               (json.dumps(grades, ensure_ascii=False) if grades is not None else None, row["id"]))
    workspace = row.get("workspace") or ("Perception" if "perception" in row.get("area", "").lower()
                                         else "Control")
    if not isinstance(workspace, str) or not workspace.strip():
        raise ValueError("workspace must be a nonempty name")
    db.execute("UPDATE results SET workspace=? WHERE id=?", (workspace.strip(), row["id"]))
    if row.get("dashboard") not in {None, "learning"}:
        raise ValueError("dashboard must be learning")
    db.execute("UPDATE results SET dashboard=? WHERE id=?", (dashboard_for(row), row["id"]))
    db.execute("UPDATE results SET robot_sections_json=? WHERE id=?",
               (json.dumps(row["robot_sections"]) if row.get("robot_sections") else None, row["id"]))
    skill_id_val = row.get("skill_id") if isinstance(row.get("skill_id"), int) else (int(row["skill_id"]) if str(row.get("skill_id") or "").isdigit() else None)
    study_id = str(skill_id_val) if skill_id_val is not None else (row.get("study_id") or row.get("skill_id"))
    version_num_val = row.get("version_num") if isinstance(row.get("version_num"), int) else None
    if version_num_val is None and isinstance(row.get("version"), int):
        version_num_val = row["version"]
    study_version = str(version_num_val) if version_num_val is not None else (
        str(row["version"]) if row.get("version") is not None else (str(row["study_version"]) if row.get("study_version") is not None else None)
    )
    existing_ver = db.execute("SELECT version_id, version_num, version_at, skill_id FROM results WHERE id=?", (row["id"],)).fetchone()
    version_id_val = row.get("version_id") or (existing_ver["version_id"] if existing_ver else None)
    if version_id_val is None:
        version_id_val = db.execute("SELECT COALESCE(MAX(version_id), 0) + 1 FROM results").fetchone()[0]
    if skill_id_val is None and existing_ver and existing_ver["skill_id"] is not None:
        skill_id_val = existing_ver["skill_id"]
    if version_num_val is None and existing_ver and existing_ver["version_num"] is not None:
        version_num_val = existing_ver["version_num"]
    if version_num_val is None and skill_id_val is not None:
        version_num_val = db.execute("SELECT COALESCE(MAX(version_num), 0) + 1 FROM results WHERE skill_id=?", (skill_id_val,)).fetchone()[0]
    version_at_val = row.get("version_at") or (existing_ver["version_at"] if existing_ver and existing_ver["version_at"] else None)
    db.execute(
        """UPDATE results
           SET study_id=COALESCE(?,study_id),
               study_version=COALESCE(?,study_version),
               skill_id=COALESCE(?,skill_id),
               version_id=COALESCE(?,version_id),
               version_num=COALESCE(?,version_num),
               version_at=COALESCE(?,version_at,CURRENT_TIMESTAMP),
               skill_title=COALESCE(?,skill_title),
               skill_order=COALESCE(?,skill_order),
               primary_clip_id=COALESCE(?,primary_clip_id),
               source_commit=COALESCE(?,source_commit),
               legacy_version=COALESCE(?,legacy_version),
               source_path=COALESCE(?,source_path),
               record_kind=?
           WHERE id=?""",
        (study_id, study_version, skill_id_val, version_id_val, version_num_val, version_at_val,
         row.get("skill_title"), row.get("skill_order"), row.get("primary_clip_id"), row.get("source_commit"), row.get("legacy_version"),
         ", ".join(source_paths(row)) or None,
         "result", row["id"]),
    )
    for clip in clips:
        db.execute(
            "UPDATE clips SET clip_num = COALESCE(clip_num, (SELECT COALESCE(MAX(c2.clip_num), 0) + 1 FROM clips c2)) WHERE id=?",
            (clip["id"],),
        )
    if study_id:
        prior_archive = db.execute("SELECT archived_at,archive_reason FROM results WHERE study_id=? AND archived_at IS NOT NULL LIMIT 1",
                                   (study_id,)).fetchone()
        if prior_archive:
            db.execute("UPDATE results SET archived_at=?,archive_reason=? WHERE id=?", (*prior_archive, row["id"]))
    assets = row.get("assets", [])
    if not isinstance(assets, list):
        raise ValueError("assets must be a list")
    seen = set()
    for asset in assets:
        asset_id = asset["id"]
        if not isinstance(asset_id, str) or not asset_id or asset_id in seen:
            raise ValueError("asset IDs must be distinct nonempty strings")
        seen.add(asset_id)
        asset_digest, asset_bytes = publication_asset_identity(db, row["id"], asset)
        kind = asset.get("kind", "data")
        if kind not in {"image", "model", "data"}:
            raise ValueError(f"Unsupported asset kind: {kind}")
        db.execute("""INSERT INTO assets(result_id,id,title,kind,path,sha256,bytes)
            VALUES (?,?,?,?,?,?,?) ON CONFLICT(result_id,id) DO UPDATE SET
            title=excluded.title,kind=excluded.kind,path=excluded.path,
            sha256=excluded.sha256,bytes=excluded.bytes""",
            (row["id"], asset_id, asset.get("title", asset_id), kind,
             asset["path"], asset_digest, asset_bytes))
    db.execute("DELETE FROM assets WHERE result_id=? AND id NOT IN (SELECT value FROM json_each(?))",
               (row["id"], json.dumps(list(seen))))


def registered_cold_asset_identity(db: sqlite3.Connection, result_id: str, asset: dict) -> tuple[str, int]:
    """Reuse a registered cold identity without restoring or reading its payload."""
    name, sha, size = asset["path"], asset.get("sha256"), asset.get("bytes")
    relative = Path(name)
    if (relative.is_absolute() or ".." in relative.parts or not name.startswith(("artifacts/", "studies/", "robot/", "control/"))
            or not isinstance(sha, str) or re.fullmatch(r"[0-9a-f]{64}", sha) is None
            or type(size) is not int or size < 0):
        raise ValueError(f"A complete unchanged cold asset identity is required: {name} (sha256 {sha!r}, bytes {size!r}); a file missing on disk needs its registered sha256 and bytes, or recreate the file")
    registered = db.execute("SELECT path,sha256,bytes FROM assets WHERE result_id=? AND id=?",
                            (result_id, asset["id"])).fetchone()
    if registered is None or tuple(registered) != (name, sha, size):
        raise ValueError(f"Cold assets must already be registered with the same result, id, path and identity: {name} (asset {asset['id']!r} of {result_id})")
    logical = ROOT / relative
    target = ROOT / ".artifact-store" / "objects" / "sha256" / sha[:2] / sha[2:]
    if logical.parent.resolve() != logical.parent:
        raise ValueError("Cold asset parents must be regular and confined")
    if logical.is_symlink():
        if (Path(os.path.abspath(logical.parent / os.readlink(logical))) != target
                or target.parent.resolve() != target.parent or target.is_symlink()
                or target.exists()):
            raise ValueError("Cold CAS assets require the exact direct missing target")
        retained_path = str(target.relative_to(ROOT))
    elif logical.exists():
        raise ValueError("A cold ordinary asset must be absent")
    else:
        retained_path = name
    index = ROOT / "data" / "blob-store.sqlite"
    if not index.is_file() or index.resolve() != index:
        raise ValueError("A retained local private index is required")
    with sqlite3.connect(index.as_uri() + "?mode=ro", uri=True) as private:
        private.execute("PRAGMA query_only=ON")
        private.row_factory = sqlite3.Row
        route = private.execute("""SELECT f.sha256,f.bytes,f.offset,f.stored_bytes,f.encoding,
            f.pack_key,p.sha256 AS pack_sha256,p.bytes AS pack_bytes,p.manifest_key,p.verified_at
            FROM files f JOIN packs p ON p.key=f.pack_key WHERE f.path=?""",
            (retained_path,)).fetchone()
    if (route is None or (route["sha256"], route["bytes"]) != (sha, size)
            or route["encoding"] != "zlib" or route["offset"] < 0 or route["stored_bytes"] <= 0
            or route["offset"] + route["stored_bytes"] > route["pack_bytes"]
            or re.fullmatch(r"[0-9a-f]{64}", route["pack_sha256"]) is None
            or not route["pack_key"] or not route["manifest_key"] or not route["verified_at"]):
        raise ValueError("An exact SHA/size route in a verified private pack is required")
    return sha, size


def publication_asset_identity(db: sqlite3.Connection, result_id: str, asset: dict) -> tuple[str, int]:
    """Publishing never implicitly restores assets; new or changed assets need local bytes."""
    name = asset["path"]
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts or not name.startswith(("artifacts/", "studies/", "robot/", "control/")):
        raise ValueError(f"Invalid asset path: {name}")
    local = ROOT / relative
    if local.is_file() and local.resolve().is_relative_to(ROOT):
        return digest_file(local), local.stat().st_size
    return registered_cold_asset_identity(db, result_id, asset)


def opened_source_asset(name: str, sha256: str | None = None):
    """Cold browser assets live only for this request in .cache/asset-requests.

    With sha256, the exact registered bytes of an earlier version (blob index or Git)."""
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or not name.startswith(("artifacts/", "studies/", "robot/", "control/")):
        raise ValueError(f"Invalid asset path: {name}")
    if sha256 is not None and re.fullmatch(r"[0-9a-f]{64}", sha256) is None:
        raise ValueError("Invalid asset version")
    from infra.storage.transient_assets import materialized_input
    registered = ()
    if sha256 is None and not (ROOT / path).exists():
        with sqlite3.connect(DB) as db:
            registered = [row[0] for row in db.execute("SELECT DISTINCT sha256 FROM assets WHERE path=?", (name,))]
    return materialized_input(ROOT / path, sha256, registered)


def import_catalog(db: sqlite3.Connection) -> None:
    with gzip.open(CATALOG, "rt", encoding="utf-8") as stream:
        catalog = json.load(stream)
    with gzip.open(QUALITATIVE, "rt", encoding="utf-8") as stream:
        behavior = {item["group_id"]: item for item in json.load(stream)["assessments"]}
    for group in catalog["groups"]:
        matrix = None
        if group.get("matrix", {}).get("path"):
            path = ROOT / group["matrix"]["path"]
            if path.is_file() and path.stat().st_size < 5_000_000:
                matrix = json.loads(path.read_text())
        row = {
            "id": group["id"], "title": group["title"], "area": group.get("area", ""),
            "status": group.get("current_status", ""), "summary": group.get("evaluation", ""),
            "observation": group.get("result", ""), "measurements": group.get("metric", ""),
            "limitations": group.get("limitation", ""),
            "body": group.get("current_policy", {}).get("body", "") if isinstance(group.get("current_policy"), dict) else "",
            "provenance": group.get("evidence", []), "matrix": matrix,
            "source_payload": group,
        }
        sections = []
        for item in group.get("extra_matrices", []):
            path = ROOT / item.get("path", "")
            if path.is_file() and path.stat().st_size < 5_000_000:
                sections.append({"title": item.get("title", path.name), "note": item.get("note", ""),
                                 "payload": json.loads(path.read_text())})
        for key, title in (("overview", "Assessment"), ("latest_training", "Latest training"),
                           ("current_policy", "Current policy"), ("policy_ids", "Policy IDs")):
            if group.get(key):
                sections.append({"title": title, "payload": group[key]})
        if group["id"] in behavior:
            sections.append({"title": "Behavior review", "payload": behavior[group["id"]]})
        row["sections"] = sections
        clips = [{"id": f"{group['id']}:{c['id']}", "title": c.get("title", c["id"]),
                  "role": c.get("role", ""), "body": c.get("body", ""),
                  "observation": c.get("note", ""), "source_path": c["path"],
                  "report_path": c.get("report"), "trace_path": c.get("trace")}
                 for c in group.get("clips", []) if c.get("path")]
        with db:
            save_result(db, row, clips)


@lru_cache(maxsize=1)
def s3_client():
    return archive_client()


def upload(db: sqlite3.Connection, limit: int | None = None, result_id: str | None = None) -> None:
    client = s3_client()
    rows = db.execute("SELECT * FROM clips WHERE verified_at IS NULL AND (? IS NULL OR result_id=?) ORDER BY result_id,id",
                      (result_id, result_id)).fetchall()
    verified = 0
    for row in rows[:limit]:
        source = safe_source(row["source_path"])
        if source.stat().st_size != row["bytes"] or digest_file(source) != row["sha256"]:
            raise ValueError(f"Source changed: {source}")
        key = f"{PREFIX}/{row['sha256'][:2]}/{row['sha256'][2:]}.mp4"
        try:
            response = client.get_object(Bucket=BUCKET, Key=key)
        except client.exceptions.ClientError as exc:
            if str(exc.response.get("Error", {}).get("Code")) not in {"404", "NoSuchKey", "NotFound"}:
                raise
            client.upload_file(str(source), BUCKET, key,
                               ExtraArgs={"ContentType": "video/mp4", "Metadata": {"sha256": row["sha256"]}})
            response = client.get_object(Bucket=BUCKET, Key=key)
        digest = hashlib.sha256()
        count = 0
        try:
            for block in iter(lambda: response["Body"].read(1024 * 1024), b""):
                digest.update(block)
                count += len(block)
        finally:
            response["Body"].close()
        if count != row["bytes"] or digest.hexdigest() != row["sha256"]:
            raise ValueError(f"Bucket read-back mismatch: {key}")
        with db:
            db.execute("UPDATE clips SET bucket_key=?, verified_at=CURRENT_TIMESTAMP WHERE id=?", (key, row["id"]))
        verified += 1
        print(f"Verified {verified}/{min(len(rows), limit or len(rows))}: {row['id']}", flush=True)


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(UI), **kwargs)

    def end_headers(self):
        if not urlsplit(self.path).path.startswith(("/asset", "/artifacts/")):
            self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def json_response(self, value, status=200):
        raw = json.dumps(value, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        parsed = urlsplit(self.path)
        if parsed.path == "/api/sessions":
            retirements = design_retirements()
            with connect() as db:
                published = {row[0] for row in db.execute("SELECT id FROM results")}
                collections = [dict(r) for r in db.execute("SELECT id,title,area,summary,study_id,study_version,archived_at,archive_reason FROM results WHERE (record_kind='collection' OR archived_at IS NOT NULL) AND dashboard='learning'")]
                # Archived studies appear once; their version menu retains the earlier versions.
                version_key = lambda r: tuple((0, int(p)) if p.isdigit() else (1, p) for p in re.split(r"(\d+)", r.get("study_version") or ""))
                latest_archived = {}
                for row in sorted(collections, key=version_key, reverse=True):
                    latest_archived.setdefault(row["study_id"] or row["id"], row)
                collections = list(latest_archived.values())
                for row in collections:
                    row.update(kind="Diagnostics & setup" if row["archived_at"] else "Historical comparison",
                               videos=[], models=[], images=[], data=[], landing=None)
                    if row["archived_at"]:
                        if not row.get("summary"):
                            row["summary"] = row["archive_reason"]
                        row["result_id"] = row["id"]
                    for a in db.execute("SELECT title,kind,path FROM assets WHERE result_id=?", (row["id"],)):
                        row[{"model": "models", "image": "images", "data": "data"}[a["kind"]]].append({"name": a["title"], "url": "/asset?path=" + quote(a["path"], safe="")})
                    for clip in db.execute("SELECT id,title FROM clips WHERE result_id=?", (row["id"],)):
                        row["videos"].append({"name": clip["title"], "clip_id": clip["id"]})
            rows = []
            for row in catalog():
                source_dashboard = retirements.get("artifact_dashboard_overrides", {}).get(row["id"], archive_dashboard(row))
                if row["id"] in published or row["id"] in retirements.get("retired_artifact_ids", []) or source_dashboard != "learning":
                    continue
                rows.append(row)
            return self.json_response({"sessions": collections + rows})
        if parsed.path == "/asset":
            name = parse_qs(parsed.query).get("path", [""])[0]
            version = parse_qs(parsed.query).get("sha", [None])[0]
            if not name.startswith("artifacts/"):
                with connect() as db:
                    if not db.execute("SELECT 1 FROM assets WHERE path=?", (name,)).fetchone():
                        return self.send_error(404, "Asset unpublished")
            try:
                with opened_source_asset(name, version) as path:
                    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
                    self.send_response(200)
                    self.send_header("Content-Type", mime)
                    self.send_header("Content-Length", str(path.stat().st_size))
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.end_headers()
                    with path.open("rb") as stream:
                        while block := stream.read(1024 * 1024):
                            self.wfile.write(block)
                    return
            except (ValueError, FileNotFoundError):
                return self.send_error(404, "Asset unavailable")
            except RuntimeError:
                return self.send_error(503, "Archived asset temporarily unavailable")
        if parsed.path == "/api/preview":
            name = parse_qs(parsed.query).get("path", [""])[0]
            version = parse_qs(parsed.query).get("sha", [None])[0]
            if not name.startswith("artifacts/"):
                with connect() as db:
                    if not db.execute("SELECT 1 FROM assets WHERE path=?", (name,)).fetchone():
                        return self.json_response({"error": "Asset unpublished"}, 404)
            try:
                with opened_source_asset(name, version) as path:
                    if path.suffix.lower() not in {".json", ".jsonl", ".csv", ".tsv", ".md", ".txt", ".log"}:
                        return self.json_response({"error": "Preview unavailable"}, 400)
                    with path.open("rb") as stream:
                        content = stream.read(120_001)
                    return self.json_response({"text": content[:120_000].decode("utf-8", errors="replace"),
                                               "truncated": len(content) > 120_000})
            except (ValueError, FileNotFoundError):
                return self.json_response({"error": "Asset unavailable"}, 404)
            except RuntimeError:
                return self.json_response({"error": "Archived asset temporarily unavailable"}, 503)
        if parsed.path.startswith(("/artifacts/", "/ui/session-inspector/viewer3d.js")):
            from urllib.parse import unquote
            logical_name = unquote(parsed.path.lstrip("/")).replace(
                "infra/dashboard/session-inspector-ui/", "infra/dashboard/session-inspector-ui/", 1)
            if ".." in Path(logical_name).parts:
                return self.send_error(404, "Artifact unavailable")
            if parsed.path.startswith("/artifacts/"):
                try:
                    with opened_source_asset(logical_name) as path:
                        self.send_response(200)
                        self.send_header("Content-Type", mimetypes.guess_type(logical_name)[0] or "application/octet-stream")
                        self.send_header("Content-Length", str(path.stat().st_size))
                        self.send_header("X-Content-Type-Options", "nosniff")
                        self.end_headers()
                        with path.open("rb") as stream:
                            while block := stream.read(1024 * 1024):
                                self.wfile.write(block)
                    return
                except (ValueError, FileNotFoundError):
                    return self.send_error(404, "Artifact unavailable")
                except RuntimeError:
                    return self.send_error(503, "Archived asset temporarily unavailable")
            path = (ROOT / logical_name).resolve()
            if not path.is_file() or not path.is_relative_to(ROOT):
                return self.send_error(404, "Artifact unavailable")
            self.directory = str(ROOT)
            return super().do_GET()
        if parsed.path in {"/design", "/design/"}:            # the design dashboard is retired (owner 2026-12-24)
            self.send_response(302)
            self.send_header("Location", BODY_MAP)
            self.end_headers()
            return
        with connect() as db:
            if parsed.path == "/api/results":
                rows = db.execute("""SELECT r.id,r.title,r.area,r.workspace,r.dashboard,r.robot_sections_json,r.study_id,r.study_version,r.skill_id,r.version_id,r.version_num,r.version_at,r.skill_title,r.skill_order,r.primary_clip_id,
                    (SELECT pc.clip_num FROM clips pc WHERE pc.id=r.primary_clip_id) AS primary_clip_num,
                    r.body,r.record_kind,r.status,r.observation,r.measurements,r.grades_json,r.updated_at,
                    (SELECT COUNT(*) FROM results r2 WHERE r2.study_id=r.study_id) AS version_count,r.source_commit,r.legacy_version,
                    COUNT(c.id)+(SELECT COUNT(*) FROM design_study_clips sc WHERE sc.result_id=r.id) AS clip_count,
                    SUM(c.verified_at IS NOT NULL)+(SELECT COUNT(*) FROM design_study_clips sc JOIN clips cc ON cc.id=sc.clip_id WHERE sc.result_id=r.id AND cc.verified_at IS NOT NULL) AS uploaded_clips,
                    (SELECT COUNT(*) FROM assets a WHERE a.result_id=r.id) AS asset_count
                    ,(SELECT COUNT(*) FROM assets a WHERE a.result_id=r.id AND a.kind='model') AS model_count
                    FROM results r LEFT JOIN clips c ON c.result_id=r.id
                    WHERE r.dashboard='learning' AND r.record_kind!='collection' AND r.archived_at IS NULL GROUP BY r.id ORDER BY COALESCE(r.skill_order, 9999), COALESCE(r.version_num, 0) DESC, COALESCE(r.version_id, 0) DESC, r.updated_at DESC, r.title""").fetchall()
                records = []
                for row in rows:
                    record = dict(row)
                    record["robot_sections"] = json.loads(record.pop("robot_sections_json") or "null")
                    record["grades"] = json.loads(record.pop("grades_json") or "null")
                    records.append(record)
                return self.json_response(records)
            if parsed.path == "/api/result":
                q = parse_qs(parsed.query)
                key = q.get("id", [""])[0]
                ver_id_param = q.get("version_id", [""])[0]
                skill_param = q.get("skill", q.get("skill_id", [""]))[0]
                ver_param = q.get("version", [""])[0]
                row = None
                if ver_id_param and ver_id_param.isdigit():
                    row = db.execute("SELECT * FROM results WHERE version_id=?", (int(ver_id_param),)).fetchone()
                elif skill_param and skill_param.isdigit():
                    if ver_param and ver_param.isdigit():
                        row = db.execute(
                            "SELECT * FROM results WHERE skill_id=? AND (version_num=? OR version_id=?) AND archived_at IS NULL",
                            (int(skill_param), int(ver_param), int(ver_param)),
                        ).fetchone()
                    else:
                        row = db.execute(
                            "SELECT * FROM results WHERE skill_id=? AND archived_at IS NULL ORDER BY version_num DESC, version_id DESC LIMIT 1",
                            (int(skill_param),),
                        ).fetchone()
                elif key:
                    if key.isdigit():
                        row = db.execute("SELECT * FROM results WHERE version_id=? OR id=?", (int(key), key)).fetchone()
                    else:
                        row = db.execute("SELECT * FROM results WHERE id=?", (resolve_result_id(db, key),)).fetchone()
                if row is None or row["dashboard"] != "learning":
                    return self.json_response({"error": "Unknown result"}, 404)
                result = dict(row)
                resolved_key = result["id"]
                result["robot_sections"] = json.loads(result.pop("robot_sections_json") or "null")
                result["provenance"] = json.loads(result["provenance"])
                result["matrix"] = json.loads(result.pop("matrix_json")) if result["matrix_json"] else None
                grades_json = result.pop("grades_json", None)
                result["grades"] = json.loads(grades_json) if grades_json else None
                primary_clip = result.get("primary_clip_id") or ""
                result["clips"] = [dict(c) for c in db.execute(
                    "SELECT * FROM clips WHERE result_id=? OR id IN (SELECT clip_id FROM design_study_clips WHERE result_id=?) ORDER BY CASE WHEN id=? THEN 0 ELSE 1 END, COALESCE(clip_num, 999999), id",
                    (resolved_key, resolved_key, primary_clip))]
                result["assets"] = [dict(a) for a in db.execute("SELECT * FROM assets WHERE result_id=? ORDER BY kind,path", (resolved_key,))]
                result["sections"] = [{"title": s["title"], "note": s["note"],
                                       "payload": json.loads(s["payload_json"])} for s in
                                      db.execute("SELECT * FROM sections WHERE result_id=? ORDER BY position", (resolved_key,))]
                raw_versions = [dict(v) for v in db.execute(
                    """SELECT id,study_version,source_commit,legacy_version,source_path,history_tag,skill_id,version_id,version_num,version_at,title,skill_title,area,body,status,primary_clip_id,grades_json,updated_at,archived_at,
                       (SELECT pc.clip_num FROM clips pc WHERE pc.id=results.primary_clip_id) AS primary_clip_num,
                       (SELECT COUNT(*) FROM clips c WHERE c.result_id=results.id) AS clip_count
                       FROM results WHERE study_id=? AND dashboard=?
                       ORDER BY COALESCE(version_at, updated_at) DESC, COALESCE(version_num, 0) DESC, COALESCE(version_id, 0) DESC""",
                    (result["study_id"], result["dashboard"]))] if result["study_id"] else []
                for v in raw_versions:
                    v["grades"] = json.loads(v.pop("grades_json") or "null")
                result["versions"] = raw_versions
                if result["record_kind"] == "collection":
                    result["variants"] = [dict(v) for v in db.execute("SELECT id,study_id,study_version,title FROM results WHERE collection_id=?", (resolved_key,))]
                return self.json_response(result)
            if parsed.path == "/api/video":
                q = parse_qs(parsed.query)
                clip_id_param = q.get("clip_id", [""])[0]
                key = q.get("id", [""])[0]
                if clip_id_param and clip_id_param.isdigit():
                    row = db.execute("SELECT id, clip_num, bucket_key FROM clips WHERE clip_num=? AND verified_at IS NOT NULL", (int(clip_id_param),)).fetchone()
                elif key and key.isdigit():
                    row = db.execute("SELECT id, clip_num, bucket_key FROM clips WHERE (clip_num=? OR id=?) AND verified_at IS NOT NULL", (int(key), key)).fetchone()
                else:
                    row = db.execute("SELECT id, clip_num, bucket_key FROM clips WHERE id=? AND verified_at IS NOT NULL", (key,)).fetchone()
                if row is None:
                    return self.json_response({"error": "Video not uploaded"}, 404)
                try:
                    client = s3_client()
                    url = (
                        f"/video?id={quote(str(row['id']), safe='')}"
                        if getattr(client, "is_drive_client", False)
                        else client.generate_presigned_url("get_object", Params={"Bucket": BUCKET, "Key": row["bucket_key"]}, ExpiresIn=3600)
                    )
                except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
                    return self.json_response({"error": "Video credentials unavailable"}, 503)
                except Exception as exc:
                    if hasattr(exc, "response"):
                        status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
                        if status == 404:
                            return self.json_response({"error": "Video not uploaded"}, 404)
                        return self.json_response({"error": "Video temporarily unavailable"}, 503)
                    raise
                return self.json_response({"url": url, "clip_num": row["clip_num"], "id": row["id"]})
            if parsed.path == "/video":
                q = parse_qs(parsed.query)
                clip_id = q.get("id", [""])[0]
                source = q.get("path", [""])[0]
                row = (
                    db.execute("SELECT bucket_key FROM clips WHERE id=? AND verified_at IS NOT NULL LIMIT 1", (clip_id,)).fetchone()
                    if clip_id
                    else db.execute("SELECT bucket_key FROM clips WHERE source_path=? AND verified_at IS NOT NULL LIMIT 1", (source,)).fetchone()
                )
                if row is None:
                    return self.json_response({"error": "Video not uploaded"}, 404)
                try:
                    client = s3_client()
                    if getattr(client, "is_drive_client", False):
                        range_hdr = self.headers.get("Range")
                        resp = client.get_object(Bucket=BUCKET, Key=row["bucket_key"], Range=range_hdr)
                        try:
                            status = resp["ResponseMetadata"]["HTTPStatusCode"]
                            self.send_response(status)
                            self.send_header("Content-Type", "video/mp4")
                            self.send_header("Accept-Ranges", "bytes")
                            if resp.get("ContentRange"):
                                self.send_header("Content-Range", resp["ContentRange"])
                            if resp.get("ContentLength") is not None:
                                self.send_header("Content-Length", str(resp["ContentLength"]))
                            self.send_header("Cache-Control", "no-store")
                            self.end_headers()
                            while block := resp["Body"].read(256 * 1024):
                                self.wfile.write(block)
                        except (BrokenPipeError, ConnectionResetError):
                            pass
                        finally:
                            resp["Body"].close()
                        return
                    url = client.generate_presigned_url("get_object", Params={"Bucket": BUCKET, "Key": row["bucket_key"]}, ExpiresIn=3600)
                except (OSError, RuntimeError, subprocess.CalledProcessError):
                    return self.json_response({"error": "Video credentials unavailable"}, 503)
                except Exception as exc:
                    if hasattr(exc, "response"):
                        status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
                        if status == 404:
                            return self.json_response({"error": "Video not uploaded"}, 404)
                        if status == 416:
                            return self.send_error(416, "Requested Range Not Satisfiable")
                        return self.json_response({"error": "Video temporarily unavailable"}, 503)
                    raise
                self.send_response(302)
                self.send_header("Location", url)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                return
        if parsed.path in {"/", "/policies", "/policies/", "/perception", "/perception/", "/planning", "/planning/", "/archive", "/archive/"}:
            self.path = "/index.html"
        super().do_GET()


def remote_view_source() -> str | None:
    """Why this process may not update the remote view, or None when it may: only the main checkout. The export mirrors this database and deletes every bucket key it does not name, so a
    worktree's database (a data/ folder of its own) would replace the remote view (2026-12-08: a
    publish in the hand worktree deleted 101 keys)."""
    if not (ROOT / ".git").is_dir():
        return "not the main checkout (a linked worktree)"
    if not DB.is_file():
        return f"the database is missing ({DB})"
    return None


def refresh_web_snapshot() -> None:
    """Start the remote read-only view's refresh in the background (web_export.py --refresh).

    LAB_WEB_REFRESH=0 skips it, e.g. for a batch of publishes followed by one manual export. Only the main checkout
    refreshes it (remote_view_source)."""
    if os.environ.get("LAB_WEB_REFRESH", "1") == "0":
        return
    if why := remote_view_source():
        print(f"Remote view not refreshed: {why}; it follows main's dashboard")
        return
    log = ROOT / ".cache/web-export/refresh.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as out:
        subprocess.Popen([sys.executable, str(Path(__file__).with_name("web_export.py")), "--refresh"], cwd=ROOT,
                         stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    print(f"Remote view refreshes in the background; log: {log.relative_to(ROOT)}")


def serve(port):
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Results: http://127.0.0.1:{port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("init", "import-catalog", "publish", "upload", "serve"))
    parser.add_argument("input", nargs="?", help="JSON file for publish")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--result-id", help="Limit clip upload to this result, leaving other runs untouched")
    parser.add_argument("--port", type=int, default=8805)
    parser.add_argument("--close-run", type=Path, help="After publishing, declare this completed artifacts run closed; verify/offload native bulk and evict local copies")
    args = parser.parse_args()
    if args.close_run and args.command != "publish":
        parser.error("--close-run applies to publish")
    with connect() as db:
        if args.command == "import-catalog":
            import_catalog(db)
            print("Imported curated results and clip inventory")
        elif args.command == "publish":
            if not args.input:
                parser.error("publish requires a JSON file or '-' for stdin")
            value = json.loads(sys.stdin.read() if args.input == "-" else Path(args.input).read_text())
            with db:
                save_result(db, value, value.get("clips", []))
            print(f"Published {value['id']}: http://127.0.0.1:8805/?result={value['id']}")
            refresh_web_snapshot()
            if args.close_run:
                from infra.storage.storage_lifecycle import finish
                storage = finish(args.close_run)
                print(f"Storage: {storage['state']} ({storage['id']})")
                if storage['state'] != 'cold':
                    print("Originals retained; automatic storage sync will retry: " + storage.get('last_error', ''), file=sys.stderr)
                    return 2
        elif args.command == "upload":
            upload(db, args.limit, args.result_id)
            refresh_web_snapshot()
        elif args.command == "serve":
            serve(args.port)


if __name__ == "__main__":
    raise SystemExit(main())
