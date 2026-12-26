"""Google Drive storage adapter exposing a boto3 S3-compatible client interface.

Files and folders are scoped by ``drive.file`` OAuth2 credentials managed by
``google-colab-cli`` and billed to ``quota_project`` in ``data/private-archive.json``.
Ephemeral Colab worker jobs receive capability URLs (pre-minted resumable upload
sessions + ephemeral job-folder download links), never OAuth tokens or secrets.
"""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
from http.client import HTTPException
import io
import json
import mimetypes
import os
from pathlib import Path
import random
import re
import shutil
import sqlite3
import ssl
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CACHE_DB = ROOT / ".cache/drive-archive-index.sqlite"
LOCK_PATH = ROOT / ".cache/drive-archive.lock"
DRIVE_API = "https://www.googleapis.com/drive/v3"
DRIVE_UPLOAD_API = "https://www.googleapis.com/upload/drive/v3"
DRIVE_DOWNLOAD_URL = "https://drive.usercontent.google.com/download"
DRIVE_FOLDER_MIME = "application/vnd.google-apps.folder"
MAX_DESCRIPTION_BYTES = 1000
TRANSPORT_PREFIX = "robot-learning-lab/v1/"
TRANSIENT_HTTP = {408, 500, 502, 503, 504}
DEFAULT_FILE_FIELDS = "id,name,size,sha256Checksum,md5Checksum,modifiedTime,description,appProperties,parents"
MD5_HEX_RE = re.compile(r"^[0-9a-f]{32}$")
CACHE_TTL_S = 60.0

try:
    from botocore.exceptions import ClientError as _BotocoreClientError
except ImportError:  # pragma: no cover - stdlib fallback when botocore is absent

    class _BotocoreClientError(Exception):
        def __init__(self, error_response: dict, operation_name: str):
            self.response = error_response
            self.operation_name = operation_name
            err = error_response.get("Error", {})
            super().__init__(
                f"An error occurred ({err.get('Code', 'Error')}) when calling the {operation_name} operation: "
                f"{err.get('Message', '')}"
            )


ClientError = _BotocoreClientError


def _client_error(status: int, code: str, message: str, operation: str) -> Exception:
    return ClientError(
        {
            "Error": {"Code": str(code), "Message": str(message)},
            "ResponseMetadata": {"HTTPStatusCode": int(status)},
        },
        operation,
    )


_SENSITIVE_QUERY_RE = re.compile(
    r"(?i)((?:^|[?&;\s])(?:upload_id|access_token|refresh_token|id_token|id|token|key|signature|X-Amz-Signature|X-Amz-Credential|X-Amz-Security-Token|X-Goog-Signature|X-Goog-Credential)=)([^&#\s\"'<>]+)"
)
_BEARER_RE = re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._\-~+/=]+")


def _redact_url(text: str) -> str:
    return _BEARER_RE.sub(r"\1REDACTED", _SENSITIVE_QUERY_RE.sub(r"\1REDACTED", text))


def _sanitize_http_error(exc: BaseException) -> BaseException:
    """Redact capability URLs and tokens from urllib exceptions before propagating."""
    from email.message import Message

    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, HTTPError):
            raw_url = getattr(cur, "url", None) or getattr(cur, "filename", None)
            if isinstance(raw_url, str):
                clean_url = _redact_url(raw_url)
                cur.url = clean_url
                cur.filename = clean_url
            raw_msg = getattr(cur, "msg", None)
            if isinstance(raw_msg, str):
                cur.msg = _redact_url(raw_msg)
            if getattr(cur, "hdrs", None) is not None:
                clean_hdrs = Message()
                for k, v in cur.hdrs.items():
                    # Only retry timing is used. Other headers may echo capabilities.
                    if k.lower() == "retry-after" and str(v).strip().isdigit():
                        clean_hdrs[k] = str(v)
                cur.hdrs = clean_hdrs
            fp = getattr(cur, "fp", None)
            if fp is not None:
                try:
                    fp.close()
                except Exception:
                    pass
                cur.fp = None
        elif isinstance(cur, URLError):
            raw_reason = getattr(cur, "reason", None)
            if isinstance(raw_reason, str):
                cur.reason = _redact_url(raw_reason)
            elif isinstance(raw_reason, BaseException):
                _sanitize_http_error(raw_reason)
            if isinstance(getattr(cur, "filename", None), str):
                cur.filename = _redact_url(cur.filename)
        elif isinstance(getattr(cur, "filename", None), str):
            cur.filename = _redact_url(cur.filename)
        if isinstance(cur, OSError) and isinstance(cur.strerror, str):
            cur.strerror = _redact_url(cur.strerror)
        if isinstance(getattr(cur, "err_body", None), str):
            cur.err_body = _redact_url(cur.err_body)
        if getattr(cur, "args", None):
            cur.args = tuple(_redact_url(a) if isinstance(a, str) else a for a in cur.args)
        nxt = cur.__cause__ or cur.__context__
        cur.__cause__ = None
        cur.__context__ = None
        cur = nxt
    return exc


def _read_error_body(exc: HTTPError) -> str:
    # A broken error stream must not expose the original exception via __context__.
    try:
        with exc:
            return exc.read().decode("utf-8", errors="replace")
    except (OSError, HTTPException):
        return "Drive error response interrupted"


def _run_bounded_pool(items, worker_fn, *, max_workers: int = 6) -> list[tuple[object, object]]:
    """Run worker_fn over items with bounded concurrency, cancelling remaining work on first error."""
    item_list = list(items)
    if not item_list:
        return []
    workers = max(1, int(max_workers))
    results: list[tuple[object, object]] = []
    it = iter(item_list)
    in_flight: dict = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        def _fill() -> None:
            while len(in_flight) < workers:
                try:
                    item = next(it)
                except StopIteration:
                    break
                in_flight[pool.submit(worker_fn, item)] = item

        _fill()
        while in_flight:
            done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for fut in done:
                item = in_flight.pop(fut)
                try:
                    results.append((item, fut.result()))
                except BaseException:
                    for rem in list(in_flight):
                        rem.cancel()
                    raise
            _fill()
    return results


def _validate_range_response(
    req_range: str,
    status: int,
    content_range: str | None,
    content_length: str | None,
    expected_total: int | None,
) -> tuple[int, str]:
    """Validate an HTTP 206 Range response against the requested byte range."""
    m_req = re.fullmatch(r"bytes=(\d*)-(\d*)", req_range.strip())
    if not m_req or (not m_req.group(1) and not m_req.group(2)):
        raise _client_error(416, "InvalidRange", f"Invalid Range header: {req_range}", "GetObject")
    if status != 206:
        raise _client_error(502, "BadGateway", f"Expected HTTP 206 for Range request, got {status}", "GetObject")
    if not content_range:
        raise _client_error(502, "BadGateway", "Partial response missing Content-Range header", "GetObject")
    m_resp = re.fullmatch(r"bytes\s+(\d+)-(\d+)/(\d+)", content_range.strip(), flags=re.IGNORECASE)
    if not m_resp:
        raise _client_error(502, "BadGateway", f"Malformed or unknown-total Content-Range header: {content_range}", "GetObject")
    resp_start = int(m_resp.group(1))
    resp_end = int(m_resp.group(2))
    total = int(m_resp.group(3))
    if resp_start > resp_end or total <= 0 or resp_end >= total:
        raise _client_error(502, "BadGateway", f"Invalid Content-Range span: {content_range}", "GetObject")
    if expected_total is not None and expected_total >= 0 and total != expected_total:
        raise _client_error(
            502,
            "BadGateway",
            f"Content-Range total {total} differs from object size {expected_total}",
            "GetObject",
        )
    req_start_s, req_end_s = m_req.group(1), m_req.group(2)
    if req_start_s and req_end_s:
        req_a, req_b = int(req_start_s), int(req_end_s)
        if req_a > req_b:
            raise _client_error(416, "InvalidRange", f"Invalid Range header: {req_range}", "GetObject")
        if req_a >= total:
            raise _client_error(502, "BadGateway", f"Range start {req_a} exceeds total {total}", "GetObject")
        expected_end = min(req_b, total - 1)
        if resp_start != req_a or resp_end != expected_end:
            raise _client_error(
                502,
                "BadGateway",
                f"Content-Range {content_range} does not match requested {req_range}",
                "GetObject",
            )
    elif req_start_s:
        req_a = int(req_start_s)
        if req_a >= total:
            raise _client_error(502, "BadGateway", f"Range start {req_a} exceeds total {total}", "GetObject")
        if resp_start != req_a or resp_end != total - 1:
            raise _client_error(
                502,
                "BadGateway",
                f"Content-Range {content_range} does not match requested {req_range}",
                "GetObject",
            )
    else:
        suffix_n = int(req_end_s)
        if suffix_n <= 0:
            raise _client_error(416, "InvalidRange", f"Invalid suffix Range header: {req_range}", "GetObject")
        if resp_start != max(0, total - suffix_n) or resp_end != total - 1:
            raise _client_error(
                502,
                "BadGateway",
                f"Content-Range {content_range} does not match requested {req_range}",
                "GetObject",
            )
    expected_len = resp_end - resp_start + 1
    if content_length is not None and int(content_length) != expected_len:
        raise _client_error(
            502,
            "BadGateway",
            f"Content-Length {content_length} disagrees with Content-Range length {expected_len}",
            "GetObject",
        )
    return expected_len, content_range.strip()


def _key_hash(bucket: str, key: str) -> str:
    return hashlib.sha256(f"{bucket}/{key}".encode("utf-8")).hexdigest()[:32]


def _encode_description(bucket: str, key: str, metadata: dict | None) -> str:
    meta = {str(k): str(v) for k, v in (metadata or {}).items() if v is not None}
    payload = {"b": bucket, "k": key}
    if meta:
        payload["m"] = meta
    encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=True)
    if len(encoded.encode("utf-8")) > MAX_DESCRIPTION_BYTES:
        encoded = json.dumps({"b": bucket, "k": key}, separators=(",", ":"), ensure_ascii=True)
        if len(encoded.encode("utf-8")) > MAX_DESCRIPTION_BYTES:
            raise ValueError(f"Drive object key exceeds description limit ({len(encoded)} bytes): {key}")
    return encoded


def _decode_description(raw: str | None) -> tuple[str | None, str | None, dict[str, str]]:
    if not raw:
        return None, None, {}
    try:
        data = json.loads(raw)
    except ValueError:
        return None, None, {}
    if not isinstance(data, dict):
        return None, None, {}
    meta = data.get("m") or {}
    return (
        data.get("b"),
        data.get("k"),
        {str(k): str(v) for k, v in meta.items()} if isinstance(meta, dict) else {},
    )


def _parse_rfc3339(value: str | None) -> datetime:
    if not value:
        return datetime.now(timezone.utc)
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _read_body(body) -> bytes:
    if body is None:
        return b""
    if isinstance(body, (bytes, bytearray)):
        return bytes(body)
    if hasattr(body, "read"):
        chunks = []
        while block := body.read(1 << 20):
            chunks.append(block)
        return b"".join(chunks)
    raise TypeError(f"Unsupported Body type: {type(body).__name__}")


def _sha256_path(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while block := stream.read(1 << 20):
            h.update(block)
            size += len(block)
    return h.hexdigest(), size


def _drive_meta_to_s3_headers(meta: dict) -> dict:
    _, _, custom_meta = _decode_description(meta.get("description"))
    # Server checksum always overrides user-supplied metadata.
    if meta.get("sha256Checksum"):
        custom_meta["sha256"] = meta["sha256Checksum"]
    size = int(meta.get("size") or 0)
    etag = meta.get("md5Checksum") or meta.get("sha256Checksum") or meta.get("id", "")
    headers = {
        "ContentLength": size,
        "ETag": f'"{etag}"',
        "LastModified": _parse_rfc3339(meta.get("modifiedTime")),
        "Metadata": custom_meta,
    }
    if meta.get("sha256Checksum"):
        headers["ChecksumSHA256"] = meta["sha256Checksum"]
    return headers


def _extract_credentials_in_process() -> dict:
    from google.auth.transport.requests import Request
    from colab_cli.auth import get_credentials

    sess = get_credentials()
    creds = sess.credentials
    if not creds.valid or (
        creds.expiry and (creds.expiry.replace(tzinfo=timezone.utc) - datetime.now(timezone.utc)).total_seconds() < 300
    ):
        if creds.refresh_token:
            creds.refresh(Request())
            from colab_cli.auth import _save_token_to_keyring

            _save_token_to_keyring(creds.to_json())
    expiry_epoch = (
        creds.expiry.replace(tzinfo=timezone.utc).timestamp() if creds.expiry else time.time() + 3300
    )
    return {
        "token": creds.token,
        "refresh_token": creds.refresh_token,
        "client_id": creds.client_id,
        "client_secret": creds.client_secret,
        "token_uri": creds.token_uri or "https://oauth2.googleapis.com/token",
        "expiry_epoch": expiry_epoch,
    }


def _extract_credentials_via_colab_venv() -> dict:
    colab_python = ROOT / ".venv-colab/bin/python"
    if not colab_python.exists():
        raise RuntimeError(
            "Google Drive archive requires colab-cli credentials via .venv-colab/bin/python "
            "(run infra/compute/colab_infra.py auth-url / auth-exchange)."
        )
    snippet = (
        "import json; from datetime import timezone; "
        "from google.auth.transport.requests import Request; "
        "from colab_cli.auth import get_credentials, _save_token_to_keyring; "
        "c = get_credentials().credentials; "
        "c.refresh(Request()) if not c.valid else None; "
        "_save_token_to_keyring(c.to_json()) if not c.valid else None; "
        "exp = c.expiry.replace(tzinfo=timezone.utc).timestamp() if c.expiry else 0; "
        "print(json.dumps({'token': c.token, 'refresh_token': c.refresh_token, "
        "'client_id': c.client_id, 'client_secret': c.client_secret, "
        "'token_uri': c.token_uri or 'https://oauth2.googleapis.com/token', 'expiry_epoch': exp}))"
    )
    proc = subprocess.run([str(colab_python), "-c", snippet], capture_output=True, text=True, check=True, timeout=30)
    return json.loads(proc.stdout.strip().splitlines()[-1])


class _DriveTokenProvider:
    """Thread-safe local OAuth2 access token provider backed by google-colab-cli Keychain."""

    def __init__(self):
        self._lock = threading.Lock()
        self._cached: dict | None = None

    def _load(self, force_refresh: bool = False) -> dict:
        with self._lock:
            now = time.time()
            if not force_refresh and self._cached and now < float(self._cached.get("expiry_epoch") or 0) - 300:
                return dict(self._cached)
            if (
                force_refresh
                and self._cached
                and self._cached.get("refresh_token")
                and self._cached.get("client_id")
                and self._cached.get("client_secret")
            ):
                try:
                    form = urlencode(
                        {
                            "client_id": self._cached["client_id"],
                            "client_secret": self._cached["client_secret"],
                            "refresh_token": self._cached["refresh_token"],
                            "grant_type": "refresh_token",
                        }
                    ).encode("utf-8")
                    req = Request(
                        self._cached.get("token_uri") or "https://oauth2.googleapis.com/token",
                        data=form,
                        method="POST",
                        headers={"Content-Type": "application/x-www-form-urlencoded"},
                    )
                    with urlopen(req, timeout=20) as resp:
                        refreshed = json.loads(resp.read().decode("utf-8"))
                    self._cached["token"] = refreshed["access_token"]
                    self._cached["expiry_epoch"] = time.time() + int(refreshed.get("expires_in", 3600))
                    return dict(self._cached)
                except Exception:
                    pass
            try:
                creds = _extract_credentials_in_process()
            except ImportError:
                creds = _extract_credentials_via_colab_venv()
            self._cached = creds
            return dict(creds)

    def access_token(self, force_refresh: bool = False) -> str:
        return self._load(force_refresh=force_refresh)["token"]


class _DrivePaginator:
    def __init__(self, drive_client: DriveArchiveClient, op_name: str):
        if op_name != "list_objects_v2":
            raise ValueError(f"Unsupported paginator: {op_name}")
        self._client = drive_client

    def paginate(self, Bucket: str, Prefix: str = "", MaxKeys: int = 1000, **_kwargs):
        token = None
        while True:
            page = self._client.list_objects_v2(
                Bucket=Bucket, Prefix=Prefix, ContinuationToken=token, MaxKeys=MaxKeys
            )
            yield page
            if not page.get("IsTruncated"):
                break
            token = page.get("NextContinuationToken")


def _retry_after_seconds(exc: HTTPError) -> int | None:
    if not exc.headers:
        return None
    raw = str(exc.headers.get("Retry-After") or "").strip()
    if raw.isdigit():
        secs = int(raw)
        if 0 < secs <= 60:
            return secs
    return None


class DriveArchiveClient:
    """S3-compatible object interface backed by Google Drive API v3."""

    is_drive_client = True

    def __init__(
        self,
        bucket: str | None = None,
        quota_project: str | None = None,
        cache_db: Path = CACHE_DB,
        read_timeout: float = 120.0,
    ):
        from infra.storage.archive_config import settings as archive_settings

        cfg = archive_settings()
        self.default_bucket = bucket or cfg.get("bucket") or "robot-learning-lab-archive"
        self.quota_project = quota_project or cfg.get("quota_project")
        if not self.quota_project:
            raise RuntimeError(
                "Configure quota_project in data/private-archive.json or ROBOTLAB_ARCHIVE_QUOTA_PROJECT for Google Drive"
            )
        self.read_timeout = float(read_timeout)
        cache_path = Path(cache_db)
        if cache_path == CACHE_DB:
            qp_slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", self.quota_project)
            cache_path = ROOT / ".cache" / f"drive-archive-{qp_slug}.sqlite3"
        self.cache_db = cache_path
        self.lock_path = self.cache_db.with_suffix(".lock")
        self.create_lock_path = self.cache_db.with_suffix(".create.lock")
        self._tokens = _DriveTokenProvider()
        self._db_lock = threading.RLock()
        self._folder_lock = threading.RLock()
        self._create_lock_depth = 0
        self._ssl_context = ssl.create_default_context()
        self.meta = SimpleNamespace(endpoint_url=DRIVE_API, region_name="auto")
        self.exceptions = SimpleNamespace(ClientError=ClientError)
        self._init_db()

    @contextmanager
    def _locked_db(self):
        self.cache_db.parent.mkdir(parents=True, exist_ok=True)
        with self._db_lock, self.lock_path.open("a+") as flock_handle:
            fcntl.flock(flock_handle, fcntl.LOCK_EX)
            try:
                db = sqlite3.connect(self.cache_db, timeout=60)
                db.row_factory = sqlite3.Row
                try:
                    with db:
                        yield db
                finally:
                    db.close()
            finally:
                fcntl.flock(flock_handle, fcntl.LOCK_UN)

    @contextmanager
    def _remote_create_lock(self):
        self.create_lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self._folder_lock:
            first_entry = self._create_lock_depth == 0
            flock_handle = self.create_lock_path.open("a+") if first_entry else None
            if flock_handle is not None:
                fcntl.flock(flock_handle, fcntl.LOCK_EX)
            self._create_lock_depth += 1
            try:
                yield
            finally:
                self._create_lock_depth -= 1
                if flock_handle is not None:
                    try:
                        fcntl.flock(flock_handle, fcntl.LOCK_UN)
                    finally:
                        flock_handle.close()

    def _init_db(self) -> None:
        with self._locked_db() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS meta (
                  k TEXT PRIMARY KEY,
                  v TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS folders (
                  path TEXT PRIMARY KEY,
                  folder_id TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS transport_shares (
                  prefix TEXT PRIMARY KEY,
                  folder_id TEXT NOT NULL,
                  expires_at_epoch REAL NOT NULL,
                  revoked INTEGER NOT NULL DEFAULT 0,
                  file_ids_json TEXT NOT NULL DEFAULT '[]'
                );
                CREATE TABLE IF NOT EXISTS files (
                  bucket TEXT NOT NULL,
                  key TEXT NOT NULL,
                  file_id TEXT NOT NULL,
                  size INTEGER NOT NULL,
                  sha256 TEXT,
                  md5 TEXT,
                  modified_time TEXT,
                  metadata_json TEXT NOT NULL,
                  is_placeholder INTEGER NOT NULL DEFAULT 0,
                  updated_at_epoch REAL NOT NULL DEFAULT 0,
                  PRIMARY KEY (bucket, key)
                );
                CREATE INDEX IF NOT EXISTS files_file_id_idx ON files(file_id);
                """
            )
            cols = {row["name"] for row in db.execute("PRAGMA table_info(files)")}
            if "updated_at_epoch" not in cols:
                db.execute("ALTER TABLE files ADD COLUMN updated_at_epoch REAL NOT NULL DEFAULT 0")
            ts_cols = {row["name"] for row in db.execute("PRAGMA table_info(transport_shares)")}
            if "file_ids_json" not in ts_cols:
                db.execute("ALTER TABLE transport_shares ADD COLUMN file_ids_json TEXT NOT NULL DEFAULT '[]'")
            stored_qp = db.execute("SELECT v FROM meta WHERE k='quota_project'").fetchone()
            if stored_qp is not None and stored_qp["v"] != self.quota_project:
                raise ValueError(
                    f"Cache DB {self.cache_db} belongs to quota_project {stored_qp['v']!r}, not {self.quota_project!r}"
                )
            if stored_qp is None:
                db.execute("INSERT OR REPLACE INTO meta (k, v) VALUES ('quota_project', ?)", (self.quota_project,))

    def _headers(self, extra: dict | None = None, *, force_refresh: bool = False) -> dict[str, str]:
        hdrs = {
            "Authorization": f"Bearer {self._tokens.access_token(force_refresh=force_refresh)}",
            "X-Goog-User-Project": self.quota_project,
        }
        if extra:
            hdrs.update(extra)
        return hdrs

    def _request_raw(
        self,
        url: str,
        *,
        method: str = "GET",
        data=None,
        headers: dict | None = None,
        timeout: float | None = None,
        close_response: bool = True,
        send_auth: bool = True,
    ):
        req_timeout = timeout or self.read_timeout
        refreshed = False
        is_stream = hasattr(data, "read")
        allow_transient_retry = method.upper() in ("GET", "HEAD", "DELETE", "PATCH")
        terminal_err: BaseException | None = None
        for attempt in range(6):
            req_headers = self._headers(headers, force_refresh=refreshed) if send_auth else dict(headers or {})
            if isinstance(data, (bytes, bytearray)) and "Content-Length" not in req_headers:
                req_headers["Content-Length"] = str(len(data))
            req = Request(url, data=data, method=method, headers=req_headers)
            try:
                resp = urlopen(req, timeout=req_timeout, context=self._ssl_context)
                if not close_response:
                    return resp
                with resp:
                    return resp.status, dict(resp.headers), resp.read()
            except HTTPError as exc:
                err_body = _read_error_body(exc)
                if exc.code == 401 and send_auth and not refreshed and not is_stream:
                    refreshed = True
                    continue
                if exc.code == 429 and allow_transient_retry and not is_stream:
                    delay = _retry_after_seconds(exc)
                    if delay is not None and attempt < 3:
                        time.sleep(delay)
                        continue
                if exc.code in TRANSIENT_HTTP and allow_transient_retry and attempt < 5 and not is_stream:
                    time.sleep(min(2**attempt, 16) + random.uniform(0, 0.5))
                    continue
                exc.err_body = err_body
                terminal_err = _sanitize_http_error(exc)
                break
            except (OSError, HTTPException) as exc:
                if allow_transient_retry and attempt < 5 and not is_stream:
                    time.sleep(min(2**attempt, 16) + random.uniform(0, 0.5))
                    continue
                terminal_err = _sanitize_http_error(exc)
                break
        if terminal_err is not None:
            raise terminal_err
        raise RuntimeError(f"Unreachable retry exit for {_redact_url(url)}")

    def _api_json(self, url: str, *, method: str = "GET", payload: dict | None = None, headers: dict | None = None) -> dict:
        hdrs = dict(headers or {})
        body = None
        if payload is not None:
            hdrs.setdefault("Content-Type", "application/json; charset=utf-8")
            body = json.dumps(payload, ensure_ascii=True).encode("utf-8")
        _, _, raw = self._request_raw(url, method=method, data=body, headers=hdrs, close_response=True)
        return json.loads(raw.decode("utf-8")) if raw else {}

    def _list_drive_query(self, query: str, *, fields: str = DEFAULT_FILE_FIELDS, page_size: int = 1000) -> list[dict]:
        items: list[dict] = []
        page_token: str | None = None
        while True:
            params = {
                "q": query,
                "spaces": "drive",
                "pageSize": str(page_size),
                "fields": f"nextPageToken,files({fields})",
            }
            if page_token:
                params["pageToken"] = page_token
            data = self._api_json(f"{DRIVE_API}/files?{urlencode(params)}")
            items.extend(data.get("files") or [])
            page_token = data.get("nextPageToken")
            if not page_token:
                break
        return items

    def _ensure_folder_path(self, folder_path: str) -> str:
        norm = folder_path.strip("/")
        if not norm:
            raise ValueError("Folder path cannot be empty")
        with self._locked_db() as db:
            row = db.execute("SELECT folder_id FROM folders WHERE path=?", (norm,)).fetchone()
            if row:
                return row["folder_id"]

        with self._remote_create_lock():
            parts = norm.split("/")
            parent_id: str | None = None
            built = []
            for part in parts:
                built.append(part)
                cur_path = "/".join(built)
                with self._locked_db() as db:
                    row = db.execute("SELECT folder_id FROM folders WHERE path=?", (cur_path,)).fetchone()
                    if row:
                        parent_id = row["folder_id"]
                        continue
                safe_name = part.replace("\\", "\\\\").replace("'", "\\'")
                parent_clause = f"'{parent_id}' in parents" if parent_id else "'root' in parents"
                folder_id: str | None = None
                last_err: Exception | None = None
                for attempt in range(4):
                    found = self._list_drive_query(
                        f"name='{safe_name}' and {parent_clause} and mimeType='{DRIVE_FOLDER_MIME}' and trashed=false",
                        fields="id,name",
                        page_size=10,
                    )
                    if len(found) > 1:
                        raise _client_error(409, "Conflict", f"Multiple Drive folders match {cur_path}", "HeadBucket")
                    if found:
                        folder_id = found[0]["id"]
                        break
                    body: dict = {"name": part, "mimeType": DRIVE_FOLDER_MIME}
                    if parent_id:
                        body["parents"] = [parent_id]
                    try:
                        created = self._api_json(f"{DRIVE_API}/files?fields=id,name", method="POST", payload=body)
                        folder_id = created["id"]
                        break
                    except HTTPError as exc:
                        last_err = exc
                        if exc.code == 429:
                            delay = _retry_after_seconds(exc)
                            if delay is not None and attempt < 3:
                                time.sleep(delay)
                                continue
                            raise
                        if exc.code not in TRANSIENT_HTTP or attempt == 3:
                            raise
                        time.sleep(min(2**attempt, 8) + random.uniform(0, 0.5))
                    except (URLError, TimeoutError, OSError) as exc:
                        last_err = exc
                        if attempt == 3:
                            raise
                        time.sleep(min(2**attempt, 8) + random.uniform(0, 0.5))
                if folder_id is None:
                    assert last_err is not None
                    raise last_err
                with self._locked_db() as db:
                    db.execute("INSERT OR REPLACE INTO folders (path, folder_id) VALUES (?,?)", (cur_path, folder_id))
                parent_id = folder_id
            assert parent_id is not None
            return parent_id

    def _parent_and_name(self, bucket: str, key: str) -> tuple[str, str]:
        clean = key.strip("/")
        if "/" in clean:
            parent_rel, name = clean.rsplit("/", 1)
            folder_path = f"{bucket}/{parent_rel}"
        else:
            folder_path, name = bucket, clean
        return self._ensure_folder_path(folder_path), name

    def _cache_upsert_row(
        self,
        db: sqlite3.Connection,
        bucket: str,
        key: str,
        meta: dict,
        *,
        snapshot_epoch: float | None = None,
    ) -> None:
        _, _, custom_meta = _decode_description(meta.get("description"))
        is_ph = 1 if (meta.get("appProperties") or {}).get("p") == "1" and int(meta.get("size") or 0) == 0 else 0
        # Server checksum always takes precedence over user-supplied metadata.
        sha256 = meta.get("sha256Checksum") or custom_meta.get("sha256")
        if meta.get("sha256Checksum"):
            custom_meta["sha256"] = meta["sha256Checksum"]
        row_epoch = float(snapshot_epoch) if snapshot_epoch is not None else time.time()
        db.execute(
            """
            INSERT INTO files (bucket, key, file_id, size, sha256, md5, modified_time, metadata_json, is_placeholder, updated_at_epoch)
            VALUES (?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(bucket, key) DO UPDATE SET
              file_id=excluded.file_id,
              size=excluded.size,
              sha256=excluded.sha256,
              md5=excluded.md5,
              modified_time=excluded.modified_time,
              metadata_json=excluded.metadata_json,
              is_placeholder=excluded.is_placeholder,
              updated_at_epoch=excluded.updated_at_epoch
            WHERE files.updated_at_epoch <= excluded.updated_at_epoch
              AND (files.modified_time IS NULL OR excluded.modified_time IS NULL OR excluded.modified_time >= files.modified_time)
            """,
            (
                bucket,
                key,
                meta["id"],
                int(meta.get("size") or 0),
                sha256,
                meta.get("md5Checksum"),
                meta.get("modifiedTime"),
                json.dumps(custom_meta, separators=(",", ":")),
                is_ph,
                row_epoch,
            ),
        )

    def _cache_upsert(self, bucket: str, key: str, meta: dict) -> None:
        with self._locked_db() as db:
            self._cache_upsert_row(db, bucket, key, meta)

    def _cache_delete(self, bucket: str, key: str) -> None:
        with self._locked_db() as db:
            db.execute("DELETE FROM files WHERE bucket=? AND key=?", (bucket, key))

    def _cache_get(self, bucket: str, key: str) -> dict | None:
        with self._locked_db() as db:
            row = db.execute("SELECT * FROM files WHERE bucket=? AND key=?", (bucket, key)).fetchone()
            return dict(row) if row else None

    def _drive_get_meta(self, file_id: str) -> dict | None:
        url = f"{DRIVE_API}/files/{quote(file_id, safe='')}?fields={quote(DEFAULT_FILE_FIELDS, safe=',')}"
        try:
            return self._api_json(url)
        except HTTPError as exc:
            if exc.code == 404:
                return None
            raise

    def _lookup_drive_by_key(self, bucket: str, key: str, *, operation: str = "HeadObject") -> dict | None:
        kh = _key_hash(bucket, key)
        matches = self._list_drive_query(
            f"appProperties has {{ key='k' and value='{kh}' }} and trashed=false",
            fields=DEFAULT_FILE_FIELDS,
            page_size=20,
        )
        exact = [item for item in matches if _decode_description(item.get("description"))[:2] == (bucket, key)]
        if len(exact) > 1:
            raise _client_error(409, "Conflict", f"Multiple Drive objects match key: {key}", operation)
        if not exact:
            return None
        self._cache_upsert(bucket, key, exact[0])
        return exact[0]

    def _resolve_meta(self, bucket: str, key: str, *, allow_placeholder: bool = False, operation: str = "HeadObject") -> dict:
        cached = self._cache_get(bucket, key)
        stale = cached is None or (time.time() - float(cached.get("updated_at_epoch") or 0) > CACHE_TTL_S)
        must_refresh = stale or cached["is_placeholder"] == 1 or key.startswith(TRANSPORT_PREFIX)
        meta: dict | None = None
        if cached and not must_refresh:
            meta = {
                "id": cached["file_id"],
                "size": str(cached["size"]),
                "sha256Checksum": cached["sha256"],
                "md5Checksum": cached["md5"],
                "modifiedTime": cached["modified_time"],
                "description": _encode_description(bucket, key, json.loads(cached["metadata_json"])),
                "appProperties": {"k": _key_hash(bucket, key), "b": bucket[:32], "p": str(cached["is_placeholder"])},
            }
        else:
            if cached:
                meta = self._drive_get_meta(cached["file_id"])
                if meta is not None:
                    self._cache_upsert(bucket, key, meta)
                else:
                    self._cache_delete(bucket, key)
            if meta is None:
                meta = self._lookup_drive_by_key(bucket, key, operation=operation)
        if meta is None:
            raise _client_error(404, "NoSuchKey", f"The specified key does not exist: {key}", operation)
        is_ph = (meta.get("appProperties") or {}).get("p") == "1" and int(meta.get("size") or 0) == 0
        if is_ph and not allow_placeholder:
            raise _client_error(404, "NoSuchKey", f"The specified key does not exist: {key}", operation)
        return meta

    def sync_index(self, bucket: str | None = None) -> int:
        """Refresh local SQLite index from live Drive without losing newer concurrent uploads."""
        bucket = bucket or self.default_bucket
        sync_started = time.time()
        items = self._list_drive_query(f"trashed=false and mimeType!='{DRIVE_FOLDER_MIME}'")
        seen_keys: dict[tuple[str, str], dict] = {}
        duplicates: list[str] = []
        for item in items:
            ib, ik, _ = _decode_description(item.get("description"))
            if not ib or not ik:
                continue
            if bucket and ib != bucket:
                continue
            pair = (ib, ik)
            if pair in seen_keys:
                duplicates.append(ik)
            else:
                seen_keys[pair] = item
        if duplicates:
            raise _client_error(409, "Conflict", f"Duplicate Drive objects found for keys: {sorted(set(duplicates))[:5]}", "ListObjectsV2")
        with self._locked_db() as db:
            for (ib, ik), item in seen_keys.items():
                self._cache_upsert_row(db, ib, ik, item, snapshot_epoch=sync_started)
            if bucket:
                rows = db.execute("SELECT key, updated_at_epoch FROM files WHERE bucket=?", (bucket,)).fetchall()
                for row in rows:
                    if (bucket, row["key"]) not in seen_keys and float(row["updated_at_epoch"] or 0) < sync_started:
                        db.execute("DELETE FROM files WHERE bucket=? AND key=?", (bucket, row["key"]))
        return len(seen_keys)

    def head_bucket(self, Bucket: str) -> dict:
        self._ensure_folder_path(Bucket)
        return {"ResponseMetadata": {"HTTPStatusCode": 200}}

    def head_object(self, Bucket: str, Key: str) -> dict:
        meta = self._resolve_meta(Bucket, Key, allow_placeholder=False, operation="HeadObject")
        info = _drive_meta_to_s3_headers(meta)
        info["ResponseMetadata"] = {"HTTPStatusCode": 200}
        return info

    def get_object(self, Bucket: str, Key: str, Range: str | None = None) -> dict:
        if Range is not None:
            m_req = re.fullmatch(r"bytes=(\d*)-(\d*)", Range.strip())
            if not m_req or (not m_req.group(1) and not m_req.group(2)):
                raise _client_error(416, "InvalidRange", f"Invalid Range header: {Range}", "GetObject")
            if m_req.group(1) and m_req.group(2) and int(m_req.group(1)) > int(m_req.group(2)):
                raise _client_error(416, "InvalidRange", f"Invalid Range header: {Range}", "GetObject")
        meta = self._resolve_meta(Bucket, Key, allow_placeholder=False, operation="GetObject")
        file_id = meta["id"]
        url = f"{DRIVE_API}/files/{quote(file_id, safe='')}?alt=media"
        hdrs = {"Range": Range} if Range else {}
        try:
            resp = self._request_raw(url, method="GET", headers=hdrs, close_response=False)
        except HTTPError as exc:
            if exc.code == 404:
                self._cache_delete(Bucket, Key)
                raise _client_error(404, "NoSuchKey", f"The specified key does not exist: {Key}", "GetObject") from exc
            if exc.code == 416:
                raise _client_error(416, "InvalidRange", "Requested Range Not Satisfiable", "GetObject") from exc
            raise _client_error(exc.code, "ClientError", getattr(exc, "err_body", str(exc)), "GetObject") from exc

        info = _drive_meta_to_s3_headers(meta)
        meta_size = int(meta["size"]) if meta.get("size") is not None else None
        if Range is not None:
            try:
                expected_len, canonical_cr = _validate_range_response(
                    Range,
                    resp.status,
                    resp.headers.get("Content-Range"),
                    resp.headers.get("Content-Length"),
                    meta_size if meta_size is not None else info.get("ContentLength"),
                )
            except BaseException:
                resp.close()
                raise
            info["ContentLength"] = expected_len
            info["ContentRange"] = canonical_cr
        else:
            cl = resp.headers.get("Content-Length")
            if cl is not None:
                if not re.fullmatch(r"[0-9]+", cl) or (meta_size is not None and int(cl) != meta_size):
                    resp.close()
                    raise _client_error(
                        502,
                        "BadGateway",
                        f"Content-Length {cl} disagrees with object size {meta_size}",
                        "GetObject",
                    )
                info["ContentLength"] = int(cl)
        info["ContentType"] = resp.headers.get("Content-Type", "application/octet-stream")
        info["Body"] = resp
        info["ResponseMetadata"] = {"HTTPStatusCode": resp.status}
        return info

    def download_file(self, Bucket: str, Key: str, Filename: str | os.PathLike, Config=None) -> None:
        del Config
        dest = Path(Filename)
        dest.parent.mkdir(parents=True, exist_ok=True)
        resp = self.get_object(Bucket=Bucket, Key=Key)
        tmp_path: Path | None = None
        expected_size = resp.get("ContentLength")
        meta_dict = resp.get("Metadata") or {}
        expected_sha256 = str(resp.get("ChecksumSHA256") or meta_dict.get("sha256") or "").strip().lower()
        etag = str(resp.get("ETag") or "").strip('"').lower()
        check_md5 = not expected_sha256 and bool(MD5_HEX_RE.fullmatch(etag))
        try:
            hasher_sha = hashlib.sha256()
            hasher_md5 = hashlib.md5() if check_md5 else None
            written = 0
            body = resp["Body"]
            with tempfile.NamedTemporaryFile(dir=dest.parent, prefix=f".{dest.name}.part-", delete=False) as tmp:
                tmp_path = Path(tmp.name)
                while chunk := body.read(1 << 20):
                    tmp.write(chunk)
                    written += len(chunk)
                    hasher_sha.update(chunk)
                    if hasher_md5 is not None:
                        hasher_md5.update(chunk)
            if expected_size is not None and written != int(expected_size):
                raise _client_error(
                    502,
                    "IncompleteBody",
                    f"Downloaded {written} bytes for {Key}, expected {int(expected_size)}",
                    "GetObject",
                )
            if expected_sha256:
                actual_sha256 = hasher_sha.hexdigest().lower()
                if actual_sha256 != expected_sha256:
                    raise _client_error(
                        502,
                        "BadDigest",
                        f"SHA-256 mismatch downloading {Key}: expected {expected_sha256}, got {actual_sha256}",
                        "GetObject",
                    )
            elif hasher_md5 is not None:
                actual_md5 = hasher_md5.hexdigest().lower()
                if actual_md5 != etag:
                    raise _client_error(
                        502,
                        "BadDigest",
                        f"MD5 mismatch downloading {Key}: expected {etag}, got {actual_md5}",
                        "GetObject",
                    )
            os.replace(tmp_path, dest)
        finally:
            resp["Body"].close()
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    def _probe_resumable_session(self, upload_uri: str, size: int) -> dict | None:
        req = Request(
            upload_uri,
            data=b"",
            method="PUT",
            headers={"Content-Length": "0", "Content-Range": f"bytes */{size}"},
        )
        terminal_err: BaseException | None = None
        try:
            with urlopen(req, timeout=20, context=self._ssl_context) as resp:
                if resp.status in (200, 201):
                    raw = resp.read()
                    return json.loads(raw.decode("utf-8")) if raw else {}
        except HTTPError as exc:
            exc.err_body = _read_error_body(exc)
            if exc.code == 308:
                return {"_incomplete": True}
            if exc.code in (404, 410, 412):
                return None
            terminal_err = _sanitize_http_error(exc)
        except (OSError, HTTPException) as exc:
            terminal_err = _sanitize_http_error(exc)
        if terminal_err is not None:
            raise terminal_err
        return {"_incomplete": True}

    def _upload_resumable(
        self,
        *,
        bucket: str,
        key: str,
        size: int,
        expected_sha256: str,
        stream_factory,
        content_type: str | None = None,
        metadata: dict | None = None,
        existing_file_id: str | None = None,
    ) -> dict:
        ctype = content_type or mimetypes.guess_type(key)[0] or "application/octet-stream"
        body_meta: dict = {
            "description": _encode_description(bucket, key, metadata),
            "appProperties": {"k": _key_hash(bucket, key), "b": bucket[:32], "p": "0"},
        }
        if not existing_file_id:
            existing_file_id = self._ensure_placeholder(bucket, key)["id"]

        fields = quote(DEFAULT_FILE_FIELDS, safe=",")
        last_err: BaseException | None = None
        fatal_err: BaseException | None = None
        upload_uri: str | None = None
        refreshed = False

        for attempt in range(6):
            if upload_uri is not None:
                try:
                    probed = self._probe_resumable_session(upload_uri, size)
                except HTTPError as exc:
                    _sanitize_http_error(exc)
                    last_err = exc
                    if exc.code == 401 and not refreshed:
                        self._tokens.access_token(force_refresh=True)
                        refreshed = True
                        upload_uri = None
                        continue
                    if exc.code == 429:
                        delay = _retry_after_seconds(exc)
                        if delay is not None and attempt < 3:
                            time.sleep(delay)
                            continue
                        fatal_err = exc
                        break
                    if exc.code not in TRANSIENT_HTTP:
                        fatal_err = exc
                        break
                    time.sleep(min(2**attempt, 16) + random.uniform(0, 0.5))
                    continue
                except (OSError, HTTPException) as exc:
                    _sanitize_http_error(exc)
                    last_err = exc
                    time.sleep(min(2**attempt, 16) + random.uniform(0, 0.5))
                    continue

                if probed and not probed.get("_incomplete"):
                    self._verify_uploaded_meta(probed, bucket, key, size, expected_sha256)
                    self._cache_upsert(bucket, key, probed)
                    return probed
                if probed is None:
                    live = self._drive_get_meta(existing_file_id)
                    if live is not None and (live.get("appProperties") or {}).get("p") == "0":
                        live_size = int(live.get("size") or 0)
                        live_sha = live.get("sha256Checksum")
                        if live_size == size and (size == 0 or live_sha == expected_sha256):
                            self._verify_uploaded_meta(live, bucket, key, size, expected_sha256)
                            self._cache_upsert(bucket, key, live)
                            return live
                upload_uri = None

            init_url = f"{DRIVE_UPLOAD_API}/files/{quote(existing_file_id, safe='')}?uploadType=resumable&fields={fields}"
            init_hdrs = {
                "Content-Type": "application/json; charset=utf-8",
                "X-Upload-Content-Type": ctype,
                "X-Upload-Content-Length": str(size),
            }
            try:
                _, resp_hdrs, _ = self._request_raw(
                    init_url,
                    method="PATCH",
                    data=json.dumps(body_meta, ensure_ascii=True).encode("utf-8"),
                    headers=init_hdrs,
                    timeout=30,
                    close_response=True,
                )
            except HTTPError as exc:
                _sanitize_http_error(exc)
                if exc.code == 404 and attempt < 5:
                    self._cache_delete(bucket, key)
                    existing_file_id = self._ensure_placeholder(bucket, key)["id"]
                    continue
                fatal_err = exc
                break

            upload_uri = resp_hdrs.get("Location") or resp_hdrs.get("location")
            if not upload_uri:
                raise RuntimeError(f"Drive resumable upload did not return Location header for {key}")

            try:
                with stream_factory() as data_stream:
                    upload_timeout = max(self.read_timeout, 60.0 + size / (256 * 1024))
                    _, _, raw = self._request_raw(
                        upload_uri,
                        method="PUT",
                        data=b"" if size == 0 else data_stream,
                        headers={"Content-Length": str(size), "Content-Type": ctype},
                        timeout=upload_timeout,
                        close_response=True,
                        send_auth=False,
                    )
                meta = json.loads(raw.decode("utf-8"))
                self._verify_uploaded_meta(meta, bucket, key, size, expected_sha256)
                self._cache_upsert(bucket, key, meta)
                return meta
            except HTTPError as exc:
                _sanitize_http_error(exc)
                last_err = exc
                if exc.code == 401 and not refreshed:
                    self._tokens.access_token(force_refresh=True)
                    refreshed = True
                    upload_uri = None
                    continue
                if exc.code == 429:
                    delay = _retry_after_seconds(exc)
                    if delay is not None and attempt < 3:
                        time.sleep(delay)
                        continue
                    fatal_err = exc
                    break
                if exc.code not in TRANSIENT_HTTP:
                    fatal_err = exc
                    break
                time.sleep(min(2**attempt, 16) + random.uniform(0, 0.5))
            except (OSError, HTTPException) as exc:
                _sanitize_http_error(exc)
                last_err = exc
                time.sleep(min(2**attempt, 16) + random.uniform(0, 0.5))
        if fatal_err is not None:
            raise fatal_err
        assert last_err is not None
        raise last_err

    def _verify_uploaded_meta(self, meta: dict, bucket: str, key: str, size: int, expected_sha256: str) -> None:
        ib, ik, _ = _decode_description(meta.get("description"))
        if (ib, ik) != (bucket, key):
            raise ValueError(f"Drive uploaded object metadata mismatch for {key}")
        got_size = int(meta.get("size") or 0)
        got_sha = meta.get("sha256Checksum")
        if got_size != size or (size > 0 and got_sha != expected_sha256):
            raise ValueError(
                f"Drive upload server checksum mismatch for {key}: size={got_size}/{size} sha={got_sha}/{expected_sha256}"
            )

    def put_object(
        self,
        Bucket: str,
        Key: str,
        Body=b"",
        ContentType: str | None = None,
        Metadata: dict | None = None,
        IfNoneMatch: str | None = None,
        **_kwargs,
    ) -> dict:
        if IfNoneMatch is not None:
            raise _client_error(
                501,
                "NotImplemented",
                "Google Drive put_object cannot atomically enforce conditional IfNoneMatch; use a single-use resumable session",
                "PutObject",
            )

        payload = _read_body(Body)
        sha = hashlib.sha256(payload).hexdigest()
        existing = self._cache_get(Bucket, Key)
        if existing is None:
            found = self._lookup_drive_by_key(Bucket, Key, operation="PutObject")
            existing_id = found["id"] if found else None
        else:
            existing_id = existing["file_id"]

        meta = self._upload_resumable(
            bucket=Bucket,
            key=Key,
            size=len(payload),
            expected_sha256=sha,
            stream_factory=lambda: io.BytesIO(payload),
            content_type=ContentType,
            metadata=Metadata,
            existing_file_id=existing_id,
        )
        etag = meta.get("md5Checksum") or meta.get("sha256Checksum") or meta.get("id", "")
        return {"ETag": f'"{etag}"', "ResponseMetadata": {"HTTPStatusCode": 200}}

    def upload_file(
        self,
        Filename: str | os.PathLike,
        Bucket: str,
        Key: str,
        ExtraArgs: dict | None = None,
        Config=None,
    ) -> None:
        del Config
        path = Path(Filename)
        extra = ExtraArgs or {}
        expected_sha256, size = _sha256_path(path)
        existing = self._cache_get(Bucket, Key)
        if existing is None:
            found = self._lookup_drive_by_key(Bucket, Key, operation="PutObject")
            existing_id = found["id"] if found else None
        else:
            existing_id = existing["file_id"]
        self._upload_resumable(
            bucket=Bucket,
            key=Key,
            size=size,
            expected_sha256=expected_sha256,
            stream_factory=lambda: path.open("rb"),
            content_type=extra.get("ContentType"),
            metadata=extra.get("Metadata"),
            existing_file_id=existing_id,
        )

    def delete_object(self, Bucket: str, Key: str) -> dict:
        try:
            meta = self._resolve_meta(Bucket, Key, allow_placeholder=True, operation="DeleteObject")
        except ClientError as exc:
            if exc.response["ResponseMetadata"]["HTTPStatusCode"] == 404:
                self._cache_delete(Bucket, Key)
                return {"ResponseMetadata": {"HTTPStatusCode": 204}}
            raise
        try:
            self._request_raw(f"{DRIVE_API}/files/{quote(meta['id'], safe='')}", method="DELETE", close_response=True)
        except HTTPError as exc:
            if exc.code != 404:
                raise
        self._cache_delete(Bucket, Key)
        return {"ResponseMetadata": {"HTTPStatusCode": 204}}

    def delete_prefix_folder(self, Bucket: str, Prefix: str) -> bool:
        """Delete an ephemeral job transport prefix (files, subfolders, and link permissions) cleanly."""
        clean_prefix = Prefix.strip("/")
        norm = f"{Bucket}/{clean_prefix}"
        if not clean_prefix.startswith(TRANSPORT_PREFIX):
            raise ValueError(f"Refusing to delete non-transport folder: {norm}")

        self.revoke_prefix_permissions(Bucket, clean_prefix)

        # Delete any child objects under the prefix first so listing is immediately consistent.
        for page in self.get_paginator("list_objects_v2").paginate(Bucket=Bucket, Prefix=clean_prefix + "/"):
            for obj in page.get("Contents", []):
                self.delete_object(Bucket=Bucket, Key=obj["Key"])

        # Collect known subfolders deepest-first (literal case-sensitive prefix match).
        norm_slash = norm + "/"
        prefix_slash = clean_prefix + "/"
        with self._locked_db() as db:
            raw_rows = db.execute(
                "SELECT path, folder_id FROM folders WHERE path=? OR substr(path, 1, ?)=?",
                (norm, len(norm_slash), norm_slash),
            ).fetchall()
        folder_rows = [r for r in raw_rows if r["path"] == norm or r["path"].startswith(norm_slash)]
        deleted_any = False
        for row in sorted(folder_rows, key=lambda r: len(r["path"]), reverse=True):
            try:
                self._request_raw(
                    f"{DRIVE_API}/files/{quote(row['folder_id'], safe='')}",
                    method="DELETE",
                    close_response=True,
                )
                deleted_any = True
            except HTTPError as exc:
                if exc.code != 404:
                    raise

        if not folder_rows:
            parts = norm.split("/")
            parent_id = None
            for part in parts:
                safe_name = part.replace("\\", "\\\\").replace("'", "\\'")
                parent_clause = f"'{parent_id}' in parents" if parent_id else "'root' in parents"
                found = self._list_drive_query(
                    f"name='{safe_name}' and {parent_clause} and mimeType='{DRIVE_FOLDER_MIME}' and trashed=false",
                    fields="id,name",
                    page_size=10,
                )
                if not found:
                    parent_id = None
                    break
                parent_id = found[0]["id"]
            if parent_id:
                try:
                    self._request_raw(
                        f"{DRIVE_API}/files/{quote(parent_id, safe='')}",
                        method="DELETE",
                        close_response=True,
                    )
                    deleted_any = True
                except HTTPError as exc:
                    if exc.code != 404:
                        raise

        with self._locked_db() as db:
            db.execute(
                "DELETE FROM folders WHERE path=? OR substr(path, 1, ?)=?",
                (norm, len(norm_slash), norm_slash),
            )
            db.execute(
                "DELETE FROM files WHERE bucket=? AND (key=? OR substr(key, 1, ?)=?)",
                (Bucket, clean_prefix, len(prefix_slash), prefix_slash),
            )
            db.execute(
                "DELETE FROM transport_shares WHERE prefix=? OR substr(prefix, 1, ?)=?",
                (clean_prefix, len(prefix_slash), prefix_slash),
            )
        return deleted_any

    def copy_object(
        self,
        Bucket: str,
        Key: str,
        CopySource: dict,
        ContentType: str | None = None,
        MetadataDirective: str | None = None,
        Metadata: dict | None = None,
    ) -> dict:
        src_bucket, src_key = CopySource["Bucket"], CopySource["Key"]
        src_meta = self._resolve_meta(src_bucket, src_key, allow_placeholder=False, operation="CopyObject")
        _, _, src_custom = _decode_description(src_meta.get("description"))
        new_meta = Metadata if MetadataDirective == "REPLACE" else (Metadata or src_custom)
        with self._remote_create_lock():
            existing = self._lookup_drive_by_key(Bucket, Key, operation="CopyObject")
            prev_id = existing["id"] if existing else None
            parent_id, name = self._parent_and_name(Bucket, Key)
            kh = _key_hash(Bucket, Key)
            body: dict = {
                "name": name,
                "parents": [parent_id],
                "description": _encode_description(Bucket, Key, new_meta),
                "appProperties": {"k": kh, "b": Bucket[:32], "p": "0"},
            }
            if ContentType:
                body["mimeType"] = ContentType
            copied: dict | None = None
            last_err: Exception | None = None
            for attempt in range(4):
                if attempt > 0:
                    matches = self._list_drive_query(
                        f"appProperties has {{ key='k' and value='{kh}' }} and trashed=false",
                        fields=DEFAULT_FILE_FIELDS,
                        page_size=20,
                    )
                    exact = [m for m in matches if _decode_description(m.get("description"))[:2] == (Bucket, Key)]
                    new_copies = [m for m in exact if m.get("id") != prev_id]
                    if len(new_copies) > 1:
                        raise _client_error(409, "Conflict", f"Multiple Drive objects match copied key: {Key}", "CopyObject")
                    if len(new_copies) == 1:
                        copied = new_copies[0]
                        break
                try:
                    copied = self._api_json(
                        f"{DRIVE_API}/files/{quote(src_meta['id'], safe='')}/copy?fields={quote(DEFAULT_FILE_FIELDS, safe=',')}",
                        method="POST",
                        payload=body,
                    )
                    break
                except HTTPError as exc:
                    last_err = exc
                    if exc.code == 429:
                        delay = _retry_after_seconds(exc)
                        if delay is not None and attempt < 3:
                            time.sleep(delay)
                            continue
                        raise
                    if exc.code not in TRANSIENT_HTTP or attempt == 3:
                        raise
                    time.sleep(min(2**attempt, 8) + random.uniform(0, 0.5))
                except (URLError, TimeoutError, OSError) as exc:
                    last_err = exc
                    if attempt == 3:
                        raise
                    time.sleep(min(2**attempt, 8) + random.uniform(0, 0.5))
            if copied is None:
                assert last_err is not None
                raise last_err
            self._cache_upsert(Bucket, Key, copied)
            etag = copied.get("md5Checksum") or copied.get("sha256Checksum") or copied.get("id", "")
            return {"CopyObjectResult": {"ETag": f'"{etag}"'}, "ResponseMetadata": {"HTTPStatusCode": 200}}

    def list_objects_v2(
        self,
        Bucket: str,
        Prefix: str = "",
        ContinuationToken: str | None = None,
        MaxKeys: int = 1000,
        **_kwargs,
    ) -> dict:
        self.sync_index(Bucket)
        include_placeholders = Prefix.startswith(TRANSPORT_PREFIX) and len(Prefix) > len(TRANSPORT_PREFIX)
        with self._locked_db() as db:
            rows = db.execute(
                "SELECT key, size, modified_time, md5, sha256, file_id, is_placeholder FROM files WHERE bucket=? ORDER BY key",
                (Bucket,),
            ).fetchall()
        matched = [
            row
            for row in rows
            if row["key"].startswith(Prefix) and (include_placeholders or row["is_placeholder"] == 0 or row["size"] > 0)
        ]
        start = int(ContinuationToken) if ContinuationToken else 0
        chunk = matched[start : start + MaxKeys]
        truncated = start + MaxKeys < len(matched)
        contents = [
            {
                "Key": row["key"],
                "Size": int(row["size"]),
                "LastModified": _parse_rfc3339(row["modified_time"]),
                "ETag": f'"{row["md5"] or row["sha256"] or row["file_id"]}"',
            }
            for row in chunk
        ]
        result = {
            "Name": Bucket,
            "Prefix": Prefix,
            "Contents": contents,
            "KeyCount": len(contents),
            "MaxKeys": MaxKeys,
            "IsTruncated": truncated,
        }
        if truncated:
            result["NextContinuationToken"] = str(start + MaxKeys)
        return result

    def get_paginator(self, operation_name: str) -> _DrivePaginator:
        return _DrivePaginator(self, operation_name)

    def _ensure_placeholder(self, bucket: str, key: str) -> dict:
        with self._remote_create_lock():
            cached = self._cache_get(bucket, key)
            if cached:
                meta = self._drive_get_meta(cached["file_id"])
                if meta is not None:
                    self._cache_upsert(bucket, key, meta)
                    return meta
                self._cache_delete(bucket, key)
            last_err: Exception | None = None
            for attempt in range(4):
                found = self._lookup_drive_by_key(bucket, key, operation="PutObject")
                if found is not None:
                    return found
                parent_id, name = self._parent_and_name(bucket, key)
                payload = {
                    "name": name,
                    "parents": [parent_id],
                    "description": _encode_description(bucket, key, {}),
                    "appProperties": {"k": _key_hash(bucket, key), "b": bucket[:32], "p": "1"},
                }
                try:
                    created = self._api_json(
                        f"{DRIVE_API}/files?fields={quote(DEFAULT_FILE_FIELDS, safe=',')}",
                        method="POST",
                        payload=payload,
                    )
                    self._cache_upsert(bucket, key, created)
                    return created
                except HTTPError as exc:
                    last_err = exc
                    if exc.code == 429:
                        delay = _retry_after_seconds(exc)
                        if delay is not None and attempt < 3:
                            time.sleep(delay)
                            continue
                        raise
                    if exc.code not in TRANSIENT_HTTP or attempt == 3:
                        raise
                    time.sleep(min(2**attempt, 8) + random.uniform(0, 0.5))
                except (URLError, TimeoutError, OSError) as exc:
                    last_err = exc
                    if attempt == 3:
                        raise
                    time.sleep(min(2**attempt, 8) + random.uniform(0, 0.5))
            assert last_err is not None
            raise last_err

    def ensure_placeholders(self, bucket: str, keys: list[str], *, max_workers: int = 6) -> dict[str, str]:
        """Pre-create Drive folder hierarchy sequentially, then create placeholder files with bounded concurrency."""
        unique_keys = sorted(set(keys))
        if not unique_keys:
            return {}
        for folder in sorted({f"{bucket}/{k.strip('/').rsplit('/', 1)[0]}" if "/" in k.strip("/") else bucket for k in unique_keys}):
            self._ensure_folder_path(folder)
        done = _run_bounded_pool(unique_keys, lambda k: self._ensure_placeholder(bucket, k)["id"], max_workers=max_workers)
        return {str(k): str(fid) for k, fid in done}

    def _revoke_anyone_permissions(self, file_id: str) -> bool:
        try:
            data = self._api_json(
                f"{DRIVE_API}/files/{quote(file_id, safe='')}/permissions?fields={quote('permissions(id,type)', safe=',()')}",
            )
        except HTTPError as exc:
            if exc.code == 404:
                return False
            raise
        revoked = False
        for perm in data.get("permissions") or []:
            pid = perm.get("id")
            if not pid:
                continue
            if perm.get("type") == "anyone" or pid == "anyoneWithLink":
                try:
                    self._request_raw(
                        f"{DRIVE_API}/files/{quote(file_id, safe='')}/permissions/{quote(str(pid), safe='')}",
                        method="DELETE",
                        close_response=True,
                    )
                    revoked = True
                except HTTPError as exc:
                    if exc.code != 404:
                        raise
        try:
            self._api_json(
                f"{DRIVE_API}/files/{quote(file_id, safe='')}?fields=id",
                method="PATCH",
                payload={"appProperties": {"tp": "0"}},
            )
        except HTTPError as exc:
            if exc.code != 404:
                raise
        return revoked

    def _find_folder_id(self, folder_path: str) -> str | None:
        norm = folder_path.strip("/")
        with self._locked_db() as db:
            row = db.execute("SELECT folder_id FROM folders WHERE path=?", (norm,)).fetchone()
            if row:
                return row["folder_id"]
        parent_id: str | None = None
        for part in norm.split("/"):
            safe_name = part.replace("\\", "\\\\").replace("'", "\\'")
            parent_clause = f"'{parent_id}' in parents" if parent_id else "'root' in parents"
            found = self._list_drive_query(
                f"name='{safe_name}' and {parent_clause} and mimeType='{DRIVE_FOLDER_MIME}' and trashed=false",
                fields="id,name",
                page_size=10,
            )
            if not found:
                return None
            parent_id = found[0]["id"]
        return parent_id

    def revoke_prefix_permissions(self, Bucket: str, Prefix: str) -> bool:
        """Revoke link-reader ('anyone') permissions from an ephemeral job transport prefix's files and folder."""
        clean_prefix = Prefix.strip("/")
        if not clean_prefix.startswith(TRANSPORT_PREFIX):
            raise ValueError(f"Refusing to revoke permissions on non-transport prefix: {Bucket}/{clean_prefix}")
        norm = f"{Bucket}/{clean_prefix}"
        target_ids: set[str] = set()
        with self._locked_db() as db:
            share = db.execute("SELECT folder_id, file_ids_json FROM transport_shares WHERE prefix=?", (clean_prefix,)).fetchone()
            if share:
                if share["folder_id"]:
                    target_ids.add(share["folder_id"])
                for fid in json.loads(share["file_ids_json"] or "[]"):
                    if fid:
                        target_ids.add(fid)
            prefix_slash = clean_prefix + "/"
            for r in db.execute(
                "SELECT file_id FROM files WHERE bucket=? AND (key=? OR substr(key, 1, ?)=?)",
                (Bucket, clean_prefix, len(prefix_slash), prefix_slash),
            ).fetchall():
                if r["file_id"]:
                    target_ids.add(r["file_id"])

        folder_id = self._find_folder_id(norm)
        if folder_id:
            target_ids.add(folder_id)

        if not target_ids:
            tagged = self._list_drive_query(
                f"appProperties has {{ key='tp' and value='1' }} and trashed=false",
                fields="id,description",
                page_size=200,
            )
            for item in tagged:
                ib, ik, _ = _decode_description(item.get("description"))
                if ib == Bucket and ik and (ik == clean_prefix or ik.startswith(clean_prefix + "/")):
                    target_ids.add(item["id"])

        done = _run_bounded_pool(sorted(target_ids), self._revoke_anyone_permissions, max_workers=6)
        revoked = any(bool(ok) for _, ok in done)
        with self._locked_db() as db:
            db.execute("UPDATE transport_shares SET revoked=1 WHERE prefix=?", (clean_prefix,))
        return revoked

    def revoke_expired_transport_permissions(self, Bucket: str | None = None) -> int:
        """Revoke any expired ephemeral transport file/folder shares tracked locally or tagged on Drive."""
        now = time.time()
        revoked_count = 0
        seen_ids: set[str] = set()
        with self._locked_db() as db:
            due = db.execute(
                "SELECT prefix, folder_id, file_ids_json FROM transport_shares WHERE revoked=0 AND expires_at_epoch <= ?",
                (now,),
            ).fetchall()
        for row in due:
            ids = [
                fid
                for fid in dict.fromkeys([row["folder_id"], *json.loads(row["file_ids_json"] or "[]")])
                if fid
            ]
            seen_ids.update(ids)
            done = _run_bounded_pool(ids, self._revoke_anyone_permissions, max_workers=6)
            revoked_count += sum(1 for _, ok in done if ok)
            with self._locked_db() as db:
                db.execute("UPDATE transport_shares SET revoked=1 WHERE prefix=?", (row["prefix"],))

        tagged = self._list_drive_query(
            "appProperties has { key='tp' and value='1' } and trashed=false",
            fields="id,name,appProperties",
            page_size=200,
        )
        expired_ids: list[str] = []
        for item in tagged:
            fid = item["id"]
            if fid in seen_ids:
                continue
            props = item.get("appProperties") or {}
            if Bucket is not None and props.get("b") and props.get("b") != Bucket[:32]:
                continue
            try:
                exp = int(props.get("exp") or 0)
            except ValueError:
                exp = 0
            if exp <= now:
                expired_ids.append(fid)
        if expired_ids:
            done = _run_bounded_pool(expired_ids, self._revoke_anyone_permissions, max_workers=6)
            revoked_count += sum(1 for _, ok in done if ok)
            with self._locked_db() as db:
                for fid in expired_ids:
                    db.execute("UPDATE transport_shares SET revoked=1 WHERE folder_id=?", (fid,))
        return revoked_count

    def _grant_link_reader(self, file_id: str, *, bucket: str | None = None, expires_at: float | None = None) -> None:
        url = f"{DRIVE_API}/files/{quote(file_id, safe='')}/permissions"
        self._api_json(url, method="POST", payload={"type": "anyone", "role": "reader", "allowFileDiscovery": False})
        if expires_at is not None:
            props = {"tp": "1", "exp": str(int(expires_at))}
            if bucket:
                props["b"] = bucket[:32]
            self._api_json(
                f"{DRIVE_API}/files/{quote(file_id, safe='')}?fields=id",
                method="PATCH",
                payload={"appProperties": props},
            )

    def _mint_resumable_put_url(self, bucket: str, key: str, file_id: str, *, expires_at: float | None = None) -> str:
        fields = quote("id,size,sha256Checksum,md5Checksum", safe=",")
        init_url = f"{DRIVE_UPLOAD_API}/files/{quote(file_id, safe='')}?uploadType=resumable&fields={fields}"
        app_props = {"k": _key_hash(bucket, key), "b": bucket[:32], "p": "0"}
        if expires_at is not None:
            app_props["tp"] = "1"
            app_props["exp"] = str(int(expires_at))
        body_meta = {
            "description": _encode_description(bucket, key, {}),
            "appProperties": app_props,
        }
        _, resp_hdrs, _ = self._request_raw(
            init_url,
            method="PATCH",
            data=json.dumps(body_meta, ensure_ascii=True).encode("utf-8"),
            headers={"Content-Type": "application/json; charset=utf-8"},
            timeout=30,
            close_response=True,
        )
        upload_uri = resp_hdrs.get("Location") or resp_hdrs.get("location")
        if not upload_uri:
            raise RuntimeError(f"Drive resumable session initiation failed to return Location for {key}")
        return upload_uri

    def prepare_job_transport(
        self,
        bucket: str,
        prefix: str,
        *,
        get_keys: list[str],
        put_counts: dict[str, int],
        expires_in_s: int = 3600,
        max_workers: int = 8,
    ) -> dict:
        """Mint private, zero-OAuth job transport handles without public Drive sharing.

        - Confines every key strictly under <prefix>/ with no '..' path segments.
        - Never grants public 'anyoneWithLink' permissions on Google Drive files or folders.
        - Mints pre-authenticated single-object resumable upload_id URIs ('drive_put') that
          require no Drive permissions and expire server-side.
        - Returns loopback proxy capability URLs ('get' and 'put') for worker clients.
        """
        clean_prefix = prefix.strip("/")
        if not clean_prefix.startswith(TRANSPORT_PREFIX):
            raise ValueError(f"Job transport prefix must stay under {TRANSPORT_PREFIX}: {prefix}")
        expires_s = int(expires_in_s)
        if expires_s <= 0 or expires_s > 86400:
            raise ValueError(f"Job transport expiration must be 1..86400s, got {expires_in_s}")

        unique_get_keys = sorted(set(get_keys))
        all_keys = sorted(set(unique_get_keys) | set(put_counts))
        required_prefix = f"{clean_prefix}/"
        for k in all_keys:
            if not isinstance(k, str) or not k.startswith(required_prefix) or ".." in k.split("/"):
                raise ValueError(f"Transport key {k!r} is outside job prefix {required_prefix}")

        self.revoke_expired_transport_permissions(bucket)
        expires_at = time.time() + expires_s

        try:
            prefix_folder_id = self._ensure_folder_path(f"{bucket}/{clean_prefix}")
            file_ids = self.ensure_placeholders(bucket, all_keys, max_workers=6)

            with self._locked_db() as db:
                db.execute(
                    "INSERT OR REPLACE INTO transport_shares (prefix, folder_id, expires_at_epoch, revoked, file_ids_json) VALUES (?,?,?,0,?)",
                    (clean_prefix, prefix_folder_id, expires_at, "[]"),
                )

            put_jobs: list[tuple[str, int, str]] = []
            for key, count in put_counts.items():
                fid = file_ids[key]
                for idx in range(count):
                    put_jobs.append((key, idx, fid))

            minted: dict[str, list[str | None]] = {key: [None] * count for key, count in put_counts.items()}
            for job, uri in _run_bounded_pool(
                put_jobs,
                lambda row: self._mint_resumable_put_url(bucket, row[0], row[2]),
                max_workers=max_workers,
            ):
                key, idx, _ = job  # type: ignore[misc]
                minted[key][idx] = str(uri)

            get_urls = {
                key: f"http://127.0.0.1:__COLAB_PROXY_PORT__/__COLAB_PROXY_TOKEN__/{quote(key, safe='/')}"
                for key in get_keys
            }
            put_urls = {
                key: [
                    f"http://127.0.0.1:__COLAB_PROXY_PORT__/__COLAB_PROXY_TOKEN__/{quote(key, safe='/')}?slot={idx}"
                    for idx in range(count)
                ]
                for key, count in put_counts.items()
            }
            drive_puts = {k: [u for u in urls if u] for k, urls in minted.items()}
        except BaseException:
            try:
                self.delete_prefix_folder(bucket, clean_prefix)
            except Exception:
                pass
            raise

        return {"get": get_urls, "put": put_urls, "drive_put": drive_puts}

    def generate_presigned_url(self, ClientMethod: str, Params: dict, ExpiresIn: int = 3600) -> str:
        """Mint one zero-credential URL for an ephemeral transport PUT key (refuses arbitrary GET sharing)."""
        expires_s = int(ExpiresIn)
        if expires_s <= 0 or expires_s > 604800:
            raise ValueError(f"ExpiresIn must be between 1 and 604800 seconds, got {ExpiresIn}")
        bucket = Params["Bucket"]
        key = Params["Key"]
        if ClientMethod == "get_object":
            raise _client_error(
                501,
                "NotImplemented",
                "Google Drive does not support time-bounded presigned GET URLs; use get_object() or prepare_job_transport()",
                "GeneratePresignedUrl",
            )
        if ClientMethod == "put_object":
            if not key.strip("/").startswith(TRANSPORT_PREFIX):
                raise ValueError(f"Drive presigned PUT is restricted to {TRANSPORT_PREFIX}: {key}")
            meta = self._ensure_placeholder(bucket, key)
            return self._mint_resumable_put_url(bucket, key, meta["id"])
        raise ValueError(f"Unsupported presign method: {ClientMethod}")


def _s3_plain_md5(head: dict) -> str | None:
    etag = str(head.get("ETag") or "").strip('"').lower()
    return etag if MD5_HEX_RE.fullmatch(etag) else None


def _stream_s3_to_file_or_hash(s3, bucket: str, key: str, expected_size: int, dest: Path | None = None) -> str:
    h = hashlib.sha256()
    got = 0
    resp = s3.get_object(Bucket=bucket, Key=key)
    try:
        if dest is not None:
            with dest.open("wb") as out:
                while block := resp["Body"].read(1 << 20):
                    h.update(block)
                    out.write(block)
                    got += len(block)
        else:
            while block := resp["Body"].read(1 << 20):
                h.update(block)
                got += len(block)
    finally:
        resp["Body"].close()
    if got != expected_size:
        raise ValueError(f"S3 readback size mismatch for {key}: got={got}, expected={expected_size}")
    return h.hexdigest()


def _live_drive_map(drive: DriveArchiveClient, bucket: str) -> tuple[dict[str, dict], list[str]]:
    items = drive._list_drive_query(f"trashed=false and mimeType!='{DRIVE_FOLDER_MIME}'")
    by_key: dict[str, dict] = {}
    duplicates: list[str] = []
    for item in items:
        ib, ik, _ = _decode_description(item.get("description"))
        if ib != bucket or not ik:
            continue
        is_ph = (item.get("appProperties") or {}).get("p") == "1" and int(item.get("size") or 0) == 0
        if is_ph:
            continue
        if ik in by_key:
            duplicates.append(ik)
        else:
            by_key[ik] = item
    return by_key, sorted(set(duplicates))


def _migrate_one(
    s3,
    drive: DriveArchiveClient,
    bucket: str,
    item: dict,
    tmp_dir: Path,
    live_drive: dict[str, dict],
    receipts: dict[str, dict],
) -> dict:
    key = item["Key"]
    expected_size = int(item["Size"])
    head = s3.head_object(Bucket=bucket, Key=key)
    ctype = head.get("ContentType")
    meta = dict(head.get("Metadata") or {})
    s3_sha = meta.get("sha256")
    s3_md5 = _s3_plain_md5(head)

    existing_drive = live_drive.get(key)
    if existing_drive is not None:
        dsize = int(existing_drive.get("size") or 0)
        dsha = existing_drive.get("sha256Checksum")
        dmd5 = existing_drive.get("md5Checksum")
        if dsize == expected_size:
            if s3_sha and dsha == s3_sha:
                return {"key": key, "size": expected_size, "sha256": dsha, "status": "already_verified"}
            if not s3_sha and s3_md5 and dmd5 == s3_md5:
                return {"key": key, "size": expected_size, "sha256": dsha, "status": "already_verified"}
            rec = receipts.get(key)
            if not s3_sha and not s3_md5 and rec and rec.get("size") == expected_size and rec.get("sha256") == dsha:
                computed = _stream_s3_to_file_or_hash(s3, bucket, key, expected_size, dest=None)
                if computed == dsha:
                    return {"key": key, "size": expected_size, "sha256": dsha, "status": "already_verified"}

    tmp_file = tmp_dir / (hashlib.sha256(key.encode("utf-8")).hexdigest() + ".part")
    actual_sha = _stream_s3_to_file_or_hash(s3, bucket, key, expected_size, dest=tmp_file)
    if s3_sha and actual_sha != s3_sha:
        tmp_file.unlink(missing_ok=True)
        raise ValueError(f"S3 source readback mismatch for {key}: sha={actual_sha}/{s3_sha}")
    meta["sha256"] = actual_sha
    existing_id = existing_drive["id"] if existing_drive else None
    try:
        meta_out = drive._upload_resumable(
            bucket=bucket,
            key=key,
            size=expected_size,
            expected_sha256=actual_sha,
            stream_factory=lambda: tmp_file.open("rb"),
            content_type=ctype,
            metadata=meta,
            existing_file_id=existing_id,
        )
    finally:
        tmp_file.unlink(missing_ok=True)

    drive_size = int(meta_out.get("size") or 0)
    drive_sha = meta_out.get("sha256Checksum")
    if drive_size != expected_size or (expected_size > 0 and drive_sha != actual_sha):
        raise ValueError(f"Drive server verification mismatch for {key}: size={drive_size}/{expected_size} sha={drive_sha}/{actual_sha}")
    return {"key": key, "size": expected_size, "sha256": actual_sha, "status": "migrated"}


def migrate_from_s3(*, workers: int = 4, s3_endpoint: str | None = None, s3_region: str | None = None) -> dict:
    from infra.storage.archive_config import s3_client, settings

    cfg = settings()
    bucket = cfg["bucket"]
    s3 = s3_client(endpoint=s3_endpoint, region=s3_region, read_timeout=180)
    drive = DriveArchiveClient(bucket=bucket, quota_project=cfg.get("quota_project"))
    drive.head_bucket(Bucket=bucket)

    receipt_dir = ROOT / ".bookkeeping/drive-migration"
    receipt_dir.mkdir(parents=True, exist_ok=True)
    receipts_file = receipt_dir / "receipts.jsonl"
    receipts_by_key: dict[str, dict] = {}
    if receipts_file.exists():
        for line in receipts_file.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                receipts_by_key[row["key"]] = row

    items: list[dict] = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket):
        items.extend(page.get("Contents", []))

    live_drive, duplicates = _live_drive_map(drive, bucket)
    if duplicates:
        raise RuntimeError(f"Google Drive contains duplicate objects: {duplicates}")

    for folder in sorted({f"{bucket}/{it['Key'].strip('/').rsplit('/', 1)[0]}" if "/" in it["Key"].strip("/") else bucket for it in items}):
        drive._ensure_folder_path(folder)

    migrated = already = 0
    total_bytes = sum(int(it["Size"]) for it in items)
    receipt_lock = threading.Lock()

    with tempfile.TemporaryDirectory(dir=ROOT / ".cache", prefix="drive-migrate-") as tmp:
        tmp_dir = Path(tmp)
        for _, res in _run_bounded_pool(
            items,
            lambda it: _migrate_one(s3, drive, bucket, it, tmp_dir, live_drive, receipts_by_key),
            max_workers=workers,
        ):
            if res["status"] == "migrated":  # type: ignore[index]
                migrated += 1
            else:
                already += 1
            if res["status"] == "migrated" or res["key"] not in receipts_by_key:  # type: ignore[index]
                with receipt_lock, receipts_file.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(res) + "\n")
            print(
                json.dumps(
                    {
                        "completed": migrated + already,
                        "total": len(items),
                        "key": res["key"],  # type: ignore[index]
                        "bytes": res["size"],  # type: ignore[index]
                        "status": res["status"],  # type: ignore[index]
                    }
                ),
                flush=True,
            )

    return {
        "bucket": bucket,
        "total_objects": len(items),
        "total_mb": round(total_bytes / 1e6, 2),
        "newly_migrated": migrated,
        "verified_existing": already,
        "receipts": str(receipts_file.relative_to(ROOT)),
    }


def verify_migration(*, s3_endpoint: str | None = None, s3_region: str | None = None) -> dict:
    from infra.storage.archive_config import s3_client, settings

    cfg = settings()
    bucket = cfg["bucket"]
    s3 = s3_client(endpoint=s3_endpoint, region=s3_region, read_timeout=180)
    drive = DriveArchiveClient(bucket=bucket, quota_project=cfg.get("quota_project"))

    s3_items: dict[str, dict] = {}
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket):
        for obj in page.get("Contents", []):
            s3_items[obj["Key"]] = obj

    drive_items, duplicates = _live_drive_map(drive, bucket)

    missing = sorted(set(s3_items) - set(drive_items))
    mismatched: list[dict] = []
    verified_by = {"sha256_metadata": 0, "md5_etag": 0, "streamed_s3_sha256": 0}

    def _verify_one(key: str, s3_obj: dict) -> dict | None:
        dobj = drive_items[key]
        s3_size = int(s3_obj["Size"])
        d_size = int(dobj.get("size") or 0)
        if s3_size != d_size:
            return {"key": key, "reason": "size_mismatch", "s3_size": s3_size, "drive_size": d_size}
        head = s3.head_object(Bucket=bucket, Key=key)
        s3_sha = (head.get("Metadata") or {}).get("sha256")
        d_sha = dobj.get("sha256Checksum")
        if s3_sha:
            if d_sha != s3_sha:
                return {"key": key, "reason": "sha256_mismatch", "s3_sha256": s3_sha, "drive_sha256": d_sha}
            return {"method": "sha256_metadata"}
        s3_md5 = _s3_plain_md5(head)
        d_md5 = dobj.get("md5Checksum")
        if s3_md5:
            if d_md5 != s3_md5:
                return {"key": key, "reason": "md5_mismatch", "s3_md5": s3_md5, "drive_md5": d_md5}
            return {"method": "md5_etag"}
        computed = _stream_s3_to_file_or_hash(s3, bucket, key, s3_size, dest=None)
        if s3_size > 0 and d_sha != computed:
            return {"key": key, "reason": "streamed_sha256_mismatch", "s3_sha256": computed, "drive_sha256": d_sha}
        return {"method": "streamed_s3_sha256"}

    present = [(k, s3_items[k]) for k in sorted(set(s3_items) & set(drive_items))]
    for _, res in _run_bounded_pool(present, lambda pair: _verify_one(pair[0], pair[1]), max_workers=6):
        if res and "reason" in res:  # type: ignore[operator]
            mismatched.append(res)  # type: ignore[arg-type]
        elif res:
            verified_by[res["method"]] += 1  # type: ignore[index]

    drive.sync_index(bucket)
    return {
        "s3_objects": len(s3_items),
        "drive_objects": len(drive_items),
        "duplicates": duplicates,
        "missing": missing,
        "mismatched": mismatched,
        "verified_by": verified_by,
        "ok": not missing and not duplicates and not mismatched,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="Sync Drive index and print archive summary")
    mig = sub.add_parser("migrate-from-s3", help="Copy and verify all S3 archive objects into Google Drive")
    mig.add_argument("--workers", type=int, default=4)
    mig.add_argument("--s3-endpoint", help="Override source S3 endpoint URL")
    mig.add_argument("--s3-region", help="Override source S3 region")
    ver = sub.add_parser("verify-migration", help="Compare Infomaniak S3 and Google Drive objects by checksum")
    ver.add_argument("--s3-endpoint", help="Override source S3 endpoint URL")
    ver.add_argument("--s3-region", help="Override source S3 region")
    args = parser.parse_args()

    if args.command == "status":
        drive = DriveArchiveClient()
        folder_id = drive._ensure_folder_path(drive.default_bucket)
        listed = drive.list_objects_v2(Bucket=drive.default_bucket)
        contents = listed["Contents"]
        out = {
            "bucket": drive.default_bucket,
            "quota_project": drive.quota_project,
            "folder_id": folder_id,
            "objects": len(contents),
            "total_mb": round(sum(c["Size"] for c in contents) / 1e6, 2),
        }
    elif args.command == "migrate-from-s3":
        out = migrate_from_s3(workers=args.workers, s3_endpoint=args.s3_endpoint, s3_region=args.s3_region)
    else:
        out = verify_migration(s3_endpoint=args.s3_endpoint, s3_region=args.s3_region)
    print(json.dumps(out, indent=2))
    if args.command == "verify-migration" and not out.get("ok", False):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
