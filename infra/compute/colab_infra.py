#!/usr/bin/env python3
"""Foreground Google Colab GPU provider and Google Drive / S3 transport."""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import fcntl
from importlib import resources
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import textwrap
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

STORAGE_CONFIG_PATH = ROOT / "infra/compute/serverless/storage_config.py"
PKCE_PATH = ROOT / ".cache/colab-oauth-pkce.json"
LOCK_PATH = ROOT / ".cache/colab-infra.lock"
JOB_PREFIXES_PATH = ROOT / ".cache/colab-job-prefixes.json"
GPU_CHOICES = ("T4", "L4", "G4", "A100", "H100")
STARTUP_CLAIM_TIMEOUT_S = 180.0
CLAIM_RELEASE_GRACE_S = 300.0
DEFAULT_HARD_DEADLINE_S = 7200.0

_RUNNER_SCRIPT = textwrap.dedent('''\
    import base64
    import copy
    import fcntl
    import hashlib
    import http.server
    import importlib.util
    import json
    import os
    from pathlib import Path
    import re
    import shutil
    import socketserver
    import subprocess
    import sys
    import threading
    import time
    import traceback
    import urllib.error
    import urllib.parse
    import urllib.request

    _STDLIB_URLOPEN = urllib.request.urlopen
    JOB_DIR = Path("/content/colab_job")
    PAYLOAD_PATH = Path(os.environ.get("COLAB_PAYLOAD_FILE") or (JOB_DIR / "payload.json"))
    LOG_PATH = JOB_DIR / "runner.log"
    PID_PATH = JOB_DIR / "runner.pid"
    SUPERVISOR_STATE_PATH = JOB_DIR / "supervisor-state.json"
    OWN_SUPERVISOR_STATE_PATH = Path(os.environ.get("COLAB_SUPERVISOR_STATE_FILE") or str(SUPERVISOR_STATE_PATH))
    CLAIM_OWNER_PATH = JOB_DIR / "claim-owner.json"
    SUPERVISOR_LOCK_PATH = JOB_DIR / "supervisor-state.lock"


    def _log(msg):
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        line = f"[{ts}] {msg}\\n"
        with LOG_PATH.open("a", encoding="utf-8") as stream:
            stream.write(line)


    def _redact(text, secrets):
        for secret in secrets:
            if secret:
                text = text.replace(secret, "[REDACTED]")
        return re.sub(
            r"([?&](?:X-Amz-Signature|X-Amz-Credential|X-Amz-Security-Token|Signature|AWSAccessKeyId|access_token|colab-runtime-proxy-token|token|upload_id|id)=)[^&\\s'\\\"]+",
            r"\\1[REDACTED]",
            text,
        )


    def _log_exc(prefix, exc, secrets):
        _log(f"{prefix}: {type(exc).__name__}: {_redact(str(exc), secrets)}")


    def _retry_after_seconds(exc):
        hdrs = getattr(exc, "headers", None)
        if not hdrs:
            return None
        raw = str(hdrs.get("Retry-After") or "").strip()
        if raw.isdigit():
            secs = int(raw)
            if 0 < secs <= 60:
                return secs
        return None


    def _put_json(url, obj, secrets=None, retries=5):
        if not url:
            return
        body = (json.dumps(obj, allow_nan=False) + "\\n").encode("utf-8")
        for attempt in range(retries):
            try:
                req = urllib.request.Request(
                    url,
                    data=body,
                    method="PUT",
                    headers={"Content-Length": str(len(body))},
                )
                with urllib.request.urlopen(req, timeout=60) as resp:
                    resp.read()
                return
            except urllib.error.HTTPError as exc:
                if exc.code == 429:
                    delay = _retry_after_seconds(exc)
                    if delay is not None and attempt < retries - 1:
                        time.sleep(delay)
                        continue
                    _log_exc("put_json rate limited", exc, secrets or [])
                    raise
                if exc.code in (400, 401, 403, 404, 412) or attempt == retries - 1:
                    _log_exc("put_json failed", exc, secrets or [])
                    raise
                time.sleep(min(2 ** attempt, 10))
            except Exception as exc:
                if attempt == retries - 1:
                    _log_exc("put_json failed", exc, secrets or [])
                    raise
                time.sleep(min(2 ** attempt, 10))


    def _atomic_write_json(path_obj, obj):
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        tmp = path_obj.with_name(f".{path_obj.name}.{os.getpid()}.{os.urandom(4).hex()}.tmp")
        tmp.write_text(json.dumps(obj, allow_nan=False) + "\\n", encoding="utf-8")
        os.replace(tmp, path_obj)


    def _read_json_file(path_obj):
        if not path_obj.is_file():
            return None
        try:
            raw = json.loads(path_obj.read_text(encoding="utf-8"))
        except Exception:
            return None
        return raw if isinstance(raw, dict) else None


    def _record_local_claim_owner():
        SUPERVISOR_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
        with SUPERVISOR_LOCK_PATH.open("a+") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                _atomic_write_json(CLAIM_OWNER_PATH, {"pid": os.getpid(), "claimed_at": time.time()})
                cur = _read_json_file(SUPERVISOR_STATE_PATH)
                if not cur or cur.get("status") != "OWNER_COMPLETED":
                    _atomic_write_json(SUPERVISOR_STATE_PATH, {
                        "schema": "robot-learning-lab.colab-supervisor-state.v1",
                        "status": "CLAIM_ACQUIRED",
                        "pid": os.getpid(),
                    })
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)


    def _write_supervisor_state(state_obj, *, is_owner=False):
        obj = dict(state_obj)
        obj.setdefault("pid", os.getpid())
        _atomic_write_json(OWN_SUPERVISOR_STATE_PATH, obj)
        SUPERVISOR_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
        with SUPERVISOR_LOCK_PATH.open("a+") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                owner = _read_json_file(CLAIM_OWNER_PATH)
                cur = _read_json_file(SUPERVISOR_STATE_PATH)
                if is_owner:
                    if owner is None:
                        _atomic_write_json(CLAIM_OWNER_PATH, {"pid": os.getpid(), "claimed_at": time.time()})
                    _atomic_write_json(SUPERVISOR_STATE_PATH, obj)
                    return
                if owner is not None and owner.get("pid") != os.getpid():
                    return
                cur_status = cur.get("status") if isinstance(cur, dict) else None
                if cur_status in ("CLAIM_ACQUIRED", "OWNER_COMPLETED"):
                    return
                if cur_status == "DUPLICATE_SUPPRESSED" and obj.get("status") == "PRE_CLAIM_FAILED":
                    return
                _atomic_write_json(SUPERVISOR_STATE_PATH, obj)
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)


    def _remote_claim_held_or_ambiguous(raw_data):
        owner = _read_json_file(CLAIM_OWNER_PATH)
        if owner is not None and owner.get("pid") != os.getpid():
            return True
        cur = _read_json_file(SUPERVISOR_STATE_PATH)
        if isinstance(cur, dict) and cur.get("status") in ("CLAIM_ACQUIRED", "OWNER_COMPLETED", "DUPLICATE_SUPPRESSED"):
            return True
        if not isinstance(raw_data, dict):
            return False
        presigned = raw_data.get("presigned")
        if not isinstance(presigned, dict):
            return False
        is_patched = (
            urllib.request.urlopen is not _STDLIB_URLOPEN
            or getattr(urllib.request.urlopen, "__module__", "") != "urllib.request"
        )
        progress = presigned.get("progress") or {}
        drive_put = presigned.get("_drive_put")
        if isinstance(drive_put, dict):
            pkey = progress.get("key")
            uris = drive_put.get(pkey) if pkey else None
            if isinstance(uris, list) and uris and isinstance(uris[0], str):
                claim_uri = uris[0]
                host = (urllib.parse.urlparse(claim_uri).hostname or "").lower()
                if not host.endswith(".invalid") or is_patched:
                    req = urllib.request.Request(
                        claim_uri,
                        data=b"",
                        method="PUT",
                        headers={"Content-Length": "0", "Content-Range": "bytes */*"},
                    )
                    try:
                        with urllib.request.urlopen(req, timeout=20) as resp:
                            if resp.status in (200, 201):
                                return True
                    except urllib.error.HTTPError as exc:
                        if exc.code == 308:
                            return False
                        return True
                    except Exception:
                        return True
            return False
        prog_get = progress.get("get")
        if isinstance(prog_get, str) and prog_get.startswith(("http://", "https://")) and "__COLAB_PROXY_" not in prog_get:
            host = (urllib.parse.urlparse(prog_get).hostname or "").lower()
            if not host.endswith(".invalid") or is_patched:
                req = urllib.request.Request(prog_get, method="GET")
                try:
                    with urllib.request.urlopen(req, timeout=20):
                        return True
                except urllib.error.HTTPError as exc:
                    if exc.code == 404:
                        return False
                    return True
                except Exception:
                    return True
        return False


    def _put_startup_failure(url, obj, secrets=None):
        if not url:
            return
        try:
            _put_json(url, obj, secrets=secrets, retries=2)
        except Exception as exc:
            _log_exc("Failed to upload startup failure", exc, secrets or [])


    def _unassign_self(secrets=None):
        addr = os.environ.get("TBE_RUNTIME_ADDR")
        if not addr:
            _log("TBE_RUNTIME_ADDR unset; skipping self-unassign")
            return
        for attempt in range(3):
            try:
                req = urllib.request.Request(f"http://{addr}/unassign", data=b"", method="POST")
                with urllib.request.urlopen(req, timeout=15) as resp:
                    _log(f"self-unassign status={resp.status}")
                return
            except Exception as exc:
                _log_exc(f"self-unassign attempt={attempt + 1}", exc, secrets or [])
                if attempt < 2:
                    time.sleep(2)


    def _collect_secrets(payload):
        secrets = []
        kwargs = payload.get("kwargs")
        if isinstance(kwargs, dict):
            data = kwargs.get("data")
            if isinstance(data, dict):
                auth = data.get("storage_auth") or {}
                if isinstance(auth, dict):
                    secrets.extend(str(v) for v in auth.values() if v)
                presigned = data.get("presigned")
                if isinstance(presigned, dict):
                    stack = [presigned]
                    while stack:
                        item = stack.pop()
                        if isinstance(item, dict):
                            for k, v in item.items():
                                if k in ("get", "put", "claim_put", "Authorization", "client_secret", "refresh_token") and isinstance(v, str):
                                    secrets.append(v)
                                elif isinstance(v, (dict, list)):
                                    stack.append(v)
                        elif isinstance(item, list):
                            for v in item:
                                if isinstance(v, str):
                                    secrets.append(v)
                                elif isinstance(v, (dict, list)):
                                    stack.append(v)
        for key in ("runner_result_put_url", "completion_put_url", "startup_failure_put_url"):
            if payload.get(key):
                secrets.append(payload[key])
        return secrets


    def _rewrite_proxy_urls(obj, port, token, secrets):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k == "_drive_put":
                    continue
                if isinstance(v, str) and "__COLAB_PROXY_" in v:
                    new_v = v.replace("__COLAB_PROXY_PORT__", str(port)).replace("__COLAB_PROXY_TOKEN__", token)
                    obj[k] = new_v
                    secrets.append(new_v)
                elif isinstance(v, (dict, list)):
                    _rewrite_proxy_urls(v, port, token, secrets)
        elif isinstance(obj, list):
            for idx, v in enumerate(obj):
                if isinstance(v, str) and "__COLAB_PROXY_" in v:
                    new_v = v.replace("__COLAB_PROXY_PORT__", str(port)).replace("__COLAB_PROXY_TOKEN__", token)
                    obj[idx] = new_v
                    secrets.append(new_v)
                elif isinstance(v, (dict, list)):
                    _rewrite_proxy_urls(v, port, token, secrets)


    def _start_drive_proxy(data, secrets, claim_owner_event):
        presigned = data.get("presigned") if isinstance(data, dict) else None
        if not (isinstance(presigned, dict) and isinstance(presigned.get("_drive_put"), dict)):
            return None
        drive_put = presigned["_drive_put"]
        proxy_token = os.urandom(16).hex()
        proxy_cache = JOB_DIR / "proxy_cache"
        proxy_cache.mkdir(parents=True, exist_ok=True)
        cache_lock = threading.Lock()
        presigned_input_key = (presigned.get("input") or {}).get("key")
        raw_input_key = data.get("input_key")
        if raw_input_key is not None and raw_input_key != presigned_input_key:
            raise ValueError(f"Mismatched data.input_key {raw_input_key!r} != presigned.input.key {presigned_input_key!r}")
        input_key = presigned_input_key
        progress_key = (presigned.get("progress") or {}).get("key")
        secrets.append(proxy_token)

        class _ProxyHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            log_message = lambda *a, **k: None

            def _extract_key(self):
                parsed = urllib.parse.urlparse(self.path)
                prefix_path = "/" + proxy_token + "/"
                if not parsed.path.startswith(prefix_path):
                    return None, parsed.query
                return urllib.parse.unquote(parsed.path[len(prefix_path):]), parsed.query

            def do_GET(self):
                key, _ = self._extract_key()
                if key is None:
                    self.send_response(403)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                staged = JOB_DIR / "staged_input.bin"
                if key == input_key and staged.is_file():
                    size = staged.stat().st_size
                    self.send_response(200)
                    self.send_header("Content-Length", str(size))
                    self.end_headers()
                    with staged.open("rb") as src:
                        shutil.copyfileobj(src, self.wfile, 1 << 20)
                    return

                kh = hashlib.sha256(key.encode("utf-8")).hexdigest()
                meta_path = proxy_cache / (kh + ".json")
                data_path = proxy_cache / (kh + ".bin")
                with cache_lock:
                    if not (meta_path.is_file() and data_path.is_file()):
                        self.send_response(404)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    info = json.loads(meta_path.read_text(encoding="utf-8"))
                    local_copy = data_path.read_bytes() if info["size"] <= (8 << 20) else None

                probe_req = urllib.request.Request(
                    info["drive_uri"],
                    data=b"",
                    method="PUT",
                    headers={"Content-Length": "0", "Content-Range": "bytes */*"},
                )
                try:
                    with urllib.request.urlopen(probe_req, timeout=30) as presp:
                        pstatus = presp.status
                        praw = presp.read()
                    pmeta = json.loads(praw.decode("utf-8")) if praw else None
                except urllib.error.HTTPError as exc:
                    err_b = exc.read()
                    self.send_response(exc.code)
                    self.send_header("Content-Length", str(len(err_b)))
                    self.end_headers()
                    self.wfile.write(err_b)
                    return
                except Exception:
                    self.send_response(502)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                if (
                    pstatus not in (200, 201)
                    or not isinstance(pmeta, dict)
                    or (info["size"] > 0 and pmeta.get("sha256Checksum") != info["sha256"])
                    or int(pmeta.get("size") or 0) != info["size"]
                ):
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                if local_copy is not None:
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(local_copy)))
                    self.end_headers()
                    self.wfile.write(local_copy)
                    return
                with cache_lock:
                    size = data_path.stat().st_size
                    self.send_response(200)
                    self.send_header("Content-Length", str(size))
                    self.end_headers()
                    with data_path.open("rb") as src:
                        shutil.copyfileobj(src, self.wfile, 1 << 20)

            def do_PUT(self):
                key, query = self._extract_key()
                if key is None:
                    self.send_response(403)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                q_slot = (urllib.parse.parse_qs(query).get("slot") or ["0"])[0]
                if not q_slot.isdigit() or key not in drive_put:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                slot_idx = int(q_slot)
                uris = drive_put[key]
                if slot_idx < 0 or slot_idx >= len(uris):
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                drive_uri = uris[slot_idx]
                total_len = int(self.headers.get("Content-Length") or 0)
                kh = hashlib.sha256(key.encode("utf-8")).hexdigest()
                tmp_path = proxy_cache / (kh + f".part-{os.urandom(6).hex()}")
                h = hashlib.sha256()
                got = 0
                try:
                    with tmp_path.open("wb") as out:
                        while got < total_len:
                            block = self.rfile.read(min(1 << 20, total_len - got))
                            if not block:
                                break
                            h.update(block)
                            out.write(block)
                            got += len(block)
                    if got != total_len:
                        self.send_response(400)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    sha = h.hexdigest()
                    with tmp_path.open("rb") as stream:
                        up_req = urllib.request.Request(
                            drive_uri,
                            data=b"" if total_len == 0 else stream,
                            method="PUT",
                            headers={"Content-Length": str(total_len)},
                        )
                        try:
                            with urllib.request.urlopen(up_req, timeout=600) as dresp:
                                status = dresp.status
                                raw = dresp.read()
                        except urllib.error.HTTPError as exc:
                            err_b = exc.read()
                            self.send_response(exc.code)
                            self.send_header("Content-Length", str(len(err_b)))
                            self.end_headers()
                            self.wfile.write(err_b)
                            return

                    try:
                        meta = json.loads(raw.decode("utf-8")) if raw else None
                    except ValueError:
                        meta = None
                    if (
                        status in (200, 201)
                        and isinstance(meta, dict)
                        and int(meta.get("size") or 0) == total_len
                        and (total_len == 0 or meta.get("sha256Checksum") == sha)
                    ):
                        meta_path = proxy_cache / (kh + ".json")
                        data_path = proxy_cache / (kh + ".bin")
                        with cache_lock:
                            os.replace(tmp_path, data_path)
                            meta_path.write_text(json.dumps({"drive_uri": drive_uri, "sha256": sha, "size": total_len}), encoding="utf-8")
                        if key == progress_key and slot_idx == 0:
                            claim_owner_event.set()
                            _record_local_claim_owner()
                    self.send_response(status)
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                finally:
                    tmp_path.unlink(missing_ok=True)

        class _LoopbackSrv(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True

        srv = _LoopbackSrv(("127.0.0.1", 0), _ProxyHandler)
        port = srv.server_address[1]
        _rewrite_proxy_urls(presigned, port, proxy_token, secrets)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        return srv


    def _install_missing(deps):
        missing = []
        for spec in deps or []:
            pkg = spec.split("==")[0].split(">=")[0].split("<=")[0].split("[")[0].strip()
            mod = pkg.replace("-", "_")
            if mod and importlib.util.find_spec(mod) is None:
                missing.append(spec)
        if missing:
            _log(f"Installing missing dependencies: {missing}")
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)


    def main():
        PID_PATH.write_text(str(os.getpid()))
        payload = json.loads(PAYLOAD_PATH.read_text(encoding="utf-8"))
        secrets = _collect_secrets(payload)
        hard_deadline_s = float(payload.get("hard_deadline_s") or 7200)
        result_url = payload.get("runner_result_put_url")
        started = time.monotonic()
        finished = threading.Event()
        claim_owner_event = threading.Event()
        os.environ.pop("COLAB_JOB_CLAIM_OWNER", None)

        fmt = payload.get("serialization_format", "json")
        kwargs = payload.get("kwargs") if fmt == "json" else None
        data = kwargs.get("data") if isinstance(kwargs, dict) else None
        raw_data_snapshot = copy.deepcopy(data) if isinstance(data, dict) else None
        startup_failure_url = payload.get("startup_failure_put_url")
        if not startup_failure_url and isinstance(data, dict) and isinstance(data.get("presigned"), dict):
            startup_failure_url = (data["presigned"].get("startup_failure") or {}).get("put")
        requires_claim = bool(
            isinstance(data, dict)
            and (
                isinstance(data.get("presigned"), dict)
                or data.get("storage_auth")
                or data.get("storage_config")
                or data.get("output_prefix")
                or data.get("output_key")
                or data.get("progress_key")
            )
        )
        suppressed_duplicate = [False]
        proxy_srv = None

        def is_claim_owner():
            if suppressed_duplicate[0]:
                return False
            if not requires_claim:
                return True
            if os.environ.get("COLAB_JOB_CLAIM_OWNER") != "1":
                return False
            if proxy_srv is not None and not claim_owner_event.is_set():
                return False
            return True

        _orig_environ_setitem = os._Environ.__setitem__

        def _tracked_environ_setitem(env_self, k, v):
            _orig_environ_setitem(env_self, k, v)
            if env_self is os.environ and k == "COLAB_JOB_CLAIM_OWNER" and str(v) == "1":
                if proxy_srv is None or claim_owner_event.is_set():
                    _record_local_claim_owner()

        os._Environ.__setitem__ = _tracked_environ_setitem

        def _watchdog():
            if finished.wait(hard_deadline_s + 180):
                return
            if not is_claim_owner():
                if suppressed_duplicate[0] or _remote_claim_held_or_ambiguous(raw_data_snapshot):
                    _log("Hard deadline watchdog on non-owner runner while claim held/suppressed; exiting without unassign.")
                    try:
                        _write_supervisor_state({
                            "schema": "robot-learning-lab.colab-supervisor-state.v1",
                            "status": "DUPLICATE_SUPPRESSED",
                            "wall_s": time.monotonic() - started,
                        })
                    except Exception as exc:
                        _log_exc("watchdog duplicate state write failed", exc, secrets)
                    os._exit(1)
                _log("Hard deadline watchdog on non-owner runner; recording PRE_CLAIM_FAILED before exit.")
                wall_s = time.monotonic() - started
                err_msg = "Runner exceeded hard_deadline_s + 180s watchdog before claiming job lock"
                try:
                    _write_supervisor_state({
                        "schema": "robot-learning-lab.colab-supervisor-state.v1",
                        "status": "PRE_CLAIM_FAILED",
                        "wall_s": wall_s,
                        "error": err_msg,
                    })
                except Exception as exc:
                    _log_exc("watchdog supervisor state write failed", exc, secrets)
                _put_startup_failure(startup_failure_url, {
                    "schema": "robot-learning-lab.colab-startup-failure.v1",
                    "status": "PRE_CLAIM_FAILED",
                    "wall_s": wall_s,
                    "error": err_msg,
                }, secrets=secrets)
                os._exit(1)
            _log("Hard deadline watchdog triggered; uploading timeout status and unassigning.")
            timeout_outcome = {
                "schema": "robot-learning-lab.colab-runner-result.v1",
                "status": "TIMED_OUT",
                "wall_s": time.monotonic() - started,
                "error": "Runner exceeded hard_deadline_s + 180s watchdog",
            }
            try:
                _write_supervisor_state({
                    "schema": "robot-learning-lab.colab-supervisor-state.v1",
                    "status": "OWNER_COMPLETED",
                    "wall_s": timeout_outcome["wall_s"],
                    "outcome": timeout_outcome,
                }, is_owner=True)
            except Exception as exc:
                _log_exc("watchdog owner state write failed", exc, secrets)
            try:
                _put_json(result_url, timeout_outcome, secrets=secrets, retries=2)
            except Exception as exc:
                _log_exc("watchdog put_json failed", exc, secrets)
            _unassign_self(secrets)
            os._exit(1)

        timer = threading.Thread(target=_watchdog, daemon=True)
        timer.start()

        outcome = {"schema": "robot-learning-lab.colab-runner-result.v1", "status": "FAILED"}
        try:
            if fmt != "json":
                raise ValueError(f"Unsupported serialization_format: {fmt}")

            proxy_srv = _start_drive_proxy(data, secrets, claim_owner_event) if isinstance(data, dict) else None

            if not (isinstance(data, dict) and data.get("presigned")):
                _install_missing(payload.get("dependencies"))

            ns = {"__name__": "__colab_worker__"}
            exec(compile(payload["function_code"], "<colab_worker>", "exec"), ns)
            fn = ns[payload["function_name"]]
            _log(f"Starting {payload['function_name']}")
            result = fn(**kwargs)
            if isinstance(result, dict) and result.get("status") == "duplicate_execution_suppressed":
                suppressed_duplicate[0] = True
            _log(f"Completed {payload['function_name']}")
            outcome = {
                "schema": "robot-learning-lab.colab-runner-result.v1",
                "status": "COMPLETED",
                "wall_s": time.monotonic() - started,
                "output": {"json_result": result},
            }
        except BaseException as exc:
            tb = _redact(traceback.format_exc()[-8000:], secrets)
            _log(f"Unhandled error: {type(exc).__name__}: {_redact(str(exc), secrets)}\\n{tb}")
            outcome = {
                "schema": "robot-learning-lab.colab-runner-result.v1",
                "status": "FAILED",
                "wall_s": time.monotonic() - started,
                "error": _redact(f"{type(exc).__name__}: {exc}", secrets),
                "traceback": tb,
            }
        finally:
            os._Environ.__setitem__ = _orig_environ_setitem
            try:
                if is_claim_owner():
                    try:
                        _write_supervisor_state({
                            "schema": "robot-learning-lab.colab-supervisor-state.v1",
                            "status": "OWNER_COMPLETED",
                            "wall_s": time.monotonic() - started,
                            "outcome": outcome,
                        }, is_owner=True)
                    except Exception as exc:
                        _log_exc("Failed to write owner supervisor state", exc, secrets)
                    try:
                        _put_json(result_url, outcome, secrets=secrets)
                    except Exception as exc:
                        _log_exc("Failed to upload runner result", exc, secrets)
                    finished.set()
                    time.sleep(2)
                    _unassign_self(secrets)
                elif suppressed_duplicate[0] or _remote_claim_held_or_ambiguous(raw_data_snapshot):
                    try:
                        _write_supervisor_state({
                            "schema": "robot-learning-lab.colab-supervisor-state.v1",
                            "status": "DUPLICATE_SUPPRESSED",
                            "wall_s": time.monotonic() - started,
                        })
                    except Exception as exc:
                        _log_exc("Failed to write duplicate supervisor state", exc, secrets)
                    finished.set()
                    _log("Duplicate execution suppressed or claim held by peer; skipping runner-result publication and runtime release.")
                else:
                    wall_s = time.monotonic() - started
                    err_msg = outcome.get("error") or "Worker exited before claiming job lock"
                    try:
                        _write_supervisor_state({
                            "schema": "robot-learning-lab.colab-supervisor-state.v1",
                            "status": "PRE_CLAIM_FAILED",
                            "wall_s": wall_s,
                            "error": err_msg,
                            "traceback": outcome.get("traceback"),
                        })
                    except Exception as exc:
                        _log_exc("Failed to write pre-claim supervisor state", exc, secrets)
                    _put_startup_failure(startup_failure_url, {
                        "schema": "robot-learning-lab.colab-startup-failure.v1",
                        "status": "PRE_CLAIM_FAILED",
                        "wall_s": wall_s,
                        "error": err_msg,
                        "traceback": outcome.get("traceback"),
                    }, secrets=secrets)
                    finished.set()
                    _log("Pre-claim startup failure recorded; skipping runner-result publication and direct self-unassign.")
            finally:
                if proxy_srv is not None:
                    try:
                        proxy_srv.shutdown()
                        proxy_srv.server_close()
                    except Exception:
                        pass


    if __name__ == "__main__":
        main()
''')


def serialize_kwargs(kwargs: dict) -> str:
    """Disabled: workers must use JSON serialization and presigned capability URLs."""
    del kwargs
    raise RuntimeError("cloudpickle serialization is disabled; pass JSON kwargs instead")


def transport_config() -> dict:
    """Return S3 transport config derived from infra.storage.archive_config."""
    from infra.storage.archive_config import settings

    s = settings()
    if not s.get("bucket") or not s.get("endpoint"):
        raise SystemExit(
            "Configure data/private-archive.json or ROBOTLAB_ARCHIVE_BUCKET / ROBOTLAB_ARCHIVE_ENDPOINT first."
        )
    return {
        "bucket": s["bucket"],
        "region": s.get("region") or "us-east-1",
        "endpoint": s["endpoint"],
        "prefix": "robot-learning-lab/v1",
    }


def write_storage_config() -> dict:
    """Write Git-ignored infra/compute/serverless/storage_config.py from archive_config."""
    cfg = transport_config()
    text = (
        "# Generated from archive_config settings; contains no credentials.\n"
        f"CONFIG = {repr(cfg)}\n"
    )
    if not STORAGE_CONFIG_PATH.exists() or STORAGE_CONFIG_PATH.read_text() != text:
        STORAGE_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        STORAGE_CONFIG_PATH.write_text(text)
    return cfg


def transport_s3():
    """Return (storage_client, bucket, provider_id) using the configured private archive."""
    from infra.storage.archive_config import client as archive_client

    cfg = write_storage_config()
    return archive_client(), cfg["bucket"], "colab"


def _redact_local(text: str, secrets=()) -> str:
    for secret in secrets or ():
        if isinstance(secret, str) and secret:
            text = text.replace(secret, "[REDACTED]")
    return re.sub(
        r"([?&](?:X-Amz-Signature|X-Amz-Credential|X-Amz-Security-Token|Signature|AWSAccessKeyId|access_token|colab-runtime-proxy-token|token|upload_id|id)=)[^&\s'\"]+",
        r"\1[REDACTED]",
        text,
    )


def _collect_local_secrets(payload: dict | None, *extra_tokens: str | None) -> list[str]:
    secrets = [str(tok) for tok in extra_tokens if isinstance(tok, str) and tok]
    if not isinstance(payload, dict):
        return secrets
    for key in ("runner_result_put_url", "completion_put_url", "startup_failure_put_url"):
        val = payload.get(key)
        if isinstance(val, str) and val:
            secrets.append(val)
    kwargs = payload.get("kwargs")
    data = kwargs.get("data") if isinstance(kwargs, dict) else None
    if isinstance(data, dict):
        auth = data.get("storage_auth") or {}
        if isinstance(auth, dict):
            secrets.extend(str(v) for v in auth.values() if isinstance(v, str) and v)
        presigned = data.get("presigned")
        if isinstance(presigned, dict):
            stack = [presigned]
            while stack:
                item = stack.pop()
                if isinstance(item, dict):
                    for k, v in item.items():
                        if (
                            k in ("get", "put", "claim_put", "Authorization", "client_secret", "refresh_token", "token")
                            and isinstance(v, str)
                            and v
                        ):
                            secrets.append(v)
                        elif isinstance(v, (dict, list)):
                            stack.append(v)
                elif isinstance(item, list):
                    for v in item:
                        if isinstance(v, str) and v:
                            secrets.append(v)
                        elif isinstance(v, (dict, list)):
                            stack.append(v)
    return secrets


def _sanitize_exception(exc: BaseException, secrets=()) -> BaseException:
    clean_msg = _redact_local(str(exc), secrets=secrets)
    if isinstance(exc, SystemExit):
        code = _redact_local(exc.code, secrets=secrets) if isinstance(exc.code, str) else exc.code
        sanitized: BaseException = SystemExit(code)
    else:
        sanitized = None
        try:
            candidate = type(exc)(clean_msg)
            if str(candidate) == clean_msg:
                sanitized = candidate
        except Exception:
            sanitized = None
        if sanitized is None:
            sanitized = RuntimeError(f"{type(exc).__name__}: {clean_msg}" if clean_msg else type(exc).__name__)
        for attr in ("request", "response", "response_body", "url", "headers", "fp"):
            if hasattr(sanitized, attr):
                try:
                    setattr(sanitized, attr, None)
                except Exception:
                    pass
    sanitized.__cause__ = None
    sanitized.__context__ = None
    return sanitized


def _record_job_prefix(
    endpoint: str | None,
    session_name: str | None,
    bucket: str | None,
    output_prefix: str | None,
    *,
    hard_deadline_s: float | None = None,
    notebook_hash: str | None = None,
) -> None:
    if not output_prefix:
        return
    clean_prefix = output_prefix.strip("/")
    now = time.time()
    effective_deadline_s = float(hard_deadline_s or DEFAULT_HARD_DEADLINE_S)
    JOB_PREFIXES_PATH.parent.mkdir(parents=True, exist_ok=True)
    lock_file = JOB_PREFIXES_PATH.with_suffix(".lock")
    with lock_file.open("a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            data = json.loads(JOB_PREFIXES_PATH.read_text()) if JOB_PREFIXES_PATH.exists() else {}
        except Exception:
            data = {}
        existing = (
            (endpoint and data.get(f"ep:{endpoint}"))
            or (session_name and data.get(f"sess:{session_name}"))
            or data.get(f"prefix:{clean_prefix}")
            or {}
        )
        submitted_epoch = (
            float(existing["submitted_epoch"])
            if isinstance(existing.get("submitted_epoch"), (int, float))
            else now
        )
        entry = {
            "bucket": bucket,
            "prefix": clean_prefix,
            "endpoint": endpoint,
            "session": session_name,
            "submitted_epoch": submitted_epoch,
            "hard_deadline_s": effective_deadline_s,
            "release_deadline_epoch": submitted_epoch + effective_deadline_s + CLAIM_RELEASE_GRACE_S,
        }
        if notebook_hash:
            entry["notebook_hash"] = notebook_hash
        if endpoint:
            data[f"ep:{endpoint}"] = entry
        if session_name:
            data[f"sess:{session_name}"] = entry
        data[f"prefix:{clean_prefix}"] = entry
        JOB_PREFIXES_PATH.write_text(json.dumps(data, indent=2) + "\n")
        fcntl.flock(fh, fcntl.LOCK_UN)


def _get_job_prefix(identifier: str | None) -> dict | None:
    if not identifier or not JOB_PREFIXES_PATH.exists():
        return None
    clean = identifier.strip("/")
    lock_file = JOB_PREFIXES_PATH.with_suffix(".lock")
    with lock_file.open("a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            data = json.loads(JOB_PREFIXES_PATH.read_text())
        except Exception:
            fcntl.flock(fh, fcntl.LOCK_UN)
            return None
        entry = data.get(f"ep:{identifier}") or data.get(f"sess:{identifier}") or data.get(f"prefix:{clean}")
        fcntl.flock(fh, fcntl.LOCK_UN)
        return entry


def _pop_job_prefix(identifier: str | None) -> dict | None:
    if not identifier or not JOB_PREFIXES_PATH.exists():
        return None
    clean = identifier.strip("/")
    lock_file = JOB_PREFIXES_PATH.with_suffix(".lock")
    with lock_file.open("a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            data = json.loads(JOB_PREFIXES_PATH.read_text())
        except Exception:
            fcntl.flock(fh, fcntl.LOCK_UN)
            return None
        entry = (
            data.pop(f"ep:{identifier}", None)
            or data.pop(f"sess:{identifier}", None)
            or data.pop(f"prefix:{clean}", None)
        )
        if entry:
            if entry.get("endpoint"):
                data.pop(f"ep:{entry.get('endpoint')}", None)
            if entry.get("session"):
                data.pop(f"sess:{entry.get('session')}", None)
            if entry.get("prefix"):
                data.pop(f"prefix:{str(entry.get('prefix')).strip('/')}", None)
            JOB_PREFIXES_PATH.write_text(json.dumps(data, indent=2) + "\n")
        fcntl.flock(fh, fcntl.LOCK_UN)
        return entry


def presign_job_urls(
    s3_client,
    bucket: str,
    prefix: str,
    ttl_s: float,
    stage_names=(),
    partial_names=(),
    input_key: str | None = None,
    output_key: str | None = None,
    pack_exts=(".tar", ".tar.gz"),
) -> dict:
    """Mint zero-credential capability GET/PUT URLs for a single Colab job."""
    expires_in = max(300, int(ttl_s))
    prefix = prefix.rstrip("/")
    input_key = input_key or f"{prefix}/input.tar.gz"
    output_key = output_key or f"{prefix}/evidence.tar.gz"

    progress_key = f"{prefix}/progress.json"
    completion_key = f"{prefix}/completion.json"
    runner_result_key = f"{prefix}/runner-result.json"
    startup_failure_key = f"{prefix}/startup-failure.json"

    pack_specs = []
    for stage in stage_names:
        for ext in pack_exts:
            name = f"{stage}{ext}"
            pack_specs.append((name, f"{prefix}/packs/{name}"))
    partial_specs = [(stage, f"{prefix}/partial/{stage}.pt") for stage in partial_names]

    if getattr(s3_client, "is_drive_client", False):
        progress_writes = max(20, int(expires_in // 120) + 20)
        partial_writes = max(10, int(expires_in // 180) + 10)
        get_keys = [
            input_key,
            progress_key,
            completion_key,
            output_key,
            runner_result_key,
            startup_failure_key,
            *(key for _, key in pack_specs),
            *(key for _, key in partial_specs),
        ]
        put_counts = {
            progress_key: progress_writes + 1,
            completion_key: 1,
            output_key: 1,
            runner_result_key: 1,
            startup_failure_key: 1,
            **{key: 1 for _, key in pack_specs},
            **{key: partial_writes for _, key in partial_specs},
        }
        bundle = s3_client.prepare_job_transport(
            bucket,
            prefix,
            get_keys=get_keys,
            put_counts=put_counts,
            expires_in_s=expires_in,
        )
        gets = bundle["get"]
        puts = bundle["put"]
        drive_puts = bundle["drive_put"]
        prog_puts = puts[progress_key]
        packs = {name: {"key": key, "put": puts[key][0], "get": gets[key]} for name, key in pack_specs}
        partials = {
            stage: {"key": key, "put": puts[key][0], "put_urls": puts[key], "get": gets[key]}
            for stage, key in partial_specs
        }
        return {
            "schema": "robot-learning-lab.colab-presigned.v1",
            "claim_mode": "drive_sha256",
            "bucket": bucket,
            "prefix": prefix,
            "expires_in_s": expires_in,
            "_drive_put": drive_puts,
            "input": {"key": input_key, "get": gets[input_key]},
            "progress": {
                "key": progress_key,
                "claim_put": prog_puts[0],
                "put": prog_puts[1],
                "put_urls": prog_puts[1:],
                "get": gets[progress_key],
            },
            "completion": {
                "key": completion_key,
                "claim_put": puts[completion_key][0],
                "put": puts[completion_key][0],
                "get": gets[completion_key],
            },
            "evidence": {"key": output_key, "put": puts[output_key][0], "get": gets[output_key]},
            "runner_result": {"key": runner_result_key, "put": drive_puts[runner_result_key][0], "get": gets[runner_result_key]},
            "startup_failure": {"key": startup_failure_key, "put": drive_puts[startup_failure_key][0], "get": gets[startup_failure_key]},
            "packs": packs,
            "partial": partials,
        }

    def _get(key: str) -> str:
        return s3_client.generate_presigned_url(
            "get_object", Params={"Bucket": bucket, "Key": key}, ExpiresIn=expires_in
        )

    def _put(key: str) -> str:
        return s3_client.generate_presigned_url(
            "put_object", Params={"Bucket": bucket, "Key": key}, ExpiresIn=expires_in
        )

    def _claim_put(key: str) -> str:
        url = s3_client.generate_presigned_url(
            "put_object", Params={"Bucket": bucket, "Key": key, "IfNoneMatch": "*"}, ExpiresIn=expires_in
        )
        if "if-none-match" not in urllib.parse.unquote(url).lower():
            sep = "&" if "?" in url else "?"
            url = f"{url}{sep}X-Amz-SignedHeaders=host%3Bif-none-match"
        return url

    packs = {name: {"key": key, "put": _put(key), "get": _get(key)} for name, key in pack_specs}
    partials = {stage: {"key": key, "put": _put(key), "get": _get(key)} for stage, key in partial_specs}

    return {
        "schema": "robot-learning-lab.colab-presigned.v1",
        "claim_mode": "s3_if_none_match",
        "bucket": bucket,
        "prefix": prefix,
        "expires_in_s": expires_in,
        "input": {"key": input_key, "get": _get(input_key)},
        "progress": {
            "key": progress_key,
            "claim_put": _claim_put(progress_key),
            "put": _put(progress_key),
            "get": _get(progress_key),
        },
        "completion": {
            "key": completion_key,
            "claim_put": _claim_put(completion_key),
            "put": _put(completion_key),
            "get": _get(completion_key),
        },
        "evidence": {"key": output_key, "put": _put(output_key), "get": _get(output_key)},
        "runner_result": {"key": runner_result_key, "put": _put(runner_result_key), "get": _get(runner_result_key)},
        "startup_failure": {"key": startup_failure_key, "put": _put(startup_failure_key), "get": _get(startup_failure_key)},
        "packs": packs,
        "partial": partials,
    }


def _load_oauth_client_config() -> dict:
    local = Path("~/.colab-cli-oauth-config.json").expanduser()
    if local.exists():
        return json.loads(local.read_text())
    bundled = resources.files("colab_cli").joinpath("oauth_config.json")
    if bundled.is_file():
        return json.loads(bundled.read_text())
    raise FileNotFoundError("Could not locate colab_cli OAuth2 client configuration")


def auth_url() -> dict:
    """Start remote OAuth2 PKCE flow and save code_verifier in .cache/."""
    from google_auth_oauthlib.flow import InstalledAppFlow
    from colab_cli.auth import PUBLIC_SCOPES, REMOTE_REDIRECT_URI

    cfg = _load_oauth_client_config()
    flow = InstalledAppFlow.from_client_config(cfg, PUBLIC_SCOPES)
    flow.redirect_uri = REMOTE_REDIRECT_URI
    url, _ = flow.authorization_url(prompt="consent", token_usage="remote")
    PKCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(PKCE_PATH, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump({"code_verifier": flow.code_verifier}, handle)
    os.chmod(PKCE_PATH, 0o600)
    return {"auth_url": url, "pkce_file": str(PKCE_PATH)}


def auth_exchange(code_file: Path) -> dict:
    """Exchange pasted authorization code using saved PKCE verifier and store token in Keychain."""
    from google.auth.transport.requests import Request
    from google_auth_oauthlib.flow import InstalledAppFlow
    from colab_cli.auth import PUBLIC_SCOPES, REMOTE_REDIRECT_URI, _save_token_to_keyring

    code = Path(code_file).read_text(encoding="utf-8").strip()
    if not code:
        raise ValueError("Authorization code file is empty")
    if not PKCE_PATH.exists():
        raise FileNotFoundError(f"Missing PKCE verifier at {PKCE_PATH}; run auth-url first.")
    try:
        pkce = json.loads(PKCE_PATH.read_text(encoding="utf-8"))
    finally:
        PKCE_PATH.unlink(missing_ok=True)

    cfg = _load_oauth_client_config()
    flow = InstalledAppFlow.from_client_config(cfg, PUBLIC_SCOPES)
    flow.redirect_uri = REMOTE_REDIRECT_URI
    flow.code_verifier = pkce["code_verifier"]
    flow.oauth2session.scope = None
    token = flow.fetch_token(code=code)
    flow.oauth2session.scope = token.get("scope")
    creds = flow.credentials
    _save_token_to_keyring(creds.to_json())
    if not creds.valid:
        creds.refresh(Request())
    with urllib.request.urlopen(
        f"https://oauth2.googleapis.com/tokeninfo?access_token={creds.token}", timeout=20
    ) as resp:
        info = json.loads(resp.read().decode("utf-8"))
    return {
        "status": "authenticated",
        "email": info.get("email"),
        "expires_in_min": round(int(info.get("expires_in", 0)) / 60, 1),
        "scopes": info.get("scope", "").split(),
    }


def _colab_state():
    from colab_cli.common import state

    return state


def colab_usage() -> dict:
    state = _colab_state()
    info = state.client.get_consumption_user_info()
    return {
        "compute_units_balance": round(float(info.paid_compute_units_balance), 2),
        "usage_rate_hourly": round(float(info.consumption_rate_hourly), 2),
        "active_assignments": int(info.assignments_count),
    }


def colab_sessions() -> list[dict]:
    state = _colab_state()
    local_sessions, assignments = state.sync_sessions()
    name_by_endpoint = {s.endpoint: s.name for s in local_sessions.values()}
    return [
        {
            "session": name_by_endpoint.get(a.endpoint, "?"),
            "endpoint": a.endpoint,
            "hardware": "CPU" if a.accelerator.value == "NONE" else a.accelerator.value,
            "variant": a.variant.name,
            "shape": a.machine_shape.name,
        }
        for a in assignments
    ]


def colab_status() -> dict:
    cfg = write_storage_config()
    usage = colab_usage()
    sessions = colab_sessions()
    return {"transport": cfg, "usage": usage, "sessions": sessions}


def _safe_colab_usage() -> dict | None:
    try:
        return colab_usage()
    except Exception:
        return None


def _revoke_transport_share(bucket: str | None, prefix: str | None) -> None:
    if not prefix:
        return
    sc, default_bucket, _ = transport_s3()
    if getattr(sc, "is_drive_client", False):
        sc.revoke_prefix_permissions(bucket or default_bucket, prefix)


def cancel_colab_job(
    endpoint_or_session: str | None = None,
    *,
    all_sessions: bool = False,
    output_prefix: str | None = None,
) -> dict:
    """Unassign a Colab runtime endpoint or session and confirm release before removing local state."""
    from colab_cli.runtime import ColabRuntime

    state = _colab_state()
    if all_sessions:
        sessions, assignments = state.sync_sessions()
        by_ep = {s.endpoint: (name, s) for name, s in sessions.items()}
        targeted: list[tuple[str | None, str]] = []
        errors: list[str] = []
        for a in assignments:
            if a.endpoint in by_ep:
                name, s = by_ep[a.endpoint]
                try:
                    ColabRuntime(s.url, s.token, kernel_id=s.kernel_id).stop(shutdown_kernel=True)
                except Exception:
                    pass
                targeted.append((name, a.endpoint))
            else:
                targeted.append((None, a.endpoint))
            try:
                state.client.unassign(a.endpoint)
            except Exception as exc:
                errors.append(_redact_local(f"{a.endpoint}: {type(exc).__name__}: {exc}"))
        remaining = {a.endpoint for a in state.client.list_assignments()}
        stopped = []
        still_present = []
        for name, ep in targeted:
            if ep in remaining:
                still_present.append(ep)
            else:
                rec = _get_job_prefix(ep) or (name and _get_job_prefix(name))
                if rec:
                    try:
                        _revoke_transport_share(rec.get("bucket"), rec.get("prefix"))
                    except Exception as exc:
                        sys.stderr.write(_redact_local(f"Warning: failed to revoke transport share during cancel: {exc}\n"))
                _pop_job_prefix(ep)
                if name:
                    _pop_job_prefix(name)
                    state.store.remove(name)
                stopped.append({"session": name or "?", "endpoint": ep})
        if still_present:
            raise RuntimeError(
                _redact_local(f"Failed to confirm Colab runtime unassignment for {still_present}; errors={errors}")
            ) from None
        return {"stopped": stopped}

    if not endpoint_or_session:
        raise ValueError("Specify endpoint/session name or all_sessions=True")

    local = state.store.get(endpoint_or_session)
    target_endpoint = local.endpoint if local is not None else endpoint_or_session
    local_tok = getattr(local, "token", None) if local is not None else None
    if local is not None:
        try:
            ColabRuntime(local.url, local.token, kernel_id=local.kernel_id).stop(shutdown_kernel=True)
        except Exception:
            pass
    assignments = state.client.list_assignments()
    is_assigned = any(a.endpoint == target_endpoint for a in assignments)
    unassign_err: Exception | None = None
    if is_assigned:
        try:
            state.client.unassign(target_endpoint)
        except Exception as exc:
            unassign_err = exc
    remaining = {a.endpoint for a in state.client.list_assignments()}
    if target_endpoint in remaining:
        raise RuntimeError(
            _redact_local(
                f"Colab runtime {target_endpoint} is still assigned after unassign"
                + (f" ({type(unassign_err).__name__}: {unassign_err})" if unassign_err else ""),
                secrets=[local_tok],
            )
        ) from None
    matched_names = [
        name
        for name, s in list(state.store.list().items())
        if s.endpoint == target_endpoint or name == endpoint_or_session
    ]
    rec = _get_job_prefix(target_endpoint) or _get_job_prefix(endpoint_or_session)
    for mname in matched_names:
        rec = rec or _get_job_prefix(mname)
    revoke_prefix = output_prefix or (rec.get("prefix") if rec else None)
    if revoke_prefix:
        try:
            _revoke_transport_share(rec.get("bucket") if rec else None, revoke_prefix)
        except Exception as exc:
            sys.stderr.write(
                _redact_local(
                    f"Warning: failed to revoke transport share during cancel: {exc}\n",
                    secrets=[local_tok],
                )
            )
    _pop_job_prefix(target_endpoint)
    _pop_job_prefix(endpoint_or_session)
    for name in matched_names:
        _pop_job_prefix(name)
        state.store.remove(name)
    if not is_assigned:
        return {"stopped": [], "already_absent": True}
    return {"stopped": [{"session": local.name if local else "?", "endpoint": target_endpoint}]}


def _build_launch_cell(
    payload: dict,
    *,
    expected_input_sha256: str | None = None,
    has_staged_input: bool = False,
) -> str:
    runner_b64 = base64.b64encode(_RUNNER_SCRIPT.encode("utf-8")).decode("ascii")
    payload_b64 = base64.b64encode(json.dumps(payload, allow_nan=False).encode("utf-8")).decode("ascii")
    return textwrap.dedent(f'''\
        import base64, hashlib, json, os, subprocess, sys, time, urllib.error, urllib.parse, urllib.request
        from pathlib import Path

        _stdlib_urlopen = urllib.request.urlopen
        job_dir = Path("/content/colab_job")
        job_dir.mkdir(parents=True, exist_ok=True)
        run_id = f"{{int(time.time() * 1000)}}_{{os.getpid()}}_{{os.urandom(4).hex()}}"
        payload_bytes = base64.b64decode({payload_b64!r})
        payload_path = job_dir / f"payload-{{run_id}}.json"
        sup_state_path = job_dir / f"supervisor-state-{{run_id}}.json"
        (job_dir / "runner.py").write_bytes(base64.b64decode({runner_b64!r}))
        payload_path.write_bytes(payload_bytes)
        os.chmod(payload_path, 0o600)
        if not (job_dir / "claim-owner.json").is_file():
            (job_dir / "payload.json").write_bytes(payload_bytes)
            os.chmod(job_dir / "payload.json", 0o600)

        parts = sorted(job_dir.glob("input_part_*"))
        if parts or {has_staged_input!r}:
            if not parts:
                raise FileNotFoundError("Expected staged input_part_* chunks on runtime")
            h = hashlib.sha256()
            staged = job_dir / "staged_input.bin"
            with staged.open("wb") as out:
                for part in parts:
                    chunk = part.read_bytes()
                    h.update(chunk)
                    out.write(chunk)
                    part.unlink(missing_ok=True)
            os.chmod(staged, 0o600)
            expected_sha = {expected_input_sha256!r}
            if expected_sha and h.hexdigest() != expected_sha:
                raise ValueError(f"Staged input sha256 mismatch: {{h.hexdigest()}} != {{expected_sha}}")

        env = dict(os.environ)
        env["COLAB_PAYLOAD_FILE"] = str(payload_path)
        env["COLAB_SUPERVISOR_STATE_FILE"] = str(sup_state_path)
        log_stream = (job_dir / "runner.log").open("ab")
        proc = subprocess.Popen(
            [sys.executable, "-u", str(job_dir / "runner.py")],
            cwd="/content",
            stdout=log_stream,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
            close_fds=True,
        )
        print(f"COLAB_JOB_STARTED pid={{proc.pid}}", flush=True)
        while proc.poll() is None:
            time.sleep(10)

        def _can_unassign_pre_claim():
            if (job_dir / "claim-owner.json").is_file():
                return False
            shared_path = job_dir / "supervisor-state.json"
            if shared_path.is_file():
                try:
                    shared = json.loads(shared_path.read_text(encoding="utf-8"))
                    if isinstance(shared, dict) and shared.get("status") in (
                        "CLAIM_ACQUIRED",
                        "OWNER_COMPLETED",
                        "DUPLICATE_SUPPRESSED",
                    ):
                        return False
                except Exception:
                    return False
            try:
                p_obj = json.loads(payload_bytes.decode("utf-8"))
            except Exception:
                return True
            data_obj = (p_obj.get("kwargs") or {{}}).get("data") if isinstance(p_obj.get("kwargs"), dict) else None
            presigned = data_obj.get("presigned") if isinstance(data_obj, dict) else None
            if not isinstance(presigned, dict):
                return True
            is_patched = (
                urllib.request.urlopen is not _stdlib_urlopen
                or getattr(urllib.request.urlopen, "__module__", "") != "urllib.request"
            )
            progress = presigned.get("progress") or {{}}
            drive_put = presigned.get("_drive_put")
            if isinstance(drive_put, dict):
                pkey = progress.get("key")
                uris = drive_put.get(pkey) if pkey else None
                if isinstance(uris, list) and uris and isinstance(uris[0], str):
                    host = (urllib.parse.urlparse(uris[0]).hostname or "").lower()
                    if not host.endswith(".invalid") or is_patched:
                        probe = urllib.request.Request(
                            uris[0],
                            data=b"",
                            method="PUT",
                            headers={{"Content-Length": "0", "Content-Range": "bytes */*"}},
                        )
                        try:
                            with urllib.request.urlopen(probe, timeout=20) as presp:
                                if presp.status in (200, 201):
                                    return False
                        except urllib.error.HTTPError as exc:
                            if exc.code == 308:
                                return True
                            return False
                        except Exception:
                            return False
                return True
            prog_get = progress.get("get")
            if isinstance(prog_get, str) and prog_get.startswith(("http://", "https://")) and "__COLAB_PROXY_" not in prog_get:
                host = (urllib.parse.urlparse(prog_get).hostname or "").lower()
                if not host.endswith(".invalid") or is_patched:
                    try:
                        with urllib.request.urlopen(urllib.request.Request(prog_get, method="GET"), timeout=20):
                            return False
                    except urllib.error.HTTPError as exc:
                        if exc.code == 404:
                            return True
                        return False
                    except Exception:
                        return False
            return True

        active_sup_path = sup_state_path if sup_state_path.is_file() else (job_dir / "supervisor-state.json")
        if active_sup_path.is_file():
            try:
                sup_state = json.loads(active_sup_path.read_text(encoding="utf-8"))
            except Exception:
                sup_state = {{}}
            sup_status = sup_state.get("status") if isinstance(sup_state, dict) else None
            should_unassign = sup_status == "OWNER_COMPLETED" or (
                sup_status == "PRE_CLAIM_FAILED" and _can_unassign_pre_claim()
            )
            if should_unassign:
                addr = os.environ.get("TBE_RUNTIME_ADDR")
                if addr:
                    for _attempt in range(3):
                        try:
                            req = urllib.request.Request(f"http://{{addr}}/unassign", data=b"", method="POST")
                            with urllib.request.urlopen(req, timeout=15):
                                break
                        except Exception:
                            time.sleep(2)
    ''')


def _execute_as_colab_cell(ws, code: str, *, cell_id: str) -> str:
    """Send an execute_request tagged as a Colab notebook cell and return its msg_id.

    Colab keeps a GPU runtime assigned with no client attached only while it counts a running
    execution, and its kernel proxy counts an execution only when the request carries
    metadata.colab.cell_id (as the browser sends). An untagged cell is invisible to it, so a
    detached busy cell was reclaimed about 20 minutes after the client disconnected
    (2026-12-19 probes; docs/operations/colab-infrastructure.md).
    """
    content = {
        "code": code,
        "silent": False,
        "store_history": True,
        "user_expressions": {},
        "allow_stdin": False,
        "stop_on_error": True,
    }
    msg = ws.session.msg("execute_request", content, metadata={"colab": {"cell_id": cell_id}})
    ws.shell_channel.send(msg)
    return msg["header"]["msg_id"]


def _bind_input_key(data: dict | None, job_prefix: str | None) -> str | None:
    if not isinstance(data, dict):
        return None
    raw_key = data.get("input_key")
    presigned = data.get("presigned")
    clean_prefix = job_prefix.strip("/") if isinstance(job_prefix, str) and job_prefix.strip("/") else None
    if isinstance(presigned, dict):
        presigned_prefix = presigned.get("prefix")
        if clean_prefix and isinstance(presigned_prefix, str) and presigned_prefix.strip("/") != clean_prefix:
            raise ValueError(f"Mismatched job prefix: {presigned_prefix!r} != {job_prefix!r}")
        effective_prefix = (presigned_prefix or clean_prefix or "").strip("/")
        presigned_input = (presigned.get("input") or {}).get("key")
        if raw_key is not None and presigned_input is None:
            raise ValueError("data.input_key set without presigned.input.key")
        if raw_key is not None and raw_key != presigned_input:
            raise ValueError(f"Mismatched data.input_key {raw_key!r} != presigned.input.key {presigned_input!r}")
        bound_key = presigned_input
    else:
        effective_prefix = (clean_prefix or "").strip("/")
        bound_key = raw_key
    if bound_key is not None:
        if not isinstance(bound_key, str) or any(part in ("", ".", "..") for part in bound_key.split("/")):
            raise ValueError(f"Unsafe input_key: {bound_key!r}")
        if effective_prefix and not bound_key.startswith(effective_prefix + "/"):
            raise ValueError(f"input_key {bound_key!r} escapes job prefix {effective_prefix!r}")
    return bound_key


def submit_colab_job(
    payload: dict,
    policy: dict,
    *,
    gpu: str | None = None,
    high_mem: bool = False,
    session_name: str | None = None,
    output_prefix: str | None = None,
    output_key: str | None = None,
) -> dict:
    """Allocate a Colab GPU VM, start runner.py detached inside a busy cell, and return handle."""
    data = (payload.get("kwargs") or {}).get("data") if isinstance(payload.get("kwargs"), dict) else None
    job_prefix = (
        output_prefix
        or (data.get("presigned", {}).get("prefix") if isinstance(data, dict) and isinstance(data.get("presigned"), dict) else None)
        or (data.get("output_prefix") if isinstance(data, dict) else None)
    )
    job_bucket = (
        data.get("presigned", {}).get("bucket") if isinstance(data, dict) and isinstance(data.get("presigned"), dict) else None
    )
    expected_input_sha256 = data.get("bundle_sha256") if isinstance(data, dict) else None

    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOCK_PATH.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        endpoint = None
        runtime = None
        unassigned_ok = False
        assign_attempted = False
        notebook_hash = uuid.uuid4()
        variant = accelerator = shape = state = None
        s3_client = None
        local_secrets = _collect_local_secrets(payload)
        pending_exc: BaseException | None = None
        try:
            from colab_cli.client import PostAssignmentResponse
            from colab_cli.commands import session as colab_session_mod
            from colab_cli.commands.session import assign_runtime, resolve_runtime_options
            from colab_cli.contents import ContentsClient
            from colab_cli.runtime import ColabRuntime
            from colab_cli.state import SessionState
            from infra.storage import spend_guard

            input_key = _bind_input_key(data, job_prefix)
            timeout_ms = (policy or {}).get("executionTimeout")
            if not timeout_ms:
                raise ValueError("a GPU job needs a provider execution timeout")
            hard_deadline_s = float(timeout_ms) / 1000.0
            spend_guard.consume(timeout_ms)

            gpu_choice = (gpu or os.environ.get("COLAB_GPU") or "L4").upper()
            if gpu_choice not in GPU_CHOICES:
                raise ValueError(f"Unsupported Colab GPU {gpu_choice!r}; expected one of {GPU_CHOICES}")

            s3_client, default_bk, _ = transport_s3()
            if not job_bucket:
                job_bucket = default_bk

            dispatch_payload = dict(payload)
            dispatch_payload["hard_deadline_s"] = int(hard_deadline_s)
            if isinstance(data, dict) and isinstance(data.get("presigned"), dict):
                rr = data["presigned"].get("runner_result") or {}
                if rr.get("put"):
                    dispatch_payload["runner_result_put_url"] = rr["put"]
                sf = data["presigned"].get("startup_failure") or {}
                if sf.get("put"):
                    dispatch_payload["startup_failure_put_url"] = sf["put"]
            else:
                eff_prefix = output_prefix or job_prefix
                if eff_prefix:
                    ttl_s = max(3600, int((policy or {}).get("ttl", timeout_ms) / 1000))
                    dispatch_payload["runner_result_put_url"] = s3_client.generate_presigned_url(
                        "put_object",
                        Params={"Bucket": job_bucket, "Key": eff_prefix.rstrip("/") + "/runner-result.json"},
                        ExpiresIn=ttl_s,
                    )
                    dispatch_payload["startup_failure_put_url"] = s3_client.generate_presigned_url(
                        "put_object",
                        Params={"Bucket": job_bucket, "Key": eff_prefix.rstrip("/") + "/startup-failure.json"},
                        ExpiresIn=ttl_s,
                    )
                    local_secrets.extend(
                        [dispatch_payload["runner_result_put_url"], dispatch_payload["startup_failure_put_url"]]
                    )

            state = _colab_state()
            usage = colab_usage()
            variant, accelerator, shape = resolve_runtime_options(gpu=gpu_choice, high_mem=high_mem)
            name = session_name or f"lab-{uuid.uuid4().hex[:8]}"

            if job_prefix:
                _record_job_prefix(
                    None,
                    name,
                    job_bucket,
                    job_prefix,
                    hard_deadline_s=hard_deadline_s,
                    notebook_hash=str(notebook_hash),
                )

            orig_uuid4 = colab_session_mod.uuid.uuid4
            colab_session_mod.uuid.uuid4 = lambda: notebook_hash
            # one request per submission: rapid repeats of refused requests have got paid accounts blocked (googlecolab/colabtools#6523)
            os.environ.setdefault("COLAB_CLI_ASSIGN_RETRIES", "0")
            try:
                assign_attempted = True
                res = assign_runtime(state.client, variant=variant, accelerator=accelerator, shape=shape)
            finally:
                colab_session_mod.uuid.uuid4 = orig_uuid4
            endpoint = res.endpoint
            if isinstance(res, PostAssignmentResponse):
                token = res.runtime_proxy_info.token
                url = res.runtime_proxy_info.url
                expires_at = res.runtime_proxy_info.expires_at()
            else:
                info = getattr(res, "runtime_proxy_info", None)
                token = info.token if info else getattr(res, "runtime_proxy_token", "")
                url = info.url if info else ""
                expires_at = info.expires_at() if info else None
            if isinstance(token, str) and token:
                local_secrets.append(token)

            s = SessionState(
                name=name,
                token=token,
                url=url,
                endpoint=endpoint,
                token_expires_at=expires_at,
                variant=variant.value,
                accelerator=accelerator.value,
                machine_shape=shape.name,
            )
            state.store.add(s)
            if job_prefix:
                _record_job_prefix(
                    s.endpoint,
                    s.name,
                    job_bucket,
                    job_prefix,
                    hard_deadline_s=hard_deadline_s,
                    notebook_hash=str(notebook_hash),
                )
            state.history.log_event(
                name,
                "session_created",
                {
                    "endpoint": endpoint,
                    "variant": variant.value,
                    "accelerator": accelerator.value,
                    "machine_shape": s.machine_shape,
                },
            )

            has_staged_input = False
            if getattr(s3_client, "is_drive_client", False) and input_key:
                stage_needed = bool(expected_input_sha256) or _s3_exists(s3_client, job_bucket, input_key)
                if stage_needed:
                    cc = ContentsClient(s)
                    try:
                        cc.list_dir("content/colab_job")
                    except FileNotFoundError:
                        cc._request(
                            "PUT",
                            "content/colab_job",
                            json_data={"name": "colab_job", "path": "content/colab_job", "type": "directory"},
                        )
                    resp = s3_client.get_object(Bucket=job_bucket, Key=input_key)
                    part_idx = 0
                    try:
                        body_stream = resp["Body"]
                        while True:
                            chunk = body_stream.read(6 * 1024 * 1024)
                            if not chunk:
                                break
                            part_path = f"content/colab_job/input_part_{part_idx:04d}"
                            cc._request(
                                "PUT",
                                part_path,
                                json_data={
                                    "name": f"input_part_{part_idx:04d}",
                                    "path": part_path,
                                    "type": "file",
                                    "format": "base64",
                                    "content": base64.b64encode(chunk).decode("ascii"),
                                },
                            )
                            part_idx += 1
                    finally:
                        resp["Body"].close()
                    if part_idx == 0:
                        part_path = "content/colab_job/input_part_0000"
                        cc._request(
                            "PUT",
                            part_path,
                            json_data={
                                "name": "input_part_0000",
                                "path": part_path,
                                "type": "file",
                                "format": "base64",
                                "content": "",
                            },
                        )
                    has_staged_input = True

            def on_started(kid: str) -> None:
                s.kernel_id = kid
                state.store.add(s)

            def on_sess_started(sid: str) -> None:
                s.session_id = sid
                state.store.add(s)

            runtime = ColabRuntime(
                s.url,
                s.token,
                kernel_id=s.kernel_id,
                session_id=s.session_id,
                on_kernel_started=on_started,
                on_session_started=on_sess_started,
            )

            ws = runtime.kernel_client._manager.client
            launch_src = _build_launch_cell(
                dispatch_payload,
                expected_input_sha256=expected_input_sha256,
                has_staged_input=has_staged_input,
            )
            msg_id = _execute_as_colab_cell(ws, launch_src, cell_id=f"colab-job-{notebook_hash.hex[:12]}")
            deadline = time.monotonic() + 60.0
            buf = ""
            started_ok = False
            while time.monotonic() < deadline:
                try:
                    msg = ws.get_iopub_msg(timeout=1.0)
                except Exception as exc:
                    if type(exc).__name__ == "Empty":
                        continue
                    raise
                msg_type = msg.get("header", {}).get("msg_type")
                content = msg.get("content", {})
                if msg_type == "status" and content.get("execution_state") in ("dead", "restarting"):
                    raise RuntimeError(f"Colab kernel {content.get('execution_state')} during dispatch")
                if msg.get("parent_header", {}).get("msg_id") != msg_id:
                    continue
                if msg_type == "stream":
                    buf += content.get("text", "")
                    if "COLAB_JOB_STARTED" in buf:
                        started_ok = True
                        break
                elif msg_type == "error":
                    tb = _redact_local("".join(content.get("traceback") or []))
                    raise RuntimeError(
                        f"Colab launch cell failed: {content.get('ename')}: {_redact_local(str(content.get('evalue') or ''))}\n{tb[-2000:]}"
                    )
                elif msg_type == "status" and content.get("execution_state") == "idle":
                    raise RuntimeError(f"Colab launch cell exited before COLAB_JOB_STARTED: {_redact_local(buf[-500:])}")
            if not started_ok:
                raise TimeoutError(f"Timed out waiting for COLAB_JOB_STARTED (output: {_redact_local(buf[-500:])})")
            runtime.stop(shutdown_kernel=False)
        except BaseException as exc:
            if runtime is not None:
                try:
                    runtime.stop(shutdown_kernel=False)
                except Exception:
                    pass
            if endpoint is None and not assign_attempted:
                unassigned_ok = True
            elif endpoint is None:
                unassigned_ok = False
                get_assign_fn = getattr(state.client, "_get_assignment", None) if state is not None else None
                if callable(get_assign_fn):
                    try:
                        probed = get_assign_fn(notebook_hash, variant, accelerator, shape)
                    except Exception as probe_exc:
                        sys.stderr.write(
                            _redact_local(
                                f"Failed to reconcile Colab notebook_hash {notebook_hash}: {probe_exc}\n",
                                secrets=local_secrets,
                            )
                        )
                        probed = None
                    probed_ep = getattr(probed, "endpoint", None) if probed is not None else None
                    if probed_ep:
                        endpoint = probed_ep
                        try:
                            cancel_colab_job(endpoint, output_prefix=job_prefix)
                            unassigned_ok = True
                        except Exception as cancel_exc:
                            unassigned_ok = False
                            sys.stderr.write(
                                _redact_local(
                                    f"Failed to unassign owned Colab endpoint {endpoint}: {cancel_exc}\n",
                                    secrets=local_secrets,
                                )
                            )
                if not unassigned_ok:
                    sys.stderr.write(
                        f"Ambiguous Colab allocation outcome for notebook_hash={notebook_hash}; preserving transport.\n"
                    )
            else:
                try:
                    cancel_colab_job(endpoint, output_prefix=job_prefix)
                    unassigned_ok = True
                except Exception as cancel_exc:
                    sys.stderr.write(
                        _redact_local(
                            f"Failed to unassign {endpoint} after dispatch error: {cancel_exc}\n",
                            secrets=local_secrets,
                        )
                    )
            if unassigned_ok and job_prefix:
                try:
                    sc = s3_client or transport_s3()[0]
                    bk = job_bucket or transport_s3()[1]
                    if getattr(sc, "is_drive_client", False):
                        sc.delete_prefix_folder(bk, job_prefix)
                    _pop_job_prefix(job_prefix)
                    if endpoint:
                        _pop_job_prefix(endpoint)
                except Exception as clean_exc:
                    sys.stderr.write(
                        _redact_local(
                            f"Failed to clean up transport prefix {job_prefix} after submit failure: {clean_exc}\n",
                            secrets=local_secrets,
                        )
                    )
            pending_exc = _sanitize_exception(exc, secrets=local_secrets)
        if pending_exc is not None:
            raise pending_exc

    return {
        "id": s.endpoint,
        "session": s.name,
        "accelerator": accelerator.value,
        "shape": s.machine_shape,
        "ccu_balance_before": usage["compute_units_balance"],
        "ccu_rate_hourly": usage["usage_rate_hourly"],
        "submitted_utc": datetime.now(timezone.utc).isoformat(),
    }


def _s3_read_json(s3_client, bucket: str, key: str) -> dict | None:
    try:
        resp = s3_client.get_object(Bucket=bucket, Key=key)
    except Exception as exc:
        code = str(getattr(exc, "response", {}).get("Error", {}).get("Code") or "")
        status = getattr(exc, "response", {}).get("ResponseMetadata", {}).get("HTTPStatusCode")
        if code in {"404", "NoSuchKey", "NotFound"} or status == 404:
            return None
        raise
    try:
        return json.loads(resp["Body"].read(4_000_000))
    except (ValueError, UnicodeDecodeError):
        return None
    finally:
        resp["Body"].close()


def _s3_exists(s3_client, bucket: str, key: str) -> bool:
    try:
        s3_client.head_object(Bucket=bucket, Key=key)
        return True
    except Exception as exc:
        code = str(getattr(exc, "response", {}).get("Error", {}).get("Code") or "")
        status = getattr(exc, "response", {}).get("ResponseMetadata", {}).get("HTTPStatusCode")
        if code in {"404", "NoSuchKey", "NotFound"} or status == 404:
            return False
        raise


def _inspect_supervisor_state(state, endpoint: str) -> dict | None:
    local = next((s for s in state.store.list().values() if s.endpoint == endpoint), None)
    if local is None or not getattr(local, "url", None) or not getattr(local, "token", None):
        return None
    try:
        from colab_cli.contents import ContentsClient

        cc = ContentsClient(local)
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td) / "supervisor-state.json"
            cc.download("content/colab_job/supervisor-state.json", str(tmp_path))
            raw = json.loads(tmp_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if isinstance(raw, dict) and raw.get("schema") == "robot-learning-lab.colab-supervisor-state.v1":
        return raw
    return None


def _release_deadline_from_rec(rec: dict | None) -> float | None:
    if not isinstance(rec, dict):
        return None
    if isinstance(rec.get("release_deadline_epoch"), (int, float)):
        return float(rec["release_deadline_epoch"])
    if isinstance(rec.get("submitted_epoch"), (int, float)):
        return (
            float(rec["submitted_epoch"])
            + float(rec.get("hard_deadline_s") or DEFAULT_HARD_DEADLINE_S)
            + CLAIM_RELEASE_GRACE_S
        )
    return None


def _parse_terminal_artifacts(
    raw_rr: dict | None,
    raw_comp: dict | None,
    raw_sf: dict | None,
    terminal_statuses: tuple[str, ...],
) -> tuple[dict | None, dict | None, dict | None]:
    runner_result = (
        raw_rr
        if isinstance(raw_rr, dict)
        and raw_rr.get("schema") == "robot-learning-lab.colab-runner-result.v1"
        and raw_rr.get("status") in terminal_statuses
        else None
    )
    completion = (
        raw_comp
        if isinstance(raw_comp, dict)
        and raw_comp.get("schema") in ("cove50.wbc.completion.v1", "robot-learning-lab.worker-completion.v1")
        else None
    )
    startup_failure = (
        raw_sf
        if isinstance(raw_sf, dict)
        and raw_sf.get("schema") == "robot-learning-lab.colab-startup-failure.v1"
        and raw_sf.get("status") == "PRE_CLAIM_FAILED"
        else None
    )
    return runner_result, completion, startup_failure


def check_colab_job(endpoint: str, output_prefix: str | None = None, output_key: str | None = None) -> dict:
    """Inspect storage completion/runner-result + Colab active assignments; auto-unassign on terminal or deadline."""
    state = _colab_state()
    prefix = output_prefix.rstrip("/") if output_prefix else None
    rec = _get_job_prefix(endpoint) or (prefix and _get_job_prefix(prefix))
    release_deadline_epoch = _release_deadline_from_rec(rec)
    terminal_statuses = ("COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT")

    assignments = state.client.list_assignments()
    still_assigned = any(a.endpoint == endpoint for a in assignments)

    if still_assigned and release_deadline_epoch is not None and time.time() > release_deadline_epoch:
        try:
            cancel_colab_job(endpoint, output_prefix=prefix)
            still_assigned = False
        except Exception as exc:
            err_msg = _redact_local(f"Failed to release Colab runtime {endpoint}: {type(exc).__name__}: {exc}")
            return {
                "id": endpoint,
                "status": "IN_PROGRESS",
                "terminal_pending_release": "TIMED_OUT",
                "error": err_msg,
                "cancel_error": err_msg,
                "still_assigned": True,
                "usage": _safe_colab_usage(),
            }
        usage = _safe_colab_usage()
        try:
            s3_client, bucket, _ = transport_s3()
            if getattr(s3_client, "is_drive_client", False):
                s3_client.revoke_expired_transport_permissions(bucket)
            raw_rr = _s3_read_json(s3_client, bucket, f"{prefix}/runner-result.json") if prefix else None
            raw_comp = _s3_read_json(s3_client, bucket, f"{prefix}/completion.json") if prefix else None
            runner_result, completion, _ = _parse_terminal_artifacts(raw_rr, raw_comp, None, terminal_statuses)
            if runner_result:
                status = runner_result.get("status")
                if status == "COMPLETED" and completion:
                    comp_status = completion.get("status", completion.get("worker_status"))
                    if comp_status not in (None, "completed"):
                        status = "FAILED"
                return {
                    "id": endpoint,
                    "status": status,
                    "output": runner_result.get("output"),
                    "error": runner_result.get("error") or (completion or {}).get("report", {}).get("error"),
                    "still_assigned": False,
                    "usage": usage,
                }
            if completion:
                c_status = completion.get("status", completion.get("worker_status"))
                status = "COMPLETED" if c_status == "completed" else "FAILED"
                return {
                    "id": endpoint,
                    "status": status,
                    "output": {"json_result": {"status": c_status, "packs": len(completion.get("packs", [])), "completion": completion}},
                    "error": completion.get("report", {}).get("error"),
                    "still_assigned": False,
                    "usage": usage,
                }
        except Exception as storage_err:
            return {
                "id": endpoint,
                "status": "FAILED",
                "error": "Colab runtime exceeded independent release deadline.",
                "still_assigned": False,
                "storage_metadata_pending": True,
                "storage_error": _redact_local(f"{type(storage_err).__name__}: {storage_err}"),
                "usage": usage,
            }
        return {
            "id": endpoint,
            "status": "FAILED",
            "error": "Colab runtime exceeded independent release deadline.",
            "still_assigned": False,
            "usage": usage,
        }

    s3_client = bucket = None
    runner_result = completion = startup_failure = None
    progress_claimed = False
    evidence_ready = False
    storage_exc: Exception | None = None
    try:
        s3_client, bucket, _ = transport_s3()
        if getattr(s3_client, "is_drive_client", False):
            s3_client.revoke_expired_transport_permissions(bucket)
        raw_rr = _s3_read_json(s3_client, bucket, f"{prefix}/runner-result.json") if prefix else None
        raw_comp = _s3_read_json(s3_client, bucket, f"{prefix}/completion.json") if prefix else None
        raw_sf = _s3_read_json(s3_client, bucket, f"{prefix}/startup-failure.json") if prefix else None
        runner_result, completion, startup_failure = _parse_terminal_artifacts(
            raw_rr, raw_comp, raw_sf, terminal_statuses
        )
        progress_claimed = _s3_exists(s3_client, bucket, f"{prefix}/progress.json") if prefix else False
        evidence_ready = _s3_exists(s3_client, bucket, output_key) if output_key else False
    except Exception as exc:
        storage_exc = exc

    usage = _safe_colab_usage()

    if runner_result:
        if still_assigned:
            try:
                cancel_colab_job(endpoint, output_prefix=prefix)
                still_assigned = False
            except Exception as exc:
                err_msg = _redact_local(f"Failed to release Colab runtime {endpoint}: {type(exc).__name__}: {exc}")
                return {
                    "id": endpoint,
                    "status": "IN_PROGRESS",
                    "terminal_pending_release": runner_result.get("status"),
                    "output": runner_result.get("output"),
                    "error": err_msg,
                    "cancel_error": err_msg,
                    "still_assigned": True,
                    "usage": usage,
                }
        elif getattr(s3_client, "is_drive_client", False) and prefix:
            s3_client.revoke_prefix_permissions(bucket, prefix)
            _pop_job_prefix(endpoint)
        status = runner_result.get("status")
        if status == "COMPLETED" and completion:
            comp_status = completion.get("status", completion.get("worker_status"))
            if comp_status not in (None, "completed"):
                status = "FAILED"
        return {
            "id": endpoint,
            "status": status,
            "output": runner_result.get("output"),
            "error": runner_result.get("error") or (completion or {}).get("report", {}).get("error"),
            "still_assigned": False,
            "usage": usage,
        }

    if completion:
        c_status = completion.get("status", completion.get("worker_status"))
        status = "COMPLETED" if c_status == "completed" else "FAILED"
        if still_assigned:
            try:
                cancel_colab_job(endpoint, output_prefix=prefix)
                still_assigned = False
            except Exception as exc:
                err_msg = _redact_local(f"Failed to release Colab runtime {endpoint}: {type(exc).__name__}: {exc}")
                return {
                    "id": endpoint,
                    "status": "IN_PROGRESS",
                    "terminal_pending_release": status,
                    "output": {"json_result": {"status": c_status, "packs": len(completion.get("packs", [])), "completion": completion}},
                    "error": err_msg,
                    "cancel_error": err_msg,
                    "still_assigned": True,
                    "usage": usage,
                }
        elif getattr(s3_client, "is_drive_client", False) and prefix:
            s3_client.revoke_prefix_permissions(bucket, prefix)
            _pop_job_prefix(endpoint)
        return {
            "id": endpoint,
            "status": status,
            "output": {"json_result": {"status": c_status, "packs": len(completion.get("packs", [])), "completion": completion}},
            "error": completion.get("report", {}).get("error"),
            "still_assigned": False,
            "usage": usage,
        }

    if still_assigned:
        sup_state = _inspect_supervisor_state(state, endpoint)
        rec = rec or _get_job_prefix(endpoint) or (prefix and _get_job_prefix(prefix))
        release_deadline_epoch = _release_deadline_from_rec(rec)
        if sup_state and sup_state.get("status") == "OWNER_COMPLETED":
            sup_outcome = sup_state.get("outcome")
            valid_outcome = (
                isinstance(sup_outcome, dict)
                and sup_outcome.get("schema") == "robot-learning-lab.colab-runner-result.v1"
                and sup_outcome.get("status") in terminal_statuses
            )
            term_status = sup_outcome.get("status") if valid_outcome else "FAILED"
            try:
                cancel_colab_job(endpoint, output_prefix=prefix)
            except Exception as exc:
                err_msg = _redact_local(f"Failed to release Colab runtime {endpoint}: {type(exc).__name__}: {exc}")
                return {
                    "id": endpoint,
                    "status": "IN_PROGRESS",
                    "terminal_pending_release": term_status,
                    "output": sup_outcome.get("output") if valid_outcome else None,
                    "error": err_msg,
                    "cancel_error": err_msg,
                    "still_assigned": True,
                    "usage": usage,
                }
            if valid_outcome:
                err_val = sup_outcome.get("error")
                return {
                    "id": endpoint,
                    "status": sup_outcome["status"],
                    "output": sup_outcome.get("output"),
                    "error": _redact_local(str(err_val)) if err_val else None,
                    "still_assigned": False,
                    "usage": usage,
                }
            return {
                "id": endpoint,
                "status": "FAILED",
                "error": "Colab claim-owner runner finished without publishing runner-result.json.",
                "still_assigned": False,
                "usage": usage,
            }

        if release_deadline_epoch is not None and time.time() > release_deadline_epoch:
            try:
                cancel_colab_job(endpoint, output_prefix=prefix)
            except Exception as exc:
                err_msg = _redact_local(f"Failed to release Colab runtime {endpoint}: {type(exc).__name__}: {exc}")
                return {
                    "id": endpoint,
                    "status": "IN_PROGRESS",
                    "terminal_pending_release": "TIMED_OUT",
                    "error": err_msg,
                    "cancel_error": err_msg,
                    "still_assigned": True,
                    "usage": usage,
                }
            return {
                "id": endpoint,
                "status": "FAILED",
                "error": "Colab runtime exceeded independent release deadline.",
                "still_assigned": False,
                "usage": usage,
            }

        if storage_exc is not None:
            if sup_state and sup_state.get("status") == "PRE_CLAIM_FAILED":
                failure_error = sup_state.get("error") or "Worker failed before claiming job lock."
                try:
                    cancel_colab_job(endpoint, output_prefix=prefix)
                except Exception as exc:
                    err_msg = _redact_local(f"Failed to release Colab runtime {endpoint}: {type(exc).__name__}: {exc}")
                    return {
                        "id": endpoint,
                        "status": "IN_PROGRESS",
                        "terminal_pending_release": "FAILED",
                        "error": err_msg,
                        "cancel_error": err_msg,
                        "still_assigned": True,
                        "usage": usage,
                    }
                return {
                    "id": endpoint,
                    "status": "FAILED",
                    "error": _redact_local(str(failure_error)),
                    "still_assigned": False,
                    "usage": usage,
                }
            raise storage_exc

        if not progress_claimed:
            failure_error = None
            if startup_failure:
                failure_error = startup_failure.get("error") or "Worker failed before claiming job lock."
            elif sup_state and sup_state.get("status") == "DUPLICATE_SUPPRESSED":
                failure_error = None
            elif sup_state and sup_state.get("status") == "PRE_CLAIM_FAILED":
                failure_error = sup_state.get("error") or "Worker failed before claiming job lock."
            elif not (sup_state and sup_state.get("status") == "CLAIM_ACQUIRED"):
                submitted_epoch = rec.get("submitted_epoch") if rec else None
                if (
                    isinstance(submitted_epoch, (int, float))
                    and (time.time() - float(submitted_epoch)) > STARTUP_CLAIM_TIMEOUT_S
                ):
                    failure_error = (
                        f"Colab worker failed to claim {prefix + '/progress.json' if prefix else 'job lock'} "
                        f"within {int(STARTUP_CLAIM_TIMEOUT_S)}s."
                    )
            if failure_error:
                try:
                    cancel_colab_job(endpoint, output_prefix=prefix)
                except Exception as exc:
                    err_msg = _redact_local(f"Failed to release Colab runtime {endpoint}: {type(exc).__name__}: {exc}")
                    return {
                        "id": endpoint,
                        "status": "IN_PROGRESS",
                        "terminal_pending_release": "FAILED",
                        "error": err_msg,
                        "cancel_error": err_msg,
                        "still_assigned": True,
                        "usage": usage,
                    }
                return {
                    "id": endpoint,
                    "status": "FAILED",
                    "error": _redact_local(str(failure_error)),
                    "still_assigned": False,
                    "usage": usage,
                }
        return {"id": endpoint, "status": "IN_PROGRESS", "still_assigned": True, "usage": usage}

    if storage_exc is not None:
        raise storage_exc

    rec = _get_job_prefix(endpoint)
    revoke_prefix = prefix or (rec.get("prefix") if rec else None)
    if revoke_prefix and getattr(s3_client, "is_drive_client", False):
        s3_client.revoke_prefix_permissions(rec.get("bucket") if rec else bucket, revoke_prefix)
    _pop_job_prefix(endpoint)

    if startup_failure and not evidence_ready:
        return {
            "id": endpoint,
            "status": "FAILED",
            "error": _redact_local(str(startup_failure.get("error") or "Worker failed before claiming job lock.")),
            "still_assigned": False,
            "usage": usage,
        }

    if evidence_ready:
        return {
            "id": endpoint,
            "status": "FAILED",
            "error": "Colab runtime exited after uploading evidence archive without publishing runner-result.json or completion.json.",
            "still_assigned": False,
            "usage": usage,
        }

    return {
        "id": endpoint,
        "status": "FAILED",
        "error": "Colab runtime is no longer assigned and no completion or runner-result object exists in storage.",
        "still_assigned": False,
        "usage": usage,
    }


_SOAK_WORKER = textwrap.dedent('''\
    def soak(minutes):
        """Keep the GPU busy with short matmul bursts for `minutes`, logging once a minute, then return."""
        import subprocess, time
        import torch
        a = torch.randn(2048, 2048, device="cuda")
        t0 = time.monotonic()
        beats = 0
        while time.monotonic() - t0 < minutes * 60:
            burst = time.monotonic()
            while time.monotonic() - burst < 5:
                a = torch.tanh(a @ a)
            torch.cuda.synchronize()
            time.sleep(5)
            elapsed_minutes = int((time.monotonic() - t0) // 60)
            if elapsed_minutes > beats:
                beats = elapsed_minutes
                print(f"soak minute {beats}", flush=True)
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        return {"minutes": minutes, "wall_s": round(time.monotonic() - t0, 1), "gpu": gpu}
''')


def soak_colab_job(minutes: float, gpu: str) -> dict:
    """Liveness check: one detached Colab GPU job that stays busy for `minutes`, then self-unassigns."""
    from infra.storage import spend_guard

    if not math.isfinite(minutes) or minutes <= 0:
        raise ValueError("soak minutes must be finite and greater than zero")
    setup_grace_s = 600
    per_job_hours = json.loads(spend_guard.LIMITS.read_text())["per_job_gpu_hours"]
    if per_job_hours is not None:
        max_minutes = (per_job_hours * 3600 - setup_grace_s) / 60
        if minutes > max_minutes:
            raise ValueError(f"soak minutes must be at most {max_minutes:g} with the job's 10-minute buffer")
    timeout_ms = int((minutes * 60 + setup_grace_s) * 1000)
    spend_guard.reflect(
        f"colab-soak-{int(minutes)}min-{gpu.lower()}",
        timeout_ms / 3_600_000,
        "playful-ape-t1",
        f"Does a detached Colab {gpu} job stay assigned for {minutes:g} min with no client attached, then release itself?",
        "Whether long training pilots (1.5-2.5 h) can run unattended on Colab with the current launch path.",
        cheaper_check="CPU and T4 probes of the kernel proxy's active-execution count (2026-12-19).",
        value="Unblocks multi-hour WBC pilots; a reclaimed job wastes its whole run.",
    )
    payload = {
        "serialization_format": "json",
        "function_code": _SOAK_WORKER,
        "function_name": "soak",
        "kwargs": {"minutes": minutes},
    }
    return submit_colab_job(payload, {"executionTimeout": timeout_ms}, gpu=gpu)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("auth-url", help="Print Google OAuth2 authorization URL and save PKCE verifier")
    ex = sub.add_parser("auth-exchange", help="Exchange code from --code-file and store token in Keychain")
    ex.add_argument("--code-file", type=Path, required=True)
    sub.add_parser("status", help="Show transport config, Compute Unit balance, and active Colab sessions")
    sub.add_parser("usage", help="Show Colab Compute Unit balance and hourly burn rate")
    sub.add_parser("sessions", help="List active Colab sessions")
    st = sub.add_parser("stop", help="Stop and unassign a Colab session or all sessions")
    st.add_argument("--session", help="Session name or Colab endpoint ID")
    st.add_argument("--all", action="store_true", help="Stop all active Colab sessions")
    sub.add_parser("output", help="Write infra/compute/serverless/storage_config.py and print transport config")
    so = sub.add_parser("soak", help="Liveness check: detached GPU job busy for --minutes, then self-unassigns")
    so.add_argument("--minutes", type=float, default=40.0)
    so.add_argument("--gpu", default="T4", choices=GPU_CHOICES)

    args = parser.parse_args()
    if args.action == "auth-url":
        result = auth_url()
    elif args.action == "auth-exchange":
        result = auth_exchange(args.code_file)
    elif args.action == "status":
        result = colab_status()
    elif args.action == "usage":
        result = colab_usage()
    elif args.action == "sessions":
        result = colab_sessions()
    elif args.action == "stop":
        result = cancel_colab_job(args.session, all_sessions=args.all)
    elif args.action == "soak":
        try:
            result = soak_colab_job(args.minutes, args.gpu)
        except ValueError as exc:
            so.error(str(exc))
    else:
        result = write_storage_config()
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
