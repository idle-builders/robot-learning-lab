"""Private archive settings. Public clones have no configured archive by default."""

from __future__ import annotations

import getpass
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
LOCAL_CONFIG = ROOT / "data/private-archive.json"


def settings():
    local = json.loads(LOCAL_CONFIG.read_text()) if LOCAL_CONFIG.exists() else {}
    provider = os.environ.get("ROBOTLAB_ARCHIVE_PROVIDER", local.get("provider", "s3"))
    default_endpoint = "https://www.googleapis.com/drive/v3" if provider == "gdrive" else None
    s3_endpoint = os.environ.get("ROBOTLAB_S3_SOURCE_ENDPOINT", local.get("s3_endpoint"))
    if not s3_endpoint:
        if provider == "s3" and local.get("endpoint"):
            s3_endpoint = local.get("endpoint")
        else:
            prev = ROOT / ".bookkeeping/drive-migration/previous-private-archive.json"
            if prev.exists():
                s3_endpoint = json.loads(prev.read_text()).get("endpoint")
    return {
        "provider": provider,
        "bucket": os.environ.get("ROBOTLAB_ARCHIVE_BUCKET", local.get("bucket")),
        "endpoint": os.environ.get("ROBOTLAB_ARCHIVE_ENDPOINT", local.get("endpoint", default_endpoint)),
        "s3_endpoint": s3_endpoint,
        "region": os.environ.get("ROBOTLAB_ARCHIVE_REGION", local.get("region", "auto" if provider == "gdrive" else "us-east-1")),
        "quota_project": os.environ.get("ROBOTLAB_ARCHIVE_QUOTA_PROJECT", local.get("quota_project")),
        "keychain_service_prefix": local.get("keychain_service_prefix"),
    }


def s3_client(*, endpoint=None, region=None, read_timeout=120):
    config = settings()
    if not config["bucket"]:
        raise RuntimeError("Configure ROBOTLAB_ARCHIVE_BUCKET or data/private-archive.json to use a private archive")
    endpoint = endpoint or config.get("s3_endpoint") or (None if config["provider"] == "gdrive" else config["endpoint"])
    if not endpoint:
        raise RuntimeError(
            "Configure S3 endpoint (--s3-endpoint, ROBOTLAB_S3_SOURCE_ENDPOINT, or data/private-archive.json)"
        )
    if not endpoint.startswith("https://"):
        raise ValueError("Archive endpoint must use HTTPS")
    if endpoint.rstrip("/") == "https://www.googleapis.com/drive/v3":
        raise ValueError("Refusing to configure boto3 S3 client against Google Drive API endpoint")
    import boto3
    from botocore.config import Config

    auth = {}
    access, secret = os.environ.get("AWS_ACCESS_KEY_ID"), os.environ.get("AWS_SECRET_ACCESS_KEY")
    if bool(access) != bool(secret):
        raise RuntimeError("Set both AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY")
    prefix = config["keychain_service_prefix"]
    if not access and prefix and sys.platform == "darwin":
        def key(name):
            return subprocess.run(
                ["security", "find-generic-password", "-s", f"{prefix}/{name}",
                 "-a", getpass.getuser(), "-w"], check=True, capture_output=True,
                text=True).stdout.strip()
        access, secret = key("AWS_ACCESS_KEY_ID"), key("AWS_SECRET_ACCESS_KEY")
    if access and secret:
        auth = {"aws_access_key_id": access, "aws_secret_access_key": secret}
        if os.environ.get("AWS_SESSION_TOKEN"):
            auth["aws_session_token"] = os.environ["AWS_SESSION_TOKEN"]
    effective_region = region or ("us-east-1" if config["region"] == "auto" else config["region"])
    return boto3.client(
        "s3", endpoint_url=endpoint, region_name=effective_region, **auth,
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"},
                      max_pool_connections=16, connect_timeout=15, read_timeout=read_timeout,
                      retries={"mode": "standard", "max_attempts": 5},
                      request_checksum_calculation="when_required",
                      response_checksum_validation="when_required"))


def client(*, endpoint=None, region=None, read_timeout=120):
    config = settings()
    if not config["bucket"]:
        raise RuntimeError("Configure ROBOTLAB_ARCHIVE_BUCKET or data/private-archive.json to use a private archive")
    target_endpoint = endpoint or config["endpoint"]
    if config.get("provider") == "gdrive" and (endpoint is None or target_endpoint == config["endpoint"]):
        from infra.storage.drive_store import DriveArchiveClient

        return DriveArchiveClient(
            bucket=config["bucket"],
            quota_project=config.get("quota_project"),
            read_timeout=read_timeout,
        )
    return s3_client(endpoint=endpoint, region=region, read_timeout=read_timeout)
