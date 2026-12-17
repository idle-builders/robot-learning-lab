"""Submit once, inspect once, or fetch a bounded Google Colab GPU trial."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import tarfile
import time
import urllib.error
import uuid

ROOT = Path(__file__).resolve().parents[3]
import sys
sys.path.insert(0, str(ROOT))


def s3():
    from infra.compute.colab_infra import transport_s3
    return transport_s3()


def call(endpoint, path, payload=None):
    from infra.compute.colab_infra import cancel_colab_job, check_colab_job, submit_colab_job

    parts = path.split('/', 1)
    action = parts[0]
    if action in ('run', 'runsync'):
        body = payload or {}
        return submit_colab_job(
            body['input'],
            body.get('policy'),
            gpu=body.get('gpu'),
            high_mem=bool(body.get('high_mem')),
            output_prefix=body.get('output_prefix'),
            output_key=body.get('output_key'),
        )
    if action == 'status':
        body = payload or {}
        return check_colab_job(
            parts[1],
            output_prefix=body.get('output_prefix'),
            output_key=body.get('output_key'),
        )
    if action == 'cancel':
        return cancel_colab_job(parts[1])
    raise ValueError(f'Unsupported provider action: {path}')


def _recover_terminal_status_from_storage(client, bucket, prefix, previous_status, status_path=None):
    rr_key = prefix.rstrip('/') + '/runner-result.json'
    try:
        rr_resp = client.get_object(Bucket=bucket, Key=rr_key)
    except Exception as exc:
        code = str(getattr(exc, 'response', {}).get('Error', {}).get('Code') or '')
        http_status = getattr(exc, 'response', {}).get('ResponseMetadata', {}).get('HTTPStatusCode')
        if code in ('404', 'NoSuchKey', 'NotFound') or http_status == 404 or isinstance(exc, (FileNotFoundError, KeyError)):
            return previous_status, False
        raise
    try:
        rr = json.loads(rr_resp['Body'].read(4_000_000))
    finally:
        rr_resp['Body'].close()
    if (
        isinstance(rr, dict)
        and rr.get('schema') == 'robot-learning-lab.colab-runner-result.v1'
        and rr.get('status') in ('COMPLETED', 'FAILED', 'CANCELLED', 'TIMED_OUT')
    ):
        updated = dict(previous_status)
        updated.update(status=rr['status'], output=rr.get('output'), error=rr.get('error'), still_assigned=False)
        updated.pop('storage_metadata_pending', None)
        updated.pop('storage_error', None)
        if status_path is not None:
            status_path.write_text(json.dumps(updated, indent=2) + '\n')
        return updated, True
    return previous_status, False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('submit', 'status', 'fetch'))
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--bundle', type=Path)
    parser.add_argument('--bootstrap')
    args = parser.parse_args()
    receipt = args.run_dir / 'submission.json'
    if args.action == 'submit':
        if not args.bundle or not args.bootstrap:
            parser.error('submit needs --bundle and --bootstrap')
        args.run_dir.mkdir(parents=True, exist_ok=False)
        client, bucket, endpoint = s3()
        if not endpoint:
            raise SystemExit('Colab S3 transport is not configured.')
        body = args.bundle.read_bytes()
        sha = hashlib.sha256(body).hexdigest()
        prefix = f'robot-learning-lab/v1/walking-trial/{args.run_dir.name}/{uuid.uuid4().hex}'
        input_key, output_key = prefix + '/input.tar.gz', prefix + '/evidence.tar.gz'
        client.put_object(Bucket=bucket, Key=input_key, Body=body)
        from infra.compute.colab_infra import presign_job_urls
        from infra.compute.serverless.s3_artifacts import CONFIG
        presigned = presign_job_urls(client, bucket, prefix, 2400, input_key=input_key, output_key=output_key)
        data = {'storage': dict(CONFIG), 'presigned': presigned,
                'input_key': input_key, 'output_key': output_key, 'output_prefix': prefix,
                'bundle_sha256': sha, 'bootstrap': args.bootstrap}
        record = {'endpoint': endpoint, 'bucket': bucket, 'input_key': input_key,
                  'output_key': output_key, 'output_prefix': prefix, 'bundle_sha256': sha,
                  'submitted_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  'submission_state': 'request_pending'}
        receipt.write_text(json.dumps(record, indent=2) + '\n')
        payload = {'function_name': 'run_trial',
                   'function_code': Path(__file__).with_name('worker.py').read_text(),
                   'kwargs': {'data': data}, 'serialization_format': 'json',
                   'dependencies': [], 'system_dependencies': [], 'accelerate_downloads': False}
        response = call(endpoint, 'run', {'input': payload,
                                         'policy': {'executionTimeout': 1800000, 'ttl': 2400000},
                                         'output_prefix': prefix, 'output_key': output_key})
        record.update(job_id=response['id'], submission_state='accepted')
        receipt.write_text(json.dumps(record, indent=2) + '\n')
        print(json.dumps(response))
        return
    record = json.loads(receipt.read_text())
    if args.action == 'status':
        prev_status_path = args.run_dir / 'status.json'
        previous_status = json.loads(prev_status_path.read_text()) if prev_status_path.exists() else {}
        prev_terminal = previous_status.get('status') in ('COMPLETED', 'FAILED', 'CANCELLED', 'TIMED_OUT')
        prev_info = (previous_status.get('output') or {}).get('json_result')
        has_verified_checksum = bool(isinstance(prev_info, dict) and prev_info.get('output_sha256'))
        if prev_terminal and has_verified_checksum and not previous_status.get('storage_metadata_pending'):
            raise SystemExit('Job is already terminal; use saved status and fetch evidence.')
        if prev_terminal and not previous_status.get('still_assigned', False) and not has_verified_checksum:
            client, _, _ = s3()
            result, _ = _recover_terminal_status_from_storage(
                client, record['bucket'], record['output_prefix'], previous_status, prev_status_path
            )
            print(json.dumps(result))
            return
        if time.time() - record.get('last_status_at', 0) < 300:
            raise SystemExit('Wait five minutes between explicit status requests.')
        record['last_status_at'] = time.time()
        receipt.write_text(json.dumps(record, indent=2) + '\n')
        result = call(record['endpoint'], 'status/' + record['job_id'],
                      {'output_prefix': record.get('output_prefix'), 'output_key': record.get('output_key')})
        prev_status_path.write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result))
        return
    status_path = args.run_dir / 'status.json'
    result = json.loads(status_path.read_text())
    client, _, _ = s3()
    inner = result.get('output') or {}
    info = inner.get('json_result')
    if (not isinstance(info, dict) or not info.get('output_sha256')) and not result.get('still_assigned', False):
        result, _ = _recover_terminal_status_from_storage(
            client, record['bucket'], record['output_prefix'], result, status_path
        )
        inner = result.get('output') or {}
        info = inner.get('json_result')
    if not isinstance(info, dict) or not info.get('output_sha256'):
        raise SystemExit('No returned JSON evidence checksum. Inspect the saved terminal response.')
    if result.get('status') not in ('COMPLETED', 'FAILED'):
        raise SystemExit(f"Unexpected status {result.get('status')!r}; refuse unvalidated restore.")
    response = client.get_object(Bucket=record['bucket'], Key=record['output_key'])
    content = response['Body'].read(); response['Body'].close()
    if hashlib.sha256(content).hexdigest() != info['output_sha256']:
        raise SystemExit('Evidence archive hash mismatch')
    archive = args.run_dir / 'evidence.tar.gz'
    archive.write_bytes(content)
    with tarfile.open(archive) as tf:
        for member in tf.getmembers():
            if member.issym() or member.islnk() or not (member.isfile() or member.isdir()):
                raise ValueError('Invalid evidence member')
            if not (args.run_dir / member.name).resolve().is_relative_to(args.run_dir.resolve()):
                raise ValueError('Unsafe evidence member')
        tf.extractall(args.run_dir, filter='data')
    (args.run_dir / 'restored.json').write_text(json.dumps(info, indent=2) + '\n')
    if result.get('still_assigned') is not False:
        call(record['endpoint'], 'cancel/' + record['job_id'])
    if getattr(client, 'is_drive_client', False) and record.get('output_prefix'):
        client.delete_prefix_folder(record['bucket'], record['output_prefix'])
        (args.run_dir / 'transport-cleanup.json').write_text(json.dumps({
            'prefix': record['output_prefix'],
            'job_id': record['job_id'],
            'cleaned_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }, indent=2) + '\n')
    print(json.dumps(info))


if __name__ == '__main__':
    try:
        main()
    except urllib.error.HTTPError as exc:
        raise SystemExit(f'HTTP {exc.code}; stop and inspect before any further request. No automatic retry.')
