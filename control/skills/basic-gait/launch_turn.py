"""Explicit submit/status/restore for one frozen native turning batch.

No background monitoring or automatic retries. Status and progress reads share
a five-minute minimum interval; evidence is streamed rather than read into RAM.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import time
import urllib.error
import uuid

import sys
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'control/common/compute'))
from launch import call, s3


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def inspect_allowed(receipt, record):
    previous = record.get('last_inspection_at', record['submitted_at_epoch'])
    if time.time() - previous < 300:
        raise SystemExit('Give the job time: wait five minutes between explicit inspections.')
    record['last_inspection_at'] = time.time()
    write(receipt, record)


def restore_pack(client, bucket, item, run_dir):
    if not isinstance(item, dict) or not isinstance(item.get('sha256'), str) or not isinstance(item.get('bytes'), int):
        raise ValueError('Invalid evidence archive metadata: ' + repr(item))
    packs = run_dir / 'packs'
    packs.mkdir(exist_ok=True)
    target = packs / (item['sha256'] + '.tar.gz')
    def digest(path):
        with path.open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest()
    if target.exists() and (target.stat().st_size != item['bytes'] or digest(target) != item['sha256']):
        raise ValueError('Existing evidence archive differs: ' + str(target))
    if not target.exists():
        if shutil.disk_usage(run_dir).free < item['bytes'] * 3 + 1_000_000_000:
            raise ValueError('Insufficient local space for native evidence and extraction')
        response = client.get_object(Bucket=bucket, Key=item['key'])
        temporary = target.with_suffix('.partial')
        try:
            with temporary.open('wb') as output:
                shutil.copyfileobj(response['Body'], output, length=4 * 1024 * 1024)
        finally:
            response['Body'].close()
        if temporary.stat().st_size != item['bytes'] or digest(temporary) != item['sha256']:
            raise ValueError('Transferred evidence identity differs: ' + item['stage'])
        temporary.rename(target)
    marker = target.with_suffix('.restored.json')
    with tarfile.open(target) as archive:
        members = archive.getmembers()
        for member in members:
            if not (member.isfile() or member.isdir()) or member.issym() or member.islnk():
                raise ValueError('Invalid native evidence member')
            if not (run_dir / member.name).resolve().is_relative_to(run_dir.resolve()):
                raise ValueError('Unsafe native evidence member')
        if not marker.exists() or any(not (run_dir / m.name).exists() for m in members):
            archive.extractall(run_dir, filter='data')
    verified = []
    for entry in item.get('files', []):
        path = (run_dir / entry['path']).resolve()
        if not path.is_relative_to(run_dir.resolve()) or not path.is_file():
            raise ValueError('Restored native file missing or unsafe: '+entry['path'])
        if path.stat().st_size != entry['bytes'] or digest(path) != entry['sha256']:
            raise ValueError('Restored native file differs: '+entry['path'])
        verified.append(entry)
    write(marker, dict(item, verified_native_files=verified))
    return dict(item, verified_native_file_count=len(verified))


def _reconcile_pack_inventories(*pack_lists):
    merged = []
    by_stage = {}
    by_key = {}
    for pack_list in pack_lists:
        if pack_list is None:
            continue
        if not isinstance(pack_list, list):
            raise ValueError('Invalid pack inventory structure')
        for item in pack_list:
            if not isinstance(item, dict) or not isinstance(item.get('stage'), str) or not isinstance(item.get('key'), str):
                raise ValueError('Invalid stage pack entry: ' + repr(item))
            if not isinstance(item.get('sha256'), str) or not isinstance(item.get('bytes'), int):
                raise ValueError('Invalid stage pack checksum/size: ' + repr(item))
            sig = (item['stage'], item['key'], item['sha256'], item['bytes'])
            prev_s = by_stage.get(item['stage'])
            prev_k = by_key.get(item['key'])
            if prev_s is not None and prev_s[0] != sig:
                raise ValueError('Conflicting stage pack inventory for ' + item['stage'])
            if prev_k is not None and prev_k[0] != sig:
                raise ValueError('Conflicting key pack inventory for ' + item['key'])
            if prev_s is None:
                row = [sig, item]
                by_stage[item['stage']] = row
                by_key[item['key']] = row
                merged.append(item)
    return merged


def _archive_pack_inventories(archive_path: Path):
    inventories = []
    with tarfile.open(archive_path) as tf:
        for cand in ('evidence/worker-report.json', 'worker-report.json', 'evidence/progress.json', 'progress.json'):
            try:
                member = tf.getmember(cand)
            except KeyError:
                continue
            if not member.isfile():
                raise ValueError('Invalid archive inventory member: ' + cand)
            raw = tf.extractfile(member)
            if raw is None:
                continue
            with raw:
                doc = json.loads(raw.read(4_000_000))
            if isinstance(doc, dict) and 'packs' in doc:
                if not isinstance(doc.get('packs'), list):
                    raise ValueError('Invalid archive pack inventory in ' + cand)
                inventories.append(doc['packs'])
    return inventories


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
            write(status_path, updated)
        return updated, True
    return previous_status, False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('submit', 'status', 'fetch'))
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--bundle', type=Path)
    parser.add_argument('--bootstrap')
    parser.add_argument('--plan', type=Path)
    args = parser.parse_args()
    receipt = args.run_dir / 'submission.json'
    if args.action == 'submit':
        if not args.bundle or not args.bootstrap or not args.plan:
            parser.error('submit needs --bundle, --bootstrap and --plan')
        plan = json.loads(args.plan.read_text())
        args.run_dir.mkdir(parents=True, exist_ok=False)
        source = args.run_dir / 'submitted-source'
        source.mkdir()
        for name in ('launch_turn.py', 'worker_turn.py', 'turn_transport.py', 'bundle_turn.py'):
            shutil.copy2(Path(__file__).with_name(name), source / name)
        shutil.copy2(args.plan, source / 'cuda-batch.json')
        plan_sha = hashlib.sha256(args.plan.read_bytes()).hexdigest()
        bundle_receipt = json.loads(args.bundle.with_name('bundle-receipt.json').read_text())
        if plan['provider_policy'] != dict(execution_timeout_ms=1800000, ttl_ms=2400000, workers_min=0, workers_max=1, idle_timeout_s=5):
            raise ValueError('Provider bounds changed')
        shutil.copy2(args.bundle.with_name('bundle-manifest.json'), source / 'bundle-manifest.json')
        shutil.copy2(args.bundle.with_name('bundle-receipt.json'), source / 'bundle-receipt.json')
        manifest = json.loads(args.bundle.with_name('bundle-manifest.json').read_text())
        indexed = {item['path']: item for item in manifest['files']}
        for path in (args.plan, Path(__file__).with_name('worker_turn.py'), Path(__file__)):
            item = indexed[str(path.resolve().relative_to(ROOT))]
            if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
                raise ValueError('Dispatch source differs from frozen bundle: '+item['path'])
        client, bucket, endpoint = s3()
        if not endpoint:
            raise SystemExit('Enable the Terraform walking_trial endpoint before submitting.')
        with args.bundle.open('rb') as stream:
            sha = hashlib.file_digest(stream, 'sha256').hexdigest()
        if sha != bundle_receipt['archive']['sha256']:
            raise ValueError('Bundle receipt identity differs')
        prefix = f'robot-learning-lab/v1/turn-retry/{args.run_dir.name}/{uuid.uuid4().hex}'
        input_key, output_key = prefix + '/input.tar.gz', prefix + '/evidence.tar.gz'
        with args.bundle.open('rb') as stream:
            client.put_object(Bucket=bucket, Key=input_key, Body=stream)
        sys.path.insert(0, str(ROOT))
        from infra.compute.colab_infra import presign_job_urls
        from infra.compute.serverless.s3_artifacts import CONFIG
        stages = ['hardware', 'bootstrap', *(case['name'] for case in plan['cases'])]
        presigned = presign_job_urls(client, bucket, prefix, 2400, stage_names=stages,
                                     input_key=input_key, output_key=output_key, pack_exts=('.tar.gz',))
        data = {'storage': dict(CONFIG), 'presigned': presigned,
                'input_key': input_key, 'output_key': output_key, 'output_prefix': prefix,
                'bundle_sha256': sha, 'bootstrap': args.bootstrap, 'plan': plan}
        record = {'endpoint': endpoint, 'bucket': bucket, 'input_key': input_key,
                  'output_key': output_key, 'output_prefix': prefix, 'bundle_sha256': sha,
                  'submitted_at_epoch': time.time(),
                  'submitted_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  'submission_state': 'request_pending', 'plan': plan, 'plan_sha256': plan_sha,
                  'provider_policy': {'executionTimeout': 1800000, 'ttl': 2400000}}
        write(receipt, record)
        payload = {'function_name': 'run_turns', 'function_code': (source / 'worker_turn.py').read_text(),
                   'kwargs': {'data': data}, 'serialization_format': 'json',
                   'dependencies': [], 'system_dependencies': [],
                   'accelerate_downloads': False}
        response = call(endpoint, 'run', {'input': payload,
                        'policy': {'executionTimeout': 1800000, 'ttl': 2400000},
                        'output_prefix': prefix, 'output_key': output_key})
        record.update(job_id=response['id'], submission_state='accepted')
        write(receipt, record)
        print(json.dumps(response))
        return
    record = json.loads(receipt.read_text())
    status_path = args.run_dir / 'status.json'
    previous_status = json.loads(status_path.read_text()) if status_path.exists() else {}
    terminal = previous_status.get('status') in ('COMPLETED', 'FAILED', 'CANCELLED', 'TIMED_OUT')
    has_verified_checksum = bool(
        isinstance((previous_status.get('output') or {}).get('json_result'), dict)
        and previous_status['output']['json_result'].get('output_sha256')
    )
    if args.action == 'status':
        if terminal and has_verified_checksum and not previous_status.get('storage_metadata_pending'):
            raise SystemExit('Job is already terminal; use saved status and fetch evidence.')
        if terminal and not previous_status.get('still_assigned', False):
            client, _, _ = s3()
            result, _ = _recover_terminal_status_from_storage(
                client, record['bucket'], record['output_prefix'], previous_status, status_path
            )
            print(json.dumps({k: v for k, v in result.items() if k != 'output'}))
            return
        inspect_allowed(receipt, record)
        result = call(record['endpoint'], 'status/' + record['job_id'],
                      {'output_prefix': record.get('output_prefix'), 'output_key': record.get('output_key')})
        write(status_path, result)
        print(json.dumps({k: v for k, v in result.items() if k != 'output'}))
        return
    # Progress is worker-pushed to storage. This explicit read is throttled too.
    if (args.run_dir / 'transport-cleanup.json').exists():
        raise SystemExit('Closed run: disposable transport containers were removed after verified regeneration. '
                         'Use retained native evidence and transport-cleanup.json restore references.')
    if not terminal:
        inspect_allowed(receipt, record)
    client, _, _ = s3()
    if terminal and not has_verified_checksum:
        previous_status, recovered = _recover_terminal_status_from_storage(
            client, record['bucket'], record['output_prefix'], previous_status, status_path
        )
        if recovered:
            terminal = previous_status.get('status') in ('COMPLETED', 'FAILED', 'CANCELLED', 'TIMED_OUT')
    response = client.get_object(Bucket=record['bucket'], Key=record['output_prefix'] + '/progress.json')
    try:
        progress = json.loads(response['Body'].read(2_000_000))
    finally:
        response['Body'].close()
    write(args.run_dir / 'progress.json', progress)
    info = None
    if terminal:
        if previous_status.get('still_assigned') is not False:
            call(record['endpoint'], 'cancel/' + record['job_id'])
        inner = previous_status.get('output') or {}
        info = inner.get('json_result')
        if info is not None and not isinstance(info, dict):
            raise SystemExit('Invalid returned JSON terminal result.')
        if isinstance(info, dict) and 'packs' in info and not isinstance(info.get('packs'), list):
            raise SystemExit('Invalid terminal pack inventory.')
    reconciled_packs = _reconcile_pack_inventories(
        progress.get('packs', []),
        info.get('packs') if (terminal and isinstance(info, dict)) else None,
    )
    restored = [restore_pack(client, record['bucket'], item, args.run_dir) for item in reconciled_packs]
    final_archive_verified = False
    if terminal:
        if isinstance(info, dict) and info.get('output_sha256') and isinstance(info.get('output_bytes'), int):
            final_item = {
                'key': record['output_key'],
                'sha256': info['output_sha256'],
                'bytes': info['output_bytes'],
                'stage': 'final-receipt',
            }
            final_restored = restore_pack(client, record['bucket'], final_item, args.run_dir)
            final_archive_path = args.run_dir / 'packs' / (info['output_sha256'] + '.tar.gz')
            extra_inventories = list(_archive_pack_inventories(final_archive_path))
            report_path = args.run_dir / 'evidence' / 'worker-report.json'
            if report_path.is_file():
                wreport = json.loads(report_path.read_text())
                if isinstance(wreport, dict) and 'packs' in wreport:
                    extra_inventories.append(wreport.get('packs'))
            if extra_inventories:
                seen_sigs = {(p['stage'], p['key'], p['sha256'], p['bytes']) for p in reconciled_packs}
                reconciled_packs = _reconcile_pack_inventories(reconciled_packs, *extra_inventories)
                for extra in reconciled_packs:
                    if (extra['stage'], extra['key'], extra['sha256'], extra['bytes']) not in seen_sigs:
                        restored.append(restore_pack(client, record['bucket'], extra, args.run_dir))
            restored.append(final_restored)
            def _digest_path(p):
                with p.open('rb') as s:
                    return hashlib.file_digest(s, 'sha256').hexdigest()
            for item in (*reconciled_packs, final_item):
                pkg_path = args.run_dir / 'packs' / (item['sha256'] + '.tar.gz')
                marker_path = pkg_path.with_suffix('.restored.json')
                if (
                    not pkg_path.is_file()
                    or pkg_path.stat().st_size != item['bytes']
                    or _digest_path(pkg_path) != item['sha256']
                    or not marker_path.is_file()
                ):
                    raise ValueError('Unverified pack before transport cleanup: ' + item['stage'])
            final_archive_verified = True
        write(args.run_dir / 'terminal-info.json', info)
    write(args.run_dir / 'restored.json', {
        'packs': restored,
        'reconciled_stage_packs': [p['stage'] for p in reconciled_packs],
        'terminal': terminal,
        'final_archive_verified': final_archive_verified,
        'transport_preserved': bool(terminal and not final_archive_verified),
    })
    if terminal:
        if not final_archive_verified:
            raise SystemExit('No returned JSON evidence checksum. Inspect the saved terminal response; transport prefix preserved.')
        if getattr(client, 'is_drive_client', False) and record.get('output_prefix'):
            client.delete_prefix_folder(record['bucket'], record['output_prefix'])
            write(args.run_dir / 'transport-cleanup.json', {
                'prefix': record['output_prefix'],
                'job_id': record['job_id'],
                'cleaned_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            })
    print(json.dumps({'worker_status': progress.get('status'), 'packs_restored': len(restored),
                      'stages': [item['stage'] for item in restored], 'terminal': terminal}))


if __name__ == '__main__':
    try:
        main()
    except urllib.error.HTTPError as exc:
        raise SystemExit(f'HTTP {exc.code}; stop and inspect. No automatic retry.')
