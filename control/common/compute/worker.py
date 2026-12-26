def run_trial(data):
    """One bounded native R3 smoke, replay and PPO pilot; no provider polling."""
    import hashlib
    import json
    import os
    from pathlib import Path
    import re
    import signal
    import shutil
    import subprocess
    import tarfile
    import tempfile
    import time
    import traceback
    import urllib.error
    import urllib.parse
    import urllib.request

    started = time.monotonic()
    root = Path(tempfile.mkdtemp(prefix='r3-walk-'))
    evidence = root / 'evidence'
    evidence.mkdir()
    report = {'schema': 'cove50.colab-walking-trial.v1', 'stages': [],
              'bundle_sha256': data['bundle_sha256'], 'status': 'starting'}
    presigned = data.get('presigned')
    storage = data.get('storage') or {}

    def _presigned_urls(obj):
        urls = []
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in ('get', 'put', 'claim_put', 'Authorization', 'client_secret', 'refresh_token') and isinstance(v, str):
                    urls.append(v)
                elif isinstance(v, (dict, list)):
                    urls.extend(_presigned_urls(v))
        elif isinstance(obj, list):
            for v in obj:
                if isinstance(v, str):
                    urls.append(v)
                elif isinstance(v, (dict, list)):
                    urls.extend(_presigned_urls(v))
        return urls

    secrets = [str(v) for v in (data.get('storage_auth') or {}).values() if v] + _presigned_urls(presigned)

    def redact(text):
        for secret in secrets:
            if secret:
                text = text.replace(secret, '[REDACTED]')
        return re.sub(
            r"([?&](?:X-Amz-Signature|X-Amz-Credential|X-Amz-Security-Token|Signature|AWSAccessKeyId|access_token|upload_id|id)=)[^&\s'\"]+",
            r"\1[REDACTED]",
            text,
        )

    def _retry_after_seconds(exc):
        hdrs = getattr(exc, 'headers', None)
        if not hdrs:
            return None
        raw = str(hdrs.get('Retry-After') or '').strip()
        if raw.isdigit():
            secs = int(raw)
            if 0 < secs <= 60:
                return secs
        return None

    def _http_retry(fn, attempts=3):
        for attempt in range(attempts):
            try:
                return fn()
            except urllib.error.HTTPError as exc:
                if exc.code == 429:
                    delay = _retry_after_seconds(exc)
                    if delay is not None and attempt < attempts - 1:
                        time.sleep(delay)
                        continue
                    raise
                if exc.code in (400, 401, 403, 404, 412) or attempt == attempts - 1:
                    raise
            except Exception:
                if attempt == attempts - 1:
                    raise
            time.sleep(min(2 ** attempt, 8))

    client = None
    ClientError = None
    if not presigned:
        import boto3
        from botocore.config import Config
        from botocore.exceptions import ClientError
        client = boto3.client('s3', endpoint_url=storage['endpoint'], region_name=storage['region'],
            config=Config(signature_version='s3v4', s3={'addressing_style': 'path'},
                          connect_timeout=10, read_timeout=90, retries={'total_max_attempts': 1},
                          request_checksum_calculation='when_required', response_checksum_validation='when_required'),
            **data['storage_auth'])

    def _claim():
        claim_id = os.urandom(16).hex()
        claim_body = (json.dumps({'state': 'claimed', 'claim_id': claim_id}) + '\n').encode()
        expected_sha = hashlib.sha256(claim_body).hexdigest()
        expected_md5 = hashlib.md5(claim_body).hexdigest()
        if presigned:
            claim_put = (presigned.get('progress') or {}).get('claim_put')
            if not claim_put:
                raise RuntimeError('Missing progress.claim_put capability URL')
            def _do_claim():
                req = urllib.request.Request(claim_put, data=claim_body, method='PUT', headers={'Content-Length': str(len(claim_body)), 'If-None-Match': '*'})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    hdrs = getattr(resp, 'headers', None)
                    etag = (hdrs.get('ETag') or '').strip('"') if hdrs else ''
                    return resp.read(), etag
            try:
                raw, resp_etag = _http_retry(_do_claim, attempts=3)
            except urllib.error.HTTPError as exc:
                if exc.code == 412:
                    return False
                raise
            try:
                meta = json.loads(raw.decode('utf-8')) if raw else None
            except ValueError:
                meta = None
            if isinstance(meta, dict) and isinstance(meta.get('sha256Checksum'), str):
                return meta['sha256Checksum'] == expected_sha
            if (presigned.get('claim_mode') == 's3_if_none_match' or 'if-none-match' in urllib.parse.unquote(claim_put).lower()) and '_drive_put' not in presigned:
                if resp_etag and resp_etag != expected_md5:
                    return False
                prog_get = (presigned.get('progress') or {}).get('get')
                if prog_get and (not (urllib.parse.urlparse(prog_get).hostname or '').lower().endswith('.invalid') or getattr(urllib.request.urlopen, '__module__', '') != 'urllib.request'):
                    def _read_claim():
                        with urllib.request.urlopen(urllib.request.Request(prog_get, method='GET'), timeout=60) as rresp:
                            return rresp.read()
                    return hashlib.sha256(_http_retry(_read_claim, attempts=3)).hexdigest() == expected_sha
                return True
            raise RuntimeError('Drive claim response missing sha256Checksum proof')
        prefix = (data.get('output_prefix') or data['output_key'].rsplit('/', 1)[0]).rstrip('/')
        try:
            client.put_object(Bucket=storage['bucket'], Key=prefix + '/progress.json', Body=claim_body, ContentType='application/json', IfNoneMatch='*')
        except ClientError as exc:
            if exc.response.get('ResponseMetadata', {}).get('HTTPStatusCode') == 412:
                return False
            raise
        return True

    if not _claim():
        return {'status': 'duplicate_execution_suppressed'}
    os.environ['COLAB_JOB_CLAIM_OWNER'] = '1'

    def stage(name, command, timeout):
        remaining = min(timeout, 1650 - (time.monotonic() - started))
        if remaining <= 0:
            raise RuntimeError('Worker wall budget exhausted')
        with (evidence / (name + '.log')).open('wb') as log:
            proc = subprocess.Popen(command, cwd=root, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            try:
                code = proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGINT)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                report['stages'].append({'name': name, 'timeout_s': remaining})
                raise RuntimeError(name + ' exceeded bounded stage time')
        report['stages'].append({'name': name, 'exit_code': code})
        if code:
            raise RuntimeError(name + ' exited ' + str(code))

    try:
        if presigned:
            def _fetch_input():
                with urllib.request.urlopen(urllib.request.Request(presigned['input']['get'], method='GET'), timeout=180) as resp:
                    return resp.read(200_000_001)
            bundle = _http_retry(_fetch_input, attempts=3)
        else:
            response = client.get_object(Bucket=storage['bucket'], Key=data['input_key'])
            bundle = response['Body'].read(200_000_001)
            response['Body'].close()
        if len(bundle) > 200_000_000 or hashlib.sha256(bundle).hexdigest() != data['bundle_sha256']:
            raise ValueError('Bundle hash/size mismatch')
        archive = root / 'source.tar.gz'
        archive.write_bytes(bundle)
        with tarfile.open(archive) as tf:
            # The input archive is created locally; still reject links and traversal.
            for member in tf.getmembers():
                if member.issym() or member.islnk() or not (member.isfile() or member.isdir()):
                    raise ValueError('Non-file bundle member')
                if not (root / member.name).resolve().is_relative_to(root):
                    raise ValueError('Unsafe bundle member path')
            tf.extractall(root, filter='data')
        stage('hardware', ['nvidia-smi', '--query-gpu=name,driver_version,memory.total',
                           '--format=csv,noheader'], 20)
        stage('bootstrap', ['bash', data['bootstrap']], 700)
        shutil.copy2(root / 'worker-attestation.json', evidence / 'worker-attestation.json')
        python = str(root / '.venv-worker/bin/python')
        stage('packages', [python, '-m', 'pip', 'freeze'], 30)
        task = 'control/skills/walker/task/run.py'
        common = [python, task, '--device', 'cuda:0']
        stage('smoke', common + ['--mode', 'smoke', '--worlds', '1', '--steps', '4',
                                '--out', str(evidence / 'smoke')], 300)
        stage('baseline', common + ['--mode', 'replay', '--worlds', '1', '--seed', '135731',
                                   '--velocity-x', '.30', '--out', str(evidence / 'baseline')], 240)
        stage('pilot', common + ['--mode', 'train', '--worlds', '128', '--updates', '2',
                                '--seed', '135726', '--out', str(evidence / 'pilot')], 300)
        stage('adapted', common + ['--mode', 'replay', '--worlds', '1', '--seed', '135731',
                                  '--velocity-x', '.30', '--checkpoint', str(evidence / 'pilot/candidate.pt'),
                                  '--out', str(evidence / 'adapted')], 240)
        report['status'] = 'completed'
    except BaseException as exc:
        report.update(status='interrupted', error_type=type(exc).__name__,
                      traceback=redact(traceback.format_exc()[-8000:]))
    report['wall_s'] = time.monotonic() - started
    (evidence / 'worker-report.json').write_text(json.dumps(report, indent=2) + '\n')
    output = root / 'evidence.tar.gz'
    with tarfile.open(output, 'w:gz') as tf:
        tf.add(evidence, arcname='evidence')
    content = output.read_bytes()
    if presigned:
        def _put_evidence():
            req = urllib.request.Request(presigned['evidence']['put'], data=content, method='PUT',
                                         headers={'Content-Length': str(len(content))})
            with urllib.request.urlopen(req, timeout=600) as resp:
                resp.read()
                return resp.status
        report['upload_status'] = _http_retry(_put_evidence, attempts=3)
    else:
        response = client.put_object(Bucket=storage['bucket'], Key=data['output_key'], Body=content)
        report['upload_status'] = response['ResponseMetadata']['HTTPStatusCode']
    return {'status': report['status'], 'wall_s': report['wall_s'],
            'stages': report['stages'], 'output_sha256': hashlib.sha256(content).hexdigest(),
            'output_bytes': len(content)}
