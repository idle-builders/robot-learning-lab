def run_turns(data):
    """One bounded sequential native batch; no provider calls or learning."""
    import hashlib
    import importlib.util
    import json
    import os
    from pathlib import Path
    import re
    import shutil
    import signal
    import subprocess
    import sys
    import tarfile
    import tempfile
    import time
    import traceback
    import urllib.error
    import urllib.parse
    import urllib.request

    start = time.monotonic()
    root = Path(tempfile.mkdtemp(prefix='r3-turn-')).resolve()
    evidence = root / 'evidence'; evidence.mkdir()
    plan = data['plan']
    if len(plan['cases']) != 16 or plan['hard_deadline_s'] != 1650 or plan['planned_controls'] != 3000 or plan['optimizer_updates'] != 0:
        raise ValueError('Not the authorized frozen batch')
    storage = data['storage']; prefix = data['output_prefix']
    presigned = data.get('presigned')
    secrets = [str(v) for v in (data.get('storage_auth') or {}).values() if v]
    if isinstance(presigned, dict):
        stack = [presigned]
        while stack:
            item = stack.pop()
            if isinstance(item, dict):
                for k, v in item.items():
                    if k in ('get', 'put', 'claim_put') and isinstance(v, str): secrets.append(v)
                    elif isinstance(v, (dict, list)): stack.append(v)
            elif isinstance(item, list):
                for v in item:
                    if isinstance(v, str): secrets.append(v)
                    elif isinstance(v, (dict, list)): stack.append(v)
    def redact(text):
        for secret in secrets:
            if secret: text = text.replace(secret, '[REDACTED]')
        return re.sub(r"([?&](?:X-Amz-Signature|X-Amz-Credential|X-Amz-Security-Token|Signature|AWSAccessKeyId|access_token|upload_id|id)=)[^&\s'\"]+", r"\1[REDACTED]", text)
    def _retry_after_seconds(exc):
        hdrs = getattr(exc, 'headers', None)
        if not hdrs: return None
        raw = str(hdrs.get('Retry-After') or '').strip()
        if raw.isdigit():
            secs = int(raw)
            if 0 < secs <= 60: return secs
        return None
    def _http_retry(fn, attempts=3):
        for attempt in range(attempts):
            try: return fn()
            except urllib.error.HTTPError as exc:
                if exc.code == 429:
                    delay = _retry_after_seconds(exc)
                    if delay is not None and attempt < attempts - 1:
                        time.sleep(delay); continue
                    raise
                if exc.code in (400, 401, 403, 404, 412) or attempt == attempts - 1: raise
            except Exception:
                if attempt == attempts - 1: raise
            time.sleep(min(2 ** attempt, 8))
    client = None
    ClientError = None
    if not presigned:
        import boto3
        from boto3.s3.transfer import TransferConfig
        from botocore.config import Config
        from botocore.exceptions import ClientError
        client = boto3.client('s3', endpoint_url=storage['endpoint'], region_name=storage['region'],
            config=Config(signature_version='s3v4', s3={'addressing_style':'path'}, connect_timeout=10,
                read_timeout=90, retries={'total_max_attempts':1}, request_checksum_calculation='when_required',
                response_checksum_validation='when_required'), **data['storage_auth'])
    def _claim():
        claim_id = os.urandom(16).hex()
        claim_body = (json.dumps({'state': 'claimed', 'claim_id': claim_id}) + '\n').encode()
        expected_sha = hashlib.sha256(claim_body).hexdigest()
        expected_md5 = hashlib.md5(claim_body).hexdigest()
        if presigned:
            claim_put = (presigned.get('progress') or {}).get('claim_put')
            if not claim_put: raise RuntimeError('Missing progress.claim_put capability URL')
            def _do_claim():
                req = urllib.request.Request(claim_put, data=claim_body, method='PUT', headers={'Content-Length': str(len(claim_body)), 'If-None-Match': '*'})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    hdrs = getattr(resp, 'headers', None)
                    etag = (hdrs.get('ETag') or '').strip('"') if hdrs else ''
                    return resp.read(), etag
            try: raw, resp_etag = _http_retry(_do_claim, attempts=3)
            except urllib.error.HTTPError as exc:
                if exc.code == 412: return False
                raise
            try: meta = json.loads(raw.decode('utf-8')) if raw else None
            except ValueError: meta = None
            if isinstance(meta, dict) and isinstance(meta.get('sha256Checksum'), str):
                return meta['sha256Checksum'] == expected_sha
            if (presigned.get('claim_mode') == 's3_if_none_match' or 'if-none-match' in urllib.parse.unquote(claim_put).lower()) and '_drive_put' not in presigned:
                if resp_etag and resp_etag != expected_md5: return False
                prog_get = (presigned.get('progress') or {}).get('get')
                if prog_get and (not (urllib.parse.urlparse(prog_get).hostname or '').lower().endswith('.invalid') or getattr(urllib.request.urlopen, '__module__', '') != 'urllib.request'):
                    def _read_claim():
                        with urllib.request.urlopen(urllib.request.Request(prog_get, method='GET'), timeout=60) as rresp: return rresp.read()
                    return hashlib.sha256(_http_retry(_read_claim, attempts=3)).hexdigest() == expected_sha
                return True
            raise RuntimeError('Drive claim response missing sha256Checksum proof')
        try:
            client.put_object(Bucket=storage['bucket'], Key=prefix + '/progress.json', Body=claim_body, ContentType='application/json', IfNoneMatch='*')
        except ClientError as exc:
            if exc.response.get('ResponseMetadata', {}).get('HTTPStatusCode') == 412: return False
            raise
        return True
    if not _claim(): return {'status': 'duplicate_execution_suppressed'}
    os.environ['COLAB_JOB_CLAIM_OWNER'] = '1'
    report = dict(schema='cove50.native-turn-batch.v1', status='starting', plan=plan,
        bundle_sha256=data['bundle_sha256'], stages=[], packs=[], progress_key=prefix+'/progress.json')
    transport = None

    def digest(path):
        with path.open('rb') as stream: return hashlib.file_digest(stream, 'sha256').hexdigest()

    def _put_url(slot, key):
        urls = slot.get('put_urls')
        if isinstance(urls, list):
            if not urls: raise RuntimeError('Exhausted pre-minted upload URLs for ' + key)
            return urls.pop(0)
        return slot['put']

    def progress():
        report['wall_s'] = time.monotonic() - start
        body = (json.dumps(report, indent=2)+'\n').encode()
        (evidence/'progress.json').write_bytes(body)
        if presigned:
            put_url = _put_url(presigned['progress'], report['progress_key'])
            def _put_prog():
                req = urllib.request.Request(put_url, data=body, method='PUT', headers={'Content-Length': str(len(body))})
                with urllib.request.urlopen(req, timeout=90) as resp: resp.read()
            _http_retry(_put_prog, attempts=3)
        else:
            client.put_object(Bucket=storage['bucket'], Key=report['progress_key'], Body=body, ContentType='application/json')

    def publish(name, paths):
        archive = root/(name+'.tar.gz')
        item = transport.pack(root, paths, archive)
        key = prefix+'/packs/'+name+'.tar.gz'
        if presigned:
            slot = presigned['packs'][name+'.tar.gz']
            size = archive.stat().st_size
            def _put_pack():
                with archive.open('rb') as stream:
                    req = urllib.request.Request(slot['put'], data=stream, method='PUT', headers={'Content-Length': str(size)})
                    with urllib.request.urlopen(req, timeout=600) as resp: resp.read()
            _http_retry(_put_pack, attempts=3)
            def _get_pack():
                h = hashlib.sha256()
                with urllib.request.urlopen(urllib.request.Request(slot['get'], method='GET'), timeout=600) as resp:
                    while chunk := resp.read(1<<20): h.update(chunk)
                return h.hexdigest()
            sha = _http_retry(_get_pack, attempts=3)
        else:
            client.upload_file(str(archive), storage['bucket'], key, Config=TransferConfig(max_concurrency=1,use_threads=False))
            response = client.get_object(Bucket=storage['bucket'], Key=key)
            try: sha = hashlib.file_digest(response['Body'],'sha256').hexdigest()
            finally: response['Body'].close()
        if sha != item['sha256']: raise RuntimeError('Stored pack hash differs: '+name)
        item.update(key=key, stage=name)
        report['packs'].append(item); progress(); archive.unlink()

    def stage(name, command, timeout):
        remaining = min(timeout, plan['hard_deadline_s']-(time.monotonic()-start)-120)
        if remaining <= 0: raise RuntimeError('Worker deadline before '+name)
        report['active_stage'] = name; progress()
        began = time.monotonic(); timed_out = False
        with (evidence/(name+'.log')).open('wb') as log:
            proc = subprocess.Popen(command, cwd=root, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try: code = proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                timed_out = True; os.killpg(proc.pid,signal.SIGINT)
                try: code = proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL); code = proc.wait()
        row = dict(name=name, exit_code=code, wall_s=time.monotonic()-began, operator_truncated=timed_out)
        native = evidence/name/'report.json'
        if native.exists(): row['native'] = json.loads(native.read_text())
        report['stages'].append(row)
        publish(name, [evidence/name, evidence/(name+'.log')])
        if code or timed_out: raise RuntimeError('Stage incomplete; no retry: '+name)
        return row

    try:
        progress()
        archive = root/'inputs.tar.gz'
        if presigned:
            def _fetch_input():
                with urllib.request.urlopen(urllib.request.Request(presigned['input']['get'], method='GET'), timeout=180) as resp, archive.open('wb') as output:
                    shutil.copyfileobj(resp, output)
            _http_retry(_fetch_input, attempts=3)
        else:
            response = client.get_object(Bucket=storage['bucket'], Key=data['input_key'])
            try:
                with archive.open('wb') as output: shutil.copyfileobj(response['Body'],output)
            finally: response['Body'].close()
        if archive.stat().st_size > 200_000_000 or digest(archive) != data['bundle_sha256']:
            raise ValueError('Bundle identity/size differs')
        with tarfile.open(archive) as tf:
            for member in tf.getmembers():
                if not member.isfile() or not (root/member.name).resolve().is_relative_to(root):
                    raise ValueError('Unsafe bundle member')
            tf.extractall(root, filter='data')
        here = root/'control/skills/basic-gait'
        manifest = json.loads((root/'data/basic-skills-retry-20261027/turn/compute/bundle-manifest.json').read_text())
        for item in manifest['files']:
            path = root/item['path']
            if path.stat().st_size != item['bytes'] or digest(path) != item['sha256']:
                raise ValueError('Input closure differs: '+item['path'])
        if json.loads((here/'cuda-batch.json').read_text()) != plan:
            raise ValueError('Dispatch plan differs from bundled plan')
        spec = importlib.util.spec_from_file_location('turn_transport',here/'turn_transport.py')
        transport = importlib.util.module_from_spec(spec); spec.loader.exec_module(transport)
        stage('hardware',['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],20)
        stage('bootstrap',['bash',data['bootstrap']],700)
        for name in ('worker-attestation.json','worker-pip-freeze.txt'):
            shutil.copy2(root/name,evidence/name)
        python = str(root/'.venv-worker/bin/python')
        for case in plan['cases']:
            row = stage(case['name'],[python,'-B','-u',str(here/'replay.py'),'--device','cuda:0',
                '--profile',case['profile'],'--seed',str(case['seed']),'--policy',case['policy'],
                '--method',case['method'],'--out',str(evidence/case['name'])],plan['stage_timeout_s'])
            native = row.get('native',{})
            if native.get('status') != 'completed' or native.get('simulator_transitions') != case['controls'] or native.get('native_physics_steps') != 80*case['controls']:
                raise RuntimeError('Native attempt accounting differs; retain without retry: '+case['name'])
        report['status'] = 'completed'
    except BaseException as exc:
        detail = redact(traceback.format_exc()[-8000:])
        report.update(status='incomplete',error_type=type(exc).__name__,traceback=detail)
    finally:
        report.pop('active_stage',None)
        report['wall_s'] = time.monotonic()-start
        native_rows = [row for row in report['stages'] if row['name'] not in ('hardware','bootstrap')]
        report['actual_attempts'] = len(native_rows)
        report['totals'] = {}
        report['unknown_counter_stages'] = {}
        for key in ('simulator_transitions','native_physics_steps'):
            unknown = [row['name'] for row in native_rows if key not in row.get('native',{})]
            report['unknown_counter_stages'][key] = unknown
            report['totals'][key] = None if unknown else sum(row['native'][key] for row in native_rows)
        report['totals'].update(optimizer_updates=0,ppo_rounds=0,distinct_new_policies=0)
        (evidence/'worker-report.json').write_text(json.dumps(report,indent=2)+'\n')
        progress()
        final = root/'evidence.tar.gz'
        paths = [evidence/name for name in ('worker-report.json','progress.json','worker-attestation.json','worker-pip-freeze.txt') if (evidence/name).exists()]
        if transport is None:
            # Setup failures precede extraction; preserve their compact receipt.
            with tarfile.open(final,'w:gz') as tf:
                for path in paths: tf.add(path,arcname='evidence/'+path.name)
        else: transport.pack(root,paths,final)
        if presigned:
            size = final.stat().st_size
            def _put_final():
                with final.open('rb') as stream:
                    req = urllib.request.Request(presigned['evidence']['put'], data=stream, method='PUT', headers={'Content-Length': str(size)})
                    with urllib.request.urlopen(req, timeout=600) as resp: resp.read()
            _http_retry(_put_final, attempts=3)
        else:
            client.upload_file(str(final),storage['bucket'],data['output_key'],Config=TransferConfig(max_concurrency=1,use_threads=False))
    return dict(status=report['status'],wall_s=report['wall_s'],packs=report['packs'],totals=report['totals'],
        output_sha256=digest(final),output_bytes=final.stat().st_size)
