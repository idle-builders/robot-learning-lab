def run_wbc_pilot(data):
    """One bounded WBC teacher pilot job; stage packs pushed as they close, the job never retried.

    Only this function's source is dispatched. It claims the job once with a
    conditional progress object, verifies and extracts the frozen capsule,
    runs hardware/bootstrap/benchmark/train/evaluate as child processes under
    one hard deadline, uploads each stage's evidence pack with a full SHA-256
    readback, and finally writes completion.json. It never polls the provider.
    Running stages push a heartbeat (log tail, host/GPU state, newest training
    checkpoint) and are stopped when their log stops growing for stall_s.
    """
    import datetime, hashlib, json, os, re, shutil, signal, subprocess, tarfile, tempfile, threading, time, traceback, urllib.error, urllib.parse, urllib.request
    from pathlib import Path

    began = time.monotonic()
    plan, prefix = data['plan'], data['output_prefix']
    presigned = data.get('presigned')
    storage = data.get('storage') or {}
    bucket = storage.get('bucket') or (presigned or {}).get('bucket')

    def _presigned_secrets(obj):
        values = []
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in ('get', 'put', 'claim_put', 'Authorization', 'client_secret', 'refresh_token') and isinstance(v, str):
                    values.append(v)
                elif isinstance(v, (dict, list)):
                    values.extend(_presigned_secrets(v))
        elif isinstance(obj, list):
            for v in obj:
                if isinstance(v, str):
                    values.append(v)
                elif isinstance(v, (dict, list)):
                    values.extend(_presigned_secrets(v))
        return values

    secrets = [str(v) for v in (data.get('storage_auth') or {}).values() if v] + _presigned_secrets(presigned)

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

    def _http_retry(fn, attempts=5):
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

    def _next_put_url(slot, key):
        urls = slot.get('put_urls')
        if isinstance(urls, list):
            if not urls:
                raise RuntimeError('Exhausted pre-minted upload URLs for ' + key)
            return urls.pop(0)
        return slot['put']

    if presigned:
        def _claim():
            claim_id = os.urandom(16).hex()
            body = (json.dumps({'state': 'claimed', 'claim_id': claim_id}) + '\n').encode()
            expected_sha = hashlib.sha256(body).hexdigest()
            expected_md5 = hashlib.md5(body).hexdigest()
            claim_put = presigned['progress'].get('claim_put')
            if not claim_put:
                raise RuntimeError('Missing progress.claim_put capability URL')
            def _atomic_claim():
                req = urllib.request.Request(claim_put, data=body, method='PUT', headers={'Content-Length': str(len(body)), 'If-None-Match': '*'})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    hdrs = getattr(resp, 'headers', None)
                    etag = (hdrs.get('ETag') or '').strip('"') if hdrs else ''
                    return resp.read(), etag
            try:
                raw, resp_etag = _http_retry(_atomic_claim, attempts=3)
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

        if not _claim():
            return dict(status='duplicate_execution_suppressed')
        os.environ['COLAB_JOB_CLAIM_OWNER'] = '1'

        def put_json_bytes(slot, key, raw_bytes):
            url = _next_put_url(slot, key)
            def _do():
                req = urllib.request.Request(url, data=raw_bytes, method='PUT', headers={'Content-Length': str(len(raw_bytes))})
                with urllib.request.urlopen(req, timeout=90) as resp:
                    resp.read()
            _http_retry(_do)

        def download_to(slot, key, dest_path):
            def _do():
                with urllib.request.urlopen(urllib.request.Request(slot['get'], method='GET'), timeout=180) as resp, Path(dest_path).open('wb') as out:
                    shutil.copyfileobj(resp, out, length=1 << 20)
            _http_retry(_do)

        def upload_from(slot, key, src_path):
            src = Path(src_path)
            size = src.stat().st_size
            expected_sha = digest(src)
            url = _next_put_url(slot, key)
            def _do():
                with src.open('rb') as stream:
                    req = urllib.request.Request(url, data=stream, method='PUT', headers={'Content-Length': str(size)})
                    with urllib.request.urlopen(req, timeout=600) as resp:
                        return resp.read()
            raw = _http_retry(_do)
            if raw:
                try:
                    meta = json.loads(raw.decode('utf-8'))
                except ValueError:
                    meta = None
                if isinstance(meta, dict) and 'sha256Checksum' in meta:
                    if int(meta.get('size') or 0) != size or meta['sha256Checksum'] != expected_sha:
                        raise ValueError('Upload server checksum differs for ' + key)

        def readback_sha256(slot, key):
            def _do():
                h = hashlib.sha256()
                with urllib.request.urlopen(urllib.request.Request(slot['get'], method='GET'), timeout=600) as resp:
                    while chunk := resp.read(1 << 20):
                        h.update(chunk)
                return h.hexdigest()
            return _http_retry(_do)
    else:
        import boto3
        from boto3.s3.transfer import TransferConfig
        from botocore.config import Config
        from botocore.exceptions import ClientError

        connect = lambda attempts: boto3.client('s3', endpoint_url=storage['endpoint'], region_name=storage['region'], config=Config(
            signature_version='s3v4', s3={'addressing_style': 'path'}, connect_timeout=10, read_timeout=90,
            retries={'total_max_attempts': attempts, 'mode': 'standard'}, request_checksum_calculation='when_required',
            response_checksum_validation='when_required'), **data['storage_auth'])
        client = connect(1)
        try:
            client.put_object(Bucket=bucket, Key=prefix + '/progress.json', Body=b'{"state":"claimed"}\n', IfNoneMatch='*')
        except ClientError as exc:
            if exc.response.get('ResponseMetadata', {}).get('HTTPStatusCode') == 412:
                return dict(status='duplicate_execution_suppressed')
            raise
        os.environ['COLAB_JOB_CLAIM_OWNER'] = '1'
        client = connect(5)

        def put_json_bytes(slot, key, raw_bytes):
            client.put_object(Bucket=bucket, Key=key, Body=raw_bytes)

        def download_to(slot, key, dest_path):
            client.download_file(bucket, key, str(dest_path))

        def upload_from(slot, key, src_path):
            client.upload_file(str(src_path), bucket, key, Config=TransferConfig(max_concurrency=1, use_threads=False))

        def readback_sha256(slot, key):
            response = client.get_object(Bucket=bucket, Key=key)
            try:
                return hashlib.file_digest(response['Body'], 'sha256').hexdigest()
            finally:
                response['Body'].close()

    def digest(path):
        with Path(path).open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest()

    def write(path, value):
        Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')

    root = Path(tempfile.mkdtemp(prefix='cove50-wbc-')).resolve()
    evidence = root / 'evidence'
    (evidence / 'bootstrap').mkdir(parents=True)
    expiry = datetime.datetime.fromisoformat(data['absolute_expiry_utc']).timestamp()
    budget = min(plan['hard_deadline_s'], expiry - time.time() - plan['ttl_safety_s'])
    report = dict(schema='cove50.wbc.worker.v1', status='starting', plan=plan, bundle_sha256=data['bundle_sha256'],
        stages=[], packs=[], budget_s=budget)

    def remaining():
        return budget - (time.monotonic() - began)

    def progress():
        report['wall_s'] = time.monotonic() - began
        write(evidence / 'progress.json', report)
        put_json_bytes(presigned and presigned['progress'], prefix + '/progress.json', (evidence / 'progress.json').read_bytes())

    def publish(name, paths):
        archive, rows = root / (name + '.tar'), []
        with tarfile.open(archive, 'w', format=tarfile.USTAR_FORMAT) as tf:
            for path in paths:
                for entry in sorted(path.rglob('*')) if path.is_dir() else [path]:
                    if entry.is_file() and not entry.is_symlink():
                        member = str(entry.relative_to(root))
                        info = tf.gettarinfo(str(entry), member)
                        info.mode, info.uid, info.gid, info.uname, info.gname = 0o644, 0, 0, '', ''
                        with entry.open('rb') as stream:
                            tf.addfile(info, stream)
                        rows.append(dict(path=member, bytes=entry.stat().st_size, sha256=digest(entry)))
        pack_file = name + '.tar'
        item = dict(stage=name, key=prefix + '/packs/' + pack_file, sha256=digest(archive),
            bytes=archive.stat().st_size, files=rows)
        slot = presigned['packs'][pack_file] if presigned else None
        upload_from(slot, item['key'], archive)
        stored = readback_sha256(slot, item['key'])
        if stored != item['sha256']:
            raise ValueError('Stored pack differs: ' + name)
        archive.unlink()
        report['packs'].append(item)
        progress()

    def stop(process):
        """SIGINT, then SIGKILL; a child stuck in the GPU driver may never exit, so every wait is bounded."""
        for sig in (signal.SIGINT, signal.SIGKILL):
            os.killpg(process.pid, sig)
            try:
                return process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                pass
        return None

    def host(row):
        row['disk_free_gb'] = shutil.disk_usage(root).free / 2**30
        try:
            row['gpu'] = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu,temperature.gpu',
                '--format=csv,noheader'], capture_output=True, text=True, timeout=20).stdout.strip()
        except subprocess.TimeoutExpired:
            row['gpu'] = 'nvidia-smi timed out'
        meminfo = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
        row['ram_available_gb'] = int(meminfo['MemAvailable'].split()[0]) / 2**20

    def heartbeat(row, log_path, partial):
        """Mid-stage evidence: log tail, newest training checkpoint, host/GPU state."""
        with log_path.open('rb') as stream:
            stream.seek(max(0, log_path.stat().st_size - 3000))
            row['log_tail'] = redact(stream.read().decode(errors='replace'))
        try:
            host(row)
        except Exception as exc:
            row['host_error'] = f'{type(exc).__name__}: {exc}'
        if partial and partial.exists() and partial.stat().st_mtime != row.get('partial', {}).get('mtime'):
            snapshot = root / 'partial-snapshot.pt'  # a hard link keeps this inode while the trainer replaces latest.pt
            snapshot.unlink(missing_ok=True)
            os.link(partial, snapshot)
            item = dict(key=f'{prefix}/partial/{row["name"]}.pt', sha256=digest(snapshot), bytes=snapshot.stat().st_size,
                mtime=partial.stat().st_mtime, elapsed_s=row['elapsed_s'])
            upload_from(presigned and presigned['partial'][row['name']], item['key'], snapshot)
            snapshot.unlink()
            row['partial'] = item
        progress()

    def stage(name, argv, timeout_s, partial=None):
        if remaining() < timeout_s + plan['reserve_s']:
            raise TimeoutError(f'Not enough budget left for {name}')
        row = dict(name=name, command=argv, timeout_s=timeout_s, status='running')
        report['stages'].append(row)
        progress()
        started, timed_out, stalled, code = time.monotonic(), False, False, None
        log_path = evidence / (name + '.log')
        env = dict(os.environ, WANDB_MODE='disabled', PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1', MUJOCO_GL='disable')
        if plan.get('model_dir'):
            env['APE0_MODEL_DIR'] = plan['model_dir']
        else:
            env.pop('APE0_MODEL_DIR', None)
        with log_path.open('wb') as log:
            process = subprocess.Popen(argv, cwd=root, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                env=env)
            size, grew = 0, started
            while True:
                try:
                    code = process.wait(timeout=max(1, min(plan['heartbeat_s'], started + timeout_s - time.monotonic())))
                    break
                except subprocess.TimeoutExpired:
                    pass
                now = time.monotonic()
                if log_path.stat().st_size != size:
                    size, grew = log_path.stat().st_size, now
                timed_out, stalled = now - started >= timeout_s, now - grew >= plan['stall_s']
                if timed_out or stalled:
                    code = stop(process)
                    row['unkillable'] = code is None
                    break
                row['elapsed_s'] = now - started
                try:
                    heartbeat(row, log_path, partial and root / partial)
                except Exception as exc:
                    row['heartbeat_error'] = redact(f'{type(exc).__name__}: {exc}')
        row.update(status='closed', exit_code=code, timed_out=timed_out, stalled=stalled, wall_s=time.monotonic() - started)
        native = evidence / name / 'report.json'
        if native.exists():
            row['native'] = json.loads(native.read_text()).get('native')
        publish(name, [p for p in (evidence / name, evidence / (name + '.log')) if p.exists()])
        if code or code is None or timed_out or stalled:
            raise RuntimeError(f'{name} incomplete (exit {code}, timed out {timed_out}, stalled {stalled}); no retry')

    try:
        archive = root / 'input.tar.gz'
        download_to(presigned and presigned['input'], data['input_key'], archive)
        if digest(archive) != data['bundle_sha256'] or archive.stat().st_size != data['bundle_bytes']:
            raise ValueError('Input capsule identity differs')
        with tarfile.open(archive) as tf:
            tf.extractall(root, filter='data')
        archive.unlink()
        manifest = json.loads((root / 'capsule-manifest.json').read_text())
        for row in manifest['files']:
            if digest(root / row['path']) != row['sha256']:
                raise ValueError('Capsule member differs: ' + row['path'])
        py, st = str(root / '.venv-worker/bin/python'), plan['stage_script']
        stage('hardware', ['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'], 60)
        stage('bootstrap', ['bash', plan['bootstrap'], *plan.get('bootstrap_args', [])], plan['timeouts_s']['bootstrap'])
        for c in plan.get('commands', []):  # a plan that brings its own steps (control/wbc/worldmodel) runs only those
            stage(c['name'], [py, *c['argv']], c['timeout_s'])
        if plan.get('commands'):
            plan = dict(plan, evaluate_only=True, eval_runs=[], arms=[], motion='', seed=0, eval_worlds=0, push_step=0)
        arms, evaluate_s = plan['arms'], plan['timeouts_s'].get('evaluate', 0)
        common = (['--motion', plan['motion'], '--seed', str(plan['seed'])] + (['--sonic', plan['sonic']] if plan.get('sonic') else [])
            + (['--recipe', plan['recipe']] if plan.get('recipe') else [])
            + (['--reward-widths', plan['reward_widths']] if plan.get('reward_widths') else [])
            + (['--peak-torque'] if plan.get('peak_torque') else [])
            + (['--actuator', plan['actuator']] if plan.get('actuator') else [])
            + (['--dynamics', plan['dynamics']] if plan.get('dynamics') else [])
            + (['--stop-weight', str(plan['stop_weight'])] if plan.get('stop_weight') else [])
            + (['--joint-weight', str(plan['joint_weight'])] if plan.get('joint_weight') else [])
            + (['--knee-weight', str(plan['knee_weight'])] if plan.get('knee_weight') else [])
            + (['--reward-set', plan['reward_set']] if plan.get('reward_set') else [])
            + (['--command-delay', str(plan['command_delay'])] if plan.get('command_delay') is not None else [])
            + (['--feedback-delay', str(plan['feedback_delay'])] if plan.get('feedback_delay') is not None else [])
            + (['--feet-scale', *map(str, plan['feet_scale'])] if plan.get('feet_scale') else [])
            + (['--preview-steps', *map(str, plan['preview_steps'])] if plan.get('preview_steps') else [])
            + (['--arm-scale', *map(str, plan['arm_scale'] if isinstance(plan['arm_scale'], list) else [plan['arm_scale']])] if plan.get('arm_scale') else [])
            + (['--reference-lead', str(plan['reference_lead'])] if plan.get('reference_lead') else [])
            + (['--fist', *map(str, plan['fist'])] if plan.get('fist') else [])
            + (['--residual-action'] if plan.get('residual_action') else [])
            + (['--anchor-tolerance', str(plan['anchor_tolerance'])] if plan.get('anchor_tolerance') else [])
            + (['--error-sampling', str(plan['error_sampling'])] if plan.get('error_sampling') else [])
            + (['--physics-dt', str(plan['physics_dt'])] if plan.get('physics_dt') else [])
            + (['--terrain', plan['terrain']] if plan.get('terrain') else []))
        # Evaluation may use its own tape (eval_motion: held-out motions the training tape never holds) and, after
        # training on the obstacle world, also runs on the plane; eval_terrain adds a run on the obstacle world.
        eval_motion = plan.get('eval_motion', plan['motion'])
        swap = lambda args: [eval_motion if x == plan['motion'] else x for x in args]
        flat = common[:-2] if plan.get('terrain') else common
        evaluation = ['--eval-worlds', str(plan['eval_worlds']), '--push-step', str(plan['push_step'])]
        evaluation += ['--conditions', *plan['eval_conditions']] if plan.get('eval_conditions') else []
        terrain_evaluation = list(evaluation)
        if plan.get('eval_segments'):  # multi-motion tape: evaluate these segments from their first frames
            modes = ['--modes', *plan.get('eval_modes', ['teacher', 'reference'])]
            listing = ['--segments', str(Path(eval_motion).parent / 'motions.json')]
            evaluation += [*listing, '--segment-names', *plan['eval_segments'], *modes]
            terrain_evaluation += [*listing, '--segment-names', *plan.get('eval_terrain_segments', plan['eval_segments']), *modes]
        if not plan.get('evaluate_only'):
            stage('benchmark', [py, st, 'benchmark', *common, '--variant', arms[0], '--out', 'evidence/benchmark',
                '--worlds', *map(str, plan['benchmark_worlds']), '--steps', str(plan['benchmark_steps'])], plan['timeouts_s']['benchmark'])
        start = ['--checkpoint', plan['init_from']] if plan.get('init_from') else []
        if plan.get('eval_runs'):  # paired evaluations of one teacher; each run appends its own arguments (later ones win)
            for run in plan['eval_runs']:
                stage(f"evaluate-{run['name']}", [py, st, 'evaluate', *swap(common), *evaluation, '--variant', arms[0],
                    '--out', f"evidence/evaluate-{run['name']}", *start, *run['args']], evaluate_s)
        elif not plan.get('commands') and (plan.get('zero_shot') or plan.get('evaluate_only')):  # the starting weights before any training
            name = 'evaluate-start' if start else 'evaluate-zero-shot'
            stage(name, [py, st, 'evaluate', *swap(common), *(terrain_evaluation if plan.get('terrain') else evaluation),
                '--variant', arms[0], '--out', f'evidence/{name}', *start], evaluate_s)
            if plan.get('eval_flat_references') and plan.get('terrain'):  # the same evaluation on the flat tape (A/B)
                stage(f'{name}-flat', [py, st, 'evaluate', *swap(common), *terrain_evaluation, '--flat-references',
                    '--variant', arms[0], '--out', f'evidence/{name}-flat', *start], evaluate_s)
        if plan.get('evaluate_only'):  # scoring a retained teacher on new motions: no training stage
            arms = []
        iterations, report['train_budget_s'] = None, {}
        for i, arm in enumerate(arms):
            # Later arms get the first arm's PPO iteration count within an equal time share.
            left = len(arms) - i
            evaluations = 0 if plan.get('train_only') else 2 if plan.get('eval_terrain') else 1
            train_s = (remaining() - left * (evaluations * evaluate_s + plan['train_join_s']) - 2 * plan['reserve_s']) / left
            train_s = min(train_s, plan.get('train_s', train_s))  # a fixed training wall for matched comparisons
            if train_s < plan['minimum_train_s']:
                raise TimeoutError(f'Only {train_s:.0f} s left for training {arm}')
            report['train_budget_s'][arm] = train_s
            out = f'evidence/train-{arm}'
            stage(f'train-{arm}', [py, st, 'train', *common, '--variant', arm, '--out', out, '--benchmark', 'evidence/benchmark',
                '--seconds', str(int(train_s))] + (['--iterations', str(iterations or plan.get('iterations'))] if iterations or plan.get('iterations') else [])
                + (['--minibatch-samples', str(plan['minibatch_samples'])] if plan.get('minibatch_samples') else [])
                + (['--init-checkpoint', plan['init_from']] if plan.get('init_from') else [])
                + (['--reset-actor-output'] if plan.get('reset_actor_output') and plan.get('init_from') else [])
                + (['--init-widths'] if plan.get('init_widths') and plan.get('init_from') else [])
                + (['--plateau-window', str(plan['plateau']['window']), '--plateau-gain', str(plan['plateau']['gain'])] if plan.get('plateau') else []),
                int(train_s) + plan['train_join_s'], partial=f'{out}/latest.pt')
            iterations = iterations or json.loads((root / out / 'report.json').read_text())['native']['ppo_rounds']
            if plan.get('train_only'):  # a training half: its teacher is evaluated by a later job
                continue
            stage(f'evaluate-{arm}', [py, st, 'evaluate', *swap(flat), *evaluation, '--variant', arm,
                '--out', f'evidence/evaluate-{arm}', '--checkpoint', f'{out}/teacher.pt'], evaluate_s)
            if plan.get('eval_terrain'):
                stage(f'evaluate-{arm}-terrain', [py, st, 'evaluate', *swap(flat), '--terrain', plan['eval_terrain'], *terrain_evaluation,
                    '--variant', arm, '--out', f'evidence/evaluate-{arm}-terrain', '--checkpoint', f'{out}/teacher.pt'], evaluate_s)
        report['status'] = 'completed'
    except BaseException as exc:
        report.update(status='incomplete', error_type=type(exc).__name__, error=redact(str(exc)),
            traceback=redact(traceback.format_exc()[-8000:]))
    finally:
        report['wall_s'] = time.monotonic() - began
        write(evidence / 'worker-report.json', report)
        try:
            publish('final', [evidence / 'worker-report.json'])
        except BaseException as exc:
            report['final_pack_error'] = redact(str(exc))
        completion = dict(schema='cove50.wbc.completion.v1', status=report['status'], packs=report['packs'],
            report=report, completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        put_json_bytes(presigned and presigned['completion'], prefix + '/completion.json', json.dumps(completion, allow_nan=False).encode())
    return dict(status=report['status'], packs=len(report['packs']), wall_s=report['wall_s'], error=report.get('error'))


if __name__ == '__main__':
    raise SystemExit('Dispatched by launch.py; not run locally.')
