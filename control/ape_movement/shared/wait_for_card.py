"""Asks Colab for a card until one is granted, then runs the first waiting job that fits it, waits for its end and fetches the results. Ends after ONE job, after --hours, or at any sign of a block.

    .venv-colab/bin/python -B -u control/ape_movement/shared/wait_for_card.py --jobs read-video=DIR joint-reader=DIR ... [--hours 24] [--every 300]

Owner, 2026-12-28: "Keep trying colab, if necessary write a script that's tests for next 24hrs every few minutes." and "Just wait for a100 or h100 even if it takes hours to days" (three days at a time). Started by hand, one at a time, never installed as a service.
Colab's front answers 503 after 30 s although the card may be granted moments later (googlecolab/google-colab-cli#398); the browser keeps asking about the same request. So: one request, then only questions about that
request for three minutes. Repeating refused requests quickly has got paid accounts blocked (colabtools#6482): any refusal that is not this slow 503 ends the script.
"""
import argparse
import datetime
import json
import random
import sys
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(HERE), str(ROOT / 'control/wbc/compute')]
CARDS = ('L4', 'T4', 'G4', 'L4', 'A100', 'T4', 'H100')
ANY = {'T4', 'L4', 'A100', 'G4', 'H100'}
FITS = {'read-video': ANY, 'ape-wam': ANY}  # the others need 24 GB
DEADLINE = ROOT / '.bookkeeping/worldmodel-wait-for-card.json'


def say(*x):
    print(datetime.datetime.now().strftime('%d. %H:%M'), *x, flush=True)


def ask(client, card):
    """The machine, or None when there is none; leaves by SystemExit at a sign of a block."""
    from colab_cli.client import Accelerator, Assignment, ColabRequestError, Shape, TooManyAssignmentsError, Variant
    import requests
    nbh, acc, shape = uuid.uuid4(), Accelerator(card), Shape.HIGH_RAM if card == 'T4' else None  # Colab rejects the large shape for H100 and G4
    got = client._get_assignment(nbh, Variant.GPU, acc, shape)
    if isinstance(got, Assignment):
        return got
    t = time.time()
    try:
        return client._post_assignment(nbh, got.token, Variant.GPU, acc, shape)
    except requests.exceptions.ReadTimeout:
        pass
    except (ColabRequestError, TooManyAssignmentsError) as e:
        code, took = getattr(getattr(e, 'response', None), 'status_code', None), time.time() - t
        if code != 503 or took < 15:
            raise SystemExit(f'STOPPED: refused with {code} after {took:.0f} s: {str(getattr(e, "response_body", ""))[:300]}')
    for wait in (5, 10, 15, 30, 30, 45, 45):  # the same request, only asking
        time.sleep(wait)
        try:
            got = client._get_assignment(nbh, Variant.GPU, acc, shape)
        except (ColabRequestError, requests.exceptions.RequestException):
            continue
        if isinstance(got, Assignment):
            say(card, 'was granted', round(time.time() - t), 's after the request')
            return got
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', nargs='+', required=True, metavar='JOB=WORK_DIR')
    ap.add_argument('--hours', type=float, default=24)
    ap.add_argument('--every', type=float, default=300)
    a = ap.parse_args()
    import importlib.util
    spec = importlib.util.spec_from_file_location('worldmodel_launch', HERE / 'launch.py')  # both launchers are called launch.py
    W = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(W)
    import launch as L
    from colab_cli.commands import session as S
    from infra.compute import colab_infra as C
    client, end, tried = C._colab_state().client, time.time() + a.hours * 3600, {}
    if DEADLINE.exists() and json.loads(DEADLINE.read_text())['end'] > time.time():
        end = json.loads(DEADLINE.read_text())['end']  # a restart does not lengthen the owner's time
    DEADLINE.write_text(json.dumps(dict(end=end)))
    jobs, i = [j.split('=') for j in a.jobs], random.randrange(2)
    while time.time() < end:
        card, i = CARDS[i % len(CARDS)], i + 1
        fit = [(j, w) for j, w in jobs if card in FITS.get(j, {'L4', 'A100', 'G4', 'H100'})]
        if not fit:
            continue
        t = time.time()
        try:
            held = client.list_assignments()
            if held:  # perhaps the owner's own browser session: never touched
                say('another machine is in use, waiting', [x.accelerator.value for x in held])
                time.sleep(a.every)
                continue
            res = ask(client, card)
        except (OSError, json.JSONDecodeError) as e:  # no network, or the laptop just woke
            say('no connection', type(e).__name__)
            time.sleep(a.every)
            continue
        if res is None:
            tried[card] = tried.get(card, 0) + 1
            say(card, 'refused', tried)
            time.sleep(max(0, a.every + random.uniform(-30, 60) - (time.time() - t)))
            continue
        # larger jobs first on larger cards, in the order given on small ones
        job, work = fit[-1] if card == 'T4' else fit[0]
        say('GRANTED', card, 'for', job)
        L.PILOT, L.RECORD = job, ROOT / f'.bookkeeping/worldmodel-{job}'
        L.PLAN = L.read(L.RECORD / 'bundle.json')['plan']
        if (L.RECORD / 'submission.json').exists():
            (L.RECORD / 'submission.json').rename(L.RECORD / f'submission-old-{int(time.time())}.json')
        S.assign_runtime = lambda *x, **k: res  # the launcher takes the machine we hold
        try:
            L.submit(Path(work), gpu=card)
        except BaseException:
            if any(x.endpoint == res.endpoint for x in client.list_assignments()):
                client.unassign(res.endpoint)
            say('start failed, machine given back')
            raise
        limit = time.time() + L.PLAN['hard_deadline_s'] + 900
        while time.time() < limit:
            time.sleep(480)
            try:
                if not any(x.endpoint == res.endpoint for x in client.list_assignments()):
                    break
            except Exception as e:
                say('could not look', type(e).__name__)
        else:
            client.unassign(res.endpoint)
            say('over its time, given back')
        s = L.status()
        say(job, 'ended:', s['provider'], s['error'], s.get('usage'))
        L.restore(ROOT / work / 'result', ROOT / work / 'tmp')
        say('fetched into', work + '/result')
        return
    say('no card in the time given', tried)


if __name__ == '__main__':
    main()
