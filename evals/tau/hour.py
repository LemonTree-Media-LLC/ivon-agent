# AI_OWNED
"""Host orchestration only: run.sh owns every agent/test container.

Use --deadline-utc 2026-12-10T06:40:01Z to include prechecks and both lanes
in one absolute budget. SIGINT/SIGTERM preserve partial grades and clean the
exact containers recorded in container-ownership-*.json. SIGKILL/host failure
requires external cleanup after verifying those IDs still have their recorded
Config.Image; never use an image-ID/ancestor match alone as ownership proof.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import signal
import threading
import time
import uuid

from evals import suite
from evals.tbench.hour import save

ROOT = Path(__file__).resolve().parents[2]
PROFILE = json.loads(Path(__file__).with_name('profile.json').read_text())
PREFIX = 'TAU_RECORD '


def now():
    return datetime.now(timezone.utc).isoformat()


def environment(profile):
    env = suite.model_environment(suite.model_config(profile))
    env.update(AGENT_TARGET='test', AGENT_IMAGE='agent-loop:tau-hour-' + profile,
               AGENT_ENTRYPOINT='python', MAX_OUTPUT_TOKENS=str(PROFILE['output_tokens']),
               CONTEXT_WINDOW_TOKENS=str(PROFILE['context_window']))
    return env


def launcher(args, profile='qwen4'):
    return [str(ROOT / 'run.sh'), '-m', 'evals.tau.bootstrap', *args], environment(profile)


def docker(*args):
    return subprocess.run(['docker', *args], text=True, capture_output=True,
                          check=True, timeout=15).stdout


class RunControl:
    """Unique tags discover containers; exact inspected IDs authorize cleanup.

    An image ID can have unrelated tags, so it is never sufficient ownership
    proof. No container is stopped before inspecting
    its original Config.Image. SIGKILL/host failure still needs external recovery
    using the durable ownership ledger.
    """
    def __init__(self, base, deadline=None):
        self.identity = uuid.uuid4().hex[:12]
        self.path = base / f'container-ownership-{self.identity}.json'
        self.cancelled = threading.Event()
        self.signal_number = None
        self.stop_reason = None
        self.deadline = (time.monotonic() + (deadline - datetime.now(timezone.utc)).total_seconds()
                         if deadline is not None else float('inf'))
        self.lock = threading.RLock()
        self.jobs = {}

    def snapshot(self):
        with self.lock:
            save(self.path, {'updated_utc': now(), 'signal': self.signal_number, 'stop_reason': self.stop_reason,
                             'jobs': self.jobs})

    def update(self, job, **values):
        with self.lock:
            job.update(values)
            self.snapshot()

    @contextmanager
    def signals(self):
        def cancel(number, _frame):
            self.signal_number = number
            self.stop_reason = 'signal'
            self.cancelled.set()
        previous = {s: signal.signal(s, cancel) for s in (signal.SIGINT, signal.SIGTERM)}
        try:
            yield
        finally:
            self.cancelled.set()
            for s, handler in previous.items():
                signal.signal(s, handler)

    def inspect(self, tag, ids):
        owned = []
        for cid in ids:
            try:
                value = docker('inspect', '--format',
                               '{{.Id}} {{.Config.Image}} {{.State.Running}}', cid).split()
            except subprocess.CalledProcessError as exc:
                message = (exc.stderr or '').casefold()
                if 'no such object' in message or 'no such container' in message:
                    continue  # --rm removed a completed container between calls.
                raise
            if len(value) == 3 and value[0] == cid and value[1] == tag:
                owned.append((cid, value[2] == 'true'))
        return owned

    @contextmanager
    def process(self, args, profile, label, *, timeout, **kwargs):
        if time.monotonic() >= self.deadline:
            self.stop_reason = 'absolute_deadline'
            self.cancelled.set()
        if self.cancelled.is_set():
            raise InterruptedError('Campaign cancelled before launch')
        tag = f'agent-loop:tau-{profile}-{label}-{self.identity}'
        job = {'image': tag, 'container_ids': [], 'status': 'starting', 'errors': []}
        with self.lock:
            self.jobs[label] = job
        self.snapshot()
        command, env = launcher(args, profile)
        env['AGENT_IMAGE'] = tag
        try:
            process = subprocess.Popen(command, cwd=ROOT, env=env,
                                       start_new_session=True, **kwargs)
        except Exception:
            self.update(job, status='launch_failed')
            raise
        self.update(job, pid=process.pid, status='running')
        finished = threading.Event()
        deadline = min(time.monotonic() + timeout, self.deadline)

        def capture():
            listing = docker('ps', '-a', '--no-trunc', '--format', '{{.ID}} {{.Image}}')
            candidates = [parts[0] for line in listing.splitlines()
                          if len(parts := line.split()) == 2 and parts[1] == tag]
            for cid, _ in self.inspect(tag, candidates):
                if cid not in job['container_ids']:
                    self.update(job, container_ids=[*job['container_ids'], cid])

        def error(exc):
            self.update(job, errors=[*job['errors'], f'{type(exc).__name__}: {exc}'])

        def watch():
            try:
                while process.poll() is None:
                    capture()
                    if time.monotonic() >= self.deadline:
                        self.stop_reason = 'absolute_deadline'
                        self.cancelled.set()
                    if self.cancelled.is_set() or finished.is_set() or time.monotonic() >= deadline:
                        self.update(job, reason=((self.stop_reason or 'cancelled') if self.cancelled.is_set() else
                                    'timeout' if time.monotonic() >= deadline else 'consumer_exit'))
                        break
                    finished.wait(0.5)
            except Exception as exc:
                error(exc)
            finally:
                # Stop the whole launcher group first, preventing a late docker run
                # after discovery. The daemon's containers need separate cleanup.
                try:
                    for number in (signal.SIGTERM, signal.SIGKILL):
                        if process.poll() is not None:
                            break
                        try:
                            os.killpg(process.pid, number)
                        except ProcessLookupError:
                            pass
                        try:
                            process.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            continue
                except Exception as exc:
                    error(exc)
                cleanup_failed = False
                try:
                    capture()
                except Exception as exc:
                    error(exc)
                    cleanup_failed = True
                try:
                    for cid, running in self.inspect(tag, job['container_ids']):
                        if running:
                            docker('stop', '--time', '2', cid)
                    survivors = [cid for cid, running in self.inspect(tag, job['container_ids']) if running]
                    if survivors:
                        raise RuntimeError(f'Owned containers still running: {survivors}')
                except Exception as exc:
                    error(exc)
                    cleanup_failed = True
                self.update(job, status='cleanup_failed' if cleanup_failed else 'cleaned')

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        try:
            yield process
        finally:
            finished.set()
            watcher.join()
            for stream in (process.stdout, process.stderr, process.stdin):
                if stream is not None:
                    stream.close()
        if job['errors']:
            raise RuntimeError(f'Container supervision failed; see {self.path}')


def check_services():
    for name in ('lemon-q4-media-window.service', 'lemon-model-entrypoint-transaction.service'):
        state = subprocess.run(['systemctl', '--user', 'is-active', name], text=True,
                               capture_output=True, timeout=10).stdout.strip()
        if state in ('active', 'activating', 'deactivating'):
            raise RuntimeError(f'{name} is {state}; wait without changing production')


def records(path):
    return [json.loads(line[len(PREFIX):]) for line in path.read_text().splitlines() if line.startswith(PREFIX)]


def check(base, name, args, control):
    with (base / (name + '.jsonl')).open('w') as out, (base / (name + '.log')).open('w') as err:
        with control.process(args, 'qwen4', name, timeout=600, stdout=out, stderr=err) as process:
            code = process.wait()
        if control.cancelled.is_set():
            raise InterruptedError('Campaign cancelled during prechecks')
        if code:
            raise subprocess.CalledProcessError(code, args)
    return records(base / (name + '.jsonl'))


def summarize(rows):
    passed = sum(row['status'] == 'passed' for row in rows)
    completed = sum(row['status'] in ('passed', 'failed') for row in rows)
    return {'n': len(rows), 'passed': passed, 'pass@1': passed / len(rows),
            'ungraded': sum(row.get('reward') is None for row in rows),
            'completed_conversations': completed,
            'timeouts': sum(row['status'] == 'timeout' for row in rows),
            'tasks': rows, 'task_ids': [row['task_id'] for row in rows],
            'denominator_policy': 'All six frozen tasks. Bounded end-to-end success includes timeouts/errors; these are separately classified and are not evidence of completed-task quality.'}


def run_lane(profile, run, manifest, update, control):
    model = manifest['model']['model']
    rows = [dict(index=i, domain=t['domain'], task_id=t['id'], status='pending', reward=None)
            for i, t in enumerate(PROFILE['tasks'])]
    started = time.monotonic()
    save(run / 'summary.json', summarize(rows))
    code = None
    failure = None
    try:
        with (run / 'stderr.log').open('w') as error, (run / 'events.jsonl').open('w') as events:
            with control.process(['evals.tau.worker', 'lane', '--model', model], profile,
                                 'lane-' + profile, timeout=3900, stdout=subprocess.PIPE,
                                 stderr=error, text=True) as process:
                for line in process.stdout:
                    if not line.startswith(PREFIX):
                        continue
                    record = json.loads(line[len(PREFIX):])
                    record['received_utc'] = now()
                    events.write(json.dumps(record) + '\n')
                    events.flush()
                    i = record.get('index')
                    if i is not None:
                        row = rows[i]
                        kind = record['kind']
                        if kind == 'task_started': row['status'] = 'running'
                        elif kind in ('task_timeout', 'not_started'):
                            row.update(status='timeout' if kind == 'task_timeout' else 'not_started', reason=record['reason'])
                        elif kind == 'worker_error': row.update(status='error', error=record['error'],
                            bounded_end_to_end_reward=record.get('bounded_end_to_end_reward', 0))
                        elif kind == 'task_process_exit' and record['returncode'] and row['status'] == 'running':
                            row.update(status='error', returncode=record['returncode'])
                        elif kind in ('ungraded_simulation', 'task_result'):
                            sim = record['simulation']
                            save(run / f'task-{i:02d}-{kind}.json', record)
                            row.update(termination_reason=sim['termination_reason'],
                                       agent_calls=record['agent_calls'], agent_usage=record['agent_usage'])
                            if kind == 'task_result':
                                reward = sim['reward_info']['reward']
                                reason = sim['termination_reason']
                                status = ('passed' if reward == 1 else 'failed') if reason in ('user_stop', 'agent_stop') else ('timeout' if reason == 'timeout' else 'error')
                                row.update(status=status, reward=reward, reward_info=sim['reward_info'],
                                           elapsed_seconds=record['elapsed_seconds'])
                        save(run / 'summary.json', summarize(rows))
                        update(profile, summarize(rows))
                code = process.wait(timeout=10)
    except Exception as exc:
        failure = f'{type(exc).__name__}: {exc}'
    unfinished = any(row['status'] in ('running', 'pending') for row in rows)
    for row in rows:
        if row['status'] == 'running': row.update(status='error', error=failure or 'Worker ended without a final result')
        elif row['status'] == 'pending': row.update(status='not_started', reason='lane_interrupted')
    summary = summarize(rows)
    summary['duration_s'] = time.monotonic()-started
    summary['run_status'] = 'completed' if code == 0 and not failure and not unfinished and not control.cancelled.is_set() else 'interrupted'
    if failure:
        summary['controller_error'] = failure
    save(run / 'summary.json', summary)
    manifest.update(status=summary['run_status'], exit_code=code,
                    duration_s=summary['duration_s'], completed_utc=now(), ownership_path=str(control.path))
    save(run / 'manifest.json', manifest)
    update(profile, summary)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign', type=Path, required=True)
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--deadline-utc', help='Absolute ISO8601 deadline, including Z or a UTC offset; includes prechecks.')
    args = p.parse_args(argv)
    base = args.campaign.resolve()
    base.mkdir(parents=True, exist_ok=True)
    deadline = datetime.fromisoformat(args.deadline_utc.replace('Z', '+00:00')) if args.deadline_utc else None
    if deadline is not None and deadline.utcoffset() is None:
        p.error('--deadline-utc must include a timezone')
    control = RunControl(base, deadline)
    with control.signals():
        try:
            return campaign(base, args.check_only, control)
        except InterruptedError:
            return 128 + control.signal_number if control.signal_number else 124


def campaign(base, check_only, control):
    check_services()
    check(base, 'adapter-tests', ['unittest', 'tests.test_tau_adapter', 'tests.test_tau_hour', 'tests.test_tau_context', '-v'], control)
    validation = check(base, 'validation', ['evals.tau.worker', 'validate'], control)
    proofs = check(base, 'preflight', ['evals.tau.worker', 'preflight'], control)
    save(base / 'readiness.json', {'validated_utc': now(), 'validation': validation, 'preflight': proofs})
    if check_only:
        print(json.dumps({'ready': True, 'campaign': str(base)}))
        return 0
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip():
        raise ValueError('Commit tested source before running models')
    check_services()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    recipe = dict(PROFILE, suite='tau-hour', engine='tau-native', limit=6, canonical=False,
                  task_pins=validation, context_mode='auto-clear-with-deployment-tokenizer',
                  native_transport_retries=3)
    state = dict(status='running', created_utc=now(), updated_utc=now(), checkout=str(ROOT),
                 revision=revision, models=['qwen35', 'qwen4'], suites=[], ownership_path=str(control.path))
    runs = []
    for profile in state['models']:
        run = ROOT / 'evals/runs/tau-hour' / profile / stamp
        model = suite.model_config(profile)
        manifest = dict(created_utc=now(), status='running', git_commit=revision, dirty=False,
            recipe=recipe, recipe_hash=suite.digest(recipe),
            model={k: model[k] for k in ('profile', 'model', 'provider', 'base_url')},
            preflight=next(r['proof'] for r in proofs if r.get('profile') == profile))
        save(run / 'manifest.json', manifest)
        state['suites'].append(dict(suite='tau-hour', model=profile, status='running', run_dir=str(run)))
        runs.append((profile, run, manifest))
    save(base / 'campaign.json', state)
    lock = threading.Lock()
    def update(profile, summary):
        with lock:
            state['updated_utc'] = now()
            next(s for s in state['suites'] if s['model'] == profile)['summary'] = summary
            save(base / 'campaign.json', state)
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = {profile: pool.submit(run_lane, profile, run, manifest, update, control) for profile, run, manifest in runs}
        results = {profile: future.result() for profile, future in pending.items()}
    completed = all(v['run_status'] == 'completed' for v in results.values())
    state.update(status='completed' if completed else 'interrupted', updated_utc=now())
    for item in state['suites']: item['status'] = results[item['model']]['run_status']
    save(base / 'campaign.json', state)
    save(base / 'comparison.json', {'created_utc': now(), 'git_commit': revision, 'recipe': recipe,
        'recipe_hash': suite.digest(recipe), 'results': results,
        'comparison_limits': ['Six selected English tasks, one trial, not an official full benchmark score.',
            'Qwen 3.5 CPU versus Qwen 4 GPU deployment; latency and timeouts confound model quality.',
            'No score for Claude Code or Codex products is inferred.']})
    print(json.dumps({'completed': completed, 'results': {k: (v['passed'], v['n']) for k, v in results.items()}}))
    return (128 + control.signal_number if control.signal_number else
            124 if control.stop_reason == 'absolute_deadline' else 0 if completed else 1)


if __name__ == '__main__':
    raise SystemExit(main())
