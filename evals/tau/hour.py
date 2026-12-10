# AI_OWNED
"""Host orchestration only: run.sh owns every agent/test container."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import threading
import time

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


def check_services():
    for name in ('lemon-q4-media-window.service', 'lemon-model-entrypoint-transaction.service'):
        state = subprocess.run(['systemctl', '--user', 'is-active', name], text=True,
                               capture_output=True, timeout=10).stdout.strip()
        if state in ('active', 'activating', 'deactivating'):
            raise RuntimeError(f'{name} is {state}; wait without changing production')


def records(path):
    return [json.loads(line[len(PREFIX):]) for line in path.read_text().splitlines() if line.startswith(PREFIX)]


def check(base, name, args):
    command, env = launcher(args)
    with (base / (name + '.jsonl')).open('w') as out, (base / (name + '.log')).open('w') as err:
        subprocess.run(command, cwd=ROOT, env=env, stdout=out, stderr=err, check=True, timeout=600)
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


def run_lane(profile, run, manifest, update):
    model = manifest['model']['model']
    rows = [dict(index=i, domain=t['domain'], task_id=t['id'], status='pending', reward=None)
            for i, t in enumerate(PROFILE['tasks'])]
    command, env = launcher(['evals.tau.worker', 'lane', '--model', model], profile)
    started = time.monotonic()
    save(run / 'summary.json', summarize(rows))
    with (run / 'stderr.log').open('w') as error, (run / 'events.jsonl').open('w') as events:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                   stderr=error, text=True)
        def stop():
            if process.poll() is None:
                process.terminate()
        timer = threading.Timer(3900, stop)
        timer.start()
        try:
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
        finally:
            timer.cancel()
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)
    for row in rows:
        if row['status'] == 'running': row.update(status='error', error='Worker ended without a final result')
    summary = summarize(rows)
    summary['duration_s'] = time.monotonic()-started
    save(run / 'summary.json', summary)
    manifest.update(status='completed' if code == 0 else 'interrupted', exit_code=code,
                    duration_s=summary['duration_s'], completed_utc=now())
    save(run / 'manifest.json', manifest)
    update(profile, summary)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign', type=Path, required=True)
    p.add_argument('--check-only', action='store_true')
    args = p.parse_args(argv)
    base = args.campaign.resolve()
    base.mkdir(parents=True, exist_ok=True)
    check_services()
    check(base, 'adapter-tests', ['unittest', 'tests.test_tau_adapter', '-v'])
    validation = check(base, 'validation', ['evals.tau.worker', 'validate'])
    proofs = check(base, 'preflight', ['evals.tau.worker', 'preflight'])
    save(base / 'readiness.json', {'validated_utc': now(), 'validation': validation, 'preflight': proofs})
    if args.check_only:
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
                 revision=revision, models=['qwen35', 'qwen4'], suites=[])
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
        pending = {profile: pool.submit(run_lane, profile, run, manifest, update) for profile, run, manifest in runs}
        results = {profile: future.result() for profile, future in pending.items()}
    state.update(status='completed', updated_utc=now())
    for item in state['suites']: item['status'] = 'completed'
    save(base / 'campaign.json', state)
    save(base / 'comparison.json', {'created_utc': now(), 'git_commit': revision, 'recipe': recipe,
        'recipe_hash': suite.digest(recipe), 'results': results,
        'comparison_limits': ['Six selected English tasks, one trial, not an official full benchmark score.',
            'Qwen 3.5 CPU versus Qwen 4 GPU deployment; latency and timeouts confound model quality.',
            'No score for Claude Code or Codex products is inferred.']})
    print(json.dumps({'completed': True, 'results': {k: (v['passed'], v['n']) for k, v in results.items()}}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
