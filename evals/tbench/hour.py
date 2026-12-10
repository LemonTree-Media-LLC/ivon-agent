# AI_OWNED
"""Run a frozen, oracle-validated terminal subset against two models within an hour.

Host orchestration only. Harbor runs agents and verifiers in task containers.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from evals import suite


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2) + '\n')
    temp.replace(path)


def validate_selection(selection):
    names = selection['task_names']
    if len(names) != 6 or len(set(names)) != 6:
        raise ValueError('The one-hour profile requires six distinct frozen tasks')
    for task in selection['tasks']:
        root = Path(task['path'])
        actual = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in root.rglob('*') if p.is_file()}
        if actual != task['file_sha256_frozen']:
            raise ValueError('Frozen task changed: ' + task['name'])
    if set(names) != {t['name'] for t in selection['tasks']}:
        raise ValueError('Task manifest membership mismatch')


def trial_rows(job, names):
    found = {}
    for path in sorted(job.glob('*/result.json')):
        try:
            d = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue  # Harbor may still be writing this trial's result.
        name = d.get('task_name', '').rsplit('/', 1)[-1]
        if name not in names or name in found:
            raise ValueError('Unexpected or duplicate task result: ' + name)
        ap = path.parent / 'agent/result.json'
        agent_status = 'missing'
        agent = {}
        if ap.exists():
            try:
                agent = json.loads(ap.read_text())
                if not isinstance(agent, dict):
                    raise ValueError('Expected an agent result object')
                agent_status = 'complete'
            except (ValueError, OSError):
                agent = {}
                agent_status = 'empty_or_partial'
        reward = ((d.get('verifier_result') or {}).get('rewards') or {}).get('reward')
        valid = d.get('reward_valid', True) and isinstance(reward, (float, int))
        error = (d.get('exception_info') or {}).get('exception_type', '')
        status = 'passed' if valid and reward == 1 else 'failed' if valid else 'ungraded'
        if 'AgentTimeout' in error:
            status = 'agent_timeout' if status != 'passed' else status
        answer = str(agent.get('answer', ''))
        diagnostic = ('context_limit' if 'too large for the model' in answer or
                      'maximum context length' in answer else agent.get('stop_reason') or error or None)
        elapsed = None
        if d.get('started_at') and d.get('finished_at'):
            elapsed = (datetime.fromisoformat(d['finished_at']) - datetime.fromisoformat(d['started_at'])).total_seconds()
        execution = d.get('agent_execution') or {}
        agent_seconds = None
        if execution.get('started_at') and execution.get('finished_at'):
            agent_seconds = (datetime.fromisoformat(execution['finished_at']) - datetime.fromisoformat(execution['started_at'])).total_seconds()
        found[name] = {'task': name, 'status': status, 'reward': reward, 'reward_valid': bool(valid),
                       'diagnostic': diagnostic, 'total_seconds': elapsed, 'agent_seconds': agent_seconds,
                       'steps': agent.get('steps'), 'usage': agent.get('usage'),
                       'agent_result_status': agent_status,
                       'tool_calls': agent.get('tool_calls'), 'error': answer if agent.get('stop_reason') == 'error' else error,
                       'result_path': str(path), 'agent_result_path': str(ap) if ap.exists() else None}
    return [found.get(n, {'task': n, 'status': 'unfinished', 'reward': None, 'reward_valid': False}) for n in names]


def require_oracle(job, names):
    rows = trial_rows(job, names)
    if any(row['status'] != 'passed' for row in rows):
        raise ValueError('Oracle must pass every frozen task before model execution')
    return rows


def summarize(rows):
    passed = sum(r['status'] == 'passed' for r in rows)
    return {'n': len(rows), 'passed': passed, 'pass@1': passed / len(rows),
            'ungraded': sum(not r['reward_valid'] for r in rows),
            'counts': dict(Counter(r['status'] for r in rows)), 'tasks': rows,
            'denominator_policy': 'All six preselected tasks; unfinished and ungraded tasks are disclosed, never removed.'}


def cleanup(run):
    records = []
    for trial in (run / 'harbor/job').glob('*'):
        if not trial.is_dir() or not (trial / 'config.json').exists():
            continue
        project = trial.name.lower() + '__env'
        ids = subprocess.check_output(['docker', 'ps', '-q', '--filter',
              'label=com.docker.compose.project=' + project], text=True, timeout=10).split()
        for cid in ids:
            info = json.loads(subprocess.check_output(['docker', 'inspect', cid], text=True, timeout=10))[0]
            labels = info['Config'].get('Labels', {})
            if labels.get('com.docker.compose.project') != project:
                raise RuntimeError('Container ownership changed')
            if labels.get('com.docker.compose.service') == 'main':
                target = run / 'interrupted-container-evidence' / trial.name
                target.mkdir(parents=True, exist_ok=True)
                subprocess.run(['docker', 'cp', cid + ':/logs/agent', str(target)],
                               capture_output=True, timeout=15)
            stopped = subprocess.run(['docker', 'stop', '--timeout', '3', cid], capture_output=True, timeout=10)
            records.append({'container': cid, 'project': project, 'stop_returncode': stopped.returncode})
    return records


def stop_process(process):
    for sig, seconds in ((signal.SIGINT, 10), (signal.SIGTERM, 5), (signal.SIGKILL, 5)):
        if process.poll() is not None:
            return
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--oracle-job', type=Path, required=True)
    parser.add_argument('--harbor', type=Path, required=True)
    parser.add_argument('--models', nargs=2, default=['qwen35', 'qwen4'])
    parser.add_argument('--wall-seconds', type=int, default=3600)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args(argv)
    if not 120 <= args.wall_seconds <= 3600:
        parser.error('--wall-seconds must be between 120 and 3600')
    if len(set(args.models)) != 2:
        parser.error('Select two distinct model profiles')
    base = args.campaign.resolve()
    selection = json.loads((base / 'selection.json').read_text())
    validate_selection(selection)
    oracle = require_oracle(args.oracle_job, selection['task_names'])
    if args.validate_only:
        print(json.dumps({'validated': True, 'tasks': selection['task_names'], 'oracle_passed': len(oracle)}))
        return 0
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    created = now()
    start = time.monotonic()
    execution_deadline = start + args.wall_seconds - 90
    interrupted = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda signum, frame: interrupted.append('signal_' + str(signum)))
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=suite.ROOT, text=True).strip()
    dirty = subprocess.check_output(['git', 'status', '--porcelain'], cwd=suite.ROOT, text=True).strip()
    if dirty:
        raise ValueError('Commit the tested code before launching a benchmark')
    state = {'created_utc': created, 'updated_utc': now(), 'status': 'preflight',
             'checkout': str(suite.ROOT), 'revision': revision, 'models': args.models,
             'wall_seconds': args.wall_seconds, 'subset_sha256': selection['subset_sha256'],
             'task_names': selection['task_names'], 'suites': []}
    runs, processes, logs = [], [], []
    reason = None
    try:
        proofs = {m: suite.preflight(suite.model_config(m)) for m in args.models}
        save(base / 'preflight.json', proofs)
        for model in args.models:
            p = suite.model_config(model)
            run = suite.HOME / 'runs/terminal-hour' / model / stamp
            run.mkdir(parents=True)
            recipe = {'suite': 'terminal-hour', 'engine': 'harbor', 'suite_version': 'tb2.1-short6-v1',
                      'limit': 6, 'canonical': False, 'concurrency': 1, 'samples': 1,
                      'max_steps': 60, 'max_output_tokens': 2048, 'context_window_tokens': 32768,
                      'context_mode': 'auto-clear', 'thinking': True, 'temperature': 0.6, 'seed': 0,
                      'task_names': selection['task_names'], 'subset_sha256': selection['subset_sha256'],
                      'upstream_commit': selection['upstream_commit'], 'timeouts': selection['timeouts'],
                      'harbor_adapter_sha256': hashlib.sha256(args.harbor.read_bytes()).hexdigest(),
                      'scope': 'custom six-task capped subset; not a full leaderboard score'}
            manifest = {'created_utc': created, 'git_commit': revision, 'dirty': False, 'status': 'running',
                        'model': {k: p[k] for k in ('profile', 'provider', 'model', 'base_url')},
                        'preflight': proofs[model], 'recipe': recipe, 'recipe_hash': suite.digest(recipe)}
            save(run / 'manifest.json', manifest)
            config = {'schema_version': 1, 'job_name': 'job', 'jobs_dir': str(run / 'harbor'),
                      'n_concurrent_trials': 1, 'n_samples': 1, 'retry': {'max_retries': 0},
                      'agents': [{'import_path': 'evals.tbench.agent:AgentLoop',
                                  'model_name': p['provider'] + '/' + p['model'],
                                  'override_timeout_sec': 180, 'override_setup_timeout_sec': 180,
                                  'kwargs': {'max_steps': 60}}],
                      'datasets': [{'path': selection['task_directory']}],
                      'verifier': {'override_timeout_sec': 120}, 'environment': {'type': 'docker', 'delete': True}}
            save(run / 'harbor-config.json', config)
            env = suite.model_environment(p)
            env.update(MAX_OUTPUT_TOKENS='2048', CONTEXT_WINDOW_TOKENS='32768')
            log = (run / 'stderr.log').open('w')
            logs.append(log)
            process = subprocess.Popen([str(args.harbor), 'run', '-c', str(run / 'harbor-config.json'),
                                        '-o', str(run / 'harbor')], cwd=suite.ROOT, env=env,
                                       stdout=log, stderr=log, start_new_session=True)
            runs.append((model, run, manifest))
            processes.append(process)
            state['suites'].append({'suite': 'terminal-hour', 'model': model, 'status': 'running', 'run_dir': str(run)})
        state['status'] = 'running'
        while any(p.poll() is None for p in processes):
            if interrupted:
                reason = interrupted[0]
            elif time.monotonic() >= execution_deadline:
                reason = 'wall_deadline'
            elif shutil.disk_usage(base).free < 20 * 1024**3:
                reason = 'storage_reserve'
            for unit in ('lemon-q4-media-window.service', 'lemon-model-entrypoint-transaction.service'):
                active = subprocess.run(['systemctl', '--user', 'is-active', unit], capture_output=True, text=True).stdout.strip()
                if active in ('active', 'activating', 'deactivating'):
                    reason = 'deployment_or_qualification_active'
            if reason:
                break
            state['updated_utc'] = now()
            state['progress'] = {m: summarize(trial_rows(r / 'harbor/job', selection['task_names'])) for m, r, _ in runs}
            save(base / 'campaign.json', state)
            time.sleep(3)
    except Exception as exc:
        reason = type(exc).__name__ + ': ' + str(exc)
    finally:
        for process in processes:
            stop_process(process)
        for log in logs:
            log.close()
        cleanup_rows = []
        for model, run, manifest in runs:
            try:
                cleanup_rows += cleanup(run)
            except Exception as exc:
                reason = reason or ('cleanup_error: ' + str(exc))
            rows = trial_rows(run / 'harbor/job', selection['task_names'])
            summary = summarize(rows)
            save(run / 'summary.json', summary)
            completed = all(r['status'] != 'unfinished' for r in rows)
            manifest.update(status='completed' if completed else 'interrupted', error=reason,
                            duration_s=round(time.monotonic() - start, 2))
            save(run / 'manifest.json', manifest)
            for entry in state['suites']:
                if entry['model'] == model:
                    entry['status'] = manifest['status']
        save(base / 'owned-container-cleanup.json', cleanup_rows)
        complete = not reason and len(runs) == 2 and all(e['status'] == 'completed' for e in state['suites'])
        state.update(status='completed' if complete else 'interrupted',
                     reason=reason, updated_utc=now(), duration_s=round(time.monotonic() - start, 2))
        state['results'] = {m: json.loads((r / 'summary.json').read_text()) for m, r, _ in runs}
        save(base / 'campaign.json', state)
        save(base / 'comparison.json', state)
        lines = ['# One-hour terminal comparison', '', f'Status: {state["status"]}.', '',
                 'Custom Terminal-Bench 2.1 six-task subset, 180 seconds per agent attempt. One attempt per model.', '',
                 '| Model | Passed / selected | Ungraded |', '| --- | ---: | ---: |']
        for model, result in state['results'].items():
            lines.append(f'| {model} | {result["passed"]}/{result["n"]} | {result["ungraded"]} |')
        lines += ['', 'See comparison.json for every task, timeout, diagnostic, and artifact path.', '',
                  'Qwen 3.5 and Qwen 4 use their current live deployments. Hardware and quantization differ; this is not an isolated model-speed comparison.',
                  'The context guard preserves task history and stops oversized requests; it does not summarize within a task.']
        (base / 'comparison.md').write_text('\n'.join(lines) + '\n')
    return 0 if state['status'] == 'completed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
