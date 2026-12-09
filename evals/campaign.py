# AI_OWNED
"""Run a resumable, serial full-suite campaign without changing serving services."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone

from . import suite

ORDER = ['humaneval', 'agent-smoke', 'webqa', 'realworldqa', 'mbpp', 'mathvista',
         'mmmu-pro', 'charxiv', 'ocrbench-v2', 'tvbench', 'video-mme-v2',
         'livecodebench', 'bigcodebench-hard', 'terminal-bench-2', 'gaia',
         'swe-bench-verified', 'swe-bench-pro', 'bfcl-v4', 'lvbench', 'terminal-bench-4']


def now():
    return datetime.now(timezone.utc).isoformat()


def verify_checkout(checkout, revision):
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=checkout, text=True).strip()
    dirty = subprocess.check_output(['git', 'status', '--porcelain'], cwd=checkout, text=True).strip()
    if head != revision or dirty:
        raise ValueError('Benchmark checkout changed; restore a clean pinned checkout before resuming')


def write_state(path, state):
    state['updated_utc'] = now()
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(state, indent=2) + '\n')
    temporary.replace(path)
    rows = ['# Benchmark campaign', '', f"Model: `{state['requested_model']}`; status: **{state['status']}**.",
            f"\nCode revision: `{state['revision']}`. Full configured splits, concurrency 1.",
            '\n| Suite | Status | Detail |', '|---|---|---|']
    for item in state['suites']:
        detail = item.get('reason', item.get('run_dir', '')).replace('|', '/')
        rows.append(f"| {item['suite']} | {item['status']} | {detail} |")
    path.with_suffix('.md').write_text('\n'.join(rows) + '\n')


def blocker(name, checkout, environ=None):
    env = os.environ if environ is None else environ
    spec = suite.SUITES[name]
    if spec['engine'] == 'reference':
        return 'Reference only: ' + spec['notes']
    if spec.get('requires_gpu_tasks'):
        return 'Needs separately provisioned task GPUs; production GPU is not assigned to tasks'
    if name == 'bfcl-v4' and not env.get('SERPAPI_API_KEY'):
        return 'Missing SERPAPI_API_KEY for the full web-search categories'
    if name == 'charxiv' and not env.get('OPENAI_API_KEY'):
        return 'Missing OPENAI_API_KEY for the recorded judge'
    if name == 'lvbench' and not any((checkout / 'evals/data/cache/datasets/lvbench/videos').glob('*.mp4')):
        return 'Full LVBench videos have not been prepared'
    if name in ('gaia', 'webqa') and not (env.get('BRAVE_SEARCH_API_KEY') or env.get('PARALLEL_SEARCH_API_KEY')):
        return 'Missing search-provider credentials'
    return None


def process_stamp(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def container_running(container):
    if not container:
        return False
    result = subprocess.run(['docker', 'inspect', '--format', '{{.State.Running}}', container],
                            capture_output=True, text=True)
    return result.returncode == 0 and result.stdout.strip() == 'true'


def resource_blocker(checkout, reserve_gib):
    free = shutil.disk_usage(checkout).free / 1024**3
    if free < reserve_gib:
        return f'Storage reserve reached: {free:.1f} GiB free, {reserve_gib} GiB required'
    result = subprocess.run(['systemctl', '--user', 'is-active', 'lemon-q4-media-window.service'],
                            capture_output=True, text=True)
    if result.stdout.strip() in ('active', 'activating', 'deactivating'):
        return 'GPU qualification is active; benchmark stopped without changing services'
    return None


def terminate_group(process):
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGINT)
    try:
        process.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=30)


def interrupt_adopted(adopted):
    if adopted.get('process_stamp') and process_stamp(adopted['pid']) == adopted['process_stamp']:
        if os.getpgid(adopted['pid']) == adopted['process_group']:
            os.killpg(adopted['process_group'], signal.SIGINT)
    if container_running(adopted.get('container')):
        subprocess.run(['docker', 'stop', '--time', '60', adopted['container']],
                       stdout=subprocess.DEVNULL, check=False)


def interrupted(*_):
    raise KeyboardInterrupt()


def finish(item, manifest):
    data = json.loads(manifest.read_text())
    item.update(status=data['status'], run_dir=str(manifest.parent))
    summary = manifest.with_name('summary.json')
    if summary.exists():
        result = json.loads(summary.read_text())
        item['summary'] = {k: result[k] for k in ('n', 'passed', 'pass@1', 'ungraded', 'upstream_reports', 'summary') if k in result}
        if result.get('ungraded') and item['status'] == 'completed':
            item['status'] = 'completed_with_ungraded'
    elif item['status'] == 'completed':
        item.update(status='failed', reason='Run ended without its structured summary')
    return item['status']


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkout', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', choices=suite.MODELS, default='qwen35')
    parser.add_argument('--reserve-gib', type=int, default=20)
    parser.add_argument('--adopt-run', type=Path)
    parser.add_argument('--adopt-pid', type=int)
    parser.add_argument('--adopt-container', default='')
    parser.add_argument('--block', action='append', default=[], metavar='SUITE=REASON')
    parser.add_argument('--clear-block', action='append', default=[], choices=suite.SUITES)
    parser.add_argument('--retry-failed', action='store_true')
    parser.add_argument('--plan', action='store_true')
    args = parser.parse_args(argv)
    checkout, output = args.checkout.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'campaign.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_campaign(args, checkout, output)


def run_campaign(args, checkout, output):
    state_path = output / 'campaign.json'
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=checkout, text=True).strip()
    model = suite.model_config(args.model)
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if (state['revision'], state['model'], state['requested_model']) != (revision, args.model, model['model']):
            raise ValueError('Resume must use the same code revision and model profile')
    else:
        names = ORDER + [n for n in suite.SUITES if n not in ORDER]
        state = {'created_utc': now(), 'revision': revision, 'checkout': str(checkout),
                 'model': args.model, 'requested_model': model['model'], 'limit': 0,
                 'concurrency': 1, 'status': 'planned',
                 'suites': [{'suite': n, 'status': 'queued'} for n in names]}
        if args.adopt_run:
            manifest = args.adopt_run.resolve() / 'manifest.json'
            data = json.loads(manifest.read_text())
            if (data['git_commit'], data['model']['profile'], data['recipe']['limit']) != (revision, args.model, 0):
                raise ValueError('Adopted run must be a full run of the same model and revision')
            item = next(x for x in state['suites'] if x['suite'] == data['recipe']['suite'])
            item['adopt'] = {'manifest': str(manifest), 'pid': args.adopt_pid,
                             'process_stamp': process_stamp(args.adopt_pid),
                             'process_group': os.getpgid(args.adopt_pid),
                             'container': args.adopt_container}
    verify_checkout(checkout, revision)
    explicit = state.setdefault('explicit_blockers', {})
    for name in args.clear_block:
        explicit.pop(name, None)
    for value in args.block:
        name, separator, reason = value.partition('=')
        if not separator or name not in suite.SUITES or not reason:
            raise ValueError('--block requires a known SUITE=REASON')
        explicit[name] = reason
    for item in state['suites']:
        if item['status'] == 'completed' or (item['status'] in ('failed', 'completed_with_ungraded') and not args.retry_failed):
            continue
        reason = explicit.get(item['suite']) or blocker(item['suite'], checkout)
        item.update(status='blocked' if reason else 'queued')
        if reason:
            item['reason'] = reason
        else:
            item.pop('reason', None)
    write_state(state_path, state)
    if args.plan:
        print(state_path)
        return 0
    signal.signal(signal.SIGTERM, interrupted)
    state['status'] = 'running'
    process = None
    adopted = None
    try:
        for item in state['suites']:
            if item['status'] != 'queued':
                continue
            if item.get('adopt'):
                adopted = item['adopt']
                manifest = Path(adopted['manifest'])
                item.update(status='running', run_dir=str(manifest.parent))
                while json.loads(manifest.read_text())['status'] == 'running':
                    reason = resource_blocker(checkout, args.reserve_gib)
                    if reason:
                        interrupt_adopted(adopted)
                        state.update(status='blocked_resources', reason=reason)
                        item.update(status='interrupted', reason=reason)
                        break
                    alive = adopted['process_stamp'] is not None and process_stamp(adopted['pid']) == adopted['process_stamp']
                    if not alive and not container_running(adopted['container']):
                        item['reason'] = 'Previous process ended without a final manifest; retrying full suite'
                        break
                    write_state(state_path, state)
                    time.sleep(10)
                else:
                    status = finish(item, manifest)
                    write_state(state_path, state)
                    adopted = None
                    if status == 'completed' or (status in ('failed', 'completed_with_ungraded') and not args.retry_failed):
                        continue
                adopted = None
                if state['status'] == 'blocked_resources':
                    break
                item.pop('adopt', None)
            reason = resource_blocker(checkout, args.reserve_gib)
            if reason:
                state.update(status='blocked_resources', reason=reason)
                break
            verify_checkout(checkout, revision)
            state['preflight'] = suite.preflight(model)
            before = set((checkout / 'evals/runs' / item['suite'] / args.model).glob('*/manifest.json'))
            command = [sys.executable, '-m', 'evals.suite', 'run', item['suite'], '--model', args.model,
                       '--limit', '0', '--concurrency', '1']
            item.update(status='running', started_utc=now())
            write_state(state_path, state)
            with (output / f"{item['suite']}.log").open('a') as log:
                process = subprocess.Popen(command, cwd=checkout, stdout=log, stderr=log, start_new_session=True)
                while process.poll() is None:
                    reason = resource_blocker(checkout, args.reserve_gib)
                    if reason:
                        terminate_group(process)
                        state.update(status='blocked_resources', reason=reason)
                        item.update(status='interrupted', reason=reason)
                        break
                    write_state(state_path, state)
                    time.sleep(10)
            after = set((checkout / 'evals/runs' / item['suite'] / args.model).glob('*/manifest.json')) - before
            if len(after) == 1:
                finish(item, after.pop())
                if process.returncode and item['status'] == 'completed':
                    item.update(status='failed', reason=f'Runner exited {process.returncode}; inspect campaign log')
            elif item['status'] == 'running':
                item.update(status='failed', reason=f'Runner exited {process.returncode}; inspect campaign log')
            process = None
            write_state(state_path, state)
            if state['status'] == 'blocked_resources':
                break
        else:
            state['status'] = 'finished' if all(x['status'] == 'completed' for x in state['suites']) else 'finished_with_blockers_or_failures'
    except KeyboardInterrupt:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if process:
            terminate_group(process)
        if adopted:
            interrupt_adopted(adopted)
        state['status'] = 'interrupted'
    except Exception as exc:
        if process:
            terminate_group(process)
        state.update(status='blocked', reason=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        write_state(state_path, state)
    print(state_path)
    return 0 if state['status'] in ('finished', 'finished_with_blockers_or_failures') else 2


if __name__ == '__main__':
    raise SystemExit(main())
