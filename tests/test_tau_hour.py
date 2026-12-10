# AI_OWNED
"""Real controller processes/signals with a Docker CLI boundary double.

No Docker socket, model endpoint or credentials are needed in the test container.
The double models Docker's listing/inspect distinction and persistent containers.
"""
import hashlib
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from evals.tau import hour


class Docker:
    def __init__(self, control):
        self.control = control
        self.containers = {}
        self.stopped = []
        self.fail_stop = False
        self.fail_inspect = False
        self.fail_later_listing = False
        self.listings = 0

    def __call__(self, *args):
        if args[0] == 'ps':
            self.listings += 1
            if self.fail_later_listing and self.listings > 1:
                raise subprocess.CalledProcessError(1, ['docker', *args], stderr='Listing unavailable')
            lines = []
            for job in list(self.control.jobs.values()):
                tag = job['image']
                cid = hashlib.sha256(tag.encode()).hexdigest()
                self.containers.setdefault(cid, [tag, True])
                lines.append(f'{cid} {tag}')
                # A listing is not authority: inspection reveals unrelated ownership.
                foreign = hashlib.sha256((tag + '-foreign').encode()).hexdigest()
                self.containers.setdefault(foreign, ['production:keep', True])
                lines.append(f'{foreign} {tag}')
            return '\n'.join(lines)
        if args[0] == 'inspect':
            if self.fail_inspect:
                raise subprocess.CalledProcessError(1, ['docker', *args], stderr='Cannot connect to Docker daemon')
            cid = args[-1]
            tag, running = self.containers[cid]
            return f'{cid} {tag} {str(running).lower()}'
        if args[0] == 'stop':
            cid = args[-1]
            if self.fail_stop:
                raise subprocess.CalledProcessError(1, ['docker', *args])
            self.stopped.append(cid)
            self.containers[cid][1] = False
            return cid
        raise AssertionError(args)


class TauHourCleanupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.control = hour.RunControl(self.base)
        self.docker = Docker(self.control)
        p = patch.object(hour, 'docker', self.docker)
        p.start()
        self.addCleanup(p.stop)

    def launch(self, code):
        return patch.object(hour, 'launcher', return_value=(
            [sys.executable, '-u', '-c', code], dict(os.environ)))

    def assert_owned_cleanup(self):
        self.assertTrue(self.docker.stopped)
        for cid, (tag, running) in self.docker.containers.items():
            if tag == 'production:keep':
                self.assertTrue(running)
                self.assertNotIn(cid, self.docker.stopped)
            else:
                self.assertFalse(running)
                self.assertIn(cid, self.docker.stopped)
        saved = json.loads(self.control.path.read_text())
        for job in saved['jobs'].values():
            self.assertEqual(job['status'], 'cleaned')
            self.assertEqual(len(job['container_ids']), 1)
            self.assertIn(job['container_ids'][0], self.docker.stopped)

    def test_timeout_stops_exact_owned_container_and_launcher(self):
        with self.launch('import time; time.sleep(30)'):
            with self.control.process([], 'qwen4', 'timeout', timeout=0.05,
                                      stdout=subprocess.DEVNULL) as proc:
                self.assertNotEqual(proc.wait(timeout=5), 0)
        self.assert_owned_cleanup()
        self.assertEqual(self.control.jobs['timeout']['reason'], 'timeout')

    def test_consumer_exception_still_cleans_owned_container(self):
        with self.launch('import time; time.sleep(30)'):
            with self.assertRaisesRegex(ValueError, 'partial record'):
                with self.control.process([], 'qwen4', 'parse', timeout=30) as proc:
                    raise ValueError('partial record')
        self.assertIsNotNone(proc.poll())
        self.assert_owned_cleanup()

    def test_absolute_deadline_clamps_process_and_blocks_later_launch(self):
        self.control = hour.RunControl(self.base, datetime.now(timezone.utc) + timedelta(seconds=0.2))
        self.docker.control = self.control
        with self.launch('import time; time.sleep(30)'):
            with self.control.process([], 'qwen4', 'deadline', timeout=30) as proc:
                self.assertNotEqual(proc.wait(timeout=5), 0)
            with self.assertRaises(InterruptedError):
                with self.control.process([], 'qwen35', 'too-late', timeout=30):
                    self.fail('Expired campaign launched another process')
        self.assertEqual(self.control.stop_reason, 'absolute_deadline')
        self.assert_owned_cleanup()

    def test_cleanup_failure_is_durable_and_not_success(self):
        self.docker.fail_stop = True
        with self.launch('pass'):
            with self.assertRaisesRegex(RuntimeError, 'Container supervision failed'):
                with self.control.process([], 'qwen4', 'failed', timeout=5) as proc:
                    proc.wait(timeout=5)
        job = json.loads(self.control.path.read_text())['jobs']['failed']
        self.assertEqual(job['status'], 'cleanup_failed')
        self.assertTrue(job['errors'])

    def test_different_lanes_and_campaigns_have_unique_image_tags(self):
        other = hour.RunControl(self.base)
        self.assertNotEqual(self.control.identity, other.identity)
        with self.launch('pass'):
            for model in ('qwen35', 'qwen4'):
                with self.control.process([], model, model, timeout=5) as proc:
                    proc.wait(timeout=5)
        tags = [job['image'] for job in self.control.jobs.values()]
        self.assertEqual(len(set(tags)), 2)
        self.assert_owned_cleanup()

    def test_inspection_failure_is_not_mistaken_for_container_removal(self):
        self.docker.fail_inspect = True
        with self.launch('import time; time.sleep(30)'):
            with self.assertRaisesRegex(RuntimeError, 'Container supervision failed'):
                with self.control.process([], 'qwen4', 'inspect-error', timeout=5) as proc:
                    proc.wait(timeout=5)
        job = json.loads(self.control.path.read_text())['jobs']['inspect-error']
        self.assertEqual(job['status'], 'cleanup_failed')
        self.assertTrue(job['errors'])

    def test_removed_container_accepts_real_docker_lowercase_error(self):
        cid = '0' * 64
        error = subprocess.CalledProcessError(
            1, ['docker', 'inspect', cid], stderr=f'error: no such object: {cid}\n')
        with patch.object(hour, 'docker', side_effect=error):
            self.assertEqual(self.control.inspect('agent-loop:owned', [cid]), [])

    def test_known_container_is_stopped_even_when_later_discovery_fails(self):
        self.docker.fail_later_listing = True
        with self.launch('import time; time.sleep(30)'):
            with self.assertRaisesRegex(RuntimeError, 'Container supervision failed'):
                with self.control.process([], 'qwen4', 'listing-error', timeout=5) as proc:
                    proc.wait(timeout=5)
        job = json.loads(self.control.path.read_text())['jobs']['listing-error']
        self.assertEqual(job['status'], 'cleanup_failed')
        self.assertEqual(job['container_ids'], self.docker.stopped)
        self.assertEqual(len(self.docker.stopped), 1)

    def test_sigint_and_sigterm_preserve_grades_and_full_denominator(self):
        for number in (signal.SIGINT, signal.SIGTERM):
            with self.subTest(signal=number):
                self.control = hour.RunControl(self.base)
                self.docker.control = self.control
                self.docker.containers.clear()
                self.docker.stopped.clear()
                run = self.base / str(number)
                run.mkdir()
                records = [
                    {'kind': 'task_result', 'index': 0, 'agent_calls': 1,
                     'agent_usage': {}, 'elapsed_seconds': 1,
                     'simulation': {'termination_reason': 'user_stop',
                                    'reward_info': {'reward': 1}}},
                    {'kind': 'task_started', 'index': 1},
                ]
                code = ('import time\n' + ''.join(
                    f'print({(hour.PREFIX + json.dumps(r))!r}, flush=True)\n' for r in records
                ) + 'time.sleep(30)')
                errors = []

                def interrupt():
                    try:
                        deadline = time.monotonic() + 5
                        while time.monotonic() < deadline:
                            path = run / 'summary.json'
                            if path.exists() and json.loads(path.read_text())['passed'] == 1:
                                os.kill(os.getpid(), number)
                                return
                            time.sleep(0.01)
                        errors.append('No partial grade persisted')
                        self.control.cancelled.set()
                    except Exception as exc:
                        errors.append(str(exc))
                        self.control.cancelled.set()

                old = signal.getsignal(number)
                with self.launch(code), self.control.signals():
                    thread = threading.Thread(target=interrupt)
                    thread.start()
                    summary = hour.run_lane('qwen4', run, {'model': {'model': 'qwen4'}},
                                            lambda *_: None, self.control)
                    thread.join(timeout=5)
                self.assertFalse(errors, errors)
                self.assertEqual(signal.getsignal(number), old)
                self.assertEqual(summary['passed'], 1)
                self.assertEqual(summary['n'], 6)
                self.assertEqual(summary['run_status'], 'interrupted')
                self.assertEqual(summary['tasks'][0]['reward'], 1)
                self.assertEqual(summary['tasks'][1]['status'], 'error')
                self.assertEqual(summary['tasks'][2]['status'], 'not_started')
                self.assertEqual(json.loads((run / 'manifest.json').read_text())['status'], 'interrupted')
                self.assertTrue((run / 'task-00-task_result.json').exists())
                self.assert_owned_cleanup()


if __name__ == '__main__':
    unittest.main()
