# AI_OWNED
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from evals import campaign


class CampaignTests(unittest.TestCase):
    def test_missing_prerequisites_do_not_change_benchmark_scope(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ('bfcl-v4', 'lvbench', 'terminal-bench-4', 'osworld'):
                self.assertTrue(campaign.blocker(name, root, {}))
            for name in ('humaneval', 'mbpp', 'realworldqa', 'terminal-bench-2'):
                self.assertIsNone(campaign.blocker(name, root, {}))
            self.assertIsNone(campaign.blocker('bfcl-v4', root, {'SERPAPI_API_KEY': 'fixture'}))

    def test_resume_preserves_completed_work(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / 'checkout'
            root.mkdir()
            subprocess.run(['git', 'init', '-q'], cwd=root, check=True)
            subprocess.run(['git', '-c', 'user.name=Test', '-c', 'user.email=test@example.invalid',
                            'commit', '-q', '--allow-empty', '-m', 'fixture'], cwd=root, check=True)
            output = Path(d) / 'campaign'
            argv = ['--checkout', str(root), '--output', str(output), '--model', 'qwen35', '--plan']
            campaign.main(argv)
            state = json.loads((output / 'campaign.json').read_text())
            item = next(x for x in state['suites'] if x['suite'] == 'humaneval')
            item.update(status='completed', run_dir='/recorded/run')
            campaign.write_state(output / 'campaign.json', state)
            campaign.main(argv)
            resumed = json.loads((output / 'campaign.json').read_text())
            self.assertEqual(resumed['suites'][0]['status'], 'completed')
            self.assertEqual(resumed['suites'][0]['run_dir'], '/recorded/run')
            self.assertEqual(len(resumed['suites']), len(campaign.suite.SUITES))
            campaign.main([*argv, '--block', 'video-mme-v2=Archive does not fit the shared disk'])
            blocked = json.loads((output / 'campaign.json').read_text())
            self.assertEqual(next(x for x in blocked['suites'] if x['suite'] == 'video-mme-v2')['status'], 'blocked')
            campaign.main([*argv, '--clear-block', 'video-mme-v2'])
            cleared = json.loads((output / 'campaign.json').read_text())
            self.assertEqual(next(x for x in cleared['suites'] if x['suite'] == 'video-mme-v2')['status'], 'queued')
            with self.assertRaisesRegex(ValueError, 'same code revision and model'):
                campaign.main([*argv[:-3], '--model', 'qwen4', '--plan'])

    def test_ungraded_and_missing_summary_cannot_look_complete(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'manifest.json'
            path.write_text(json.dumps({'status': 'completed'}))
            self.assertEqual(campaign.finish({}, path), 'failed')
            path.with_name('summary.json').write_text(json.dumps({'n': 3, 'passed': 1, 'ungraded': 1}))
            item = {}
            self.assertEqual(campaign.finish(item, path), 'completed_with_ungraded')
            self.assertEqual(item['summary']['ungraded'], 1)

    def test_stop_signals_only_owned_process_group(self):
        command = [sys.executable, '-c', 'import time; time.sleep(120)']
        owned = subprocess.Popen(command, start_new_session=True, stderr=subprocess.DEVNULL)
        unrelated = subprocess.Popen(command, start_new_session=True, stderr=subprocess.DEVNULL)
        try:
            campaign.terminate_group(owned)
            self.assertIsNotNone(owned.poll())
            self.assertIsNone(unrelated.poll())
        finally:
            unrelated.terminate()
            unrelated.wait(timeout=5)

    def test_disk_guard_fires_before_starting_work(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIn('Storage reserve', campaign.resource_blocker(Path(d), 10**12))

    def test_process_stamp_detects_exit(self):
        if not Path('/proc/self/stat').exists():
            self.skipTest('Linux process identity check')
        self.assertTrue(campaign.process_stamp(os.getpid()))
        self.assertIsNone(campaign.process_stamp(999999999))


if __name__ == '__main__':
    unittest.main()
