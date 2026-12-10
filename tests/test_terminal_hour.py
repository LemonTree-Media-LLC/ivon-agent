# AI_OWNED
"""The bounded comparison keeps failures and missing tasks in its denominator."""
import json
from pathlib import Path
import tempfile
import unittest

from evals.tbench.hour import require_oracle, summarize, trial_rows


class TerminalHourTests(unittest.TestCase):
    def test_missing_and_invalid_trials_are_not_dropped(self):
        with tempfile.TemporaryDirectory() as directory:
            job = Path(directory)
            good = job / 'first'
            good.mkdir()
            (good / 'result.json').write_text(json.dumps({
                'task_name': 'terminal-bench/a', 'verifier_result': {'rewards': {'reward': 1}},
                'reward_valid': True}))
            bad = job / 'second'
            bad.mkdir()
            (bad / 'result.json').write_text(json.dumps({
                'task_name': 'terminal-bench/b', 'verifier_result': {'rewards': {'reward': 1}},
                'reward_valid': False}))
            rows = trial_rows(job, ['a', 'b', 'c'])
            result = summarize(rows)
            self.assertEqual(result['n'], 3)
            self.assertEqual(result['passed'], 1)
            self.assertEqual(result['ungraded'], 2)
            self.assertAlmostEqual(result['pass@1'], 1 / 3)
            with self.assertRaisesRegex(ValueError, 'Oracle must pass'):
                require_oracle(job, ['a', 'b', 'c'])

    def test_duplicate_trials_cannot_inflate_score(self):
        with tempfile.TemporaryDirectory() as directory:
            job = Path(directory)
            for name in ('first', 'second'):
                trial = job / name
                trial.mkdir()
                (trial / 'result.json').write_text(json.dumps({'task_name': 'terminal-bench/a'}))
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                trial_rows(job, ['a'])

    def test_agent_timeout_retains_valid_grade_and_diagnostic(self):
        with tempfile.TemporaryDirectory() as directory:
            job = Path(directory)
            trial = job / 'first'
            trial.mkdir()
            (trial / 'result.json').write_text(json.dumps({
                'task_name': 'terminal-bench/a', 'verifier_result': {'rewards': {'reward': 0}},
                'exception_info': {'exception_type': 'AgentTimeoutError'}}))
            row = trial_rows(job, ['a'])[0]
            self.assertEqual(row['status'], 'agent_timeout')
            self.assertTrue(row['reward_valid'])
            self.assertEqual(summarize([row])['passed'], 0)

    def test_timeout_with_empty_or_partial_agent_stdout_is_still_graded(self):
        for content in ('', '{"ok":', 'null', '[]'):
            with self.subTest(content=content), tempfile.TemporaryDirectory() as directory:
                job = Path(directory)
                trial = job / 'first'
                (trial / 'agent').mkdir(parents=True)
                (trial / 'agent/result.json').write_text(content)
                (trial / 'result.json').write_text(json.dumps({
                    'task_name': 'terminal-bench/a', 'verifier_result': {'rewards': {'reward': 0}},
                    'exception_info': {'exception_type': 'AgentTimeoutError'}}))
                row = trial_rows(job, ['a'])[0]
                self.assertEqual(row['status'], 'agent_timeout')
                self.assertEqual(row['agent_result_status'], 'empty_or_partial')
                self.assertTrue(row['reward_valid'])
                self.assertEqual((trial / 'agent/result.json').read_text(), content)


if __name__ == '__main__':
    unittest.main()
