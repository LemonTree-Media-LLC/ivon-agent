# AI_OWNED
import json
from pathlib import Path
import tempfile
import unittest

from evals import result_index


class ResultIndexTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def save(self, path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))

    def run_fixture(self, suite='humaneval', engine='native', stamp='001', checkout=None, status='completed', profile='qwen35'):
        run = (checkout or self.root) / 'evals/runs' / suite / profile / stamp
        self.save(run / 'manifest.json', {'status': status, 'created_utc': stamp, 'git_commit': 'fixed',
            'dirty': False, 'recipe_hash': 'protocol', 'model': {'profile': profile, 'provider': 'qwen',
                'model': 'qwen3.5-9b', 'api_key': 'DO_NOT_COPY'},
            'recipe': {'suite': suite, 'engine': engine, 'limit': 0, 'canonical': False}})
        return run

    def test_index_discovers_campaign_runs_and_preserves_failed_attempts(self):
        campaign = self.root / 'evals/runs/campaigns/parallel'
        checkout = campaign / 'checkout'
        old = self.run_fixture(stamp='001', checkout=checkout, status='interrupted')
        latest = self.run_fixture(stamp='002', checkout=checkout, status='running')
        self.save(campaign / 'campaign.json', {'checkout': str(checkout), 'model': 'qwen35',
            'suites': [{'suite': 'humaneval', 'status': 'running', 'run_dir': str(old)}]})
        data = result_index.collect(self.root)
        self.assertEqual(len(data['runs']), 2)
        self.assertEqual(data['campaigns'][0]['suites'][0]['current_run_dir'], str(latest))
        self.assertNotIn('DO_NOT_COPY', json.dumps(data))
        self.assertFalse(any(run['result_is_final'] for run in data['runs']))

    def test_context_errors_remain_valid_zero_rewards(self):
        run = self.run_fixture('terminal-bench-2', 'harbor', status='running')
        job = run / 'harbor/job'
        self.save(job / 'result.json', {'n_total_trials': 89, 'stats': {'n_completed_trials': 2}})
        self.save(job / 'context/result.json', {'task_name': 'context', 'trial_name': 'context',
            'reward_valid': True, 'verifier_result': {'rewards': {'reward': 0.0}}})
        self.save(job / 'context/agent/result.json', {'stop_reason': 'error',
            'answer': 'BadRequestError: This model maximum context length is 32768 tokens.'})
        self.save(job / 'pass/result.json', {'task_name': 'pass', 'trial_name': 'pass',
            'reward_valid': True, 'verifier_result': {'rewards': {'reward': 1.0}}})
        progress = result_index.collect(self.root)['runs'][0]['progress']
        self.assertEqual((progress['graded'], progress['passed']), (2, 1))
        self.assertEqual(progress['diagnostic_counts']['context_limit_error'], 1)
        self.assertNotIn('ungraded', progress['diagnostic_counts'])

    def test_paired_campaign_resolves_each_models_current_run(self):
        campaign = self.root / 'evals/runs/campaigns/paired'
        checkout = campaign / 'checkout'
        runs = {p: self.run_fixture('terminal-hour', 'harbor', checkout=checkout, status='running', profile=p)
                for p in ('qwen35', 'qwen4')}
        self.save(campaign / 'campaign.json', {'checkout': str(checkout), 'models': list(runs),
            'suites': [{'suite': 'terminal-hour', 'model': p, 'status': 'running'} for p in runs]})
        data = result_index.collect(self.root)
        self.assertEqual(data['collection_errors'], [])
        items = data['campaigns'][0]['suites']
        self.assertEqual({item['model']: item['current_run_dir'] for item in items},
                         {p: str(run) for p, run in runs.items()})

    def test_timeout_empty_stdout_is_a_diagnostic_not_a_collection_failure(self):
        run = self.run_fixture('terminal-hour', 'harbor')
        trial = run / 'harbor/job/timeout'
        self.save(trial / 'result.json', {'task_name': 'timeout', 'reward_valid': True,
            'verifier_result': {'rewards': {'reward': 0}},
            'exception_info': {'exception_type': 'AgentTimeoutError'}})
        (trial / 'agent').mkdir()
        (trial / 'agent/result.json').write_text('')
        data = result_index.collect(self.root)
        self.assertEqual(data['collection_errors'], [])
        progress = data['runs'][0]['progress']
        self.assertEqual((progress['graded'], progress['passed']), (1, 0))
        self.assertEqual(progress['diagnostic_counts']['incomplete_agent_output'], 1)

    def test_diagnostic_attempt_is_explicit_in_index(self):
        run = self.run_fixture(status='interrupted')
        path = run / 'manifest.json'
        data = json.loads(path.read_text())
        data['diagnostic_only'] = True
        self.save(path, data)
        entry = result_index.collect(self.root)['runs'][0]
        self.assertTrue(entry['diagnostic_only'])
        self.assertFalse(entry['result_is_final'])

    def test_incomplete_prediction_writes_do_not_become_scores(self):
        run = self.run_fixture('realworldqa', 'evalscope', status='running')
        prediction = run / 'evalscope/time/predictions/model/results.jsonl'
        prediction.parent.mkdir(parents=True)
        prediction.write_text('{"index":1}\n{"index":')
        data = result_index.collect(self.root)
        self.assertEqual(data['runs'][0]['progress']['prediction_records'], 1)
        self.assertEqual(len(data['collection_errors']), 1)
        self.assertFalse(data['runs'][0]['result_is_final'])

    def test_legacy_published_and_canonical_are_distinct(self):
        run = self.run_fixture()
        manifest = json.loads((run / 'manifest.json').read_text())
        manifest['recipe']['canonical'] = True
        self.save(run / 'manifest.json', manifest)
        self.save(run / 'summary.json', {'n': 164, 'passed': 164, 'results': [{'answer': 'raw answer'}]})
        self.save(self.root / 'evals/results/old.json', {'n': 3, 'passed': 1})
        self.save(self.root / 'evals/baselines/published.json', {'records': [{'suite': 'humaneval', 'score': 99}]})
        data = result_index.collect(self.root)
        self.assertEqual(data['runs'][0]['measurement_kind'], 'canonical_validation')
        self.assertEqual(data['legacy_results'][0]['summary']['passed'], 1)
        self.assertEqual(len(data['published_baselines']['data']['records']), 1)
        self.assertNotIn('raw answer', json.dumps(data))
        self.assertTrue(data['runs'][0]['result_is_final'])

    def test_bad_manifest_is_visible_and_valid_index_is_still_written(self):
        valid = self.run_fixture(stamp='001')
        broken = self.run_fixture(stamp='002')
        (broken / 'manifest.json').write_text('{')
        self.save(valid / 'summary.json', {'n': 2, 'passed': 1})
        data = result_index.collect(self.root)
        output = self.root / 'index'
        result_index.write_index(output, data)
        self.assertEqual(len(json.loads((output / 'index.json').read_text())['runs']), 1)
        self.assertEqual(len((output / 'runs.jsonl').read_text().splitlines()), 1)
        self.assertEqual(len(data['collection_errors']), 1)
        self.assertFalse(list(output.glob('*.tmp')))

    def test_partial_review_scores_never_mark_an_interrupted_run_final(self):
        run = self.run_fixture('realworldqa', 'evalscope', status='interrupted')
        self.save(run / 'partial-summary.json', {'partial': True, 'n': 175, 'passed': 117,
            'accuracy': 117 / 175, 'unreviewed_predictions': 1})
        entry = result_index.collect(self.root)['runs'][0]
        self.assertEqual(entry['partial_summary']['passed'], 117)
        self.assertFalse(entry['result_is_final'])
        self.assertEqual(entry['summary'], {})
        self.assertIn('partial-summary.json', entry['artifacts'])


if __name__ == '__main__':
    unittest.main()
