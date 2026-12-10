# AI_OWNED
import argparse
from contextlib import redirect_stdout,redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from evals import suite

class BenchmarkTests(unittest.TestCase):
    def args(self,**kw):
        return argparse.Namespace(limit=5,concurrency=1,max_steps=None,canonical=False,harbor_environment='',**kw)

    def test_qwen_selection_overrides_stale_environment(self):
        with patch.dict('os.environ',{'MODEL':'old','QWEN_MODEL':'old','LEMON_API_KEY':'synthetic'},clear=True):
            p=suite.model_config('qwen4');env=suite.model_environment(p)
        self.assertEqual((env['MODEL'],env['QWEN_MODEL']),('qwen4','qwen4'))
        self.assertEqual(env['QWEN_API_KEY'],'synthetic')
        self.assertEqual(env['FALLBACK'],'none')

    def test_legacy_catalog_does_not_qualify_qwen4(self):
        with self.assertRaisesRegex(ValueError,'Wait for deployment'):
            suite.check_catalog(suite.model_config('qwen4'),{'data':[{'id':'qwen3.5-9b'}]})

    def test_preflight_rejects_silent_old_model(self):
        p=suite.model_config('qwen4')
        with patch.dict('os.environ',{'QWEN_API_KEY':'synthetic'}),patch.object(suite.shutil,'which',return_value=None),patch.object(suite,'request_json',side_effect=[{'data':[{'id':'qwen4'}]},{'model':'qwen3.5-9b'}]) as request:
            with self.assertRaisesRegex(ValueError,'mislabeled'):suite.preflight(p)
        self.assertEqual(request.call_args.args[2]['model'],'qwen4')

    def test_native_and_harbor_pass_explicit_model_without_key_arguments(self):
        p=suite.model_config('qwen4')
        recipe,cmd=suite.recipe('terminal-bench-2',p,self.args(),Path('/tmp/output'))
        self.assertIn('qwen/qwen4',cmd)
        self.assertIn('@sha256:',cmd[cmd.index('-d')+1])
        self.assertEqual(recipe['max_steps'],200)
        recipe,_=suite.recipe('humaneval',p,self.args(),Path('/tmp/output'))
        self.assertEqual(recipe['max_steps'],60)
        _,cmd=suite.recipe('mmmu-pro',p,self.args(),Path('/tmp/output'))
        self.assertIn('QWEN_API_KEY',cmd)
        self.assertFalse(any('Bearer' in s for s in cmd))

    def test_full_tb4_cannot_take_production_gpu(self):
        with self.assertRaisesRegex(ValueError,'separately provisioned'):
            suite.recipe('terminal-bench-4',suite.model_config('qwen4'),self.args(),Path('/tmp/output'))

    def test_reference_only_cannot_claim_executable(self):
        with self.assertRaisesRegex(ValueError,'not an integrated runner'):
            suite.recipe('osworld',suite.model_config('qwen4'),self.args(),Path('/tmp/output'))

    def test_every_suite_has_source_and_frontier_comparison(self):
        for s in suite.SUITES.values():
            self.assertTrue(s['source']);self.assertTrue(s['leaderboard'])
            self.assertIn('frontier-openai',s['comparison_models'])
            self.assertIn('frontier-anthropic',s['comparison_models'])
        self.assertEqual({s['area'] for s in suite.SUITES.values()},{'image','video','agent','terminal','coding'})

    def test_missing_frontier_id_fails_before_execution(self):
        with self.assertRaisesRegex(ValueError,'exact API model ID'):
            suite.model_config('frontier-anthropic',{})

    def test_full_bfcl_requires_search_key_and_does_not_put_it_in_arguments(self):
        with patch.dict('os.environ',{},clear=True):
            with self.assertRaisesRegex(ValueError,'SERPAPI_API_KEY'):suite.validate_inputs('bfcl-v4')
        with patch.dict('os.environ',{'SERPAPI_API_KEY':'synthetic-search-secret'}):
            suite.validate_inputs('bfcl-v4')
            _,cmd=suite.recipe('bfcl-v4',suite.model_config('qwen4'),self.args(),Path('/tmp/output'))
        self.assertIn('SERPAPI_API_KEY',cmd)
        self.assertNotIn('synthetic-search-secret',' '.join(cmd))

    def test_comparison_rejects_same_size_different_tasks(self):
        with tempfile.TemporaryDirectory() as d:
            paths=[]
            for i in range(2):
                p=Path(d)/str(i);p.mkdir();paths.append(str(p))
                suite.save(p/'manifest.json',{'recipe_hash':'same','git_commit':'same','dirty':False,'status':'completed','model':{'model':str(i)},'recipe':{'engine':'native','suite':'humaneval'}})
                suite.save(p/'stdout.json',{'n':1,'passed':1,'pass@1':1,'results':[{'task_id':str(i),'passed':True}]})
            with redirect_stdout(io.StringIO()) as out:code=suite.compare(paths)
            self.assertEqual(code,2)
            self.assertNotIn('delta_percentage_points',json.loads(out.getvalue()))

    def test_agent_checks_retain_failure_and_missing_cases(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/'stdout.json').write_text('[PASS] case 1: works\n[FAIL] case 2: broken\n')
            result=suite.read_summary(root,{'recipe':{'engine':'native','suite':'agent-smoke'}})
        self.assertEqual(result['task_ids'],['case-1','case-2'])
        self.assertEqual((result['passed'],result['n'],result['ungraded']),(1,2,6))
        self.assertEqual(result['pass@1'],.5)

    def test_custom_suite_compares_without_claiming_an_official_leaderboard(self):
        with tempfile.TemporaryDirectory() as directory:
            paths=[]
            for i in range(2):
                root=Path(directory)/str(i);root.mkdir();paths.append(str(root))
                suite.save(root/'manifest.json',{'recipe_hash':'same','git_commit':'same','dirty':False,
                    'status':'completed','model':{'model':str(i)},
                    'recipe':{'engine':'native','suite':'terminal-hour'}})
                suite.save(root/'stdout.json',{'n':1,'passed':i,'pass@1':i,
                    'results':[{'task_id':'fixed-task','passed':bool(i)}]})
            with redirect_stdout(io.StringIO()) as out:code=suite.compare(paths)
            data=json.loads(out.getvalue())
            self.assertEqual(code,0)
            self.assertTrue(data['matched'])
            self.assertIsNone(data['official_leaderboard'])
            self.assertEqual(data['published_context'],[])
            self.assertIn('custom suite',data['comparison_scope'])

if __name__=='__main__':unittest.main()
