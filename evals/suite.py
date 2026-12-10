# AI_OWNED
"""Host orchestration only. Agents and generated code run in containers."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
HOME = ROOT / 'evals'
CATALOG = json.loads((HOME / 'catalog/suites.json').read_text())
SUITES = {x['id']: x for x in CATALOG['suites']}
MODELS = json.loads((HOME / 'catalog/models.json').read_text())
IMAGE = 'agent-loop:benchmarks-20261209'

def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

def executable(name):
    return shutil.which(name) or str(Path.home() / '.local/bin' / name)

def model_config(name, environ=None, require=True):
    env = os.environ if environ is None else environ
    p = dict(MODELS[name], profile=name)
    p['model'] = env.get(p.get('model_env', '')) or p.get('model', '')
    if not p['model'] and require:
        raise ValueError(f"Set {p['model_env']} to an exact API model ID for {name}; no rolling alias is selected automatically")
    p['base_url'] = env.get(p['base_url_env']) or p['default_base_url']
    return p

def model_environment(p, concurrency=1):
    env = dict(os.environ)
    env.update(PROVIDER=p['provider'], MODEL=p['model'], FALLBACK='none',
               REASONING_EFFORT='high',
               MAX_OUTPUT_TOKENS='8192', CONTEXT_WINDOW_TOKENS='32768',
               QWEN_THINKING='1', QWEN_TEMPERATURE='0.6', QWEN_SEED='0',
               AGENT_IMAGE='agent-loop:benchmark-agent-20261209',
               AGENT_ENV_FILE='/dev/null', PYTHONPATH=str(ROOT))
    # Set both names: stale MODEL or QWEN_MODEL must never select the old backend.
    if p['provider']=='qwen':
        env.update(QWEN_MODEL=p['model'], QWEN_BASE_URL=p['base_url'])
    if p['provider']=='openai': env['OPENAI_MODEL']=p['model']
    if not env.get(p['key_env']) and p.get('key_fallback'):
        env[p['key_env']] = env.get(p['key_fallback'], '')
    return env

def request_json(url, key, payload=None, anthropic=False):
    headers = {'Content-Type':'application/json'}
    if key:
        headers.update({'x-api-key':key, 'anthropic-version':'2023-06-01'} if anthropic else {'Authorization':f'Bearer {key}'})
    req = Request(url, headers=headers, data=None if payload is None else json.dumps(payload).encode())
    with urlopen(req, timeout=90) as response:
        return json.load(response)

def check_catalog(p, catalog):
    ids = [str(x['id']) for x in catalog.get('data', []) if 'id' in x]
    if p['provider']=='qwen':
        wanted = p.get('native_pattern', p['model']).lower()
        if not any(wanted in i.lower() or i==p['model'] for i in ids):
            raise ValueError(f"{p['model']} is not advertised by the endpoint: {ids}. Wait for deployment; services will not be changed.")
    return ids

def preflight(p):
    if p['provider']=='qwen' and shutil.which('systemctl'):
        state = subprocess.run(['systemctl','--user','is-active','lemon-q4-media-window.service'], capture_output=True, text=True).stdout.strip()
        if state in ('active','activating','deactivating'):
            raise ValueError('Qwen GPU qualification is active. Wait for deployment; production services will not be stopped.')
    env = model_environment(p)
    key = env.get(p['key_env'], '')
    if not key: raise ValueError(f"Missing {p['key_env']} (inject it with Doppler)")
    base = p['base_url'].rstrip('/')
    start = time.monotonic()
    anthro = p['provider']=='anthropic'
    catalog = request_json(base + ('/v1/models' if anthro else '/models'), key, anthropic=anthro)
    ids = check_catalog(p, catalog)
    proof = {'catalog_ids':ids, 'requested_model':p['model'], 'base_url':base}
    # Probe only Qwen: a catalog entry plus native response identity prevents a legacy
    # backend silently accepting an arbitrary "qwen4" label. No task scoring here.
    if p['provider']=='qwen':
        response = request_json(base+'/chat/completions', key, {
            'model':p['model'], 'messages':[{'role':'user','content':'Reply only READY.'}],
            'max_tokens':32, 'temperature':0, 'stream':False,
            'chat_template_kwargs':{'enable_thinking':False}})
        actual = str(response.get('model',''))
        if p['model']=='qwen4' and 'qwen4' not in actual.lower():
            raise ValueError(f"Requested qwen4 but response reports {actual!r}; refusing mislabeled results")
        if p['model']=='qwen3.5-9b' and 'qwen3.5' not in actual.lower():
            raise ValueError(f"Requested Qwen 3.5 but response reports {actual!r}")
        proof['response_model']=actual
    elif p['model'] not in ids and not (p['provider']=='google' and 'models/'+p['model'] in ids):
        raise ValueError(f"Exact model {p['model']!r} is not in the account model catalog; verify the configured API ID")
    proof['checked_utc']=datetime.now(timezone.utc).isoformat()
    proof['seconds']=round(time.monotonic()-start,3)
    return proof

def recipe(suite, p, args, out):
    s=SUITES[suite]
    if s['engine']=='reference': raise ValueError(f"{suite} is a collected reference, not an integrated runner: {s['notes']} Source: {s['source']}")
    if s['engine'] not in p.get('supported_engines',[s['engine']]):
        raise ValueError(f"{p['profile']} is not supported by {s['engine']}; use its published reference or another supported frontier profile")
    limit=args.limit
    steps=args.max_steps or (60 if s['engine']=='native' else 200)
    conf={'suite':suite,'suite_version':s['version'],'scope':s['scope'],
          'engine':s['engine'],'dataset':s['dataset'] if 'dataset' in s else suite,
          'limit':limit,'concurrency':args.concurrency,'max_steps':steps,
          'canonical':args.canonical,'sample_seed':0,'max_output_tokens':8192,
          'qwen_sampling':{'temperature':0.6,'top_p':0.95,'top_k':20,'seed':0,'thinking':True},
          'dataset_args':s.get('dataset_args',{}),'frameworks':CATALOG['frameworks']}
    if suite=='webqa':
        conf.update(max_steps=8,max_output_tokens=2048,extract_max_output_tokens=1024,
                    seconds_per_task=60,repeats=3)
        conf['qwen_sampling']['thinking']=False
    if suite=='agent-smoke':
        conf['budgets']='per-case constants in tests/test_agent.py'
        conf['effective_limit']=8
    if suite=='charxiv':
        judge=model_config('frontier-openai-astra')
        conf['judge']={'model_id':os.getenv('BENCH_JUDGE_MODEL') or judge['model'],
                       'api_url':judge['base_url'],'eval_type':judge['eval_type'],
                       'key_env':judge['key_env'],
                       'generation_config':{'max_tokens':4096}}
    if s['engine']=='native':
        if suite in ('humaneval','mbpp'):
            cmd=['bash','evals.sh','--dataset',suite,'--limit',str(limit),'--max-steps',str(steps),'--shards',str(args.concurrency)]
            if args.canonical:cmd+=['--canonical']
        elif suite=='webqa':
            cmd=['bash','run.sh','-m','evals.webqa','--repeats','3','--limit',str(limit or 5)]
            if args.canonical:cmd+=['--canonical']
        else:
            if args.canonical:raise ValueError('agent-smoke has no canonical mode')
            cmd=['bash','test.sh','agent']
    elif s['engine']=='harbor':
        cmd=[executable('harbor'),'run','-d',s['dataset'],'-a',
             'oracle' if args.canonical else 'evals.tbench.agent:AgentLoop',
             '-n',str(args.concurrency),'-k','1','--max-retries','0','-o',str(out/'harbor'),
             '--job-name','job']
        if not args.canonical:cmd+=['-m',p['provider']+'/'+p['model'],'--ak',f'max_steps={steps}']
        if suite=='gaia' and not args.canonical:
            cmd+=['--ak','tools=fs_list,fs_read,fs_search,fs_write,fs_patch,shell_run,image_view,web_search,web_fetch']
        if limit:cmd+=['--n-tasks',str(limit)]
        if s.get('requires_gpu_tasks'):
            # This shared machine's GPU serves production. Full TB4 needs separately
            # provisioned task GPUs; no implicit access to the serving GPU.
            if not args.harbor_environment:
                raise ValueError('Terminal-Bench 4.1 includes GPU tasks. Specify --harbor-environment with separately provisioned capacity, or choose terminal-bench-2.')
            cmd+=['-e',args.harbor_environment]
    else:
        if args.canonical:raise ValueError('Use evalscope mock validation; this suite has no canonical solver')
        cmd=['docker','run','--rm','--init','--memory','6g','--cpus','2',
             '--pids-limit','256','--security-opt','no-new-privileges',
             '-v',f'{out}:/results','-v',f'{HOME / "data/cache"}:/cache',
             '-e',p['key_env'],IMAGE,'python','-m','evals.adapters.evalscope','/results/config.json']
        if suite=='bfcl-v4':cmd[cmd.index(IMAGE):cmd.index(IMAGE)]=['-e','SERPAPI_API_KEY']
        if suite=='charxiv' and p['key_env']!='OPENAI_API_KEY':
            cmd[cmd.index(IMAGE):cmd.index(IMAGE)]=['-e','OPENAI_API_KEY']
    conf['harbor_environment']=args.harbor_environment or 'docker'
    conf['generation_protocol']='qwen-thinking-temp0.6-seed0' if p['provider']=='qwen' else 'provider-default-reasoning'
    if s['engine'] in ('native','harbor'):conf['reasoning_effort']='high'
    return conf,cmd

def validate_inputs(suite):
    if suite=='charxiv' and not os.getenv('OPENAI_API_KEY'):
        raise ValueError('CharXiv requires OPENAI_API_KEY for the fixed GPT-6.2 Astra judge; override the exact judge ID with BENCH_JUDGE_MODEL')
    if suite=='bfcl-v4' and not os.getenv('SERPAPI_API_KEY'):
        raise ValueError('Full BFCL v4 includes web-search tasks and requires SERPAPI_API_KEY; no categories will be silently omitted')
    if suite=='lvbench' and not any((HOME/'data/cache/datasets/lvbench/videos').glob('*.mp4')):
        raise ValueError('LVBench full videos are missing: follow evals/README.md and prepare evals/data/cache/datasets/lvbench/videos')

def run_suite(suite,p,args,proof=None):
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out=HOME/'runs'/suite/('canonical' if args.canonical else p['profile'])/stamp
    conf,cmd=recipe(suite,p,args,out)
    git=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    dirty=bool(subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip())
    manifest={'schema_version':1,'created_utc':stamp,'git_commit':git,'dirty':dirty,
              'model':dict(p,model='canonical',profile='canonical') if args.canonical else p,
              'recipe':conf,'recipe_hash':digest(conf),'command':cmd,'status':'planned'}
    if args.command=='plan':
        print(json.dumps(manifest,indent=2));return 0
    validate_inputs(suite)
    if not args.canonical:manifest['preflight']=proof or preflight(p)
    out.mkdir(parents=True,exist_ok=False)
    (HOME/'data/cache').mkdir(parents=True,exist_ok=True)
    if conf['engine']=='evalscope':save(out/'config.json',{'model':p,'recipe':conf})
    env=model_environment(p,args.concurrency)
    if suite=='webqa':env.update(AGENT_TARGET='test',AGENT_ENTRYPOINT='python')
    manifest['status']='running';save(out/'manifest.json',manifest)
    print(f'{suite} / {manifest["model"]["profile"]}: {out}',flush=True)
    start=time.monotonic()
    try:
        with (out/'stdout.json').open('w') as stdout,(out/'stderr.log').open('w') as stderr:
            code=subprocess.run(cmd,cwd=ROOT,env=env,stdout=stdout,stderr=stderr).returncode
        manifest.update(status='completed' if code==0 else 'failed',exit_code=code,duration_s=round(time.monotonic()-start,2))
    except BaseException as exc:
        manifest.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=type(exc).__name__)
        save(out/'manifest.json',manifest);raise
    save(out/'manifest.json',manifest)
    save(out/'summary.json',read_summary(out,manifest))
    print(f'{manifest["status"]}: {out}',flush=True)
    return code

def read_summary(root,manifest):
    engine=manifest['recipe']['engine']
    if engine=='harbor':
        from .tbench.summarize import load_job,summarize
        data=summarize(load_job(root/'harbor/job'))
        data['task_ids']=sorted(t['task'] for t in data['trials'])
        return data
    if engine=='evalscope':
        reports=[]
        for path in sorted((root/'evalscope').rglob('*.json')):
            if 'reports' not in path.parts:continue
            try:r=json.loads(path.read_text())
            except (ValueError,OSError):continue
            if isinstance(r,dict) and isinstance(r.get('metrics'),list):
                reports.append({k:r[k] for k in ('name','dataset_name','metrics','primary_metric_identity','evaluation_version') if k in r})
        # Aggregate scores are reportable. Task identity must also be established
        # before calling two external runs matched; never infer it from equal n.
        return {'upstream_reports':reports,'task_ids':[]}
    if manifest['recipe']['suite']=='agent-smoke':
        output=(root/'stdout.json').read_text()
        cases=re.findall(r'^\[(PASS|FAIL)\] case (\d+):',output,re.MULTILINE)
        return {'n':len(cases),'passed':sum(s=='PASS' for s,_ in cases),
                'pass@1':sum(s=='PASS' for s,_ in cases)/len(cases) if cases else None,
                'task_ids':sorted('case-'+n for _,n in cases),
                'ungraded':max(0,8-len(cases))}
    try:data=json.loads((root/'stdout.json').read_text())
    except (ValueError,OSError):return {'task_ids':[]}
    data['task_ids']=sorted(r['task_id'] for r in data.get('results',[]) if 'task_id' in r)
    return data

def compare(paths):
    runs=[]
    for path in paths:
        p=Path(path); p=p/'manifest.json' if p.is_dir() else p
        m=json.loads(p.read_text());runs.append((p.parent,m))
    a,b=[m for _,m in runs]
    reasons=[]
    if a['recipe_hash']!=b['recipe_hash']:reasons.append('different protocol/version/subset settings')
    if a['git_commit']!=b['git_commit'] or a['dirty'] or b['dirty']:reasons.append('different or uncommitted code')
    if any(m['status']!='completed' for _,m in runs):reasons.append('incomplete run')
    result={'models':[m['model']['model'] for _,m in runs],'matched':not reasons,'differences':reasons,'results':[]}
    ids=[]
    for root,m in runs:
        x=read_summary(root,m)
        result['results'].append({k:x[k] for k in ('n','passed','pass@1','duration_s','usage','ungraded','upstream_reports','summary') if k in x})
        ids.append(x.get('task_ids',[]))
        if x.get('ungraded'):result['differences'].append('ungraded Harbor trials')
    if ids[0] and ids[0]==ids[1] and not result['differences']:
        rates=[x.get('pass@1') for x in result['results']]
        if all(isinstance(v,(int,float)) for v in rates):result['delta_percentage_points']=round((rates[1]-rates[0])*100,4)
    else:
        result['matched']=False
        result['differences'].append('per-task membership not verified; use the upstream report for Harbor/EvalScope')
    result['published_context']=[r for r in json.loads((HOME/'baselines/published.json').read_text())['records'] if r['suite']==a['recipe']['suite']]
    catalog_entry=SUITES.get(a['recipe']['suite'])
    result['official_leaderboard']=catalog_entry['leaderboard'] if catalog_entry else None
    if not catalog_entry:result['comparison_scope']='custom suite; no official leaderboard comparison'
    print(json.dumps(result,indent=2))
    return 0 if result['matched'] else 2

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    for name in ('list','doctor','baselines'):
        q=sub.add_parser(name);q.add_argument('suite',nargs='?',default='all')
    q=sub.add_parser('setup');q.add_argument('--backend',choices=['harbor','evalscope','all'],default='all')
    q=sub.add_parser('fetch');q.add_argument('suite',choices=SUITES)
    q=sub.add_parser('preflight');q.add_argument('--model',choices=MODELS,default='qwen4')
    q=sub.add_parser('compare');q.add_argument('paths',nargs=2)
    for name in ('run','plan','matrix'):
        q=sub.add_parser(name)
        if name=='matrix':q.add_argument('profile',choices=sorted(p.stem for p in (HOME/'profiles').glob('*.json')))
        else:q.add_argument('suite',choices=SUITES)
        q.add_argument('--model',choices=MODELS,default='qwen4')
        q.add_argument('--limit',type=int,default=5,help='0=full split; default 5 is a smoke run')
        q.add_argument('--concurrency',type=int,default=1)
        q.add_argument('--max-steps',type=int,default=None)
        q.add_argument('--canonical',action='store_true')
        q.add_argument('--harbor-environment',default='')
        q.add_argument('--dry-run',action='store_true')
    args=p.parse_args(argv)
    try:
        if args.command=='list':
            for s in SUITES.values():
                if args.suite=='all' or args.suite in (s['id'],s['area']):
                    print(f"{s['area']:8} {s['id']:24} {s['engine']:10} {s['scope']}")
            return 0
        if args.command=='baselines':
            records=json.loads((HOME/'baselines/published.json').read_text())['records']
            print(json.dumps([r for r in records if args.suite in ('all',r['suite'])],indent=2))
            if args.suite in SUITES:print('Official comparison source:',SUITES[args.suite]['leaderboard'])
            return 0
        if args.command=='doctor':
            print(json.dumps({'tools':{x:shutil.which(x) or (executable(x) if Path(executable(x)).exists() else None) for x in ['docker','uv','harbor']},'models':{n:{'model':model_config(n,require=False)['model'] or 'unset','credential_present':bool(os.getenv(v['key_env']) or os.getenv(v.get('key_fallback','')))} for n,v in MODELS.items()},'evalscope_image':IMAGE,'production_policy':'never stop services; Qwen run requires serving-model preflight'},indent=2));return 0
        if args.command=='setup':
            if args.backend in ('harbor','all'):subprocess.run([executable('uv'),'tool','install',f"harbor=={CATALOG['frameworks']['harbor']}"],check=True)
            if args.backend in ('evalscope','all'):subprocess.run(['docker','build','-f','evals/adapters/Dockerfile','-t',IMAGE,'.'],cwd=ROOT,check=True)
            return 0
        if args.command=='fetch':
            s=SUITES[args.suite]
            if s['engine']=='harbor':
                interpreter=Path(executable('harbor')).resolve().with_name('python')
                if not interpreter.exists():raise ValueError('Run ./evals.sh setup --backend harbor first')
                return subprocess.run([str(interpreter),'-m','evals.adapters.harbor_fetch',s['dataset'],str(HOME/'data/harbor')],cwd=ROOT).returncode
            if s['engine']=='native':print('Vendored data already present');return 0
            print(f"{s['source']}\nDataset/media preparation: {HOME/'README.md'}; EvalScope caches downloaded datasets under evals/data/cache on first run.")
            return 0
        if args.command=='preflight':print(json.dumps(preflight(model_config(args.model)),indent=2));return 0
        if args.command=='compare':return compare(args.paths)
        if args.limit<0 or not 1<=args.concurrency<=2 or (args.max_steps is not None and args.max_steps<1):
            raise ValueError('limit must be >=0; shared-production concurrency must be 1 or 2; max_steps must be positive')
        if args.command=='matrix':
            matrix=json.loads((HOME/'profiles'/f'{args.profile}.json').read_text())
            # Preflight the complete matrix before launching its first paid/full run.
            models=[model_config(n,require=not args.dry_run) for n in matrix['models']]
            if args.dry_run:
                for suite in matrix['suites']:
                    print(json.dumps({'suite':suite,'models':[m['profile'] for m in models],'limit':args.limit,'engine':SUITES[suite]['engine']}))
                return 0
            for suite in matrix['suites']:validate_inputs(suite)
            for m in models:preflight(m)
            # Validate commands/capacity before starting the matrix.
            for suite in matrix['suites']:
                for m in models:recipe(suite,m,args,HOME/'runs/preview')
            failed=0
            for suite in matrix['suites']:
                for m in models:failed |= bool(run_suite(suite,m,args))
            return int(failed)
        if args.dry_run:args.command='plan'
        return run_suite(args.suite,model_config(args.model,require=args.command!='plan'),args)
    except (ValueError,OSError,subprocess.CalledProcessError) as exc:
        print(f'benchmark: {exc}',file=sys.stderr);return 2

if __name__=='__main__':raise SystemExit(main())
