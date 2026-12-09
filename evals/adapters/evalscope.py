# AI_OWNED
"""Run the pinned upstream evaluator in a disposable CPU container."""
import json
import os
import sys
from evalscope import TaskConfig, run_task

def config(spec):
    p,r=spec['model'],spec['recipe']
    generation={'max_tokens':r['max_output_tokens'],'timeout':180,'retries':2}
    if p['provider']=='qwen':
        generation.update(temperature=.6,top_p=.95,seed=0,
            extra_body={'top_k':20,'chat_template_kwargs':{'enable_thinking':True}})
    kwargs=dict(model=p['model'],api_url=p['base_url'],api_key=os.environ[p['key_env']],
        eval_type=p['eval_type'],datasets=[r['dataset']],dataset_args={r['dataset']:r['dataset_args']},
        eval_batch_size=r['concurrency'],generation_config=generation,seed=r['sample_seed'],
        work_dir='/results/evalscope',dataset_dir='/cache/datasets')
    if r['limit']:kwargs['limit']=r['limit']
    if r.get('judge'):
        judge=dict(r['judge'])
        judge['api_key']=os.environ[judge.pop('key_env')]
        kwargs['judge']={'strategy':'llm','models':[judge]}
    return TaskConfig(**kwargs)

if __name__=='__main__':
    with open(sys.argv[1]) as f:spec=json.load(f)
    run_task(config(spec))
