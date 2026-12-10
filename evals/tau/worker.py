# AI_OWNED
"""Container worker. Durable records stream to the host; no host tools reach the model."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

PROFILE = json.loads(Path(__file__).with_name('profile.json').read_text())
PREFIX = 'TAU_RECORD '


def emit(value):
    print(PREFIX + json.dumps(value, default=str), flush=True)


def load(item):
    from tau2.runner.presets import load_cell_language, binding_revision
    from tau2.multilingual.runtime import resolve_task
    from tau2.utils.utils import DATA_DIR
    loaded = load_cell_language('en', item['domain'], 'text')
    manifest = json.loads((DATA_DIR / 'tau2/benchmarks/text.json').read_text())
    cell = next(c for c in manifest['cells'] if c['language'] == 'en' and c['domain'] == item['domain'])
    if binding_revision(loaded) != cell['binding_revision']:
        raise ValueError('English domain artifacts differ from the released binding')
    task = loaded.task_index[item['id']]
    return loaded, task, resolve_task(loaded, task, PROFILE['seed'])


def config(item, model):
    from tau2.data_model.simulation import TextRunConfig
    return TextRunConfig(domain=item['domain'], language='en', task_split_name=None, agent='agent_loop_native',
        llm_agent=model, llm_args_agent={}, user='user_simulator',
        llm_user=PROFILE['user_model'], llm_args_user=PROFILE['user_args'],
        num_trials=1, max_concurrency=1, max_steps=PROFILE['max_conversation_steps'],
        max_errors=10, timeout=PROFILE['episode_seconds'], seed=PROFILE['seed'],
        enforce_communication_protocol=True, auto_review=False, max_retries=0)


def validate():
    from tau2.multilingual.runtime import language_environment_kwargs, task_digest
    from tau2.registry import registry
    from tau2.data_model.message import AssistantMessage, UserMessage, ToolCall, ToolMessage
    from tau2.evaluator.evaluator_env import EnvironmentEvaluator
    from tau2.runner.presets import binding_revision
    from agent_loop.tools import build_registry, Tool
    from evals.tau.adapter import NativeLoopAgent
    results = []
    for item in PROFILE['tasks']:
        loaded, task, context = load(item)
        kwargs = language_environment_kwargs(loaded)
        constructor = registry.get_env_constructor(item['domain'])
        env = constructor(**deepcopy(kwargs))
        initial = task.initial_state
        history = list(initial.message_history or []) if initial else []
        env.set_state(initialization_data=initial.initialization_data if initial else None,
                      initialization_actions=initial.initialization_actions if initial else None,
                      message_history=history)
        before = (env.get_db_hash(), env.get_user_db_hash())
        for i, action in enumerate(task.evaluation_criteria.actions or []):
            result = env.make_tool_call(tool_name=action.name, requestor=action.requestor, **action.arguments)
            # Same semantics as upstream golden actions: no extra sync between them.
            content = env.to_json_str(result)
            if isinstance(result, dict) and result.get('error'):
                raise ValueError(f'Gold action failed: {item}: {result}')
            call = ToolCall(id=f'gold-{i}', name=action.name, arguments=action.arguments, requestor=action.requestor)
            cls = AssistantMessage if action.requestor == 'assistant' else UserMessage
            history.append(cls(role=action.requestor, tool_calls=[call]))
            history.append(ToolMessage(role='tool', id=call.id, content=content, requestor=action.requestor))
        env.sync_tools()
        for assertion in task.evaluation_criteria.env_assertions or []:
            assert env.run_env_assertion(assertion, raise_assertion_error=True)
        after = (env.get_db_hash(), env.get_user_db_hash())
        if before == after:
            raise ValueError(f'Gold trajectory did not change state: {item}')
        reward = EnvironmentEvaluator.calculate_reward(constructor, task, history, env_kwargs=kwargs)
        if reward.reward != 1:
            raise ValueError(f'Gold environment checks failed: {item}: {reward}')
        a = NativeLoopAgent(env.get_tools(), env.get_policy())
        schema = build_registry(None, builtins=False, extra=[Tool(t.name,
            t.openai_schema['function']['description'], t.openai_schema['function']['parameters'], lambda: None)
            for t in env.get_tools()]).schema()
        size = a.budget.size([{'role': 'system', 'content': a.system_prompt}], schema)
        results.append(dict(item, task_sha256=task_digest(task), binding_revision=binding_revision(loaded),
                            artifact_pins=loaded.artifact_pins.model_dump(mode='json'),
                            environment_reward=reward.model_dump(mode='json'),
                            initial_context_byte_estimate=size,
                            initial_db_hashes=before, final_db_hashes=after,
                            reward_basis=[r.value for r in task.evaluation_criteria.reward_basis]))
    emit({'kind': 'validation', 'tasks': results, 'profile': PROFILE,
          'source_pin_sha256': hashlib.sha256(Path('/app/evals/tau/vendor/source-pin.json').read_bytes()).hexdigest(),
          'uv_lock_sha256': hashlib.sha256(Path('/app/evals/tau/vendor/uv.lock').read_bytes()).hexdigest()})


def preflight():
    from tau2.data_model.message import UserMessage
    from tau2.utils.llm_utils import generate
    from evals.suite import model_config, preflight as probe_qwen
    from evals.tau.context import TokenizedBudget
    from evals.tau.adapter import NativeLoopAgent
    from agent_loop.tools import build_registry, Tool
    from tau2.registry import registry
    from tau2.multilingual.runtime import language_environment_kwargs
    for model in ('qwen35', 'qwen4'):
        p = model_config(model)
        emit({'kind': 'preflight_model', 'profile': model, 'proof': probe_qwen(p)})
        os.environ.update(MODEL=p['model'], QWEN_MODEL=p['model'])
        for domain in ('retail', 'airline', 'telecom'):
            loaded, task, _ = load(next(i for i in PROFILE['tasks'] if i['domain'] == domain))
            env = registry.get_env_constructor(domain)(**language_environment_kwargs(loaded))
            budget = TokenizedBudget(record=lambda v: emit(dict(v, profile=model, domain=domain)))
            a = NativeLoopAgent(env.get_tools(), env.get_policy(), budget=budget)
            schema = build_registry(None, builtins=False, extra=[Tool(t.name,
                t.openai_schema['function']['description'], t.openai_schema['function']['parameters'], lambda: None)
                for t in env.get_tools()]).schema()
            initial = [{'role': 'system', 'content': a.system_prompt},
                       {'role': 'user', 'content': 'Hello, please help with my account.'}]
            budget.prepare(initial, schema, 1, PROFILE['output_tokens'])
            continued = [*initial,
                {'type': 'function_call', 'call_id': 'tokenizer-preflight-done',
                 'name': 'done', 'arguments': json.dumps({'answer': 'Please confirm.'})},
                {'type': 'function_call_output', 'call_id': 'tokenizer-preflight-done',
                 'output': 'Please confirm.'},
                {'role': 'assistant', 'content': 'Please confirm.'},
                {'role': 'user', 'content': 'Yes, please continue.'}]
            budget.record = lambda v: emit(dict(v, profile=model, domain=domain,
                                               phase='continued_tool_history'))
            budget.prepare(continued, schema, len(continued)-1, PROFILE['output_tokens'])
    for model in (PROFILE['user_model'],):
        start = time.monotonic()
        out = generate(model=model, messages=[UserMessage.text('Reply only READY.')],
                       tools=None, reasoning_effort='low', max_tokens=256)
        if not out.content:
            raise ValueError(f'Empty simulator/judge probe: {model}')
        emit({'kind': 'preflight_judge', 'model': model, 'response': out.content,
              'duration_seconds': time.monotonic()-start})


def task_run(index, model):
    from loguru import logger
    logger.remove()
    logger.add(sys.stderr, level='WARNING')
    from tau2.registry import registry
    from tau2.runner.build import build_text_orchestrator
    from tau2.multilingual.runtime import language_environment_kwargs
    from tau2.evaluator.evaluator import evaluate_simulation, EvaluationType
    from agent_loop.providers import TRACKER, default_model
    from evals.tau.adapter import NativeLoopAgent
    from evals.tau.context import TokenizedBudget
    if os.environ.get('PROVIDER') != 'qwen' or os.environ.get('FALLBACK') != 'none' or default_model() != model:
        raise ValueError('Requested model differs from the actual native provider configuration')
    item = PROFILE['tasks'][index]
    started = time.monotonic()
    record = lambda value: emit(dict(value, index=index, domain=item['domain'], task_id=item['id']))
    registry.register_agent_factory(lambda *, tools, domain_policy, **unused: NativeLoopAgent(
        tools, domain_policy, max_steps=PROFILE['max_native_steps_per_reply'],
        output_tokens=PROFILE['output_tokens'], wait_seconds=PROFILE['episode_seconds'], record=record,
        budget=TokenizedBudget(record=record)),
        'agent_loop_native')
    loaded, task, context = load(item)
    cfg = config(item, model)
    record({'kind': 'task_config', 'config': cfg.model_dump(mode='json'),
            'native_provider': os.environ['PROVIDER'], 'native_model': default_model(),
            'language_context': context.model_dump(mode='json')})
    orch = build_text_orchestrator(cfg, task, seed=PROFILE['seed'], language_context=context)
    try:
        sim = orch.run()
        sim.policy = orch.environment.get_policy()
        sim.language_context = orch.call_context.language
        record({'kind': 'ungraded_simulation', 'simulation': sim.model_dump(mode='json'),
                'agent_usage': asdict(TRACKER.total), 'agent_calls': TRACKER.calls})
        sim.reward_info = evaluate_simulation(simulation=sim, task=task, evaluation_type=EvaluationType.ALL,
            solo_mode=False, domain=item['domain'], env_kwargs=language_environment_kwargs(loaded),
            communicate_scoring=orch.call_context.communicate_scoring,
            customer_language=context.provider_language)
        record({'kind': 'task_result', 'simulation': sim.model_dump(mode='json'),
                'elapsed_seconds': time.monotonic()-started,
                'agent_usage': asdict(TRACKER.total), 'agent_calls': TRACKER.calls})
    finally:
        orch.agent.stop()


def lane(model):
    deadline = time.monotonic() + PROFILE['lane_seconds']
    emit({'kind': 'lane_started', 'model': model, 'profile': PROFILE})
    for index, item in enumerate(PROFILE['tasks']):
        remaining = deadline-time.monotonic()
        if remaining <= 0:
            emit({'kind': 'not_started', 'index': index, **item, 'reason': 'global_deadline'})
            continue
        emit({'kind': 'task_started', 'index': index, **item})
        proc = subprocess.Popen([sys.executable, '-m', 'evals.tau.worker', 'task', '--index', str(index), '--model', model])
        try:
            code = proc.wait(timeout=min(remaining, PROFILE['task_process_seconds']))
            emit({'kind': 'task_process_exit', 'index': index, 'returncode': code})
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            emit({'kind': 'task_timeout', 'index': index, **item, 'reason': 'wall_clock_limit'})
    emit({'kind': 'lane_completed', 'model': model})


def main():
    if not Path('/.dockerenv').exists():
        raise SystemExit('Use the container launcher')
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['validate', 'preflight', 'task', 'lane'])
    p.add_argument('--index', type=int, default=0)
    p.add_argument('--model', default='qwen4')
    args = p.parse_args()
    try:
        if args.mode == 'validate': validate()
        elif args.mode == 'preflight': preflight()
        elif args.mode == 'task': task_run(args.index, args.model)
        else: lane(args.model)
    except Exception as exc:
        emit({'kind': 'worker_error', 'mode': args.mode, 'index': args.index,
              'error': f'{type(exc).__name__}: {exc}',
              'bounded_end_to_end_reward': 0 if args.mode == 'task' else None})
        traceback.print_exc(file=sys.stderr)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
