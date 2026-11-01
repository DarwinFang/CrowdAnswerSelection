"""Candidate generation and aggregation with local models or DeepSeek."""
from datetime import datetime
import json
import os
from pathlib import Path
import re
import time

from .io import append, digest, rows


def prompt_for(pool, selection, template):
    texts = [pool['candidates'][j]['text'] for j in selection['selected_indices']]
    return template.format(candidate_list='\n'.join(f'{j + 1}. {text}' for j, text in enumerate(texts)))


def prepare_requests(pools, selections, template):
    index = {(p['crowd'], p['id']): p for p in pools}
    conditions, requests = [], {}
    for selection in selections:
        pool = index[selection['crowd'], selection['id']]
        if selection['method'] == 'EXTRACT':
            continue
        task = prompt_for(pool, selection, template)
        key = digest(task)
        requests[key] = task
        conditions.append(dict(selection, request_key=key))
    return conditions, requests


def local_generate(requests, output, config, dataset):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    spec = dict(config['qwen'])
    spec['max_model_len'] = config['datasets'][dataset]['context_length']
    tokenizer = AutoTokenizer.from_pretrained(spec['model'])
    signature = digest(dict(backend=spec, dataset=config['datasets'][dataset]))
    done = {r['request_key']: r for r in rows(output)} if Path(output).exists() else {}
    if any(r['configuration'] != signature for r in done.values()):
        raise ValueError('Output contains a different generation configuration')
    pending = [(key, text) for key, text in requests.items() if key not in done]
    if not pending:
        return
    rendered = []
    for key, text in pending:
        tokens = tokenizer.apply_chat_template([dict(role='user', content=text)],
                                               tokenize=True, add_generation_prompt=True)
        if len(tokens) + config['datasets'][dataset]['max_tokens'] > spec['max_model_len']:
            raise ValueError('Aggregation prompt exceeds the model context')
        rendered.append((key, tokens))
    model = LLM(**spec)
    sampling = SamplingParams(temperature=0, seed=42, n=1, top_p=1.0,
                              max_tokens=config['datasets'][dataset]['max_tokens'],
                              skip_special_tokens=True)
    for start in range(0, len(rendered), 64):
        batch = rendered[start:start + 64]
        outputs = model.generate([dict(prompt_token_ids=tokens) for _, tokens in batch],
                                 sampling, use_tqdm=False)
        for (key, _), result in zip(batch, outputs):
            candidate = result.outputs[0]
            append(output, dict(request_key=key, configuration=signature, answer=candidate.text.strip(),
                                raw_output=candidate.text, finish_reason=candidate.finish_reason,
                                input_tokens=len(result.prompt_token_ids), output_tokens=len(candidate.token_ids)))


def api_generate(requests, output, config, dataset):
    import httpx
    key = os.environ['DEEPSEEK_API_KEY']
    spec = config['deepseek']
    parameters = {k: spec[k] for k in ('model', 'temperature', 'thinking')}
    parameters.update(max_tokens=config['datasets'][dataset]['max_tokens'], stream=False)
    signature = digest(dict(parameters=parameters, base_url=spec['base_url']))
    done = {r['request_key']: r for r in rows(output)} if Path(output).exists() else {}
    if any(r['configuration'] != signature for r in done.values()):
        raise ValueError('Output contains a different generation configuration')
    with httpx.Client(base_url=spec['base_url'], timeout=180,
                      headers={'Authorization': 'Bearer ' + key}) as client:
        for identity, text in requests.items():
            if identity in done:
                continue
            for attempt in range(6):
                response = client.post('/chat/completions', json=dict(parameters,
                                       messages=[dict(role='user', content=text)]))
                if response.status_code in (429, 500, 502, 503, 504) and attempt < 5:
                    time.sleep(min(2 ** attempt, 20))
                    continue
                response.raise_for_status()
                result = response.json()
                choice = result['choices'][0]
                if choice['finish_reason'] in ('aborted', 'insufficient_system_resource') and attempt < 5:
                    time.sleep(min(2 ** attempt, 20))
                    continue
                break
            answer = choice['message'].get('content') or ''
            append(output, dict(request_key=identity, configuration=signature, answer=answer.strip(),
                                raw_output=answer, finish_reason=choice['finish_reason'],
                                input_tokens=result['usage']['prompt_tokens'],
                                output_tokens=result['usage']['completion_tokens'],
                                response_model=result.get('model'),
                                system_fingerprint=result.get('system_fingerprint')))


def extract_response(raw):
    text = raw.strip()
    if '<think>' in text and '</think>' not in text:
        return ''
    if '<answer>' in text:
        matches = re.findall(r'<answer>(.*?)</answer>', text, re.S)
        return matches[-1].strip() if matches else ''
    if '</think>' in text:
        return text.rsplit('</think>', 1)[-1].strip()
    return text


def source_generate(instances, output, config, dataset, source_name, model_path=None, dtype=None):
    if source_name == 'Phi-3-small-8k-instruct':
        os.environ['VLLM_USE_V1'] = '0'
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig
    from vllm import LLM, SamplingParams
    spec = next(s for s in config['source_models'] if s['name'] == source_name)
    dtype = dtype or spec['dtype'][dataset]
    path = model_path or spec['model']
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    stops = set()
    for settings in (AutoConfig.from_pretrained(path, trust_remote_code=True),
                     GenerationConfig.from_pretrained(path), tokenizer):
        value = getattr(settings, 'eos_token_id', None)
        stops.update(value if isinstance(value, list) else [value] if value is not None else [])
    for token in {'gemma-2-9b-it': ['<end_of_turn>'],
                  'Phi-3-small-8k-instruct': ['<|end|>']}.get(source_name, []):
        token_id = tokenizer.convert_tokens_to_ids(token)
        if token_id is not None and token_id != tokenizer.unk_token_id:
            stops.add(token_id)
    task = config['datasets'][dataset]
    generation = config['source_generation']
    engine = dict(generation['engine'], max_model_len=task['source_context_length'])
    batch_size = generation['batch_size']
    signature = digest(dict(spec=spec, task=task['source_prompt'], dtype=dtype, engine=engine,
                            sampling=generation['sampling'], batch_size=batch_size,
                            max_tokens=task['source_max_tokens']))
    done = {r['id']: r for r in rows(output)} if Path(output).exists() else {}
    if any(r.get('configuration') != signature for r in done.values()):
        raise ValueError('Source output contains a different generation configuration')
    pending = [r for r in instances if r['id'] not in done]
    if not pending:
        return
    model = LLM(model=path, tokenizer=path, trust_remote_code=True, dtype=dtype, **engine)
    sampling = SamplingParams(**generation['sampling'], max_tokens=task['source_max_tokens'],
                              stop_token_ids=sorted(stops))
    for start in range(0, len(pending), batch_size):
        batch = pending[start:start + batch_size]
        prompts = []
        for row in batch:
            message = spec['control_prefix'] + task['source_prompt'].format(input=row['input'])
            tokens = tokenizer.apply_chat_template([dict(role='user', content=message)], tokenize=True,
                         add_generation_prompt=True, **dict(spec['template_kwargs'],
                         strftime_now=lambda fmt: datetime(2026, 10, 1).strftime(fmt)))
            prompts.append(dict(prompt_token_ids=tokens))
        for row, result in zip(batch, model.generate(prompts, sampling, use_tqdm=False)):
            candidate = result.outputs[0]
            append(output, dict(id=row['id'], model=source_name, configuration=signature,
                                raw_output=candidate.text, answer=extract_response(candidate.text),
                                finish_reason=candidate.finish_reason))
