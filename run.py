"""Command-line entry point for answer selection experiments."""
import argparse
from pathlib import Path

import numpy as np

from crowdselect.io import read, rows, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/paper.json')
    sub = parser.add_subparsers(dest='command', required=True)
    prepare = sub.add_parser('prepare')
    prepare.add_argument('--dataset', choices=['CrowdWSA', 'E2E'], required=True)
    prepare.add_argument('--raw', required=True)
    prepare.add_argument('--output', required=True)
    combine = sub.add_parser('combine')
    combine.add_argument('--human', required=True)
    combine.add_argument('--answers', required=True)
    combine.add_argument('--output', required=True)
    embed = sub.add_parser('embed')
    embed.add_argument('--candidates', required=True)
    embed.add_argument('--output', required=True)
    embed.add_argument('--device', default='cuda:0')
    select = sub.add_parser('select')
    select.add_argument('--dataset', choices=['CrowdWSA', 'E2E'], required=True)
    select.add_argument('--candidates', required=True)
    select.add_argument('--embeddings', required=True)
    select.add_argument('--output', required=True)
    source = sub.add_parser('sources')
    source.add_argument('--dataset', choices=['CrowdWSA', 'E2E'], required=True)
    source.add_argument('--instances', required=True)
    source.add_argument('--model', required=True)
    source.add_argument('--model-path')
    source.add_argument('--dtype', choices=['bfloat16', 'float16'])
    source.add_argument('--output', required=True)
    aggregate = sub.add_parser('aggregate')
    aggregate.add_argument('--dataset', choices=['CrowdWSA', 'E2E'], required=True)
    aggregate.add_argument('--candidates', required=True)
    aggregate.add_argument('--selections', required=True)
    aggregate.add_argument('--backend', choices=['QWEN', 'DEEPSEEK'], required=True)
    aggregate.add_argument('--output', required=True)
    evaluate = sub.add_parser('evaluate')
    evaluate.add_argument('--dataset', choices=['CrowdWSA', 'E2E'], required=True)
    evaluate.add_argument('--candidates', required=True)
    evaluate.add_argument('--gold', required=True)
    evaluate.add_argument('--selections', required=True)
    evaluate.add_argument('--generations', required=True)
    evaluate.add_argument('--backend', choices=['QWEN', 'DEEPSEEK'], required=True)
    evaluate.add_argument('--cleaning-root')
    evaluate.add_argument('--tgen-root')
    evaluate.add_argument('--comet-checkpoint')
    evaluate.add_argument('--device', default='cuda:0')
    evaluate.add_argument('--output', required=True)
    report = sub.add_parser('report')
    report.add_argument('--evaluations', nargs='+', required=True)
    report.add_argument('--output', required=True)
    plot = sub.add_parser('plot')
    plot.add_argument('--crowdwsa', required=True)
    plot.add_argument('--e2e', required=True)
    plot.add_argument('--output', required=True)
    case = sub.add_parser('cases')
    case.add_argument('--candidates', required=True)
    case.add_argument('--selections', required=True)
    case.add_argument('--generations', required=True)
    case.add_argument('--ids', nargs='+', required=True)
    case.add_argument('--output', required=True)
    args = parser.parse_args()
    config = read(args.config)
    if args.command == 'prepare':
        from crowdselect.data import prepare_crowdwsa, prepare_e2e
        (prepare_crowdwsa if args.dataset == 'CrowdWSA' else prepare_e2e)(args.raw, args.output)
    elif args.command == 'combine':
        from crowdselect.data import combine
        combine(args.human, args.answers, config, args.output)
    elif args.command == 'sources':
        from crowdselect.generation import source_generate
        source_generate(rows(args.instances), args.output, config, args.dataset,
                         args.model, args.model_path, args.dtype)
    elif args.command == 'embed':
        from crowdselect.embedding import embed
        texts = list(dict.fromkeys(c['text'] for p in rows(args.candidates) for c in p['candidates']))
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        write(output / 'texts.jsonl', [dict(text=text, index=i) for i, text in enumerate(texts)])
        np.save(output / 'vectors.npy', embed(texts, config['embedding'], args.device))
    elif args.command == 'select':
        from crowdselect.selection import bandwidths, select_pool
        pools = rows(args.candidates)
        directory = Path(args.embeddings)
        vectors = np.load(directory / 'vectors.npy', mmap_mode='r')
        index = {r['text']: r['index'] for r in rows(directory / 'texts.jsonl')}
        sigma = bandwidths(pools, vectors, index)
        seed_file = config['datasets'][args.dataset].get('random_seed_file')
        seed_schedule = read(Path(args.config).parent / seed_file) if seed_file else None
        def records():
            for pool in pools:
                z = vectors[[index[c['text']] for c in pool['candidates']]]
                yield from select_pool(pool, z, sigma[pool['crowd']], config, seed_schedule)
        write(args.output, records())
    elif args.command == 'aggregate':
        from crowdselect.generation import prepare_requests, local_generate, api_generate
        conditions, requests = prepare_requests(rows(args.candidates), rows(args.selections),
                                                 config['datasets'][args.dataset]['prompt'])
        write(str(args.output) + '.conditions.jsonl', conditions)
        (local_generate if args.backend == 'QWEN' else api_generate)(requests, args.output, config, args.dataset)
    elif args.command == 'evaluate':
        evaluate_run(args, config)
    elif args.command == 'report':
        from crowdselect.report import summarize, tables
        tables(summarize([r for path in args.evaluations for r in rows(path)]), args.output)
    elif args.command == 'plot':
        from crowdselect.report import plot
        plot({'CrowdWSA': rows(args.crowdwsa), 'E2E': rows(args.e2e)}, args.output)
    elif args.command == 'cases':
        pools = [p for p in rows(args.candidates) if p['id'] in args.ids]
        selections = [s for s in rows(args.selections) if s['id'] in args.ids]
        outputs = {r['request_key']: r for r in rows(args.generations)}
        result = [dict(type='pool', **p) for p in pools]
        result.extend(dict(type='selection', **s) for s in selections)
        # Conditions saved beside the generation file connect selections to outputs.
        conditions = rows(str(args.generations) + '.conditions.jsonl')
        result.extend(dict(type='output', **s, answer=outputs[s['request_key']]['answer'])
                      for s in conditions if s['id'] in args.ids)
        write(args.output, result)


def evaluate_run(args, config):
    from transformers import AutoTokenizer
    from crowdselect.generation import prepare_requests, prompt_for
    from crowdselect.metrics import load_comet, load_ser
    if args.dataset == 'CrowdWSA':
        score = load_comet(config['comet'], args.comet_checkpoint, args.device)
    else:
        if not args.cleaning_root or not args.tgen_root:
            raise ValueError('E2E requires --cleaning-root and --tgen-root')
        score = load_ser(args.cleaning_root, args.tgen_root)
    pools = rows(args.candidates)
    pool_index = {(p['crowd'], p['id']): p for p in pools}
    gold = {r['id']: r for r in rows(args.gold)}
    selections = rows(args.selections)
    template = config['datasets'][args.dataset]['prompt']
    conditions, _ = prepare_requests(pools, selections, template)
    key_index = {(s['crowd'], s['id'], s['method'], s['ratio'], s['random_seed']): s['request_key']
                 for s in conditions}
    outputs = {r['request_key']: r for r in rows(args.generations)}
    unique = {}
    for pool in pools:
        for candidate in pool['candidates']:
            unique[pool['id'], candidate['text']] = None
    for selection in conditions:
        unique[selection['id'], outputs[selection['request_key']]['answer']] = None
    keys = list(unique)
    values = score([gold[identity] for identity, _ in keys], [text for _, text in keys])
    scores = dict(zip(keys, values))
    tokenizer = AutoTokenizer.from_pretrained(config['qwen']['model'])
    def token_count(task):
        return len(tokenizer.apply_chat_template([dict(role='user', content=task)],
                                                 tokenize=True, add_generation_prompt=True))
    overhead = token_count(template.format(candidate_list=''))
    accounting = {}
    result = []
    for selection in selections:
        pool = pool_index[selection['crowd'], selection['id']]
        selected = [pool['candidates'][i]['text'] for i in selection['selected_indices']]
        if selection['method'] == 'EXTRACT':
            answer, cost = selected[0], 0
        else:
            key = key_index[selection['crowd'], selection['id'], selection['method'],
                            selection['ratio'], selection['random_seed']]
            answer = outputs[key]['answer']
            if key not in accounting:
                accounting[key] = token_count(prompt_for(pool, selection, template)) - overhead
            cost = accounting[key]
        result.append(dict(selection, backend=args.backend, score=scores[selection['id'], answer],
                            input_quality=float(np.mean([scores[selection['id'], text] for text in selected])),
                            candidate_tokens=cost))
    write(args.output, result)


if __name__ == '__main__':
    main()
