"""Prepare Human, LLM, and Hybrid answer pools."""
from collections import OrderedDict
import csv
from pathlib import Path

import numpy as np

from .io import digest, rows, write


def tsv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream, delimiter='\t', strict=True))


def prepare_crowdwsa(raw, output):
    pools, gold, instances = [], [], []
    for subset in ('J1', 'T1', 'T2'):
        sources = tsv(Path(raw) / f'CrowdWSA2019_{subset}_jp_en.tsv')
        references = {r['sentence'].strip(): r['trueanswer'].strip()
                      for r in tsv(Path(raw) / f'CrowdWSA2019_{subset}_gt.tsv')}
        answers = {r['sentence'].strip(): [] for r in sources}
        seen = set()
        for row in tsv(Path(raw) / f'CrowdWSA2019_{subset}_label_anonymous.tsv'):
            worker, sentence, text = (row[key].strip() for key in ('worker', 'sentence', 'workeranswer'))
            if not worker or not text or (worker, sentence) in seen:
                continue
            seen.add((worker, sentence))
            answers[sentence].append(dict(text=text))
        for row in sources:
            sentence = row['sentence'].strip()
            identity = f'{subset}:{sentence}'
            instances.append(dict(id=identity, input=row['sentence_in_source_language_Japanese'].strip()))
            pools.append(dict(id=identity, crowd='Human', candidates=answers[sentence]))
            gold.append(dict(id=identity, src=instances[-1]['input'], reference=references[sentence]))
    write(Path(output) / 'candidates.jsonl', sorted(pools, key=lambda r: r['id']))
    write(Path(output) / 'instances.jsonl', sorted(instances, key=lambda r: r['id']))
    write(Path(output) / 'gold.jsonl', sorted(gold, key=lambda r: r['id']))


def prepare_e2e(csv_path, output):
    groups = OrderedDict()
    with Path(csv_path).open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            answers = groups.setdefault(row['mr'], [])
            if row['ref'].strip():
                answers.append(dict(text=row['ref']))
    eligible = [j for j, answers in enumerate(groups.values()) if 6 <= len(answers) <= 19]
    draw = set(np.random.default_rng(42).choice(eligible, size=300, replace=False).tolist())
    pools, instances, gold = [], [], []
    for j, (mr, answers) in enumerate(groups.items()):
        if j not in draw:
            continue
        identity = 'E2E-test-' + digest(mr)[:20]
        pools.append(dict(id=identity, crowd='Human', candidates=answers))
        instances.append(dict(id=identity, input=mr))
        gold.append(dict(id=identity, mr=mr))
    write(Path(output) / 'candidates.jsonl', pools)
    write(Path(output) / 'instances.jsonl', instances)
    write(Path(output) / 'gold.jsonl', gold)


def combine(human_path, answers_directory, config, output):
    human = rows(human_path)
    by_model = {}
    for spec in config['source_models']:
        name = spec['name']
        records = rows(Path(answers_directory) / f'{name}.jsonl')
        by_model[name] = {row['id']: row['answer'].strip() for row in records}
        if len(by_model[name]) != len(records):
            raise ValueError(f'Duplicate instance IDs for {name}')
    result = list(human)
    for crowd in ('LLM', 'Hybrid'):
        for pool in human:
            llm = [dict(text=by_model[s['name']][pool['id']], source=s['name'])
                   for s in config['source_models']]
            if any(not candidate['text'] for candidate in llm):
                raise ValueError('Empty source answer')
            result.append(dict(id=pool['id'], crowd=crowd,
                               candidates=llm if crowd == 'LLM' else pool['candidates'] + llm))
    write(output, result)
