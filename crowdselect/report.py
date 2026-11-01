"""Tables and retention curves for the paper experiments."""
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from .io import write

ORDER = ['ALL', 'RANDOM', 'NEAR-1', 'MEAN', 'DIST', 'COVER', 'NEAR', 'EXTRACT']


def summarize(records):
    items = defaultdict(list)
    for row in records:
        key = (row['backend'], row['crowd'], row['method'], row['ratio'], row['id'])
        items[key].append(row)
    averaged = []
    for (backend, crowd, method, ratio, identity), values in items.items():
        averaged.append(dict(backend=backend, crowd=crowd, method=method, ratio=ratio, id=identity,
                              score=float(np.mean([v['score'] for v in values])),
                              input_quality=float(np.mean([v['input_quality'] for v in values])),
                              candidate_tokens=float(np.mean([v['candidate_tokens'] for v in values]))))
    groups = defaultdict(list)
    for row in averaged:
        groups[row['backend'], row['crowd'], row['method'], row['ratio']].append(row)
    summary = []
    for (backend, crowd, method, ratio), values in groups.items():
        summary.append(dict(backend=backend, crowd=crowd, method=method, ratio=ratio,
                            instances=len(values), score=float(np.mean([v['score'] for v in values])),
                            input_quality=float(np.mean([v['input_quality'] for v in values])),
                            candidate_tokens=float(np.mean([v['candidate_tokens'] for v in values]))))
    return summary


def tables(summary, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write(output / 'summary.jsonl', summary)
    with (output / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    for backend in ('QWEN', 'DEEPSEEK'):
        lines = ['Method & Human & LLM & Hybrid \\\\', '\\midrule']
        for method in ORDER:
            values = []
            for crowd in ('Human', 'LLM', 'Hybrid'):
                matches = [r for r in summary if r['backend'] == backend and r['crowd'] == crowd
                           and r['method'] == method and r['ratio'] in (.25, 1., None)]
                values.append(f"{matches[0]['score']:.2f}" if len(matches) == 1 else '--')
            lines.append(method + ' & ' + ' & '.join(values) + ' \\\\')
        (output / f'table_{backend.lower()}.tex').write_text('\n'.join(lines) + '\n')
    lines = ['Method & Human & LLM & Hybrid \\\\', '\\midrule']
    for method in ['ALL', 'RANDOM', 'MEAN', 'DIST', 'COVER', 'NEAR']:
        values = []
        for crowd in ('Human', 'LLM', 'Hybrid'):
            matches = [r for r in summary if r['backend'] == 'QWEN' and r['crowd'] == crowd
                       and r['method'] == method and r['ratio'] in (.25, 1.)]
            values.append(f"{matches[0]['input_quality']:.2f}" if len(matches) == 1 else '--')
        lines.append(method + ' & ' + ' & '.join(values) + ' \\\\')
    (output / 'table_inputs.tex').write_text('\n'.join(lines) + '\n')


def plot(summaries, output):
    import matplotlib.pyplot as plt
    styles = {'RANDOM': ('#6B7280', '-'), 'MEAN': ('#C8457A', '-'), 'DIST': ('#C8457A', '--'),
              'COVER': ('#3A72C4', '-'), 'NEAR': ('#2E8B57', '-')}
    plt.rcParams.update({'font.family': 'serif', 'font.size': 10, 'pdf.fonttype': 42})
    figure, axes = plt.subplots(1, len(summaries), figsize=(10, 3.5), squeeze=False)
    for axis, (dataset, summary) in zip(axes[0], summaries.items()):
        cells = {(r['backend'], r['crowd'], r['method'], r['ratio']): r for r in summary}
        settings = [(b, c) for b in ('QWEN', 'DEEPSEEK') for c in ('Human', 'LLM', 'Hybrid')]
        axis.axhline(0, color='#6B7280', linewidth=.8, label='ALL')
        for number, (method, (color, linestyle)) in enumerate(styles.items()):
            x, means, lower, upper = [], [], [], []
            ratios = [(1, .25), (2, .5), (3, .75), (4, 1.)]
            if method == 'NEAR':
                ratios.insert(0, (0, None))
            for position, ratio in ratios:
                name = 'NEAR-1' if ratio is None else 'ALL' if ratio == 1. else method
                values = [cells[b, c, name, ratio]['score'] - cells[b, c, 'ALL', 1.]['score']
                          for b, c in settings]
                mean = float(np.mean(values))
                x.append(position + (number - 2) * .08 if ratio not in (None, 1.) else position)
                means.append(mean)
                lower.append(mean - min(values))
                upper.append(max(values) - mean)
            axis.errorbar(x, means, yerr=[lower, upper], color=color, linestyle=linestyle,
                           marker='o', markersize=4, linewidth=1.3, capsize=3, label=method)
        axis.set_xticks(range(5), ['one answer', '25%', '50%', '75%', 'all answers'])
        axis.set_title(dataset + (' (ΔCOMET ↑)' if dataset == 'CrowdWSA' else ' (ΔSER ↓)'))
        axis.set_facecolor('#F5F5F5')
        axis.grid(color='white')
        axis.spines[['top', 'right']].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc='lower center', ncol=6, frameon=False)
    figure.tight_layout(rect=(0, .12, 1, 1))
    figure.savefig(output, bbox_inches='tight')
    plt.close(figure)
