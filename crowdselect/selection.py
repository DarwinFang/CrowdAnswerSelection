"""Exact subset objectives and nearest-center selection."""
import itertools
import math
import random

import numpy as np

from .io import digest


def batches(k, m, size=4096):
    combinations = itertools.combinations(range(k), m)
    while batch := list(itertools.islice(combinations, size)):
        yield np.asarray(batch, dtype=np.int64)


def update(best, scores, subsets):
    value, chosen = best
    cursor = 0
    while cursor < len(scores):
        hits = np.flatnonzero(scores[cursor:] < value - 1e-12)
        if not len(hits):
            break
        index = cursor + int(hits[0])
        value, chosen = float(scores[index]), subsets[index].tolist()
        cursor = index + 1
    return value, chosen


def exact(z, m, sigma, batch_size=4096):
    z = np.asarray(z, dtype=np.float64)
    k = len(z)
    if not 1 <= m <= k or sigma <= 0:
        raise ValueError('Require 1 <= subset size <= pool size and positive bandwidth')
    centered = z - z.mean(axis=0)
    gram = centered @ centered.T
    distances = np.sum((z[:, None, :] - z[None, :, :]) ** 2, axis=2)
    kernel = np.exp(-distances / (2 * sigma ** 2))
    centered_kernel = kernel - kernel.mean(0)[None, :] - kernel.mean(1)[:, None] + kernel.mean()
    states = {name: (float('inf'), None) for name in ('MEAN', 'DIST', 'COVER')}
    for subsets in batches(k, m, batch_size):
        mean = np.maximum(gram[subsets[:, :, None], subsets[:, None, :]].mean((1, 2)), 0)
        dist = np.maximum(centered_kernel[subsets[:, :, None], subsets[:, None, :]].mean((1, 2)), 0)
        cover = distances[:, subsets].min(axis=2).mean(axis=0)
        for name, scores in [('MEAN', mean), ('DIST', dist), ('COVER', cover)]:
            states[name] = update(states[name], scores, subsets)
    return {name: subset for name, (_, subset) in states.items()}


def bandwidths(pools, vectors, text_index):
    distances = {}
    for pool in pools:
        z = np.asarray(vectors[[text_index[c['text']] for c in pool['candidates']]], dtype=np.float64)
        d = np.sqrt(np.sum((z[:, None, :] - z[None, :, :]) ** 2, axis=2))
        distances.setdefault(pool['crowd'], []).extend(d[np.triu_indices(len(z), 1)].tolist())
    result = {}
    for crowd, values in distances.items():
        values = np.asarray(values)
        sigma = float(np.median(values))
        if sigma <= 0:
            positive = values[values > 0]
            sigma = float(positive.min()) if len(positive) else 1.0
        result[crowd] = sigma
    return result


def random_order(k, crowd, identity, seed, seed_schedule=None):
    fixed = (seed_schedule or {}).get(crowd, {}).get(identity)
    value = fixed[str(seed)] if fixed is not None else digest([seed, crowd, identity])
    indices = list(range(k))
    random.Random(int(value, 16)).shuffle(indices)
    return indices


def select_pool(pool, z, sigma, config, seed_schedule=None):
    z = np.asarray(z, dtype=np.float64)
    k = len(z)
    distances = np.sum((z - z.mean(axis=0)) ** 2, axis=1)
    order = sorted(range(k), key=lambda j: (distances[j], j))
    common = {key: pool[key] for key in ('id', 'crowd')}
    def record(method, indices, ratio=None, seed=None):
        return dict(common, method=method, ratio=ratio, random_seed=seed,
                    selected_indices=indices, pool_size=k, selected_count=len(indices))
    output = [record('ALL', list(range(k)), 1.0),
              record('NEAR-1', [order[0]]), record('EXTRACT', [order[0]])]
    for ratio in config['retention']:
        m = math.ceil(k * ratio)
        chosen = exact(z, m, sigma)
        chosen['NEAR'] = sorted(order[:m])
        output.extend(record(name, indices, ratio) for name, indices in chosen.items())
        for seed in config['random_seeds']:
            indices = random_order(k, pool['crowd'], pool['id'], seed, seed_schedule)
            output.append(record('RANDOM', sorted(indices[:m]), ratio, seed))
    return output
