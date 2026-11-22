"""Compare orders for reviewing cached templates under a budget of k templates.

Reads the per-template features written by template_features.py and reports,
per dataset and summed over the dev and test splits, how many misplaced lines
the top-k templates of each order hold (an idealized reviewer fixes every line
of a template they check).

Orders:
  random        expected value of k random templates
  frequency     most lines first
  consistency   lowest self-consistency first, ties by lines
  sibling       templates with a larger sibling (one token apart), by lines
  swallow       templates with at most SHAPES extra-word patterns, by lines
                outside the most common pattern
  subsumed      templates that another cached template matches in full (a
                stale, over-specific template next to a general one), by the
                smaller of the two templates' lines
  combined_v1   take turns between the swallow (merge) and sibling (split)
                orders, then fall back to frequency (first version, 2026-11-14)
  combined      take turns between the subsumed, swallow and sibling orders;
                frequency only after all three lists are used up. Chosen on
                the dev split on 2026-11-22, after combined_v1 failed on the
                Kimi test split: the frequency fallback filled the budget with
                large correct templates. Taking turns with consistency, or
                requiring the swallowed lines to change token count, was worse
                on the dev split for both models.
  upper_bound   most misplaced lines first

SHAPES and the combination were chosen on the dev split
(OpenSSH, Hadoop, BGL, Linux, Mac) only.

Run from the repository root:
    .venv/bin/python experiments/review_ranking.py deepseek-chat
"""
import re
import sys

import pandas as pd

DEV = ['OpenSSH', 'Hadoop', 'BGL', 'Linux', 'Mac']
TEST = ['Apache', 'HPC', 'HealthApp', 'OpenStack', 'Proxifier', 'Zookeeper', 'HDFS', 'Spark', 'Thunderbird']
BUDGETS = (5, 10, 20)
SHAPES = 3


def _pattern(template):
    tokens = template.split()
    return re.compile(r'\s*'.join('.*?'.join(re.escape(p) for p in tok.split('<*>')) for tok in tokens) + '$')


def subsumed(templates, lines):
    """Lines that could move for templates another template matches in full.

    When an over-specific template x sits next to a general template y that
    matches it, x and y are one event, and under the assign measure only the
    smaller group moves: min(lines of x, lines of the largest such y).
    """
    size = dict(zip(templates, lines))
    patterns = [(y, _pattern(y)) for y in templates if '<*>' in y]
    return [min(size[x], max([size[y] for y, r in patterns if y != x and r.match(x)], default=0))
            for x in templates]


def estimates(t):
    sibling = t['lines'].where(t['bigger_sibling'], 0)
    swallow = (t['lines'] - t['majority_lines']).where(t['patterns'] <= SHAPES, 0)
    consistency = t['lines'] * (1 - t['agreement'])
    return sibling, swallow, consistency


def round_robin(t, lists):
    picked, seen = [], set()
    iterators = [iter(x) for x in lists]
    while iterators:
        for it in list(iterators):
            for x in it:
                if x not in seen:
                    seen.add(x)
                    picked.append(x)
                    break
            else:
                iterators.remove(it)
    return t.set_index('template').loc[picked].reset_index()


def _signals_then_frequency(t, lists, frequency):
    head = round_robin(t, lists)
    rest = [x for x in frequency if x not in set(head['template'])]
    return pd.concat([head, t.set_index('template').loc[rest].reset_index()])


def orders(t):
    sibling, swallow, consistency = estimates(t)
    by = lambda score: t.assign(s=score).sort_values(['s', 'lines'], ascending=False)  # noqa: E731
    positive = lambda score: list(by(score)[by(score)['s'] > 0]['template'])  # noqa: E731
    shadowed = pd.Series(subsumed(list(t['template']), list(t['lines'])), index=t.index)
    frequency = list(t.sort_values('lines', ascending=False)['template'])
    return {
        'frequency': t.sort_values('lines', ascending=False),
        'consistency': t.sort_values(['agreement', 'lines'], ascending=[True, False]),
        'sibling': by(sibling),
        'swallow': by(swallow),
        'subsumed': by(shadowed),
        'combined_v1': round_robin(t, [positive(swallow), positive(sibling), frequency]),
        'combined': _signals_then_frequency(t, [positive(shadowed), positive(swallow), positive(sibling)], frequency),
        'upper_bound': t.sort_values('wrong', ascending=False),
    }


def evaluate(variant, dataset):
    t = pd.read_csv(f'experiments/results/features/{variant}_{dataset}.csv')
    row = {'dataset': dataset, 'split': 'dev' if dataset in DEV else 'test',
           'templates': len(t), 'misplaced': int(t['wrong'].sum())}
    for k in BUDGETS:
        row[f'random@{k}'] = round(min(k, len(t)) * t['wrong'].mean())
        for name, ordered in orders(t).items():
            row[f'{name}@{k}'] = int(ordered['wrong'].head(k).sum())
    return row


if __name__ == '__main__':
    variant = sys.argv[1]
    table = pd.DataFrame([evaluate(variant, d) for d in DEV + TEST])
    table.to_csv(f'experiments/results/review_ranking_{variant}.csv', index=False)
    names = ['random', 'frequency', 'consistency', 'sibling', 'swallow', 'subsumed', 'combined_v1', 'combined', 'upper_bound']
    for k in BUDGETS:
        print(f'\n== k={k}')
        print(table[['dataset', 'misplaced'] + [f'{n}@{k}' for n in names]].to_string(index=False))
        sums = table.groupby('split')[['misplaced'] + [f'{n}@{k}' for n in names]].sum()
        print(sums.to_string())
