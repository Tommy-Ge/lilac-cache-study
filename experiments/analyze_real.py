"""Does low self-consistency point at the cached templates that are wrong?

For one run it joins three things:
  * the parsed output vs ground truth: per output template, how many of its
    lines carry a template text different from the ground truth (wrong lines,
    same definition as wrong_lines.py);
  * queries_<dataset>.jsonl: which query created which template;
  * consistency_<dataset>.jsonl: the agreement score of each query.

--label assign counts only the lines that would have to move to fix the
grouping (see misplaced); it is the steadiest of the three.

--label group switches the definition of a wrong line from "template text
differs from the ground truth" to "the line sits in a group that is not exactly
its ground-truth group" (the GA definition). Text differences are often just
annotation conventions ('<*>' vs <*>), while grouping errors are what change
event IDs for downstream tasks.

A template's score is the lowest agreement among the queries that map to it.
It then reports AUROC of (1 - agreement) for "template has wrong lines", and
how many wrong lines a reviewer would fix by checking the top-k templates under
four orderings: random, most lines first, least consistent first, and the
upper bound (most wrong lines first).

Run from the repository root:
    .venv/bin/python experiments/analyze_real.py gpt-4o-mini OpenSSH Hadoop
    .venv/bin/python experiments/analyze_real.py --label group gpt-4o-mini OpenSSH Hadoop
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

BUDGETS = (5, 10, 20)


def auroc(scores, labels):
    scores, labels = np.asarray(scores, float), np.asarray(labels, bool)
    positives, negatives = labels.sum(), (~labels).sum()
    if positives == 0 or negatives == 0:
        return float('nan')
    ranks = pd.Series(scores).rank(method='average').values
    return (ranks[labels].sum() - positives * (positives + 1) / 2) / (positives * negatives)


def misgrouped(parsed, truth):
    """True for each line whose parsed group differs from its ground-truth group."""
    pair = pd.DataFrame({'p': parsed, 'g': truth})
    together = pair.groupby(['p', 'g'])['p'].transform('size')
    return ((together != pair.groupby('p')['p'].transform('size'))
            | (together != pair.groupby('g')['g'].transform('size'))).values


def misplaced(parsed, truth):
    """True for each line that would have to move to make the grouping right.

    This is partition distance (Gusfield 2002): parsed groups and ground-truth
    groups are matched one to one so that the matched pairs share as many
    lines as possible (Hungarian algorithm); a line is correct only if its
    (parsed, truth) pair is matched. The number of misplaced lines is the
    fewest lines that must move to turn one grouping into the other. Unlike
    the GA definition, four odd lines in a 140,000-line group count as four
    errors, not 140,000.

    Until 2026-11-22 this used a greedy approximation (a pair counted as
    correct if it was the largest in both its groups); it matched the exact
    value on 24 of 28 model-dataset runs and was at most 8 lines higher.
    """
    pair = pd.DataFrame({'p': parsed, 'g': truth})
    counts = pair.groupby(['p', 'g']).size().reset_index(name='n')
    p_index = {x: i for i, x in enumerate(counts['p'].unique())}
    g_index = {x: i for i, x in enumerate(counts['g'].unique())}
    shared = np.zeros((len(p_index), len(g_index)))
    shared[counts['p'].map(p_index), counts['g'].map(g_index)] = counts['n']
    rows, cols = linear_sum_assignment(shared, maximize=True)
    p_names, g_names = list(p_index), list(g_index)
    matched = {(p_names[r], g_names[c]) for r, c in zip(rows, cols) if shared[r, c] > 0}
    return ~pd.Series(list(zip(pair['p'], pair['g']))).isin(matched).values


def is_wrong(parsed, truth, label):
    if label == 'group':
        return misgrouped(parsed, truth)
    if label == 'assign':
        return misplaced(parsed, truth)
    return parsed != truth


def analyze(variant, dataset, label='text'):
    run_dir = f'result/result_LILAC_full_32_3_{variant}'
    gt = pd.read_csv(f'full_dataset/{dataset}/{dataset}_full.log_structured.csv',
                     usecols=['Content', 'EventTemplate'], dtype=str)
    parsed = pd.read_csv(f'{run_dir}/{dataset}_full.log_structured.csv', usecols=['EventTemplate'], dtype=str)
    lines = pd.DataFrame({'content': gt['Content'].values, 'parsed': parsed['EventTemplate'].values,
                          'wrong': is_wrong(parsed['EventTemplate'].values, gt['EventTemplate'].values, label)})
    templates = lines.groupby('parsed').agg(lines=('wrong', 'size'), wrong_lines=('wrong', 'sum'))

    with open(f'{run_dir}/queries_{dataset}.jsonl') as f:
        queries = [json.loads(line) for line in f]
    with open(f'{run_dir}/consistency_{dataset}.jsonl') as f:
        agreement = {row['order']: row['agreement'] for row in map(json.loads, f)}
    first = lines[lines['content'].isin({q['log'] for q in queries})].drop_duplicates('content')
    owner = dict(zip(first['content'], first['parsed']))
    templates['agreement'] = 1.0
    templates['queries'] = 0
    for query in queries:
        template = owner.get(query['log'])
        if template is None:
            continue
        templates.loc[template, 'queries'] += 1
        templates.loc[template, 'agreement'] = min(templates.loc[template, 'agreement'],
                                                   agreement.get(query['order'], 1.0))

    templates['is_wrong'] = templates['wrong_lines'] > 0
    total_wrong = int(templates['wrong_lines'].sum())

    # Lines also wrong in the oracle run come from the cache, the rest from the LLM.
    oracle = pd.read_csv(f'result/result_LILAC_full_32_3_oracle/{dataset}_full.log_structured.csv',
                         usecols=['EventTemplate'], dtype=str)
    cache_caused = lines['wrong'] & is_wrong(oracle['EventTemplate'].values, gt['EventTemplate'].values, label)
    # Stricter: wrong in both runs with the same template, so the error cannot
    # come from a different LLM answer (e.g. a split the oracle did not make).
    cache_strict = cache_caused & (lines['parsed'].values == oracle['EventTemplate'].values)
    flagged = lines['parsed'].map(templates['agreement']) < 1
    row = {'dataset': dataset, 'variant': variant, 'label': label, 'templates': len(templates),
           'wrong_templates': int(templates['is_wrong'].sum()), 'lines': len(lines),
           'wrong_lines': total_wrong, 'queries': len(queries),
           'inconsistent_queries': sum(a < 1 for a in agreement.values()),
           'auroc': round(auroc(1 - templates['agreement'], templates['is_wrong']), 3),
           'cache_caused_wrong': int(cache_caused.sum()),
           'cache_caused_flagged': int((cache_caused & flagged).sum()),
           'cache_strict_wrong': int(cache_strict.sum()),
           'cache_strict_flagged': int((cache_strict & flagged).sum()),
           'llm_caused_wrong': int((lines['wrong'] & ~cache_caused).sum()),
           'llm_caused_flagged': int((lines['wrong'] & ~cache_caused & flagged).sum())}
    orders = {
        'frequency': templates.sort_values('lines', ascending=False),
        'consistency': templates.sort_values(['agreement', 'lines'], ascending=[True, False]),
        'upper_bound': templates.sort_values('wrong_lines', ascending=False),
    }
    for k in BUDGETS:
        row[f'random@{k}'] = round(min(k, len(templates)) * templates['wrong_lines'].mean())
        for name, ordered in orders.items():
            row[f'{name}@{k}'] = int(ordered['wrong_lines'].head(k).sum())
    worst = templates.sort_values('wrong_lines', ascending=False).head(8)
    return row, worst


if __name__ == '__main__':
    args = sys.argv[1:]
    label = 'text'
    if args[0] == '--label':
        label, args = args[1], args[2:]
    variant, *datasets = args
    rows = []
    for dataset in datasets:
        row, worst = analyze(variant, dataset, label)
        rows.append(row)
        print(f'\n== {dataset}: templates with the most wrong lines ==')
        print(worst[['lines', 'wrong_lines', 'agreement', 'queries']].to_string())
    table = pd.DataFrame(rows)
    print('\n' + table.T.to_string(header=False))
    suffix = '' if label == 'text' else f'_{label}'
    table.to_csv(f'experiments/results/real_{variant}_confidence{suffix}.csv', index=False)
