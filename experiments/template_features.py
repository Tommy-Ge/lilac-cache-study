"""Per-template features for ranking cached templates for human review.

For one run and dataset it writes experiments/results/features/<variant>_<dataset>.csv
with one row per parsed template:
  lines, wrong          lines in the template, and how many are misplaced (label)
  agreement             lowest self-consistency of the queries mapped to it
  bigger_sibling        a larger template differs from it in exactly one token
  swallow_lines         lines whose extra words exceed the template's usual ones
  swallow_patterns      how many distinct extra-word patterns those lines show
  patterns              distinct extra-word patterns over all lines
  majority_lines        lines in the most common extra-word pattern

Extra words: digits and alphanumeric tokens with a digit are masked, then the
alphabetic words (2+ letters) of the log that are not words of the template
are kept in order. A wildcard that only covers values gives no extra words; a
wildcard that swallowed part of a longer template gives words such as
"bufend" or "space". Lines whose extra words outnumber those of the
template's most common pattern are counted in swallow_lines.

Nothing here reads the ground truth except the `wrong` label.

Run from the repository root:
    .venv/bin/python experiments/template_features.py deepseek-chat OpenSSH Hadoop
"""
import json
import os
import re
import sys
from collections import defaultdict

import pandas as pd

sys.path.insert(0, 'experiments')
from analyze_real import misplaced  # noqa: E402
from sibling_signal import siblings  # noqa: E402

WORD = re.compile(r'[A-Za-z]{2,}')
OUT = 'experiments/results/features'


def agreement_by_template(run_dir, dataset, lines):
    if not os.path.exists(f'{run_dir}/consistency_{dataset}.jsonl'):
        return defaultdict(lambda: float('nan'))  # not scored: consistency orders are undefined
    with open(f'{run_dir}/queries_{dataset}.jsonl') as f:
        queries = [json.loads(line) for line in f]
    with open(f'{run_dir}/consistency_{dataset}.jsonl') as f:
        agreement = {row['order']: row['agreement'] for row in map(json.loads, f)}
    logs = {q['log'] for q in queries}
    first = lines[lines['content'].isin(logs)].drop_duplicates('content')
    owner = dict(zip(first['content'], first['parsed']))
    result = defaultdict(lambda: 1.0)
    for q in queries:
        t = owner.get(q['log'])
        if t is not None:
            result[t] = min(result[t], agreement.get(q['order'], 1.0))
    return result


def features(variant, dataset):
    run_dir = f'result/result_LILAC_full_32_3_{variant}'
    gt = pd.read_csv(f'full_dataset/{dataset}/{dataset}_full.log_structured.csv',
                     usecols=['Content', 'EventTemplate'], dtype=str)
    parsed = pd.read_csv(f'{run_dir}/{dataset}_full.log_structured.csv', usecols=['EventTemplate'], dtype=str)
    lines = pd.DataFrame({'content': gt['Content'].fillna('').values,
                          'parsed': parsed['EventTemplate'].values})
    lines['wrong'] = misplaced(lines['parsed'].values, gt['EventTemplate'].values)
    lines['skeleton'] = lines['content'].str.replace(r'\b\w*\d\w*\b', '0', regex=True)

    t = lines.groupby('parsed').agg(lines=('wrong', 'size'), wrong=('wrong', 'sum'))
    agreement = agreement_by_template(run_dir, dataset, lines)
    t['agreement'] = [agreement[x] for x in t.index]

    family = siblings(list(t.index), strict=True)
    t['bigger_sibling'] = [any(t.at[s, 'lines'] > n for s in family.get(x, ())) for x, n in zip(t.index, t['lines'])]

    shapes = lines.groupby(['parsed', 'skeleton']).size().reset_index(name='n')
    words = {x: set(WORD.findall(x.replace('<*>', ' '))) for x in t.index}
    shapes['extra'] = [tuple(w for w in WORD.findall(s) if w not in words[p])
                       for p, s in zip(shapes['parsed'], shapes['skeleton'])]
    patterns = shapes.groupby(['parsed', 'extra'])['n'].sum().reset_index()
    patterns['k'] = patterns['extra'].map(len)
    swallow_lines, swallow_patterns, n_patterns, majority = {}, {}, {}, {}
    for template, group in patterns.groupby('parsed'):
        usual = group.loc[group['n'].idxmax(), 'k']
        extra = group[group['k'] > usual]
        swallow_lines[template] = int(extra['n'].sum())
        swallow_patterns[template] = len(extra)
        n_patterns[template] = len(group)
        majority[template] = int(group['n'].max())
    t['swallow_lines'] = pd.Series(swallow_lines)
    t['swallow_patterns'] = pd.Series(swallow_patterns)
    t['patterns'] = pd.Series(n_patterns)
    t['majority_lines'] = pd.Series(majority)
    t.index.name = 'template'
    os.makedirs(OUT, exist_ok=True)
    t.to_csv(f'{OUT}/{variant}_{dataset}.csv')
    return t


if __name__ == '__main__':
    variant, *datasets = sys.argv[1:]
    for dataset in datasets:
        t = features(variant, dataset)
        print(f'{dataset}: {len(t)} templates, {int(t.wrong.sum())} misplaced, '
              f'{int((t.swallow_lines > 0).sum())} with swallow lines')
