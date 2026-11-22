"""List the largest grouping errors of one run, with example logs.

A misgrouped line sits in a parsed group that is not exactly its ground-truth
group. Two shapes cause that:
  * merge: one parsed template covers lines of several ground-truth templates;
  * split: one ground-truth template is spread over several parsed templates.
For each of the largest cases this prints the templates on both sides, line
counts and one example log per ground-truth template, so a person can decide
whether the cache is at fault or the ground truth is inconsistent.

Run from the repository root:
    .venv/bin/python experiments/audit_groups.py deepseek-chat BGL 8
"""
import sys

import pandas as pd

sys.path.insert(0, 'experiments')
from analyze_real import misgrouped  # noqa: E402

variant, dataset, top = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8
gt = pd.read_csv(f'full_dataset/{dataset}/{dataset}_full.log_structured.csv',
                 usecols=['Content', 'EventTemplate'], dtype=str)
parsed = pd.read_csv(f'result/result_LILAC_full_32_3_{variant}/{dataset}_full.log_structured.csv',
                     usecols=['EventTemplate'], dtype=str)
lines = pd.DataFrame({'log': gt['Content'].values, 'p': parsed['EventTemplate'].values,
                      'g': gt['EventTemplate'].values})
lines['bad'] = misgrouped(lines['p'].values, lines['g'].values)
bad = lines[lines['bad']]
print(f'{dataset} / {variant}: {len(bad):,} misgrouped lines of {len(lines):,}\n')

pairs = bad.groupby(['p', 'g']).agg(n=('log', 'size'), example=('log', 'first')).reset_index()
merges = pairs.groupby('p').filter(lambda x: len(x) > 1)
splits = pairs.groupby('g').filter(lambda x: len(x) > 1)


def show(kind, frame, key, other):
    sizes = frame.groupby(key)['n'].sum().sort_values(ascending=False).head(top)
    for value, total in sizes.items():
        print(f'--- {kind} ({total:,} lines)  {key}={value[:150]}')
        for _, row in frame[frame[key] == value].sort_values('n', ascending=False).head(6).iterrows():
            print(f'    {row.n:>9,}  {other}={row[other][:120]}')
            print(f'               log: {row.example[:120]}')
    print()


print('====== MERGES: one parsed template, several ground-truth templates')
show('merge', merges, 'p', 'g')
print('====== SPLITS: one ground-truth template, several parsed templates')
show('split', splits, 'g', 'p')
