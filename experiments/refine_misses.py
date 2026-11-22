"""Explain why cache refinement left a ground-truth template split.

Takes a noisy oracle run, finds ground-truth templates that ended up under
several parsed templates, and checks the two gates in add_templates: same
whitespace token count, and LCS similarity above 0.8.

Run from benchmark/evaluation:
    ../../.venv/bin/python ../../experiments/refine_misses.py oracle-refine-noise0.1 HealthApp
"""
import sys
from collections import Counter

sys.path.append('../')

import pandas as pd

from logparser.LILAC.parsing_cache import lcs_similarity

variant, dataset = sys.argv[1:3]
gt = pd.read_csv(f'../../full_dataset/{dataset}/{dataset}_full.log_structured.csv', usecols=['EventTemplate'], dtype=str)
parsed = pd.read_csv(f'../../result/result_LILAC_full_32_3_{variant}/{dataset}_full.log_structured.csv', usecols=['EventTemplate'], dtype=str)
df = pd.DataFrame({'gt': gt['EventTemplate'].values, 'parsed': parsed['EventTemplate'].values})

pairs = df.groupby(['gt', 'parsed']).size().rename('lines').reset_index()
reasons = Counter()
wrong_lines = Counter()
rows = []
for template, group in pairs.groupby('gt'):
    if template not in set(group['parsed']) and len(group) == 1:
        reasons['one wrong template, nothing to merge with'] += 1
        wrong_lines['one wrong template, nothing to merge with'] += group['lines'].sum()
        rows.append(('single', 0, group['lines'].sum(), template, group['parsed'].iloc[0]))
        continue
    for _, row in group[group['parsed'] != template].iterrows():
        a, b = template.split(), row['parsed'].split()
        if len(a) != len(b):
            reason = 'whitespace token counts differ'
        elif lcs_similarity(a, b) > 0.8:
            reason = 'similar enough, but never compared'
        else:
            reason = 'similarity at or below 0.8'
        reasons[reason] += 1
        wrong_lines[reason] += row['lines']
        rows.append((reason, lcs_similarity(a, b), row['lines'], template, row['parsed']))

print(f'{dataset} {variant}: {(df["gt"] != df["parsed"]).sum()} of {len(df)} lines differ from ground truth')
for reason, count in reasons.most_common():
    print(f'{count:>5} pairs {wrong_lines[reason]:>9} lines  {reason}')
for reason, sim, lines, template, wrong in sorted(rows, key=lambda r: -r[2])[:5]:
    print(f'\n{lines:>9} lines, sim {sim:.2f}, {reason}\n  GT     {template[:110]}\n  PARSED {wrong[:110]}')
