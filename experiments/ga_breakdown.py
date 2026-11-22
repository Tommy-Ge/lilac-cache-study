"""Attribute GA loss to ground-truth templates, and compare two oracle runs.

A ground-truth template counts for GA only if exactly one parsed template holds
its lines and that parsed template holds nothing else. Failures are either
"split" (several parsed templates) or "polluted" (one, shared with other lines).

Run from benchmark/evaluation:
    ../../.venv/bin/python ../../experiments/ga_breakdown.py Thunderbird oracle-limit8-widen oracle-limit4-widen
"""
import sys

import pandas as pd

dataset, *variants = sys.argv[1:]
gt_path = f'../../full_dataset/{dataset}/{dataset}_full.log_structured.csv'
gt = pd.read_csv(gt_path, usecols=['EventTemplate'], dtype=str)['EventTemplate'].values


def failures(variant):
    path = f'../../result/result_LILAC_full_32_3_{variant}/{dataset}_full.log_structured.csv'
    parsed = pd.read_csv(path, usecols=['EventTemplate'], dtype=str)['EventTemplate'].values
    pairs = pd.DataFrame({'gt': gt, 'parsed': parsed}).groupby(['gt', 'parsed']).size().rename('lines').reset_index()
    parsed_gts = pairs.groupby('parsed')['gt'].nunique()
    found = {}
    for template, group in pairs.groupby('gt'):
        if len(group) > 1:
            found[template] = ('split', group['lines'].sum(), group.sort_values('lines', ascending=False))
        elif parsed_gts[group['parsed'].iloc[0]] > 1:
            found[template] = ('polluted', group['lines'].sum(), group)
    return found


results = {variant: failures(variant) for variant in variants}
for variant, found in results.items():
    by_kind = {}
    for kind, lines, _ in found.values():
        by_kind.setdefault(kind, [0, 0])
        by_kind[kind][0] += 1
        by_kind[kind][1] += lines
    total = sum(lines for _, lines, _ in found.values())
    print(f'\n## {variant}: {total} lines fail GA ({1 - total / len(gt):.3f}), {by_kind}')
    for template, (kind, lines, group) in sorted(found.items(), key=lambda item: -item[1][1])[:6]:
        print(f'{lines:>9} {kind:<8} {template[:95]}')
        if kind == 'split':
            for _, row in group.head(3).iterrows():
                print(f"{row['lines']:>18} -> {row['parsed'][:90]}")

if len(variants) == 2:
    first, second = (results[v] for v in variants)
    print(f'\n## failing in {variants[0]} but fine in {variants[1]}')
    for template, (kind, lines, _) in sorted(first.items(), key=lambda item: -item[1][1]):
        if template not in second:
            print(f'{lines:>9} {kind:<8} {template[:95]}')
    print(f'\n## fine in {variants[0]} but failing in {variants[1]}')
    for template, (kind, lines, _) in sorted(second.items(), key=lambda item: -item[1][1]):
        if template not in first:
            print(f'{lines:>9} {kind:<8} {template[:95]}')
