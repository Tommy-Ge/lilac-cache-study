"""Simulate a reviewer who checks the top-k cached templates and fixes them.

An idealized reviewer looks at each checked template and moves every line in
it to its correct group: the parsed group that already holds that event
correctly (the largest pair, as in analyze_real.misplaced), or a new group
for the event if none does. Unchecked templates stay as parsed. The script
then recomputes GA and the misplaced-line count.

This is offline: the fix is applied to the finished output, so it does not
model how a corrected cache would change later matching.

Run from the repository root (after template_features.py):
    .venv/bin/python experiments/simulate_review.py deepseek-chat OpenSSH Hadoop
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, 'experiments')
from analyze_real import misgrouped, misplaced  # noqa: E402
from review_ranking import orders  # noqa: E402

BUDGETS = (5, 10, 20)
ORDERS = ('frequency', 'consistency', 'combined_v1', 'combined', 'upper_bound')


def correct_owner(parsed, truth):
    """event -> the parsed group that holds it correctly, if any."""
    wrong = misplaced(parsed, truth)
    ok = pd.DataFrame({'p': parsed[~wrong], 'g': truth[~wrong]}).drop_duplicates('g')
    return dict(zip(ok['g'], ok['p']))


def simulate(variant, dataset):
    gt = pd.read_csv(f'full_dataset/{dataset}/{dataset}_full.log_structured.csv',
                     usecols=['EventTemplate'], dtype=str)['EventTemplate'].values
    parsed = pd.read_csv(f'result/result_LILAC_full_32_3_{variant}/{dataset}_full.log_structured.csv',
                         usecols=['EventTemplate'], dtype=str)['EventTemplate'].values
    owner = correct_owner(parsed, gt)
    fixed_label = np.array([owner.get(g, 'fixed::' + str(g)) for g in gt], dtype=object)
    features = pd.read_csv(f'experiments/results/features/{variant}_{dataset}.csv')
    ranked = orders(features)
    rows = [{'dataset': dataset, 'order': 'none', 'k': 0,
             'GA': round(1 - misgrouped(parsed, gt).mean(), 4), 'misplaced': int(misplaced(parsed, gt).sum())}]
    for name in ORDERS:
        for k in BUDGETS:
            checked = set(ranked[name]['template'].head(k))
            mask = pd.Series(parsed).isin(checked).values
            labels = np.where(mask, fixed_label, parsed)
            rows.append({'dataset': dataset, 'order': name, 'k': k,
                         'GA': round(1 - misgrouped(labels, gt).mean(), 4),
                         'misplaced': int(misplaced(labels, gt).sum())})
    return rows


if __name__ == '__main__':
    variant, *datasets = sys.argv[1:]
    rows = []
    for dataset in datasets:
        rows += simulate(variant, dataset)
        print(pd.DataFrame(rows)[lambda x: x.dataset == dataset].to_string(index=False), flush=True)
    pd.DataFrame(rows).to_csv(f'experiments/results/simulate_review_{variant}.csv', index=False)
