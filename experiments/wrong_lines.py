"""Count lines whose parsed template text differs from ground truth, per run.

GA can swing on a single line inside a huge group, so this is the steadier
number to compare runs by.

Run from the repository root:
    .venv/bin/python experiments/wrong_lines.py OpenSSH oracle oracle-limit8-widen-nonempty
"""
import sys

import pandas as pd

dataset, *variants = sys.argv[1:]
gt = pd.read_csv(f'full_dataset/{dataset}/{dataset}_full.log_structured.csv', usecols=['EventTemplate'], dtype=str)
for variant in variants:
    path = f'result/result_LILAC_full_32_3_{variant}/{dataset}_full.log_structured.csv'
    parsed = pd.read_csv(path, usecols=['EventTemplate'], dtype=str)
    wrong = gt['EventTemplate'].values != parsed['EventTemplate'].values
    print(f'{dataset:<12} {variant:<34} {wrong.sum():>9} of {len(gt)} lines wrong')
