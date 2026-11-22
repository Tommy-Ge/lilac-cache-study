"""Measure how many tokens each <*> legitimately covers.

For every distinct log, matches it against its ground-truth template alone and
records the wildcard spans. Shows the smallest limit that would keep each log
matching, by lines and by distinct logs, so the limit can be judged without a run.

Run from benchmark/evaluation:
    ../../.venv/bin/python ../../experiments/wildcard_spans.py Zookeeper HPC HealthApp
"""
import sys

sys.path.append('../')

import pandas as pd

from logparser.LILAC.parsing_cache import required_span

LIMITS = (4, 8, 16, 32, 64)


for dataset in sys.argv[1:]:
    path = f'../../full_dataset/{dataset}/{dataset}_full.log_structured.csv'
    gt = pd.read_csv(path, usecols=['Content', 'EventTemplate'], dtype=str)
    pairs = gt.groupby(['EventTemplate', 'Content']).size().rename('lines').reset_index()
    pairs['span'] = [required_span(t, c) for t, c in zip(pairs['EventTemplate'], pairs['Content'])]
    print(f'\n## {dataset}: {len(gt)} lines, {len(pairs)} distinct logs, '
          f"{pairs['span'].isna().sum()} cannot match their own template")
    for limit in LIMITS:
        over = pairs[pairs['span'] > limit]
        print(f'limit {limit:>3}: {over["lines"].sum():>9} lines over limit, '
              f'{len(over):>8} distinct logs, {over["EventTemplate"].nunique():>5} templates')
