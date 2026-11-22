"""Build the Loghub-2.0 oracle table: metrics, queries and wrong lines per run.

Run from the repository root after summarize.py:
    .venv/bin/python experiments/aggregate.py
"""
import csv

import pandas as pd

DATASETS = ['Proxifier', 'Apache', 'OpenSSH', 'HDFS', 'OpenStack', 'HPC', 'Zookeeper', 'HealthApp',
            'Hadoop', 'Spark', 'BGL', 'Linux', 'Mac', 'Thunderbird']
VARIANTS = ['oracle', 'oracle-widen-nonempty', 'oracle-limit8-widen', 'oracle-limit8-widen-nonempty',
            'oracle-limit4-widen-nonempty']
# The first small-dataset baseline summary was overwritten; this run has identical per-line output.
BASELINE_ALIAS = {'Zookeeper': 'oracle-limit1000000', 'HPC': 'oracle-limit1000000', 'HealthApp': 'oracle-limit1000000'}

with open('experiments/results/cache_fix_summary.csv') as f:
    summary = {(row['variant'], row['dataset']): row for row in csv.DictReader(f)}

rows = []
for dataset in DATASETS:
    gt = pd.read_csv(f'full_dataset/{dataset}/{dataset}_full.log_structured.csv', usecols=['EventTemplate'], dtype=str)
    gt = gt['EventTemplate'].values
    for variant in VARIANTS:
        source = BASELINE_ALIAS.get(dataset, variant) if variant == 'oracle' else variant
        parsed = pd.read_csv(f'result/result_LILAC_full_32_3_{source}/{dataset}_full.log_structured.csv',
                             usecols=['EventTemplate'], dtype=str)['EventTemplate'].values
        metrics = summary[source, dataset]
        rows.append({'dataset': dataset, 'variant': variant, 'lines': len(gt), 'wrong_lines': int((gt != parsed).sum()),
                     **{k: metrics[k] for k in ('identified_templates', 'GA', 'PA', 'FGA', 'FTA', 'queries')}})
    print(dataset, 'done', flush=True)

table = pd.DataFrame(rows)
table.to_csv('experiments/results/loghub2_oracle.csv', index=False)
for column in ('GA', 'PA', 'FGA', 'FTA', 'queries'):
    table[column] = table[column].astype(float)
print(table.groupby('variant', sort=False).agg(GA=('GA', 'mean'), PA=('PA', 'mean'), FGA=('FGA', 'mean'),
                                                FTA=('FTA', 'mean'), wrong_lines=('wrong_lines', 'sum'),
                                                queries=('queries', 'sum')).round(4).to_string())
