"""One table of GA/PA/wrong lines for the oracle and real-LLM runs.

Run from the repository root:
    .venv/bin/python experiments/summarize_real.py deepseek-chat OpenSSH Hadoop BGL Linux Mac
"""
import sys

import pandas as pd

model, *datasets = sys.argv[1:]
variants = ['oracle', model, 'oracle-limit8-widen-nonempty', f'{model}-limit8-widen-nonempty']
rows = []
for variant in variants:
    summary = pd.read_csv(f'result/result_LILAC_full_32_3_{variant}/summary_[otc=False,complex=0,frequent=0].csv')
    summary = summary.drop_duplicates('Dataset', keep='last').set_index('Dataset')
    for dataset in datasets:
        if dataset not in summary.index:
            continue
        r = summary.loc[dataset]
        gt = pd.read_csv(f'full_dataset/{dataset}/{dataset}_full.log_structured.csv', usecols=['EventTemplate'], dtype=str)
        parsed = pd.read_csv(f'result/result_LILAC_full_32_3_{variant}/{dataset}_full.log_structured.csv',
                             usecols=['EventTemplate'], dtype=str)
        rows.append(dict(variant=variant, dataset=dataset, GA=r.GA, PA=r.PA, FGA=r.FGA, FTA=r.FTA,
                         templates=r.identified_templates,
                         wrong_lines=int((gt['EventTemplate'].values != parsed['EventTemplate'].values).sum())))
table = pd.DataFrame(rows)
table.to_csv(f'experiments/results/real_llm_summary.csv', index=False)
print(table.to_string(index=False))
