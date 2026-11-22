"""Collect every oracle run into results/cache_fix_summary.csv.

Run from the repository root:
    .venv/bin/python experiments/summarize.py
"""
import csv
import glob
import json
import os

rows = {}
for directory in sorted(glob.glob('result/result_LILAC_full_32_3_oracle*')):
    variant = os.path.basename(directory).replace('result_LILAC_full_32_3_', '')
    with open(f'{directory}/cache_counts.json') as f:
        counts = json.load(f)
    with open(f'{directory}/summary_[otc=False,complex=0,frequent=0].csv') as f:
        for row in csv.DictReader(f):
            count = counts.get(row['Dataset'], {})
            rows[variant, row['Dataset']] = {
                'variant': variant, 'dataset': row['Dataset'], 'identified_templates': row['identified_templates'],
                'GA': row['GA'], 'PA': row['PA'], 'FGA': row['FGA'], 'FTA': row['FTA'],
                # Runs from before the query counter: each query added exactly one template.
                'queries': count.get('queries', count.get('add_calls', '')), 'modify_calls': count.get('modify_calls', 0),
                'widen_calls': count.get('widen_calls', 0),
            }

with open('experiments/results/cache_fix_summary.csv', 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(next(iter(rows.values()))))
    writer.writeheader()
    writer.writerows(rows.values())
print(len(rows), 'rows')
