"""List parsed templates that absorbed more than one ground-truth template."""
import sys

import pandas as pd

dataset = sys.argv[1]
gt = pd.read_csv(f'full_dataset/{dataset}/{dataset}_full.log_structured.csv', usecols=['EventTemplate'], dtype=str)
parsed = pd.read_csv(f'result/result_LILAC_full_32_3_oracle/{dataset}_full.log_structured.csv', usecols=['EventTemplate'], dtype=str)
df = pd.DataFrame({'gt': gt['EventTemplate'].values, 'parsed': parsed['EventTemplate'].values})

pairs = df.groupby(['parsed', 'gt']).size().rename('lines').reset_index()
sizes = pairs.groupby('parsed')['gt'].nunique()
merged = pairs[pairs['parsed'].isin(sizes[sizes > 1].index)]

print('parsed templates absorbing several ground-truth templates:', (sizes > 1).sum())
print('ground-truth templates involved:', merged['gt'].nunique())
print('lines involved:', merged['lines'].sum(), 'of', len(df))
print('lines whose text differs from ground truth:', (df['gt'] != df['parsed']).sum())
totals = merged.groupby('parsed')['lines'].sum().sort_values(ascending=False)
for template, lines in totals.head(5).items():
    print(f'\n{lines:>10}  PARSED {template[:100]}')
    for _, row in merged[merged['parsed'] == template].sort_values('lines', ascending=False).head(4).iterrows():
        print(f"{row['lines']:>10}  GT     {row['gt'][:100]}")
