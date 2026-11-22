"""Compare analyze_real.misplaced (greedy mutual-max pairs) with exact partition distance (Gusfield 2002, optimal one-to-one matching). Run from the repository root."""
# Compare our misplaced-line count with partition distance (optimal one-to-one matching).
import sys; sys.path.insert(0, 'experiments')
import numpy as np, pandas as pd
from scipy.sparse import csr_matrix
from scipy.optimize import linear_sum_assignment
from analyze_real import misplaced
rows = []
for v in ['deepseek-chat', 'kimi-k3']:
    for d in ['OpenSSH','Hadoop','BGL','Linux','Mac','Apache','HPC','HealthApp','OpenStack','Proxifier','Zookeeper','HDFS','Spark','Thunderbird']:
        gt = pd.read_csv(f'full_dataset/{d}/{d}_full.log_structured.csv', usecols=['EventTemplate'], dtype=str)['EventTemplate'].values
        p = pd.read_csv(f'result/result_LILAC_full_32_3_{v}/{d}_full.log_structured.csv', usecols=['EventTemplate'], dtype=str)['EventTemplate'].values
        ours = int(misplaced(p, gt).sum())
        c = pd.DataFrame({'p': p, 'g': gt}).groupby(['p', 'g']).size().reset_index(name='n')
        pi = {x: i for i, x in enumerate(c.p.unique())}; gi = {x: i for i, x in enumerate(c.g.unique())}
        M = np.zeros((len(pi), len(gi))); M[c.p.map(pi), c.g.map(gi)] = c.n
        r, k = linear_sum_assignment(M, maximize=True)
        pdist = int(len(gt) - M[r, k].sum())
        rows.append({'model': v, 'dataset': d, 'lines': len(gt), 'ours': ours, 'partition_distance': pdist})
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv('experiments/results/partition_distance_check.csv', index=False)
