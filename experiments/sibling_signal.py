"""A cache-side risk signal: sibling templates.

Two cached templates are siblings when they have the same number of tokens and,
position by position, are equal or have <*> on one side, except for at most one
position where both are different constants. Siblings suggest a variable the
LLM kept as a constant (ntpd/gmond startup succeeded), which splits one event.
Only templates with a larger sibling are flagged (the largest member of a
family is usually the right one).

Reports, per dataset, how many misplaced lines sit in flagged templates, and
how many lines a reviewer would fix by checking the top-k flagged templates
(most lines first). --strict: siblings differ in exactly one position.

Run from the repository root:
    .venv/bin/python experiments/sibling_signal.py deepseek-chat OpenSSH Thunderbird
"""
import sys
from collections import defaultdict

import pandas as pd

sys.path.insert(0, 'experiments')
from analyze_real import misplaced  # noqa: E402


STRICT = '--strict' in sys.argv


def compatible(a, b, strict=None):
    if STRICT if strict is None else strict:  # exactly one differing position, everything else identical
        return sum(x != y for x, y in zip(a, b)) == 1
    constant_diffs = 0
    for x, y in zip(a, b):
        if x == y or x == '<*>' or y == '<*>':
            continue
        constant_diffs += 1
        if constant_diffs > 1:
            return False
    return True


def siblings(templates, strict=None):
    by_length = defaultdict(list)
    for t in templates:
        by_length[len(t.split())].append(t)
    family = defaultdict(set)
    for group in by_length.values():
        tokens = [t.split() for t in group]
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                if compatible(tokens[i], tokens[j], strict):
                    family[group[i]].add(group[j])
                    family[group[j]].add(group[i])
    return family


def run(variant, dataset):
    gt = pd.read_csv(f'full_dataset/{dataset}/{dataset}_full.log_structured.csv', usecols=['EventTemplate'], dtype=str)
    parsed = pd.read_csv(f'result/result_LILAC_full_32_3_{variant}/{dataset}_full.log_structured.csv',
                         usecols=['EventTemplate'], dtype=str)
    lines = pd.DataFrame({'p': parsed['EventTemplate'].values,
                          'wrong': misplaced(parsed['EventTemplate'].values, gt['EventTemplate'].values)})
    t = lines.groupby('p').agg(lines=('wrong', 'size'), wrong=('wrong', 'sum'))
    family = siblings(list(t.index))
    t['siblings'] = [len(family.get(x, ())) for x in t.index]
    # The largest member of a family is usually the right one; the lines to
    # move sit in the smaller members, so only those are flagged.
    biggest = {x: max(t.loc[list(family[x]), 'lines']) for x in family}
    t['has_bigger_sibling'] = [biggest.get(x, 0) > n for x, n in zip(t.index, t['lines'])]
    flagged = t[t.has_bigger_sibling]
    row = {'dataset': dataset, 'templates': len(t), 'flagged_templates': len(flagged),
           'wrong_lines': int(t.wrong.sum()), 'wrong_in_flagged': int(flagged.wrong.sum())}
    order = flagged.sort_values('lines', ascending=False)
    for k in (5, 10, 20):
        row[f'sibling@{k}'] = int(order.wrong.head(k).sum())
        row[f'upper@{k}'] = int(t.wrong.sort_values(ascending=False).head(k).sum())
    return row


if __name__ == '__main__':
    variant, *datasets = [a for a in sys.argv[1:] if a != '--strict']
    table = pd.DataFrame([run(variant, d) for d in datasets])
    print(table.to_string(index=False))
    print(table.drop(columns='dataset').sum().to_string())
    table.to_csv(f'experiments/results/sibling_{variant}{"_strict" if STRICT else ""}.csv', index=False)
