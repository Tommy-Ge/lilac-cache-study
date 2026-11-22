"""Run LILAC with an oracle in place of the LLM.

The oracle returns the ground-truth template for every query, so whatever error
remains comes from the cache and post-processing, not from the LLM. The real
post-processing, self-match check, cache matching and cache updating all still
run; only the network call is replaced.

Run from benchmark/evaluation:
    ../../.venv/bin/python ../../experiments/oracle_run.py Zookeeper HPC HealthApp
    ../../.venv/bin/python ../../experiments/oracle_run.py --refine --guard --limit 8 --widen Zookeeper

--over-specific P simulates one LLM error: each <*> in the answer keeps its
concrete value with probability P. A perfect LLM never disagrees with itself, so
this is what gives cache refinement something to repair.
"""
import argparse
import json
import os
import random
import re
import sys
from collections import Counter

sys.path.append('../')

import pandas as pd

from logparser.LILAC import gpt_query
from logparser.LILAC import LILAC as lilac_module
from logparser.LILAC.parsing_cache import ParsingCache
from evaluation.settings import benchmark_settings
from evaluation.utils.evaluator_main import evaluator, prepare_results

SHOT, EXAMPLE_SIZE = 32, 3

counts = Counter()
original_add = ParsingCache.add_templates
original_modify = ParsingCache.modify
original_widen = ParsingCache.widen_wildcards
original_post_process = gpt_query.post_process_template


def counting_add(self, event_template, insert=True, relevant_templates=None):
    # The self-match check builds a throwaway cache and passes one argument.
    if relevant_templates is None:
        return original_add(self, event_template, insert, [])
    counts['add_calls'] += 1
    counts[f'add_insert={insert}'] += 1
    counts['add_with_relevant'] += int(len(relevant_templates) > 0)
    return original_add(self, event_template, insert, relevant_templates)


def counting_modify(self, similar_template, event_template):
    counts['modify_calls'] += 1
    return original_modify(self, similar_template, event_template)


def counting_widen(self, log, event_template):
    template_id = original_widen(self, log, event_template)
    counts['widen_calls'] += int(template_id is not None)
    return template_id


def counting_post_process(template, regs_common):
    counts['post_process_calls'] += 1
    return original_post_process(template, regs_common)


ParsingCache.add_templates = counting_add
ParsingCache.modify = counting_modify
ParsingCache.widen_wildcards = counting_widen
gpt_query.post_process_template = counting_post_process


def over_specific(template, log, probability):
    """Put the log's own values back into some wildcards of `template`."""
    pieces = template.split('<*>')
    match = re.fullmatch('(.*?)'.join(re.escape(piece) for piece in pieces), log, re.DOTALL)
    if match is None:
        return template
    rng = random.Random(log)
    answer = pieces[0]
    for value, piece in zip(match.groups(), pieces[1:]):
        answer += (value if rng.random() < probability else '<*>') + piece
    return answer


def run(dataset, result_file, model, output_dir, refine, limit, noise, guard, widen, nonempty):
    counts.clear()
    setting = benchmark_settings[dataset]
    log_file = setting['log_file'].replace('_2k', '_full')
    indir = os.path.join('../../full_dataset/', os.path.dirname(log_file))
    log_name = os.path.basename(log_file)

    gt = pd.read_csv(os.path.join(indir, log_name + '_structured.csv'), usecols=['Content', 'EventTemplate'], dtype=str)
    answers = dict(zip(gt['Content'], gt['EventTemplate']))
    del gt

    def oracle(log, examples=[], model=None):
        counts['queries'] += 1
        return over_specific(answers[log], log, noise) if noise else answers[log], True

    gpt_query.query_template_from_gpt = oracle

    parser = lilac_module.LogParser(
        log_format=setting['log_format'], indir=indir, outdir=output_dir, rex=[],
        data_type='full', shot=SHOT, example_size=EXAMPLE_SIZE, model=model,
        selection_method='LILAC', refine_cache=refine, max_wildcard_tokens=limit,
        guard_merge=guard, widen_wildcards=widen, nonempty_wildcards=nonempty,
    )
    parser.parse(log_name)

    evaluator(
        dataset=dataset, input_dir='../../full_dataset/', output_dir=output_dir,
        log_file=log_file, LogParser=None, param_dict={}, otc=False, complex=0,
        frequent=0, result_file=result_file,
    )
    return dict(counts)


if __name__ == '__main__':
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument('--refine', action='store_true')
    arg_parser.add_argument('--guard', action='store_true')
    arg_parser.add_argument('--widen', action='store_true')
    arg_parser.add_argument('--nonempty', action='store_true')
    arg_parser.add_argument('--limit', type=int)
    arg_parser.add_argument('--over-specific', type=float, default=0.0)
    arg_parser.add_argument('datasets', nargs='+')
    args = arg_parser.parse_args()

    model = 'oracle' + ('-refine' if args.refine else '') + ('-guard' if args.guard else '') \
        + (f'-limit{args.limit}' if args.limit is not None else '') + ('-widen' if args.widen else '') \
        + ('-nonempty' if args.nonempty else '') \
        + (f'-noise{args.over_specific}' if args.over_specific else '')
    output_dir = f'../../result/result_LILAC_full_{SHOT}_{EXAMPLE_SIZE}_{model}'
    os.makedirs(output_dir, exist_ok=True)
    result_file = 'summary_[otc=False,complex=0,frequent=0].csv'
    if not os.path.exists(os.path.join(output_dir, result_file)):
        prepare_results(output_dir, False, 0, 0)
    report = {dataset: run(dataset, result_file, model, output_dir, args.refine, args.limit, args.over_specific,
                           args.guard, args.widen, args.nonempty)
              for dataset in args.datasets}
    counts_file = os.path.join(output_dir, 'cache_counts.json')
    if os.path.exists(counts_file):
        with open(counts_file) as f:
            report = {**json.load(f), **report}
    with open(counts_file, 'w') as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
