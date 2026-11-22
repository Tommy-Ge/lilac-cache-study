"""Run LILAC with a real LLM and record every query it makes.

Same parser and flags as oracle_run.py; only the oracle is replaced by a real
chat model (see llm_client.py for the endpoint).

Run from benchmark/evaluation:
    ../../.venv/bin/python ../../experiments/real_run.py --model gpt-4o-mini OpenSSH Hadoop
    ../../.venv/bin/python ../../experiments/real_run.py --model gpt-4o-mini --limit 8 --widen --nonempty OpenSSH

Besides the usual structured output it writes queries_<dataset>.jsonl: one line
per query with the log, the in-context examples, the raw answer and the
template LILAC kept. consistency.py and analyze_real.py read that file.
"""
import argparse
import json
import os
import re
import shutil
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import oracle_run  # noqa: E402  (installs the counting patches, sets sys.path)
import llm_client  # noqa: E402

import pandas as pd  # noqa: E402
from logparser.LILAC import LILAC as lilac_module  # noqa: E402
from evaluation.settings import benchmark_settings  # noqa: E402
from evaluation.utils.evaluator_main import evaluator, prepare_results  # noqa: E402

SHOT, EXAMPLE_SIZE = oracle_run.SHOT, oracle_run.EXAMPLE_SIZE
records = []
original_check = lilac_module.query_template_from_gpt_with_check


def recorded_check(log, regs_common=[], examples=[], model=None):
    oracle_run.counts['queries'] += 1
    llm_client.settings.last_answer = None
    template, normal = original_check(log, regs_common, examples, model)
    records.append({'order': len(records), 'log': log, 'examples': examples,
                    'answer': llm_client.settings.last_answer, 'template': template, 'normal': normal})
    return template, normal


lilac_module.query_template_from_gpt_with_check = recorded_check


def run(dataset, result_file, tag, output_dir, args):
    oracle_run.counts.clear()
    records.clear()
    setting = benchmark_settings[dataset]
    log_file = setting['log_file'].replace('_2k', '_full')
    indir = os.path.join('../../full_dataset/', os.path.dirname(log_file))
    queries_file = os.path.join(output_dir, f'queries_{dataset}.jsonl')
    # A half-finished earlier run would resume from its temp cache and lose the
    # queries made before the crash, so always start from scratch.
    shutil.rmtree(f'../../temp/lilac_temp_full_{SHOT}_{EXAMPLE_SIZE}_{tag}/{dataset}', ignore_errors=True)
    structured = os.path.join(output_dir, f'{dataset}_full.log_structured.csv')
    if os.path.exists(structured):
        os.remove(structured)

    parser = lilac_module.LogParser(
        log_format=setting['log_format'], indir=indir, outdir=output_dir, rex=[],
        data_type='full', shot=SHOT, example_size=EXAMPLE_SIZE, model=tag,
        selection_method='LILAC', refine_cache=args.refine, max_wildcard_tokens=args.limit,
        guard_merge=args.guard, widen_wildcards=args.widen, nonempty_wildcards=args.nonempty,
    )
    parser.parse(os.path.basename(log_file))
    with open(queries_file, 'w') as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')

    evaluator(
        dataset=dataset, input_dir='../../full_dataset/', output_dir=output_dir,
        log_file=log_file, LogParser=None, param_dict={}, otc=False, complex=0,
        frequent=0, result_file=result_file,
    )
    return dict(oracle_run.counts)


if __name__ == '__main__':
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument('--model', required=True)
    arg_parser.add_argument('--refine', action='store_true')
    arg_parser.add_argument('--guard', action='store_true')
    arg_parser.add_argument('--widen', action='store_true')
    arg_parser.add_argument('--nonempty', action='store_true')
    arg_parser.add_argument('--limit', type=int)
    arg_parser.add_argument('datasets', nargs='+')
    args = arg_parser.parse_args()

    llm_client.install(args.model)
    tag = re.sub(r'[^A-Za-z0-9._-]', '_', args.model) + ('-refine' if args.refine else '') \
        + ('-guard' if args.guard else '') + (f'-limit{args.limit}' if args.limit is not None else '') \
        + ('-widen' if args.widen else '') + ('-nonempty' if args.nonempty else '')
    output_dir = f'../../result/result_LILAC_full_{SHOT}_{EXAMPLE_SIZE}_{tag}'
    os.makedirs(output_dir, exist_ok=True)
    result_file = 'summary_[otc=False,complex=0,frequent=0].csv'
    if not os.path.exists(os.path.join(output_dir, result_file)):
        prepare_results(output_dir, False, 0, 0)

    report = {}
    for dataset in args.datasets:
        report[dataset] = run(dataset, result_file, tag, output_dir, args)
        report[dataset]['llm'] = dict(llm_client.stats)
    counts_file = os.path.join(output_dir, 'cache_counts.json')
    if os.path.exists(counts_file):
        with open(counts_file) as f:
            report = {**json.load(f), **report}
    with open(counts_file, 'w') as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(pd.read_csv(os.path.join(output_dir, result_file)).to_string(index=False))
