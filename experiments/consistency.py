"""Score every recorded LLM query by self-consistency.

For each query in queries_<dataset>.jsonl, the same prompt is sent N more times
at temperature T, and each answer goes through LILAC's own extraction,
post-processing and self-match check. Agreement is the share of samples that
give exactly the template LILAC kept from the greedy answer.

Run from benchmark/evaluation:
    ../../.venv/bin/python ../../experiments/consistency.py --model gpt-4o-mini --variant gpt-4o-mini OpenSSH Hadoop
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import oracle_run  # noqa: E402,F401  (sets sys.path)
import llm_client  # noqa: E402

from logparser.LILAC import gpt_query  # noqa: E402
from logparser.LILAC.LILAC import load_regs  # noqa: E402


def score(record, regs, samples, temperature):
    templates = []
    for sample in range(1, samples + 1):
        llm_client.settings.temperature = temperature
        llm_client.settings.sample = sample
        template, _ = gpt_query.query_template_from_gpt_with_check(record['log'], regs, record['examples'])
        templates.append(template)
    agreement = sum(t == record['template'] for t in templates) / samples
    return {'order': record['order'], 'log': record['log'], 'template': record['template'],
            'samples': templates, 'agreement': agreement, 'distinct': len(set(templates + [record['template']]))}


if __name__ == '__main__':
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument('--model', required=True)
    arg_parser.add_argument('--variant', required=True, help='suffix of the result directory, e.g. gpt-4o-mini')
    arg_parser.add_argument('--samples', type=int, default=5)
    arg_parser.add_argument('--temperature', type=float, default=0.7)
    arg_parser.add_argument('--workers', type=int, default=8)
    arg_parser.add_argument('datasets', nargs='+')
    args = arg_parser.parse_args()

    llm_client.install(args.model)
    regs = load_regs()
    output_dir = f'../../result/result_LILAC_full_32_3_{args.variant}'
    for dataset in args.datasets:
        with open(os.path.join(output_dir, f'queries_{dataset}.jsonl')) as f:
            # Single-token logs never reach the LLM, so there is nothing to sample.
            queries = [r for r in map(json.loads, f) if r['answer'] is not None]
        with ThreadPoolExecutor(args.workers) as pool:
            scored = list(pool.map(lambda r: score(r, regs, args.samples, args.temperature), queries))
        with open(os.path.join(output_dir, f'consistency_{dataset}.jsonl'), 'w') as f:
            for row in scored:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        low = sum(row['agreement'] < 1 for row in scored)
        print(f'{dataset}: {len(scored)} queries scored, {low} with agreement < 1')
    print(json.dumps(dict(llm_client.stats), indent=2))
