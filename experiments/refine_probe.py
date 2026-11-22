"""Check LILAC's cache refinement and the wildcard limit on small examples.

Feeds two logs of one template through LogParser.process_log, with a stub LLM
that answers inconsistently: it keeps the first user name as a constant and
abstracts the second. The paper says the second answer should refine the first.
Refinement stays off on the published path and works with refine_cache=True.

Run from benchmark/evaluation:
    ../../.venv/bin/python ../../experiments/refine_probe.py
"""
import sys

sys.path.append('../')

from logparser.LILAC import LILAC as lilac_module
from logparser.LILAC.parsing_cache import ParsingCache


def probe(logs_and_answers, refine_cache=False, guard_merge=False):
    answers = dict(logs_and_answers)
    lilac_module.query_template_from_gpt_with_check = lambda log, regs, examples, model: (answers[log], True)
    parser = lilac_module.LogParser(log_format='<Content>', shot=0, refine_cache=refine_cache)
    cache = ParsingCache(guard_merge=guard_merge)
    log_messages, log_templates = [], []
    for idx, (log, _) in enumerate(logs_and_answers):
        parser.process_log(cache, [log], log_messages, log_templates, idx, None, [], len(logs_and_answers))
    return cache.template_list


def direct(first, second):
    """Same two templates, forcing the insert=False branch by hand."""
    cache = ParsingCache()
    cache.add_templates(first)
    tokens = cache.match_event(second.replace('<*>', 'user1'))
    relevant = tokens[2] if tokens[0] == 'NoMatch' else [first]
    cache.add_templates(second, False, relevant)
    return cache.template_list


FIVE = [
    ('User admin successfully login in', 'User admin successfully login in'),
    ('User user1 successfully login in', 'User <*> successfully login in'),
]
LOW_SIMILARITY = [
    ('Service alpha started on node one', 'Service <*> started on node one'),
    ('Worker beta stopped by node two', 'Worker <*> stopped by node two'),
]
EIGHT = [
    ('User admin successfully login in from console now', 'User admin successfully login in from console now'),
    ('User user1 successfully login in from console now', 'User <*> successfully login in from console now'),
]

DIFFERENT_CONSTANTS = [
    ('cpu 1 cold: low 2, high 3, batch 4, pages 5, free 6', 'cpu <*> cold: low <*>, high <*>, batch <*>, pages <*>, free <*>'),
    ('cpu 1 hot: low 2, high 3, batch 4, pages 5, free 6', 'cpu <*> hot: low <*>, high <*>, batch <*>, pages <*>, free <*>'),
]
ACPI_TEMPLATE = 'ACPI: <*> (<*>) @ <*>'
ACPI_LOGS = [
    ('own template', 'ACPI: IOAPIC (id[0x08] address[0xfec00000] gsi_base[0]) @ 0x00000000'),
    ('PCI interrupt', 'ACPI: PCI interrupt 0000:00:1f.1[A] -> GSI 18 (level, low) -> IRQ 185'),
    ('LAPIC', 'ACPI: LAPIC (acpi_id[0x00] lapic_id[0x00] enabled)'),
]


def limit_probe(limit):
    cache = ParsingCache(limit)
    cache.add_templates(ACPI_TEMPLATE)
    return {name: cache.match_event(log)[0] != 'NoMatch' for name, log in ACPI_LOGS}


def widen_probe():
    """A long parameter costs one query per new length, not one per log."""
    template = 'upload path <*> done'
    logs = ['upload path ' + '/'.join(['a'] * size) + ' done' for size in (3, 12, 12, 10, 14)]
    lilac_module.query_template_from_gpt_with_check = lambda log, regs, examples, model: (template, True)
    queries = {}
    for widen in (False, True):
        parser = lilac_module.LogParser(log_format='<Content>', shot=0, widen_wildcards=widen)
        cache = ParsingCache(8)
        log_messages, log_templates = [], []
        flags = [parser.process_log(cache, [log], log_messages, log_templates, idx, None, [], len(logs))
                 for idx, log in enumerate(logs)]
        queries[widen] = (sum(flags), len(cache.template_list))
    return queries


def empty_probe():
    """An empty <*> needs the LLM's word, then stays allowed for that template only."""
    cache = ParsingCache(nonempty_wildcards=True)
    cache.add_templates('<*>: no IPv6 routers present')
    cache.add_templates('Connection broken, error =<*>')
    cache.add_templates(ACPI_TEMPLATE)
    logs = {
        'filled': 'eth0: no IPv6 routers present',
        'empty at start': 'no IPv6 routers present',
        'empty at end': 'Connection broken, error =',
        'LAPIC': ACPI_LOGS[2][1],
    }
    before = {name: cache.match_event(log)[0] != 'NoMatch' for name, log in logs.items()}
    cache.widen_wildcards(logs['empty at end'], 'Connection broken, error =<*>')
    after = {name: cache.match_event(log)[0] != 'NoMatch' for name, log in logs.items()}
    return before, after


if __name__ == '__main__':
    for name, case in (('5 tokens (paper Case 3)', FIVE), ('8 tokens', EIGHT), ('8 tokens, unrelated', LOW_SIMILARITY),
                       ('different constants', DIFFERENT_CONSTANTS)):
        print(f'\n## {name}')
        print('published path :', probe(case))
        print('refine_cache   :', probe(case, refine_cache=True))
        print('with guard     :', probe(case, refine_cache=True, guard_merge=True))
    print('\n## widening: (queries, templates) with widen off and on')
    print(widen_probe())
    print('\n## empty wildcards: before and after the LLM confirms the error template')
    print(*empty_probe(), sep='\n')
    print('\n## wildcard limit on the ACPI template')
    for limit in (None, 4, 8, 16):
        print(f'limit={limit}:', limit_probe(limit))
