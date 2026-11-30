# LILAC Parsing-Cache Reproduction and Improvement Study

**English** | [中文](README.zh-CN.md)

This is a reproduction of the FSE 2024 paper **LILAC: Log Parsing using LLMs with Adaptive Parsing Cache**, together with an analysis of its parsing cache and experiments to improve it.

- Paper: [ACM DOI 10.1145/3643733](https://doi.org/10.1145/3643733) · [arXiv 2310.01796](https://arxiv.org/abs/2310.01796)
- Official code: [logpai/LILAC](https://github.com/logpai/LILAC); this repository is based on commit `163d199`

The official repository has no license, so LILAC's source code is not included here. This repository only provides a patch to three of its files (`patches/`) and my own experiment scripts and results (`experiments/`).

## Contents

```
patches/lilac-cache.patch   changes to LILAC.py / parsing_cache.py / gpt_query.py
experiments/                experiment scripts (oracle, real LLM, consistency, ranking, simulated review, etc.)
experiments/results/        result tables (CSV/JSON) and the LLM response cache llm_cache.jsonl
experiments/logs/           logs of each run
docs/LILAC_实验图解.html    illustrated walkthrough of the paper's experiments (in Chinese)
setup.sh                    clones upstream, applies the patch, copies experiments/
```

## What the patch does

All new options are off by default; with them off, the output is identical to the original.

| Option | Effect |
|---|---|
| `refine_cache` | Enables the cache refinement that the paper describes but the released code never executes (the original code passes `normal` where `insert` is expected) |
| `guard_merge` | Merge guard: a refinement merge is allowed only if the two templates differ solely at `<*>` positions |
| `max_wildcard_tokens=N` | Limits each `<*>` to at most N tokens, so long templates do not get swallowed |
| `widen_wildcards` | Per-template widening of that limit: when the LLM returns an existing template, only that template's limit is widened instead of creating a new one |
| `nonempty_wildcards` | By default `<*>` may not match an empty string, unless the template really needs it |

In addition, `find_template` now deduplicates states, which fixes exponential backtracking when a template has many `<*>`; and a line in `gpt_query.py` that printed the API key was removed.

## Running

```bash
zsh setup.sh
```

1. Extract the 14 datasets of [Loghub-2.0](https://zenodo.org/records/8275861) into `LILAC/full_dataset/`.
2. Create `LILAC/openai_key.txt` with the base URL on line 1 and the key on line 2 (any OpenAI-compatible API works). This file is ignored by `.gitignore`.
3. Run the experiments. The docstring at the top of each script gives its working directory and arguments, for example:

```bash
cd LILAC/benchmark/evaluation
../../.venv/bin/python ../../experiments/oracle_run.py --limit 8 --widen --nonempty Thunderbird
../../.venv/bin/python ../../experiments/real_run.py --model deepseek-chat OpenSSH
```

`oracle_run.py` replaces the LLM with the ground-truth templates, so every remaining error comes from the cache and post-processing.

## Main findings

**Oracle (perfect LLM), 14 datasets** (`results/loghub2_oracle.csv`)

- Enabling refinement as originally written actually hurts: on Thunderbird all 6 merges are false merges, and GA drops from 0.932 to 0.858. The merge guard blocks all 6.
- `limit 8 + widen + nonempty` reduces mis-parsed lines from 295,298 to 28,782, while the number of LLM queries rises from 3,443 to 3,847; no dataset gets worse. Most of the improvement comes from Thunderbird, Hadoop and OpenSSH.
- GA is fragile: a single line in a large template can flip the whole group. The main metrics are therefore the number of mis-parsed lines and PA.

**Real LLMs**: deepseek-chat was run on all 14 datasets; kimi-k3 was used for verification

- The main error measure is "the number of lines that need to be moved", i.e. the partition distance (Gusfield 2002), computed exactly with the Hungarian algorithm by `analyze_real.py --label assign`.
- Cache-induced errors are mostly multi-token `<*>` swallowing longer templates, and their count is almost identical for the two models (8,498 vs 8,565 on the first 13 datasets). LLM-induced errors are mostly over-specific constants, and they differ between models.
- LLM self-consistency catches almost none of the cache-induced errors (under 1% coverage). With a budget of k=10, cache-side signals (subsumed / swallow / sibling rotation; see `review_ranking.py`) reduce wrongly accepted templates by 23% (deepseek) and 16% (Kimi) in a simulated review, while self-consistency reduces them by only about 2%.
- The test set is no longer clean, because the v2 ranking was designed after v1 failed. A third model is still needed for a clean test.

## Not included in this repository

The API key file, the Loghub-2.0 datasets (about 12 GB), and LILAC's `result/` and `temp/` output directories (about 65 GB). Rerunning the scripts regenerates these outputs; LLM responses are cached in `llm_cache.jsonl` and are replayed on reruns, so the API is not called again.
