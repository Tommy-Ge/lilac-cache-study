# LILAC 解析缓存复现与改进实验

[English](README.md) | **中文**

这是对 FSE 2024 论文 **LILAC: Log Parsing using LLMs with Adaptive Parsing Cache** 的复现，以及对其解析缓存的分析和改进实验。

- 论文：[ACM DOI 10.1145/3643733](https://doi.org/10.1145/3643733) · [arXiv 2310.01796](https://arxiv.org/abs/2310.01796)
- 官方代码：[logpai/LILAC](https://github.com/logpai/LILAC)，本仓库基于 commit `163d199`

官方仓库没有 license，所以这里不包含 LILAC 的源代码，只提供对它三个文件的补丁（`patches/`），以及我自己写的实验脚本和结果（`experiments/`）。

## 目录

```
patches/lilac-cache.patch   对 LILAC.py / parsing_cache.py / gpt_query.py 的修改
experiments/                实验脚本（oracle、真实 LLM、一致性、排序、模拟审查等）
experiments/results/        结果表（CSV/JSON）和 LLM 回答缓存 llm_cache.jsonl
experiments/logs/           各次运行的日志
docs/LILAC_实验图解.html    论文实验部分的中文图解
setup.sh                    克隆上游、打补丁、复制 experiments/
```

## 补丁内容

所有新选项默认关闭，关闭时输出和原版完全一致。

| 选项 | 作用 |
|---|---|
| `refine_cache` | 启用论文描述但发布代码中从未执行的缓存精化（原代码把 `normal` 当作 `insert` 传入） |
| `guard_merge` | 合并保护：只有两模板仅在 `<*>` 位置不同时才允许精化合并 |
| `max_wildcard_tokens=N` | 限制一个 `<*>` 最多匹配 N 个 token，防止长模板被吞掉 |
| `widen_wildcards` | 按模板放宽上限：LLM 返回已有模板时只放宽该模板，而不是新建 |
| `nonempty_wildcards` | `<*>` 默认不能匹配空串，除非模板确实需要 |

另外：`find_template` 加了状态去重，修复了 `<*>` 很多时的指数级回溯；删除了 `gpt_query.py` 中打印 API key 的一行。

## 运行

```bash
zsh setup.sh
```

1. 把 [Loghub-2.0](https://zenodo.org/records/8275861) 的 14 个数据集解压到 `LILAC/full_dataset/`。
2. 新建 `LILAC/openai_key.txt`：第 1 行写 base URL，第 2 行写 key（任何 OpenAI 兼容接口都可以）。该文件已被 `.gitignore` 忽略。
3. 运行实验。各脚本开头的 docstring 写明了运行目录和参数，例如：

```bash
cd LILAC/benchmark/evaluation
../../.venv/bin/python ../../experiments/oracle_run.py --limit 8 --widen --nonempty Thunderbird
../../.venv/bin/python ../../experiments/real_run.py --model deepseek-chat OpenSSH
```

`oracle_run.py` 用真值模板代替 LLM，因此剩下的错误全部来自缓存和后处理。

## 主要发现

**Oracle（完美 LLM），14 个数据集**（`results/loghub2_oracle.csv`）

- 原版启用精化反而有害：Thunderbird 上 6 次合并全是误合并，GA 0.932 → 0.858。合并保护能挡住这 6 次误合并。
- `limit 8 + widen + nonempty` 把错误行从 295,298 降到 28,782，查询次数从 3,443 增到 3,847，没有任何数据集变差。改进主要来自 Thunderbird、Hadoop 和 OpenSSH。
- GA 很脆弱：大模板里的一行就能让整组翻转。因此主要指标改用错误行数和 PA。

**真实 LLM**：deepseek-chat 跑了全部 14 个数据集，kimi-k3 用于复核

- 主要误差度量是"需要移动的行数"，即 partition distance（Gusfield 2002），用匈牙利算法精确计算，脚本为 `analyze_real.py --label assign`。
- 缓存导致的错误主要是多 token 的 `<*>` 吞掉了更长的模板，两种模型的数量几乎相同（前 13 个数据集 8,498 vs 8,565）。LLM 导致的错误主要是过度具体的常量，且因模型而异。
- LLM 自一致性几乎发现不了缓存导致的错误（覆盖率低于 1%）。缓存侧的信号（subsumed / swallow / sibling 轮转，见 `review_ranking.py`）在 k=10 的预算下，模拟审查可减少 23%（deepseek）和 16%（Kimi）的错放行；自一致性只能减少约 2%。
- 测试集已经不算干净，因为 v2 排序是在 v1 失败之后设计的。还需要第三个模型做干净测试。

## 不在仓库里的内容

API key 文件、Loghub-2.0 数据集（约 12 GB），以及 LILAC 输出的 `result/` 和 `temp/` 目录（约 65 GB）。重新运行脚本即可生成这些输出；LLM 的回答已缓存在 `llm_cache.jsonl`，重跑时会直接回放，不会再次调用接口。
