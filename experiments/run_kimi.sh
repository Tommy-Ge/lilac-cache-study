#!/bin/zsh
# Kimi re-check: kimi-k3 with thinking disabled (the endpoint only allows
# temperature 0.6 then). Parse every dataset first, then score consistency.
# The LLM cache makes a restart (e.g. with a higher LLM_RPM) replay answers.
cd "$(dirname "$0")/../benchmark/evaluation"
export LLM_KEY_FILE=kimi_key.txt
export LLM_EXTRA='{"thinking": {"type": "disabled"}}'
export LLM_TEMPERATURE=0.6
export LLM_RPM=${LLM_RPM:-2.8}
DATASETS=(OpenSSH Hadoop BGL Linux Mac Apache HPC HealthApp OpenStack Proxifier Zookeeper HDFS Spark Thunderbird)
for d in $DATASETS; do
  if [[ -f ../../result/result_LILAC_full_32_3_kimi-k3/queries_$d.jsonl ]]; then echo "skip parse $d"; continue; fi
  echo "$(date +%T) parse $d"
  ../../.venv/bin/python ../../experiments/real_run.py --model kimi-k3 $d > ../../experiments/logs/real_kimi-k3_$d.log 2>&1 || { echo "parse $d failed"; exit 1; }
done
for d in $DATASETS; do
  if [[ -f ../../result/result_LILAC_full_32_3_kimi-k3/consistency_$d.jsonl ]]; then echo "skip consistency $d"; continue; fi
  echo "$(date +%T) consistency $d"
  ../../.venv/bin/python ../../experiments/consistency.py --model kimi-k3 --variant kimi-k3 --workers ${WORKERS:-8} $d > ../../experiments/logs/consistency_kimi-k3_$d.log 2>&1 || { echo "consistency $d failed"; exit 1; }
done
echo "$(date +%T) all done"
