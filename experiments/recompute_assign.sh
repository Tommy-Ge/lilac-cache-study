#!/bin/zsh
# Recompute every result that uses the misplaced-lines (partition distance) measure.
# Run from the repository root: zsh experiments/recompute_assign.sh
set -e
D=(OpenSSH Hadoop BGL Linux Mac Apache HPC HealthApp OpenStack Proxifier Zookeeper HDFS Spark Thunderbird)
for v in deepseek-chat kimi-k3; do
  echo "$(date +%T) analyze $v"; .venv/bin/python experiments/analyze_real.py --label assign $v $D > experiments/logs/analyze_assign_$v.log
  echo "$(date +%T) features $v"; .venv/bin/python experiments/template_features.py $v $D > experiments/logs/features_$v.log
  echo "$(date +%T) ranking $v"; .venv/bin/python experiments/review_ranking.py $v > experiments/logs/review_ranking_$v.log
done
echo "$(date +%T) sibling"; .venv/bin/python experiments/sibling_signal.py deepseek-chat $D > experiments/logs/sibling.log
.venv/bin/python experiments/sibling_signal.py --strict deepseek-chat $D > experiments/logs/sibling_strict.log
for v in deepseek-chat kimi-k3; do
  echo "$(date +%T) simulate $v"; .venv/bin/python experiments/simulate_review.py $v $D > experiments/logs/simulate_review_$v.log
done
echo "$(date +%T) all done"
