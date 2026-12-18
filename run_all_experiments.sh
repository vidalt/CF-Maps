#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON=${PYTHON:-python3}
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --legacy-queries ) ]]; then
    echo "Usage: bash run_all_experiments.sh [--legacy-queries]" >&2
    exit 2
fi
# Fail before launching a long sweep if the OCEAN solver cannot start.
"$PYTHON" -c 'import dice_ml, ocean, tqdm, gurobipy as gp
with gp.Env():
    pass'
base_count=$("$PYTHON" -c 'from experiments.parameters import TOTAL_BASE_EXPERIMENTS; print(TOTAL_BASE_EXPERIMENTS)')
dataset_count=$("$PYTHON" -c 'from experiments.parameters import DATASETS; print(len(DATASETS))')
for ((experiment=1; experiment<=base_count; experiment++)); do
    "$PYTHON" -m experiments.BAExperiments --experiment "$experiment" --obj 6
    # Default methods include EECE; resume also fills missing methods in saved runs.
    "$PYTHON" -m experiments.Benchmarks --experiment "$experiment" --resume "$@"
done
for ((experiment=1; experiment<=dataset_count; experiment++)); do
    "$PYTHON" -m experiments.cfmap --experiment "$experiment" "$@"
done
