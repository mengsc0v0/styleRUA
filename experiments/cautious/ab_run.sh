#!/usr/bin/env bash
# usage: [OUT=runs/cautious] [ARMS="base dynamic"] [SEED=0] [CASES=dir] [MEM=jsonl MEM_MODE=read] ab_run.sh <baseline|cautious> <cuda> <case>...
# One LIBERO-MAX case (experiments/cautious/cases/<case>.json) per run, seed 0;
# the scene events + disturbance monitor run in the env worker (RPENT_SCENARIO).
set -u
agent=$1; gpu=$2; shift 2
out=${OUT:-runs/cautious}; arms=${ARMS:-"base dynamic"}
seed=${SEED:-0}; cases=${CASES:-experiments/cautious/cases}
mem=${MEM:-runs/_style-memory/${agent}_max.jsonl}; mode=${MEM_MODE:-readwrite}
source /workdata/rpent/env.sh >/dev/null 2>&1
cd /workdata/PyRUA-Lean
mkdir -p "$out"
extra=()
if [[ $agent == baseline ]]; then
  export PYTHONPATH=/workdata/PyRUA-Lean-base/src  # original PyRUA (git HEAD worktree)
else
  extra=(--style "$agent" --style-memory "$mode" --style-memory-path "$mem")
fi
for c in "$@"; do
  case_json=$PWD/$cases/$c.json
  task=$(python -c "import json;print(json.load(open('$case_json'))['task'])")
  for arm in $arms; do
    name=${agent}_${c}${SEED:+-s$seed}_${arm}
    RPENT_SCENARIO=$case_json RPENT_SCENARIO_ARM=$arm \
    pyrualean play --arm cells --suite libero_object --task "$task" --seed "$seed" \
      --runtime openai --base-url https://aihubmix.com/v1 --api-key-env AIHUBMIX_API_KEY \
      --model gpt-6.2-sol --openai-extra-body '{"reasoning_effort":"high"}' --openai-max-tokens 32000 \
      --max-turns 40 --budget-s 7200 --out "$out/$name" --cuda-device "$gpu" "${extra[@]}" \
      > "$out/$name.log" 2>&1
    echo "$(date +%T) $name exit $?" >> "$out/progress.txt"
  done
done
