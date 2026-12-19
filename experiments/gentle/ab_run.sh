#!/usr/bin/env bash
# usage: [SUITE=libero_object] [OUT=runs/ab] ab_run.sh <baseline|gentle|precise> <cuda> <task>...   (seed 0)
set -u
arm=$1; gpu=$2; shift 2
suite=${SUITE:-libero_object}; out=${OUT:-runs/ab}
source /workdata/rpent/env.sh >/dev/null 2>&1
cd /workdata/PyRUA-Lean
mkdir -p "$out"
for t in "$@"; do
  extra=()
  if [[ $arm == baseline ]]; then
    export PYTHONPATH=/workdata/PyRUA-Lean-base/src  # original PyRUA (git HEAD worktree)
  fi
  if [[ $arm != baseline ]]; then
    extra=(--style "$arm" --style-memory readwrite --style-memory-path "runs/_style-memory/${arm}_ab.jsonl")
  fi
  pyrualean play --arm cells --suite "$suite" --task "$t" --seed 0 \
    --runtime openai --base-url https://aihubmix.com/v1 --api-key-env AIHUBMIX_API_KEY \
    --model gpt-6.2-sol --openai-extra-body '{"reasoning_effort":"high"}' --openai-max-tokens 32000 \
    --max-turns 40 --budget-s 7200 --out "$out/${arm}_t${t}" --cuda-device "$gpu" "${extra[@]}" \
    > "$out/${arm}_t${t}.log" 2>&1
  echo "$(date +%T) ${arm} t${t} exit $?" >> "$out/progress.txt"
done
