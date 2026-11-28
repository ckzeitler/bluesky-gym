#!/bin/bash
# Evaluate all 15 CPO models on dev seed 2024, 1000 episodes each.
# Each eval_competition_model.py run is single-process (inference only, no
# VecEnv/SubprocVecEnv) so 3 concurrent evals = exactly 3 OS processes.
set -u
REPO_ROOT="/Users/cz/bluesky-gym"
PY="/Users/cz/miniforge3/bin/python"
LOGDIR="$REPO_ROOT/logs/cpo_eval_driver"
OUTDIR="$REPO_ROOT/eval_cpo"
mkdir -p "$LOGDIR" "$OUTDIR"
cd "$REPO_ROOT"

export REPO_ROOT LOGDIR OUTDIR
run_one() {
  local d=$1 seed=$2
  local tag="shield_shaped_d${d}_seed${seed}"
  echo "[eval-driver] starting $tag at $(date)"
  cd "$REPO_ROOT" && /Users/cz/miniforge3/bin/python -m scripts.eval_competition_model \
    --env shield_shaped --algo cpo \
    --model "$REPO_ROOT/models/cpo_${tag}" \
    --eval-seed 2024 --episodes 1000 \
    --config "cpo_d${d}" \
    --out "$OUTDIR/${tag}.csv" \
    > "$LOGDIR/${tag}.log" 2>&1
  rc=$?
  echo "[eval-driver] finished $tag at $(date), exit=$rc"
}
export -f run_one

jobs_list=()
for d in 80 60 40; do
  for seed in 0 1 2 3 4; do
    jobs_list+=("$d $seed")
  done
done

printf '%s\n' "${jobs_list[@]}" | xargs -P 3 -n 2 bash -c 'run_one "$@"' _
echo "[eval-driver] ALL 15 EVALS COMPLETE at $(date)"
