#!/bin/bash
# Track C real experiment: d in {40,60,80} x 5 seeds, 1M steps each.
# STRICT process cap: exactly ONE training job runs at a time, invoked with
# the base miniforge interpreter directly (no `conda run` shim process -- the
# `bluesky` conda env is empty and `conda run -n bluesky` just falls back to
# base python anyway, see memory/env-setup-competition.md) and --n-envs 1 (no
# SubprocVecEnv workers, no multiprocessing resource-tracker helper), so a
# running job is exactly 1 OS process -- unambiguously within the 3-process
# cap. Ordered d=80 first (closest to known baselines) then d=60 then d=40
# (furthest from anything observed on shield_shaped so far).
set -u
REPO_ROOT="/Users/cz/bluesky-gym"
PY="/Users/cz/miniforge3/bin/python"
LOGDIR="$REPO_ROOT/logs/cpo_sweep_driver"
mkdir -p "$LOGDIR"
cd "$REPO_ROOT"

for d in 80 60 40; do
  for seed in 0 1 2 3 4; do
    tag="shield_shaped_d${d}_seed${seed}"
    echo "[driver] starting $tag at $(date)"
    "$PY" -m scripts.train_competition_cpo \
      --env shield_shaped --seed "$seed" --cost-limit "$d" \
      --timesteps 1000000 --n-envs 1 --checkpoint-freq 200000 \
      > "$LOGDIR/${tag}.log" 2>&1
    rc=$?
    echo "[driver] finished $tag at $(date), exit=$rc"
  done
done
echo "[driver] ALL 15 RUNS COMPLETE at $(date)"
