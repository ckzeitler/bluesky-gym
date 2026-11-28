#!/bin/bash
# MA_GRAPH_CRITIC_ORDER.md §5, end to end, after training exits.
#   1. screen all nine checkpoints on 300 dev-2024 episodes
#   2. confirm the screen's candidate AND the matched 225k on all 1,000
#   3. write the pre-registered readings
# Evaluation is deliberately sequenced after training (Deviation 14): the run had ~12 %
# of margin against its 24 h gate and every BlueSky eval process is CPU-bound.
set -u
cd /Users/cz/bluesky-gym
PY=/Users/cz/miniforge3/bin/python
OUT=docs/competition/gcsac_readings.txt

echo "[pipeline] waiting for training to exit"
while pgrep -f "train_zoo_sac --env ma_arcmask_pohull_geo6_central" > /dev/null; do sleep 60; done
echo "[pipeline] training exited $(date)"

# The incremental screener may still be mid-checkpoint. Its output CSV does not exist
# until the eval completes, so `run_gcsac_eval`'s skip-if-exists guard would NOT see it
# and both would evaluate the same checkpoint into the same file. That collision already
# happened once between this pipeline's screener and a manual run; wait it out.
while pgrep -f "screen_gcsac_incremental" > /dev/null; do
  echo "[pipeline] incremental screener still running; waiting"
  sleep 120
done
while pgrep -f "eval_zoo_model.*graph_critic_sac" > /dev/null; do sleep 60; done
echo "[pipeline] screener idle $(date)"

echo "[pipeline] stage 1: screen"
$PY -u -m scripts.run_gcsac_eval --stage screen --width 3 2>&1 | tail -40

CAND=$($PY -m scripts.analyze_graph_critic --print-candidate 2>/dev/null | tail -1)
echo "[pipeline] screen candidate: $CAND"
if [ -z "$CAND" ] || [ "$CAND" = "0" ]; then
  echo "[pipeline] no checkpoint cleared the goal guard rail; confirming 225k only"
  CAND=225000
fi

echo "[pipeline] stage 2: confirm $CAND (+ matched 225k)"
$PY -u -m scripts.run_gcsac_eval --stage confirm --checkpoints "$CAND" --width 2 2>&1 | tail -40

echo "[pipeline] stage 3: readings -> $OUT"
$PY -u -m scripts.analyze_graph_critic --candidate "$CAND" > "$OUT" 2>&1
echo "[pipeline] done $(date)"
tail -5 "$OUT"
