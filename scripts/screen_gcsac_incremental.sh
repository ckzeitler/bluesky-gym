#!/bin/bash
# Screen each graph-critic checkpoint on 300 dev-2024 episodes as soon as it lands,
# instead of waiting for training to finish.
#
# This does NOT change the protocol. MA_GRAPH_CRITIC_ORDER.md §5's selection rule is
# pre-registered and lives in code (`analyze_graph_critic --print-candidate`): lowest
# pooled cost per agent among checkpoints clearing the 97.79 % goal guard rail, screened
# on 300 and confirmed on 1,000. Producing those CSVs early yields byte-identical files to
# producing them at the end -- the eval is deterministic on a fixed dev seed -- so seeing
# intermediate numbers cannot and must not move the rule.
set -u
cd /Users/cz/bluesky-gym
PY=/Users/cz/miniforge3/bin/python
CK=models/checkpoints/ma_gcsac_arcmask_pohull_geo6_central_seed0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

for N in 25000 50000 75000 100000 125000 150000 175000 200000 225000; do
  SB3=$((N * 10))
  OUT=eval_ma_geo6/curve/gcsac_${N}_300.csv
  while [ ! -f "$CK/ckpt_${SB3}_steps.zip" ]; do
    pgrep -f "train_zoo_sac --env ma_arcmask_pohull_geo6_central" > /dev/null || \
      { echo "[screen] training exited before ckpt $N; stopping"; exit 0; }
    sleep 120
  done
  if [ -f "$OUT" ]; then echo "[screen] $N already done"; continue; fi
  echo "[screen] $N starting $(date +%H:%M)"
  $PY -u -m scripts.eval_zoo_model --env ma_arcmask_pohull_geo6_central \
      --algo graph_critic_sac --model "$CK/ckpt_${SB3}_steps" \
      --seed 2024 --episodes 300 --n-agents 10 --torch-threads 1 \
      --out "$OUT" > "${OUT%.csv}.log" 2>&1
  echo "[screen] $N done $(date +%H:%M): $(tail -1 ${OUT%.csv}.log)"
done
echo "[screen] all nine screened"
