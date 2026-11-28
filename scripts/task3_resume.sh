#!/bin/bash
# Undo scripts/task3_pause.sh -- SIGCONT the driver + any currently-stopped
# training/eval subprocesses so the Task 3 sweep continues from exactly where
# it was paused.
set -u
pids=$(pgrep -f "scripts.run_sac_task3_sweep|scripts.train_competition_sac.*t3_|scripts.eval_competition_model.*t3_")
if [ -z "$pids" ]; then
  echo "[task3] nothing found to resume (driver may have exited -- check logs/task3_sweep/driver.log)"
  exit 0
fi
echo "[task3] resuming: $pids"
kill -CONT $pids
ps -o pid,stat,comm -p $(echo $pids | tr ' ' ',')
