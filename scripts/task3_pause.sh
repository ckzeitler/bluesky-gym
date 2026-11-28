#!/bin/bash
# Suspend (not kill) the Task 3 sweep driver + whatever training/eval subprocesses
# it currently has running, so you can reclaim the CPU with zero load and resume
# later exactly where it left off (no checkpointing configured for this sweep,
# so SIGSTOP -- not SIGTERM -- is what makes that safe). Re-run scripts/task3_resume.sh
# to continue. Safe to run again if already paused (no-op on already-stopped pids).
set -u
pids=$(pgrep -f "scripts.run_sac_task3_sweep|scripts.train_competition_sac.*t3_|scripts.eval_competition_model.*t3_")
if [ -z "$pids" ]; then
  echo "[task3] nothing running to pause"
  exit 0
fi
echo "[task3] pausing: $pids"
kill -STOP $pids
ps -o pid,stat,comm -p $(echo $pids | tr ' ' ',')
