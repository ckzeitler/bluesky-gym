"""
SAC_IMPROVEMENT_PLAN.md Task 7 Part 1 -- static observation normalisation audit.

TESTING.md Tier 0 requires this and it has never been run (CLAUDE.md flags
IntruderObservation's default pos_norm=1e6 as suspiciously compressive). Dumps
per-feature min/median/max/SD over N dev-2024 episodes for every key in the
shield_shaped obs Dict, flattening multi-slot keys (x_r etc, shape (10,)) into
one pooled distribution across all slots and all timesteps.

Read-only: loads a trained model to get a realistic state distribution, runs
no training. Safe to run alongside Lane A.

Run (from repo root):
    python -m scripts.audit_obs_normalization --episodes 200 --out docs/competition/NORMALIZATION_AUDIT.md
"""
import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
from stable_baselines3 import SAC

from bluesky_gym.envs.competition_env_shield import CompetitionEnvShield

DEV_SEED = 2024


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--model", default=os.path.join(REPO_ROOT, "models", "sac_shield_shaped_seed0"))
    p.add_argument("--out", required=True)
    args = p.parse_args()

    env = CompetitionEnvShield()
    model = SAC.load(args.model, device="cpu")

    pooled = {}  # key -> list of float values (all slots, all timesteps, all episodes)

    obs, info = env.reset(seed=DEV_SEED)
    for k, v in obs.items():
        pooled[k] = list(np.asarray(v, dtype=float).ravel())

    for ep in range(args.episodes):
        obs, info = env.reset(seed=None if ep > 0 else DEV_SEED)
        term = trunc = False
        while not (term or trunc):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(action)
            for k, v in obs.items():
                pooled[k].extend(np.asarray(v, dtype=float).ravel())
    env.close()

    rows = []
    for k in sorted(pooled):
        arr = np.array(pooled[k])
        arr = arr[np.isfinite(arr)]
        mn, med, mx, sd = arr.min(), np.median(arr), arr.max(), arr.std()
        iqr_lo, iqr_hi = np.percentile(arr, [25, 75])
        span = max(abs(mn), abs(mx), 1e-12)
        order_flag = span > 10 or (0 < span < 0.1)
        rows.append((k, len(arr), mn, med, mx, sd, iqr_lo, iqr_hi, order_flag))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        f.write("# Observation normalisation audit\n\n")
        f.write(f"SAC_IMPROVEMENT_PLAN.md Task 7 Part 1. `shield_shaped` obs Dict, "
                f"`{args.model}` deterministic policy, {args.episodes} dev-{DEV_SEED} episodes "
                f"(paired scenario sequence, episode 0 seeded). Values pooled across all slots "
                f"and all decision steps for each key.\n\n")
        f.write("| key | n | min | median | max | sd | IQR[25,75] | flag |\n")
        f.write("|---|---:|---:|---:|---:|---:|---|---|\n")
        for k, n, mn, med, mx, sd, lo, hi, flag in rows:
            flag_str = "**>1 order from O(1)**" if flag else ""
            f.write(f"| {k} | {n} | {mn:.4g} | {med:.4g} | {mx:.4g} | {sd:.4g} "
                    f"| [{lo:.4g}, {hi:.4g}] | {flag_str} |\n")
        f.write("\nFlag rule: max(|min|,|max|) > 10, or nonzero and < 0.1 -- more than one "
                "order of magnitude from O(1) in either direction.\n")

    print(f"[audit_obs_normalization] wrote {args.out}")
    for k, n, mn, med, mx, sd, lo, hi, flag in rows:
        star = " <==" if flag else ""
        print(f"  {k:28s} min={mn:9.4g} med={med:9.4g} max={mx:9.4g} sd={sd:9.4g}{star}")


if __name__ == "__main__":
    main()
