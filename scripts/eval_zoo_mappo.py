"""
Evaluate a trained MAPPO (centralised-critic) policy on the official MA protocol.

Uses the same centralised env + controlled-order flatten as training, then runs the
shared actor deterministically on seed 42. (At execution the actor uses only the
local block; the trailing global block is present in the obs but ignored by the
policy_layers.) One row of scored metrics per agent-episode.

Run:  python -m scripts.eval_zoo_mappo --model models/ppo_ma_mappo_seed0 --episodes 1000
"""
import argparse
import csv
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
from stable_baselines3 import PPO

from bluesky_zoo.competition.competition_central import CompetitionZooEnvCentral
from scripts.train_zoo_mappo import FlattenConcatObs

METRIC_KEYS = ["waypoint_reached", "flight_time", "intrusion_events", "intrusion_time",
               "restricted_area_events", "time_in_restricted_area",
               "sector_exit_events", "time_outside_sector", "total_reward"]
SEED = 42


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--n-agents", type=int, default=10)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cpu",
                   help="torch device (cpu/mps/cuda). CPU is fastest for these "
                        "small MLPs -- see bench/predict.csv.")
    args = p.parse_args()

    env = FlattenConcatObs(CompetitionZooEnvCentral(n_agents=args.n_agents))
    model = PPO.load(args.model, device=args.device)

    rows = []
    for ep in range(args.episodes):
        obs, infos = env.reset(seed=SEED if ep == 0 else None)
        while env.agents:
            # One batched forward pass for all live agents (parameter-shared
            # policy, identical obs space) instead of one batch-1 predict each.
            live = list(env.agents)
            acts, _ = model.predict(np.stack([obs[a] for a in live]), deterministic=True)
            actions = {a: acts[i] for i, a in enumerate(live)}
            obs, _, terms, truncs, infos = env.step(actions)
            for a in list(infos):
                if terms.get(a) or truncs.get(a):
                    rows.append({"episode_index": ep, "agent": a,
                                 **{k: infos[a][k] for k in METRIC_KEYS}})
    env.close()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["episode_index", "agent"] + METRIC_KEYS)
        w.writeheader(); w.writerows(rows)
    g = np.mean([r["waypoint_reached"] for r in rows]); it = np.mean([r["intrusion_time"] for r in rows])
    print(f"[eval_mappo] {os.path.basename(args.model)}: {len(rows)} agent-eps, "
          f"goal={100*g:.1f}%, intrusion_time={it:.1f} (IPPO native=67.4 mean, neutral=64.8), wrote {args.out}")


if __name__ == "__main__":
    main()
