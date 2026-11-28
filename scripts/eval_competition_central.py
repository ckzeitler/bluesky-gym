"""
Development evaluator for a W2 privileged-critic (``CompetitionEnvCentral``) policy.

Mirrors ``scripts/eval_zoo_mappo.py``: uses the same wrapped env as training so
``model.predict()`` sees the shape it was trained on (a flat ``[local | global]``
Box). At inference the actor's ``policy_layers`` only ever reads the leading
``local_dim`` slice (see ``scripts/mappo_policy.py::SplitMlp.forward_actor``) --
the trailing ``_global`` block is present in the array but provably unused by
the action computation, so this is not privileged deployment. That claim is
checked, not just asserted: see ``--assert-actor-dim``.

Run:
    python -m scripts.eval_competition_central --model models/ppo_central_seed0 \
        --eval-seed 2024 --episodes 200 --out eval_central/central_seed0.csv
"""
import argparse
import csv
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from stable_baselines3 import PPO

from bluesky_gym.envs.competition_env_central import CompetitionEnvCentral
from scripts.flatten_concat_obs import FlattenConcatObs

METRIC_KEYS = [
    "waypoint_reached", "flight_time",
    "intrusion_events", "intrusion_time",
    "restricted_area_events", "time_in_restricted_area",
    "sector_exit_events", "time_outside_sector",
    "total_reward",
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--eval-seed", type=int, default=2024)
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--out", required=True)
    p.add_argument("--config", default="central")
    args = p.parse_args()

    env = FlattenConcatObs(CompetitionEnvCentral())
    model = PPO.load(args.model, device="cpu")

    # Structural check (IMPROVEMENT_PLAN.md W2 gate): the actor's first layer must
    # take exactly local_dim inputs -- proof the action never depends on `_global`,
    # not just an observation that it happens not to.
    first_linear = model.policy.mlp_extractor.policy_layers[0]
    assert first_linear.in_features == env.local_dim, (
        f"actor input dim {first_linear.in_features} != local_dim {env.local_dim} "
        "-- the actor is reading privileged state, invalidating deployment")

    rows = []
    for ep in range(args.episodes):
        obs, info = env.reset(seed=args.eval_seed if ep == 0 else None)
        term = trunc = False
        while not (term or trunc):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(action)
        rows.append({"episode_index": ep, "model": os.path.basename(args.model),
                     "config": args.config, **{k: info[k] for k in METRIC_KEYS}})
    env.close()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["episode_index", "model", "config"] + METRIC_KEYS)
        w.writeheader()
        w.writerows(rows)

    goal = sum(r["waypoint_reached"] for r in rows) / len(rows) * 100
    print(f"[eval_central] {os.path.basename(args.model)} on seed {args.eval_seed}: "
          f"{args.episodes} eps, goal={goal:.1f}%, actor_dim={first_linear.in_features} "
          f"(== local_dim, verified), wrote {args.out}")


if __name__ == "__main__":
    main()
