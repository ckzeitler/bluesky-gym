"""
Evaluate a trained parameter-shared MA policy.

Default protocol matches the official one (seed 42) for backward compatibility
with existing callers, but --seed lets development runs point at a held-out dev
seed instead -- CLAUDE.md's RNG-hygiene rule says never evaluate on seed 42
during development, and until this flag existed this script had no other option.
Writes one row of scored metrics per agent-episode -- directly comparable to the
neutral MA baseline (scripts.evaluate_competition --env ma). Uses the base
CompetitionZooEnv (metrics are reward-independent) wrapped in the same
Dict->flat obs flattening the policy was trained with.

``--env`` names the environment tag, built through
``bluesky_zoo.competition.build.build_zoo_env`` -- the same dispatcher the trainer uses,
so a policy is scored on the env it was trained on by construction rather than by
convention (``MA_PORT_ORDER.md`` §2.2). The default ``ma_base`` reproduces this script's
prior behaviour exactly. On the arc-mask tags each row also carries the per-agent mask
and guidance-field rates for that episode, read from the env's own episode summary; they
are extra columns and the nine scored metrics are untouched.

Run:  python -m scripts.eval_zoo_model --model models/ppo_ma_shaped_seed0 --episodes 200
      python -m scripts.eval_zoo_model --model models/sac_ma_sac_shaped_seed0 \\
          --algo sac --seed 2024 --episodes 1000 --out eval_ma_sac/dev_seed0.csv
      python -m scripts.eval_zoo_model --env ma_arcmask_pohull_geo6 --algo sac \\
          --model models/sac_ma_sac_arcmask_pohull_geo6_seed0 \\
          --seed 2024 --episodes 1000 --out eval_ma_geo6/dev_seed0.csv
"""
import argparse
import csv
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch
from gymnasium import spaces

from bluesky_zoo.competition.build import build_zoo_env, describe_zoo_env, ZOO_ENV_TAGS
from scripts.policy_loader import load_policy

METRIC_KEYS = [
    "waypoint_reached", "flight_time",
    "intrusion_events", "intrusion_time",
    "restricted_area_events", "time_in_restricted_area",
    "sector_exit_events", "time_outside_sector",
    "total_reward",
]


def flat_batch_actions(model, env, observations, live):
    """One batched forward pass of a parameter-shared MA policy over every live agent.

    The single implementation of the native multi-agent action path, shared with
    ``scripts/evaluate_competition.py``'s ``--ma-native`` branch: the policy is
    parameter-shared, so every agent's flattened observation lives in the same space
    and stacks. Batch composition and agent order have to be identical between the two
    callers, not merely equivalent -- batching the same policy over a different number
    of agents moves the output at the 1e-16 level and closed-loop flight amplifies that
    into whole-second metric differences.
    """
    batch = np.stack([spaces.flatten(env.observation_space(a), observations[a])
                      for a in live])
    acts, _ = model.predict(batch, deterministic=True)
    return {a: acts[i] for i, a in enumerate(live)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="",
                   help="path to a trained policy; required unless --policy is "
                        "neutral or random")
    p.add_argument("--policy", default="model", choices=["model", "neutral", "random"],
                   help="`neutral` is the zero action -- the same 'no change commanded' "
                        "floor `evaluate_competition.py` uses; on an arc-mask tag it "
                        "still passes through the mask, which is the point (the floor "
                        "has to be measured on the env being scored, not on a "
                        "neighbouring one). `random` samples the action space with its "
                        "own generator, never the env's, so the seeded scenario "
                        "sequence is untouched (CLAUDE.md RNG hygiene).")
    p.add_argument("--env", default="ma_base", choices=list(ZOO_ENV_TAGS),
                   help="environment tag. Default ma_base is the unshaped scoring env "
                        "this script has always used; a policy trained on an arc-mask "
                        "tag MUST name that tag -- the action semantics differ, not "
                        "just the reward.")
    p.add_argument("--algo", default="ppo", choices=["ppo", "sac", "graph_critic_sac"],
                   help="which policy_loader entry to use. `graph_critic_sac` evaluates "
                        "the centralised-critic arm's ACTOR only, on the local slice of a "
                        "_central tag's observation -- `_global` is produced by the env "
                        "and discarded by the policy's SliceExtractor, which is the same "
                        "forward pathway training used.")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--n-agents", type=int, default=10)
    p.add_argument("--seed", type=int, default=42,
                   help="eval seed; default 42 preserves prior behavior of this "
                        "script (the scored set) -- pass a dev seed (e.g. 2024) "
                        "for development runs, per CLAUDE.md's RNG-hygiene rule")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cpu",
                   help="torch device (cpu/mps/cuda). CPU is fastest for these "
                        "small MLPs -- see bench/predict.csv.")
    p.add_argument("--torch-threads", type=int, default=1,
                   help="1 keeps N parallel eval processes on N cores cleanly")
    p.add_argument("--policy-seed", type=int, default=0,
                   help="seed for --policy random's own generator")
    args = p.parse_args()
    if args.policy == "model" and not args.model:
        p.error("--model is required unless --policy is neutral or random")

    torch.set_num_threads(args.torch_threads)
    env = build_zoo_env(args.env, n_agents=args.n_agents)
    print(f"[eval_zoo] realized env: {describe_zoo_env(args.env, env)}")
    act_dim = env.action_space(env.possible_agents[0]).shape[0]
    if args.policy == "model":
        model = load_policy(args.model, args.algo)
        label = os.path.basename(args.model)
    else:
        # A separate Generator, never env.np_random: drawing from the env's stream would
        # desynchronise the seeded scenario sequence and destroy paired comparison.
        prng = np.random.default_rng(args.policy_seed)

        class _Floor:
            def predict(self, batch, deterministic=True):
                n = np.shape(batch)[0]
                if args.policy == "neutral":
                    return np.zeros((n, act_dim), dtype=np.float64), None
                return prng.uniform(-1.0, 1.0, size=(n, act_dim)), None

        model = _Floor()
        label = f"{args.policy}-policy floor"

    rows = []
    extra_keys = []
    for ep in range(args.episodes):
        observations, infos = env.reset(seed=args.seed if ep == 0 else None)
        ep_rows = {}
        while env.agents:
            # One batched forward pass for all live agents instead of one
            # batch-1 predict each: the policy is parameter-shared, so every
            # agent's flattened obs lives in the same space and can be stacked.
            live = list(env.agents)
            actions = flat_batch_actions(model, env, observations, live)
            observations, _, terms, truncs, infos = env.step(actions)
            for a in list(infos):
                if terms.get(a) or truncs.get(a):
                    ep_rows[a] = {"episode_index": ep, "agent": a,
                                  **{k: infos[a][k] for k in METRIC_KEYS}}
        # The per-agent mask and guidance rates are episode-scoped, so they are read
        # once the episode is over -- the env keeps them until the next reset. Absent
        # on the tags without a mask, which is correct rather than missing.
        summary = env._episode_summary() if hasattr(env, "_episode_summary") else {}
        for a, row in ep_rows.items():
            for k, v in summary.get(a, {}).items():
                if k.startswith("final_") and k[6:] not in METRIC_KEYS:
                    row[k[6:]] = v
            if not extra_keys:
                extra_keys = [k for k in row if k not in METRIC_KEYS
                              and k not in ("episode_index", "agent")]
        rows.extend(ep_rows[a] for a in sorted(ep_rows))
    env.close()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["episode_index", "agent"] + METRIC_KEYS + extra_keys,
                           extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    goal = np.mean([r["waypoint_reached"] for r in rows])
    intr = np.mean([r["intrusion_time"] for r in rows])
    print(f"[eval_zoo] {label}: {len(rows)} agent-eps, "
          f"goal={100*goal:.1f}%, intrusion_time={intr:.1f}, wrote {args.out}")


if __name__ == "__main__":
    main()
