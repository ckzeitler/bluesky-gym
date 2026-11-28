"""
Regime-shift panel for the frozen-mixture arm (addition beyond ``MA_FROZEN_MIX_ORDER.md``
§3, marked as such wherever it is reported).

§3 pins the evaluation to the deployment configuration: the learner as **all ten**
agents. That is the right scored number and it is not this script's job. This script asks
the separate question the arm's result raises -- *is the policy bad, or is it in the wrong
regime?* It scores the same checkpoint in its **training** configuration, five learner
slots against five frozen expert co-players, and reports the learner slots' own cost
separately from the frozen slots'.

The two readings are opposite in what they imply:

* cheap at 5/5 and expensive at 10/10 => the policy learned to let a reliable co-player
  take the avoidance burden, and there is nobody to take it at deployment. That is
  free-riding: a curriculum artefact, not incompetence, and the mirror image of the
  over-correction `CLAUDE.md` predicted for the opposite transfer direction.
* expensive in both => the policy is simply worse, and the mixture bought nothing.

Deterministic actions, dev seed 2024 (never 42), the same environment tag and the same
scenario stream as every other measurement on this track. The slot assignment is drawn
from the same dedicated generator the trainer used, so the learner is scored across both
sides of the start/goal geometry.

Run:
    python -m scripts.diag_frozenmix_regime --model models/checkpoints/<tag>/ckpt_N_steps \\
        --episodes 300 --out eval_ma_geo6/frozenmix_regime_5v5.csv
"""
import argparse
import csv
import os
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch

# Pinned for the same reason `validate_frozen_mix.py` pins it: a multi-threaded matmul
# reduces in a different order, and 3,000 s of closed-loop flight amplifies 1e-16.
torch.set_num_threads(1)

from scripts.frozen_mix import build_mix_env
from scripts.policy_loader import load_policy

METRIC_KEYS = ["waypoint_reached", "flight_time", "intrusion_events", "intrusion_time",
               "restricted_area_events", "time_in_restricted_area",
               "sector_exit_events", "time_outside_sector", "total_reward"]
COST = ["intrusion_time", "time_in_restricted_area", "time_outside_sector"]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="the multi-agent checkpoint to score")
    p.add_argument("--algo", default="sac")
    p.add_argument("--env", default="ma_arcmask_pohull_geo6")
    p.add_argument("--frozen-model",
                   default=os.path.join(REPO_ROOT, "models",
                                        "sac_arcmask_pohull_geo6_wsa_geo6_seed0"))
    p.add_argument("--n-agents", type=int, default=10)
    p.add_argument("--n-learner", type=int, default=5)
    p.add_argument("--slot-seed", type=int, default=0)
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    assert args.seed != 42, "seed 42 is the scored set (CLAUDE.md RNG hygiene)"

    venv, mix, raw, frozen = build_mix_env(
        tag=args.env, n_agents=args.n_agents, n_learner=args.n_learner,
        frozen_model=args.frozen_model, slot_seed=args.slot_seed)
    model = load_policy(args.model, args.algo)
    print(f"[regime] {args.n_learner} learner ({os.path.basename(args.model)}) / "
          f"{args.n_agents - args.n_learner} frozen ({os.path.basename(frozen.path)}), "
          f"{args.episodes} episodes, dev seed {args.seed}, deterministic")

    obs = mix.reset(seed=args.seed)
    rows, ep, t0 = [], 0, time.perf_counter()
    while ep < args.episodes:
        # The permutation in force during the step just taken is what labels its agents;
        # `mix.perm` is already the next episode's on the crossing step, so the slot map
        # is read from `prev_perm` after the episode ends.
        acts, _ = model.predict(np.asarray(obs), deterministic=True)
        mix.step_async(acts)
        obs, _, _, infos = mix.step_wait()
        if mix.n_episodes > ep:
            ep = mix.n_episodes
            learner = set(np.asarray(mix.prev_perm, dtype=int)[:args.n_learner].tolist())
            for i, inf in enumerate(mix.full_infos):
                if "final_waypoint_reached" not in inf:
                    raise SystemExit(f"episode {ep}: slot {i} carries no summary")
                rows.append({"episode_index": ep - 1, "agent": raw.possible_agents[i],
                             "role": "learner" if i in learner else "frozen",
                             **{k: float(inf[f"final_{k}"]) for k in METRIC_KEYS}})
    mix.close()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["episode_index", "agent", "role"] + METRIC_KEYS)
        w.writeheader(); w.writerows(rows)

    print(f"[regime] {len(rows)} agent-episodes over {ep} episodes in "
          f"{time.perf_counter()-t0:.0f}s -> {args.out}\n")
    print(f"  {'role':<10}{'n':>7}{'goal %':>9}{'cost/agent':>13}{'intrusion':>11}"
          f"{'restricted':>12}{'outside':>10}{'reward':>10}")
    for role in ("learner", "frozen"):
        r = [x for x in rows if x["role"] == role]
        if not r:
            continue
        g = lambda k: float(np.mean([x[k] for x in r]))
        cost = sum(g(k) for k in COST)
        print(f"  {role:<10}{len(r):7d}{100*g('waypoint_reached'):9.2f}{cost:13.2f}"
              f"{g('intrusion_time'):11.2f}{g('time_in_restricted_area'):12.2f}"
              f"{g('time_outside_sector'):10.2f}{g('total_reward'):10.2f}")
    print("\n  Reading (pre-stated): the learner row cheap here while the same checkpoint "
          "is expensive\n  deployed as all ten agents is free-riding -- a curriculum "
          "artefact, not incompetence.\n  Expensive in both is a policy that is simply "
          "worse. This panel is an addition beyond §3.")


if __name__ == "__main__":
    main()
