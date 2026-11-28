"""
What the learner actually sees: the per-step potential change under a real trajectory.

``scripts/validate_geodesic.py --check shell`` samples the inflated-hull boundaries
uniformly, which answers "how large can the potential's step across a hull boundary be"
-- not "how large a step does a flying aircraft experience". The aircraft does not visit
those boundary points uniformly: the large steps live on the far side of a big hull deep
in a concave pocket, which is reachable only after flying around it. This measures the
distribution that matters by rolling an existing trained policy through the geodesic env
without retraining (the no-retrain preview pattern of ``preview_traffic_mask.py``) and
recording ``|dPhi|`` per decision step, split by whether the step crossed into or out of
fallback A.

The reward contribution of a step is ``progress_weight * dPhi`` (0.2 NM^-1 by default), so
the NM figures below map directly onto reward units.

Run (own process -- BlueSky is a per-process singleton):
    python -m scripts.diag_geodesic_rollout --episodes 50 \\
        --model models/sac_arcmask_pohull_wsa_pohull_seed0
"""
import argparse
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch
from stable_baselines3 import SAC

from scripts.eval_competition_model import build_env
from scripts.policy_loader import restrict_obs_to_policy


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", default="arcmask_pohull_geo")
    p.add_argument("--model", default="models/sac_arcmask_pohull_wsa_pohull_seed0")
    p.add_argument("--eval-seed", type=int, default=2024)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--progress-weight", type=float, default=0.2)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(0)
    env = build_env(args.env)
    model = SAC.load(args.model, device="cpu")

    d_all, d_cross, d_inside, d_outside, d_unreach = [], [], [], [], []
    fallback_steps = unreachable_steps = total_steps = 0
    obs, _ = env.reset(seed=args.eval_seed)
    for ep in range(args.episodes):
        term = trunc = False
        prev_d = env._prev_goal_dist_nm
        prev_fb = bool(env._last_geo_fallback)
        prev_un = bool(env._last_geo_unreachable)
        while not (term or trunc):
            a, _ = model.predict(restrict_obs_to_policy(obs, model), deterministic=True)
            obs, _, term, trunc, _ = env.step(np.asarray(a, dtype=np.float64).ravel())
            d = env._prev_goal_dist_nm
            fb = bool(env._last_geo_fallback)
            un = bool(env._last_geo_unreachable)
            delta = abs(d - prev_d)
            d_all.append(delta)
            if un != prev_un:
                # A step across the reachable/sealed boundary: the potential switches
                # between the geodesic and the euclidean fallback B, which is its own
                # discontinuity and must not be pooled with the fallback-A crossings.
                d_unreach.append(delta)
            elif fb != prev_fb:
                d_cross.append(delta)
            else:
                (d_inside if fb else d_outside).append(delta)
            total_steps += 1
            fallback_steps += int(fb)
            unreachable_steps += int(un)
            prev_d, prev_fb, prev_un = d, fb, un
        if ep + 1 < args.episodes:
            obs, _ = env.reset()
    env.close()

    def stats(x, name):
        x = np.asarray(x, dtype=np.float64)
        if not x.size:
            return dict(name=name, n=0)
        return dict(name=name, n=int(x.size), mean_nm=float(x.mean()),
                    p50_nm=float(np.percentile(x, 50)),
                    p90_nm=float(np.percentile(x, 90)),
                    p99_nm=float(np.percentile(x, 99)), max_nm=float(x.max()),
                    frac_over_1nm=float((x > 1.0).mean()),
                    frac_over_5nm=float((x > 5.0).mean()),
                    mean_reward=float(args.progress_weight * x.mean()),
                    max_reward=float(args.progress_weight * x.max()))

    out = dict(env=args.env, model=args.model, episodes=args.episodes,
               steps=total_steps, fallback_frac=fallback_steps / max(total_steps, 1),
               unreachable_frac=unreachable_steps / max(total_steps, 1),
               all=stats(d_all, "all steps"),
               crossing=stats(d_cross, "fallback boundary crossings"),
               inside=stats(d_inside, "both steps in fallback"),
               outside=stats(d_outside, "both steps outside fallback"),
               unreachable_crossing=stats(d_unreach, "reachable/sealed crossings"))
    print(json.dumps(out, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(out, fh)


if __name__ == "__main__":
    main()
