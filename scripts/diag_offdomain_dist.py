"""
How far off the guidance field's domain does the *policy* actually get?

`GEODESIC_V6_BEARING.md` §2.2 pins the off-domain branch threshold at half a grid pitch
(0.375 NM): further than that and the bearing points back at the domain, closer and the route
is evaluated from the projection. `GEODESIC_RESULTS.md` §12.12 item 3 records that the second
branch is unreachable at that threshold, because a point that rounds to an off-domain cell is
on that cell's side of every bisector and so is more than half a spacing from any in-domain
cell centre.

The evidence for that ruling was first taken from the idealized walker, which has no turn
dynamics and visits different states than a trained policy does. This measures the same
quantity on the states the **scored policy** visits: at every decision step, whether the
aircraft's cell is in the domain (`flyable` AND finite `D`), and if not, the distance to the
nearest cell that is. No RNG of its own; the scenario stream is the evaluation's.

    python -m scripts.diag_offdomain_dist --episodes 200 \
        --model models/sac_arcmask_pohull_geo6_wsa_geo6_seed0 --out eval_wsa/v6/offdomain_dist.json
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

from core.graded_grid import in_domain, project_to_domain, OFFDOMAIN_REENTRY_NM
from scripts.eval_competition_model import build_env
from scripts.policy_loader import restrict_obs_to_policy

HALF_DIAGONAL_NM = 0.75 * 2 ** 0.5 / 2      # 0.5303 -- the diagonal-neighbour bound


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", default="arcmask_pohull_geo6")
    p.add_argument("--model", required=True)
    p.add_argument("--eval-seed", type=int, default=2024)
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(0)
    env = build_env(args.env)
    model = SAC.load(args.model, device="cpu")

    dists, per_ep = [], []
    obs, _ = env.reset(seed=args.eval_seed)
    for ep in range(args.episodes):
        term = trunc = False
        n_steps = n_off = 0
        ep_d = []
        while not (term or trunc):
            a, _ = model.predict(restrict_obs_to_policy(obs, model), deterministic=True)
            obs, _, term, trunc, info = env.step(np.asarray(a, dtype=np.float64).ravel())
            n_steps += 1
            f = env._field
            q = env._own_nm_now(env.agent)[None, :]
            ind, _, _ = in_domain(q, f)
            if not bool(ind[0]):
                n_off += 1
                _, d = project_to_domain(q, f)
                ep_d.append(float(d[0]))
        dists.extend(ep_d)
        per_ep.append(dict(episode=ep, steps=n_steps, offdomain_steps=n_off,
                           offdomain_frac=n_off / max(n_steps, 1),
                           reached=bool(info["waypoint_reached"]),
                           max_dist_nm=(max(ep_d) if ep_d else None)))
        if ep + 1 < args.episodes:
            obs, _ = env.reset()
    env.close()

    d = np.asarray(dists)
    summary = dict(
        episodes=args.episodes, model=os.path.basename(args.model),
        threshold_nm=OFFDOMAIN_REENTRY_NM, half_diagonal_nm=HALF_DIAGONAL_NM,
        offdomain_steps=int(d.size),
        total_steps=int(sum(r["steps"] for r in per_ep)),
        distance_nm=(dict(min=float(d.min()), p05=float(np.percentile(d, 5)),
                          p25=float(np.percentile(d, 25)), p50=float(np.percentile(d, 50)),
                          p75=float(np.percentile(d, 75)), p95=float(np.percentile(d, 95)),
                          max=float(d.max())) if d.size else None),
        frac_within_half_pitch=float((d <= OFFDOMAIN_REENTRY_NM).mean()) if d.size else None,
        frac_within_half_diagonal=float((d <= HALF_DIAGONAL_NM).mean()) if d.size else None,
        frac_within_one_pitch=float((d <= 0.75).mean()) if d.size else None)
    print(json.dumps(summary, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(dict(summary=summary, rows=per_ep), fh)
        print(f"[diag] wrote {args.out}")


if __name__ == "__main__":
    main()
