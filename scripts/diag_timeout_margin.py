"""
Are the residual failures "nearly there", or are they orbiting?

`GEODESIC_RESULTS.md` §12.11.5 records five failures, all full-budget timeouts at zero safety
cost, four with a field route that does not fit the 246.9 NM budget. That invites the reading
that they would arrive given more time. It is a testable claim and this tests it: replay each
failure and log distance to goal at every decision step, then ask whether the aircraft is
closing on the goal at truncation or holding station.

Three quantities decide it, and they are reported per episode rather than pooled:

* **final distance** to the goal, against the 2.70 NM capture radius;
* **minimum distance reached** at any point, and when -- an aircraft that was once closer than
  it ends is not converging, it is circling;
* **closing rate over the last 300 s**, i.e. whether the remaining distance is falling, and if
  so how many more seconds at that rate would be needed.

No RNG of its own; the scenario stream is the evaluation's.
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
import bluesky as bs
from stable_baselines3 import SAC

from bluesky_gym.envs.common import functions as fn
from scripts.eval_competition_model import build_env
from scripts.policy_loader import restrict_obs_to_policy

CAPTURE_NM = 5.0 / 1.852


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", default="arcmask_pohull_geo6")
    p.add_argument("--model", required=True)
    p.add_argument("--eval-seed", type=int, default=2024)
    p.add_argument("--episodes", required=True, help="comma-separated episode indices")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    wanted = sorted({int(x) for x in args.episodes.split(",") if x.strip()})
    torch.set_num_threads(1)
    torch.manual_seed(0)
    env = build_env(args.env)
    model = SAC.load(args.model, device="cpu")

    rows = []
    for ep in range(max(wanted) + 1):
        obs, info = env.reset(seed=args.eval_seed if ep == 0 else None)
        capture = ep in wanted
        d = []
        term = trunc = False
        while not (term or trunc):
            a, _ = model.predict(restrict_obs_to_policy(obs, model), deterministic=True)
            obs, _, term, trunc, info = env.step(np.asarray(a, dtype=np.float64).ravel())
            if capture:
                idx = bs.traf.id2idx(env.agent)
                q = fn.latlong_to_nm(env._shield._center,
                                     np.array([bs.traf.lat[idx], bs.traf.lon[idx]]))
                d.append(float(np.linalg.norm(q - env._field["goal"])))
        if not capture:
            continue
        d = np.asarray(d)
        af = env.action_frequency
        # Closing rate over the last 300 simulated seconds, i.e. the last 300/af decisions.
        k = max(2, int(300 / af))
        tail = d[-k:]
        rate = float((tail[0] - tail[-1]) / (len(tail) * af))          # NM per second, >0 = closing
        eta = (float((d[-1] - CAPTURE_NM) / rate) if rate > 1e-6 else None)
        rows.append(dict(episode=ep, steps=int(len(d)),
                         reached=bool(info["waypoint_reached"]),
                         final_nm=float(d[-1]), min_nm=float(d.min()),
                         min_at_step=int(d.argmin()), min_at_s=int(d.argmin() * af),
                         start_nm=float(d[0]),
                         closing_nm_per_s=rate, extra_seconds_at_that_rate=eta,
                         ever_inside_10nm=bool((d < 10).any()),
                         last_300s_min=float(tail.min()), last_300s_max=float(tail.max())))
        r = rows[-1]
        eta_s = ("n/a (not closing)" if r["extra_seconds_at_that_rate"] is None
                 else f"{r['extra_seconds_at_that_rate']:.0f} s")
        print(f"ep {ep:>4}: final {r['final_nm']:7.2f} NM  min {r['min_nm']:7.2f} NM "
              f"(at {r['min_at_s']:>4} s of {r['steps']*af})  closing "
              f"{r['closing_nm_per_s']*1000:+8.3f} mNM/s  extra needed {eta_s}", flush=True)
    env.close()
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(rows, open(args.out, "w"))
        print(f"[diag] wrote {args.out}")


if __name__ == "__main__":
    main()
