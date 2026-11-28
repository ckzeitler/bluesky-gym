"""
No-retrain paired preview of WSA_SPEC §2b's sector-return recovery.

The §4.3 method, reused: roll the **existing** trained policy out twice on the same
scenario stream, once with the recovery active and once without, and diff per scenario.
Nothing is retrained, so this isolates the recovery's mechanical effect on trajectories
the current policy already produces.

Only the recovery is toggled. §2b's observation changes (the ``outside_sector`` key and
the outside-sector fan mode) are **not** applied here: they alter the observation, which a
policy trained without them cannot consume, and their value is unmeasurable without a
retrain anyway. So this is a one-variable preview of the recovery alone.

The patch reproduces §2b's trigger and precedence exactly -- engage only when the 360°
sweep found nothing (``no_clear``) **and** own position is outside the sector **and** we
are not inside a hull (inside-hull mode wins, §2b.7) -- by wrapping the module-level
``fallback_heading_search`` the env already calls. The env is otherwise untouched.

Each arm must run in its **own process**: BlueSky's globals are a process-global singleton
and a second env in the same interpreter inherits the first's simulator state, which
silently breaks paired comparison (see ``diag_arcmask.py``'s check 4).

Run (from repo root), one process per arm:
    python -m scripts.preview_sector_return --recovery off --out eval_wsa/preview_off.csv
    python -m scripts.preview_sector_return --recovery on  --out eval_wsa/preview_on.csv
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
from stable_baselines3 import SAC

import bluesky_gym.envs.competition_env_arcmask as arcmod
from core.safety_filter import is_outside_sector, sector_return_interval
from scripts.eval_competition_model import build_env
from scripts.policy_loader import restrict_obs_to_policy

METRIC_KEYS = ["waypoint_reached", "flight_time", "intrusion_events", "intrusion_time",
               "restricted_area_events", "time_in_restricted_area",
               "sector_exit_events", "time_outside_sector"]


def install_recovery():
    """Wrap fallback_heading_search with §2b's trigger. Returns the original."""
    real = arcmod.fallback_heading_search

    def wrapped(own_nm, hdg_deg, speed_ms, window_deg, geometry, inside_hull):
        interval, reason = real(own_nm, hdg_deg, speed_ms, window_deg, geometry, inside_hull)
        if reason == "no_clear" and inside_hull is None and is_outside_sector(own_nm, geometry):
            return sector_return_interval(own_nm, hdg_deg, window_deg, geometry)
        return interval, reason

    arcmod.fallback_heading_search = wrapped
    return real


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--recovery", choices=["on", "off"], required=True)
    p.add_argument("--model", default="models/sac_arcmask_shaped_wsa_arc_seed0")
    p.add_argument("--eval-seed", type=int, default=2024)
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(0)
    if args.recovery == "on":
        install_recovery()

    env = build_env("arcmask_shaped")
    model = SAC.load(args.model, device="cpu")
    rows = []
    obs, _ = env.reset(seed=args.eval_seed)
    for ep in range(args.episodes):
        term = trunc = False
        n_sector_return = n_impossible = 0
        while not (term or trunc):
            if env._arc_reason == "sector_return":
                n_sector_return += 1
            elif env._arc_reason == "sector_return_impossible":
                n_impossible += 1
            # Added 2026-08-21: the `outside_sector` key landed in the same commit
            # as this script but after it was run, so as committed it raised KeyError
            # and could not reproduce eval_wsa/preview_{on,off}.csv. Filtering the key
            # out restores the conditions those CSVs were actually produced under.
            a, _ = model.predict(restrict_obs_to_policy(obs, model), deterministic=True)
            obs, _, term, trunc, info = env.step(np.asarray(a, dtype=np.float64).ravel())
        rows.append(dict(episode_index=ep, env="arcmask_shaped",
                         config=f"sector_return_{args.recovery}",
                         sector_return_steps=n_sector_return,
                         sector_return_impossible=n_impossible,
                         **{k: info[k] for k in METRIC_KEYS}))
        if ep + 1 < args.episodes:
            obs, _ = env.reset()
    env.close()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    imp = sum(r["sector_return_impossible"] for r in rows)
    print(f"[preview] recovery={args.recovery}: {len(rows)} eps, "
          f"goal={100*np.mean([r['waypoint_reached'] for r in rows]):.1f}%, "
          f"sector_return steps={sum(r['sector_return_steps'] for r in rows)}, "
          f"impossible={imp}, wrote {args.out}")
    if imp:
        raise SystemExit(f"sector_return_impossible fired {imp} times -- §2b.4 says this is a bug")


if __name__ == "__main__":
    main()
