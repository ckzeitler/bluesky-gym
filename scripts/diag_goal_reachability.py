"""
Is the goal inside our own geometry? — a scenario-level reachability audit.

Prompted by a walk-through of stage-2 failure episodes, where three separate stalls
(0, 252, 471) looked like the same thing: the aircraft circling a region it would not
enter, with the goal apparently inside it. If that is right it is not a policy failure
at all — the arc-mask treats each obstacle cluster's **convex hull** as the hazard
(``core/safety_filter``'s module docstring: "the hull is the hazard"), so a goal that
falls inside a hull is unreachable *by construction*, and no amount of training fixes
it.

The distinction this script exists to draw, because it decides whose bug it is:

* goal inside a **raw obstacle polygon** — the scenario generator placed the goal in a
  restricted area. Task-level, nothing we can do, and reaching it would score
  restricted-area time anyway.
* goal inside a **buffered polygon** (``margin_nm``) but not the raw one — our safety
  margin made a legal goal unreachable.
* goal inside a **cluster hull** but not the buffered union — *our convex expansion*
  made a legal goal unreachable. This is the one that is purely our construction: the
  hull is an over-approximation we chose, and the concave notch it fills in can contain
  the goal.

Also records the initial separation to the nearest intruder, to test the separate
observation that some episodes appear to begin already inside the 5 NM ring.

Scenario generation draws from ``env.np_random`` at reset, but episodes must be played
out rather than skipped to stay in sync with the eval harness's stream (see
``record_sac_scenario.py``'s replay note), so this runs the real policy.

Run:
    python -m scripts.diag_goal_reachability --model models/sac_... --episodes 1000 \\
        --out eval_wsa/goal_reachability.csv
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
from shapely.geometry import Point, Polygon
from stable_baselines3 import SAC

import bluesky as bs
from bluesky_gym.envs.common import functions as fn
from core.tools import kwikqdrdist
from scripts.eval_competition_model import build_env
from scripts.policy_loader import restrict_obs_to_policy


def probe(env):
    """Geometry facts about this episode's goal, measured at reset."""
    sf = env._shield
    goal_nm = fn.latlong_to_nm(sf._center, np.array([env.goal_lat, env.goal_lon]))
    g = Point(goal_nm)

    raw_polys = [Polygon([fn.latlong_to_nm(sf._center, np.array(v)) for v in o.vertices])
                 for o in env.scenario.obstacles]

    in_raw = any(p.contains(g) for p in raw_polys)
    in_buffered = any(p.contains(g) for p in sf._polys)
    in_hull = any(c["hull"].contains(g) for c in sf._clusters)
    # How far inside the hull, and how far from the nearest legal (non-hull) airspace.
    depth = 0.0
    if in_hull:
        hull = next(c["hull"] for c in sf._clusters if c["hull"].contains(g))
        depth = float(hull.exterior.distance(g))

    idx = bs.traf.id2idx(env.agent)
    seps = []
    for int_id in env.intruder_ids:
        j = bs.traf.id2idx(int_id)
        if j < 0:
            continue
        _, d = kwikqdrdist(bs.traf.lat[idx], bs.traf.lon[idx], bs.traf.lat[j], bs.traf.lon[j])
        seps.append(float(d))
    return dict(goal_in_raw_obstacle=int(in_raw),
                goal_in_buffered=int(in_buffered),
                goal_in_hull=int(in_hull),
                goal_hull_depth_nm=round(depth, 3),
                min_initial_sep_nm=round(min(seps), 3) if seps else float("nan"),
                n_initial_los=int(sum(1 for d in seps if d < 5.0)))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--env", default="arcmask_traffic")
    p.add_argument("--eval-seed", type=int, default=2024)
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    torch.set_num_threads(1)
    env = build_env(args.env)
    model = SAC.load(args.model, device="cpu")

    rows = []
    obs, _ = env.reset(seed=args.eval_seed)
    for ep in range(args.episodes):
        rec = dict(episode_index=ep, **probe(env))
        term = trunc = False
        while not (term or trunc):
            a, _ = model.predict(restrict_obs_to_policy(obs, model), deterministic=True)
            obs, _, term, trunc, info = env.step(np.asarray(a, dtype=np.float64).ravel())
        rec["waypoint_reached"] = info["waypoint_reached"]
        rec["intrusion_time"] = info["intrusion_time"]
        rec["time_in_restricted_area"] = info["time_in_restricted_area"]
        rows.append(rec)
        if ep + 1 < args.episodes:
            obs, _ = env.reset()
    env.close()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    n = len(rows)
    hull = [r for r in rows if r["goal_in_hull"]]
    only_hull = [r for r in hull if not r["goal_in_buffered"]]
    buf_only = [r for r in rows if r["goal_in_buffered"] and not r["goal_in_raw_obstacle"]]
    los0 = [r for r in rows if r["n_initial_los"] > 0]
    print(f"[goal-reachability] {n} episodes -> {args.out}")
    print(f"  goal inside a raw obstacle polygon : {sum(r['goal_in_raw_obstacle'] for r in rows)}")
    print(f"  goal inside a buffered polygon     : {sum(r['goal_in_buffered'] for r in rows)}"
          f"  (of which not in the raw polygon: {len(buf_only)})")
    print(f"  goal inside a CLUSTER HULL         : {len(hull)}"
          f"  (of which not even in the buffered union: {len(only_hull)})")
    if hull:
        gr = 100.0 * np.mean([r["waypoint_reached"] for r in hull])
        rest = 100.0 * np.mean([r["waypoint_reached"] for r in rows if not r["goal_in_hull"]])
        print(f"  goal rate | goal in hull: {gr:.1f}%   goal not in hull: {rest:.1f}%")
    print(f"  episodes starting inside 5 NM of an intruder: {len(los0)}")


if __name__ == "__main__":
    main()
