"""
Follow-up to Task 6 (SAC_IMPROVEMENT_PLAN.md): obstacle-geometry cross-reference.

diag_shield_tail.py's log records ``nearest_obs_idx`` per decision step for the worst-decile
episodes, but that index is only meaningful within its own episode's obstacle list -- it says
nothing about the geometry (area, elongation) that made those episodes bad. This script re-runs
scenario generation ONLY (no policy, no stepping) for the same seed/episode pairs, using the same
deterministic reset sequence, and dumps each obstacle's area (NM^2) and elongation (min bounding
rectangle long/short side ratio -- a convexity-agnostic proxy for "how easy to go around").

Much cheaper than diag_shield_tail.py: no model inference, no full-episode stepping, just resets.

Run (from repo root):
    python -m scripts.diag_obstacle_geometry --out docs/competition/shield_tail_obstacles.csv
"""
import argparse
import csv
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
from shapely.geometry import Polygon

from bluesky_gym.envs.common import functions as fn
from bluesky_gym.envs.competition_env_shield import CompetitionEnvShield

N_SEEDS = 5
EVAL_SEED = 42
N_EPISODES = 1000
DECILE_FRAC = 0.10


def worst_decile_indices(seed):
    import csv as _csv
    path = os.path.join(REPO_ROOT, "eval_seed42", f"sac_shield_shaped_seed{seed}.csv")
    with open(path) as f:
        rows = list(_csv.DictReader(f))
    vals = [(int(r["episode_index"]), float(r["time_in_restricted_area"])) for r in rows]
    vals.sort(key=lambda t: -t[1])
    k = int(round(N_EPISODES * DECILE_FRAC))
    return {idx for idx, _ in vals[:k]}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    fieldnames = ["seed", "episode_index", "obs_idx", "area_nm2", "elongation"]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out_f = open(args.out, "w", newline="")
    writer = csv.DictWriter(out_f, fieldnames=fieldnames)
    writer.writeheader()

    env = CompetitionEnvShield()
    for seed in range(N_SEEDS):
        worst = worst_decile_indices(seed)
        max_idx = max(worst)
        for ep in range(max_idx + 1):
            obs, info = env.reset(seed=EVAL_SEED if ep == 0 else None)
            if ep not in worst:
                continue
            center = np.array(env.scenario.center)
            for i, obstacle in enumerate(env.scenario.obstacles):
                verts = np.array([fn.latlong_to_nm(center, np.array(v)) for v in obstacle.vertices])
                poly = Polygon(verts)
                rect = poly.minimum_rotated_rectangle
                rx, ry = rect.exterior.coords.xy
                edges = [np.hypot(rx[k+1]-rx[k], ry[k+1]-ry[k]) for k in range(4)]
                long, short = max(edges), max(min(edges), 1e-9)
                writer.writerow({"seed": seed, "episode_index": ep, "obs_idx": i,
                                  "area_nm2": poly.area, "elongation": long / short})
        print(f"[diag_obstacle_geometry] seed {seed}: {len(worst)} episodes done")
    env.close()
    out_f.close()
    print(f"[diag_obstacle_geometry] wrote {args.out}")


if __name__ == "__main__":
    main()
