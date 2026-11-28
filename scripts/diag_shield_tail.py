"""
SAC_IMPROVEMENT_PLAN.md Task 6 -- bad-episode analysis for the safety shield.

For each of the 5 seed-42-eval CSVs already on disk (``eval_seed42/sac_shield_shaped_seed*.csv``,
1000 episodes each, ALGO_SAC.md's official run), takes the worst decile by
``time_in_restricted_area`` and replays exactly those episodes (paired by episode_index,
same eval-seed scenario sequence) through the matching trained model, instrumenting
``SafetyFilter.filter_heading`` at every decision: commanded heading, filtered heading,
whether it fired, and signed distance to the nearest raw (unbuffered) obstacle boundary --
the same polygons ``_update_metrics`` scores against, not the shield's margin-buffered copies.

Read-only w.r.t. the training env: does not touch core/safety_filter.py or any shaped env.
Safe to run alongside Lane A.

Run (from repo root):
    python -m scripts.diag_shield_tail --out docs/competition/shield_tail_log.csv
"""
import argparse
import csv
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
from shapely.geometry import Polygon, Point
from stable_baselines3 import SAC

import bluesky as bs
from bluesky_gym.envs.common import functions as fn
from bluesky_gym.envs.competition_env_shield import CompetitionEnvShield
from core.actions import _bound_angle

N_SEEDS = 5
EVAL_SEED = 42
N_EPISODES = 1000
DECILE_FRAC = 0.10
NM2M = 1852.0


def worst_decile_indices(seed):
    path = os.path.join(REPO_ROOT, "eval_seed42", f"sac_shield_shaped_seed{seed}.csv")
    with open(path) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == N_EPISODES, f"expected {N_EPISODES} rows, got {len(rows)} in {path}"
    vals = [(int(r["episode_index"]), float(r["time_in_restricted_area"])) for r in rows]
    vals.sort(key=lambda t: -t[1])
    k = int(round(N_EPISODES * DECILE_FRAC))
    worst = vals[:k]
    return {idx: cost for idx, cost in worst}


def raw_obstacle_polys(scenario):
    center = np.array(scenario.center)
    return [Polygon([fn.latlong_to_nm(center, np.array(v)) for v in obs.vertices])
            for obs in scenario.obstacles]


def signed_dist_to_nearest(own_nm, polys):
    """(signed_dist, obstacle_idx, inside) -- distance to the nearest polygon's
    boundary, negative if own_nm is inside that polygon."""
    if not polys:
        return float("inf"), -1, False
    pt = Point(own_nm)
    best = None
    for i, poly in enumerate(polys):
        d = poly.exterior.distance(pt)
        inside = poly.contains(pt)
        if best is None or d < best[0]:
            best = (d, i, inside)
    signed = -best[0] if best[2] else best[0]
    return signed, best[1], best[2]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="per-decision-step CSV across all worst-decile episodes")
    p.add_argument("--models-dir", default=os.path.join(REPO_ROOT, "models"))
    args = p.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fieldnames = ["seed", "episode_index", "step", "t",
                  "cand_hdg", "safe_hdg", "fired", "direct_clear",
                  "own_lat", "own_lon", "cas",
                  "signed_dist_nm", "nearest_obs_idx", "inside_obstacle", "inside_sector",
                  "ep_time_in_restricted_area"]
    out_f = open(args.out, "w", newline="")
    writer = csv.DictWriter(out_f, fieldnames=fieldnames)
    writer.writeheader()

    summary = []
    for seed in range(N_SEEDS):
        worst = worst_decile_indices(seed)
        model_path = os.path.join(args.models_dir, f"sac_shield_shaped_seed{seed}")
        model = SAC.load(model_path, device="cpu")
        env = CompetitionEnvShield()

        orig_filter = env._shield.filter_heading
        call_log = []

        def wrapped(own_lat, own_lon, speed_ms, cand_hdg_deg, _orig=orig_filter, _log=call_log):
            safe = _orig(own_lat, own_lon, speed_ms, cand_hdg_deg)
            # Was the *direct* candidate already clear (no probing needed), as opposed
            # to firing (found an alternate) or giving up (probed everything, nothing
            # clear, passed the blocked candidate through unchanged)? ``fired`` alone
            # can't distinguish the last two -- both leave safe_hdg == cand_hdg_deg.
            shield = env._shield
            own_nm = fn.latlong_to_nm(shield._center, np.array([own_lat, own_lon]))
            dist_nm = max(speed_ms, 1.0) * shield.tau_s / NM2M
            direct_clear = shield._path_clear(own_nm, cand_hdg_deg, dist_nm)
            _log.append((cand_hdg_deg, safe, direct_clear))
            return safe
        env._shield.filter_heading = wrapped

        max_idx = max(worst) if worst else -1
        n_logged_episodes = 0
        for ep in range(max_idx + 1):
            call_log.clear()
            obs, info = env.reset(seed=EVAL_SEED if ep == 0 else None)
            polys = raw_obstacle_polys(env.scenario) if ep in worst else None
            term = trunc = False
            step = 0
            while not (term or trunc):
                action, _ = model.predict(obs, deterministic=True)
                call_log.clear()
                obs, _, term, trunc, info = env.step(action)
                if ep in worst and call_log:
                    cand_hdg, safe_hdg, direct_clear = call_log[-1]
                    idx = bs.traf.id2idx(env.agent)
                    own_nm = fn.latlong_to_nm(np.array(env.scenario.center),
                                              np.array([bs.traf.lat[idx], bs.traf.lon[idx]]))
                    signed_dist, obs_idx, inside = signed_dist_to_nearest(own_nm, polys)
                    fired = abs(_bound_angle(safe_hdg - cand_hdg)) > 1e-6
                    writer.writerow({
                        "seed": seed, "episode_index": ep, "step": step,
                        "t": bs.sim.simt,
                        "cand_hdg": cand_hdg, "safe_hdg": safe_hdg, "fired": fired,
                        "direct_clear": direct_clear,
                        "own_lat": float(bs.traf.lat[idx]), "own_lon": float(bs.traf.lon[idx]),
                        "cas": float(bs.traf.cas[idx]),
                        "signed_dist_nm": signed_dist, "nearest_obs_idx": obs_idx,
                        "inside_obstacle": inside,
                        "inside_sector": env._shield._sector.contains(Point(own_nm)),
                        "ep_time_in_restricted_area": worst[ep],
                    })
                step += 1
            if ep in worst:
                n_logged_episodes += 1
        env.close()
        summary.append((seed, n_logged_episodes, max_idx + 1))
        print(f"[diag_shield_tail] seed {seed}: replayed {max_idx + 1} episodes, "
              f"logged {n_logged_episodes} worst-decile episodes")

    out_f.close()
    print(f"[diag_shield_tail] wrote {args.out}")
    for seed, n_logged, n_replayed in summary:
        print(f"  seed {seed}: {n_logged} worst-decile episodes out of {n_replayed} replayed")


if __name__ == "__main__":
    main()
