"""
No-retrain paired preview of WSA_SPEC §2c's traffic mask -- stage 1.

Same method as ``preview_sector_return.py`` (itself ``WSA_ARCMASK.md`` §4.3's): roll
the **existing** trained policy out twice on the same scenario stream, once with the
velocity-obstacle traffic mask active and once without, and diff per scenario. Nothing
is retrained, so this isolates the mask's mechanical effect on trajectories the current
policy already produces.

Stage 1 adds **no observation key** -- §2c's ``traffic_fan`` is stage 2 -- so the two
arms share an observation space and ``sac_arcmask_shaped_wsa_arc_seed0`` runs under
both. One caveat that §2c's staging note did not anticipate: the model is already one
key behind the env, because §2b's ``outside_sector`` landed after it was trained, so
every rollout here goes through ``restrict_obs_to_policy``. That is not a workaround
invented for this preview -- it is precisely the condition ``eval_wsa/preview_on.csv``
was produced under, which is why the ``off`` arm reproduces it row for row. That
reproduction is simultaneously the "does the model still load" check and the proof
that the traffic mask is the only variable.

The recovery of §2b is on in **both** arms: it is part of the deployed env now, not a
toggle. The one thing the arms differ in is ``traffic_mask``.

Per-episode traffic counters are written alongside the scored metrics so the §2c.8
distributions can be reported rather than only their means:
``traffic_blocked_frac`` (mean over the episode's decision steps of the share of the
91-probe window blocked by traffic), ``traffic_yield_frac`` (share of steps where §2c.4
dropped the traffic mask), and ``traffic_mask_miss`` (count of LOS onsets behind a
mask-clear executed heading).

Each arm must run in its **own process**: BlueSky's globals are a process-global
singleton and a second env in the same interpreter inherits the first's simulator
state, which silently breaks paired comparison (``diag_arcmask.py`` check 4).

Run (from repo root), one process per arm:
    python -m scripts.preview_traffic_mask --traffic off --out eval_wsa/traffic_off.csv
    python -m scripts.preview_traffic_mask --traffic on  --out eval_wsa/traffic_on.csv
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

from scripts.eval_competition_model import build_env
from scripts.policy_loader import restrict_obs_to_policy

METRIC_KEYS = ["waypoint_reached", "flight_time", "intrusion_events", "intrusion_time",
               "restricted_area_events", "time_in_restricted_area",
               "sector_exit_events", "time_outside_sector"]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--traffic", choices=["on", "off"], default=None,
                   help="stage-1 shorthand: `on` -> arcmask_traffic, `off` -> "
                        "arcmask_shaped. Ignored when --env is given.")
    p.add_argument("--env", default=None,
                   choices=["arcmask_shaped", "arcmask_traffic", "arcmask_pohull",
                            "arcmask_gyield", "arcmask_pgy", "arcmask_pohull_geo",
                            "arcmask_pohull_geo3", "arcmask_pohull_geo4",
                            "arcmask_pohull_geo5", "arcmask_pohull_geo6",
                            "arcmask_pohull_geo6_wedge"],
                   help="explicit env tag, overriding --traffic. Required for "
                        "THREEARM_HULL_YIELD.md's three arms, whose envs differ from "
                        "`arcmask_traffic` by the geometry and yield switches -- eval "
                        "must match training exactly (PLAN.md §2.3).")
    p.add_argument("--model", default="models/sac_arcmask_shaped_wsa_arc_seed0")
    p.add_argument("--eval-seed", type=int, default=2024)
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--out", required=True)
    p.add_argument("--config", default=None,
                   help="value for the CSV's `config` column (default "
                        "`traffic_mask_<on|off>`). Needed once a retrained model is "
                        "evaluated through this harness: it is also `--traffic on`, so "
                        "without an override its rows are indistinguishable from the "
                        "stage-1 unadapted arm's when the CSVs sit side by side.")
    args = p.parse_args()
    if (args.traffic is None) == (args.env is None):
        p.error("give exactly one of --traffic (stage-1 shorthand) or --env (explicit tag)")

    torch.set_num_threads(1)
    # Matches preview_sector_return.py so the `off` arm is bit-comparable with the
    # baseline CSV. Deterministic prediction draws no torch RNG anyway.
    torch.manual_seed(0)

    tag = args.env or ("arcmask_traffic" if args.traffic == "on" else "arcmask_shaped")
    env = build_env(tag)
    # No `env=`: the saved observation space is what the policy consumes, and SB3
    # looks up only the keys it knows. Going through `load_policy` would be
    # equivalent but this mirrors preview_sector_return.py exactly.
    model = SAC.load(args.model, device="cpu")

    rows = []
    obs, _ = env.reset(seed=args.eval_seed)
    for ep in range(args.episodes):
        term = trunc = False
        # GEODESIC_V6_BEARING.md §3.2: episode-level, not step-averaged. Read here, before
        # the episode runs, because the flag is set by `reset()` and the next `reset()`
        # happens after this row is appended.
        geo_disconnected = int(bool(getattr(env, "_geo_disconnected", False)))
        n_steps = n_yield = n_release = n_tier = n_multi = 0
        n_geo_fallback = n_geo_unreachable = n_geo_deep = n_geo_sealed = 0
        n_geo_offdomain = n_route_snap = 0
        frac_sum = tier_sum = 0.0
        miss0 = env._traffic_mask_miss
        miss_ctrl0 = getattr(env, "_traffic_mask_miss_ctrl", 0)
        while not (term or trunc):
            # `outside_sector` post-dates this model; see restrict_obs_to_policy.
            # This is exactly the condition eval_wsa/preview_on.csv was produced
            # under, which is what makes the `off` arm reproduce it.
            a, _ = model.predict(restrict_obs_to_policy(obs, model), deterministic=True)
            obs, _, term, trunc, info = env.step(np.asarray(a, dtype=np.float64).ravel())
            # `_last_*`, not `_arc_*`: after step() returns, the `_arc_*` cache already
            # describes the interval set the NEXT action will consume. Same trap
            # ArcMaskInfo documents.
            n_steps += 1
            frac_sum += float(env._last_traffic_frac)
            n_yield += int(bool(env._last_traffic_yield))
            # THREEARM Arm B: `traffic_yield_frac` above keeps the baseline trigger
            # (5.5-joint unsatisfiable) on every arm; these two decompose it.
            n_release += int(bool(env._last_traffic_release))
            if env._last_traffic_tier is not None:
                tier_sum += float(env._last_traffic_tier)
                n_tier += 1
            # GEOM_POHULL.md's multi_hull_inside_frac.
            n_multi += int(int(getattr(env, "_last_inside_count", 0)) >= 2)
            # GEODESIC_SHAPING.md §3's two counters. Zero on every euclidean-potential
            # tag (the attributes do not exist there), so the column is stable across
            # arms and the paired CSVs stay diffable.
            n_geo_fallback += int(bool(getattr(env, "_last_geo_fallback", False)))
            n_geo_unreachable += int(bool(getattr(env, "_last_geo_unreachable", False)))
            n_geo_deep += int(bool(getattr(env, "_last_geo_fallback_deep", False)))
            n_geo_sealed += int(bool(getattr(env, "_last_geo_sealed", False)))
            # GEODESIC_V5_FLOOR.md §2: steps taken from outside the field's domain. On
            # every pre-v5 tag this counts hull interiors and outside-sector time; on the
            # v5 tag it also counts the 0.5 NM band the floor removed, which is the
            # exposure that change buys and the only place its potential is discontinuous.
            n_geo_offdomain += int(bool(getattr(env, "_last_geo_offdomain", False)))
            # GEODESIC_V6_BEARING.md §6's regression watch. The snap branch is upstream of
            # `route_bearing` and decided by `line_is_open`, which v6 does not touch, so the
            # *cell-level* snap share is invariant by construction; what this measures is
            # the share of the policy's own decision steps it governed, which moves with
            # where the policy flies and therefore is not invariant at all.
            n_route_snap += int(bool(getattr(env, "_last_route_snap", False)))
        rows.append(dict(episode_index=ep,
                         env=tag,
                         config=args.config or (f"traffic_mask_{args.traffic}"
                                               if args.traffic else tag),
                         decision_steps=n_steps,
                         traffic_blocked_frac=frac_sum / max(n_steps, 1),
                         traffic_yield_frac=n_yield / max(n_steps, 1),
                         traffic_mask_miss=env._traffic_mask_miss - miss0,
                         # DIAG_SLATE_ORDER.md Part 3: the same onsets re-scored
                         # against the control constant-velocity cone, so a wedge
                         # arm's miss share stays comparable with the 43.9 %
                         # reference the definition shift would otherwise break.
                         # Blank -- not 0 -- off a wedge tag, where the second cone
                         # is deliberately not computed.
                         traffic_mask_miss_ctrl=(
                             env._traffic_mask_miss_ctrl - miss_ctrl0
                             if getattr(env, "traffic_wedge_deg", None) else ""),
                         # Blank rather than 0 when no numeric tier was taken: a
                         # full release has no D_t, and averaging a sentinel in
                         # would corrupt the mean. `traffic_release_frac` already
                         # carries the release information. On the all-or-nothing
                         # arms every yield is a release, so this column is blank
                         # throughout and release_frac == yield_frac by construction.
                         traffic_yield_tier_mean=(tier_sum / n_tier) if n_tier else "",
                         traffic_release_frac=n_release / max(n_steps, 1),
                         multi_hull_inside_frac=n_multi / max(n_steps, 1),
                         geo_fallback_frac=n_geo_fallback / max(n_steps, 1),
                         geo_unreachable_frac=n_geo_unreachable / max(n_steps, 1),
                         geo_fallback_deep_frac=n_geo_deep / max(n_steps, 1),
                         geo_sealed_frac=n_geo_sealed / max(n_steps, 1),
                         geo_offdomain_frac=n_geo_offdomain / max(n_steps, 1),
                         # GEODESIC_V6_BEARING.md §3.2: 1 when the start's flyable
                         # component does not contain the goal. This is the condition
                         # `geo_unreachable_frac` was supposed to report and structurally
                         # cannot -- `route_distance` never returns a non-finite value,
                         # because `_bilinear` falls back to the nearest *reachable* cell's
                         # D plus the euclidean distance to it, so inside a disconnected
                         # component the potential quietly becomes euclidean-to-the-nearest-
                         # routable-cell and the step counter stays at zero. It read 0.000
                         # on all 1000 dev episodes of the v5 evaluation for exactly that
                         # reason; the column is kept only so the CSV schema is stable
                         # across arms.
                         geo_disconnected=geo_disconnected,
                         route_snap_frac=n_route_snap / max(n_steps, 1),
                         **{k: info[k] for k in METRIC_KEYS}))
        if ep + 1 < args.episodes:
            obs, _ = env.reset()
    env.close()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tier_rows = [r["traffic_yield_tier_mean"] for r in rows
                 if r["traffic_yield_tier_mean"] != ""]
    print(f"[preview] env={tag}: {len(rows)} eps, "
          f"goal={100*np.mean([r['waypoint_reached'] for r in rows]):.1f}%, "
          f"intrusion={np.mean([r['intrusion_time'] for r in rows]):.2f}, "
          f"blocked_frac={np.mean([r['traffic_blocked_frac'] for r in rows]):.4f}, "
          f"yield_frac={np.mean([r['traffic_yield_frac'] for r in rows]):.4f}, "
          f"miss={sum(r['traffic_mask_miss'] for r in rows)}, "
          f"release_frac={np.mean([r['traffic_release_frac'] for r in rows]):.4f}, "
          f"tier_mean={np.mean(tier_rows) if tier_rows else float('nan'):.3f} "
          f"({len(tier_rows)} eps with a numeric tier), "
          f"multi_hull={np.mean([r['multi_hull_inside_frac'] for r in rows]):.4f}, "
          f"geo_fallback={np.mean([r['geo_fallback_frac'] for r in rows]):.5f}, "
          f"geo_unreachable={np.mean([r['geo_unreachable_frac'] for r in rows]):.5f}, "
          f"geo_deep={np.mean([r['geo_fallback_deep_frac'] for r in rows]):.5f}, "
          f"geo_sealed={np.mean([r['geo_sealed_frac'] for r in rows]):.5f}, "
          f"geo_offdomain={np.mean([r['geo_offdomain_frac'] for r in rows]):.5f}, "
          f"geo_disconnected={sum(r['geo_disconnected'] for r in rows)}, "
          f"route_snap={np.mean([r['route_snap_frac'] for r in rows]):.4f}, "
          f"wrote {args.out}")


if __name__ == "__main__":
    main()
