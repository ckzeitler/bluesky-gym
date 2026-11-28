"""
Step-0 trigger for `GEODESIC_V3_SEALED.md`: the sealed-pocket failure join.

The v3 order executes only if a failure of the geodesic arm's evaluation is located
**inside or at the mouth of a sealed region** -- a flyable pocket the routing geometry
declares goal-unreachable at 2.4 NM clearance, where fallback B serves plain euclidean and
the measured boundary gradient points inward (`GEODESIC_RESULTS.md` §8.3). If no failure
relocates there, the lure is documented but not biting and the order is void.

**This operationalizes a pinned reading; it does not invent one.**
`GEODESIC_SHAPING.md` §7 pins the join as mandatory: "locate every remaining failure and
every new-vs-`wsa_pohull` failure against the sealed-region maps from the §5.3 sweep. If
failures relocate into sealed-pocket interiors, the inward euclidean lure measured at
sealed mouths is biting." The pin fixes *what* to locate and *against what*; it leaves the
decision rule for "relocated into a sealed interior" to the implementation. The rule below
is a **superset** of the pin -- both location tests plus a dwell test -- chosen in the
direction that makes the trigger easier to fire, since a false positive costs one wasted
arm while a false negative silently voids a fix for an already-measured defect.

An episode joins if it is a failure of the arm under test AND any of

  * ``end_sealed``    -- the final position's grid cell is sealed;
  * ``end_at_mouth``  -- the final position is within ``--mouth-nm`` (default 1.5 NM, two
                         0.75 NM grid steps) of a sealed cell;
  * ``dwell``         -- at least ``--dwell-frac`` (default 5 %) of the episode's decisions
                         returned ``unreachable`` (fallback B), i.e. were flown inside a
                         sealed region regardless of where the episode ended. This clause
                         goes beyond the two location tests deliberately: an episode lured
                         into a pocket, escaped, and timed out elsewhere is evidence the
                         lure bit, and both endpoint tests would miss it.

Failures are taken as the union of the arm's own failures, which by construction contains
both "remaining" failures (also failed by `wsa_pohull`) and "new-vs-`wsa_pohull`" ones; the
report splits them so §2's wording can be checked directly.

Each episode is replayed deterministically on the same scenario stream the evaluation used,
so an episode's trajectory here is the one behind its row in the eval CSV. One process --
BlueSky's globals are a per-process singleton.

Run:
    python -m scripts.diag_sealed_join --eval eval_wsa/geo2_seed0.csv \\
        --baseline eval_wsa/pohull_seed0.csv \\
        --model models/sac_arcmask_pohull_geo_wsa_geo2_seed0 \\
        --env arcmask_pohull_geo --out eval_wsa/geo2_sealed_join.json
"""
import argparse
import csv
import json
import os
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import bluesky as bs
from stable_baselines3 import SAC

from scripts.eval_competition_model import build_env
from scripts.policy_loader import restrict_obs_to_policy
from scripts.validate_geodesic import _flyable_grid, _mask_halfplanes
from bluesky_gym.envs.common import functions as fn
from core.geodesic import geodesic_distance
from core.safety_filter import _convex_halfplanes


def sealed_mask(sc, sf, geo, spacing):
    """Sealed cells of the mask-flyable grid: flyable, and fallback B at that cell."""
    xs, ys, shape, fly, pts, ring, strip = _flyable_grid(sc, sf, geo, spacing)
    flat = pts.reshape(-1, 2)
    idx = np.where(fly.ravel())[0]
    un = np.zeros(len(flat), dtype=bool)
    for lo in range(0, len(idx), 4096):
        sl = idx[lo:lo + 4096]
        _d, _f, u, _dp, _sl = geodesic_distance(flat[sl], geo)
        un[sl] = u
    return flat, fly.ravel(), un


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval", required=True, help="eval CSV of the arm under test")
    p.add_argument("--baseline", default="eval_wsa/pohull_seed0.csv")
    p.add_argument("--model", required=True)
    p.add_argument("--env", default="arcmask_pohull_geo")
    p.add_argument("--eval-seed", type=int, default=2024)
    p.add_argument("--spacing", type=float, default=0.75)
    p.add_argument("--mouth-nm", type=float, default=1.5)
    p.add_argument("--dwell-frac", type=float, default=0.05)
    p.add_argument("--tail-frac", type=float, default=0.1,
                   help="share of the episode's final decisions summarised as the endgame")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    rows = {int(r["episode_index"]): r for r in csv.DictReader(open(args.eval))}
    base = {int(r["episode_index"]): r for r in csv.DictReader(open(args.baseline))}
    fails = sorted(e for e, r in rows.items() if float(r["waypoint_reached"]) == 0)
    base_fails = {e for e, r in base.items() if float(r["waypoint_reached"]) == 0}
    if not fails:
        print("[join] the arm under test has no failures; join is clean by definition")
        return

    import torch
    torch.set_num_threads(1)
    torch.manual_seed(0)
    env = build_env(args.env)
    model = SAC.load(args.model, device="cpu")

    out = []
    obs, _ = env.reset(seed=args.eval_seed)
    for ep in range(max(fails) + 1):
        want = ep in rows and float(rows[ep]["waypoint_reached"]) == 0
        term = trunc = False
        traj, unre = [], []
        while not (term or trunc):
            a, _ = model.predict(restrict_obs_to_policy(obs, model), deterministic=True)
            obs, _r, term, trunc, _info = env.step(np.asarray(a, dtype=np.float64).ravel())
            if want:
                idx = bs.traf.id2idx(env.agent)
                traj.append(fn.latlong_to_nm(
                    env._shield._center, np.array([bs.traf.lat[idx], bs.traf.lon[idx]])))
                unre.append(bool(env._last_geo_unreachable))
        if want:
            flat, fly, un = sealed_mask(env.scenario, env._shield, env._geo, args.spacing)
            sealed_pts = flat[fly & un]
            traj = np.asarray(traj)
            end = traj[-1]
            if len(sealed_pts):
                d_end = float(np.linalg.norm(sealed_pts - end[None, :], axis=1).min())
            else:
                d_end = float("inf")
            tail = max(1, int(args.tail_frac * len(traj)))
            dwell = float(np.mean(unre))
            rec = dict(episode=ep, steps=len(traj),
                       new_vs_baseline=ep not in base_fails,
                       sealed_cells=int(len(sealed_pts)),
                       dist_end_to_sealed_nm=d_end,
                       end_sealed=bool(unre[-1]),
                       end_at_mouth=bool(d_end <= args.mouth_nm),
                       dwell_unreachable_frac=dwell,
                       tail_unreachable_frac=float(np.mean(unre[-tail:])))
            rec["joins"] = bool(rec["end_sealed"] or rec["end_at_mouth"]
                                or dwell >= args.dwell_frac)
            out.append(rec)
            print(f"  ep {ep}: {'NEW ' if rec['new_vs_baseline'] else 'shared'} "
                  f"end_sealed={rec['end_sealed']} d_end={d_end:.2f}NM "
                  f"dwell={dwell:.3f} tail={rec['tail_unreachable_frac']:.3f} "
                  f"-> {'JOIN' if rec['joins'] else 'clean'}", flush=True)
        if ep + 1 <= max(fails):
            obs, _ = env.reset()
    env.close()

    joined = [r for r in out if r["joins"]]
    summary = dict(eval_csv=args.eval, failures=len(out),
                   new_vs_baseline=sum(1 for r in out if r["new_vs_baseline"]),
                   joined=len(joined),
                   joined_new=sum(1 for r in joined if r["new_vs_baseline"]),
                   joined_shared=sum(1 for r in joined if not r["new_vs_baseline"]),
                   joined_episodes=[r["episode"] for r in joined],
                   by_rule=dict(
                       end_sealed=sum(1 for r in out if r["end_sealed"]),
                       end_at_mouth=sum(1 for r in out if r["end_at_mouth"]),
                       dwell=sum(1 for r in out if r["dwell_unreachable_frac"] >= args.dwell_frac)),
                   mouth_nm=args.mouth_nm, dwell_frac=args.dwell_frac,
                   verdict="POSITIVE -- execute GEODESIC_V3_SEALED.md §3-§6" if joined
                           else "CLEAN -- v3 not triggered; order void")
    print(json.dumps(summary, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(dict(summary=summary, rows=out), fh, indent=1)
        print(f"[join] wrote {args.out}")


if __name__ == "__main__":
    main()
