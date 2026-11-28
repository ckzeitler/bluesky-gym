"""
Scenario-stream identity check for the geodesic arm (GEODESIC_SHAPING.md §6's pairing).

The paired eval assumes episode *k* of ``eval_wsa/geo_seed0.csv`` is the same scenario
as episode *k* of ``eval_wsa/pohull_seed0.csv``, and the offline validation in
``scripts/validate_geodesic.py`` assumes its simulator-free reproduction of the
dev-2024 stream is that same sequence. Both are assumptions about RNG plumbing, and
both are cheap to check.

Each env must run in its **own process** -- BlueSky's globals are a per-process
singleton and a second env in the same interpreter inherits the first's simulator
state (``bluesky-singleton-breaks-paired-diagnostics``). So this script dumps one env's
stream to JSON and a second invocation diffs against it.

    python -m scripts.check_geodesic_stream --env arcmask_pohull     --out a.json
    python -m scripts.check_geodesic_stream --env arcmask_pohull_geo --out b.json --compare a.json
"""
import argparse
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np

from scripts.eval_competition_model import build_env


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", required=True)
    p.add_argument("--eval-seed", type=int, default=2024)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--out", required=True)
    p.add_argument("--compare", default=None,
                   help="path to another run's JSON; diffs and exits nonzero on mismatch")
    p.add_argument("--offline", action="store_true",
                   help="also diff against the simulator-free reproduction used by "
                        "scripts/validate_geodesic.py")
    args = p.parse_args()

    env = build_env(args.env)
    rows = []
    env.reset(seed=args.eval_seed)
    for ep in range(args.episodes):
        sc = env.scenario
        rows.append(dict(episode=ep,
                         start=[float(v) for v in sc.agents[0].start],
                         goal=[float(v) for v in sc.agents[0].goal],
                         sector0=[float(v) for v in sc.sector[0]],
                         n_obstacles=len(sc.obstacles)))
        if ep + 1 < args.episodes:
            env.reset()
    env.close()
    with open(args.out, "w") as fh:
        json.dump(rows, fh)
    print(f"[stream] {args.env}: {len(rows)} episodes -> {args.out}")

    status = 0
    if args.offline:
        from scripts.validate_geodesic import scenario_stream
        off = [dict(goal=[float(v) for v in sc.agents[0].goal],
                    start=[float(v) for v in sc.agents[0].start])
               for sc in scenario_stream(args.eval_seed, args.episodes)]
        bad = [r["episode"] for r, o in zip(rows, off)
               if r["goal"] != o["goal"] or r["start"] != o["start"]]
        print(f"[stream] offline reproduction: {len(rows) - len(bad)}/{len(rows)} identical"
              + (f", mismatches {bad}" if bad else ""))
        status |= bool(bad)

    if args.compare:
        other = json.load(open(args.compare))
        bad = [a["episode"] for a, b in zip(rows, other) if a != b]
        print(f"[stream] vs {args.compare}: {len(rows) - len(bad)}/{len(rows)} identical"
              + (f", mismatches {bad}" if bad else ""))
        status |= bool(bad)
    return status


if __name__ == "__main__":
    sys.exit(main())
