"""
Offline geometry sweep for per-obstacle hulls (``GEOM_POHULL.md`` §Validation).

Two measurements over the 1000 dev-2024 scenarios, at three geometry levels, with
**no simulator and no policy**:

1. **Goal containment** -- is the goal waypoint inside the hazard set? A goal inside
   the mask's hazard set is unreachable *by construction*: no amount of training
   fixes it, and the 20 of 28 cases deeper than the 5 km capture radius are a hard
   cap on population goal rate. The three levels separate whose artifact it is --
   raw obstacle (the scenario generator's), buffered obstacle (our safety margin's),
   hull (our convex expansion's).
2. **Corridor bottleneck** -- the max erosion radius x2 that keeps start and goal in
   one free-space component, i.e. the width of the narrowest passage the geometry
   leaves. ``CORRIDOR_ANALYSIS.md``'s method verbatim (``scripts/diag_corridor.py``),
   re-run with the per-obstacle level added. "Narrow" = below the probe length at
   cruise, 2.43 NM, which is the class that ran ~70 % goal against ~98 % elsewhere.

Geometry levels:

* ``cluster``  -- deployed: 1.215 NM buffer, overlap clusters, convex hull of each
  cluster's union. What ``wsa_traffic_s2`` flew.
* ``pohull``   -- ``GEOM_POHULL.md``: 1.215 NM buffer, convex hull of each obstacle
  **individually**, no unioning. What Arms A and C fly.
* ``buffered`` -- 1.215 NM buffer, no hulls at all. Not a deployed option (the mask
  needs convexity); the lower bound the two hull levels are read against.

Scenario reconstruction is simulator-free and draws only from a
``np.random.default_rng(seed)``, which is what ``env.np_random`` is seeded to, so
episode k here is the same scenario as eval episode k. The goal-containment column
is cross-checked against ``eval_wsa/goal_reachability.csv`` (produced through the
real env) when that file is present -- if the reconstruction ever drifts, that
assertion is what catches it rather than a silently different set of episodes.

Run (from repo root):
    python -m scripts.diag_pohull_sweep --episodes 1000 --out eval_wsa/pohull_sweep.csv
"""
import argparse
import csv
import math
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union

from core.scenario import ScenarioGenerator

CLAT, CLON = 52.0, 4.0
MARGIN_NM = 1.215          # the af=10 auto margin CompetitionEnvShield realizes
PROBE_NM = 2.43            # probe length at cruise; CORRIDOR_ANALYSIS.md's narrow cut
LEVELS = ("cluster", "pohull", "buffered")


def to_nm(lat, lon):
    return (lat - CLAT) * 60.0, (lon - CLON) * 60.0 * math.cos(math.radians(CLAT))


def bottleneck(sector, blocked, start, goal, hi=8.0, iters=14):
    """CORRIDOR_ANALYSIS.md's measure: 2x the max erosion keeping start~goal connected."""
    free = sector.difference(blocked) if blocked else sector

    def comp_of(pt, geom):
        comps = (list(geom.geoms) if geom.geom_type == "MultiPolygon"
                 else ([geom] if not geom.is_empty else []))
        for i, c in enumerate(comps):
            if c.contains(pt):
                return i
        return None

    s0, g0 = comp_of(start, free), comp_of(goal, free)
    if s0 is None or g0 is None or s0 != g0:
        return 0.0
    lo, h = 0.0, hi
    for _ in range(iters):
        mid = (lo + h) / 2
        eroded = free.buffer(-mid, resolution=4)
        cs, cg = comp_of(start, eroded), comp_of(goal, eroded)
        if cs is not None and cs == cg:
            lo = mid
        else:
            h = mid
    return 2 * lo


def hazard_sets(obstacles):
    """The three hazard-polygon lists, from one scenario's raw obstacles."""
    raw = [Polygon([to_nm(*v) for v in o.vertices]) for o in obstacles]
    buffered = [p.buffer(MARGIN_NM, resolution=6) for p in raw]

    # Overlap clusters, exactly as SafetyFilter._compute_clusters builds them.
    n = len(buffered)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if buffered[i].intersects(buffered[j]):
                parent[find(j)] = find(i)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    cluster = [unary_union([buffered[i] for i in g]).convex_hull for g in groups.values()]

    return {"raw": raw, "buffered": buffered, "cluster": cluster,
            "pohull": [p.convex_hull for p in buffered]}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--eval-seed", type=int, default=2024)
    p.add_argument("--out", required=True)
    p.add_argument("--cross-check", default=os.path.join(REPO_ROOT, "eval_wsa",
                                                         "goal_reachability.csv"))
    args = p.parse_args()

    gen = ScenarioGenerator(n_obstacles=5, n_intruders=10, agent_speed=150.0,
                            center=(CLAT, CLON))
    rng = np.random.default_rng(args.eval_seed)

    rows = []
    for ep in range(args.episodes):
        sc = gen.generate(rng)
        sector = Polygon([to_nm(*v) for v in sc.sector])
        start = Point(to_nm(*sc.agents[0].start))
        goal = Point(to_nm(*sc.agents[0].goal))
        sets = hazard_sets(sc.obstacles)

        row = dict(episode_index=ep)
        for name in ("raw", "buffered", "cluster", "pohull"):
            inside = [poly for poly in sets[name] if poly.contains(goal)]
            row[f"goal_in_{name}"] = int(bool(inside))
            # Depth = distance to the nearest boundary of the containing polygon;
            # deepest containment when several contain it (GEOM_POHULL's pin).
            row[f"goal_depth_{name}"] = round(
                max((poly.exterior.distance(goal) for poly in inside), default=0.0), 3)
        for name in LEVELS:
            row[f"corridor_{name}"] = round(
                bottleneck(sector, unary_union(sets[name]) if sets[name] else None,
                           start, goal), 4)
        rows.append(row)
        if (ep + 1) % 100 == 0:
            print(f"  ... {ep + 1}/{args.episodes}", file=sys.stderr, flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    n = len(rows)
    print(f"\n{n} dev-{args.eval_seed} scenarios, offline (no simulator, no policy)")
    print("\ngoal inside the hazard set:")
    for name in ("raw", "buffered", "cluster", "pohull"):
        hits = [r for r in rows if r[f"goal_in_{name}"]]
        deep = [r for r in hits if r[f"goal_depth_{name}"] > 2.6998]   # 5 km, in NM
        depth = max((r[f"goal_depth_{name}"] for r in hits), default=0.0)
        print(f"  {name:9s} {len(hits):4d}/{n}  "
              f"({len(deep)} deeper than the 5 km capture radius, max depth {depth} NM)")
    print("\ncorridor bottleneck (NM), narrow = below the 2.43 NM cruise probe:")
    for name in LEVELS:
        w_ = np.array([r[f"corridor_{name}"] for r in rows])
        print(f"  {name:9s} narrow {100 * (w_ < PROBE_NM).mean():5.1f} %   "
              f"segmented {100 * (w_ == 0.0).mean():5.1f} %   "
              f"median {np.median(w_):6.2f}   >=8 NM {100 * (w_ >= 8.0).mean():5.1f} %")

    if args.cross_check and os.path.exists(args.cross_check):
        ref = {int(r["episode_index"]): int(r["goal_in_hull"])
               for r in csv.DictReader(open(args.cross_check))}
        shared = [r for r in rows if r["episode_index"] in ref]
        bad = [r["episode_index"] for r in shared
               if r["goal_in_cluster"] != ref[r["episode_index"]]]
        print(f"\ncross-check vs {os.path.relpath(args.cross_check, REPO_ROOT)} "
              f"(cluster level, {len(shared)} shared episodes): "
              f"{len(bad)} mismatches{'' if not bad else ' ' + str(bad[:10])}")
        assert not bad, ("the offline scenario reconstruction has drifted from the "
                         "env's -- episode k here is not eval episode k")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
