"""
Scenario-paired comparison of two single-seed evaluation CSVs.

The tool behind every "paired diff / 95 % CI / b-w-t" table in
`docs/competition/GEODESIC_RESULTS.md`. Two arms, one training seed each, evaluated on the
same seeded scenario stream, so episode *k* of one file is the same scenario as episode *k*
of the other and the difference can be taken per scenario. Pairing on the scenario removes
scenario difficulty, which is by far the largest source of variance here.

**What the CI does and does not bound.** Episodes are the resampling unit, so the interval
bounds *scenario* noise at one training seed. It says nothing about how much of the effect
would survive retraining -- for that the unit has to be the seed, which needs several seeds
per arm and is `scripts/compare_seedstrat.py`'s job. Every geodesic arm is one seed and
screening grade; read the intervals accordingly.

**Schema tolerance is deliberate.** Arms are evaluated months apart and the harness has
gained counter columns over time (`geo_offdomain_frac`, then `geo_disconnected` and
`route_snap_frac`). Rows are read with `csv.DictReader` and only the requested columns are
touched, so a column present in one file and absent in the other is simply reported as
unavailable rather than breaking the comparison.

    python -m scripts.compare_arms --a eval_wsa/geo5_seed0.csv --b eval_wsa/geo6_seed0.csv
    python -m scripts.compare_arms --a ... --b ... --agree-only
    python -m scripts.compare_arms --a ... --b ... --episodes 46,173,298
    python -m scripts.compare_arms --a ... --b ... --identity          # 0-mismatch check
"""
import argparse
import csv
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np

METRICS = ["intrusion_time", "time_in_restricted_area", "time_outside_sector",
           "intrusion_events", "restricted_area_events", "sector_exit_events",
           "waypoint_reached", "flight_time"]
#: The three time metrics, summed. The same definition every earlier section used; note the
#: unit inconsistency it inherits (`intrusion_time` is aircraft-seconds, the other two are
#: wall seconds), which is why it is only ever compared against itself.
COST = ["intrusion_time", "time_in_restricted_area", "time_outside_sector"]
COUNTERS = ["geo_offdomain_frac", "geo_disconnected", "route_snap_frac",
            "geo_unreachable_frac"]


def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        rec = {}
        for k, v in r.items():
            if k in ("episode_index",):
                continue
            try:
                rec[k] = float(v)
            except (TypeError, ValueError):
                pass
        rec["total_cost"] = sum(rec[k] for k in COST if k in rec)
        out[int(r["episode_index"])] = rec
    return out


def boot_ci(d, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    if not len(d):
        return (np.nan, np.nan)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    m = d[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", required=True, help="baseline CSV")
    p.add_argument("--b", required=True, help="candidate CSV")
    p.add_argument("--episodes", default="", help="comma-separated subset of episode indices")
    p.add_argument("--agree-only", action="store_true",
                   help="restrict to episodes where both arms agree on waypoint_reached "
                        "(flight_time accrues on failures, so an arm that fails less banks "
                        "less cost for reasons unrelated to avoidance)")
    p.add_argument("--identity", action="store_true",
                   help="report cell-by-cell mismatches on the scored metrics instead of a "
                        "comparison -- the reproduction check")
    p.add_argument("--boot", type=int, default=10000)
    args = p.parse_args()

    A, B = load(args.a), load(args.b)
    keys = sorted(set(A) & set(B))
    if args.episodes:
        want = {int(x) for x in args.episodes.split(",") if x.strip()}
        keys = [k for k in keys if k in want]
    if args.agree_only:
        keys = [k for k in keys
                if A[k].get("waypoint_reached") == B[k].get("waypoint_reached")]
    print(f"[compare] {os.path.basename(args.a)} vs {os.path.basename(args.b)}: "
          f"{len(keys)} paired episodes"
          f"{' (outcome-agreeing only)' if args.agree_only else ''}")

    if args.identity:
        bad = 0
        cells = 0
        for k in keys:
            for m in METRICS:
                if m in A[k] and m in B[k]:
                    cells += 1
                    if A[k][m] != B[k][m]:
                        bad += 1
                        if bad <= 20:
                            print(f"  ep {k} {m}: {A[k][m]} != {B[k][m]}")
        print(f"[identity] {len(keys)} episodes x {len(METRICS)} metrics = {cells} cells, "
              f"{bad} mismatches")
        return

    print(f"{'metric':28s} {'A':>10s} {'B':>10s} {'diff':>10s} "
          f"{'95% CI':>24s}  b/w/t")
    for m in ["total_cost"] + METRICS:
        if not all(m in A[k] and m in B[k] for k in keys):
            print(f"{m:28s}  (not in both files)")
            continue
        a = np.array([A[k][m] for k in keys])
        b = np.array([B[k][m] for k in keys])
        d = b - a
        lo, hi = boot_ci(d, args.boot)
        # `waypoint_reached` is the one metric where more is better; every other column
        # here is a cost. Counting it the same way as the costs would print a win as a
        # loss, which is the kind of sign error a table hides well.
        gain = d > 0 if m == "waypoint_reached" else d < 0
        better = int(gain.sum())
        worse = int(((d != 0) & ~gain).sum())
        tie = int((d == 0).sum())
        print(f"{m:28s} {a.mean():10.3f} {b.mean():10.3f} {d.mean():+10.3f} "
              f"[{lo:+9.3f}, {hi:+9.3f}]  {better}/{worse}/{tie}")

    for c in COUNTERS:
        av = [A[k][c] for k in keys if c in A[k]]
        bv = [B[k][c] for k in keys if c in B[k]]
        if av or bv:
            sa = f"{np.mean(av):.4f}" if av else "n/a"
            sb = f"{np.mean(bv):.4f}" if bv else "n/a"
            print(f"{c:28s} {sa:>10s} {sb:>10s}   (counter, reported not tested)")

    fa = [k for k in keys if A[k].get("waypoint_reached", 1) < 0.5]
    fb = [k for k in keys if B[k].get("waypoint_reached", 1) < 0.5]
    print(f"[failures] A: {len(fa)} {fa}")
    print(f"[failures] B: {len(fb)} {fb}")
    print(f"[failures] fixed by B: {sorted(set(fa) - set(fb))}")
    print(f"[failures] new in B:   {sorted(set(fb) - set(fa))}")


if __name__ == "__main__":
    main()
