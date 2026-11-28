"""
Per-scenario diagnosis of the safety cost (IMPROVEMENT_PLAN.md §8).

Answers three questions the mean-based W-series gates cannot:

  1. How skewed is `intrusion_time`? (mean vs median vs tail mass)
  2. Do different *policies* fail on the same scenarios, or on disjoint ones?
  3. What would per-scenario selection buy — i.e. the oracle-min over a set of
     policies evaluated on identical scenarios?

Why this is well-posed here: eval is deterministic (`model.predict(deterministic=True)`)
and the scenario sequence is drawn only from `env.np_random`, so for a fixed
`--eval-seed` every model sees the identical scenario at each `episode_index`
(verified in DIAGNOSTICS.md). Rows are therefore paired by `episode_index` and the
min-over-models is a genuine per-scenario comparison, not a comparison across noise.

IMPORTANT — the oracle-min is an UPPER BOUND on what selection could buy, and it
is biased low: min-over-k of any k random variables sits below their common mean
even when the variation is pure luck and no realizable selector could exploit it.
Read it as "how much room selection could possibly address", never as an
achievable score. The independent, bias-free evidence that the room is real is the
cross-method comparison in `--compare` (a systematically different method with
largely disjoint failures), not this number.

Run:
    python -m scripts.diag_per_scenario --glob "eval_sa_official/base_shaped_seed*.csv"
    python -m scripts.diag_per_scenario --glob "eval_w3/w3primary_seed*.csv" --label "W3 shield"
    python -m scripts.diag_per_scenario --glob "eval_sa_official/base_shaped_seed*.csv" \
        --compare eval_planner/floor_bound_seed42.csv --label anchor --compare-label planner
"""
import argparse
import csv
import glob as globmod
import os

import numpy as np

COST_KEYS = ["intrusion_time", "time_in_restricted_area", "time_outside_sector"]


def load(path):
    """episode_index -> dict of metric floats.

    Multi-agent eval CSVs (scripts/eval_zoo_model.py) have an ``agent`` column
    and ~10 rows sharing one ``episode_index`` -- one per agent in that shared
    scenario. Keying a plain dict by episode_index alone silently keeps only the
    last agent's row and drops the other ~9 (found 2026-08-03 diagnosing
    ALGO_SAC_MA.md: this produced per-seed intrusion_time means of
    [58.4, 52.1, 53.1] against the correct [52.40, 52.66, 53.32] from reading
    every row). When an ``agent`` column is present, average each metric across
    the agents sharing an episode_index instead -- this is the per-scenario
    "how costly was this shared scenario" signal the rest of the script assumes,
    and matches simple-mean aggregation (mean-of-equal-size-groups == overall
    mean) for every summary statistic already reported elsewhere. Single-agent
    CSVs (no ``agent`` column, exactly one row per episode_index) are handled
    identically to before -- this is a strict extension, not a behavior change
    for SA data.
    """
    keys = COST_KEYS + ["flight_time", "waypoint_reached"]
    groups = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            ep = int(r["episode_index"])
            groups.setdefault(ep, []).append({k: float(r[k]) for k in keys})
    return {ep: {k: float(np.mean([row[k] for row in rows])) for k in keys}
            for ep, rows in groups.items()}


def skew_report(v, label):
    v = np.asarray(v, dtype=float)
    order = np.sort(v)[::-1]
    total = order.sum()
    print(f"  {label:<22} n={len(v):<5} mean={v.mean():7.1f}  median={np.median(v):6.1f}  zero-frac={np.mean(v == 0):.2f}")
    if total > 0:
        for q in (0.05, 0.10, 0.20):
            k = max(1, int(len(v) * q))
            print(f"  {'':<22}   top {int(q*100):>2}% of episodes carry {100*order[:k].sum()/total:5.1f}% of the total")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--glob", required=True, help="glob for the per-seed eval CSVs of one config")
    p.add_argument("--label", default=None)
    p.add_argument("--compare", default=None,
                   help="optional second CSV (e.g. the privileged planner) to pair against")
    p.add_argument("--compare-label", default="compare")
    args = p.parse_args()

    files = sorted(globmod.glob(args.glob))
    if len(files) < 2:
        raise SystemExit(f"need >=2 CSVs, got {len(files)} for {args.glob!r}")
    label = args.label or os.path.dirname(files[0])
    models = {f: load(f) for f in files}
    idx = sorted(set.intersection(*[set(d) for d in models.values()]))
    print(f"\n=== {label}  ({len(files)} models x {len(idx)} shared scenarios) ===\n")

    # --- 1. skew -----------------------------------------------------------
    print("1. Distribution shape (pooled over all models):")
    for k in COST_KEYS:
        skew_report([models[f][i][k] for f in files for i in idx], k)

    # --- 2/3. oracle-min ---------------------------------------------------
    print("\n2. Per-scenario disagreement and the oracle-min upper bound:")
    print(f"   {'metric':<24}{'per-model means':<34}{'best':>8}{'oracle':>9}{'gap':>7}")
    totals = None
    for k in COST_KEYS + ["TOTAL"]:
        if k == "TOTAL":
            V = np.array([[sum(models[f][i][c] for c in COST_KEYS) for i in idx] for f in files])
        else:
            V = np.array([[models[f][i][k] for i in idx] for f in files])
        per, orc = V.mean(1), V.min(0).mean()
        best = per.min()
        gap = 100 * (1 - orc / best) if best > 0 else 0.0
        shown = np.array2string(np.round(per, 1), max_line_width=200)
        print(f"   {k:<24}{shown:<34}{best:>8.1f}{orc:>9.1f}{gap:>6.0f}%")
        if k == "TOTAL":
            totals = V
    frac = np.mean(totals.argmin(0) != totals.mean(1).argmin())
    print(f"\n   scenarios won by a model OTHER than the globally-best one: {100*frac:.0f}%")
    print("   (high => outcomes are near-independent across seeds; a single policy is not reliably good)")

    # --- 4. cross-method pairing ------------------------------------------
    if args.compare:
        other = load(args.compare)
        shared = sorted(set(other) & set(idx))
        A = np.array([np.mean([models[f][i]["intrusion_time"] for f in files]) for i in shared])
        B = np.array([other[i]["intrusion_time"] for i in shared])
        print(f"\n3. Cross-method pairing on {len(shared)} identical scenarios "
              f"({label} vs {args.compare_label}), intrusion_time:")
        print(f"   {label:<14} mean={A.mean():7.1f} median={np.median(A):6.1f} zero-frac={np.mean(A==0):.2f}")
        print(f"   {args.compare_label:<14} mean={B.mean():7.1f} median={np.median(B):6.1f} zero-frac={np.mean(B==0):.2f}")
        print(f"   corr over scenarios = {np.corrcoef(A, B)[0,1]:.3f}   "
              f"(low => the two methods fail on DIFFERENT scenarios)")
        print(f"   {args.compare_label} better on {100*np.mean(B<A):.0f}% of scenarios; "
              f"paired median diff = {np.median(B-A):+.1f}; paired mean diff = {(B-A).mean():+.1f}")
        print(f"   oracle min(both) mean = {np.minimum(A, B).mean():.1f}")
    print()


if __name__ == "__main__":
    main()
