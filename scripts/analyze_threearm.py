"""
Four-cell factorial analysis for the per-obstacle-hull x graded-yield comparison.

Consumes the four arms' eval CSVs (`THREEARM_HULL_YIELD.md` §Arms) plus the frozen
episode-class file, and emits the table shapes the protocol pre-registers:

1. **Four-cell table** -- per-arm mean, median and zero-fraction for every scored
   metric and for total safety cost.
2. **Paired diffs against the baseline** -- per episode index, with a percentile
   bootstrap CI over episodes and the better/worse/tied split. Pairing on
   `episode_index` removes scenario difficulty, which dominates the variance on
   every safety metric here; scenario generation draws only from the env's
   `np_random` at reset, so episode k is the same scenario in every arm.
3. **Interaction** -- `C - A - B + baseline`, the factorial's cross term, with a CI
   from the same episode bootstrap applied to the per-episode interaction contrast.
   Sub-additive means the two switches overlap: the geometry switch removes part of
   the squeeze population the yield switch softens.
4. **Per-class splits** -- the same paired diffs restricted to each frozen episode
   class (goal-in-hull, non-spawn-costly, corridor-narrow, spawn-LOS). The classes
   are frozen on the baseline and applied identically to every arm; re-deriving them
   per arm would make them a different set per arm and destroy the pairing.
5. **Counter distributions** -- the traffic-mask and geometry counters per arm.

**One seed per cell.** The bootstrap resamples episodes, so its CIs bound scenario
noise only, not seed-to-seed variance. Screening grade; `PLAN.md` §2.5 requires more
than that before any promotion claim.

Run (from repo root):
    python -m scripts.analyze_threearm --baseline eval_wsa/traffic_s2_seed0.csv \\
        --a eval_wsa/pohull_seed0.csv --b eval_wsa/gyield_seed0.csv \\
        --c eval_wsa/pgy_seed0.csv --classes eval_wsa/threearm_classes.json
"""
import argparse
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import pandas as pd

COST = ["intrusion_time", "time_in_restricted_area", "time_outside_sector"]
HIGHER_IS_BETTER = {"waypoint_reached"}
METRICS = ["intrusion_time", "time_in_restricted_area", "time_outside_sector",
           "intrusion_events", "restricted_area_events", "sector_exit_events",
           "waypoint_reached", "flight_time"]
COUNTERS = ["traffic_blocked_frac", "traffic_yield_frac", "traffic_release_frac",
            "traffic_yield_tier_mean", "traffic_mask_miss", "multi_hull_inside_frac",
            "decision_steps"]


def boot_ci(x, n_boot=10000, alpha=0.05, seed=0):
    """Percentile bootstrap CI of the mean. Fixed seed: the CI is a reported number."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return float("nan"), float("nan")
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def load(path):
    df = pd.read_csv(path).set_index("episode_index").sort_index()
    df["total_cost"] = df[COST].sum(axis=1)
    return df


def paired_table(base, arm, label, index=None, metrics=None):
    rows = []
    a, b = (base, arm) if index is None else (base.loc[index], arm.loc[index])
    for m in (metrics or ["total_cost"] + METRICS):
        d = (b[m] - a[m]).to_numpy(dtype=float)
        lo, hi = boot_ci(d)
        sign = -1.0 if m in HIGHER_IS_BETTER else 1.0
        rows.append(dict(metric=m, base=a[m].mean(), arm=b[m].mean(), diff=d.mean(),
                         lo=lo, hi=hi,
                         better=int((sign * d < 0).sum()), worse=int((sign * d > 0).sum()),
                         tied=int((d == 0).sum())))
    print(f"\n  {label} - baseline, paired on {len(a)} scenarios")
    hdr = (f"  {'metric':<26}{'baseline':>12}{label[:12]:>12}{'diff':>12}"
           f"{'95% CI':>24}{'b/w/t':>16}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for r in rows:
        ci = "[{:+.3f}, {:+.3f}]".format(r["lo"], r["hi"])
        bwt = "{}/{}/{}".format(r["better"], r["worse"], r["tied"])
        print("  {:<26}{:>12.3f}{:>12.3f}{:>+12.3f}{:>24}{:>16}".format(
            r["metric"], r["base"], r["arm"], r["diff"], ci, bwt))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--baseline", required=True)
    p.add_argument("--a", required=True, help="per-obstacle hulls, all-or-nothing yield")
    p.add_argument("--b", required=True, help="cluster hulls, graded yield")
    p.add_argument("--c", required=True, help="both switches")
    p.add_argument("--classes", default=os.path.join(REPO_ROOT, "eval_wsa",
                                                     "threearm_classes.json"))
    p.add_argument("--baseline-label", default="baseline")
    args = p.parse_args()

    arms = {args.baseline_label: load(args.baseline), "pohull": load(args.a),
            "gyield": load(args.b), "pgy": load(args.c)}
    base = arms[args.baseline_label]
    common = base.index
    for name, df in arms.items():
        common = common.intersection(df.index)
    if any(len(df) != len(common) for df in arms.values()):
        print(f"[warn] arms have {[len(d) for d in arms.values()]} episodes; "
              f"{len(common)} paired")
    arms = {k: v.loc[common] for k, v in arms.items()}
    base = arms[args.baseline_label]

    # ------------------------------------------------------------ 1. four cells
    print(f"\n=== four-cell table, {len(common)} paired scenarios ===")
    hdr = f"{'metric':<26}" + "".join(f"{k[:14]:>14}" for k in arms)
    print(hdr)
    print("-" * len(hdr))
    for m in ["total_cost"] + METRICS:
        print(f"{m:<26}" + "".join(f"{df[m].mean():>14.3f}" for df in arms.values()))
    print(f"\n{'median / zero-frac':<26}" + "".join(f"{k[:14]:>14}" for k in arms))
    for m in ["total_cost"] + COST:
        print(f"{m + ' median':<26}" + "".join(f"{df[m].median():>14.1f}"
                                               for df in arms.values()))
        print(f"{m + ' zero-frac':<26}" + "".join(f"{(df[m] == 0).mean():>14.3f}"
                                                  for df in arms.values()))

    # ------------------------------------------- 2. paired diffs vs the baseline
    print("\n=== paired diffs against the baseline (population) ===")
    for name in ("pohull", "gyield", "pgy"):
        paired_table(base, arms[name], name)

    # -------------------------------------------------------- 3. the cross term
    print("\n=== interaction: pgy - pohull - gyield + baseline ===")
    print("  sub-additive (opposite sign to the two main effects) means the switches "
          "overlap.")
    hdr = f"  {'metric':<26}{'A effect':>12}{'B effect':>12}{'C effect':>12}" \
          f"{'interaction':>14}{'95% CI':>24}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for m in ["total_cost"] + METRICS:
        ea = (arms["pohull"][m] - base[m]).to_numpy(dtype=float)
        eb = (arms["gyield"][m] - base[m]).to_numpy(dtype=float)
        ec = (arms["pgy"][m] - base[m]).to_numpy(dtype=float)
        inter = ec - ea - eb
        lo, hi = boot_ci(inter)
        print(f"  {m:<26}{ea.mean():>+12.3f}{eb.mean():>+12.3f}{ec.mean():>+12.3f}"
              f"{inter.mean():>+14.3f}{f'[{lo:+.3f}, {hi:+.3f}]':>24}")

    # --------------------------------------------------- 4. frozen class splits
    if args.classes and os.path.exists(args.classes):
        classes = json.load(open(args.classes))
        for key in ("goal_in_hull", "costly", "corridor_narrow", "spawn_los"):
            if key not in classes:
                continue
            idx = pd.Index([e for e in classes[key]["episodes"] if e in common])
            print(f"\n=== class '{key}' -- {len(idx)} episodes ===")
            print(f"  rule: {classes[key]['rule']}")
            focus = (["waypoint_reached", "flight_time", "total_cost"]
                     if key in ("goal_in_hull", "corridor_narrow")
                     else ["total_cost", "intrusion_time", "intrusion_events",
                           "waypoint_reached", "flight_time"])
            print(f"\n  per-arm mean on this class:")
            print(f"  {'metric':<26}" + "".join(f"{k[:14]:>14}" for k in arms))
            for m in focus:
                print(f"  {m:<26}" + "".join(f"{df.loc[idx, m].mean():>14.3f}"
                                             for df in arms.values()))
            # Seconds per intrusion event, the per-event-duration reading Arm B
            # pre-registers. Ratio of sums, not mean of ratios: episodes with zero
            # events have no defined ratio and must not be dropped from the numerator.
            if key == "costly":
                print(f"\n  {'s per intrusion event':<26}"
                      + "".join(f"{df.loc[idx, 'intrusion_time'].sum() / max(df.loc[idx, 'intrusion_events'].sum(), 1):>14.2f}"
                                for df in arms.values()))
            for name in ("pohull", "gyield", "pgy"):
                paired_table(base, arms[name], name, index=idx, metrics=focus)

    # ------------------------------------------------------------- 5. counters
    print("\n=== counters, per arm ===")
    hdr = f"{'counter':<26}{'arm':>12}{'mean':>12}{'median':>12}{'p90':>12}{'max':>12}"
    print(hdr)
    print("-" * len(hdr))
    for c in COUNTERS:
        for name, df in arms.items():
            if c not in df.columns:
                continue
            v = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
            v = v[np.isfinite(v)]
            if len(v) == 0:
                print(f"{c:<26}{name[:12]:>12}{'--':>12}{'--':>12}{'--':>12}{'--':>12}"
                      f"   (blank in every episode)")
                continue
            print(f"{c:<26}{name[:12]:>12}{v.mean():>12.4f}{np.median(v):>12.4f}"
                  f"{np.quantile(v, 0.9):>12.4f}{v.max():>12.4f}"
                  + (f"   ({len(v)}/{len(df)} episodes)" if len(v) != len(df) else ""))
        print()


if __name__ == "__main__":
    main()
