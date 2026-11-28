"""
Scenario-paired analysis of two no-retrain preview CSVs.

The table shape ``WSA_ARCMASK.md`` §10.3 reports, made reproducible: per-arm mean,
median and zero-fraction; then the **paired** diff (b - a) per episode index with a
bootstrap CI, and the better/worse/tied split.

Pairing is on ``episode_index``, which is the scenario: scenario generation draws only
from the env's ``np_random`` at reset, independent of the policy, so the k-th episode
is the same scenario in both arms given the same eval seed. Pairing on it removes
scenario difficulty, which dominates the variance on every safety metric here.

The bootstrap resamples **episodes**, so its CI bounds scenario noise only. Both arms
here are the same trained policy, so there is no seed-to-seed variance to bound and
episode resampling is the correct unit (contrast ``compare_seedstrat.py``, which exists
because pooling episodes across *different* seed-models is the wrong unit). A no-retrain
preview is direction-only regardless: it measures a mechanical change to trajectories
the current policy produces, not what a policy trained under the change would do.

Run:
    python -m scripts.analyze_preview --a eval_wsa/traffic_off.csv \\
        --b eval_wsa/traffic_on.csv --label-a "traffic off" --label-b "traffic on"
"""
import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import pandas as pd

# The four scored safety costs sum to the "total safety cost" this project reports.
COST = ["intrusion_time", "time_in_restricted_area", "time_outside_sector"]
# Every other metric here is a cost, so a negative paired diff is an improvement.
# `waypoint_reached` is the one where up is good, and getting that backwards
# silently inverts a whole column of the reported table.
HIGHER_IS_BETTER = {"waypoint_reached"}
METRICS = ["intrusion_time", "time_in_restricted_area", "time_outside_sector",
           "intrusion_events", "restricted_area_events", "sector_exit_events",
           "waypoint_reached", "flight_time"]


def boot_ci(x, n_boot=10000, alpha=0.05, seed=0):
    """Percentile bootstrap CI of the mean. Fixed seed: the CI is a reported number."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", required=True, help="baseline CSV")
    p.add_argument("--b", required=True, help="treatment CSV")
    p.add_argument("--label-a", default="a")
    p.add_argument("--label-b", default="b")
    p.add_argument("--extra", default="",
                   help="comma-separated extra columns to summarise per-arm (no diff)")
    p.add_argument("--only-tied-goal", action="store_true",
                   help="restrict to episodes where both arms reached the goal or both "
                        "failed. CLAUDE.md: flight_time accrues on failed episodes too, "
                        "and an episode that gives up early banks low intrusion_time for "
                        "the wrong reason -- so a safety improvement that only survives "
                        "unconditioned is a loitering artifact, not avoidance.")
    p.add_argument("--subset", default="",
                   help="comma-separated episode indices to restrict the table to, or "
                        "`a-failed` for every episode the baseline arm did not reach the "
                        "goal on. The named-test-set reading: a failure set frozen on the "
                        "baseline and applied identically to both arms, never re-derived "
                        "per arm (which would make it a different set per arm and destroy "
                        "the pairing).")
    args = p.parse_args()

    a = pd.read_csv(args.a).set_index("episode_index").sort_index()
    b = pd.read_csv(args.b).set_index("episode_index").sort_index()
    common = a.index.intersection(b.index)
    if len(common) != len(a) or len(common) != len(b):
        print(f"[warn] {len(a)} vs {len(b)} episodes, {len(common)} paired")
    a, b = a.loc[common], b.loc[common]
    if args.subset:
        if args.subset == "a-failed":
            idx = a.index[a["waypoint_reached"] == 0]
        else:
            idx = [int(v) for v in args.subset.split(",") if v.strip() != ""]
        a, b = a.loc[idx], b.loc[idx]
        print(f"[subset] {args.subset if args.subset != 'a-failed' else 'baseline failures'}"
              f": {len(a)} episodes -> {sorted(int(i) for i in a.index)}")
    if args.only_tied_goal:
        keep = a["waypoint_reached"] == b["waypoint_reached"]
        print(f"[conditioned] {int(keep.sum())} of {len(keep)} episodes tied on "
              f"waypoint_reached; {int((~keep).sum())} dropped")
        a, b = a[keep], b[keep]

    a["total_cost"] = a[COST].sum(axis=1)
    b["total_cost"] = b[COST].sum(axis=1)

    print(f"paired on {len(a)} scenarios: {args.label_a} -> {args.label_b}\n")
    hdr = f"{'metric':<26}{args.label_a:>14}{args.label_b:>14}{'paired diff':>14}" \
          f"{'95% CI':>22}{'b/w/t':>16}"
    print(hdr)
    print("-" * len(hdr))
    for m in ["total_cost"] + METRICS:
        d = (b[m] - a[m]).to_numpy()
        lo, hi = boot_ci(d)
        sign = -1.0 if m in HIGHER_IS_BETTER else 1.0
        better = int((sign * d < 0).sum())
        worse = int((sign * d > 0).sum())
        tied = int((d == 0).sum())
        print(f"{m:<26}{a[m].mean():>14.3f}{b[m].mean():>14.3f}{d.mean():>+14.3f}"
              f"{f'[{lo:+.3f}, {hi:+.3f}]':>22}{f'{better}/{worse}/{tied}':>16}")

    print(f"\n{'metric':<26}{'median a':>12}{'median b':>12}"
          f"{'zero-frac a':>14}{'zero-frac b':>14}")
    for m in ["total_cost"] + COST:
        print(f"{m:<26}{a[m].median():>12.1f}{b[m].median():>12.1f}"
              f"{(a[m] == 0).mean():>14.3f}{(b[m] == 0).mean():>14.3f}")

    extra = [c for c in args.extra.split(",") if c]
    if extra:
        print(f"\n{'column':<26}{'arm':>8}{'mean':>10}{'median':>10}{'p90':>10}"
              f"{'max':>10}{'zero-frac':>12}")
        for c in extra:
            for label, df in ((args.label_a, a), (args.label_b, b)):
                if c not in df.columns:
                    continue
                v = df[c].to_numpy(dtype=float)
                print(f"{c:<26}{label:>8}{v.mean():>10.4f}{np.median(v):>10.4f}"
                      f"{np.quantile(v, 0.9):>10.4f}{v.max():>10.4f}"
                      f"{(v == 0).mean():>12.3f}")


if __name__ == "__main__":
    main()
