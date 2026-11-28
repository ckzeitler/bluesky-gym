"""
Summarize the reward safety-scale sweep: one row per config with the intrusion
vs goal-completion tradeoff, so the Pareto knee is visible.

Reports (IQM + 95% bootstrap CI over pooled episodes, and goal% as a mean):
  goal_completion, intrusion_time, time_in_restricted_area, and flight_time
  CONDITIONED ON SUCCESS (raw flight_time is meaningless when episodes fail).

Run:  python -m scripts.summarize_sweep --dir eval_sweep
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

RNG = np.random.default_rng(0)


def iqm(x):
    x = np.sort(np.asarray(x, float))
    if len(x) == 0:
        return np.nan
    lo, hi = int(np.floor(0.25 * len(x))), int(np.ceil(0.75 * len(x)))
    return float(np.mean(x[lo:hi] if hi > lo else x))


def boot_ci(x, n_boot=2000):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (np.nan, np.nan)
    idx = RNG.integers(0, len(x), size=(n_boot, len(x)))
    s = np.array([iqm(x[i]) for i in idx])
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="eval_sweep")
    args = p.parse_args()
    files = glob.glob(os.path.join(args.dir, "*.csv"))
    if not files:
        raise SystemExit(f"no CSVs in {args.dir}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

    # order configs by numeric scale in the label sN
    def scale_of(c):
        try:
            return float(str(c).lstrip("s"))
        except ValueError:
            return 1e9
    configs = sorted(df.config.unique(), key=scale_of)

    print(f"loaded {len(df)} rows over configs: {configs}\n")
    print("| config | seeds | goal% | intrusion_time IQM [CI] | restricted_time IQM [CI] | flight_time|success IQM |")
    print("| --- | --- | ---: | --- | --- | ---: |")
    for c in configs:
        d = df[df.config == c]
        nseed = d.model.nunique()
        goal = 100.0 * d.waypoint_reached.mean()
        it, itlo, ithi = iqm(d.intrusion_time), *boot_ci(d.intrusion_time)
        rt, rtlo, rthi = iqm(d.time_in_restricted_area), *boot_ci(d.time_in_restricted_area)
        succ = d[d.waypoint_reached == 1]
        ft = iqm(succ.flight_time) if len(succ) else float("nan")
        print(f"| {c} | {nseed} | {goal:.1f} | {it:.1f} [{itlo:.1f}, {ithi:.1f}] "
              f"| {rt:.1f} [{rtlo:.1f}, {rthi:.1f}] | {ft:.0f} |")


if __name__ == "__main__":
    main()
