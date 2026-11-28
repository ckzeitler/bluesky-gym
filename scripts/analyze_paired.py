"""
Paired analysis of base vs v1 eval CSVs (from eval_competition_model).

Reports, per scored metric:
  * per-config IQM (interquartile mean) with a bootstrap 95% CI, pooled over all
    seed-models' episodes;
  * the SCENARIO-PAIRED effect of the obs change: for each eval scenario (episode
    index) average the metric over each config's seed-models, take v1 - base, then
    IQM + bootstrap CI over scenarios. Pairing on the scenario controls for
    scenario difficulty, which is the dominant source of variance.

A negative paired diff on a safety metric (intrusion_time, restricted-area time,
events) means v1 helped. Goal rate / flight_time reported for context.

Run:  python -m scripts.analyze_paired --dir eval
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

SAFETY = ["intrusion_time", "time_in_restricted_area", "intrusion_events",
          "restricted_area_events"]
CONTEXT = ["waypoint_reached", "flight_time"]
RNG = np.random.default_rng(0)


def iqm(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    if n == 0:
        return np.nan
    lo, hi = int(np.floor(0.25 * n)), int(np.ceil(0.75 * n))
    mid = x[lo:hi] if hi > lo else x
    return float(np.mean(mid))


def boot_ci(x, stat=iqm, n_boot=2000, alpha=0.05):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (np.nan, np.nan)
    idx = RNG.integers(0, len(x), size=(n_boot, len(x)))
    stats = np.array([stat(x[i]) for i in idx])
    return (float(np.percentile(stats, 100 * alpha / 2)),
            float(np.percentile(stats, 100 * (1 - alpha / 2))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="eval")
    p.add_argument("--configs", default="base,v1",
                   help="two env tags to compare: '<control>,<treatment>' (diff = treatment - control)")
    args = p.parse_args()
    CTRL, TREAT = args.configs.split(",")

    files = glob.glob(os.path.join(args.dir, "*.csv"))
    if not files:
        raise SystemExit(f"no CSVs in {args.dir}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df[df.env.isin([CTRL, TREAT])]
    n_seeds = {c: df[df.env == c].model.nunique() for c in (CTRL, TREAT)}
    print(f"loaded {len(df)} rows | seed-models: {CTRL}={n_seeds[CTRL]} {TREAT}={n_seeds[TREAT]}")

    # --- per-config IQM (pooled episodes) ---
    print("\n### Per-config IQM (pooled over seed-models), 95% bootstrap CI\n")
    print(f"| Metric | {CTRL} IQM [CI] | {TREAT} IQM [CI] |")
    print("| --- | --- | --- |")
    for m in SAFETY + CONTEXT:
        b = df[df.env == CTRL][m].values
        v = df[df.env == TREAT][m].values
        bl, bh = boot_ci(b); vl, vh = boot_ci(v)
        print(f"| {m} | {iqm(b):.2f} [{bl:.2f}, {bh:.2f}] | {iqm(v):.2f} [{vl:.2f}, {vh:.2f}] |")

    # --- scenario-paired diff (treatment - control) ---
    print(f"\n### Scenario-paired effect  {TREAT} - {CTRL}  (negative = {TREAT} better on safety)\n")
    print("| Metric | paired IQM diff [95% CI] |")
    print("| --- | --- |")
    for m in SAFETY + CONTEXT:
        piv = (df.groupby(["env", "episode_index"])[m].mean()
                 .unstack("env"))
        if not {CTRL, TREAT}.issubset(piv.columns):
            continue
        diff = (piv[TREAT] - piv[CTRL]).dropna().values
        lo, hi = boot_ci(diff)
        # helps/hurts only for SAFETY metrics, where lower is unambiguously better.
        # waypoint_reached (higher better) and flight_time (only meaningful | success)
        # are left unflagged to avoid a misleading direction.
        flag = ""
        if m in SAFETY:
            flag = f"  <-- {TREAT} helps" if hi < 0 else (f"  <-- {TREAT} hurts" if lo > 0 else "")
        print(f"| {m} | {iqm(diff):+.2f} [{lo:+.2f}, {hi:+.2f}]{flag} |")


if __name__ == "__main__":
    main()
