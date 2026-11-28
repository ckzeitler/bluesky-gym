"""
Seed-stratified (hierarchical) bootstrap comparison — the correction to
`compare_paired.py` / `analyze_paired.py` / `summarize_sweep.py`, none of which
stratify by training seed: all three resample individual episode rows, pooled
across every seed-model in a config, as if episodes were the independent unit.
Episodes from the same trained seed share the same policy, so pooling them
understates the real uncertainty (the seed-to-seed training variance) and can
report a CI as "significant" that would not survive retraining with a new seed.

This tool treats the SEED as the primary sampling unit. Each bootstrap draw:
  1. resamples seed-CSVs with replacement, independently for each config
     (config A's seeds and config B's seeds are resampled from their own pools —
     this is the *unpaired* two-sample case; valid whether or not the seed
     values nominally correspond across configs);
  2. within each resampled seed-CSV, resamples its rows (episodes / agent-
     episodes) with replacement — the inner, within-seed level of the
     hierarchy — then takes that resampled seed's mean;
  3. averages the resampled per-seed means to get config A's and config B's
     statistic for this draw, and records the difference.
The 2.5/97.5 percentiles of that difference distribution are the CI. With only
3-5 seeds per config this CI is necessarily coarse (there just isn't much
seed-level data) — report the raw per-seed means alongside it; for n<~5 the
raw spread is more honest than the percentile CI's false precision.

    python -m scripts.compare_seedstrat --a "eval_seed42/base_seed*.csv" \\
        --b "eval_seed42/attn_seed*.csv" --metric intrusion_time --success-only
"""
import argparse, csv, glob, sys
import numpy as np


def load_seed_csv(path, metric, success_only):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if success_only:
        rows = [r for r in rows if float(r["waypoint_reached"]) > 0.5]
    vals = np.array([float(r[metric]) for r in rows], dtype=float)
    goal = np.mean([float(r["waypoint_reached"]) for r in csv.DictReader(open(path))])
    return vals, float(goal)


def seed_mean_resample(rng, seed_vals_list):
    """One inner-level draw: for each seed's row array, resample rows with
    replacement and take the mean; return the array of per-seed means."""
    means = np.empty(len(seed_vals_list))
    for i, vals in enumerate(seed_vals_list):
        idx = rng.integers(0, len(vals), size=len(vals))
        means[i] = vals[idx].mean()
    return means


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a", required=True, help="glob for config A's per-seed CSVs (baseline)")
    p.add_argument("--b", required=True, help="glob for config B's per-seed CSVs (candidate)")
    p.add_argument("--metric", default="intrusion_time")
    p.add_argument("--success-only", action="store_true")
    p.add_argument("--boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    files_a = sorted(glob.glob(args.a))
    files_b = sorted(glob.glob(args.b))
    if not files_a or not files_b:
        print(f"no files matched: a={args.a!r} ({len(files_a)}), b={args.b!r} ({len(files_b)})")
        sys.exit(1)

    seeds_a = [load_seed_csv(f, args.metric, args.success_only) for f in files_a]
    seeds_b = [load_seed_csv(f, args.metric, args.success_only) for f in files_b]
    vals_a = [v for v, g in seeds_a]
    vals_b = [v for v, g in seeds_b]

    print(f"metric={args.metric}" + ("  [success-only]" if args.success_only else ""))
    print(f"  A: {len(files_a)} seeds  ({', '.join(files_a)})")
    for f, (v, g) in zip(files_a, seeds_a):
        print(f"     {f}: n={len(v)} mean={v.mean():.2f} goal={100*g:.1f}%")
    print(f"  B: {len(files_b)} seeds  ({', '.join(files_b)})")
    for f, (v, g) in zip(files_b, seeds_b):
        print(f"     {f}: n={len(v)} mean={v.mean():.2f} goal={100*g:.1f}%")

    seed_means_a_raw = np.array([v.mean() for v in vals_a])
    seed_means_b_raw = np.array([v.mean() for v in vals_b])
    print(f"\n  raw per-seed means — A: {np.array2string(seed_means_a_raw, precision=2)}"
          f"  (mean {seed_means_a_raw.mean():.2f}, std {seed_means_a_raw.std():.2f})")
    print(f"  raw per-seed means — B: {np.array2string(seed_means_b_raw, precision=2)}"
          f"  (mean {seed_means_b_raw.mean():.2f}, std {seed_means_b_raw.std():.2f})")

    rng = np.random.default_rng(args.seed)
    n_a, n_b = len(vals_a), len(vals_b)
    deltas = np.empty(args.boot)
    for i in range(args.boot):
        ia = rng.integers(0, n_a, size=n_a)
        ib = rng.integers(0, n_b, size=n_b)
        ma = seed_mean_resample(rng, [vals_a[j] for j in ia]).mean()
        mb = seed_mean_resample(rng, [vals_b[j] for j in ib]).mean()
        deltas[i] = mb - ma

    lo, hi = np.percentile(deltas, [2.5, 97.5])
    point = seed_means_b_raw.mean() - seed_means_a_raw.mean()
    print(f"\n  seed-stratified delta (B-A): point={point:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]"
          f"  (n_seeds A={n_a}, B={n_b})")
    verdict = "PASS (CI below 0)" if hi < 0 else \
              ("REGRESSION (CI above 0)" if lo > 0 else "NULL (CI spans 0, seed-level)")
    print(f"  verdict: {verdict}")

    # for comparison: the pooled-episode (uncorrected) CI the old tools would report
    pooled_a = np.concatenate(vals_a)
    pooled_b = np.concatenate(vals_b)
    pdelta = pooled_b.mean() - pooled_a.mean()
    idx_a = rng.integers(0, len(pooled_a), size=(2000, len(pooled_a)))
    idx_b = rng.integers(0, len(pooled_b), size=(2000, len(pooled_b)))
    pboot = pooled_b[idx_b].mean(axis=1) - pooled_a[idx_a].mean(axis=1)
    plo, phi = np.percentile(pboot, [2.5, 97.5])
    print(f"\n  [for contrast] pooled-episode CI (what compare_paired/analyze_paired report):"
          f" point={pdelta:+.3f}  95% CI [{plo:+.3f}, {phi:+.3f}]")


if __name__ == "__main__":
    main()
