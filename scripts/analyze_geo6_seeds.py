"""
``GEO6_SEEDS_ORDER.md`` §4: the pre-registered readings for the geo6 seed set.

Two blocks, one per evaluation track, plus the rank-agreement table §4.3 asks for.

**Single-agent** (``scripts.preview_traffic_mask`` CSVs, one row per episode). Per-seed
population means for the scored metrics and the total safety cost, then the across-seed
mean and spread. The spread is reported as min/max and standard deviation over the *seeds*
-- three points, no CI. Pooling the three seeds' episodes and bootstrapping them would
resample the wrong unit (``scripts/compare_seedstrat.py`` exists because that error was
made on this project before); a bootstrap CI is therefore printed only *within* a seed,
where the episode is the correct unit and the interval bounds scenario noise alone.

**Zero-shot transfer** (``scripts.eval_sa_in_ma`` CSVs, one row per agent-episode). Rows
are aggregated to one record per episode first -- costs summed over the ten aircraft, then
divided by ten so the numbers read in the per-agent units ``MA_PORT_RESULTS.md`` §4 uses --
and the within-seed bootstrap resamples those episode records. Same unit as §4's
4.96 [3.99, 6.10], which this script reproduces from the reference file as its own check.

The four scored occupancy costs that sum to "total safety cost" on this project are
``intrusion_time + time_in_restricted_area + time_outside_sector``; ``flight_time`` is
reported separately and success-conditioned, per ``CLAUDE.md``.

No conclusions are drawn here; the script prints numbers.

Run:
    python -m scripts.analyze_geo6_seeds \\
        --sa seed0=eval_wsa/geo6_seed0.csv \\
        --sa seed1=eval_wsa/geo6_seed1.csv \\
        --sa seed2=eval_wsa/geo6_seed2.csv \\
        --transfer seed0=eval_transfer/geo6_sa_in_ma_dev2024.csv \\
        --transfer seed1=eval_transfer/geo6_sa_in_ma_dev2024_seed1.csv \\
        --transfer seed2=eval_transfer/geo6_sa_in_ma_dev2024_seed2.csv
"""
import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import pandas as pd

COST = ["intrusion_time", "time_in_restricted_area", "time_outside_sector"]
SA_METRICS = COST + ["intrusion_events", "restricted_area_events", "sector_exit_events",
                     "waypoint_reached", "flight_time"]


def boot_ci(x, n_boot=10000, alpha=0.05, seed=0):
    """Percentile bootstrap CI of the mean. Fixed seed: the CI is a reported number."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def parse_pairs(items):
    out = []
    for it in items:
        if "=" not in it:
            raise SystemExit(f"expected label=path, got {it!r}")
        label, path = it.split("=", 1)
        out.append((label, path))
    return out


def spread(vals):
    """Across-seed summary: mean, population std, min, max. Three points, no CI."""
    a = np.asarray(vals, dtype=float)
    return a.mean(), a.std(ddof=0), a.min(), a.max()


def sa_block(pairs):
    print("\n" + "=" * 78)
    print("1. Single-agent, dev-2024 population means (one row per episode)")
    print("=" * 78)
    rows = {}
    for label, path in pairs:
        df = pd.read_csv(path)
        r = {m: float(df[m].mean()) for m in SA_METRICS if m in df}
        r["total_cost"] = float(df[COST].sum(axis=1).mean())
        r["failures"] = int((df["waypoint_reached"] == 0).sum())
        r["n"] = len(df)
        if "geo_offdomain_frac" in df:
            r["geo_offdomain_frac"] = float(df["geo_offdomain_frac"].mean())
        lo, hi = boot_ci(df[COST].sum(axis=1).to_numpy())
        r["total_ci"] = (lo, hi)
        sub = df[df["waypoint_reached"] == 1]
        r["flight_time_success"] = float(sub["flight_time"].mean()) if len(sub) else float("nan")
        rows[label] = r

    order = [l for l, _ in pairs]
    keys = ["total_cost", "intrusion_time", "time_in_restricted_area", "time_outside_sector",
            "intrusion_events", "restricted_area_events", "sector_exit_events",
            "waypoint_reached", "flight_time", "flight_time_success", "geo_offdomain_frac"]
    w = max(len(k) for k in keys) + 2
    print(f"{'metric':<{w}}" + "".join(f"{l:>14}" for l in order)
          + f"{'mean':>14}{'sd':>10}{'min':>10}{'max':>10}")
    for k in keys:
        vals = [rows[l].get(k, float('nan')) for l in order]
        if all(np.isnan(v) for v in vals):
            continue
        m, sd, lo, hi = spread(vals)
        print(f"{k:<{w}}" + "".join(f"{v:>14.4f}" for v in vals)
              + f"{m:>14.4f}{sd:>10.4f}{lo:>10.4f}{hi:>10.4f}")
    print(f"{'failures':<{w}}" + "".join(f"{rows[l]['failures']:>14d}" for l in order))
    print(f"{'episodes':<{w}}" + "".join(f"{rows[l]['n']:>14d}" for l in order))
    print("\nwithin-seed 95 % episode-bootstrap CI on total safety cost "
          "(bounds scenario noise inside one seed; not an across-seed interval):")
    for l in order:
        lo, hi = rows[l]["total_ci"]
        print(f"  {l:<8} {rows[l]['total_cost']:.3f}  [{lo:.3f}, {hi:.3f}]")
    return rows


def transfer_block(pairs, n_agents=10):
    print("\n" + "=" * 78)
    print("2. Zero-shot transfer, dev-2024, per agent (episode is the resampling unit)")
    print("=" * 78)
    rows = {}
    for label, path in pairs:
        df = pd.read_csv(path)
        df["total_cost"] = df[COST].sum(axis=1)
        ep = df.groupby("episode_index")[COST + ["total_cost"]].sum() / n_agents
        r = {f"{c}_per_agent": float(ep[c].mean()) for c in COST}
        r["total_per_agent"] = float(ep["total_cost"].mean())
        r["total_ci"] = boot_ci(ep["total_cost"].to_numpy())
        r["goal_pct"] = 100.0 * float(df["waypoint_reached"].mean())
        sub = df[df["waypoint_reached"] == 1]
        r["flight_time_success"] = float(sub["flight_time"].mean()) if len(sub) else float("nan")
        r["n_success"] = int(len(sub))
        for k in ("reversal_rate", "mutual_yield", "los_seconds_per_event"):
            if k in df:
                v = df[k].to_numpy(dtype=float)
                v = v[np.isfinite(v)]
                r[k] = float(v.mean()) if v.size else float("nan")
        onsets = float(df["intrusion_events"].sum())
        if "traffic_miss" in df and onsets:
            r["traffic_miss_pct"] = 100.0 * float(df["traffic_miss"].sum()) / onsets
        r["onsets"] = onsets
        r["n_rows"] = len(df)
        rows[label] = r

    order = [l for l, _ in pairs]
    keys = ["goal_pct", "total_per_agent", "intrusion_time_per_agent",
            "time_in_restricted_area_per_agent", "time_outside_sector_per_agent",
            "flight_time_success", "reversal_rate", "mutual_yield",
            "traffic_miss_pct", "los_seconds_per_event"]
    w = max(len(k) for k in keys) + 2
    print(f"{'metric':<{w}}" + "".join(f"{l:>14}" for l in order)
          + f"{'mean':>14}{'sd':>10}{'min':>10}{'max':>10}")
    for k in keys:
        vals = [rows[l].get(k, float('nan')) for l in order]
        if all(np.isnan(v) for v in vals):
            continue
        m, sd, lo, hi = spread(vals)
        print(f"{k:<{w}}" + "".join(f"{v:>14.4f}" for v in vals)
              + f"{m:>14.4f}{sd:>10.4f}{lo:>10.4f}{hi:>10.4f}")
    print(f"{'agent-eps':<{w}}" + "".join(f"{rows[l]['n_rows']:>14d}" for l in order))
    print("\nwithin-seed 95 % episode-bootstrap CI on total cost per agent:")
    for l in order:
        lo, hi = rows[l]["total_ci"]
        print(f"  {l:<8} {rows[l]['total_per_agent']:.3f}  [{lo:.3f}, {hi:.3f}]")
    return rows


def rank_block(sa, tr):
    common = [l for l in sa if l in tr]
    if len(common) < 2:
        return
    print("\n" + "=" * 78)
    print("3. Rank agreement, single-agent vs transfer (data only, no test)")
    print("=" * 78)
    sa_rank = sorted(common, key=lambda l: sa[l]["total_cost"])
    tr_rank = sorted(common, key=lambda l: tr[l]["total_per_agent"])
    print(f"  by single-agent total safety cost (best first): "
          + ", ".join(f"{l} ({sa[l]['total_cost']:.3f})" for l in sa_rank))
    print(f"  by transfer total cost per agent (best first):  "
          + ", ".join(f"{l} ({tr[l]['total_per_agent']:.3f})" for l in tr_rank))
    print(f"  identical ordering: {sa_rank == tr_rank}")
    if len(common) >= 3:
        x = np.array([sa[l]["total_cost"] for l in common])
        y = np.array([tr[l]["total_per_agent"] for l in common])
        rx = np.argsort(np.argsort(x)).astype(float)
        ry = np.argsort(np.argsort(y)).astype(float)
        rho = float(np.corrcoef(rx, ry)[0, 1])
        print(f"  Spearman rho over {len(common)} points: {rho:+.3f} "
              f"(three points; reported as data, not as a test)")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sa", action="append", default=[], help="label=path, repeatable")
    p.add_argument("--transfer", action="append", default=[], help="label=path, repeatable")
    p.add_argument("--n-agents", type=int, default=10)
    args = p.parse_args()

    sa = sa_block(parse_pairs(args.sa)) if args.sa else {}
    tr = transfer_block(parse_pairs(args.transfer), args.n_agents) if args.transfer else {}
    if sa and tr:
        rank_block(sa, tr)


if __name__ == "__main__":
    main()
