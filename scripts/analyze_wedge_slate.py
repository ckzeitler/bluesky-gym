"""``DIAG_SLATE_ORDER.md`` Parts 1 and 3 -- the wedge-minus-control frontier tables.

Two tracks, one estimator set, because the two parts ask the same question of different
environments:

* ``--track ma`` (Part 1): the zero-shot transfer arm, three single-agent seeds under
  the control mask and under the manoeuvre wedge. Rows are agent-episodes and a loss of
  separation is charged to both parties, so every quantity is aggregated to **one record
  per episode in per-agent units** (agent-set total / ten aircraft) before anything is
  resampled -- the construction ``MA_MASK_RECIP_ORDER.md`` §6 and ``GEO6_SEEDS_ORDER.md``
  §5.5 both use.
* ``--track sa`` (Part 3): the single-agent arm, three seeds, one aircraft per episode,
  so the episode record is the row itself.

Two rules the tables obey, both of them scars:

1. **Each seed gets its own paired bootstrap; the three seeds are never pooled into
   one.** Pooling three seed-models' episodes resamples the wrong unit -- it is
   count-dependent and treats seed variation as scenario noise -- and
   ``scripts/compare_seedstrat.py`` exists on this project because that was once done.
   Across seeds this reports a mean and a standard deviation over the three points and
   no interval, exactly as ``GEO6_SEEDS_ORDER.md`` §5.3 does.
2. **Success-conditioned flight time is paired over the aircraft that reached goal in
   *both* arms.** Conditioning each arm on its own success set compares different
   aircraft, and the exchange rate the wedge has to be priced at is a like-for-like one.

The pre-registered reading is printed as arithmetic, not as a verdict: sign agreement
across seeds, whether each paired interval excludes zero, and whether the guard rails
(goal not resolved below control; flight-time price stated) hold per seed.

Run:
    python -m scripts.analyze_wedge_slate --track ma \\
        --pair 0=eval_ma_geo6/recip/A_control.csv,eval_ma_geo6/recip/B_wedge.csv \\
        --pair 1=eval_transfer/geo6_sa_in_ma_dev2024_seed1.csv,eval_ma_geo6/recip/B_wedge_seed1.csv \\
        --pair 2=eval_transfer/geo6_sa_in_ma_dev2024_seed2.csv,eval_ma_geo6/recip/B_wedge_seed2.csv

    python -m scripts.analyze_wedge_slate --track sa \\
        --pair 0=eval_wsa/geo6_seed0.csv,eval_wsa/geo6_wedge_seed0.csv \\
        --pair 1=eval_wsa/geo6_seed1.csv,eval_wsa/geo6_wedge_seed1.csv \\
        --pair 2=eval_wsa/geo6_seed2.csv,eval_wsa/geo6_wedge_seed2.csv
"""
import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import pandas as pd

from scripts.analyze_recip import (
    COST, EVENTS, boot_ci, fmt_ci, resolves, per_episode as ma_per_episode,
)

CTX = ["waypoint_reached", "flight_time"]
#: Reported in this order in every paired block.
METRICS = ["total_cost"] + COST + EVENTS + CTX


def load(path, track):
    df = pd.read_csv(path)
    df["total_cost"] = df[COST].sum(axis=1)
    if track == "ma":
        ep = ma_per_episode(df)
    else:
        # One aircraft per episode: the row already is the episode record. Indexed the
        # same way so both tracks flow through identical downstream code.
        ep = df.set_index("episode_index")
    return df, ep


def paired(ctrl_ep, arm_ep, metrics=METRICS):
    common = ctrl_ep.index.intersection(arm_ep.index)
    c, a = ctrl_ep.loc[common], arm_ep.loc[common]
    out = {}
    for m in metrics:
        if m not in c.columns or m not in a.columns:
            continue
        d = (a[m] - c[m]).to_numpy(dtype=float)
        lo, hi = boot_ci(d)
        out[m] = dict(ctrl=float(c[m].mean()), arm=float(a[m].mean()),
                      diff=float(d.mean()), lo=lo, hi=hi,
                      better=int((d < 0).sum()), worse=int((d > 0).sum()),
                      tied=int((d == 0).sum()), n=len(common))
    return out


def success_flight(ctrl_raw, arm_raw, track):
    """Flight time paired over the aircraft that reached goal in both arms.

    Averaged within episode before the bootstrap so the resampling unit stays the
    episode on both tracks -- on the single-agent track that is a no-op, on the
    multi-agent one it is what keeps ten interacting aircraft from being counted as ten
    independent draws.
    """
    key = ["episode_index", "agent"] if track == "ma" else ["episode_index"]
    c = ctrl_raw.set_index(key)
    a = arm_raw.set_index(key)
    both = c.index.intersection(a.index)
    c, a = c.loc[both], a.loc[both]
    keep = (c["waypoint_reached"] == 1) & (a["waypoint_reached"] == 1)
    c, a = c[keep], a[keep]
    if len(c) == 0:
        return 0, float("nan"), float("nan"), float("nan"), float("nan"), float("nan")
    d = a["flight_time"] - c["flight_time"]
    d = d.groupby(level="episode_index").mean() if track == "ma" else d
    lo, hi = boot_ci(d.to_numpy())
    return (int(keep.sum()), float(c["flight_time"].mean()),
            float(a["flight_time"].mean()), float(d.mean()), lo, hi)


def _spread(vals):
    v = np.asarray(vals, dtype=float)
    return v.mean(), v.std(ddof=0), v.min(), v.max()


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--track", choices=["ma", "sa"], required=True)
    p.add_argument("--pair", action="append", required=True,
                   help="SEED=control.csv,arm.csv -- repeatable, one per seed")
    p.add_argument("--label", default="wedge")
    a = p.parse_args()

    pairs = []
    for spec in a.pair:
        seed, paths = spec.split("=", 1)
        cpath, apath = paths.split(",", 1)
        pairs.append((seed, cpath, apath))

    unit = "per agent" if a.track == "ma" else "per aircraft"
    print(f"DIAG_SLATE_ORDER.md -- {a.label} vs control, {a.track.upper()} track, "
          f"costs {unit}")
    print("dev seed 2024 throughout; seed 42 appears nowhere. Each seed's interval is a "
          "10,000-sample\nbootstrap over EPISODES within that seed; the across-seed row "
          "is a mean and sd over the\nthree points, with no interval, because three "
          "seed-models' episodes are not one population.\n")

    per_seed, flights = {}, {}
    for seed, cpath, apath in pairs:
        craw, cep = load(cpath, a.track)
        araw, aep = load(apath, a.track)
        res = paired(cep, aep)
        per_seed[seed] = res
        flights[seed] = success_flight(craw, araw, a.track)
        n = res["total_cost"]["n"]
        print(f"=== seed {seed}   control={os.path.basename(cpath)}  "
              f"{a.label}={os.path.basename(apath)}   {n} paired episodes")
        hdr = (f"{'metric':<26}{'control':>11}{a.label:>13}{'paired diff':>13}"
               f"{'95% CI':>24}{'b/w/t':>17}")
        print(hdr)
        print("-" * len(hdr))
        for m, r in res.items():
            mark = " *" if resolves(r["lo"], r["hi"]) else "  "
            bwt = "{}/{}/{}".format(r["better"], r["worse"], r["tied"])
            print(f"{m:<26}{r['ctrl']:>11.3f}{r['arm']:>13.3f}{r['diff']:>+13.3f}"
                  f"{fmt_ci(r['lo'], r['hi']):>24}{bwt:>15}{mark}")
        n_ac, cf, af, df, flo, fhi = flights[seed]
        print(f"success-conditioned flight time, paired over the "
              f"{n_ac} aircraft that reached goal in both arms: "
              f"{cf:.1f} s -> {af:.1f} s, diff {df:+.2f} s {fmt_ci(flo, fhi)}\n")

    # ---------------------------------------------------------- the seed table
    seeds = [s for s, _, _ in pairs]
    print("=== the frontier table: three seeds x {control, " + a.label + "}")
    hdr = (f"{'seed':<7}{'ctrl cost':>11}{a.label + ' cost':>13}{'diff':>10}"
           f"{'95% CI':>22}{'ctrl goal%':>12}{'arm goal%':>11}{'goal diff pp':>14}"
           f"{'flight +s':>11}{'flight CI':>20}")
    print(hdr)
    print("-" * len(hdr))
    for s in seeds:
        tc = per_seed[s]["total_cost"]
        g = per_seed[s]["waypoint_reached"]
        _, _, _, fd, flo, fhi = flights[s]
        print(f"{s:<7}{tc['ctrl']:>11.3f}{tc['arm']:>13.3f}{tc['diff']:>+10.3f}"
              f"{fmt_ci(tc['lo'], tc['hi']):>22}{100 * g['ctrl']:>12.2f}"
              f"{100 * g['arm']:>11.2f}{100 * g['diff']:>+14.3f}"
              f"{fd:>+11.2f}{fmt_ci(flo, fhi):>20}")
    for key, lbl in (("total_cost", "total cost"), ("intrusion_time", "intrusion time")):
        cm, cs, cmin, cmax = _spread([per_seed[s][key]["ctrl"] for s in seeds])
        am, asd, amin, amax = _spread([per_seed[s][key]["arm"] for s in seeds])
        dm, ds, dmin, dmax = _spread([per_seed[s][key]["diff"] for s in seeds])
        print(f"\nacross seeds, {lbl}: control {cm:.3f} +- {cs:.3f} "
              f"[{cmin:.3f}, {cmax:.3f}]   {a.label} {am:.3f} +- {asd:.3f} "
              f"[{amin:.3f}, {amax:.3f}]   diff {dm:+.3f} +- {ds:.3f} "
              f"[{dmin:+.3f}, {dmax:+.3f}]")

    # ------------------------------------------------- the pre-registered reading
    print("\n=== the pre-registered reading, evaluated as arithmetic")
    for key in ("total_cost", "intrusion_time"):
        diffs = [per_seed[s][key]["diff"] for s in seeds]
        res_ = [resolves(per_seed[s][key]["lo"], per_seed[s][key]["hi"]) for s in seeds]
        same = all(d < 0 for d in diffs) or all(d > 0 for d in diffs)
        print(f"  {key}: signs {'all negative' if all(d < 0 for d in diffs) else ('all positive' if all(d > 0 for d in diffs) else 'mixed')}"
              f"; intervals excluding zero on {sum(res_)} of {len(seeds)} seeds"
              f"; same-sign-and-resolved on "
              f"{sum(1 for d, r in zip(diffs, res_) if r and same)} of {len(seeds)}")
    for s in seeds:
        g = per_seed[s]["waypoint_reached"]
        below = resolves(g["lo"], g["hi"]) and g["diff"] < 0
        print(f"  seed {s} goal guard rail: diff {100 * g['diff']:+.3f} pp "
              f"{fmt_ci(100 * g['lo'], 100 * g['hi'])} -- "
              f"{'RESOLVED BELOW CONTROL' if below else 'not resolved below control'}")


if __name__ == "__main__":
    main()
