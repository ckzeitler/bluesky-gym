"""Seed-42 rows for the natively-trained **shielded** multi-agent policies.

Additive to ``scripts/analyze_ma_seed42.py``: that script's rows (zero-shot transfer,
MAPPO x3, neutral) and their intervals are already reported and are not recomputed here.
This adds the two native SAC policies trained in row A's own environment
(``ma_arcmask_pohull_geo6`` -- traffic mask, per-obstacle hulls, shield margin, correction
penalty, geodesic field), so the multi-agent comparison can be made against a policy that
carries the same shielding rather than against MAPPO, which carries none.

Both arms are reported. **Neither is selected on the strength of its seed-42 result** --
they were fixed in advance as the two ends of the native range measured on dev 2024:
``E2`` is the anchor the multi-agent write-ups are built on, ``buffull`` is the strongest
native arm there.

Two caveats belong beside every number here:

* each native arm exists at **one training seed** (seed0), so neither row gets the
  three-seed treatment the order required of MAPPO;
* the native arms trained to ~227k env steps against the transferred policy's 1M
  single-agent steps, so **training budget is confounded with shielding** in any
  transfer-minus-native difference, and the confound favours the transfer row.

Reuses the same episode-level bootstrap, the same resample count and the same private
generator seed as the core script, so the intervals are directly comparable and the
paired differences use the same episode resamples.

Run:  python -m scripts.analyze_ma_seed42_native
"""
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np

from scripts.analyze_ma_seed42 import (ALL_KEYS, COST, RNG_SEED, boot_idx, ci, ci_ratio,
                                       col, episode_stats, fmt, load, official_table)

NATIVE = {
    "N1 native E2 @225k": "eval_ma_seed42/geo6_native_e2.csv",
    "N2 native buffull @225k": "eval_ma_seed42/geo6_native_buffull.csv",
}
EXISTING = {
    "A  zero-shot transfer (geo6)": "eval_ma_seed42/geo6_transfer_seed0.csv",
    "B0 MAPPO seed 0": "eval_mappo/mappo_seed0.csv",
    "B1 MAPPO seed 1": "eval_mappo/mappo_seed1.csv",
    "B2 MAPPO seed 2": "eval_mappo/mappo_seed2.csv",
    "C  neutral baseline": "eval_ma_seed42/neutral_base.csv",
}
DEV = {
    "N1 native E2 @225k": "eval_ma_geo6/dev2024_e2_ckpt225k.csv",
    "N2 native buffull @225k": "eval_ma_geo6/buffer/buffull_225000.csv",
}


def main():
    rng = np.random.default_rng(RNG_SEED)
    data, stats = {}, {}
    for label, p in {**NATIVE, **EXISTING}.items():
        x, n_ep, has_agent = load(p)
        data[label], stats[label] = x, episode_stats(x)
        print(f"loaded {label:28s} {p}  episodes={n_ep} "
              f"agent-eps={x.shape[0]*x.shape[1]} "
              f"format={'agent-column' if has_agent else 'official record-index'}")
    n_ep = data["A  zero-shot transfer (geo6)"].shape[0]
    assert all(v.shape[0] == n_ep for v in data.values()), "episode counts differ"
    idx = boot_idx(n_ep, rng)

    print("\n\n## N1. Official-format tables, native shielded rows")
    for label in NATIVE:
        official_table(data[label], label)

    print("\n\n## N2. Per-agent totals, 95 % bootstrap over episodes\n")
    print("| Row | shielded | cost/agent [s] | intrusion [ac-s] | restricted [s] "
          "| outside sector [s] | goal [%] | flight time, success-cond. [s] |")
    print("| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    rows = {}
    for label in {**NATIVE, **EXISTING}:
        s = stats[label]
        r = {k: ci(s[k], idx) for k in ["cost_per_agent", *COST, "goal_pct"]}
        r["flight_succ"] = ci_ratio(s["_ft_num"], s["_ft_den"], idx)
        rows[label] = r
        shield = "yes" if (label.startswith("N") or label.startswith("A")) else "no"
        print(f"| {label} | {shield} | {fmt(r['cost_per_agent'], 3)} "
              f"| {fmt(r['intrusion_time'], 3)} | {fmt(r['time_in_restricted_area'], 3)} "
              f"| {fmt(r['time_outside_sector'], 3)} | {fmt(r['goal_pct'])} "
              f"| {fmt(r['flight_succ'], 1)} |")

    print("\n\n## N3. Paired differences on the same 1,000 seed-42 episodes\n")
    print("Same scenario stream, verified policy-independently by the reset-only geometry "
          "probe; the native arms run in the identical env class as row A, so the A-vs-native "
          "rows are the shielding-matched comparison.\n")
    print("| Pair | Δ cost/agent [s] | Δ goal [%] |")
    print("| --- | ---: | ---: |")
    A, C = "A  zero-shot transfer (geo6)", "C  neutral baseline"
    pairs = ([(A, n) for n in NATIVE] + [(n, C) for n in NATIVE]
             + [(n, f"B{s} MAPPO seed {s}") for n in NATIVE for s in (0, 1, 2)]
             + [("N1 native E2 @225k", "N2 native buffull @225k")])
    for p, q in pairs:
        out = []
        for key in ("cost_per_agent", "goal_pct"):
            out.append(fmt(ci(stats[p][key] - stats[q][key], idx), 3))
        print(f"| {p.split()[0]} − {q.split()[0]} | {out[0]} | {out[1]} |")

    print("\n\n## N4. Native rows: seed 42 vs dev 2024 (unpaired difference of means)\n")
    print("| Row | quantity | seed 42 | dev 2024 | Δ (42 − 2024) |")
    print("| --- | --- | ---: | ---: | ---: |")
    for label, devpath in DEV.items():
        dx, dev_ep, _ = load(devpath)
        ds = episode_stats(dx)
        didx = boot_idx(dev_ep, rng)
        for key, name, pr in [("cost_per_agent", "cost/agent [s]", 3),
                              ("goal_pct", "goal [%]", 2)]:
            a42, a24 = stats[label][key], ds[key]
            d = a42[idx].mean(axis=1) - a24[didx].mean(axis=1)
            print(f"| {label.split()[0]} | {name} | {fmt(ci(a42, idx), pr)} "
                  f"| {fmt(ci(a24, didx), pr)} | {a42.mean()-a24.mean():.{pr}f} "
                  f"[{np.percentile(d,2.5):.{pr}f}, {np.percentile(d,97.5):.{pr}f}] |")

    print("\n\n## N5. Failures, native rows\n")
    print("| Row | failed agent-eps | of 10,000 [%] | failures with zero safety cost |")
    print("| --- | ---: | ---: | ---: |")
    for label in NATIVE:
        flat = data[label].reshape(-1, len(ALL_KEYS))
        fail = col(flat, "waypoint_reached") < 0.5
        zero = fail & (sum(col(flat, k) for k in COST) == 0.0)
        print(f"| {label} | {fail.sum()} | {100.0*fail.mean():.2f} | {zero.sum()} |")

    breakdown(stats, data, idx, "A  zero-shot transfer (geo6)", "N1 native E2 @225k")


def breakdown(stats, data, idx, left, right):
    """Full per-agent breakdown of safety cost and goal completion for two rows.

    Every quantity is per aircraft: the metric summed over an episode's ten aircraft and
    divided by ten, bootstrapped over the 1,000 episodes. The paired column resamples the
    same episode indices for both rows, which is valid because all rows run the identical
    seeded scenario stream. Event counts are rising edges (`CLAUDE.md`), so they are counts
    per aircraft per episode, not rates. Success-conditioned flight time is a ratio of sums,
    so its paired difference is the difference of the two ratios formed inside each
    resample, not a mean of per-episode differences.
    """
    ROWS = [("**Total safety cost [s]**", "cost_per_agent", 3),
            ("\u00a0\u00a0intrusion time [ac-s]", "intrusion_time", 3),
            ("\u00a0\u00a0restricted-area time [s]", "time_in_restricted_area", 3),
            ("\u00a0\u00a0time outside sector [s]", "time_outside_sector", 3),
            ("Intrusion events", "intrusion_events", 4),
            ("Restricted-area events", "restricted_area_events", 4),
            ("Sector-exit events", "sector_exit_events", 4),
            ("**Goal completion [%]**", "goal_pct", 2)]
    # `episode_stats` carries only the cost components and goal; the event counts are
    # read straight off the raw arrays here, averaged over each episode's ten aircraft.
    def per_ep(label, key):
        return col(data[label], key).mean(axis=1)

    def series(label, key):
        return stats[label][key] if key in stats[label] else per_ep(label, key)

    ln_, rn_ = left.split()[0], right.split()[0]
    print(f"\n\n## N6. Full breakdown \u2014 {ln_} vs {rn_}\n")
    print(f"| Quantity | {left} | {right} | paired \u0394 ({ln_} \u2212 {rn_}) |")
    print("| --- | ---: | ---: | ---: |")
    for name, key, pr in ROWS:
        l, r = series(left, key), series(right, key)
        d = ci(l - r, idx)
        star = "*" if (d[1] > 0) == (d[2] > 0) else ""
        print(f"| {name} | {fmt(ci(l, idx), pr)} | {fmt(ci(r, idx), pr)} "
              f"| {fmt(d, pr)}{star} |")
    lnum, lden = stats[left]["_ft_num"], stats[left]["_ft_den"]
    rnum, rden = stats[right]["_ft_num"], stats[right]["_ft_den"]
    dd = (lnum[idx].sum(axis=1) / lden[idx].sum(axis=1)
          - rnum[idx].sum(axis=1) / rden[idx].sum(axis=1))
    lo, hi = np.percentile(dd, 2.5), np.percentile(dd, 97.5)
    pt = lnum.sum() / lden.sum() - rnum.sum() / rden.sum()
    star = "*" if (lo > 0) == (hi > 0) else ""
    print(f"| Flight time, success-cond. [s] | {fmt(ci_ratio(lnum, lden, idx), 1)} "
          f"| {fmt(ci_ratio(rnum, rden, idx), 1)} | {pt:.1f} [{lo:.1f}, {hi:.1f}]{star} |")

    flats = {k: data[k].reshape(-1, len(ALL_KEYS)) for k in (left, right)}
    cost0 = {k: sum(col(v, c) for c in COST) == 0.0 for k, v in flats.items()}
    fails = {k: col(v, "waypoint_reached") < 0.5 for k, v in flats.items()}
    print(f"\n| Count (of 10,000 agent-episodes) | {left} | {right} |")
    print("| --- | ---: | ---: |")
    print(f"| Failed to reach goal | {fails[left].sum()} | {fails[right].sum()} |")
    print(f"| \u00a0\u00a0of which accrued zero safety cost "
          f"| {(fails[left] & cost0[left]).sum()} | {(fails[right] & cost0[right]).sum()} |")
    print(f"| Zero safety cost (any outcome) | {cost0[left].sum()} | {cost0[right].sum()} |")
    print("\n`*` marks a 95 % paired interval clear of zero. Negative \u0394 = the left "
          "column is lower.")


if __name__ == "__main__":
    main()
