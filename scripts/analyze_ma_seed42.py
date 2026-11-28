"""``MA_SEED42_ORDER.md`` §5: the official seed-42 multi-agent table and its intervals.

Reads three kinds of per-agent-episode CSV and reports them on one footing:

* the official harness's format (``evaluate_competition.py``) -- no ``agent`` column, and
  ``episode_index`` is a running **record** index, so episode *k* is records 10k..10k+9;
* the dev/zoo format (``eval_sa_in_ma.py``, ``eval_zoo_mappo.py``) -- an ``agent`` column
  and a true per-episode ``episode_index``.

Every interval is a 95 % bootstrap over **episodes**, never over agent-episodes: the ten
rows of an episode share one scenario and one traffic picture, so they are not independent
draws (``TESTING.md``; ``seed-stratified-bootstrap-correction``). Resampling happens at the
episode level and the ten agents are aggregated inside it. The generator is private, so
nothing here touches an env's RNG stream.

Per ``CLAUDE.md``: ``intrusion_time`` is in aircraft-seconds and an A<->B intrusion is
charged to both aircraft; ``time_in_restricted_area`` is wall time inside any obstacle;
``flight_time`` accrues on failed episodes too, so it is reported success-conditioned.

Run:  python -m scripts.analyze_ma_seed42
"""
import csv
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np

SCORED = ["waypoint_reached", "flight_time", "intrusion_events", "intrusion_time",
          "restricted_area_events", "time_in_restricted_area",
          "sector_exit_events", "time_outside_sector"]
ALL_KEYS = SCORED + ["total_reward"]
COST = ["intrusion_time", "time_in_restricted_area", "time_outside_sector"]
N_BOOT = 10000
RNG_SEED = 20261119          # private generator; never an env's np_random

SUMMARY_ROWS = [("Goal completion rate [%]", "waypoint_reached", 100.0),
                ("Flight time [s]", "flight_time", 1.0),
                ("Intrusion events", "intrusion_events", 1.0),
                ("Intrusion time [s]", "intrusion_time", 1.0),
                ("Restricted-area events", "restricted_area_events", 1.0),
                ("Restricted-area time [s]", "time_in_restricted_area", 1.0),
                ("Sector-exit events", "sector_exit_events", 1.0),
                ("Time outside sector [s]", "time_outside_sector", 1.0)]


def load(path):
    """-> (flat array of agent-episodes, per-episode index array). Both CSV formats."""
    rows = list(csv.DictReader(open(path)))
    has_agent = "agent" in rows[0]
    recs = np.array([[float(r[k]) for k in ALL_KEYS] for r in rows])
    if has_agent:
        ep = np.array([int(r["episode_index"]) for r in rows])
    else:
        ep = np.arange(len(rows)) // 10
    if not has_agent:
        # The official CSV carries no agent column, so `episode_index` is a running
        # record index and the ten-records-per-episode grouping is an assumption of
        # this reader rather than something the file states. It is the grouping the
        # pairing rests on, so assert the only thing that can falsify it.
        assert len(rows) % 10 == 0, f"{path}: {len(rows)} records is not a multiple of 10"
    n_ep = ep.max() + 1
    counts = np.bincount(ep, minlength=n_ep)
    assert set(counts.tolist()) == {10}, f"{path}: per-episode row counts {set(counts.tolist())}"
    order = np.argsort(ep, kind="stable")
    return recs[order].reshape(n_ep, 10, len(ALL_KEYS)), n_ep, has_agent


def col(x, key):
    return x[..., ALL_KEYS.index(key)]


def episode_stats(x):
    """Per-episode statistics, each already averaged over the episode's ten aircraft.

    ``cost_per_agent`` is the order's definition: the three safety components summed
    over the ten aircraft and divided by ten. Success-conditioned flight time is left
    as a (numerator, denominator) pair so the bootstrap forms a ratio of sums over the
    resampled episodes rather than averaging per-episode ratios -- an episode with no
    successful aircraft has no ratio of its own.
    """
    s = {}
    for k in COST:
        s[k] = col(x, k).mean(axis=1)
    s["cost_per_agent"] = sum(s[k] for k in COST)
    s["goal_pct"] = 100.0 * col(x, "waypoint_reached").mean(axis=1)
    succ = col(x, "waypoint_reached") > 0.5
    s["_ft_num"] = (col(x, "flight_time") * succ).sum(axis=1)
    s["_ft_den"] = succ.sum(axis=1).astype(float)
    return s


def boot_idx(n_ep, rng):
    return rng.integers(0, n_ep, size=(N_BOOT, n_ep))


def ci(vals, idx):
    """95 % percentile interval of the mean of a per-episode quantity."""
    d = vals[idx].mean(axis=1)
    return float(vals.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def ci_ratio(num, den, idx):
    d = num[idx].sum(axis=1) / den[idx].sum(axis=1)
    return float(num.sum() / den.sum()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def fmt(t, p=2):
    return f"{t[0]:.{p}f} [{t[1]:.{p}f}, {t[2]:.{p}f}]"


def official_table(x, label):
    n = x.shape[0] * x.shape[1]
    print(f"\n#### {label} — mean over {n} agent-episodes (seed 42)\n")
    print("| Metric | Mean | Std |")
    print("| --- | ---: | ---: |")
    flat = x.reshape(-1, len(ALL_KEYS))
    for name, key, scale in SUMMARY_ROWS:
        v = scale * col(flat, key)
        print(f"| {name} | {v.mean():.3f} | {v.std():.3f} |")
    tr = col(flat, "total_reward")
    print(f"\n_total_reward (own reward, not comparable across teams): "
          f"{tr.mean():.3f} ± {tr.std():.3f}_")


def mean_std_table(xs, label):
    """Across-seed mean and std of each metric's agent-episode mean (no pooling)."""
    print(f"\n#### {label} — across-seed mean ± std of the three seed means\n")
    print("| Metric | Mean of seed means | Std over seeds |")
    print("| --- | ---: | ---: |")
    for name, key, scale in SUMMARY_ROWS:
        per = [scale * col(x.reshape(-1, len(ALL_KEYS)), key).mean() for x in xs]
        print(f"| {name} | {np.mean(per):.3f} | {np.std(per, ddof=1):.3f} |")
    per = [col(x.reshape(-1, len(ALL_KEYS)), "total_reward").mean() for x in xs]
    print(f"\n_total_reward: {np.mean(per):.3f} ± {np.std(per, ddof=1):.3f} (over seeds)_")


def main():
    rng = np.random.default_rng(RNG_SEED)
    paths = {
        "A  zero-shot transfer (geo6)": "eval_ma_seed42/geo6_transfer_seed0.csv",
        "B0 MAPPO seed 0": "eval_mappo/mappo_seed0.csv",
        "B1 MAPPO seed 1": "eval_mappo/mappo_seed1.csv",
        "B2 MAPPO seed 2": "eval_mappo/mappo_seed2.csv",
        "C  neutral baseline": "eval_ma_seed42/neutral_base.csv",
    }
    data, stats, fmts = {}, {}, {}
    for label, p in paths.items():
        x, n_ep, has_agent = load(p)
        data[label] = x
        stats[label] = episode_stats(x)
        fmts[label] = "agent-column" if has_agent else "official record-index"
        print(f"loaded {label:30s} {p}  episodes={n_ep} "
              f"agent-eps={x.shape[0]*x.shape[1]} format={fmts[label]} "
              f"(10 agent-episodes per episode index: asserted)")
    n_ep = data["A  zero-shot transfer (geo6)"].shape[0]
    assert all(v.shape[0] == n_ep for v in data.values()), "episode counts differ"
    idx = boot_idx(n_ep, rng)

    print("\n\n## 1. Official-format tables")
    official_table(data["A  zero-shot transfer (geo6)"], "A — zero-shot transfer")
    for s in (0, 1, 2):
        official_table(data[f"B{s} MAPPO seed {s}"], f"B — MAPPO seed {s}")
    mean_std_table([data[f"B{s} MAPPO seed {s}"] for s in (0, 1, 2)], "B — MAPPO, three seeds")
    official_table(data["C  neutral baseline"], "C — neutral baseline")

    print("\n\n## 2. Per-agent totals, 95 % bootstrap over episodes\n")
    print("| Row | cost/agent [s] | intrusion [ac-s] | restricted [s] | outside sector [s] "
          "| goal [%] | flight time, success-cond. [s] |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    per_row = {}
    for label in paths:
        s = stats[label]
        r = {k: ci(s[k], idx) for k in ["cost_per_agent", *COST, "goal_pct"]}
        r["flight_succ"] = ci_ratio(s["_ft_num"], s["_ft_den"], idx)
        per_row[label] = r
        print(f"| {label} | {fmt(r['cost_per_agent'], 3)} | {fmt(r['intrusion_time'], 3)} "
              f"| {fmt(r['time_in_restricted_area'], 3)} | {fmt(r['time_outside_sector'], 3)} "
              f"| {fmt(r['goal_pct'])} | {fmt(r['flight_succ'], 1)} |")
    print("\nMAPPO three-seed summary (across-seed mean ± std of the three seed values, "
          "no pooled bootstrap):\n")
    print("| Quantity | Mean over seeds | Std over seeds |")
    print("| --- | ---: | ---: |")
    for key, name, p in [("cost_per_agent", "cost/agent [s]", 3),
                         ("intrusion_time", "intrusion [ac-s]", 3),
                         ("time_in_restricted_area", "restricted [s]", 3),
                         ("time_outside_sector", "outside sector [s]", 3),
                         ("goal_pct", "goal [%]", 2),
                         ("flight_succ", "flight time, success-cond. [s]", 1)]:
        v = [per_row[f"B{s} MAPPO seed {s}"][key][0] for s in (0, 1, 2)]
        print(f"| {name} | {np.mean(v):.{p}f} | {np.std(v, ddof=1):.{p}f} |")

    print("\n\n## 3. Paired differences on the same 1,000 seed-42 episodes\n")
    print("Aircraft per episode: every row's loader asserted exactly 10 agent-episodes "
          "per episode index, for all five files. At the fixed competition config "
          "(n_agents=10) that count cannot differ between policies, so the order's "
          "aircraft-count check is vacuous here and proves nothing about the scenario "
          "stream; the stream itself is verified separately, and policy-independently, "
          "by the reset-only geometry probe (scripts/probe_ma_stream.py).")
    print("\n| Pair | Δ cost/agent [s] | Δ goal [%] |")
    print("| --- | ---: | ---: |")
    A, C = "A  zero-shot transfer (geo6)", "C  neutral baseline"
    Bs = [f"B{s} MAPPO seed {s}" for s in (0, 1, 2)]
    pairs = [(A, C)] + [(A, b) for b in Bs] + [(b, C) for b in Bs]
    for p, q in pairs:
        row = []
        for key in ("cost_per_agent", "goal_pct"):
            d = stats[p][key] - stats[q][key]
            row.append(fmt(ci(d, idx), 3))
        print(f"| {p.split()[0]} − {q.split()[0]} | {row[0]} | {row[1]} |")

    print("\n\n## 4. Row A: seed 42 vs dev seed 2024 (unpaired difference of means)\n")
    dev, dev_ep, _ = load("eval_transfer/geo6_sa_in_ma_dev2024.csv")
    ds = episode_stats(dev)
    didx = boot_idx(dev_ep, rng)
    print(f"dev-2024 episodes={dev_ep}")
    print("\n| Quantity | seed 42 | dev 2024 | Δ (42 − 2024), unpaired |")
    print("| --- | ---: | ---: | ---: |")
    for key, name, p in [("cost_per_agent", "cost/agent [s]", 3), ("goal_pct", "goal [%]", 2)]:
        a42, a24 = stats[A][key], ds[key]
        d = a42[idx].mean(axis=1) - a24[didx].mean(axis=1)
        print(f"| {name} | {fmt(ci(a42, idx), p)} | {fmt(ci(a24, didx), p)} | "
              f"{a42.mean()-a24.mean():.{p}f} "
              f"[{np.percentile(d,2.5):.{p}f}, {np.percentile(d,97.5):.{p}f}] |")

    print("\n\n## 5. Failures\n")
    print("| Row | failed agent-eps | of 10,000 [%] | failures with zero safety cost |")
    print("| --- | ---: | ---: | ---: |")
    for label in paths:
        flat = data[label].reshape(-1, len(ALL_KEYS))
        fail = col(flat, "waypoint_reached") < 0.5
        zero = fail & (sum(col(flat, k) for k in COST) == 0.0)
        print(f"| {label} | {fail.sum()} | {100.0*fail.mean():.2f} | {zero.sum()} |")

    print("\n\n## 6. Row C against REPORT.md §3.2's earlier neutral figures\n")
    flat = data[C].reshape(-1, len(ALL_KEYS))
    succ = col(flat, "waypoint_reached") > 0.5
    print("| Metric | REPORT.md §3.2 | this run | Δ |")
    print("| --- | ---: | ---: | ---: |")
    for name, key, ref in [("Intrusion time [ac-s]", "intrusion_time", 64.8),
                           ("Restricted-area time [s]", "time_in_restricted_area", 121.7),
                           ("Flight time [s] (all agent-eps)", "flight_time", 848.0)]:
        v = col(flat, key).mean()
        print(f"| {name} | {ref} | {v:.1f} | {v-ref:+.1f} |")
    print(f"\n_flight time conditioned on success: "
          f"{col(flat,'flight_time')[succ].mean():.1f} s. REPORT.md §3.2 reports neutral "
          f"goal completion as 100 %, at which the two flight-time conventions coincide; "
          f"both are given so the comparison is like-for-like whichever it used._")


if __name__ == "__main__":
    main()
