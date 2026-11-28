"""
``MA_MASK_RECIP_ORDER.md`` §5: the pre-registered readings for the traffic-mask arms.

One control CSV and one or more variant CSVs from ``scripts.eval_sa_in_ma``, all on the
same policy and the same dev-seed scenario stream, so episode *k* is the same scenario in
every arm and every comparison is paired on ``episode_index``.

**The resampling unit is the episode, not the agent-row.** A loss of separation between
two aircraft is charged to both, so rows inside an episode are dependent; and the scored
quantity the order compares is a per-agent-set total. Rows are therefore aggregated to
one record per episode first -- costs summed over the ten aircraft, then divided by ten so
the numbers read in the per-agent units ``MA_PORT_RESULTS.md`` §4 uses -- and the
bootstrap resamples those episode records. This is the same unit §4's CI used.

Six blocks, in the order §5 pre-registers them:

1. Per-arm headline, and the paired total-safety-cost diff against control with a
   10,000-sample episode bootstrap CI.
2. Guard rails: goal completion, and success-conditioned flight time with its CI. The
   flight-time exchange rate is reported twice -- unconditioned per arm, and paired over
   the aircraft that reached their goal in *both* arms, which is the only version that
   is a like-for-like price for the safety it bought.
3. False clears, both readings. ``traffic_miss`` is scored against whichever cone the arm
   flew; ``traffic_miss_ctrl`` re-scores the same onsets against the control
   constant-velocity cone. They coincide on the control arm by construction, and the
   second is the one that stays comparable to §4's 75.0 % when the blocked set changes.
4. Mechanism panel: onsets, per-event LOS duration, mutual yield, reversal in conflict,
   blocked / yield / release fractions, and (arm C) the give-way vs stand-on split of
   LOS onsets.
5. Two-class breakdown: the structurally unsolvable aircraft, the failure rate inside
   each class, and the clean-failure rate.
6. The §5.5 decision rule, evaluated mechanically from the numbers above.

No conclusions are drawn here; the decision rule is a pre-registered arithmetic test and
is printed as such.

Run:
    python -m scripts.analyze_recip --control eval_ma_geo6/recip/A_control.csv \\
        --arm B_wedge=eval_ma_geo6/recip/B_wedge.csv \\
        --arm C_row=eval_ma_geo6/recip/C_row.csv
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
EVENTS = ["intrusion_events", "restricted_area_events", "sector_exit_events"]
N_BOOT = 10000


def boot_ci(x, n_boot=N_BOOT, alpha=0.05, seed=0):
    """Percentile bootstrap CI of the mean. Fixed seed: the CI is a reported number."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan"), float("nan")
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def load(path):
    df = pd.read_csv(path)
    df["total_cost"] = df[COST].sum(axis=1)
    return df


def per_episode(df):
    """One record per episode, in per-agent units (agent-set total / n aircraft)."""
    g = df.groupby("episode_index")
    out = g[COST + EVENTS + ["total_cost", "waypoint_reached", "flight_time"]].mean()
    out["n_agents"] = g.size()
    for c in ("traffic_miss", "traffic_miss_ctrl", "row_onset_standon",
              "row_onset_giveway", "row_onset_unclassified", "mutual_yield",
              "reversals", "conflict_decisions", "clean_failure", "unsolvable"):
        if c in df.columns:
            out[c] = g[c].sum()
    for c in ("traffic_blocked_frac", "traffic_blocked_frac_ctrl", "traffic_yield_frac",
              "traffic_release_frac", "latched_frac", "row_standon_frac"):
        if c in df.columns:
            out[c] = g[c].mean()
    return out


def align(frames):
    common = None
    for f in frames:
        common = f.index if common is None else common.intersection(f.index)
    return [f.loc[common] for f in frames], common


def fmt_ci(lo, hi):
    return f"[{lo:+.3f}, {hi:+.3f}]"


def resolves(lo, hi):
    """Does the 95 % interval exclude zero?"""
    return (lo > 0 and hi > 0) or (lo < 0 and hi < 0)


def paired_block(ctrl_ep, arm_ep, label, metrics):
    rows = []
    for m in metrics:
        if m not in ctrl_ep.columns or m not in arm_ep.columns:
            continue
        d = (arm_ep[m] - ctrl_ep[m]).to_numpy(dtype=float)
        lo, hi = boot_ci(d)
        rows.append((m, float(ctrl_ep[m].mean()), float(arm_ep[m].mean()),
                     float(d.mean()), lo, hi,
                     int((d < 0).sum()), int((d > 0).sum()), int((d == 0).sum())))
    hdr = (f"{'metric':<26}{'control':>11}{label:>13}{'paired diff':>13}"
           f"{'95% CI':>24}{'b/w/t':>17}")
    print(hdr)
    print("-" * len(hdr))
    for m, a, b, d, lo, hi, bt, ws, tt in rows:
        mark = " *" if resolves(lo, hi) else "  "
        print(f"{m:<26}{a:>11.3f}{b:>13.3f}{d:>+13.3f}{fmt_ci(lo, hi):>24}"
              f"{f'{bt}/{ws}/{tt}':>15}{mark}")
    return {r[0]: r for r in rows}


def success_conditioned_flight(ctrl_raw, arm_raw):
    """Flight time over aircraft that reached the goal, two ways.

    Unconditioned-per-arm means are not paired -- each arm conditions on its own success
    set, so a difference partly reflects *which* aircraft succeeded. The paired version
    keeps only (episode, callsign) pairs that succeeded in both arms, which is the
    like-for-like price of the safety bought, and averages within episode before the
    bootstrap so the unit stays the episode.
    """
    key = ["episode_index", "agent"]
    c = ctrl_raw.set_index(key)
    a = arm_raw.set_index(key)
    both = c.index.intersection(a.index)
    c, a = c.loc[both], a.loc[both]
    keep = (c["waypoint_reached"] == 1) & (a["waypoint_reached"] == 1)
    c, a = c[keep], a[keep]
    d = (a["flight_time"] - c["flight_time"]).groupby(level="episode_index").mean()
    lo, hi = boot_ci(d.to_numpy())
    return (int(keep.sum()), float(c["flight_time"].mean()), float(a["flight_time"].mean()),
            float(d.mean()), lo, hi)


def mechanism(name, raw, ep):
    onsets = float(raw["intrusion_events"].sum())
    miss = float(raw["traffic_miss"].sum())
    miss_c = float(raw.get("traffic_miss_ctrl", pd.Series(dtype=float)).sum()) \
        if "traffic_miss_ctrl" in raw.columns else float("nan")
    # Mean of the per-aircraft ratios, not the ratio of the pooled sums: that is the
    # estimator MA_PORT_RESULTS.md §4 quotes (0.2858 and 39.08 on the control arm), and
    # the two differ enough here to look like a discrepancy if mixed.
    los_per_ev = float(raw["los_seconds_per_event"].replace(
        [np.inf, -np.inf], np.nan).dropna().mean())
    rev_rate = float(raw["reversal_rate"].replace(
        [np.inf, -np.inf], np.nan).dropna().mean())
    print(f"{name:<12}{onsets:>9.0f}{miss:>9.0f}"
          f"{(100 * miss / onsets if onsets else float('nan')):>10.1f}"
          f"{miss_c:>11.0f}{(100 * miss_c / onsets if onsets else float('nan')):>10.1f}"
          f"{los_per_ev:>11.2f}"
          f"{raw['mutual_yield'].mean():>10.3f}"
          f"{rev_rate:>10.4f}"
          f"{_col(raw, 'traffic_blocked_frac'):>10.4f}"
          f"{_col(raw, 'traffic_blocked_frac_ctrl'):>10.4f}"
          f"{_col(raw, 'traffic_yield_frac'):>9.4f}"
          f"{_col(raw, 'traffic_release_frac'):>10.4f}"
          f"{_col(raw, 'latched_frac'):>9.4f}")


def _col(df, c):
    return float(df[c].mean()) if c in df.columns else float("nan")


def two_class(name, raw):
    uns = raw["unsolvable"].astype(float) > 0 if "unsolvable" in raw.columns \
        else pd.Series(False, index=raw.index)
    failed = raw["waypoint_reached"] == 0
    clean = raw["clean_failure"].astype(float) > 0 if "clean_failure" in raw.columns \
        else pd.Series(False, index=raw.index)
    n_u, n_s = int(uns.sum()), int((~uns).sum())
    print(f"{name:<12}{n_u:>11d}"
          f"{(100 * (failed & uns).sum() / n_u if n_u else float('nan')):>15.1f}"
          f"{(100 * (failed & ~uns).sum() / n_s if n_s else float('nan')):>15.2f}"
          f"{100 * clean.mean():>16.2f}"
          f"{100 * (clean & failed).sum() / max(1, int(failed.sum())):>18.1f}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--control", required=True)
    p.add_argument("--arm", action="append", default=[],
                   help="LABEL=path.csv, repeatable")
    args = p.parse_args()

    ctrl_raw = load(args.control)
    arms = []
    for spec in args.arm:
        label, _, path = spec.partition("=")
        arms.append((label, load(path)))

    frames = [per_episode(ctrl_raw)] + [per_episode(d) for _, d in arms]
    frames, common = align(frames)
    ctrl_ep, arm_eps = frames[0], frames[1:]
    print(f"paired on {len(common)} episodes x {int(ctrl_ep['n_agents'].iloc[0])} "
          f"aircraft; costs are per agent (agent-set total / n)\n")

    # ---------------------------------------------------------------- headline
    hdr = (f"{'arm':<12}{'goal %':>9}{'intrusion':>11}{'restricted':>12}"
           f"{'outside':>10}{'total cost':>12}{'flight (all)':>14}")
    print("== 1. per-arm headline, per agent ==")
    print(hdr)
    print("-" * len(hdr))
    for name, ep in [("A control", ctrl_ep)] + list(zip([a for a, _ in arms], arm_eps)):
        print(f"{name:<12}{100 * ep['waypoint_reached'].mean():>9.2f}"
              f"{ep['intrusion_time'].mean():>11.3f}"
              f"{ep['time_in_restricted_area'].mean():>12.3f}"
              f"{ep['time_outside_sector'].mean():>10.3f}"
              f"{ep['total_cost'].mean():>12.3f}{ep['flight_time'].mean():>14.1f}")
    lo, hi = boot_ci(ctrl_ep["total_cost"].to_numpy())
    print(f"\ncontrol total cost per agent: {ctrl_ep['total_cost'].mean():.3f} "
          f"[{lo:.3f}, {hi:.3f}]  (MA_PORT_RESULTS.md §4: 4.96 [3.99, 6.10])")

    # ------------------------------------------------------- paired + guard rails
    for (name, raw), ep in zip(arms, arm_eps):
        print(f"\n== 2. {name} paired against control (episode bootstrap, "
              f"* = CI excludes 0) ==")
        paired_block(ctrl_ep, ep, name,
                     ["total_cost"] + COST + EVENTS + ["waypoint_reached", "flight_time"])
        n, cf, af, d, lo, hi = success_conditioned_flight(ctrl_raw, raw)
        print(f"\n   guard rails")
        gl, gh = boot_ci((ep["waypoint_reached"] - ctrl_ep["waypoint_reached"]).to_numpy())
        verdict = ("RESOLVED BELOW control" if (gh < 0) else
                   "not resolved below control")
        print(f"     goal completion   {100 * ctrl_ep['waypoint_reached'].mean():.2f} % -> "
              f"{100 * ep['waypoint_reached'].mean():.2f} %, paired diff "
              f"{100 * (ep['waypoint_reached'] - ctrl_ep['waypoint_reached']).mean():+.3f} pp "
              f"CI [{100 * gl:+.3f}, {100 * gh:+.3f}] pp -- {verdict}")
        print(f"     flight time, success-conditioned and paired over the {n} aircraft "
              f"that arrived in both arms:")
        print(f"       control {cf:.1f} s -> {name} {af:.1f} s, paired diff {d:+.2f} s "
              f"CI {fmt_ci(lo, hi)}")

    # ------------------------------------------------------------- false clears
    print("\n== 3./4. false clears and mechanism panel ==")
    hdr = (f"{'arm':<12}{'onsets':>9}{'miss':>9}{'share%':>10}{'missCtrl':>11}"
           f"{'shareC%':>10}{'LOS s/ev':>11}{'mutYield':>10}{'revRate':>10}"
           f"{'blkFrac':>10}{'blkCtrl':>10}{'yldFrac':>9}{'relFrac':>10}{'latched':>9}")
    print(hdr)
    print("-" * len(hdr))
    mechanism("A control", ctrl_raw, ctrl_ep)
    for (name, raw), ep in zip(arms, arm_eps):
        mechanism(name, raw, ep)

    if any("row_onset_standon" in raw.columns for _, raw in arms):
        print("\n   LOS onsets by right-of-way role (arm C's §5.3 reading; the "
              "convention predicts the residual concentrates on give-way failures)")
        print(f"   {'arm':<12}{'stand-on':>10}{'give-way':>10}{'unclassified':>14}"
              f"{'stand-on frac of decisions':>29}")
        for (name, raw), ep in zip(arms, arm_eps):
            if "row_onset_standon" not in raw.columns:
                continue
            print(f"   {name:<12}{raw['row_onset_standon'].sum():>10.0f}"
                  f"{raw['row_onset_giveway'].sum():>10.0f}"
                  f"{raw['row_onset_unclassified'].sum():>14.0f}"
                  f"{_col(raw, 'row_standon_frac'):>29.4f}")

    # ---------------------------------------------------------------- two-class
    print("\n== 5. two-class breakdown (aircraft, not episodes) ==")
    hdr = (f"{'arm':<12}{'unsolvable':>11}{'fail% (uns)':>15}{'fail% (solv)':>15}"
           f"{'clean-fail%':>16}{'clean/failures%':>18}")
    print(hdr)
    print("-" * len(hdr))
    two_class("A control", ctrl_raw)
    for name, raw in arms:
        two_class(name, raw)

    # ------------------------------------------------------------ decision rule
    print("\n== 6. §5.5 decision rule, evaluated ==")
    for (name, raw), ep in zip(arms, arm_eps):
        d = (ep["intrusion_time"] - ctrl_ep["intrusion_time"]).to_numpy()
        lo, hi = boot_ci(d)
        improved = resolves(lo, hi) and d.mean() < 0
        gl, gh = boot_ci((ep["waypoint_reached"] - ctrl_ep["waypoint_reached"]).to_numpy())
        goal_ok = not (gh < 0)
        fl = success_conditioned_flight(ctrl_raw, raw)
        print(f"   {name}: intrusion diff {d.mean():+.3f} {fmt_ci(lo, hi)} -> "
              f"{'resolved improvement' if improved else 'not resolved as an improvement'}; "
              f"goal guard rail {'passes' if goal_ok else 'FAILS'}; "
              f"flight-time exchange {fl[3]:+.2f} s {fmt_ci(fl[4], fl[5])}")
        print(f"     -> {'QUALIFIES' if (improved and goal_ok) else 'does not qualify'} "
              f"as the presumptive mask of the transfer line")


if __name__ == "__main__":
    main()
