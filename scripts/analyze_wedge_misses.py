"""``DIAG_SLATE_ORDER.md`` Part 2 -- the three-way split of the wedge arm's residual misses.

Reads the per-onset records ``scripts/diag_wedge_misses.py`` writes and reports the bins
the order pins, with counts, shares and the interval distributions behind them. No mask
change is designed here; the split is the evidence a future design order would cite.

Bins, and the precedence ruling that makes them a partition:

* **(c) recovery-authority endgame** -- at the certifying decision no heading own
  aircraft could reach in one window (+-17.5 degrees) was clear. Assigned **first**,
  because (a) and (b) partition a turn magnitude while (c) is a different axis: an onset
  can be both a small co-player turn and a step at which ego had no out, and it is the
  second fact that decides whether a wider cone could have helped.
* **(a) arc/sampling residue** -- of the remainder, the co-player's total absolute
  turning over the interval is at most 17.5 degrees.
* **(b) multi-window manoeuvre** -- the remainder above that.

The split is reported against **two** intervals, because they answer different
questions and the narrow one makes (b) empty by construction:

* the **certifying interval** (at most one 10 s window; the interval the reproduced
  199/374 counters are defined against). At 1.747 deg/s no co-player can turn more than
  ~17.5 degrees inside it, so a (b) count here would be a bug, not a finding;
* the **clear-streak interval** -- the whole run of consecutive decisions over which
  that co-player was continuously not blocking the heading ego flew. This is how long
  the constant-velocity prediction was actually being trusted, and it is where a
  multi-window manoeuvre can appear.

One cross-cut is reported beside the pinned bins, because it turned out to be a large
share and belongs to neither turn class: onsets whose co-player was **already inside
the 5.5 NM block distance at the certifying decision**, and was therefore dropped from
the mask by the in-LOS exclusion rather than mispredicted by it. No cone width fixes
those either; what they are is the price of the exclusion rule.

Run:
    python -m scripts.analyze_wedge_misses --events eval_ma_geo6/recip/B_wedge_events.csv
"""
import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import pandas as pd

REACH_DEG = 17.5


def _dist(x, label, width=30):
    x = np.asarray(pd.to_numeric(x, errors="coerce"), dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return f"{label:<{width}} n=0"
    q = np.percentile(x, [10, 25, 50, 75, 90])
    return (f"{label:<{width}} n={x.size:<5d} mean {x.mean():8.2f}  "
            f"p10 {q[0]:7.2f}  p25 {q[1]:7.2f}  median {q[2]:7.2f}  "
            f"p75 {q[3]:7.2f}  p90 {q[4]:7.2f}  max {x.max():8.2f}")


def _bins(d, turn_col):
    """(c) first, then the turn split on the remainder. Returns a Series of labels."""
    lab = pd.Series("(a) arc/sampling residue", index=d.index, dtype=object)
    turn = pd.to_numeric(d[turn_col], errors="coerce")
    lab[turn > REACH_DEG] = "(b) multi-window manoeuvre"
    lab[d["reachable_clear"] == 0] = "(c) recovery-authority endgame"
    return lab


def _table(d, lab, title, interval_col, turn_col):
    n = len(d)
    print(f"\n--- {title}   (n = {n} onset records)")
    hdr = f"{'bin':<34}{'count':>8}{'share':>9}"
    print(hdr)
    print("-" * len(hdr))
    for b in ("(a) arc/sampling residue", "(b) multi-window manoeuvre",
              "(c) recovery-authority endgame"):
        k = int((lab == b).sum())
        print(f"{b:<34}{k:>8d}{(100.0 * k / n if n else float('nan')):>8.1f} %")
    print(f"{'total':<34}{n:>8d}{100.0:>8.1f} %")
    print()
    for b in ("(a) arc/sampling residue", "(b) multi-window manoeuvre",
              "(c) recovery-authority endgame"):
        sub = d[lab == b]
        print("  " + _dist(sub[interval_col], f"{b} -- interval, s", 36))
        print("  " + _dist(sub[turn_col], f"{b} -- co-player turn, deg", 36))
        print("  " + _dist(sub["cert_range_nm"],
                           f"{b} -- range at certification, NM", 36))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--events", default=os.path.join(
        REPO_ROOT, "eval_ma_geo6", "recip", "B_wedge_events.csv"))
    a = p.parse_args()

    d = pd.read_csv(a.events)
    print(f"DIAG_SLATE_ORDER.md Part 2 -- residual-miss decomposition")
    print(f"source: {a.events}   {len(d)} onset records over "
          f"{d['episode_index'].nunique()} episodes")

    # Window-level vs onset-level counting. The env books one `traffic_miss` per
    # decision window that contained at least one onset behind a clear declaration; the
    # onset counter books one per (ego, co-player) pair. Both are reported so the 199
    # and 374 of record are traceable to these rows rather than merely consistent
    # with them.
    miss = d[d["counted_as_miss"] == 1]
    windows = miss.groupby(["episode_index", "ego", "cert_t"]).ngroups
    print(f"onsets total {len(d)};  onsets behind a clear declaration {len(miss)}  "
          f"({100.0 * len(miss) / max(1, len(d)):.1f} %);  "
          f"distinct certifying decisions among them {windows}  "
          f"(the metric layer's `traffic_miss` unit)")
    print(f"share of onsets that are misses, window-counted: "
          f"{100.0 * windows / max(1, len(d)):.1f} %  (of record 53.2 %)")

    # Reported BEFORE the pinned bins, deliberately. The bins classify by co-player turn
    # magnitude; on an onset whose co-player was already inside the block distance at the
    # certifying decision, the mask made no prediction about that co-player at all -- the
    # in-LOS exclusion had dropped it -- so turn magnitude is not the mechanism and a bin
    # label would imply it was.
    print("\n=== cross-cut, read first: the in-LOS exclusion")
    in_los = miss["cert_in_los"] == 1
    print(f"  co-player already inside the 5.5 NM block distance at the certifying "
          f"decision, so\n  dropped from the mask by the in-LOS exclusion rather than "
          f"mispredicted by it:\n  {int(in_los.sum())} of {len(miss)} onsets behind a "
          f"clear declaration ({100.0 * in_los.mean():.1f} %)")
    print("  " + _dist(miss.loc[in_los, "cert_range_nm"],
                       "  their range at certification, NM", 36))
    print("  " + _dist(miss.loc[~in_los, "cert_range_nm"],
                       "  the rest's range at certification, NM", 36))

    print("\n=== the pinned three-way split, over the onsets behind a clear declaration")
    _table(miss, _bins(miss, "cert_turn_deg"),
           "ALL misses -- certifying interval (<= one 10 s decision window)",
           "cert_interval_s", "cert_turn_deg")
    _table(miss, _bins(miss, "streak_turn_deg"),
           "ALL misses -- clear-streak interval (the run the prediction was trusted over)",
           "streak_interval_s", "streak_turn_deg")

    # The discriminating control. If the exclusion band were simply where all onsets
    # come from -- a consequence of closure speed and a 10 s decision cadence rather
    # than of the exclusion rule -- the onsets the mask *did* block would sit in the
    # same band. They do not, and the separation is what makes the cross-cut a
    # mechanism rather than a coincidence.
    print("\n=== the discriminating control: range at certification, misses vs the rest")
    hdr = f"  {'population':<18}{'n':>6}{'in-LOS at cert':>17}{'range min':>11}{'median':>9}{'max':>8}{'reachable clear':>18}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for lbl, sub in (("behind a clear decl.", miss), ("blocked by the mask", d[d["counted_as_miss"] == 0])):
        if not len(sub):
            continue
        r = pd.to_numeric(sub["cert_range_nm"], errors="coerce")
        n_los = int((sub["cert_in_los"] == 1).sum())
        los = "{} ({:.1f} %)".format(n_los, 100 * sub["cert_in_los"].mean())
        print(f"  {lbl:<18}{len(sub):>6}{los:>17}"
              f"{r.min():>11.3f}{r.median():>9.3f}{r.max():>8.3f}"
              f"{100 * sub['reachable_clear'].mean():>17.1f} %")

    pred = miss[~in_los]
    print("\n=== the same split on the subset the mask actually made a prediction about")
    if not len(pred):
        print("  n = 0 -- every onset behind a clear declaration had its co-player inside")
        print("  the block distance at the certifying decision, so there is no subset on")
        print("  which the mask forecast that co-player and was wrong. The turn-magnitude")
        print("  bins above therefore describe events whose mechanism is not a turn.")
    if len(pred):
        _table(pred, _bins(pred, "cert_turn_deg"),
               "predicted-clear subset -- certifying interval",
               "cert_interval_s", "cert_turn_deg")
        _table(pred, _bins(pred, "streak_turn_deg"),
               "predicted-clear subset -- clear-streak interval",
               "streak_interval_s", "streak_turn_deg")

    print("\n=== the cross-cut against the bins")
    lab = _bins(miss, "streak_turn_deg")
    print(f"  {'bin (streak interval)':<34}{'in-LOS excl.':>14}{'predicted clear':>18}")
    for b in ("(a) arc/sampling residue", "(b) multi-window manoeuvre",
              "(c) recovery-authority endgame"):
        sub = miss[lab == b]
        print(f"  {b:<34}{int((sub['cert_in_los'] == 1).sum()):>14d}"
              f"{int((sub['cert_in_los'] == 0).sum()):>18d}")

    print("\n=== supporting distributions, all misses")
    print("  " + _dist(miss["cert_interval_s"], "certifying interval, s", 36))
    print("  " + _dist(miss["streak_interval_s"], "clear-streak interval, s", 36))
    print("  " + _dist(miss["streak_decisions"], "clear-streak length, decisions", 36))
    print("  " + _dist(miss["cert_turn_deg"], "co-player turn over cert interval", 36))
    print("  " + _dist(miss["streak_turn_deg"], "co-player turn over streak", 36))
    print("  " + _dist(miss["ego_turn_streak_deg"], "own turn over streak", 36))
    print("  " + _dist(miss["reachable_clear_deg"],
                       "reachable clear width at cert, deg", 36))
    print("  " + _dist(miss["cert_sep_arm_nm"], "wedge-cone predicted sep, NM", 36))
    print("  " + _dist(miss["cert_sep_ctrl_nm"], "control-cone predicted sep, NM", 36))

    print("\n=== the same split over the onsets NOT behind a clear declaration "
          "(the mask saw them coming)")
    seen = d[d["counted_as_miss"] == 0]
    if len(seen):
        _table(seen, _bins(seen, "streak_turn_deg"),
               "clear-streak interval", "streak_interval_s", "streak_turn_deg")


if __name__ == "__main__":
    main()
