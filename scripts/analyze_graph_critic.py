"""
``MA_GRAPH_CRITIC_ORDER.md`` §5: the six pre-registered readings of the graph-critic arm.

Everything is scenario-paired on the shared dev-2024 stream, every quantity is **per
agent** (agent-set total / 10), and every bootstrap resamples **episodes**, never agent
rows -- ten aircraft share a scenario and interact, so resampling rows would give
intervals about sqrt(10) too narrow. The episode-collapse, bootstrap and class helpers are
imported from ``scripts.diag_ma_alignment`` and ``scripts.analyze_frozen_mix`` rather than
reimplemented, so this arm's numbers come from the code that produced the numbers it is
compared against.

The readings, in §5's order:

1. **Primary** -- paired cost/agent against E2 at the identical checkpoint index (225k),
   and candidate-vs-candidate against E2's own best (its 25k, 6.45).
2. **Against zero-shot transfer** (4.96; 3-seed frontier 4.997 +/- 0.301). Recorded either
   way; `PLAN.md` §2.5 forbids a frontier claim from one seed.
3. **Trajectory shape** -- all nine checkpoints against E2's four-point curve
   (6.45 -> 10.02 -> 9.35 -> 8.12). Reported as a curve, not a number.
4. **Mechanism** -- the cross-agent action sensitivity over training and at the candidate.
   The threshold for "material" is deliberately NOT pre-committed: the number is printed
   neutrally and the ruling is the user's (Reporting standard).
5. **Exposure read-across** -- against E2's 0.0806 onsets / 5.213 ac-s per agent-episode
   and the SA curriculum's 0.3626 / 23.976.
6. **Standing checks** -- goal on the solvable class against the 99.67 % ceiling,
   unsolvable-class clean-failure rate, zero-cost fraction, `ent_coef` trajectory, and the
   shaped-reward preference table extended by this arm (does 22/22 become 23/23, or break).

No conclusion is drawn here. Per `TESTING.md`'s Reporting standard the tables are neutral
data; the ruling is recorded separately after discussion with the user.

Run:  python -m scripts.analyze_graph_critic
      python -m scripts.analyze_graph_critic --candidate 75000
"""
import argparse
import csv
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np

from scripts.diag_ma_alignment import boot_ci, episode_table, fmt_ci, resolves
from scripts.analyze_frozen_mix import _extra, E2, UTD1, ZERO_SHOT


def share_class_map(tables):
    """Cross-check the scenario class map, then lend it to the CSVs that lack it.

    A corrected copy of ``analyze_frozen_mix.share_class_map``, which compares the class
    arrays **positionally** with ``np.array_equal``. That is sound there -- every arm in
    that analysis is 1,000 episodes -- but wrong here: this order screens on the first 300
    episodes and confirms on 1,000, so a 300-row screen compared against a 1,000-row
    reference fails on length alone and reports a class-map disagreement that does not
    exist. (Checked: on the 300 shared episodes the two agree exactly, 0 mismatches on
    both `unsolvable` and `geo_disconnected`.) Lending is likewise done **by episode
    index**, never by position, because a positional copy would silently mis-assign the
    class on any table whose episode set is a subset.
    """
    have = [n for n, t in tables.items() if t["has_class"]]
    if not have:
        return []
    # The reference is the widest table that carries the class, so every other episode set
    # is a subset of it.
    ref_name = max(have, key=lambda n: len(tables[n]["episode_index"]))
    ref = tables[ref_name]
    ref_idx = {int(e): i for i, e in enumerate(ref["episode_index"])}
    for n in have:
        t = tables[n]
        shared = [e for e in (int(x) for x in t["episode_index"]) if e in ref_idx]
        assert shared, f"{n} shares no episodes with {ref_name}"
        ti = {int(e): i for i, e in enumerate(t["episode_index"])}
        for k in ("unsolvable", "geo_disconnected"):
            a = np.array([t[k][ti[e]] for e in shared])
            b = np.array([ref[k][ref_idx[e]] for e in shared])
            assert np.array_equal(a, b), (
                f"{n} disagrees with {ref_name} on {k} over {len(shared)} shared "
                f"episodes -- the class map is not a scenario property here and must "
                f"not be transferred")
    lent = []
    for n, t in tables.items():
        if t["has_class"]:
            continue
        idx = [ref_idx[int(e)] for e in t["episode_index"] if int(e) in ref_idx]
        assert len(idx) == len(t["episode_index"]), \
            f"{n} has episodes absent from {ref_name}; cannot lend the class map"
        for k in ("unsolvable", "geo_disconnected"):
            t[k] = ref[k][idx]
        t["has_class"] = True
        t["borrowed_class"] = True
        lent.append(n)
    return lent

N_AGENTS = 10
#: MA_PORT_RESULTS.md §5.3. §5.6's guard rail.
GOAL_GUARD = 97.79
#: DIAG_SLATE_ORDER.md §4.3, per agent-episode.
E2_EXPOSURE = (0.0806, 5.213)
SA_EXPOSURE = (0.3626, 23.976)
#: MA_UTD_ORDER.md §7.2 / §5.1, cost per agent at the four evaluated indices.
E2_CURVE = {25: 6.45, 50: 10.02, 100: 9.35, 225: 8.12}
CURVE_DIR = os.path.join(REPO_ROOT, "eval_ma_geo6", "curve")
GRID = [25_000, 50_000, 75_000, 100_000, 125_000, 150_000, 175_000, 200_000, 225_000]
TRAIN_LOG = os.path.join(REPO_ROOT, "logs",
                         "ma_gcsac_arcmask_pohull_geo6_central_seed0")


def load(paths):
    out = {}
    for label, p in paths.items():
        full = p if os.path.isabs(p) else os.path.join(REPO_ROOT, p)
        if not os.path.exists(full):
            print(f"  [skip] {label}: {os.path.relpath(full, REPO_ROOT)} not found")
            continue
        t = episode_table(full, n_agents=N_AGENTS)
        t.update(_extra(full))
        out[label] = t
    return out


def paired(a, b, key="cost"):
    """Paired difference a - b over the shared episode set, with an episode bootstrap."""
    ai = {int(e): k for k, e in enumerate(a["episode_index"])}
    bi = {int(e): k for k, e in enumerate(b["episode_index"])}
    shared = sorted(set(ai) & set(bi))
    assert shared, "no shared episodes -- the two arms were not run on one stream"
    d = np.array([a[key][ai[e]] - b[key][bi[e]] for e in shared])
    m, lo, hi = boot_ci(d)
    return m, lo, hi, len(shared)


def descriptive(name, t):
    cost, goal = t["cost"], 100.0 * t["goals"] / N_AGENTS
    m, lo, hi = boot_ci(cost)
    solv = t["unsolvable"] == 0.0 if t["has_class"] else np.ones(len(cost), bool)
    ms, los, his = boot_ci(cost[solv])
    return dict(name=name, n=len(cost), goal=float(goal.mean()), cost=m, lo=lo, hi=hi,
                zero=float(np.mean(cost == 0.0)), reward=float(t["reward"].mean()),
                cost_solv=ms, lo_s=los, hi_s=his, n_solv=int(solv.sum()),
                goal_solv=float(goal[solv].mean()),
                intr=float(t["intrusion_time"].mean()),
                rest=float(t["time_in_restricted_area"].mean()),
                outs=float(t["time_outside_sector"].mean()))


def training_curves():
    """`ent_coef`, critic loss and the cross-agent sensitivity over training."""
    prog = os.path.join(TRAIN_LOG, "progress.csv")
    if not os.path.exists(prog):
        return None
    rows = list(csv.DictReader(open(prog)))
    def col(name):
        out = []
        for r in rows:
            v = r.get(name, "")
            try:
                x, y = float(r["time/total_timesteps"]), float(v)
            except (TypeError, ValueError):
                continue
            # A blank cell parses as nan, and SB3 writes blanks for every key a given
            # dump did not record -- `cross_action_sensitivity` only lands every
            # `sens_log_every` updates. Dropping them here keeps the trailing window a
            # window over real values rather than nan.
            if np.isfinite(y):
                out.append((x, y))
        return np.array(out) if out else np.zeros((0, 2))
    return {k: col(k) for k in ("train/ent_coef", "train/critic_loss",
                                "critic/cross_action_sensitivity",
                                "critic/td_abs_mean", "critic/td_abs_p90",
                                "time/update_seconds_total", "time/time_elapsed")}


def windowed(x, frac=0.2):
    """Mean +/- sd over the trailing window. Never an endpoint value: the standing rule
    (`feedback-training-curve-claims`) is that no training-metric trend is claimed from a
    terminal number without the within-series noise beside it."""
    if len(x) == 0:
        return float("nan"), float("nan")
    k = max(1, int(len(x) * frac))
    w = x[-k:, 1]
    return float(w.mean()), float(w.std())


def exposure():
    """§4.2 / reading 5, computed exactly as `scripts/diag_exposure.py::load_ma` does."""
    path = os.path.join(TRAIN_LOG, "ma_metrics.csv")
    if not os.path.exists(path):
        return None
    import pandas as pd
    d = pd.read_csv(path)
    for c in ("intrusion_events_mean", "intrusion_time_mean", "flight_time_mean"):
        if c not in d.columns:
            return None
    k = max(1, int(len(d) * 0.2))
    tail = d.tail(k)
    return (float(tail["intrusion_events_mean"].mean()),
            float(tail["intrusion_time_mean"].mean()),
            float(tail["flight_time_mean"].mean()), len(d), k)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--candidate", type=int, default=0,
                   help="env-step index confirmed on 1,000 episodes; 0 = pick by the "
                        "screen (lowest pooled cost/agent clearing the goal guard rail)")
    p.add_argument("--grid", default=",".join(str(g) for g in GRID))
    p.add_argument("--print-candidate", action="store_true",
                   help="print only the screen-selected candidate's env-step index and "
                        "exit. Machine-readable, so the pipeline never has to grep a "
                        "human table for the number the confirm stage depends on.")
    args = p.parse_args()
    grid = [int(x) for x in args.grid.split(",") if x.strip()]

    if args.print_candidate:
        best, arg = float("inf"), 0
        for n in grid:
            f = os.path.join(CURVE_DIR, f"gcsac_{n}_300.csv")
            if not os.path.exists(f):
                continue
            t = episode_table(f, n_agents=N_AGENTS)
            t.update(_extra(f))
            d = descriptive("", t)
            if d["goal"] >= GOAL_GUARD and d["cost"] < best:
                best, arg = d["cost"], n
        print(arg)
        return

    print("=" * 108)
    print("MA_GRAPH_CRITIC_ORDER.md §5 -- pre-registered readings, graph centralised critic")
    print("=" * 108)
    print("Dev seed 2024, deterministic actor, ten agents per episode. Every quantity is "
          "per agent")
    print("(agent-set total / 10). Bootstrap intervals resample EPISODES, never agent "
          "rows. '*' marks a")
    print("95 % interval clear of zero. No conclusion is drawn here (TESTING.md "
          "Reporting standard).\n")

    tables = load({"zero-shot": ZERO_SHOT})
    tables.update(load({f"E2 {k//1000}k": v for k, v in E2.items()}))
    tables.update(load({f"UTD1 {k//1000}k": v for k, v in UTD1.items()}))
    screen = load({f"screen {n//1000}k": os.path.join(CURVE_DIR, f"gcsac_{n}_300.csv")
                   for n in grid})
    full = load({f"gcsac {n//1000}k": os.path.join(CURVE_DIR, f"gcsac_{n}.csv")
                 for n in grid})
    tables.update(screen); tables.update(full)
    lent = share_class_map(tables)
    if lent:
        print(f"  scenario class map cross-checked and lent to: {', '.join(lent)}")
        print("  (computed at reset from scenario geometry, so policy-independent; "
              "`clean_failure` is an outcome and is never transferred)\n")

    # ------------------------------------------------- checkpoint selection (§5)
    print("-" * 108)
    print("A. Checkpoint screen -- first 300 dev-2024 episodes, pooled cost per agent")
    print("-" * 108)
    print(f"  {'ckpt':<10}{'n eps':>7}{'goal %':>9}{'cost/agent':>26}{'0-cost':>9}")
    cand, raw_argmin = None, None
    best_ok = best_raw = float("inf")
    for n in grid:
        key = f"screen {n//1000}k"
        if key not in tables:
            continue
        d = descriptive(key, tables[key])
        ok = d["goal"] >= GOAL_GUARD
        print(f"  {n//1000:>4}k     {d['n']:>7}{d['goal']:>9.2f}"
              f"{fmt_ci(d['cost'], d['lo'], d['hi']):>26}{100*d['zero']:>8.1f}%"
              f"{'' if ok else '   < goal guard rail'}")
        if d["cost"] < best_raw:
            best_raw, raw_argmin = d["cost"], n
        if ok and d["cost"] < best_ok:
            best_ok, cand = d["cost"], n
    if args.candidate:
        cand = args.candidate
        print(f"\n  candidate pinned on the command line: {cand//1000}k")
    elif cand is not None:
        print(f"\n  candidate by the standing rule (lowest pooled cost among checkpoints "
              f"clearing the {GOAL_GUARD} % guard rail): {cand//1000}k")
        if raw_argmin != cand:
            print(f"  DISCLOSED: the raw cost-argmin is {raw_argmin//1000}k "
                  f"({best_raw:.2f}); the guard rail changed the answer")
    print("  225k is confirmed on all 1,000 regardless -- it is the matched-index "
          "pairing with E2 (§5).")

    # ---------------------------------------------------------- descriptive table
    print("\n" + "-" * 108)
    print("B. Confirmed evaluations, all 1,000 dev-2024 episodes")
    print("-" * 108)
    print("  `solvable` is the env's own class flag (a goal inside a forbidden hull OR a "
          "disconnected start),")
    print("  which excludes 67 of the 1,000 episodes -- NOT MA_PORT_RESULTS.md §5.3's "
          "36-episode definition.\n")
    hdr = (f"  {'arm':<16}{'goal %':>8}{'cost/agent':>26}{'intr':>7}{'rest':>7}"
           f"{'outs':>7}{'0-cost':>8}{'solvable cost/agent':>28}")
    print(hdr)
    order = [f"gcsac {n//1000}k" for n in grid if f"gcsac {n//1000}k" in full]
    rows = {}
    for name in order + ["zero-shot", "E2 25k", "E2 225k", "UTD1 225k"]:
        if name not in tables:
            continue
        d = rows[name] = descriptive(name, tables[name])
        print(f"  {name:<16}{d['goal']:>8.2f}{fmt_ci(d['cost'], d['lo'], d['hi']):>26}"
              f"{d['intr']:>7.2f}{d['rest']:>7.2f}{d['outs']:>7.2f}"
              f"{100*d['zero']:>7.1f}%"
              f"{fmt_ci(d['cost_solv'], d['lo_s'], d['hi_s']):>28}")

    # ------------------------------------------------------------- reading 1 & 2
    def pair_block(title, arm_key, refs):
        print("\n" + "-" * 108)
        print(title)
        print("-" * 108)
        if arm_key not in tables:
            print(f"  [{arm_key} not available]")
            return
        print(f"  {'against':<22}{'d cost/agent':>16}{'95 % CI':>24}"
              f"{'d goal pp':>12}{'95 % CI':>24}")
        for label, ref in refs:
            if ref not in tables:
                print(f"  {label:<22}[{ref} not available]")
                continue
            m, lo, hi, n = paired(tables[arm_key], tables[ref], "cost")
            gm, glo, ghi, _ = paired(tables[arm_key], tables[ref], "goals")
            star = " *" if resolves(lo, hi) else ""
            gstar = " *" if resolves(glo, ghi) else ""
            print(f"  {label:<22}{m:>+16.3f}{fmt_ci(m, lo, hi):>24}{star:<2}"
                  f"{10.0*gm:>+10.2f}{fmt_ci(10*gm, 10*glo, 10*ghi):>24}{gstar}")
            print(f"  {'':<22}(paired over {n} shared episodes; negative favours this arm)")

    matched = "gcsac 225k"
    pair_block("C. Reading 1 -- primary: paired against E2, matched index and "
               "candidate-vs-candidate", matched,
               [("E2 225k (matched)", "E2 225k"), ("E2 25k (its best)", "E2 25k"),
                ("UTD1 225k", "UTD1 225k")])
    if cand and f"gcsac {cand//1000}k" in tables and f"gcsac {cand//1000}k" != matched:
        pair_block(f"C2. Reading 1 -- the arm's candidate ({cand//1000}k) against the same "
                   f"references", f"gcsac {cand//1000}k",
                   [("E2 225k", "E2 225k"), ("E2 25k (its best)", "E2 25k")])
    for key in ([matched] + ([f"gcsac {cand//1000}k"] if cand else [])):
        if key in tables:
            pair_block(f"D. Reading 2 -- {key} against the zero-shot transfer arm", key,
                       [("zero-shot transfer", "zero-shot")])
            print("  The 3-seed transfer frontier is 4.997 +/- 0.301; PLAN.md §2.5 "
                  "forbids a frontier claim")
            print("  from one seed, so this is recorded, not concluded.")
            break

    # ---------------------------------------------------------------- reading 3
    print("\n" + "-" * 108)
    print("E. Reading 3 -- trajectory shape against E2's early-best-then-degrade curve")
    print("-" * 108)
    print("  E2 and UTD 1.0 were evaluated at four indices, not nine, so the five "
          "intermediate points below")
    print("  are DESCRIPTIVE ONLY -- they have no E2 counterpart to pair against. The "
          "paired comparisons are")
    print("  block C's (matched 225k, and candidate-vs-candidate). See Deviation 12.\n")
    print(f"  {'ckpt':<10}{'this arm (300 ep screen)':>28}{'this arm (1,000)':>22}"
           f"{'E2 (1,000)':>14}")
    def cell(key):
        if key not in tables:
            return "-"
        return "%.2f" % descriptive(key, tables[key])["cost"]

    for n in grid:
        e = E2_CURVE.get(n // 1000)
        print("  %4dk     %28s%22s%14s" % (
            n // 1000, cell(f"screen {n//1000}k"), cell(f"gcsac {n//1000}k"),
            ("%.2f" % e) if e else "-"))
    print("  E2's signature was early-best-then-degrade (6.45 -> 10.02 -> 9.35 -> 8.12). "
          "Reported as a curve.")

    # ---------------------------------------------------------------- reading 4
    print("\n" + "-" * 108)
    print("F. Reading 4 -- mechanism: did the critic use the joint action?")
    print("-" * 108)
    tc = training_curves()
    if tc is None:
        print("  [training log not available]")
    else:
        s = tc["critic/cross_action_sensitivity"]
        m, sd = windowed(s)
        print(f"  cross-agent action sensitivity  ||dQ_i/da_j|| / ||dQ_i/da_i||, "
              f"j != i, live agents")
        print(f"    {len(s)} logged values over training; trailing-20 % window "
              f"mean {m:.4f} +/- {sd:.4f} (sd)")
        if len(s):
            q = np.percentile(s[:, 1], [0, 25, 50, 75, 100])
            print(f"    over the whole run: min {q[0]:.4f}  p25 {q[1]:.4f}  "
                  f"median {q[2]:.4f}  p75 {q[3]:.4f}  max {q[4]:.4f}")
        print("    A critic that never learned that another agent's action moves its "
              "value reads ~0 here")
        print("    whatever the scored outcome. The threshold for 'material' is NOT "
              "pre-committed (§5): the")
        print("    number is reported neutrally and the ruling is the user's.")
        for k, lbl in (("train/critic_loss", "critic loss (live agent-steps)"),
                       ("critic/td_abs_mean", "|Q - y| mean"),
                       ("critic/td_abs_p90", "|Q - y| p90"),
                       ("train/ent_coef", "ent_coef")):
            m, sd = windowed(tc[k])
            print(f"    {lbl:<32} trailing-20 % window {m:>12.4f} +/- {sd:.4f}")
        el, ul = tc["time/time_elapsed"], tc["time/update_seconds_total"]
        if len(el) and len(ul):
            print(f"    wall clock {el[-1,1]/3600:.2f} h, of which update "
                  f"{ul[-1,1]/3600:.2f} h ({100*ul[-1,1]/max(el[-1,1],1):.1f} %)")

    # ---------------------------------------------------------------- reading 5
    print("\n" + "-" * 108)
    print("G. Reading 5 -- learner conflict exposure (expected unchanged; traffic is "
          "untouched)")
    print("-" * 108)
    ex = exposure()
    if ex is None:
        print("  [ma_metrics.csv not available]")
    else:
        on, sec, flight, n, k = ex
        print(f"  {'arm':<28}{'LOS onsets/agent-ep':>22}{'intrusion ac-s/agent-ep':>26}")
        print(f"  {'this arm (last 20 %)':<28}{on:>22.4f}{sec:>26.3f}")
        print(f"  {'E2 (DIAG_SLATE §4.3)':<28}{E2_EXPOSURE[0]:>22.4f}"
              f"{E2_EXPOSURE[1]:>26.3f}")
        print(f"  {'SA curriculum':<28}{SA_EXPOSURE[0]:>22.4f}{SA_EXPOSURE[1]:>26.3f}")
        print(f"  ({k} of {n} training episodes; mean flown {flight:.0f} s/agent). "
              f"No routing hangs on this (§5.5).")

    # ---------------------------------------------------------------- reading 6
    print("\n" + "-" * 108)
    print("H. Reading 6 -- standing checks")
    print("-" * 108)
    print(f"  {'arm':<16}{'goal % (solvable)':>20}{'ceiling 99.67':>15}"
           f"{'clean-fail rate':>18}{'0-cost eps':>13}")
    for name in order + ["E2 225k", "zero-shot"]:
        if name not in tables:
            continue
        t, d = tables[name], rows.get(name) or descriptive(name, tables[name])
        cf = t.get("clean_failure"), t.get("failures")
        rate = (float(np.sum(cf[0]) / max(np.sum(cf[1]), 1))
                if cf[0] is not None and cf[1] is not None else float("nan"))
        print(f"  {name:<16}{d['goal_solv']:>20.2f}"
              f"{(d['goal_solv'] - 99.67):>+15.2f}{rate:>18.3f}{100*d['zero']:>12.1f}%")

    print("\n  Shaped-reward preference (§5.6): does the reward still prefer the "
          "transferred policy?")
    print(f"  {'checkpoint':<16}{'d reward/agent vs zero-shot':>32}{'95 % CI':>24}")
    if "zero-shot" in tables:
        n_pref = n_tot = 0
        for name in order:
            m, lo, hi, _ = paired(tables[name], tables["zero-shot"], "reward")
            star = " *" if resolves(lo, hi) else ""
            n_tot += 1
            n_pref += int(hi < 0)          # zero-shot preferred = this arm's reward lower
            print(f"  {name:<16}{m:>+32.3f}{fmt_ci(m, lo, hi):>24}{star}")
        print(f"  intervals in which the reward still prefers zero-shot: "
              f"{n_pref}/{n_tot}. The standing count before")
        print("  this arm was 22/22 (MA_ALIGNMENT_ORDER.md §8.2, MA_FROZEN_MIX_ORDER.md "
              "§7.1); it either grows or breaks.")

    print("\n" + "=" * 108)
    print("No conclusion is recorded here. TESTING.md's Reporting standard puts the "
          "ruling in the")
    print("order's Conclusion section, after discussion with the user.")


if __name__ == "__main__":
    main()
