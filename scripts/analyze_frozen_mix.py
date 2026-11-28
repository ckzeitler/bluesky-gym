"""
``MA_FROZEN_MIX_ORDER.md`` §4: the pre-registered readings of the frozen-mixture arm.

Everything is scenario-paired on the shared dev-2024 stream, every quantity is **per
agent** (agent-set total / 10), and every bootstrap resamples **episodes**, never agent
rows -- ten aircraft share a scenario and interact, so resampling rows would give
intervals about sqrt(10) too narrow. The episode-collapse, bootstrap and formatting
helpers are imported from ``scripts.diag_ma_alignment`` rather than reimplemented, so
this arm's numbers are produced by the code that produced the numbers it is compared
against.

The four readings, in the order §4 states them:

1. **Primary** -- the best checkpoint's paired scored cost against the zero-shot arm
   (4.96 [3.99, 6.10] unpaired), with E2's best checkpoint (25k) as the secondary anchor.
2. **The §6.6 preference test** -- paired delta shaped reward against zero-shot, for every
   checkpoint. Is this the first native policy the shaped reward prefers to zero-shot?
   That is the direct test of the stationarity mechanism and is independent of cost.
3. **Trajectory shape** -- the within-run checkpoint curve and its paired adjacent
   deltas. E2 regressed after its 25k checkpoint; an arm that stops walking away from its
   own early best carries the mechanism's signature even if the endpoint ties.
4. **Guard rails** -- goal completion against the zero-shot arm's 97.79 %, and the
   two-class split (structurally unsolvable episodes reported on their own terms, with
   the clean-failure rate, rather than dropped).

Best-checkpoint selection is the standing pre-registered rule (`MA_UTD_ORDER.md` §7.3a):
lowest paired total safety cost among checkpoints whose goal completion is not resolved
below the guard rail. Disclosed selection on the dev seed; the raw cost-argmin is printed
alongside whenever the guard rail changes the answer.

Run:  python -m scripts.analyze_frozen_mix --prefix fmix
"""
import argparse
import csv
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np

from scripts.diag_ma_alignment import (COST_COLS, boot_ci, episode_table, fmt_ci,
                                       resolves)

ZERO_SHOT = os.path.join(REPO_ROOT, "eval_transfer", "geo6_sa_in_ma_dev2024.csv")
E2 = {25_000: "eval_ma_geo6/curve/e2_25000.csv",
      50_000: "eval_ma_geo6/curve/e2_50000.csv",
      100_000: "eval_ma_geo6/curve/e2_100000.csv",
      225_000: "eval_ma_geo6/dev2024_e2_ckpt225k.csv"}
UTD1 = {25_000: "eval_ma_geo6/curve/utd1_25000.csv",
        50_000: "eval_ma_geo6/curve/utd1_50000.csv",
        100_000: "eval_ma_geo6/curve/utd1_100000.csv",
        225_000: "eval_ma_geo6/dev2024_utd1_ckpt225k.csv"}
#: The zero-shot arm's goal completion, MA_PORT_RESULTS.md §5.3. §4.4's guard rail.
GOAL_GUARD = 97.79
N_AGENTS = 10


def _extra(path):
    """Per-episode two-class channels the eval harness writes alongside the metrics.

    ``unsolvable`` and ``geo_disconnected`` are computed at ``reset`` from the scenario's
    own geometry -- a goal inside a hull the mask forbids, a start not in a flyable
    component containing its goal -- so they are properties of the *scenario*, identical
    for every policy flown on it. Verified here rather than assumed: the class map is
    cross-checked between every arm that carries the columns and only then transferred to
    the older CSVs that predate them (the zero-shot transfer evaluation is one).
    ``clean_failure`` is an *outcome* and is never transferred.
    """
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    have = set(rows[0])
    eps = {}
    for r in rows:
        e = eps.setdefault(int(r["episode_index"]),
                           {"unsolvable": 0.0, "clean_failure": 0.0, "failures": 0.0,
                            "geo_disconnected": 0.0})
        for k in ("unsolvable", "clean_failure", "geo_disconnected"):
            if k in have:
                e[k] += float(r[k] or 0.0)
        e["failures"] += 1.0 - float(r["waypoint_reached"])
    keys = sorted(eps)
    g = lambda k: np.array([eps[i][k] for i in keys], dtype=np.float64)
    return {"unsolvable": g("unsolvable"), "clean_failure": g("clean_failure"),
            "failures": g("failures"), "geo_disconnected": g("geo_disconnected"),
            "has_class": "unsolvable" in have, "has_clean": "clean_failure" in have}


def load(paths):
    out = {}
    for label, p in paths.items():
        full = p if os.path.isabs(p) else os.path.join(REPO_ROOT, p)
        if not os.path.exists(full):
            print(f"  [skip] {label}: {p} not found")
            continue
        t = episode_table(full, n_agents=N_AGENTS)
        t.update(_extra(full))
        out[label] = t
    return out


def share_class_map(tables):
    """Cross-check the scenario class map, then lend it to the CSVs that lack it."""
    have = [n for n, t in tables.items() if t["has_class"]]
    if not have:
        return []
    ref = tables[have[0]]
    for n in have[1:]:
        for k in ("unsolvable", "geo_disconnected"):
            assert np.array_equal(tables[n][k], ref[k]), (
                f"{n} disagrees with {have[0]} on {k} -- the class map is not a scenario "
                f"property here and must not be transferred")
    lent = []
    for n, t in tables.items():
        if not t["has_class"]:
            t["unsolvable"] = ref["unsolvable"].copy()
            t["geo_disconnected"] = ref["geo_disconnected"].copy()
            t["has_class"] = True
            t["borrowed_class"] = True
            lent.append(n)
    return lent


def descriptive(name, t):
    cost = t["cost"]
    goal = 100.0 * t["goals"] / N_AGENTS
    m, lo, hi = boot_ci(cost)
    zero = float(np.mean(cost == 0.0))
    solv = t["unsolvable"] == 0.0 if t["has_class"] else np.ones(len(cost), bool)
    ms, los, his = boot_ci(cost[solv])
    return dict(name=name, goal=float(goal.mean()), cost=m, lo=lo, hi=hi,
                intr=float(t["intrusion_time"].mean()),
                rest=float(t["time_in_restricted_area"].mean()),
                outs=float(t["time_outside_sector"].mean()),
                zero=zero, n_solv=int(solv.sum()), cost_solv=ms, lo_s=los, hi_s=his,
                goal_solv=float(goal[solv].mean()), reward=float(t["reward"].mean()))


def paired(a, b, key="cost"):
    assert np.array_equal(a["episode_index"], b["episode_index"]), "episode sets differ"
    return boot_ci(a[key] - b[key])


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prefix", default="fmix")
    p.add_argument("--curve-dir", default=os.path.join(REPO_ROOT, "eval_ma_geo6", "curve"))
    p.add_argument("--grid", default="25000,50000,100000,150000,200000,225000")
    p.add_argument("--out", default=os.path.join(REPO_ROOT, "docs", "competition",
                                                 "ma_frozenmix.html"))
    args = p.parse_args()

    grid = [int(x) for x in args.grid.split(",")]
    print("=" * 104)
    print("MA_FROZEN_MIX_ORDER.md §4 -- pre-registered readings")
    print("=" * 104)
    print("Dev seed 2024, 1,000 shared scenarios, deterministic, ten agents per episode.")
    print("Every quantity is per agent (agent-set total / 10). Bootstrap intervals "
          "resample EPISODES,")
    print("never agent rows. '*' marks a 95 % interval clear of zero.\n")

    tables = load({"zero-shot": ZERO_SHOT})
    tables.update(load({f"E2 {k//1000}k": v for k, v in E2.items()}))
    tables.update(load({f"UTD1 {k//1000}k": v for k, v in UTD1.items()}))
    fmix = load({f"fmix {n//1000}k": os.path.join(args.curve_dir, f"{args.prefix}_{n}.csv")
                 for n in grid})
    tables.update(fmix)
    order = [f"fmix {n//1000}k" for n in grid if f"fmix {n//1000}k" in fmix]
    if not order:
        raise SystemExit("no frozen-mixture evaluation CSVs found -- run "
                         "scripts.run_frozenmix_eval first")
    Z = tables["zero-shot"]
    lent = share_class_map(tables)
    if lent:
        print(f"  scenario class map (unsolvable / geo_disconnected) cross-checked across "
              f"{sum(1 for t in tables.values() if not t.get('borrowed_class'))} arms and "
              f"lent to: {', '.join(lent)}")
        print("  (it is computed at reset from scenario geometry, so it is policy-"
              "independent; `clean_failure` is an outcome and is never transferred)")

    # ------------------------------------------------------------------ descriptive
    print("\n" + "-" * 104)
    print("A. Checkpoint curve, pooled and on the structurally solvable class")
    print("-" * 104)
    print("  NOTE: `solvable` here is the environment's own `unsolvable` flag "
          "(MA_PORT_RESULTS.md Conclusion 6:")
    print("  a goal inside a forbidden hull OR a disconnected start), which excludes 67 "
          "of the 1,000 episodes.")
    print("  MA_PORT_RESULTS.md §5.3 excluded only the 36 goal-in-hull episodes, so its "
          "solvable numbers")
    print("  (E2 7.27, zero-shot 4.30) are NOT the ones below. Every arm here is "
          "recomputed on one definition.\n")
    hdr = (f"  {'arm':<16}{'goal %':>8}{'cost/agent':>26}{'intr':>7}{'rest':>7}"
           f"{'outs':>7}{'0-cost':>8}{'solvable cost/agent':>28}")
    print(hdr)
    rows = {}
    for name in order + ["zero-shot", "E2 25k", "E2 225k", "UTD1 225k"]:
        if name not in tables:
            continue
        d = descriptive(name, tables[name])
        rows[name] = d
        print(f"  {name:<16}{d['goal']:8.2f}{fmt_ci(d['cost'], d['lo'], d['hi']):>26}"
              f"{d['intr']:7.2f}{d['rest']:7.2f}{d['outs']:7.2f}{100*d['zero']:7.1f}%"
              f"{fmt_ci(d['cost_solv'], d['lo_s'], d['hi_s']):>28}")

    # ------------------------------------------------------------------ selection
    guard_ok = [n for n in order
                if not resolves(*paired(tables[n], Z, "goals")[1:],)
                or (tables[n]["goals"].mean() - Z["goals"].mean()) > 0]
    best_raw = min(order, key=lambda n: rows[n]["cost"])
    pool = guard_ok or order
    best = min(pool, key=lambda n: rows[n]["cost"])
    print(f"\n  best by cost (raw argmin)          {best_raw}  "
          f"({rows[best_raw]['cost']:.2f} per agent, goal {rows[best_raw]['goal']:.2f} %)")
    print(f"  best passing the §4.4 goal guard   {best}  "
          f"({rows[best]['cost']:.2f} per agent, goal {rows[best]['goal']:.2f} %)")
    if not guard_ok:
        print("  NOTE: no checkpoint's goal completion cleared the guard rail; the "
              "selection falls back to the raw argmin and the guard-rail failure is the "
              "reading.")

    # ------------------------------------------------------------------ reading 1
    print("\n" + "-" * 104)
    print("B. Reading 1 (PRIMARY) -- paired scored cost against the zero-shot arm")
    print("-" * 104)
    print("  Positive means this arm is WORSE on the score. Same 1,000 scenarios, "
          "paired by episode_index.\n")
    print(f"  {'comparison':<30}{'d cost / agent':<30}{'d goal (pp)':<28}reading")
    for name in order + ["E2 25k", "E2 225k"]:
        if name not in tables:
            continue
        cm, clo, chi = paired(tables[name], Z, "cost")
        gm, glo, ghi = paired(tables[name], Z, "goals")
        gm, glo, ghi = 100 * gm / N_AGENTS, 100 * glo / N_AGENTS, 100 * ghi / N_AGENTS
        if not resolves(clo, chi):
            rd = "cost ties the frontier"
        elif cm < 0:
            rd = "CHEAPER than zero-shot"
        else:
            rd = "costlier than zero-shot"
        print(f"  {name + ' - zero-shot':<30}{fmt_ci(cm, clo, chi):<30}"
              f"{fmt_ci(gm, glo, ghi):<28}{rd}")
    if "E2 25k" in tables:
        cm, clo, chi = paired(tables[best], tables["E2 25k"], "cost")
        print(f"\n  secondary anchor: {best} - E2 25k   {fmt_ci(cm, clo, chi)}")

    # ------------------------------------------------------------------ reading 2
    print("\n" + "-" * 104)
    print("C. Reading 2 -- the §6.6 preference test: does the shaped reward prefer this "
          "arm to zero-shot?")
    print("-" * 104)
    print("  Positive d reward = the reward prefers this arm. Every native checkpoint of "
          "E2 and UTD 1.0 was")
    print("  negative on this test (sixteen intervals, all clear of zero).\n")
    print(f"  {'comparison':<30}{'d shaped reward':<30}{'d cost / agent':<30}reading")
    for name in order:
        rm, rlo, rhi = paired(tables[name], Z, "reward")
        cm, clo, chi = paired(tables[name], Z, "cost")
        if resolves(rlo, rhi) and rm > 0:
            rd = "reward PREFERS this arm -- first native policy to do so"
        elif resolves(rlo, rhi):
            rd = "reward still prefers zero-shot"
        else:
            rd = "reward indifferent"
        print(f"  {name + ' - zero-shot':<30}{fmt_ci(rm, rlo, rhi):<30}"
              f"{fmt_ci(cm, clo, chi):<30}{rd}")

    # ------------------------------------------------------------------ reading 3
    print("\n" + "-" * 104)
    print("D. Reading 3 -- trajectory shape: paired adjacent-checkpoint deltas within "
          "the run")
    print("-" * 104)
    print("  Negative d cost = the later checkpoint is better. E2 regressed after 25k "
          "(+3.57 by 50k).\n")
    print(f"  {'interval':<30}{'d cost / agent':<30}{'d shaped reward':<30}")
    for a, b in zip(order, order[1:]):
        cm, clo, chi = paired(tables[b], tables[a], "cost")
        rm, rlo, rhi = paired(tables[b], tables[a], "reward")
        print(f"  {a + ' -> ' + b:<30}{fmt_ci(cm, clo, chi):<30}{fmt_ci(rm, rlo, rhi):<30}")
    costs = [rows[n]["cost"] for n in order]
    print(f"\n  cost curve: " + " -> ".join(f"{c:.2f}" for c in costs))
    print(f"  monotone non-increasing: {all(y <= x for x, y in zip(costs, costs[1:]))}; "
          f"minimum at {order[int(np.argmin(costs))]}; "
          f"endpoint - minimum = {costs[-1] - min(costs):+.2f}")

    # ------------------------------------------------------------------ reading 4
    print("\n" + "-" * 104)
    print("E. Reading 4 -- guard rails and the two-class split")
    print("-" * 104)
    print(f"  goal-completion guard rail: the zero-shot arm's {GOAL_GUARD:.2f} %. "
          f"'resolved below' means the paired CI is entirely negative.\n")
    print(f"  {'arm':<16}{'goal %':>8}{'d goal vs zero-shot (pp)':>30}"
          f"{'unsolvable eps':>16}{'clean-failure rate':>22}")
    for name in order + ["zero-shot", "E2 25k"]:
        if name not in tables:
            continue
        t = tables[name]
        gm, glo, ghi = paired(t, Z, "goals") if name != "zero-shot" else (0.0, 0.0, 0.0)
        gm, glo, ghi = 100 * gm / N_AGENTS, 100 * glo / N_AGENTS, 100 * ghi / N_AGENTS
        if t["has_class"]:
            uns = int((t["unsolvable"] > 0).sum())
            fails, clean = t["failures"].sum(), t["clean_failure"].sum()
            cf = (f"{100*clean/fails:.1f} % ({int(clean)}/{int(fails)})"
                  if fails and t.get("has_clean") else
                  ("column absent" if not t.get("has_clean") else "n/a"))
        else:
            uns, cf = -1, "column absent"
        print(f"  {name:<16}{100*t['goals'].mean()/N_AGENTS:8.2f}"
              f"{fmt_ci(gm, glo, ghi):>30}{uns:16d}{cf:>22}")

    write_figure(tables, order, rows, args.out)


# ------------------------------------------------------------------------- figure
def write_figure(tables, order, rows, out_path):
    xs = [int(n.split()[1].rstrip("k")) * 1000 for n in order]
    series = [("frozen mixture", xs, [rows[n]["cost"] for n in order],
               [rows[n]["lo"] for n in order], [rows[n]["hi"] for n in order])]
    W, H, pad = 880, 360, 60
    lo = min(min(s[3]) for s in series) - 1
    hi = max(max(s[4]) for s in series) + 1
    ref = {"zero-shot 4.96": rows.get("zero-shot", {}).get("cost"),
           "E2 25k": rows.get("E2 25k", {}).get("cost"),
           "E2 225k": rows.get("E2 225k", {}).get("cost")}
    lo = min([lo] + [v for v in ref.values() if v is not None]) - 0.5
    hi = max([hi] + [v for v in ref.values() if v is not None]) + 0.5
    sx = lambda x: pad + (W - 2 * pad) * (x - 0) / (max(xs) or 1)
    sy = lambda y: H - pad - (H - 2 * pad) * (y - lo) / (hi - lo or 1)
    parts = [f'<svg viewBox="0 0 {W} {H}" width="100%" style="max-width:{W}px">',
             f'<rect x="0" y="0" width="{W}" height="{H}" fill="none"/>',
             f'<line x1="{pad}" y1="{H-pad}" x2="{W-pad}" y2="{H-pad}" stroke="#888"/>',
             f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{H-pad}" stroke="#888"/>']
    for lbl, v in ref.items():
        if v is None:
            continue
        parts.append(f'<line x1="{pad}" y1="{sy(v):.1f}" x2="{W-pad}" y2="{sy(v):.1f}" '
                     f'stroke="#bbb" stroke-dasharray="4 3"/>')
        parts.append(f'<text x="{W-pad+2}" y="{sy(v)+4:.1f}" font-size="10" '
                     f'fill="#666">{lbl}</text>')
    for lbl, x, y, l, h in series:
        for xi, li, hi_ in zip(x, l, h):
            parts.append(f'<line x1="{sx(xi):.1f}" y1="{sy(li):.1f}" x2="{sx(xi):.1f}" '
                         f'y2="{sy(hi_):.1f}" stroke="#1f77b4" stroke-width="2"/>')
        pts = " ".join(f"{sx(xi):.1f},{sy(yi):.1f}" for xi, yi in zip(x, y))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="#1f77b4" '
                     f'stroke-width="2"/>')
        for xi, yi in zip(x, y):
            parts.append(f'<circle cx="{sx(xi):.1f}" cy="{sy(yi):.1f}" r="3" '
                         f'fill="#1f77b4"/>')
    for xi in xs:
        parts.append(f'<text x="{sx(xi):.1f}" y="{H-pad+16}" font-size="10" '
                     f'text-anchor="middle" fill="#444">{xi//1000}k</text>')
    parts.append(f'<text x="{pad}" y="{pad-14}" font-size="12" fill="#222">'
                 f'scored cost per agent (dev-2024, 1000 episodes, deterministic), '
                 f'95 % CI over episodes</text>')
    parts.append(f'<text x="{W//2}" y="{H-14}" font-size="11" text-anchor="middle" '
                 f'fill="#444">real env steps</text>')
    parts.append("</svg>")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        f.write("<!doctype html><meta charset='utf-8'>"
                "<title>Frozen-mixture checkpoint curve</title>"
                "<body style='font-family:system-ui;margin:24px;max-width:940px'>"
                "<h2>Frozen expert co-players: scored cost by checkpoint</h2>"
                + "".join(parts) +
                "<p style='color:#555;font-size:13px'>Each point is a full 1,000-episode "
                "deterministic evaluation on the shared dev-2024 scenarios, with the "
                "learner deployed as all ten agents. Bars are 95 % bootstrap intervals "
                "resampling episodes. Dashed lines are the arms of record.</p></body>")
    print(f"\n[figure] wrote {out_path}")


if __name__ == "__main__":
    main()
