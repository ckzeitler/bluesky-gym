"""
``MA_BUFFER_ORDER.md`` §4: the five pre-registered readings of the replay-retention arms.

Reading order is the order's own, and Reading 4 is stated first in the output because the
order makes it a precondition: *if the three retention curves do not separate as designed,
no other reading means anything.*

1. **Primary -- dose response on scored cost.** Scenario-paired per-episode comparison on
   the 1,000 dev-2024 episodes, cost per agent, each arm's selected checkpoint against
   ``bufctl``'s. Positive is worse. The hypothesis predicts ``buffull < buf4x < bufctl``.
2. **Against the zero-shot frontier** (4.962 per agent).
3. **Checkpoint screen and selection** -- every checkpoint at 300 episodes, selection on
   pooled cost per agent among checkpoints whose goal is not resolved below the 97.79 %
   guard rail, the raw cost-argmin printed whenever the guard rail changes the answer, and
   the whole screen reported rather than the winner alone.
4. **Mechanism -- did retention actually differ?** Resident episodes over training per arm,
   read from ``buffer_occupancy.csv``, with the mean-episode-length series beside it. The
   ratio estimator the order specifies drifts because its denominator moves; the exact
   count is the primary series and both are shown.
5. **Does the control reproduce E2?** ``bufctl`` at the matched 225,000-step index against
   ``eval_ma_geo6/dev2024_e2_ckpt225k.csv``.

Every quantity is **per agent**, every bootstrap resamples **episodes** rather than agent
rows, and every comparison is on the intersection of the two files' episode indices with
the count reported. The helpers come from ``diag_ma_alignment`` and ``analyze_frozen_mix``
so these numbers are produced by the code that produced the numbers they are compared to.

No conclusion is drawn here (``TESTING.md`` Reporting standard).

Run:  python -m scripts.analyze_ma_buffer --stage retention    # Reading 4, during training
      python -m scripts.analyze_ma_buffer                      # all five, after eval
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
from scripts.analyze_frozen_mix import GOAL_GUARD, N_AGENTS, _extra

ARMS = ("bufctl", "buf4x", "buffull")
#: label -> requested buffer_size, and the joint rows it actually allocates (//10).
SIZES = {"bufctl": (300_000, 30_000), "buf4x": (1_200_000, 120_000),
         "buffull": (2_271_250, 227_125)}
GRID = [25_000, 50_000, 75_000, 100_000, 125_000, 150_000, 175_000, 200_000, 225_000]
MATCHED = 225_000
EVAL_DIR = os.path.join(REPO_ROOT, "eval_ma_geo6", "buffer")
#: The two historical anchors this order names, both on the same dev-2024 stream.
E2_MATCHED = os.path.join(REPO_ROOT, "eval_ma_geo6", "dev2024_e2_ckpt225k.csv")
ZERO_SHOT = os.path.join(REPO_ROOT, "eval_transfer", "geo6_sa_in_ma_dev2024.csv")


def log_dir(arm):
    return os.path.join(REPO_ROOT, "logs", f"ma_sac_arcmask_pohull_geo6_{arm}_seed0")


def eval_path(arm, step, episodes):
    stem = f"{arm}_{step}" + ("_300" if episodes == 300 else "")
    return os.path.join(EVAL_DIR, stem + ".csv")


# --------------------------------------------------------------------- reading 4
def occupancy(arm):
    path = os.path.join(log_dir(arm), "buffer_occupancy.csv")
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return None
    g = lambda k, f=float: np.array([f(r[k]) for r in rows])
    return {"env_steps": g("env_steps"), "exact": g("episodes_resident_exact"),
            "ratio_run": g("episodes_resident_ratio_run"),
            "ep_len": g("mean_joint_steps_per_episode_recent"),
            "fill": g("fill_frac"), "capacity": g("capacity_rows"),
            "generated": g("episodes_generated"), "full": g("full"),
            "lag_ok": all(int(r["pos_lag_ok"]) for r in rows)}


def wrap_vs_divergence():
    """Reading 4b: the divergence point should *be* the wrap point.

    Not in the order; free from the seeded design and stronger than curve separation.
    Under a shared stream seed every source of randomness is pinned except one: SB3 draws
    replay indices from ``randint(0, upper_bound)`` with ``upper_bound = buffer_size`` once
    the buffer is full and ``pos`` before that. Two arms are therefore bit-identical until
    the *smaller* one fills, and separate from the first gradient step after. §2.5
    demonstrated this on a deliberately tiny buffer; here it is checked on the arms of
    record, where the predicted break has a specific episode number attached.

    Expect a clean break rather than a drift: a 1e-16 difference in a policy forward pass
    amplifies through closed-loop flight into whole-second metric differences within an
    episode (the batch-shape reproduction finding), so the first differing episode should
    sit within an episode or two of the wrap.
    """
    print("\n=== Reading 4b -- does each pair separate exactly where the smaller buffer "
          "wraps? ===")
    metrics, wraps = {}, {}
    for a in ARMS:
        mpath = os.path.join(log_dir(a), "ma_metrics.csv")
        opath = os.path.join(log_dir(a), "buffer_occupancy.csv")
        if not (os.path.exists(mpath) and os.path.exists(opath)):
            continue
        with open(mpath) as fh:
            metrics[a] = list(csv.DictReader(fh))
        with open(opath) as fh:
            occ = list(csv.DictReader(fh))
        full = [r for r in occ if int(r["full"])]
        wraps[a] = int(full[0]["episode"]) if full else None
    for lo, hi in (("bufctl", "buf4x"), ("buf4x", "buffull"), ("bufctl", "buffull")):
        if lo not in metrics or hi not in metrics:
            continue
        a, b = metrics[lo], metrics[hi]
        n = min(len(a), len(b))
        keys = [k for k in a[0] if k not in ("episode", "env_steps", "sb3_steps")]
        first = next((i for i in range(n)
                      if any(a[i][k] != b[i][k] for k in keys)), None)
        wrap = wraps.get(lo)
        if first is None:
            # No difference yet is only informative once the shared prefix reaches the
            # wrap; before that it is the design working, not a result.
            past = wrap is not None and n > wrap + 2
            print(f"  {lo} vs {hi}: identical on all {n} shared episodes; {lo} wrapped at "
                  f"episode {wrap} -> "
                  f"{'NO SEPARATION AT THE WRAP' if past else 'comparison not yet past the wrap'}")
            continue
        first_ep = int(a[first]["episode"])
        agree = wrap is not None and abs(first_ep - wrap) <= 2
        print(f"  {lo} vs {hi}: identical through episode {a[first - 1]['episode']}, "
              f"first difference at episode {first_ep}; {lo} wrapped at episode {wrap} "
              f"-> {'match' if agree else 'DOES NOT MATCH'}")


def reading4(out_html):
    print("\n=== Reading 4 (mechanism) -- did retention actually differ? ===")
    print("  Resident episodes are the exact count (episode row-intervals intersecting the")
    print("  resident window), not rows/mean-length. The ratio estimator is shown beside it")
    print("  because the order specifies it and because its denominator moves.\n")
    data = {a: occupancy(a) for a in ARMS}
    have = {a: d for a, d in data.items() if d}
    if not have:
        print("  no buffer_occupancy.csv yet")
        return
    print(f"  {'arm':<9} {'rows':>8} {'env steps':>10} {'eps gen':>8} {'wrapped':>8} "
          f"{'resident (exact)':>26} {'ratio':>8} {'ep len':>8}")
    for a in ARMS:
        d = have.get(a)
        if d is None:
            print(f"  {a:<9} {'(no data)':>8}")
            continue
        n = len(d["env_steps"])
        tail = slice(int(n * 0.8), n)
        e = d["exact"][tail]
        # Read off the final row, never off the launch line: `buffull`'s capacity is
        # 227,125 rows against 227,114 actually written, an 11-row margin.
        wrapped = "yes" if d["full"][-1] else "no"
        if not d["lag_ok"]:
            print(f"  !! {a}: pos_lag_ok false on at least one row -- a transition was "
                  f"not stored where the residency arithmetic assumes")
        print(f"  {a:<9} {SIZES[a][1]:>8,} {d['env_steps'][-1]:>10,.0f} "
              f"{d['generated'][-1]:>8,.0f} {wrapped:>8} "
              f"{f'{e.mean():.1f} +/- {e.std():.1f} (last 20%)':>26} "
              f"{d['ratio_run'][tail].mean():>8.1f} {d['ep_len'][tail].mean():>8.1f}")
    print("\n  separation over training (exact resident episodes, by decile of the run):")
    print(f"  {'decile':>7} " + " ".join(f"{a:>10}" for a in ARMS))
    for k in range(1, 11):
        cells = []
        for a in ARMS:
            d = have.get(a)
            if d is None or len(d["env_steps"]) < 10:
                cells.append(f"{'-':>10}")
                continue
            n = len(d["env_steps"])
            lo, hi = int(n * (k - 1) / 10), max(1, int(n * k / 10))
            cells.append(f"{d['exact'][lo:hi].mean():>10.1f}")
        print(f"  {k * 10:>6}% " + " ".join(cells))
    overlay_html(have, out_html)


def overlay_html(have, out_path):
    """Three arms on one axis, per panel.

    ``plot_progress_columns.write_html`` renders one series per panel, which cannot show
    the between-arm separation Reading 4 *is*. The visual conventions are the same.
    """
    panels = [("resident episodes (exact)", "exact"),
              ("resident episodes (rows / running mean length)", "ratio_run"),
              ("buffer fill fraction", "fill"),
              ("mean joint steps per episode (trailing 20)", "ep_len")]
    colors = {"bufctl": "#c1272d", "buf4x": "#0072b2", "buffull": "#009e73"}
    W, PL, PR, PH, GAP, PT = 860, 78, 24, 130, 44, 30
    H = PT + len(panels) * (PH + GAP) + 24
    x_hi = max(d["env_steps"][-1] for d in have.values())
    body = []
    for i, (label, key) in enumerate(panels):
        ay = PT + i * (PH + GAP)
        ys_all = np.concatenate([have[a][key] for a in have])
        lo, hi = float(np.min(ys_all)), float(np.max(ys_all))
        pad = (hi - lo) * 0.08 or 1.0
        lo, hi = lo - pad, hi + pad
        X = lambda v: PL + (v / x_hi) * (W - PL - PR)
        Y = lambda v: ay + (1 - (v - lo) / (hi - lo)) * PH
        body.append(f'<line x1="{PL}" y1="{ay + PH:.1f}" x2="{W - PR}" '
                    f'y2="{ay + PH:.1f}" stroke="#ddd"/>'
                    f'<text x="{PL}" y="{ay - 6:.1f}" font-size="11" fill="#333">{label}'
                    f'</text>'
                    f'<text x="{PL - 6}" y="{ay + 8:.1f}" font-size="9" fill="#888" '
                    f'text-anchor="end">{hi:.4g}</text>'
                    f'<text x="{PL - 6}" y="{ay + PH:.1f}" font-size="9" fill="#888" '
                    f'text-anchor="end">{lo:.4g}</text>')
        for a in ARMS:
            d = have.get(a)
            if d is None:
                continue
            xs, ys = d["env_steps"], d[key]
            step = max(1, len(xs) // 600)
            pts = " ".join(f"{X(x):.1f},{Y(y):.1f}"
                           for x, y in zip(xs[::step], ys[::step]))
            body.append(f'<polyline points="{pts}" fill="none" stroke="{colors[a]}" '
                        f'stroke-width="1.4"/>')
    legend = "".join(
        f'<text x="{PL + 150 * i}" y="{H - 8}" font-size="10" fill="{colors[a]}">'
        f'{a} ({SIZES[a][1]:,} rows)</text>' for i, a in enumerate(ARMS))
    body.append(legend)
    body.append(f'<text x="{W - PR}" y="{H - 8}" font-size="10" fill="#888" '
                f'text-anchor="end">env steps -&gt; {x_hi:,.0f}</text>')
    svg = (f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" '
           f'style="background:#fff;font-family:sans-serif">' + "".join(body) + "</svg>")
    with open(out_path, "w") as fh:
        fh.write("<title>Replay retention over training</title>"
                 "<h3>Replay retention over training</h3>" + svg)
    print(f"\n  [plot] wrote {os.path.relpath(out_path, REPO_ROOT)}")


# ------------------------------------------------------------------ eval loading
def table(path):
    if not os.path.exists(path):
        return None
    t = episode_table(path, n_agents=N_AGENTS)
    t.update(_extra(path))
    return t


def paired(a, b, key="cost"):
    """`a - b` on the intersection of episode indices. Positive means `a` costs more."""
    ia = {int(e): k for k, e in enumerate(a["episode_index"])}
    ib = {int(e): k for k, e in enumerate(b["episode_index"])}
    shared = sorted(set(ia) & set(ib))
    d = np.array([a[key][ia[e]] - b[key][ib[e]] for e in shared])
    m, lo, hi = boot_ci(d)
    return m, lo, hi, len(shared)


def pooled(t, key="cost"):
    m, lo, hi = boot_ci(t[key])
    return m, lo, hi


def goal_pct(t):
    v = 100.0 * t["goals"] / N_AGENTS
    return boot_ci(v)


# ------------------------------------------------------------------ readings 1-3, 5
def reading3():
    print("\n=== Reading 3 -- checkpoint screen (300 dev-2024 episodes) and selection ===")
    print(f"  guard rail: a checkpoint is eligible if its goal completion is not resolved "
          f"below {GOAL_GUARD} %\n")
    selected = {}
    for arm in ARMS:
        print(f"  {arm}")
        print(f"    {'ckpt':>8} {'goal %':>26} {'cost/agent':>26} {'eligible':>9}")
        rows = []
        for step in GRID:
            t = table(eval_path(arm, step, 300))
            if t is None:
                print(f"    {step:>8} {'(not evaluated)':>26}")
                continue
            g, glo, ghi = goal_pct(t)
            c, clo, chi = pooled(t)
            elig = not (ghi < GOAL_GUARD)
            rows.append((step, c, clo, chi, g, elig))
            print(f"    {step:>8} {f'{g:.2f} [{glo:.2f}, {ghi:.2f}]':>26} "
                  f"{f'{c:.3f} [{clo:.3f}, {chi:.3f}]':>26} {str(elig):>9}")
        if not rows:
            continue
        raw = min(rows, key=lambda r: r[1])
        elig = [r for r in rows if r[5]] or rows
        best = min(elig, key=lambda r: r[1])
        selected[arm] = best[0]
        note = "" if raw[0] == best[0] else (f"   (raw cost-argmin is {raw[0]} at "
                                             f"{raw[1]:.3f}; excluded by the guard rail)")
        print(f"    selected: {best[0]} at cost/agent {best[1]:.3f}{note}\n")
    return selected


def reading1(selected):
    print("\n=== Reading 1 (primary) -- dose response on scored cost, 1,000 episodes ===")
    print("  paired per-episode, cost per agent, each arm minus bufctl. Positive = worse.")
    print("  hypothesis: buffull < buf4x < bufctl\n")
    tables = {}
    for arm in ARMS:
        step = selected.get(arm, MATCHED)
        t = table(eval_path(arm, step, 1000))
        if t is not None:
            tables[arm] = (step, t)
    if "bufctl" not in tables:
        print("  bufctl's confirmation not present; nothing to pair against")
        return tables
    ctl_step, ctl = tables["bufctl"]
    c, clo, chi = pooled(ctl)
    g, _, _ = goal_pct(ctl)
    print(f"  {'arm':<9} {'ckpt':>8} {'goal %':>8} {'cost/agent':>22} "
          f"{'paired vs bufctl':>30} {'n':>6}")
    print(f"  {'bufctl':<9} {ctl_step:>8} {g:>8.2f} "
          f"{f'{c:.3f} [{clo:.3f}, {chi:.3f}]':>22} {'--':>30} {'--':>6}")
    for arm in ("buf4x", "buffull"):
        if arm not in tables:
            print(f"  {arm:<9} {'(not evaluated)':>8}")
            continue
        step, t = tables[arm]
        c, clo, chi = pooled(t)
        g, _, _ = goal_pct(t)
        m, lo, hi, n = paired(t, ctl)
        print(f"  {arm:<9} {step:>8} {g:>8.2f} {f'{c:.3f} [{clo:.3f}, {chi:.3f}]':>22} "
              f"{fmt_ci(m, lo, hi, w=6, p=3):>30} {n:>6}")
    return tables


def reading2(tables):
    print("\n=== Reading 2 -- against the zero-shot frontier ===")
    zs = table(ZERO_SHOT)
    if zs is None:
        print(f"  {os.path.relpath(ZERO_SHOT, REPO_ROOT)} not found")
        return
    c, lo, hi = pooled(zs)
    print(f"  zero-shot transfer: cost/agent {c:.3f} [{lo:.3f}, {hi:.3f}]\n")
    print(f"  {'arm':<9} {'ckpt':>8} {'paired vs zero-shot':>30} {'n':>6}")
    for arm in ARMS:
        if arm not in tables:
            continue
        step, t = tables[arm]
        m, plo, phi, n = paired(t, zs)
        print(f"  {arm:<9} {step:>8} {fmt_ci(m, plo, phi, w=6, p=3):>30} {n:>6}")


def reading5(tables):
    print("\n=== Reading 5 -- does the control reproduce E2? ===")
    e2 = table(E2_MATCHED)
    ctl = table(eval_path("bufctl", MATCHED, 1000))
    if e2 is None or ctl is None:
        print("  need both bufctl@225k (1,000 eps) and dev2024_e2_ckpt225k.csv")
        return
    for name, t in (("E2 @225k", e2), ("bufctl @225k", ctl)):
        c, lo, hi = pooled(t)
        g, glo, ghi = goal_pct(t)
        print(f"  {name:<14} cost/agent {c:.3f} [{lo:.3f}, {hi:.3f}]   "
              f"goal {g:.2f} % [{glo:.2f}, {ghi:.2f}]")
    m, lo, hi, n = paired(ctl, e2)
    print(f"  paired bufctl - E2, {n} shared episodes: {fmt_ci(m, lo, hi, w=6, p=3)}")
    print(f"  {'(resolved -- the tree has drifted since E2)' if resolves(lo, hi) else '(unresolved)'}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=["all", "retention"], default="all")
    p.add_argument("--out-html",
                   default=os.path.join(REPO_ROOT, "docs", "competition",
                                        "ma_buffer_retention.html"))
    args = p.parse_args()

    reading4(args.out_html)
    wrap_vs_divergence()
    if args.stage == "retention":
        return
    selected = reading3()
    tables = reading1(selected)
    reading2(tables)
    reading5(tables)


if __name__ == "__main__":
    main()
