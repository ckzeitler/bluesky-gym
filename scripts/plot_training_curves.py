"""
Training-curve check for an N-way seed-vs-seed comparison — the tool implied by
TESTING.md's "no performance claim without training curves per compared seed"
governing constraint. Parses whichever training-time log format is on disk:

  monitor=  SB3 Monitor per-episode CSVs (logs/<run>/monitor.csv, cols r,l,t) ->
            rolling-window (default 100 episodes) reward mean, x = cumulative
            env steps. Used by SA trainers (train_competition_sa.py, train_attn.py).
  stdout=   raw training stdout with SB3's own periodic table dump (contains
            `total_timesteps` / `ep_rew_mean` rows) -> parsed directly. Used by
            the MA "zoo" trainers, which only VecMonitor without a filename.

Prints each seed's start / penultimate-20% / last-20%-of-training mean+/-std
(never a single endpoint — see TESTING.md) for every named group, then the gap
of each non-baseline group vs the baseline group. Pass --out to also write a
minimal standalone HTML line chart.

`--metric {reward,ep_len}` chooses which per-episode column is windowed:
`reward` (default, the original behaviour) averages `r`; `ep_len` averages `l`,
which for this task is a physical readout -- episodes truncate at 300 decisions,
so an arm that runs out the clock sits at the cap. The x-axis is cumulative env
steps either way. A single --group is allowed (the baseline-gap section is then
skipped); two or more behave as before.

Repeatable --group, plus --baseline naming the anchor group:

    python -m scripts.plot_training_curves \
        --group "label=mc (decentralised),stdout=logs/train_mc_seed*.log" \
        --group "label=gc (graph critic),stdout=logs/train_gc_seed*.log" \
        --baseline "mc (decentralised)" --out /tmp/gc_vs_mc.html

Back-compat (old 2-group interface, still works, maps to two --group entries
with the first as baseline):

    python -m scripts.plot_training_curves \
        --a-label "mc (decentralised)" --a-stdout "logs/train_mc_seed*.log" \
        --b-label "gc (graph critic)"  --b-stdout "logs/train_gc_seed*.log" \
        --out /tmp/gc_vs_mc.html
"""
import argparse, csv, glob, re, os
import numpy as np


def load_monitor(path, window=100, metric="reward"):
    """Rolling `window`-episode mean of the chosen per-episode column against
    cumulative env steps. `metric="reward"` averages `r` (the default, and what
    every pre-existing caller gets); `metric="ep_len"` averages `l` instead.
    The x-axis is cumsum(l) in BOTH cases -- `l` is the step counter regardless
    of which column is being averaged."""
    with open(path) as f:
        f.readline()
        rows = [(float(r["r"]), float(r["l"])) for r in csv.DictReader(f)]
    if not rows:
        return []
    r = np.array([x[0] for x in rows]); l = np.array([x[1] for x in rows])
    cum = np.cumsum(l)                      # x-axis: always cumulative steps
    y = l if metric == "ep_len" else r      # y-axis: the averaged column
    csum = np.cumsum(y)
    out = []
    for i in range(len(y)):
        lo = max(0, i - window + 1)
        n = i - lo + 1
        s = csum[i] - (csum[lo - 1] if lo > 0 else 0.0)
        out.append((float(cum[i]), float(s / n)))
    return out


def load_stdout(path, metric="reward"):
    text = open(path).read()
    ts = [int(x) for x in re.findall(r'total_timesteps\s*\|\s*([0-9]+)', text)]
    col = "ep_len_mean" if metric == "ep_len" else "ep_rew_mean"
    rew = [float(x) for x in re.findall(col + r'\s*\|\s*(-?[0-9.eE+-]+)', text)]
    n = min(len(ts), len(rew))
    return [(ts[i], rew[i]) for i in range(n)]


def stats(points, tail_frac=0.2):
    """start value, last-20% (tail) mean+/-std, and penultimate 60-80% window
    mean+/-std with the tail-vs-pretail delta -- the delta distinguishes a
    genuine plateau (delta ~0) from a run still climbing at cutoff (delta >> 0),
    which support opposite conclusions (capacity null vs budget-limited)."""
    ys = np.array([p[1] for p in points])
    n = len(ys)
    tail = ys[int(n * (1 - tail_frac)):]
    pretail = ys[int(n * (1 - 2 * tail_frac)):int(n * (1 - tail_frac))]
    pretail_mean = float(pretail.mean()) if len(pretail) else float("nan")
    return dict(n=n, start=float(ys[0]),
                tail_mean=float(tail.mean()), tail_std=float(tail.std()),
                pretail_mean=pretail_mean,
                pretail_to_tail_delta=float(tail.mean()) - pretail_mean if len(pretail) else float("nan"))


def load_group(monitor_glob, stdout_glob, metric="reward"):
    files = sorted(glob.glob(monitor_glob)) if monitor_glob else []
    loader = load_monitor
    if not files and stdout_glob:
        files = sorted(glob.glob(stdout_glob))
        loader = load_stdout
    seeds = []
    for f in files:
        pts = loader(f, metric=metric)
        if pts:
            seeds.append((f, pts, stats(pts)))
    return seeds


def _parse_group_spec(spec):
    """'label=name,stdout=glob' or 'label=name,monitor=glob' or both -> (name, monitor_glob, stdout_glob)"""
    kv = {}
    for part in spec.split(","):
        if "=" not in part:
            raise SystemExit(f"--group entry missing '=': {part!r} in {spec!r}")
        k, v = part.split("=", 1)
        kv[k.strip()] = v.strip()
    if "label" not in kv:
        raise SystemExit(f"--group entry missing 'label=': {spec!r}")
    return kv["label"], kv.get("monitor", ""), kv.get("stdout", "")


def _seed_id(f):
    """Human-readable identifier for a seed's log file. For monitor.csv globs the
    seed number lives in the parent directory (logs/<run>/monitor.csv), so plain
    basename() collides across every seed ('monitor.csv') -- show parent+file."""
    base = os.path.basename(f)
    if base in ("monitor.csv",):
        return os.path.join(os.path.basename(os.path.dirname(f)), base)
    return base


def report(label, seeds):
    print(f"{label}  (n={len(seeds)} seeds)")
    tails = []
    for f, pts, st in seeds:
        # steps= is the seed's final x-extent: a run truncated early plots to a
        # shorter x-axis than its siblings, which the episode count n= hides
        # (a long-episode seed logs fewer episodes for the same step budget).
        print(f"  {_seed_id(f)}: start={st['start']:+.1f}  "
              f"penultimate-20%={st['pretail_mean']:+.1f}  "
              f"last-20%={st['tail_mean']:+.1f} ± {st['tail_std']:.1f}  "
              f"(Δ={st['pretail_to_tail_delta']:+.1f}, n={st['n']}, steps={int(pts[-1][0])})")
        tails.append(st["tail_mean"])
    print(f"  group last-20% mean of means: {np.mean(tails):+.2f}  "
          f"(seed-to-seed spread std={np.std(tails):.2f})")
    return np.array(tails)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--group", action="append", default=[],
                   help='repeatable: "label=<name>,stdout=<glob>[,monitor=<glob>]"')
    p.add_argument("--baseline", default="",
                   help="label of the anchor group (required if >2 groups; "
                        "defaults to the first group given if omitted)")
    # back-compat 2-group interface
    p.add_argument("--a-label", default="")
    p.add_argument("--a-monitor", default="")
    p.add_argument("--a-stdout", default="")
    p.add_argument("--b-label", default="")
    p.add_argument("--b-monitor", default="")
    p.add_argument("--b-stdout", default="")
    p.add_argument("--out", default="", help="optional path to write a standalone HTML chart")
    p.add_argument("--metric", choices=["reward", "ep_len"], default="reward",
                   help="per-episode quantity to window and plot (default: reward)")
    p.add_argument("--caption", default="",
                   help="optional note rendered under the chart in the HTML output")
    args = p.parse_args()

    specs = [_parse_group_spec(s) for s in args.group]
    if args.a_label:
        specs.append((args.a_label, args.a_monitor, args.a_stdout))
    if args.b_label:
        specs.append((args.b_label, args.b_monitor, args.b_stdout))
    if len(specs) < 1:
        raise SystemExit("need at least 1 group (via repeated --group, or --a-label/--b-label)")

    groups = {}
    order = []
    for label, mon, out in specs:
        seeds = load_group(mon, out, metric=args.metric)
        if not seeds:
            raise SystemExit(f"no data loaded for group {label!r} (monitor={mon!r} stdout={out!r})")
        groups[label] = seeds
        order.append(label)

    baseline = args.baseline or order[0]
    if baseline not in groups:
        raise SystemExit(f"--baseline {baseline!r} not among groups: {order}")

    tails = {label: report(label, groups[label]) for label in order}

    base_tails = tails[baseline]
    if len(order) == 1:
        # one group: nothing to compare against, so the gap section is skipped
        # (the per-seed triples and the group spread above are the whole output)
        print(f"\nsingle group: {baseline}  (seed-to-seed spread std={base_tails.std():.2f}) "
              f"-- no baseline comparison")
    else:
        print(f"\nbaseline: {baseline}  (own seed-to-seed spread std={base_tails.std():.2f})")
    for label in order:
        if label == baseline:
            continue
        g_tails = tails[label]
        gap = g_tails.mean() - base_tails.mean()
        print(f"\ngroup gap ({label} - {baseline}): {gap:+.2f}  "
              f"vs within-group std baseline={base_tails.std():.2f} {label}={g_tails.std():.2f}")
        if abs(gap) < max(base_tails.std(), g_tails.std()):
            print("  -> gap is SMALLER than at least one group's own seed-to-seed spread: "
                  "do not read this as a clean separation without a proper seed-stratified check.")

    if args.out:
        _write_html(order, groups, args.out, metric=args.metric, caption=args.caption)
        print(f"\nwrote {args.out}")


_PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#4a3aa7", "#e34948"]


def _write_html(order, groups, out_path, metric="reward", caption=""):
    """Minimal standalone chart, no external deps -- same idea as the full
    training-audit dashboard but for an ad-hoc N-group comparison."""
    all_pts = [p for label in order for _, pts, _ in groups[label] for p in pts]
    xs = [p[0] for p in all_pts]; ys = [p[1] for p in all_pts]
    x_hi = max(xs); y_lo, y_hi = min(ys), max(ys)
    pad = (y_hi - y_lo) * 0.08 or 1
    y_lo -= pad; y_hi += pad
    W, H, PL, PR, PT, PB = 820, 360, 54, 40, 16, 30
    pw, ph = W - PL - PR, H - PT - PB
    def X(v): return PL + v / x_hi * pw
    def Y(v): return PT + (1 - (v - y_lo) / (y_hi - y_lo)) * ph
    lines = []
    labels_html = []
    # With several groups the colour carries the group (seeds of one group share
    # a colour, which is what a group-vs-group comparison wants). With a single
    # group there is nothing to separate but the seeds, so colour by seed and
    # legend each one -- otherwise an outlier seed is an anonymous stray line.
    per_seed = len(order) == 1
    for i, label in enumerate(order):
        color = _PALETTE[i % len(_PALETTE)]
        for j, (f, pts, _) in enumerate(groups[label]):
            if per_seed:
                color = _PALETTE[j % len(_PALETTE)]
            pts_s = pts if len(pts) <= 400 else pts[::max(1, len(pts) // 400)]
            poly = " ".join(f"{X(p[0]):.1f},{Y(p[1]):.1f}" for p in pts_s)
            lines.append(f'<polyline points="{poly}" fill="none" stroke="{color}" '
                         f'stroke-width="1.6" opacity="0.7"/>')
            if per_seed:
                short = _seed_id(f).replace("/monitor.csv", "")
                labels_html.append(f'<text x="{PL + j*140}" y="14" font-size="11" '
                                   f'fill="{color}">{short}</text>')
        if not per_seed:
            labels_html.append(f'<text x="{PL + i*180}" y="14" fill="{color}">{label}</text>')
    y_name = "episode length (decisions)" if metric == "ep_len" else "episode reward"
    axes = (f'<line x1="{PL}" y1="{H-PB}" x2="{W-PR}" y2="{H-PB}" stroke="#ccc"/>'
            f'<text x="{PL}" y="{H-8}" font-size="11" fill="#555">0</text>'
            f'<text x="{W-PR}" y="{H-8}" font-size="11" fill="#555" text-anchor="end">'
            f'{int(x_hi):,} steps</text>'
            f'<text x="{PL-6}" y="{Y(y_hi)+10:.1f}" font-size="11" fill="#555" '
            f'text-anchor="end">{y_hi:.0f}</text>'
            f'<text x="{PL-6}" y="{Y(y_lo):.1f}" font-size="11" fill="#555" '
            f'text-anchor="end">{y_lo:.0f}</text>'
            f'<text x="{PL}" y="{H-PB+22}" font-size="11" fill="#555">'
            f'x: cumulative env steps &#183; y: 100-episode rolling mean of {y_name}</text>')
    svg = (f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" '
           f'style="background:#fff;font-family:sans-serif">'
           + axes + "".join(labels_html) + "".join(lines) + "</svg>")
    cap = (f'<p style="font-family:sans-serif;font-size:12px;color:#444;max-width:820px">'
           f'{caption}</p>') if caption else ""
    with open(out_path, "w") as f:
        f.write(f"<title>{' vs '.join(order)} — {y_name}</title>{svg}{cap}")


if __name__ == "__main__":
    main()
