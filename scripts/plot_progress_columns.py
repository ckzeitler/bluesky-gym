"""
Training-time curves for arbitrary SB3 ``progress.csv`` columns.

``plot_training_curves.py`` covers episode **reward** from ``monitor.csv`` / stdout and
is the tool for seed-vs-seed comparisons. It does not read ``progress.csv``, so the
``arcmask/*`` counters WSA_SPEC §7 and §2c.8 emit — latched fraction, correction
magnitude, traffic blocked fraction, yields, misses — had no plotter at all. This is
that plotter: one panel per column, a shared x axis in env steps, standalone HTML with
no external dependencies (the same constraint the rest of this repo's charts work
under, and the reason they are hand-rolled SVG).

Numbers as well as pictures, in ``TESTING.md``'s required form: start,
penultimate-20 %, and last-20 % mean ± std per column, never a single terminal value.
Reading the counters' *trend* is the whole point — a mask fraction that falls over
training says the policy is learning to pre-empt the constraint, and a single endpoint
cannot say that.

Run:
    python -m scripts.plot_progress_columns \\
        --progress logs/sac_arcmask_traffic_wsa_traffic_s2_seed0/progress.csv \\
        --columns "arcmask/latched_frac,arcmask/traffic_blocked_frac" \\
        --out docs/competition/s2_counters.html
"""
import argparse
import csv
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np

X_COL = "time/total_timesteps"
_PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]


def load(path, columns):
    """Return {column: (xs, ys)}, skipping rows where the column is blank.

    SB3 writes a union header and leaves a cell empty whenever a key was not
    recorded on that dump, so a naive float() over the column raises on exactly
    the runs that logged more than one callback's keys.
    """
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit(f"{path} is empty")
    missing = [c for c in columns if c not in rows[0]]
    if missing:
        raise SystemExit(f"{path} has no column(s) {missing}; available: "
                         f"{sorted(k for k in rows[0] if k.startswith('arcmask/'))}")
    out = {}
    for c in columns:
        pts = [(float(r[X_COL]), float(r[c])) for r in rows
               if r.get(X_COL) and r.get(c) not in (None, "")]
        out[c] = (np.array([p[0] for p in pts]), np.array([p[1] for p in pts]))
    return out


def summarise(name, xs, ys, tail_frac=0.2):
    """The TESTING.md reporting form. The pretail->tail delta is what separates a
    converged counter from one still moving at cutoff."""
    n = len(ys)
    if n == 0:
        print(f"  {name}: no data")
        return
    tail = ys[int(n * (1 - tail_frac)):]
    pre = ys[int(n * (1 - 2 * tail_frac)):int(n * (1 - tail_frac))]
    pre_m = float(pre.mean()) if len(pre) else float("nan")
    print(f"  {name}: start={ys[0]:+.4f}  penultimate-20%={pre_m:+.4f}  "
          f"last-20%={tail.mean():+.4f} ± {tail.std():.4f}  "
          f"(Δ={tail.mean() - pre_m:+.4f}, n={n}, x_max={xs[-1]:,.0f})")


def _panel(ax_y, height, xs, ys, color, x_hi, label, W, PL, PR, marker=False):
    lo, hi = float(np.min(ys)), float(np.max(ys))
    pad = (hi - lo) * 0.08 or (abs(hi) * 0.08 or 1.0)
    lo, hi = lo - pad, hi + pad
    pw = W - PL - PR

    def X(v):
        return PL + (v / x_hi if x_hi else 0.0) * pw

    def Y(v):
        return ax_y + (1 - (v - lo) / (hi - lo)) * height

    step = max(1, len(xs) // 500)
    poly = " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in zip(xs[::step], ys[::step]))
    dots = ""
    if marker:
        dots = "".join(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="3" fill="{color}"/>'
                       f'<text x="{X(x):.1f}" y="{Y(y) - 6:.1f}" font-size="9" '
                       f'fill="{color}" text-anchor="middle">{y:.3g}</text>'
                       for x, y in zip(xs, ys))
    return (f'<line x1="{PL}" y1="{ax_y + height:.1f}" x2="{W - PR}" '
            f'y2="{ax_y + height:.1f}" stroke="#ddd"/>'
            f'<text x="{PL}" y="{ax_y - 4:.1f}" font-size="11" fill="{color}">{label}</text>'
            f'<text x="{PL - 6}" y="{ax_y + 8:.1f}" font-size="9" fill="#888" '
            f'text-anchor="end">{hi:.3g}</text>'
            f'<text x="{PL - 6}" y="{ax_y + height:.1f}" font-size="9" fill="#888" '
            f'text-anchor="end">{lo:.3g}</text>'
            f'<polyline points="{poly}" fill="none" stroke="{color}" stroke-width="1.5"/>'
            + dots)


def write_html(series, out_path, title, marked=()):
    W, PL, PR, PT, PB, PH, GAP = 860, 78, 24, 26, 26, 96, 30
    cols = list(series)
    H = PT + len(cols) * (PH + GAP) + PB
    x_hi = max((xs[-1] for xs, _ in series.values() if len(xs)), default=1.0)
    body = []
    for i, c in enumerate(cols):
        xs, ys = series[c]
        if not len(xs):
            continue
        body.append(_panel(PT + i * (PH + GAP) + 14, PH, xs, ys,
                           _PALETTE[i % len(_PALETTE)], x_hi, c, W, PL, PR,
                           marker=c in (marked or ())))
    body.append(f'<text x="{W - PR}" y="{H - 8}" font-size="10" fill="#888" '
                f'text-anchor="end">env steps -> {x_hi:,.0f}</text>')
    svg = (f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" '
           f'style="background:#fff;font-family:sans-serif">' + "".join(body) + "</svg>")
    with open(out_path, "w") as fh:
        fh.write(f"<title>{title}</title><h3>{title}</h3>{svg}")
    print(f"[plot] wrote {out_path}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--progress", required=True, help="path to an SB3 progress.csv")
    p.add_argument("--columns", required=True, help="comma-separated column names")
    p.add_argument("--out", default="", help="optional standalone HTML path")
    p.add_argument("--title", default="")
    p.add_argument("--points", action="append", default=[],
                   help='repeatable extra panel from a sparse CSV of held-out '
                        'measurements: "label=<name>,csv=<path>,x=<col>,y=<col>". Drawn '
                        'with markers as well as a line, because these are a handful of '
                        'evaluations rather than a dense series and the distinction '
                        'matters when reading them. TESTING.md requires the scored '
                        'metric checkpointed during training alongside the shaping '
                        'reward; this is how it gets onto the same x axis.')
    args = p.parse_args()

    columns = [c.strip() for c in args.columns.split(",") if c.strip()]
    series = load(args.progress, columns)
    marked = set()
    for spec in args.points:
        kv = dict(part.split("=", 1) for part in spec.split(",") if "=" in part)
        for k in ("label", "csv", "x", "y"):
            if k not in kv:
                raise SystemExit(f"--points entry missing {k}=: {spec!r}")
        with open(kv["csv"]) as fh:
            pts = [(float(r[kv["x"]]), float(r[kv["y"]])) for r in csv.DictReader(fh)]
        pts.sort()
        series[kv["label"]] = (np.array([p[0] for p in pts]), np.array([p[1] for p in pts]))
        columns.append(kv["label"])
        marked.add(kv["label"])
    title = args.title or os.path.basename(os.path.dirname(args.progress))
    print(f"{title}  ({args.progress})")
    for c in columns:
        summarise(c, *series[c])
    if args.out:
        write_html(series, args.out, title, marked)


if __name__ == "__main__":
    main()
