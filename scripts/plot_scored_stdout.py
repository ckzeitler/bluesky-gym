"""
Scored-metric training curves parsed from SB3 stdout logs.

`plot_training_curves.py` covers episode **reward** and `plot_progress_columns.py` covers
`progress.csv` columns. Neither serves the case this exists for: comparing two arms on the
**scored competition metrics** during training, when at least one of them logged only to
stdout. `train_competition_sa.py` configures no CSV logger output, so its runs have a
`monitor.csv` (reward) and no `progress.csv` at all -- the `CompetitionMetricsCallback`
values reach disk only inside SB3's periodic stdout table.

That callback is what TESTING.md's Reporting standard rule 5 asks for (the scored metric
logged during training, not only the shaping proxy), so it needs a plotter, and rule 4 needs
the picture rather than an endpoint table.

Numbers in TESTING.md's required form -- start, penultimate-20 %, last-20 % mean +/- std --
never a single terminal value. Standalone hand-rolled SVG, no external dependencies, same
constraint as every other chart in this repo.

Run:
    python -m scripts.plot_scored_stdout \\
        --series "label=SAC,stdout=logs/geo6_train.log" \\
        --series "label=PPO,stdout=logs/ppo_geo6_train.log" \\
        --metrics goal_pct,intrusion_time,time_in_restricted_area,time_outside_sector \\
        --out docs/competition/ppo_geo6_scored_curves.html
"""
import argparse
import os
import re
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np

_PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]
_ROW = re.compile(r"\|\s+(\w+)\s+\|\s+([-\d.e+]+)\s+\|")


def load(path, metrics):
    """Return (steps, {metric: values}) from SB3's periodic table dumps.

    Tables are separated by SB3's dashed rule; a block counts only if it carries both the
    step counter and at least one requested metric, which skips the partial dumps SB3
    emits before the first rollout completes.
    """
    blocks, out = open(path).read().split("-" * 45), []
    for b in blocks:
        d = {k: float(v) for k, v in _ROW.findall(b)}
        if "total_timesteps" in d and any(m in d for m in metrics):
            out.append(d)
    if not out:
        raise SystemExit(f"no parseable metric tables in {path}")
    steps = np.array([r["total_timesteps"] for r in out])
    return steps, {m: np.array([r.get(m, np.nan) for r in out]) for m in metrics}


def stats(xs, ys):
    """start / penultimate-20 % / last-20 % of the run, by step fraction not row count."""
    lo, hi = xs.min(), xs.max()
    pen = (xs >= lo + 0.6 * (hi - lo)) & (xs < lo + 0.8 * (hi - lo))
    last = xs >= lo + 0.8 * (hi - lo)
    return ys[0], np.nanmean(ys[pen]), np.nanmean(ys[last]), np.nanstd(ys[last])


def panel(x0, y0, w, h, title, series, xmax):
    """One metric panel as SVG, autoscaled over every series in it."""
    vals = np.concatenate([ys for _, _, ys in series])
    ymin, ymax = float(np.nanmin(vals)), float(np.nanmax(vals))
    if ymax - ymin < 1e-9:
        ymax = ymin + 1.0
    sx = lambda v: x0 + w * v / xmax
    sy = lambda v: y0 + h - h * (v - ymin) / (ymax - ymin)
    out = [f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="none" stroke="#ddd"/>',
           f'<text x="{x0}" y="{y0 - 6}" font-size="13" font-weight="600">{title}</text>',
           f'<text x="{x0 - 6}" y="{y0 + 10}" font-size="10" fill="#666" '
           f'text-anchor="end">{ymax:.1f}</text>',
           f'<text x="{x0 - 6}" y="{y0 + h}" font-size="10" fill="#666" '
           f'text-anchor="end">{ymin:.1f}</text>']
    for i, (label, xs, ys) in enumerate(series):
        pts = " ".join(f"{sx(x):.1f},{sy(v):.1f}" for x, v in zip(xs, ys) if np.isfinite(v))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{_PALETTE[i % 5]}" '
                   f'stroke-width="1.4" opacity="0.9"/>')
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--series", action="append", required=True,
                   help='repeatable: "label=<name>,stdout=<path>"')
    p.add_argument("--metrics", required=True, help="comma-separated train_metrics keys")
    p.add_argument("--out", default="", help="standalone HTML path")
    p.add_argument("--title", default="scored metrics during training")
    args = p.parse_args()

    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    loaded = []
    for spec in args.series:
        kv = dict(part.split("=", 1) for part in spec.split(",") if "=" in part)
        for k in ("label", "stdout"):
            if k not in kv:
                raise SystemExit(f"--series entry missing {k}=: {spec!r}")
        loaded.append((kv["label"], *load(kv["stdout"], metrics)))

    for m in metrics:
        print(f"\n{m}")
        for label, xs, ys in loaded:
            s, pen, last, sd = stats(xs, ys[m])
            print(f"  {label:<16} start={s:9.2f}  penultimate-20%={pen:9.2f}  "
                  f"last-20%={last:9.2f} ± {sd:.2f}  (n={len(xs)})")

    if not args.out:
        return
    xmax = max(xs.max() for _, xs, _ in loaded)
    W, H, PW, PH, PAD = 900, 300, 380, 180, 60
    body = [f'<title>{args.title}</title>',
            f'<svg viewBox="0 0 {W} {H * ((len(metrics) + 1) // 2)}" '
            f'xmlns="http://www.w3.org/2000/svg" '
            f'style="background:#fff;font-family:sans-serif">']
    for i, (label, _, _) in enumerate(loaded):
        body.append(f'<rect x="{60 + i * 130}" y="8" width="10" height="10" '
                    f'fill="{_PALETTE[i % 5]}"/>'
                    f'<text x="{75 + i * 130}" y="17" font-size="12">{label}</text>')
    for i, m in enumerate(metrics):
        x0 = PAD + (i % 2) * (PW + PAD)
        y0 = 50 + (i // 2) * H
        body.append(panel(x0, y0, PW, PH, m, [(l, xs, ys[m]) for l, xs, ys in loaded], xmax))
        body.append(f'<text x="{x0 + PW / 2}" y="{y0 + PH + 18}" font-size="10" '
                    f'fill="#666" text-anchor="middle">env steps (0 – {xmax:,.0f})</text>')
    body.append("</svg>")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    open(args.out, "w").write("\n".join(body))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
