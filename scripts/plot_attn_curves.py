"""
Training curves for a two-run comparison: two runs overlaid, one panel per quantity
(`NET_ATTN_RESULTS.md`, TESTING.md Reporting standard rules 4 and 5). Written for the
extractor comparison and named for it; `--a`/`--b` are the general spelling of the same
two arguments and any pair of runs logging the same columns can be passed.

`plot_progress_columns.py` draws one run's columns; this draws the same columns for
two runs on shared axes, which is what a comparison needs. Every panel carries both
arms, so no claim rests on a pair of terminal values.

Per the reporting standard the scored competition metrics are plotted alongside the
shaping reward, not instead of it: the reward is a shaped proxy and the two can
diverge. Both arms log `train_metrics/*` on a 100-episode rolling window from the
same callback, so the series are directly comparable.

Two cautions that belong with every reading of these curves:

* the +/- printed under each panel is the spread **across logged windows**, not a
  standard error -- the 100-episode window is re-logged every dump, so consecutive
  rows are heavily autocorrelated and no significance test follows from it;
* these are training scenarios under a stochastic policy on unpaired streams. The
  comparison of record is the paired dev-2024 evaluation (`analyze_attn.py`).

Run (from repo root):
    python -m scripts.plot_attn_curves \\
        --flat logs/sac_arcmask_pohull_wsa_pohull_seed0/progress.csv \\
        --attn logs/sac_arcmask_pohull_wsa_attn_seed0/progress.csv \\
        --out docs/competition/attn_training_curves.html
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
PANELS = [
    ("rollout/ep_rew_mean", "episode reward (shaping proxy)"),
    ("train_metrics/intrusion_time", "intrusion_time (scored)"),
    ("train_metrics/time_in_restricted_area", "time_in_restricted_area (scored)"),
    ("train_metrics/time_outside_sector", "time_outside_sector (scored)"),
    ("train_metrics/goal_pct", "goal_pct (scored)"),
    ("train/critic_loss", "critic loss"),
    ("train/ent_coef", "entropy coefficient"),
]
_PALETTE = ["#2a78d6", "#eb6834"]


def load(path, columns):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    out = {}
    for c in columns:
        xs, ys = [], []
        for r in rows:
            # SB3 writes a union header and blanks any key not recorded on a dump,
            # so a naive float() raises on exactly the runs with several callbacks.
            if r.get(c) not in (None, "") and r.get(X_COL) not in (None, ""):
                xs.append(float(r[X_COL])); ys.append(float(r[c]))
        out[c] = (np.array(xs), np.array(ys))
    return out


def window_stats(xs, ys, lo_frac, hi_frac, x_max):
    m = (xs >= lo_frac * x_max) & (xs <= hi_frac * x_max)
    return (ys[m].mean(), ys[m].std(), int(m.sum())) if m.sum() else (float("nan"),) * 2 + (0,)


def write_html(series, out_path, labels, x_max, title, panels=None):
    W, PH, PL, PR, PT, PB = 900, 150, 68, 24, 26, 26
    pw = W - PL - PR
    parts = []
    for i, lab in enumerate(labels):
        parts.append(f'<text x="{PL + i*220}" y="16" fill="{_PALETTE[i]}" '
                     f'font-size="13">{lab}</text>')
    y_off = 30
    for col, name in (panels or PANELS):
        vals = [v for lab in labels for v in series[lab][col][1]]
        if not len(vals):
            continue
        y_lo, y_hi = min(vals), max(vals)
        pad = (y_hi - y_lo) * 0.08 or 1
        y_lo -= pad; y_hi += pad
        def X(v): return PL + v / x_max * pw
        def Y(v): return y_off + PT + (1 - (v - y_lo) / (y_hi - y_lo)) * (PH - PT - PB)
        parts.append(f'<text x="{PL}" y="{y_off + 16}" font-size="12" fill="#333">'
                     f'{name}</text>')
        parts.append(f'<line x1="{PL}" y1="{Y(y_lo):.1f}" x2="{W-PR}" '
                     f'y2="{Y(y_lo):.1f}" stroke="#ddd"/>')
        for v in (y_lo, (y_lo + y_hi) / 2, y_hi):
            parts.append(f'<text x="{PL-6}" y="{Y(v)+4:.1f}" font-size="9" fill="#888" '
                         f'text-anchor="end">{v:.3g}</text>')
        for i, lab in enumerate(labels):
            xs, ys = series[lab][col]
            if not len(xs):
                continue
            step = max(1, len(xs) // 500)
            pts = " ".join(f"{X(x):.1f},{Y(y):.1f}"
                           for x, y in zip(xs[::step], ys[::step]))
            parts.append(f'<polyline points="{pts}" fill="none" '
                         f'stroke="{_PALETTE[i]}" stroke-width="1.4" opacity="0.8"/>')
        y_off += PH
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        parts.append(f'<text x="{PL + frac*pw:.1f}" y="{y_off + 14}" font-size="10" '
                     f'fill="#666" text-anchor="middle">{frac*x_max/1e6:.2f}M</text>')
    parts.append(f'<text x="{PL + pw/2}" y="{y_off + 30}" font-size="11" fill="#333" '
                 f'text-anchor="middle">environment steps</text>')
    svg = (f'<svg viewBox="0 0 {W} {y_off + 40}" xmlns="http://www.w3.org/2000/svg" '
           f'style="background:#fff;font-family:sans-serif">' + "".join(parts) + "</svg>")
    with open(out_path, "w") as f:
        f.write(f"<title>{title}</title>{svg}")
    print(f"\nwrote {out_path}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    # --a/--b are the general form; --flat/--attn are the original names, kept so the
    # command recorded in NET_ATTN_RESULTS.md still runs verbatim. The plotter itself
    # was never extractor-specific -- it overlays two runs' progress.csv columns.
    p.add_argument("--flat", "--a", dest="flat", required=True)
    p.add_argument("--attn", "--b", dest="attn", required=True)
    p.add_argument("--flat-label", "--a-label", dest="flat_label",
                   default="flat extractor")
    p.add_argument("--attn-label", "--b-label", dest="attn_label",
                   default="attention extractor")
    p.add_argument("--out", default="docs/competition/attn_training_curves.html")
    p.add_argument("--panels", default="",
                   help="comma-separated subset of the panel columns to draw "
                        "(default: all of them)")
    p.add_argument("--x-max", type=float, default=1_000_000,
                   help="clip both runs to a common budget; the flat arm is the "
                        "1M-step wsa_pohull run, so this is 1e6 by default")
    args = p.parse_args()

    panels = PANELS
    if args.panels:
        wanted = [c.strip() for c in args.panels.split(",") if c.strip()]
        missing = [c for c in wanted if c not in dict(PANELS)]
        if missing:
            p.error(f"unknown panel column(s): {missing}; choose from {list(dict(PANELS))}")
        panels = [(c, n) for c, n in PANELS if c in wanted]
    cols = [c for c, _ in panels]
    labels = [args.flat_label, args.attn_label]
    series = {}
    for lab, path in zip(labels, (args.flat, args.attn)):
        s = load(path, cols)
        series[lab] = {c: (x[x <= args.x_max], y[x <= args.x_max])
                       for c, (x, y) in s.items()}

    print(f"budget-matched at {args.x_max:.0f} steps\n")
    print(f"{'quantity':<40}{'window':<12}" +
          "".join(f"{l[:22]:>24}" for l in labels))
    print("-" * (52 + 24 * len(labels)))
    for col, name in panels:
        for wname, lo, hi in (("first 20 %", 0.0, 0.2), ("last 20 %", 0.8, 1.0)):
            cells = []
            for lab in labels:
                xs, ys = series[lab][col]
                if not len(xs):
                    cells.append(f"{'-':>24}"); continue
                m, sd, n = window_stats(xs, ys, lo, hi, args.x_max)
                cells.append(f"{m:>15.3f} +/-{sd:>6.2f}")
            print(f"{name:<40}{wname:<12}" + "".join(cells))
    print("\n  +/- is the spread across logged windows, NOT a standard error: the "
          "100-episode\n  window is re-logged every dump, so consecutive rows are "
          "heavily autocorrelated.\n  Training scenarios, stochastic policy, unpaired "
          "streams -- the comparison of\n  record is the paired dev-2024 evaluation.")
    write_html(series, args.out, labels, args.x_max,
               f"{args.flat_label} vs {args.attn_label}", panels=panels)


if __name__ == "__main__":
    main()
