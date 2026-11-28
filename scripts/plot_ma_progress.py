"""
``MA_PORT_ORDER.md`` §4.3: the live view the E2 stop ruling is made from.

Reads ``logs/<tag>/ma_metrics.csv`` -- one row per *real* episode, written by
``scripts/ma_metrics_callback.py`` -- and renders reward plus the four scored metric
groups against **real env steps**, which is the unit ``T_budget_MA`` must be recorded in.
Numbers are printed in ``TESTING.md``'s required form (start, penultimate-20 %,
last-20 % mean ± std, and the delta between the last two), never a single terminal value:
the stop decision is about whether the curves are still moving, and an endpoint cannot
say that.

``plot_progress_columns.py`` is the general SB3 ``progress.csv`` plotter and is still the
tool for the ``train/*`` traces (``ent_coef``, ``critic_loss``). It is not reused here for
two reasons: its x axis is ``time/total_timesteps``, which on this track is the
``n_agents``-inflated SB3 count rather than env steps, and the metrics it would plot are
the windowed means SB3 dumps on its own cadence rather than the per-episode rows. Its
rendering helpers *are* reused, so there is one SVG implementation, not two.

Both step counters are printed in the header, so a stop ruling can be quoted in either
unit without arithmetic at the moment of deciding.

Run (from repo root, safe to run while training):
    python -m scripts.plot_ma_progress --log-dir logs/ma_sac_arcmask_pohull_geo6_seed0
    python -m scripts.plot_ma_progress --log-dir logs/... --out docs/competition/e2.html
"""
import argparse
import csv
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np

from scripts.plot_progress_columns import summarise

#: The stop-ruling panel set: the shaped reward the learner optimises, the task metric,
#: the three scored occupancy costs and their sum, and success-conditioned flight time.
#: Everything here is an agent-set total or a per-agent mean over one real episode.
DEFAULT_COLUMNS = (
    "total_reward_mean",
    "goal_pct",
    "safety_cost_total",
    "intrusion_time_total",
    "time_in_restricted_area_total",
    "time_outside_sector_total",
    "flight_time_success_mean",
)

#: Diagnostics that say *why* a curve moved, on the same x axis.
DIAG_COLUMNS = (
    "latched_frac", "traffic_blocked_frac", "traffic_yield_frac",
    "geo_offdomain_frac", "route_snap_frac", "vanish_frac",
)

X_COL = "env_steps"

#: Cost columns: zero-inflated, so `zero_frac` (share of episodes at exactly zero) is
#: meaningful for these and meaningless for goal completion or flight time.
COST_COLUMNS = ("safety_cost_total", "intrusion_time_total",
                "time_in_restricted_area_total", "time_outside_sector_total")

#: Reference levels drawn on the panels where they mean something, so a curve can be read
#: against what it has to beat rather than against itself. Values are per agent-set, the
#: unit `ma_metrics.csv` records, and come from MA_PORT_RESULTS.md §3.3 / §4 (dev-2024,
#: 1000 episodes). The two floors are not ordered -- neutral is the floor on goal, random
#: the floor on cost -- so both are shown.
REFERENCE = {
    "goal_pct": [("neutral floor", 18.42), ("random floor", 6.00),
                 ("zero-shot transfer", 97.79)],
    "safety_cost_total": [("neutral floor", 978.71), ("random floor", 427.90),
                          ("zero-shot transfer", 49.62)],
}

#: Checkpoint cadence in real env steps, for the tick marks along the x axis.
CKPT_EVERY = 25_000


def load(path, columns, smooth, stat="mean", clean_only=False):
    """Series per column, optionally restricted to structurally solvable scenarios.

    ``clean_only`` drops every episode in which at least one aircraft's start is not in a
    flyable component containing its own goal (`geo_disconnected`). Those episodes are not a
    property of the policy: the scenario generator's relaxed placement fallback can put a
    goal inside an obstacle, and the arc-mask will not cross one. Measured over this run,
    4.6 % of episodes carry 34.7 % of all safety cost, so leaving them in makes the mean a
    statistic of the scenario draw rather than of the policy -- see MA_PORT_RESULTS.md §3.5.

    ``stat="median"`` is the other half of the same problem: with ~70 % of episodes at
    exactly zero cost and a heavy tail, the windowed *mean* describes no episode that occurs,
    and its variance swamps any trend. The median tracks the ordinary episode.
    """
    with open(path) as fh:
        rows = [r for r in csv.DictReader(fh)]
    if not rows:
        raise SystemExit(f"{path} has no rows yet -- training may not have finished "
                         f"its first episode")
    if clean_only:
        if "geo_disconnected" not in rows[0]:
            raise SystemExit("--clean-only needs the geo_disconnected column "
                             "(present only on the guidance-field tags)")
        kept = [r for r in rows if float(r["geo_disconnected"]) == 0.0]
        if not kept:
            raise SystemExit("--clean-only removed every episode")
        rows = kept
    missing = [c for c in columns if c not in rows[0]]
    if missing:
        raise SystemExit(f"{path} has no column(s) {missing}; available: "
                         f"{sorted(rows[0])}")
    out = {}
    for c in columns:
        pts = [(float(r[X_COL]), float(r[c])) for r in rows
               if r.get(X_COL) and r.get(c) not in (None, "")
               and np.isfinite(float(r[c]))]
        if not pts:
            continue        # e.g. flight_time_success_mean before the first success
        xs = np.array([p[0] for p in pts], dtype=np.float64)
        ys = np.array([p[1] for p in pts], dtype=np.float64)
        if smooth > 1 and len(ys) >= smooth:
            # Trailing window, not centred: this is watched live, and a centred window
            # would leave the most recent points -- the ones the stop ruling is about --
            # unplotted or drawn on a different basis from the rest.
            if stat == "median":
                ys = np.array([np.median(ys[i - smooth + 1:i + 1])
                               for i in range(smooth - 1, len(ys))])
            elif stat == "p90":
                ys = np.array([np.percentile(ys[i - smooth + 1:i + 1], 90)
                               for i in range(smooth - 1, len(ys))])
            elif stat == "zero_frac":
                ys = np.array([float((ys[i - smooth + 1:i + 1] == 0).mean())
                               for i in range(smooth - 1, len(ys))])
            else:
                ys = np.convolve(ys, np.ones(smooth) / smooth, mode="valid")
            xs = xs[smooth - 1:]
        out[c] = (xs, ys)
    return out, rows


PALETTE = {"raw": "var(--raw)", "mean": "var(--accent)"}


def _fmt(v):
    a = abs(v)
    if a >= 1000: return f"{v:,.0f}"
    if a >= 10:   return f"{v:.1f}"
    if a >= 1:    return f"{v:.2f}"
    return f"{v:.3f}"


def _panel(col, raw_xy, mean_xy, x_hi, W, PH, PL, PR):
    """One metric over training: every episode faintly, the trailing mean on top."""
    xs_r, ys_r = raw_xy
    xs_m, ys_m = mean_xy if mean_xy else (xs_r, ys_r)
    refs = REFERENCE.get(col, [])
    allv = list(ys_r) + [v for _, v in refs]
    lo, hi = float(min(allv)), float(max(allv))
    if hi == lo: hi = lo + 1.0
    pad = (hi - lo) * 0.10
    lo, hi = lo - pad, hi + pad
    pw = W - PL - PR
    X = lambda v: PL + (v / x_hi if x_hi else 0.0) * pw
    Y = lambda v: PH - (v - lo) / (hi - lo) * PH

    out = []
    # reference levels first, so data draws over them
    for name, v in refs:
        if not (lo <= v <= hi):
            continue
        out.append(f'<line class="ref" x1="{PL}" y1="{Y(v):.1f}" x2="{W-PR}" y2="{Y(v):.1f}"/>')
        out.append(f'<text class="reflabel" x="{W-PR-3}" y="{Y(v)-3:.1f}">{name} {_fmt(v)}</text>')
    # checkpoint ticks
    k = CKPT_EVERY
    while k <= x_hi:
        out.append(f'<line class="ckpt" x1="{X(k):.1f}" y1="0" x2="{X(k):.1f}" y2="{PH}"/>')
        k += CKPT_EVERY
    # axis frame
    out.append(f'<line class="axis" x1="{PL}" y1="{PH}" x2="{W-PR}" y2="{PH}"/>')
    out.append(f'<text class="tick" x="{PL-6}" y="9" text-anchor="end">{_fmt(hi)}</text>')
    out.append(f'<text class="tick" x="{PL-6}" y="{PH:.0f}" text-anchor="end">{_fmt(lo)}</text>')
    # every episode, then the trailing mean
    if len(xs_r) > 1:
        pts = " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in zip(xs_r, ys_r))
        out.append(f'<polyline class="raw" points="{pts}"/>')
    if len(xs_m) > 1:
        pts = " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in zip(xs_m, ys_m))
        out.append(f'<polyline class="mean" points="{pts}"/>')
        lx, ly = X(xs_m[-1]), Y(ys_m[-1])
        out.append(f'<circle class="endpt" cx="{lx:.1f}" cy="{ly:.1f}" r="3"/>')
        out.append(f'<text class="endval" x="{min(lx+7, W-PR-2):.1f}" y="{ly-6:.1f}">'
                   f'{_fmt(ys_m[-1])}</text>')
    return "".join(out)


def render(blocks, out_path, title, rows, smooth):
    """Standalone, self-contained progress page. Snapshot, not live: re-run to refresh."""
    W, PH, PL, PR = 900, 150, 74, 116
    x_hi = max((xs[-1] for _, _, _, r in blocks for xs, _ in r.values() if len(xs)),
               default=1.0)
    last = rows[-1]
    sections = []
    for heading, note, series, raw in blocks:
        panels = []
        for col in series:
            if col not in raw:
                continue
            body = _panel(col, raw[col], series.get(col), x_hi, W, PH, PL, PR)
            n = len(raw[col][0])
            panels.append(f'''<figure class="panel">
  <figcaption>{col}<span class="n">{n} episodes</span></figcaption>
  <svg viewBox="0 0 {W} {PH+14}" preserveAspectRatio="none" role="img"
       aria-label="{col} over training">{body}</svg>
</figure>''')
        if not panels:
            continue
        sections.append(f'''<section>
  <h2>{heading}</h2><p class="note">{note}</p>
  {"".join(panels)}
</section>''')
    panels = sections

    ticks = "".join(f'<span>{v:,.0f}</span>' for v in
                    (0, x_hi*0.25, x_hi*0.5, x_hi*0.75, x_hi))
    open(out_path, "w").write(f'''<title>Geo6 Training Curves</title>
<style>
:root {{ --ground:#F4F6F8; --surface:#FFFFFF; --ink:#111A22; --ink2:#54626E;
  --ink3:#8494A1; --rule:#E1E6EB; --accent:#1D4ED8; --raw:#9DB0C2; --ckpt:#EDF1F4;
  --mono: ui-monospace,"SF Mono",SFMono-Regular,Menlo,Consolas,monospace;
  --sans: ui-sans-serif,-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{
  --ground:#0D131A; --surface:#151E27; --ink:#E7EEF4; --ink2:#9FAEBC; --ink3:#6C7B8A;
  --rule:#25303C; --accent:#60A5FA; --raw:#42586B; --ckpt:#1B242E; }} }}
:root[data-theme="dark"] {{ --ground:#0D131A; --surface:#151E27; --ink:#E7EEF4;
  --ink2:#9FAEBC; --ink3:#6C7B8A; --rule:#25303C; --accent:#60A5FA; --raw:#42586B;
  --ckpt:#1B242E; }}
* {{ box-sizing:border-box; }}
body {{ background:var(--ground); color:var(--ink); font-family:var(--sans);
  margin:0; padding:clamp(1.5rem,4vw,3rem); line-height:1.6; }}
.wrap {{ max-width:1020px; margin:0 auto; display:flex; flex-direction:column; gap:2rem; }}
h1 {{ font-family:var(--mono); font-size:1.25rem; font-weight:600; margin:0 0 .4rem;
  letter-spacing:-.01em; }}
.sub {{ font-family:var(--mono); font-size:.72rem; color:var(--ink3); margin:0;
  letter-spacing:.04em; }}
p {{ color:var(--ink2); max-width:66ch; }}
.legend {{ display:flex; flex-wrap:wrap; gap:1.4rem; font-family:var(--mono);
  font-size:.68rem; color:var(--ink2); letter-spacing:.04em; }}
.legend span {{ display:inline-flex; align-items:center; gap:.45rem; }}
.sw {{ width:20px; height:0; border-top-width:2px; border-top-style:solid; }}
.panel {{ margin:0; background:var(--surface); border:1px solid var(--rule);
  border-radius:3px; padding:.7rem .8rem .5rem; }}
.panel svg {{ width:100%; height:auto; display:block; overflow:visible; }}
figcaption {{ font-family:var(--mono); font-size:.72rem; letter-spacing:.06em;
  color:var(--ink); margin-bottom:.3rem; display:flex; justify-content:space-between; }}
.n {{ color:var(--ink3); font-size:.66rem; }}
.grid {{ display:flex; flex-direction:column; gap:1rem; }}
h2 {{ font-family:var(--mono); font-size:.9rem; font-weight:600; letter-spacing:.03em;
  margin:0 0 .25rem; }}
.note {{ font-size:.84rem; margin:0 0 .9rem; }}
section {{ display:flex; flex-direction:column; }}
.xaxis {{ display:flex; justify-content:space-between; font-family:var(--mono);
  font-size:.65rem; color:var(--ink3); padding:0 116px 0 74px; }}
.raw {{ fill:none; stroke:var(--raw); stroke-width:1; opacity:.9; }}
.mean {{ fill:none; stroke:var(--accent); stroke-width:2; stroke-linejoin:round; }}
.endpt {{ fill:var(--accent); }}
.endval {{ fill:var(--accent); font-family:var(--mono); font-size:10px; font-weight:600; }}
.ref {{ stroke:var(--ink3); stroke-width:1; stroke-dasharray:3 3; opacity:.65; }}
.reflabel {{ fill:var(--ink3); font-family:var(--mono); font-size:9px; text-anchor:end; }}
.ckpt {{ stroke:var(--ckpt); stroke-width:1; }}
.axis {{ stroke:var(--rule); stroke-width:1; }}
.tick {{ fill:var(--ink3); font-family:var(--mono); font-size:9px; }}
footer {{ border-top:1px solid var(--rule); padding-top:1.2rem; font-size:.82rem;
  color:var(--ink3); max-width:74ch; }}
code {{ font-family:var(--mono); font-size:.86em; }}
</style>
<div class="wrap">
<header>
  <h1>{title}</h1>
  <p class="sub">snapshot at {int(float(last["env_steps"])):,} real env steps
   &middot; {int(float(last["sb3_steps"])):,} learner steps
   &middot; {len(rows)} episodes &middot; {last["n_agents"]} agents</p>
</header>
<p>Every episode is drawn faintly; the heavy line is a {smooth}-episode trailing statistic.
Dashed levels are the dev-2024 references a curve has to beat. Faint verticals are checkpoint
boundaries, every {CKPT_EVERY:,} env steps. <strong>Read whether a curve is still
moving</strong>, not where it ends.</p>
<p>Three views, because the safety metrics are zero-inflated: about seven episodes in ten
cost exactly nothing, and a small scenario-driven tail carries most of the total. A windowed
mean over that shape is largely a statistic of the tail.</p>
<div class="legend">
  <span><span class="sw" style="border-color:var(--raw)"></span>per episode</span>
  <span><span class="sw" style="border-color:var(--accent)"></span>{smooth}-episode trailing statistic</span>
  <span><span class="sw" style="border-color:var(--ink3);border-top-style:dashed"></span>reference level</span>
</div>
{"".join(panels)}
<div class="xaxis">{ticks}</div>
<footer><strong>Reference levels are computed over all episodes, including the
structurally unsolvable ones the solvable-only view excludes, so they sit slightly high
against those curves.</strong><br><br>Static snapshot — regenerate to refresh:<br>
<code>python -m scripts.plot_ma_progress --log-dir logs/{title} --smooth {smooth} --diagnostics --out &lt;path&gt;</code><br><br>
These are the <em>exploring</em> policy on <em>training</em> scenarios, not a deterministic
dev-seed evaluation: they show trend direction, not a number comparable to the evaluation
CSVs. Safety costs are summed over the ten aircraft; the reference levels are in the same
unit.</footer>
</div>''')
    print(f"[plot] wrote {out_path}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--log-dir", required=True,
                   help="a run's log directory (containing ma_metrics.csv)")
    p.add_argument("--csv", default="", help="override the CSV path directly")
    p.add_argument("--columns", default="",
                   help="comma-separated column override (default: the stop-ruling set)")
    p.add_argument("--diagnostics", action="store_true",
                   help="append the mask/guidance diagnostic panels")
    p.add_argument("--smooth", type=int, default=20,
                   help="trailing window in real episodes (1 disables)")
    p.add_argument("--stat", default="mean",
                   choices=["mean", "median", "p90", "zero_frac"],
                   help="statistic over the trailing window. `median` is the honest "
                        "default for the safety metrics: ~70 %% of episodes cost exactly "
                        "zero and the tail is heavy, so the windowed mean describes no "
                        "episode that occurs and its variance hides any trend. `median` is 0 for "
                        "these metrics at any useful window, so it shows the typical "
                        "episode is clean but cannot show a trend; `p90` tracks the bad "
                        "tail and `zero_frac` the share of perfect episodes -- those two "
                        "are the ones that move.")
    p.add_argument("--clean-only", action="store_true",
                   help="drop episodes containing an aircraft whose goal is walled off "
                        "from its start (geo_disconnected). Those are a property of the "
                        "scenario draw, not the policy -- 4.6 %% of episodes carried "
                        "34.7 %% of all safety cost in the first run. See "
                        "MA_PORT_RESULTS.md §3.5.")
    p.add_argument("--out", default="", help="optional standalone HTML path")
    args = p.parse_args()

    path = args.csv or os.path.join(args.log_dir, "ma_metrics.csv")
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found")
    columns = ([c.strip() for c in args.columns.split(",") if c.strip()]
               or list(DEFAULT_COLUMNS) + (list(DIAG_COLUMNS) if args.diagnostics else []))
    series, rows = load(path, columns, args.smooth, args.stat, args.clean_only)
    raw, _ = load(path, columns, 1, args.stat, args.clean_only)

    title = os.path.basename(os.path.abspath(args.log_dir.rstrip("/")))
    last = rows[-1]
    print(f"{title}  ({path})")
    print(f"  {len(rows)} real episodes | env_steps={int(float(last['env_steps'])):,} "
          f"| sb3_steps={int(float(last['sb3_steps'])):,} "
          f"| n_agents={last['n_agents']} | trailing {args.stat} over {args.smooth} "
          f"episodes{' | solvable scenarios only' if args.clean_only else ''}")
    for c in columns:
        if c in series:
            summarise(c, *series[c])
        else:
            print(f"  {c}: no finite data yet")
    if args.out:
        # The page always carries the three views MA_UTD_ORDER.md §3.1 requires, whatever
        # the stdout flags asked for: the mean over everything, the mean over solvable
        # scenarios, and the share of zero-cost episodes -- the channel the first run's
        # post-mortem found sensitive and which was missing while it mattered.
        blocks = []
        for heading, note, st, clean, cols in (
            ("All episodes — trailing mean",
             "Every episode, including the structurally unsolvable ones. This is the view "
             "the first run was watched on.", "mean", False, columns),
            ("Solvable scenarios only — trailing mean",
             "Episodes containing an aircraft whose goal is walled off from its start are "
             "dropped. Those are a property of the scenario draw, not the policy.",
             "mean", True, columns),
            ("Share of zero-cost episodes — solvable scenarios",
             "The fraction of episodes costing exactly nothing. For a zero-inflated metric "
             "this moves when the mean cannot: on the first run it rose 0.375 to 0.770 "
             "while the mean read flat.", "zero_frac", True,
             [c for c in columns if c in COST_COLUMNS]),
        ):
            if not cols:
                continue
            try:
                se, _ = load(path, cols, args.smooth, st, clean)
                rw, _ = load(path, cols, 1, st, clean)
            except SystemExit:
                continue
            blocks.append((heading, note, se, rw))
        render(blocks, args.out, title, rows, args.smooth)


if __name__ == "__main__":
    main()
