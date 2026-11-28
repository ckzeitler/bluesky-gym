"""``DIAG_SLATE_ORDER.md`` Part 4 -- conflict exposure per learner agent-episode.

The discriminating measurement for ``MA_FROZEN_MIX_ORDER.md`` §7.2. Three training
streams, one definition of exposure:

* **frozen-mix**, learner slots only -- the ``learner_*`` columns the run's telemetry
  already carries (`MA_FROZEN_MIX_ORDER.md` §1: a per-episode learner/frozen slot map
  column, and the per-slot-class metric split behind it). The fallback §4.1 allows -- a
  20-episode instrumented re-rollout -- is therefore not needed, and the channel used is
  recorded in the output header.
* **E2**, all slots (all ten are learners), from the same per-episode telemetry.
* **the single-agent geo6 training stream**, one aircraft against ten non-reactive
  scripted intruders, from its ``progress.csv`` ``train_metrics/*`` block.

Exposure is defined identically on all three: **losses of separation begun, and
aircraft-seconds spent inside 5 NM, per agent-episode.** Two things about that
definition are load-bearing and are printed with the numbers rather than left to the
reader:

1. The multi-agent metric layer charges an A<->B loss of separation to **both** parties
   (`competition.py::_update_metrics`), while the single-agent layer charges ego only.
   One physical encounter therefore scores about twice on the multi-agent side, so the
   two multi-agent arms are inflated relative to the single-agent curriculum they are
   being compared against in reading (b).
2. The multi-agent columns are per-episode; the single-agent ones are the trailing
   100-episode window means SB3 dumps. The windowed curves below are put on a common
   footing by applying the same trailing-100-episode window to the multi-agent rows,
   but the single-agent arm has **no episode-granular dispersion** in its logs, so its
   sigma is the dispersion of a smoothed series and is not comparable to the other two.

The frozen-mix run carries its own noise floor: its five frozen slots fly weights that
never change, so every movement in their curve is scenario draw. It is reported beside
the learner curve for exactly the reason `MA_FROZEN_MIX_ORDER.md` §5.2 used it.

Run (from repo root):
    python -m scripts.diag_exposure --out docs/competition/ma_exposure.html
"""
import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import pandas as pd

#: The single-agent stream's `train_metrics/*` block is a trailing 100-episode window;
#: the multi-agent rows are per episode. Same window on both makes the curves comparable.
WINDOW_EPISODES = 100

FROZENMIX_LOG = "logs/ma_sac_arcmask_pohull_geo6_frozenmix_seed0/ma_metrics.csv"
E2_LOG = "logs/ma_sac_arcmask_pohull_geo6_seed0/ma_metrics.csv"
SA_LOG = "logs/sac_arcmask_pohull_geo6_wsa_geo6_seed0/progress.csv"

_PALETTE = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c8564")


def _boot_mean_ci(y, n=10000, seed=0, alpha=0.05):
    """Percentile bootstrap of the mean over **episodes**.

    Bounds scenario noise inside one run. It is not an across-seed interval and every
    arm here is a single seed, so it never licenses a seed-level claim
    (`scripts/compare_seedstrat.py` exists because that distinction was once missed).
    """
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    if y.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, y.size, size=(n, y.size))
    means = y[idx].mean(axis=1)
    return (float(np.quantile(means, alpha / 2)),
            float(np.quantile(means, 1 - alpha / 2)))


def _trailing(y, w=WINDOW_EPISODES):
    """Trailing-w mean, the single-agent stream's own smoothing, applied to a
    per-episode series. Short prefixes use whatever history exists, as SB3's does."""
    y = np.asarray(y, dtype=float)
    out = np.empty_like(y)
    for i in range(y.size):
        out[i] = np.nanmean(y[max(0, i - w + 1):i + 1])
    return out


class Stream:
    """One training arm's exposure series on a common x axis of real env steps."""

    def __init__(self, name, x, onsets, seconds, pressure, per_episode, note="",
                 flight=None):
        self.name = name
        self.x = np.asarray(x, dtype=float)
        self.onsets = np.asarray(onsets, dtype=float)
        self.seconds = np.asarray(seconds, dtype=float)
        self.pressure = (None if pressure is None
                         else np.asarray(pressure, dtype=float))
        #: Aircraft-seconds actually flown per agent-episode. Aircraft are deleted from
        #: the simulation on goal capture, so an agent that finishes early is exposed for
        #: less time; the rate columns below divide exposure by it so reading (b) is not
        #: an artefact of one track's aircraft simply being airborne longer.
        self.flight = None if flight is None else np.asarray(flight, dtype=float)
        #: True when the rows are one episode each (dispersion is episode-granular).
        self.per_episode = per_episode
        self.note = note

    @property
    def onsets_per_ks(self):
        if self.flight is None:
            return None
        with np.errstate(divide="ignore", invalid="ignore"):
            return 1000.0 * self.onsets / self.flight

    @property
    def seconds_per_ks(self):
        if self.flight is None:
            return None
        with np.errstate(divide="ignore", invalid="ignore"):
            return 1000.0 * self.seconds / self.flight

    def window(self, lo=None, hi=None):
        m = np.ones(self.x.shape, dtype=bool)
        if lo is not None:
            m &= self.x >= lo
        if hi is not None:
            m &= self.x <= hi
        return m

    def summary(self, lo=None, hi=None, tail_frac=0.2, boot_seed=0):
        m = self.window(lo, hi)
        out = {"name": self.name, "n_rows": int(m.sum()),
               "x_lo": float(self.x[m].min()) if m.any() else float("nan"),
               "x_hi": float(self.x[m].max()) if m.any() else float("nan"),
               "per_episode": self.per_episode}
        for key, y in (("onsets", self.onsets), ("seconds", self.seconds),
                       ("pressure", self.pressure),
                       ("onsets_per_ks", self.onsets_per_ks),
                       ("seconds_per_ks", self.seconds_per_ks)):
            if y is None:
                out[key] = None
                continue
            v = y[m]
            v = v[np.isfinite(v)]
            if v.size == 0:
                out[key] = None
                continue
            n = v.size
            tail = v[int(n * (1 - tail_frac)):]
            pre = v[int(n * (1 - 2 * tail_frac)):int(n * (1 - tail_frac))]
            rec = {"mean": float(v.mean()), "sd": float(v.std()),
                   "tail_mean": float(tail.mean()), "tail_sd": float(tail.std()),
                   "pre_mean": float(pre.mean()) if pre.size else float("nan"),
                   "first_mean": float(v[:max(1, n // 5)].mean())}
            rec["delta"] = rec["tail_mean"] - rec["pre_mean"]
            if self.per_episode:
                rec["ci"] = _boot_mean_ci(v, seed=boot_seed)
            else:
                rec["ci"] = None
            out[key] = rec
        return out


def load_ma(path, prefix="", name="", note=""):
    """One multi-agent arm. ``prefix`` selects the slot class: '' is every scored
    aircraft, 'learner_' / 'frozen_' the frozen-mix split."""
    d = pd.read_csv(os.path.join(REPO_ROOT, path))
    ev = f"{prefix}intrusion_events_mean"
    tm = f"{prefix}intrusion_time_mean"
    for c in (ev, tm):
        if c not in d.columns:
            raise KeyError(f"{path} has no column {c!r}")
    # `traffic_blocked_frac` is an episode aggregate over *every* agent's decisions and
    # has no slot-class split, so on the frozen-mix arm it mixes learner and frozen
    # decisions. Carried with that caveat, never as a learner-only quantity.
    pressure = d["traffic_blocked_frac"].to_numpy() if prefix == "" else None
    return Stream(name or path, d["env_steps"].to_numpy(),
                  d[ev].to_numpy(), d[tm].to_numpy(), pressure,
                  per_episode=True, note=note,
                  flight=d[f"{prefix}flight_time_mean"].to_numpy())


def load_sa(path, name="single-agent geo6 (seed 0)", note=""):
    d = pd.read_csv(os.path.join(REPO_ROOT, path))
    keep = d["train_metrics/intrusion_time"].notna()
    d = d[keep]
    return Stream(name, d["time/total_timesteps"].to_numpy(),
                  d["train_metrics/intrusion_events"].to_numpy(),
                  d["train_metrics/intrusion_time"].to_numpy(),
                  d["arcmask/traffic_blocked_frac"].to_numpy(),
                  per_episode=False, note=note,
                  flight=d["train_metrics/flight_time"].to_numpy())


# ------------------------------------------------------------------ rendering
def _overlay(ax_y, height, series, x_hi, label, W, PL, PR, sub=""):
    """One panel, several arms overlaid on a shared y scale."""
    vals = np.concatenate([ys for _, ys, _ in series if len(ys)])
    lo, hi = float(np.min(vals)), float(np.max(vals))
    pad = (hi - lo) * 0.08 or (abs(hi) * 0.08 or 1.0)
    lo, hi = lo - pad, hi + pad
    pw = W - PL - PR

    def X(v):
        return PL + (v / x_hi if x_hi else 0.0) * pw

    def Y(v):
        return ax_y + (1 - (v - lo) / (hi - lo)) * height

    body = [f'<line x1="{PL}" y1="{ax_y + height:.1f}" x2="{W - PR}" '
            f'y2="{ax_y + height:.1f}" stroke="#ddd"/>',
            f'<text x="{PL}" y="{ax_y - 4:.1f}" font-size="11" fill="#333">{label}'
            f'<tspan fill="#999" font-size="9"> {sub}</tspan></text>',
            f'<text x="{PL - 6}" y="{ax_y + 8:.1f}" font-size="9" fill="#888" '
            f'text-anchor="end">{hi:.3g}</text>',
            f'<text x="{PL - 6}" y="{ax_y + height:.1f}" font-size="9" fill="#888" '
            f'text-anchor="end">{lo:.3g}</text>']
    for i, (nm, ys, xs) in enumerate(series):
        if not len(ys):
            continue
        color = _PALETTE[i % len(_PALETTE)]
        step = max(1, len(xs) // 700)
        poly = " ".join(f"{X(x):.1f},{Y(y):.1f}"
                        for x, y in zip(xs[::step], ys[::step]))
        dash = ' stroke-dasharray="4,3"' if "frozen slots" in nm else ""
        body.append(f'<polyline points="{poly}" fill="none" stroke="{color}" '
                    f'stroke-width="1.4"{dash}/>')
        body.append(f'<text x="{W - PR}" y="{ax_y + 10 + i * 12:.1f}" font-size="9" '
                    f'fill="{color}" text-anchor="end">{nm}</text>')
    return "".join(body)


def write_html(panels, out_path, title, x_hi, subtitle=""):
    W, PL, PR, PT, PB, PH, GAP = 900, 84, 190, 30, 34, 108, 34
    H = PT + len(panels) * (PH + GAP) + PB
    body = []
    for i, (label, sub, series) in enumerate(panels):
        body.append(_overlay(PT + i * (PH + GAP) + 16, PH, series, x_hi, label,
                             W, PL, PR, sub))
    body.append(f'<text x="{W - PR}" y="{H - 10}" font-size="10" fill="#888" '
                f'text-anchor="end">real env steps -&gt; {x_hi:,.0f}</text>')
    svg = (f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" '
           f'style="background:#fff;font-family:sans-serif">' + "".join(body) + "</svg>")
    with open(out_path, "w") as fh:
        fh.write(f"<title>{title}</title><h3>{title}</h3>"
                 f"<p style='font-family:sans-serif;font-size:12px;color:#555;"
                 f"max-width:900px'>{subtitle}</p>{svg}")
    print(f"[plot] wrote {out_path}")


# ---------------------------------------------------------------------- print
def _fmt(rec, per_episode):
    if rec is None:
        return "--"
    ci = ""
    if rec["ci"] is not None:
        ci = f"  CI [{rec['ci'][0]:.3f}, {rec['ci'][1]:.3f}]"
    tag = "" if per_episode else "  (smoothed series, not episode-granular)"
    return (f"mean {rec['mean']:.4f} ± {rec['sd']:.4f}{ci}   "
            f"first-20% {rec['first_mean']:.4f}  penult-20% {rec['pre_mean']:.4f}  "
            f"last-20% {rec['tail_mean']:.4f} ± {rec['tail_sd']:.4f} "
            f"(Δ {rec['delta']:+.4f}){tag}")


def report(streams, lo=None, hi=None, header=""):
    print(f"\n=== {header}")
    for s in streams:
        su = s.summary(lo, hi)
        print(f"\n  [{su['name']}]  rows={su['n_rows']}  "
              f"env steps {su['x_lo']:,.0f}..{su['x_hi']:,.0f}"
              + (f"   {s.note}" if s.note else ""))
        print(f"    LOS onsets / agent-episode : {_fmt(su['onsets'], su['per_episode'])}")
        print(f"    intrusion ac-s / agent-ep  : {_fmt(su['seconds'], su['per_episode'])}")
        print(f"    LOS onsets / 1000 ac-s     : {_fmt(su['onsets_per_ks'], su['per_episode'])}")
        print(f"    intrusion ac-s / 1000 ac-s : {_fmt(su['seconds_per_ks'], su['per_episode'])}")
        print(f"    predicted-conflict pressure: {_fmt(su['pressure'], su['per_episode'])}")
    return {s.name: s.summary(lo, hi) for s in streams}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=os.path.join(REPO_ROOT, "docs", "competition",
                                                 "ma_exposure.html"))
    a = p.parse_args()

    fm_learner = load_ma(FROZENMIX_LOG, "learner_", "frozen-mix, learner slots (5/10)",
                         note="channel: run telemetry learner_* columns (no re-rollout)")
    fm_frozen = load_ma(FROZENMIX_LOG, "frozen_", "frozen-mix, frozen slots (5/10)",
                        note="weights never change -- movement here is scenario draw")
    fm_all = load_ma(FROZENMIX_LOG, "", "frozen-mix, all slots (5 learner + 5 frozen)",
                     note="carried for the all-slot pressure column, which has no "
                          "learner/frozen split")
    e2 = load_ma(E2_LOG, "", "E2, all slots (10/10 learners)")
    sa = load_sa(SA_LOG, note="one aircraft vs ten non-reactive scripted intruders")

    common_hi = min(fm_learner.x.max(), e2.x.max())

    print("DIAG_SLATE_ORDER.md Part 4 -- conflict exposure per learner agent-episode")
    print(f"window for the multi-agent curves: trailing {WINDOW_EPISODES} episodes "
          f"(the single-agent stream's own smoothing)")
    print("exposure charging: the multi-agent metric layer books an A<->B loss of "
          "separation to BOTH parties; the single-agent layer books ego only.")

    report([fm_learner, fm_frozen, fm_all, e2],
           header="run-level, each arm's own full span")
    report([sa], header="run-level, single-agent full span (1M env steps)")
    report([sa], lo=None, hi=common_hi,
           header=f"single-agent restricted to the multi-agent span (<= {common_hi:,.0f})")

    # (a) frozen-mix learner vs E2, and (b) both against the single-agent curriculum.
    fl = fm_learner.summary()
    ff = fm_frozen.summary()
    e2s = e2.summary()
    sas = sa.summary()
    sac = sa.summary(hi=common_hi)
    print("\n=== reading (a): frozen-mix learner vs E2, run-level means over episodes")
    for k, lbl in (("onsets", "LOS onsets/agent-episode"),
                   ("seconds", "intrusion ac-s/agent-episode"),
                   ("onsets_per_ks", "LOS onsets/1000 ac-s"),
                   ("seconds_per_ks", "intrusion ac-s/1000 ac-s")):
        d = fl[k]["mean"] - e2s[k]["mean"]
        print(f"  {lbl}: frozen-mix learner {fl[k]['mean']:.4f} "
              f"CI [{fl[k]['ci'][0]:.4f}, {fl[k]['ci'][1]:.4f}]  vs  "
              f"E2 {e2s[k]['mean']:.4f} CI [{e2s[k]['ci'][0]:.4f}, {e2s[k]['ci'][1]:.4f}]"
              f"   diff {d:+.4f}   "
              f"[frozen-slot scenario-draw band: {ff[k]['mean']:.4f} "
              f"CI ({ff[k]['ci'][0]:.4f}, {ff[k]['ci'][1]:.4f})]")
    print("\n=== reading (b): both multi-agent arms against the single-agent curriculum")
    print("  The multi-agent metric layer books an A<->B loss of separation to BOTH")
    print("  parties, the single-agent layer to ego only, so one physical encounter")
    print("  scores about twice on the multi-agent side. Both readings are printed: the")
    print("  raw ratio, and the same ratio with the multi-agent counts halved, which is")
    print("  the per-physical-encounter comparison. The direction is the same either way.")
    for k, lbl in (("onsets", "LOS onsets/agent-episode"),
                   ("seconds", "intrusion ac-s/agent-episode"),
                   ("onsets_per_ks", "LOS onsets/1000 ac-s"),
                   ("seconds_per_ks", "intrusion ac-s/1000 ac-s")):
        base = sac[k]["mean"]
        print(f"  {lbl}: single-agent full run {sas[k]['mean']:.4f}, "
              f"single-agent over the multi-agent span {base:.4f}; "
              f"E2 {e2s[k]['mean']:.4f} (x{e2s[k]['mean'] / base:.2f} of SA, "
              f"x{0.5 * e2s[k]['mean'] / base:.2f} halved), "
              f"frozen-mix learner {fl[k]['mean']:.4f} "
              f"(x{fl[k]['mean'] / base:.2f} of SA, "
              f"x{0.5 * fl[k]['mean'] / base:.2f} halved)")
    print("\n=== reading (c): trend over training (penultimate-20% -> last-20%)")
    for s, su in ((fm_learner, fl), (fm_frozen, ff), (e2, e2s), (sa, sas)):
        print(f"  {s.name}: onsets Δ {su['onsets']['delta']:+.4f} against last-20% sd "
              f"{su['onsets']['tail_sd']:.4f}; ac-s Δ {su['seconds']['delta']:+.4f} "
              f"against sd {su['seconds']['tail_sd']:.4f}")

    panels = []
    for key, label, sub in (
            ("onsets", "LOS onsets per agent-episode",
             f"trailing {WINDOW_EPISODES}-episode window; multi-agent charges both parties"),
            ("seconds", "intrusion aircraft-seconds per agent-episode",
             f"trailing {WINDOW_EPISODES}-episode window"),
            ("pressure", "predicted-conflict pressure (blocked share of probe headings)",
             "mask-side proxy, not a distance to the 5 NM ring; "
             "frozen-mix column mixes learner and frozen decisions")):
        series = []
        for s in (fm_learner, fm_frozen, fm_all, e2, sa):
            y = getattr(s, key)
            if y is None:
                continue
            ys = _trailing(y) if s.per_episode else np.asarray(y, dtype=float)
            ok = np.isfinite(ys)
            series.append((s.name, ys[ok], s.x[ok]))
        panels.append((label, sub, series))
    write_html(panels, a.out,
               "Conflict exposure during training -- frozen-mix learner vs E2 vs single-agent",
               x_hi=float(max(s.x.max() for s in (fm_learner, e2, sa))),
               subtitle=("Exposure per agent-episode on a common definition. The dashed "
                         "frozen-slot curve is the frozen-mix run's own noise floor: those "
                         "five aircraft fly weights that never change, so all of its "
                         "movement is scenario draw. The single-agent arm runs to 1M env "
                         "steps; the two multi-agent arms end at ~227k, so only the shared "
                         "left-hand span is a like-for-like comparison."))


if __name__ == "__main__":
    main()
