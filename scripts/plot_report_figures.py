"""Static figures for the report draft: the shield schematic and a compact training-curve
panel for the final configuration. No simulator import; reads only logs/*/progress.csv.

    python -m scripts.plot_report_figures --out docs/competition/figures
"""
import argparse
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Wedge

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6, "pdf.fonttype": 42})


def _xy(deg, r):
    """Heading in degrees clockwise from straight ahead (up) -> x, y."""
    a = np.deg2rad(deg)
    return r * np.sin(a), r * np.cos(a)


def shield_schematic(out):
    fig, ax = plt.subplots(figsize=(3.4, 1.62))
    R = 1.0
    # reachable window
    ax.add_patch(Wedge((0, 0), R, 45, 135, facecolor="#eeeeee", edgecolor="none"))
    # illustrative intervals (degrees relative to current heading)
    static_blk, clear1, traffic_blk, clear2 = (-45, -12), (-12, 8), (8, 22), (22, 45)
    for (lo, hi), col in ((static_blk, "#c0392b"), (traffic_blk, "#e67e22"),
                          (clear1, "#2e9e5b"), (clear2, "#2e9e5b")):
        th = np.linspace(lo, hi, 60)
        x, y = _xy(th, R)
        ax.plot(x, y, color=col, lw=3.2, solid_capstyle="butt")
    # obstacle hull on the left, intruder ahead-right
    ax.add_patch(Polygon([_xy(-52, 1.25), _xy(-30, 0.62), _xy(-13, 0.80), _xy(-16, 1.32)],
                         closed=True, facecolor="#778899", edgecolor="#e6a700", ls="--", lw=0.9))
    ix, iy = _xy(15, 1.22)
    ax.plot([ix], [iy], marker="^", color="#444444", ms=5)
    ax.annotate("", xy=(ix - 0.22, iy - 0.10), xytext=(ix, iy),
                arrowprops=dict(arrowstyle="->", lw=0.7, color="#444444"))
    ax.text(ix + 0.05, iy + 0.03, "traffic", fontsize=6, color="#444444")
    ax.text(-0.42, 1.42, "restricted area (inflated hull)", fontsize=6, ha="center", va="center",
            color="#444444")
    # intended (blocked) and executed headings
    a = 17.0 / 45.0
    lo, hi = clear2
    executed = lo + 0.5 * (a + 1.0) * (hi - lo)
    ax.annotate("", xy=_xy(17, 0.93), xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", lw=1.0, color="#c0392b", ls="--"))
    ax.annotate("", xy=_xy(executed, 0.93), xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", lw=1.2, color="#1b6e3c"))
    ax.text(*_xy(11, 0.50), "intended", fontsize=6, color="#c0392b", ha="right")
    ax.text(0.62, 0.50, "executed", fontsize=6, color="#1b6e3c", ha="left")
    ax.plot([0], [0], marker="^", color="black", ms=6)
    for d in (-45, 45):
        ax.plot(*zip((0, 0), _xy(d, R)), color="#999999", lw=0.5)
        ax.text(np.sign(d) * 0.50, 0.30, f"{d:+d}$^\\circ$", fontsize=6, ha="center", va="center")
    # legend
    hx = 1.12
    for k, (col, lab) in enumerate((("#c0392b", "blocked: static"), ("#e67e22", "blocked: traffic"),
                                    ("#2e9e5b", "clear interval"))):
        yy = 1.18 - 0.13 * k
        ax.plot([hx, hx + 0.14], [yy, yy], color=col, lw=3.2, solid_capstyle="butt")
        ax.text(hx + 0.19, yy, lab, fontsize=6, va="center")
    ax.text(hx, 0.72, "if the intent is blocked,\n$a\\in[-1,1]$ maps linearly\nonto the nearest clear\ninterval $[lo,\\,hi]$",
            fontsize=6, va="top")
    ax.set_xlim(-1.20, 2.25)
    ax.set_ylim(-0.08, 1.52)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_shield_schematic.{ext}"), dpi=300)
    plt.close(fig)


def _series(path, col, k=15):
    xs, ys = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            try:
                x, y = float(row["time/total_timesteps"]), float(row[col])
            except (KeyError, ValueError):
                continue
            xs.append(x), ys.append(y)
    xs, ys = np.array(xs), np.array(ys)
    if len(ys) >= k:
        ys = np.convolve(ys, np.ones(k) / k, mode="valid")
        xs = xs[k - 1:]
    return xs / 1e6, ys


def training_panel(out, label="sac_arcmask_pohull_geo6_wsa_geo6", fname="fig_train_final"):
    panels = (("rollout/ep_rew_mean", "episode reward"),
              ("train_metrics/goal_pct", "goal rate [%]"),
              ("train_metrics/intrusion_time", "intrusion time [ac$\\cdot$s]"),
              ("train_metrics/time_in_restricted_area", "restricted-area time [s]"))
    fig, axes = plt.subplots(2, 2, figsize=(3.4, 2.5), sharex=True)
    styles = (("#1f6fd0", "-"), ("#e8602c", "--"), ("#1aa36b", ":"))
    for ax, (col, lab) in zip(axes.ravel(), panels):
        for seed, (c, ls) in enumerate(styles):
            p = os.path.join(REPO, "logs", f"{label}_seed{seed}", "progress.csv")
            if not os.path.exists(p):
                continue
            x, y = _series(p, col)
            ax.plot(x, y, color=c, ls=ls, lw=0.8, label=f"seed {seed}")
        ax.set_title(lab, fontsize=7, pad=2)
        ax.grid(True, lw=0.3, color="#dddddd")
        ax.tick_params(length=2, width=0.5, labelsize=6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0, 0].legend(fontsize=5.5, frameon=False, loc="lower right")
    fig.supxlabel("training steps [millions of decisions]", fontsize=6.5, y=0.0)
    fig.tight_layout(pad=0.4, rect=(0, 0.03, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{fname}.{ext}"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "docs", "competition", "figures"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    shield_schematic(a.out)
    training_panel(a.out)
    print("wrote figures to", a.out)
