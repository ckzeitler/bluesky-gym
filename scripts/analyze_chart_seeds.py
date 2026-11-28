"""Analysis for docs/competition/CHART_SEEDS_ORDER.md §6.

Reads the per-episode CSVs named in the order's §1/§3/§5, prints markdown tables
(numbers only) for the order's ## Results section, writes the training-curve figures
(§6.5) and the two LaTeX tables (§6.6).

Conventions (stated once, used everywhere below):
* total safety cost = intrusion_time + time_in_restricted_area + time_outside_sector
  (intrusion_time in aircraft-seconds).
* Per row, "mean / std / min / max" are over the three training-seed means; std is the
  sample std (ddof=1). Seeds' episodes are never pooled.
* Bootstrap: 10,000 resamples of episodes, percentile 95 % interval, private generator
  np.random.default_rng(20261126) — never the env's RNG.
* Paired differences: same training seed k on both sides, same seed-42 episode index;
  success-conditioned flight time difference is over episodes both arms completed.
* Row T (multi-agent): every quantity per aircraft; episode k = records 10k..10k+9 of the
  official CSV (running record index); bootstrap resamples episodes.

    python -m scripts.analyze_chart_seeds [--no-figures]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = 10_000
SEEDS = (0, 1, 2)
COST = ["intrusion_time", "time_in_restricted_area", "time_outside_sector"]
EVENTS = ["intrusion_events", "restricted_area_events", "sector_exit_events"]

SEED42 = {
    "N": {k: f"eval_seed42/noshield_sac_seed{k}.csv" for k in SEEDS},
    "E": {0: "eval_seed42/pohull_seed0.csv", 1: "eval_seed42/pohull_seed1.csv",
          2: "eval_seed42/pohull_seed2.csv"},
    "G": {k: f"eval_seed42/geo6_seed{k}.csv" for k in SEEDS},
}
DEV = {
    "N": {k: f"eval_chart/N_seed{k}_dev2024.csv" for k in SEEDS},
    "E": {0: "eval_wsa/pohull_seed0.csv", 1: "eval_chart/E_seed1_dev2024.csv",
          2: "eval_chart/E_seed2_dev2024.csv"},
    "G": {k: f"eval_wsa/geo6_seed{k}.csv" for k in SEEDS},
}
NEUTRAL_SA = "eval_seed42/neutral_base_sa.csv"
T_SEED42 = {k: f"eval_ma_seed42/geo6_transfer_seed{k}.csv" for k in SEEDS}
T_DEV = {0: "eval_transfer/geo6_sa_in_ma_dev2024.csv",
         1: "eval_transfer/geo6_sa_in_ma_dev2024_seed1.csv",
         2: "eval_transfer/geo6_sa_in_ma_dev2024_seed2.csv"}
MAPPO = {k: f"eval_mappo/mappo_seed{k}.csv" for k in SEEDS}
NEUTRAL_MA = "eval_ma_seed42/neutral_base.csv"
TRAIN_LOGS = {
    "N": {k: f"logs/sac_base_shaped_chart_noshield_seed{k}" for k in SEEDS},
    "E": {k: f"logs/sac_arcmask_pohull_wsa_pohull_seed{k}" for k in SEEDS},
    "G": {k: f"logs/sac_arcmask_pohull_geo6_wsa_geo6_seed{k}" for k in SEEDS},
}
ROW_NAME = {"neutral": "neutral", "N": "N no safety layer",
            "E": "E final shield, Euclidean progress", "G": "G final configuration",
            "T": "T multi-agent zero-shot transfer of G", "MAPPO": "MAPPO",
            "neutral_ma": "neutral (multi-agent)"}


def p(path):
    return os.path.join(REPO, path)


def rng():
    return np.random.default_rng(20261126)


# ---------------------------------------------------------------- loading
def load_sa(path):
    d = pd.read_csv(p(path)).sort_values("episode_index").reset_index(drop=True)
    assert len(d) == 1000 and list(d.episode_index) == list(range(1000)), (path, len(d))
    d["cost"] = d[COST].sum(axis=1)
    return d


def load_ma(path):
    """Official MA CSV -> per-episode arrays of per-agent sums (10 records per episode)."""
    d = pd.read_csv(p(path)).sort_values("episode_index").reset_index(drop=True)
    assert len(d) == 10_000, (path, len(d))
    d["cost"] = d[COST].sum(axis=1)
    d["ep"] = np.arange(len(d)) // 10
    return d


def load_ma_dev(path):
    """Dev-harness MA CSV (eval_sa_in_ma): episode_index is the real episode, one row per agent."""
    d = pd.read_csv(p(path)).sort_values(["episode_index", "agent"]).reset_index(drop=True)
    sizes = d.groupby("episode_index").size()
    assert len(sizes) == 1000 and (sizes == 10).all(), (path, len(sizes))
    d["cost"] = d[COST].sum(axis=1)
    d["ep"] = d["episode_index"]
    return d


# ---------------------------------------------------------------- per-arm summary
def sa_summary(d):
    succ = d.waypoint_reached == 1
    fail = ~succ
    out = {"goal": 100 * succ.mean(), "cost": d.cost.mean()}
    for c in COST + EVENTS:
        out[c] = d[c].mean()
    out["flight_time"] = d.flight_time.mean()
    out["flight_succ"] = d.flight_time[succ].mean()
    out["failures"] = int(fail.sum())
    out["fail_zero_cost"] = int((fail & (d.cost == 0)).sum())
    return out


def ma_summary(d):
    out = sa_summary(d)          # per agent-episode == per aircraft (10 per episode)
    return out


def boot_ci(stat_fn, n, r):
    idx = r.integers(0, n, size=(B, n))
    vals = np.array([stat_fn(i) for i in idx])
    return np.percentile(vals, [2.5, 97.5])


def sa_ci(d, col, r):
    x = d[col].values.astype(float) * (100 if col == "waypoint_reached" else 1)
    idx = r.integers(0, len(x), size=(B, len(x)))
    return np.percentile(x[idx].mean(1), [2.5, 97.5])


def ma_ci(d, col, r):
    # per-episode per-aircraft mean, resample episodes
    x = d.groupby("ep")[col].mean().values.astype(float) * (100 if col == "waypoint_reached" else 1)
    idx = r.integers(0, len(x), size=(B, len(x)))
    return np.percentile(x[idx].mean(1), [2.5, 97.5])


# ---------------------------------------------------------------- paired
def paired(a, b, r):
    """b - a, same episode indices. Returns dict metric -> (diff, lo, hi)."""
    n = len(a)
    idx = r.integers(0, n, size=(B, n))
    res = {}
    for name, col, scale in [("cost", "cost", 1), ("intrusion_time", "intrusion_time", 1),
                             ("time_in_restricted_area", "time_in_restricted_area", 1),
                             ("time_outside_sector", "time_outside_sector", 1),
                             ("goal", "waypoint_reached", 100)]:
        dx = (b[col].values.astype(float) - a[col].values.astype(float)) * scale
        bs = dx[idx].mean(1)
        res[name] = (dx.mean(), *np.percentile(bs, [2.5, 97.5]))
    both = ((a.waypoint_reached == 1) & (b.waypoint_reached == 1)).values
    dx = (b.flight_time.values - a.flight_time.values).astype(float)
    m = both.astype(float)
    bs_num = (dx * m)[idx].sum(1)
    bs_den = m[idx].sum(1)
    res["flight_succ_both"] = ((dx * m).sum() / m.sum(),
                               *np.percentile(bs_num / bs_den, [2.5, 97.5]))
    res["n_both"] = (int(m.sum()), np.nan, np.nan)
    return res


def unpaired(a, b, col, r, scale=1):
    """b - a, independent resampling."""
    x = a[col].values.astype(float) * scale
    y = b[col].values.astype(float) * scale
    ia = r.integers(0, len(x), size=(B, len(x)))
    ib = r.integers(0, len(y), size=(B, len(y)))
    bs = y[ib].mean(1) - x[ia].mean(1)
    return y.mean() - x.mean(), *np.percentile(bs, [2.5, 97.5])


def unpaired_flight_succ(a, b, r):
    xa = a.flight_time[a.waypoint_reached == 1].values.astype(float)
    xb = b.flight_time[b.waypoint_reached == 1].values.astype(float)
    ia = r.integers(0, len(xa), size=(B, len(xa)))
    ib = r.integers(0, len(xb), size=(B, len(xb)))
    bs = xb[ib].mean(1) - xa[ia].mean(1)
    return xb.mean() - xa.mean(), *np.percentile(bs, [2.5, 97.5])


# ---------------------------------------------------------------- formatting
SUM_COLS = [("goal", "goal [%]"), ("cost", "total cost"), ("intrusion_time", "intrusion time [ac·s]"),
            ("time_in_restricted_area", "restricted time [s]"),
            ("time_outside_sector", "outside time [s]"), ("intrusion_events", "intr. events"),
            ("restricted_area_events", "restr. events"), ("sector_exit_events", "exit events"),
            ("flight_time", "flight time [s]"), ("flight_succ", "succ.-cond. flight [s]"),
            ("failures", "failures"), ("fail_zero_cost", "zero-cost failures")]


def fmt(v, nd=3):
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    return f"{v:.{nd}f}"


def summary_table(rows, title):
    """rows: list of (label, summary-dict)."""
    lines = [f"\n#### {title}\n", "| row | " + " | ".join(h for _, h in SUM_COLS) + " |",
             "|---|" + "---:|" * len(SUM_COLS)]
    for lab, s in rows:
        lines.append(f"| {lab} | " + " | ".join(fmt(s.get(c)) for c, _ in SUM_COLS) + " |")
    return "\n".join(lines)


def agg(per_seed):
    """per_seed: {k: summary} -> dict of stat -> summary."""
    keys = [c for c, _ in SUM_COLS]
    arr = {c: np.array([per_seed[k][c] for k in sorted(per_seed)], float) for c in keys}
    return {st: {c: f(arr[c]) for c in keys} for st, f in
            [("mean", np.mean), ("std", lambda x: np.std(x, ddof=1)),
             ("min", np.min), ("max", np.max)]}


def row_block(row, data, is_ma, r, title_extra=""):
    per = {k: (ma_summary if is_ma else sa_summary)(d) for k, d in data.items()}
    rows = [(f"{row} seed {k}", per[k]) for k in sorted(per)]
    if len(per) > 1:
        a = agg(per)
        rows += [(f"{row} {st}", a[st]) for st in ("mean", "std", "min", "max")]
    out = summary_table(rows, f"{ROW_NAME.get(row, row)}{title_extra}")
    ci = ma_ci if is_ma else sa_ci
    lines = ["", "| seed | total cost 95 % CI | goal [%] 95 % CI |", "|---|---|---|"]
    for k in sorted(data):
        c = ci(data[k], "cost", r)
        g = ci(data[k], "waypoint_reached", r)
        lines.append(f"| {k} | [{c[0]:.3f}, {c[1]:.3f}] | [{g[0]:.2f}, {g[1]:.2f}] |")
    return out + "\n" + "\n".join(lines), per


def paired_block(a_row, b_row, A, Bd, r, label):
    cols = ["cost", "intrusion_time", "time_in_restricted_area", "time_outside_sector",
            "goal", "flight_succ_both"]
    hdr = ["total cost", "intrusion time", "restricted time", "outside time", "goal [pp]",
           "succ.-cond. flight [s] (both succeed)"]
    lines = [f"\n#### {b_row} − {a_row}, paired by training seed ({label})\n",
             "| seed | " + " | ".join(hdr) + " | n both succeed |",
             "|---|" + "---|" * (len(hdr) + 1)]
    diffs = {c: [] for c in cols}
    for k in SEEDS:
        if k not in A or k not in Bd:
            lines.append(f"| {k} | " + " | ".join("n/a" for _ in cols) + " | n/a |")
            continue
        res = paired(A[k], Bd[k], r)
        for c in cols:
            diffs[c].append(res[c][0])
        lines.append(f"| {k} | " + " | ".join(
            f"{res[c][0]:+.3f} [{res[c][1]:+.3f}, {res[c][2]:+.3f}]" for c in cols)
            + f" | {res['n_both'][0]} |")
    if all(len(diffs[c]) == 3 for c in cols):
        lines.append("| mean of 3 | " + " | ".join(f"{np.mean(diffs[c]):+.3f}" for c in cols)
                     + " | |")
    return "\n".join(lines)


def dev_minus_seed42(row, S42, DV, r):
    hdr = ["total cost", "intrusion time", "restricted time", "outside time", "goal [pp]",
           "succ.-cond. flight [s]"]
    lines = [f"\n#### {ROW_NAME[row]}: seed 42 − dev 2024 (unpaired)\n",
             "| seed | " + " | ".join(hdr) + " |", "|---|" + "---|" * len(hdr)]
    acc = []
    for k in SEEDS:
        if k not in S42 or k not in DV:
            continue
        a, b = DV[k], S42[k]
        vals = [unpaired(a, b, c, r) for c in ["cost"] + COST]
        vals.append(unpaired(a, b, "waypoint_reached", r, 100))
        vals.append(unpaired_flight_succ(a, b, r))
        acc.append([v[0] for v in vals])
        lines.append(f"| {k} | " + " | ".join(f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
                                              for v in vals) + " |")
    if len(acc) == 3:
        lines.append("| mean of 3 | " + " | ".join(f"{x:+.3f}" for x in np.mean(acc, 0)) + " |")
    return "\n".join(lines)


def _ep_sums(d):
    g = d.groupby("ep")
    out = {c: g[c].mean().values.astype(float) for c in ["cost"] + COST}
    out["goal"] = 100 * g["waypoint_reached"].mean().values.astype(float)
    succ = (d.waypoint_reached == 1)
    out["fs_num"] = d.flight_time.where(succ, 0).groupby(d.ep).sum().values.astype(float)
    out["fs_den"] = succ.groupby(d.ep).sum().values.astype(float)
    return out


def dev_minus_seed42_ma(S42, DV, r):
    hdr = ["total cost", "intrusion time", "restricted time", "outside time", "goal [pp]",
           "succ.-cond. flight [s]"]
    lines = [f"\n#### {ROW_NAME['T']}: seed 42 − dev 2024 (unpaired, per aircraft, "
             "episodes resampled)\n",
             "| seed | " + " | ".join(hdr) + " |", "|---|" + "---|" * len(hdr)]
    acc = []
    for k in SEEDS:
        if k not in S42 or k not in DV:
            continue
        a, b = _ep_sums(DV[k]), _ep_sums(S42[k])
        ia = r.integers(0, len(a["cost"]), size=(B, len(a["cost"])))
        ib = r.integers(0, len(b["cost"]), size=(B, len(b["cost"])))
        vals = []
        for c in ["cost"] + COST + ["goal"]:
            bs = b[c][ib].mean(1) - a[c][ia].mean(1)
            vals.append((b[c].mean() - a[c].mean(), *np.percentile(bs, [2.5, 97.5])))
        fa = a["fs_num"].sum() / a["fs_den"].sum(); fb = b["fs_num"].sum() / b["fs_den"].sum()
        bs = b["fs_num"][ib].sum(1) / b["fs_den"][ib].sum(1) - a["fs_num"][ia].sum(1) / a["fs_den"][ia].sum(1)
        vals.append((fb - fa, *np.percentile(bs, [2.5, 97.5])))
        acc.append([v[0] for v in vals])
        lines.append(f"| {k} | " + " | ".join(f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
                                              for v in vals) + " |")
    if len(acc) == 3:
        lines.append("| mean of 3 | " + " | ".join(f"{x:+.3f}" for x in np.mean(acc, 0)) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------- training health / curves
def load_train(logdir):
    mon = pd.read_csv(p(os.path.join(logdir, "monitor.csv")), skiprows=1)
    mon["step"] = mon.l.cumsum()
    prog = pd.read_csv(p(os.path.join(logdir, "progress.csv")))
    return mon, prog


def health(logdir, total=1_000_000):
    mon, prog = load_train(logdir)
    lo = 0.8 * total
    w = mon[(mon.step > lo) & (mon.step <= total)]
    pw = prog[(prog["time/total_timesteps"] > lo) & (prog["time/total_timesteps"] <= total)]
    out = {"episodes": len(w), "reward": (w.r.mean(), w.r.std())}
    for c in ["goal_pct", "intrusion_time", "time_in_restricted_area", "time_outside_sector"]:
        s = pw[f"train_metrics/{c}"].dropna()
        out[c] = (s.mean(), s.std())
    for c in ["ent_coef", "critic_loss"]:
        s = pw[f"train/{c}"].dropna()
        out[c] = (s.mean(), s.std())
    out["ent_coef_max"] = prog.loc[prog["time/total_timesteps"] > 200_000, "train/ent_coef"].max()
    out["final_step"] = int(prog["time/total_timesteps"].max())
    out["wall_h"] = prog["time/time_elapsed"].max() / 3600
    return out


def health_table(r_logs):
    lines = ["\n| run | episodes in window | episode reward | goal_pct [%] | intrusion time | "
             "restricted time | outside time | ent_coef | critic_loss | max ent_coef after 200k steps | "
             "last logged step | trainer wall clock [h] |",
             "|---|---:|---|---|---|---|---|---|---|---:|---:|---:|"]
    for lab, logdir in r_logs:
        if not os.path.exists(p(os.path.join(logdir, "progress.csv"))):
            lines.append(f"| {lab} | missing |"); continue
        h = health(logdir)
        f = lambda t: f"{t[0]:.3f} ± {t[1]:.3f}"
        lines.append(f"| {lab} | {h['episodes']} | {f(h['reward'])} | {f(h['goal_pct'])} | "
                     f"{f(h['intrusion_time'])} | {f(h['time_in_restricted_area'])} | "
                     f"{f(h['time_outside_sector'])} | {f(h['ent_coef'])} | {f(h['critic_loss'])} | "
                     f"{h['ent_coef_max']:.4f} | {h['final_step']} | {h['wall_h']:.2f} |")
    return "\n".join(lines)


SEED_STYLE = {0: ("#2a78d6", "-"), 1: ("#eb6834", "--"), 2: ("#1baf7a", ":")}


def figure(row):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
                         "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b",
                         "xtick.color": "#52514e", "ytick.color": "#52514e",
                         "font.family": "DejaVu Sans", "pdf.fonttype": 42})
    panels = [("reward", "episode reward"), ("goal_pct", "goal rate [%]"),
              ("intrusion_time", "intrusion [ac·s]"),
              ("time_in_restricted_area", "restricted [s]"),
              ("time_outside_sector", "outside sector [s]")]
    fig, axes = plt.subplots(len(panels), 1, figsize=(3.4, 6.2), sharex=True)
    for k in SEEDS:
        logdir = TRAIN_LOGS[row][k]
        if not os.path.exists(p(os.path.join(logdir, "progress.csv"))):
            continue
        mon, prog = load_train(logdir)
        col, ls = SEED_STYLE[k]
        for ax, (key, lab) in zip(axes, panels):
            if key == "reward":
                x = mon.step.values
                y = mon.r.rolling(100, min_periods=100).mean().values
            else:
                x = prog["time/total_timesteps"].values
                y = prog[f"train_metrics/{key}"].values
            m = (x <= 1_000_000)
            ax.plot(x[m] / 1e6, y[m], color=col, ls=ls, lw=1.0, label=f"seed {k}")
            ax.set_ylabel(lab)
    for ax in axes:
        ax.grid(True, color="#e6e5e1", lw=0.5)
        ax.set_axisbelow(True)
    axes[-1].set_xlabel("training steps [millions of decisions]")
    axes[0].legend(loc="lower right", frameon=False, ncol=3)
    short = {"N": "N: no safety layer", "E": "E: shield, Euclidean progress",
             "G": "G: shield, geodesic progress (final)"}[row]
    axes[0].set_title(f"{short}\n100-episode rolling means, SAC", loc="left")
    fig.tight_layout(h_pad=0.4)
    fig.align_ylabels(axes)
    os.makedirs(p("docs/competition/figures"), exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(p(f"docs/competition/figures/chart_train_{row}.{ext}"), dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- LaTeX
TEX_COLS = [("goal", "Goal [\\%]", 1), ("cost", "Cost", 1), ("intrusion_time", "Intr.\\ time", 1),
            ("time_in_restricted_area", "Restr.\\ time", 1),
            ("time_outside_sector", "Outside time", 1), ("intrusion_events", "Intr.\\ ev.", 3),
            ("restricted_area_events", "Restr.\\ ev.", 3), ("sector_exit_events", "Exit ev.", 3),
            ("flight_succ", "Flight$_{\\mathrm{succ}}$ [s]", 0)]


def tex_cell(m, s, nd):
    return f"{m:.{nd}f}" if s is None else f"{m:.{nd}f} $\\pm$ {s:.{nd}f}"


def tex_table(rows, caption, label):
    head = " & ".join(h for _, h, _ in TEX_COLS)
    body = []
    for lab, mean, std in rows:
        body.append(lab + " & " + " & ".join(
            tex_cell(mean[c], None if std is None else std[c], nd) for c, _, nd in TEX_COLS)
            + " \\\\")
    return ("% requires \\usepackage{booktabs} and \\usepackage{graphicx}\n"
            "\\begin{table*}[t]\n\\centering\n\\setlength{\\tabcolsep}{4pt}\n"
            "\\resizebox{\\textwidth}{!}{%\n"
            f"\\begin{{tabular}}{{l{'r' * len(TEX_COLS)}}}\n\\toprule\n"
            f"Configuration & {head} \\\\\n\\midrule\n" + "\n".join(body) +
            "\n\\bottomrule\n\\end{tabular}}\n"
            f"\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{table*}}\n")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    r = rng()
    out = []

    have = lambda f: os.path.exists(p(f))
    S42 = {row: {k: load_sa(f) for k, f in fs.items() if have(f)} for row, fs in SEED42.items()}
    DV = {row: {k: load_sa(f) for k, f in fs.items() if have(f)} for row, fs in DEV.items()}

    out.append("### 1–2. Seed 42, single-agent")
    neutral = load_sa(NEUTRAL_SA) if have(NEUTRAL_SA) else None
    if neutral is not None:
        blk, _ = row_block("neutral", {0: neutral}, False, r)
        out.append(blk.replace("neutral seed 0", "neutral").replace("| 0 | [", "| neutral | [", 1))
    per42 = {}
    for row in "NEG":
        blk, per42[row] = row_block(row, S42[row], False, r)
        out.append(blk)

    out.append("\n### 1. Seed 42, multi-agent (per aircraft)")
    T = {k: load_ma(f) for k, f in T_SEED42.items() if have(f)}
    blk, perT = row_block("T", T, True, r)
    out.append(blk)
    MP = {k: load_ma(f) for k, f in MAPPO.items() if have(f)}
    blk, perMP = row_block("MAPPO", MP, True, r, " (existing, `eval_mappo/`)")
    out.append(blk)
    NM = load_ma(NEUTRAL_MA)
    blk, perNM = row_block("neutral_ma", {0: NM}, True, r, " (existing)")
    out.append(blk.replace("neutral_ma seed 0", "neutral (MA)").replace("| 0 | [", "| neutral (MA) | [", 1))

    out.append("\n### 3. Paired differences, seed 42")
    out.append(paired_block("N", "E", S42["N"], S42["E"], r, "seed 42"))
    out.append(paired_block("E", "G", S42["E"], S42["G"], r, "seed 42"))

    out.append("\n### 4. Dev seed 2024")
    perdev = {}
    for row in "NEG":
        blk, perdev[row] = row_block(row, DV[row], False, r, " — dev 2024")
        out.append(blk)
    out.append(paired_block("N", "E", DV["N"], DV["E"], r, "dev 2024"))
    out.append(paired_block("E", "G", DV["E"], DV["G"], r, "dev 2024"))
    TD = {k: load_ma_dev(f) for k, f in T_DEV.items() if have(f)}
    blk, _ = row_block("T", TD, True, r, " — dev 2024 (`eval_transfer/`, dev harness)")
    out.append(blk)
    for row in "NEG":
        out.append(dev_minus_seed42(row, S42[row], DV[row], r))
    out.append(dev_minus_seed42_ma(T, TD, r))

    out.append("\n### 7. Training health (last 20 % of 1M steps: 800,001–1,000,000)")
    runs = [(f"{row} seed {k}", TRAIN_LOGS[row][k]) for row in "NEG" for k in SEEDS]
    out.append(health_table(runs))

    print("\n".join(out))

    if not args.no_figures:
        for row in "NEG":
            figure(row)

    # LaTeX
    if neutral is not None and all(len(S42[x]) == 3 for x in "NEG"):
        ns = sa_summary(neutral)
        rows = [("Neutral (no action)", ns, None)]
        for row, lab in [("N", "SAC, no safety layer"),
                         ("E", "SAC + shield, Euclidean"),
                         ("G", "SAC + shield, geodesic (final)")]:
            a = agg(per42[row])
            rows.append((lab, a["mean"], a["std"]))
        cap = ("Single-agent results on the official protocol: first 1,000 episodes of seed 42, "
               "\\texttt{n\\_intruders}=10, \\texttt{n\\_obstacles}=5. Cost is "
               "intrusion time + restricted-area time + time outside sector; intrusion time is in "
               "aircraft-seconds, other times in seconds; events are counts per episode; "
               "Flight$_{\\mathrm{succ}}$ is flight time over episodes that reached the goal. "
               "Values are means over episodes; for the SAC rows, mean $\\pm$ standard deviation "
               "over three training seeds (0, 1, 2), each evaluated once on its final 1M-step "
               "model. The neutral row is a single run.")
        with open(p("docs/competition/table_chart_sa.tex"), "w") as f:
            f.write(tex_table(rows, cap, "tab:chart_sa"))
    if len(T) == 3 and len(MP) == 3:
        rows = [("Neutral (no action)", ma_summary(NM), None)]
        a = agg(perMP); rows.append(("MAPPO (native)", a["mean"], a["std"]))
        a = agg(perT); rows.append(("SAC final, zero-shot transfer", a["mean"], a["std"]))
        cap = ("Multi-agent results on the official protocol: first 1,000 episodes of seed 42, "
               "10 controlled aircraft, \\texttt{n\\_obstacles}=5. All quantities per aircraft "
               "(10,000 aircraft-episodes). Cost is intrusion time + restricted-area time + time "
               "outside sector; intrusion time is in aircraft-seconds, charged to both aircraft "
               "of a pair; other times in seconds; events are counts per aircraft-episode; "
               "Flight$_{\\mathrm{succ}}$ is flight time over aircraft that reached their goal. "
               "Learned rows: mean $\\pm$ standard deviation over three training seeds (0, 1, 2). "
               "The neutral row is a single run.")
        with open(p("docs/competition/table_chart_ma.tex"), "w") as f:
            f.write(tex_table(rows, cap, "tab:chart_ma"))


if __name__ == "__main__":
    sys.exit(main())
