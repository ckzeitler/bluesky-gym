"""
``MA_ALIGNMENT_ORDER.md``: does the multi-agent shaped reward's optimum coincide with low
scored cost?

`MA_UTD_ORDER.md` §5.5 left a resolved puzzle: E2's *deterministic* scored cost worsened
after its 25k checkpoint (+3.57 paired) while its training-time shaped reward rose, and
both native arms converge toward a cost attractor above the transfer policy's 4.96. The
cheapest surviving explanation is that the reward and the score disagree. This is the MA
instance of `TESTING.md`'s reward--score correlation check.

Analysis only: no training, no rollouts, no seed 42. Every number here is arithmetic over
CSVs that already exist, so the script is the derivation.

**The identity this rests on.** The shaped reward is accumulated once per agent per
decision step (`competition.py::step`), each term differenced against a baseline snapshot
taken at that step's start, so over an episode every metric-delta term telescopes to the
final metric. With the realized weights of both native runs and both eval harnesses
(`intrusion_penalty = restricted_area_penalty = sector_exit_penalty = -1.0`; the eval
harnesses call `build_zoo_env` with no scale arguments, so they cannot differ):

    total_reward = -cost + residual,     cost = intrusion_time + restricted + outside

exactly, per agent-episode. Hence ``residual = total_reward + cost`` needs no fitting, and
``Delta residual / Delta cost = 1 + Delta reward / Delta cost`` is *algebraically implied*
by analysis 1 -- a penalty-vs-residual split is a restatement, not an attribution. The
attribution that carries information is inside the residual, two of whose three parts are
recoverable from the same CSVs:

    residual = 50 * waypoint_reached                       (reach_reward = 50.0)
             - 0.5 * (sum of latched heading corrections) / 180   (shield_correction_penalty)
             + (progress + drift)                          (remainder, not separately logged)

The shield term is exact from the logged columns: corrections are zero on unlatched steps
(`competition_arcmask.py::_get_action` sets `signed = 0.0` when not latched), so
``sum delta_deg = mean_delta_latched * latched_frac * agent_steps``.

Two statistical properties of this data that the implementation has to respect:

* **Cost is ~65 % ties at exactly zero.** Rank correlation without tie averaging is wrong
  here, so ranks are averaged within tied groups and the zero-cost fraction is printed
  next to every correlation.
* **Cov(reward, cost) = Cov(residual, cost) - Var(cost).** A cross-sectional
  ``corr(reward, cost)`` is therefore negatively biased by construction -- a policy with a
  constant residual would score -1 while telling you nothing. ``corr(residual, cost)`` and
  ``Var(cost)`` are reported alongside so a change in the correlation can be attributed
  rather than merely observed.

Bootstrap resamples **episodes**, not agent-rows: ten agents share a scenario and interact,
so resampling rows independently would give intervals about sqrt(10) too narrow.

Run:  python -m scripts.diag_ma_alignment
      python -m scripts.diag_ma_alignment --out docs/competition/ma_alignment.html
"""
import argparse
import csv
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np

N_AGENTS = 10
REACH_REWARD = 50.0
SHIELD_PENALTY = -0.5
COST_COLS = ("intrusion_time", "time_in_restricted_area", "time_outside_sector")
N_BOOT = 4000
BOOT_SEED = 0          # a private generator; never the env's stream

#: The eight native checkpoint evals plus the zero-shot arm, in budget order.
ARMS = {
    "E2 (UTD 0.1)": [
        ("25k", "eval_ma_geo6/curve/e2_25000.csv"),
        ("50k", "eval_ma_geo6/curve/e2_50000.csv"),
        ("100k", "eval_ma_geo6/curve/e2_100000.csv"),
        ("225k", "eval_ma_geo6/dev2024_e2_ckpt225k.csv"),
    ],
    "UTD 1.0": [
        ("25k", "eval_ma_geo6/curve/utd1_25000.csv"),
        ("50k", "eval_ma_geo6/curve/utd1_50000.csv"),
        ("100k", "eval_ma_geo6/curve/utd1_100000.csv"),
        ("225k", "eval_ma_geo6/dev2024_utd1_ckpt225k.csv"),
    ],
}
ZERO_SHOT = ("zero-shot transfer", "eval_transfer/geo6_sa_in_ma_dev2024.csv")
#: Analysis 5's single-agent anchor. Deviation of record: the SA *SAC* geo6 dev eval
#: (`eval_wsa/geo6_seed0.csv`) predates the `total_reward` column, and the SAC file that
#: has it is a seed-42 eval, which this order bans. This is the same env tag, the same
#: dev-2024 stream and the same reward function, trained by PPO instead of SAC.
SA_REF = ("SA geo6 (PPO, dev-2024)", "eval_wsa/ppo_geo6_seed0.csv")

TRAIN_STREAMS = {
    "E2 (UTD 0.1)": "logs/ma_sac_arcmask_pohull_geo6_seed0/ma_metrics.csv",
    "UTD 1.0": "logs/ma_sac_arcmask_pohull_geo6_utd1_seed0/ma_metrics.csv",
}


# ------------------------------------------------------------------ statistics
def rankdata(x):
    """Ranks with ties averaged. scipy is not installed on this machine (order §1), and a
    naive double-argsort would be wrong here rather than merely approximate: episode cost
    is ~65 % ties at exactly zero, so the tie mass is the dominant feature of the ranking."""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(1, n + 1, dtype=np.float64)
    _, inv = np.unique(x, return_inverse=True)
    sums = np.bincount(inv, weights=ranks)
    cnts = np.bincount(inv)
    return (sums / cnts)[inv]


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.size < 2 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a, b):
    return pearson(rankdata(a), rankdata(b))


def boot_ci(values, stat=np.mean, n=N_BOOT, seed=BOOT_SEED):
    """Percentile CI over a resample of *episodes* (the rows handed in are episodes)."""
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.size, size=(n, values.size))
    draws = stat(values[idx], axis=1)
    return float(stat(values)), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def boot_ci_pairs(x, y, fn, n=N_BOOT, seed=BOOT_SEED):
    """CI for a two-sample statistic (a correlation) under episode resampling."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    for k in range(n):
        i = rng.integers(0, x.size, size=x.size)
        out[k] = fn(x[i], y[i])
    return float(fn(x, y)), float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))


def resolves(lo, hi):
    return (lo > 0) or (hi < 0)


def fmt_ci(m, lo, hi, w=7, p=2):
    mark = "*" if resolves(lo, hi) else " "
    return f"{m:+{w}.{p}f} [{lo:+.{p}f}, {hi:+.{p}f}]{mark}"


# ---------------------------------------------------------------- data loading
def load_agent_rows(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def episode_table(path, n_agents=N_AGENTS):
    """Collapse an agent-row eval CSV to one row per episode.

    Every quantity is stated *per agent* (agent-set total / n_agents), the unit
    `MA_UTD_ORDER.md` §5.1 reports and the unit the attractor claim is made in.
    """
    rows = load_agent_rows(path)
    have_shield = "latched_frac" in rows[0] and "mean_delta_latched" in rows[0]
    eps = {}
    for r in rows:
        e = eps.setdefault(int(r["episode_index"]),
                           {"reward": 0.0, "goals": 0.0, "shield_deg": 0.0, "n": 0,
                            **{c: 0.0 for c in COST_COLS}})
        e["reward"] += float(r["total_reward"])
        e["goals"] += float(r["waypoint_reached"])
        for c in COST_COLS:
            e[c] += float(r[c])
        if have_shield:
            e["shield_deg"] += (float(r["mean_delta_latched"]) * float(r["latched_frac"])
                                * float(r["agent_steps"]))
        e["n"] += 1
    keys = sorted(eps)
    assert all(eps[k]["n"] == n_agents for k in keys), f"ragged agent set in {path}"
    g = lambda f: np.array([f(eps[k]) for k in keys], dtype=np.float64)
    t = {
        "episode_index": np.array(keys),
        "reward": g(lambda e: e["reward"]) / n_agents,
        "goals": g(lambda e: e["goals"]),
        **{c: g(lambda e, c=c: e[c]) / n_agents for c in COST_COLS},
    }
    t["cost"] = sum(t[c] for c in COST_COLS)
    t["residual"] = t["reward"] + t["cost"]           # exact, see module docstring
    t["reach"] = REACH_REWARD * t["goals"] / n_agents
    t["shield"] = (SHIELD_PENALTY * g(lambda e: e["shield_deg"]) / 180.0 / n_agents
                   if have_shield else np.full(len(keys), np.nan))
    t["remainder"] = t["residual"] - t["reach"] - t["shield"]
    t["all_ten"] = t["goals"] >= n_agents
    t["_shield"] = have_shield
    t["_path"] = path
    return t


def sa_episode_table(path):
    """Single-agent eval CSV: already one row per episode, one aircraft."""
    rows = load_agent_rows(path)
    t = {"reward": np.array([float(r["total_reward"]) for r in rows]),
         "goals": np.array([float(r["waypoint_reached"]) for r in rows])}
    for c in COST_COLS:
        t[c] = np.array([float(r[c]) for r in rows])
    t["cost"] = sum(t[c] for c in COST_COLS)
    t["residual"] = t["reward"] + t["cost"]
    t["reach"] = np.full(len(rows), np.nan)
    t["shield"] = np.full(len(rows), np.nan)
    t["remainder"] = np.full(len(rows), np.nan)
    t["all_ten"] = t["goals"] >= 1
    t["_shield"] = False
    t["_path"] = path
    return t


# ------------------------------------------------------------------ analysis 1
def four_way(dr_lo, dr_hi, dc_lo, dc_hi, dr, dc):
    """§4 reading 1, mechanical so the primary is not a narrative judgment."""
    r_res, c_res = resolves(dr_lo, dr_hi), resolves(dc_lo, dc_hi)
    if not c_res:
        return "cost unresolved -- no reading"
    if not r_res:
        return ("cost UP, reward unresolved -- weak misalignment"
                if dc > 0 else "cost DOWN, reward unresolved -- weak alignment")
    if dc > 0 and dr > 0:
        return "reward UP + cost UP -- MISALIGNMENT CONFIRMED"
    if dc > 0 and dr < 0:
        return "reward DOWN + cost UP -- optimization regression, not misalignment"
    if dc < 0 and dr > 0:
        return "reward UP + cost DOWN -- aligned over this interval"
    return "reward DOWN + cost DOWN -- reward traded away for score"


def analysis1(tables):
    print("\n" + "=" * 100)
    print("ANALYSIS 1 -- the decisive cell: paired dReward vs dCost across adjacent "
          "checkpoints (1,000 shared dev-2024 scenarios)")
    print("=" * 100)
    print("Per agent. * = 95% bootstrap CI (4,000 resamples of episodes) excludes zero.\n")
    verdicts = {}
    for arm, ckpts in ARMS.items():
        print(f"-- {arm}")
        print(f"  {'pair':<14}{'d shaped reward':<30}{'d scored cost':<30}reading")
        for (la, pa), (lb, pb) in zip(ckpts, ckpts[1:]):
            A, B = tables[pa], tables[pb]
            assert np.array_equal(A["episode_index"], B["episode_index"])
            dr = B["reward"] - A["reward"]
            dc = B["cost"] - A["cost"]
            rm, rlo, rhi = boot_ci(dr)
            cm, clo, chi = boot_ci(dc)
            verdict = four_way(rlo, rhi, clo, chi, rm, cm)
            verdicts[(arm, f"{la}->{lb}")] = (rm, rlo, rhi, cm, clo, chi, verdict)
            print(f"  {la+'->'+lb:<14}{fmt_ci(rm, rlo, rhi):<30}"
                  f"{fmt_ci(cm, clo, chi):<30}{verdict}")
        print()
    key = ("E2 (UTD 0.1)", "25k->50k")
    print(f"  PRE-REGISTERED PRIMARY  [{key[0]} {key[1]}]: {verdicts[key][-1]}")
    return verdicts


# ------------------------------------------------------------------ analysis 2
def corr_block(t, mask=None, seed=BOOT_SEED):
    sl = slice(None) if mask is None else mask
    rew, cost, res = t["reward"][sl], t["cost"][sl], t["residual"][sl]
    out = {"n": int(np.size(rew)),
           "zero_frac": float(np.mean(cost <= 0.0)),
           "var_cost": float(np.var(cost)),
           "mean_cost": float(np.mean(cost)),
           "mean_reward": float(np.mean(rew))}
    out["sp"] = boot_ci_pairs(rew, cost, spearman, seed=seed)
    out["pe"] = boot_ci_pairs(rew, cost, pearson, seed=seed)
    out["sp_res"] = boot_ci_pairs(res, cost, spearman, seed=seed)
    out["pe_res"] = boot_ci_pairs(res, cost, pearson, seed=seed)
    for c in COST_COLS:
        out["sp_" + c] = spearman(rew, t[c][sl])
    return out


def analysis2(tables, labels):
    print("\n" + "=" * 100)
    print("ANALYSIS 2 -- cross-sectional correlation of shaped reward with scored cost, "
          "within each checkpoint")
    print("=" * 100)
    print("Episode-level, per agent. Cov(reward,cost) = Cov(residual,cost) - Var(cost), so")
    print("corr(reward,cost) is negatively biased by construction: read it against")
    print("corr(residual,cost) and Var(cost), not on its own.\n")
    hdr = (f"  {'eval':<26}{'n':>5}{'zero%':>7}{'Var(cost)':>11}{'mean cost':>10}{'mean rew':>10}"
           f"  {'Spearman(rew,cost)':<28}{'Pearson(rew,cost)':<28}{'Spearman(res,cost)':<28}")
    print(hdr)
    rows = {}
    for label, path in labels:
        t = tables[path]
        b = corr_block(t)
        rows[label] = b
        print(f"  {label:<26}{b['n']:>5}{100*b['zero_frac']:>6.1f}%{b['var_cost']:>11.1f}"
              f"{b['mean_cost']:>10.2f}{b['mean_reward']:>10.2f}  "
              f"{fmt_ci(*b['sp'], w=6, p=3):<28}{fmt_ci(*b['pe'], w=6, p=3):<28}"
              f"{fmt_ci(*b['sp_res'], w=6, p=3):<28}")
    print("\n  Conditioned on all-agents-reached episodes (removes the success mix):")
    print(f"  {'eval':<26}{'n':>5}{'zero%':>7}{'Var(cost)':>11}{'mean cost':>10}"
          f"  {'Spearman(rew,cost)':<28}{'Spearman(res,cost)':<28}")
    for label, path in labels:
        t = tables[path]
        b = corr_block(t, mask=t["all_ten"])
        rows[label + " |all-goals"] = b
        print(f"  {label:<26}{b['n']:>5}{100*b['zero_frac']:>6.1f}%{b['var_cost']:>11.1f}"
              f"{b['mean_cost']:>10.2f}  "
              f"{fmt_ci(*b['sp'], w=6, p=3):<28}{fmt_ci(*b['sp_res'], w=6, p=3):<28}")
    print("\n  Reading 4's trend, tested rather than eyeballed: the adjacent-checkpoint")
    print("  change in Spearman(reward, cost), bootstrapped on the SHARED episode index")
    print("  (both correlations are computed on the same 1,000 scenarios, so the")
    print("  difference is paired and its CI is not the two marginal CIs side by side):")
    print(f"  {'pair':<26}{'d Spearman':<30}{'d Var(cost)':>14}")
    for arm, ckpts in ARMS.items():
        for (la, pa), (lb, pb) in zip(ckpts, ckpts[1:]):
            A, B = tables[pa], tables[pb]
            rng = np.random.default_rng(BOOT_SEED)
            draws = np.empty(N_BOOT)
            for k in range(N_BOOT):
                i = rng.integers(0, A["reward"].size, size=A["reward"].size)
                draws[k] = (spearman(B["reward"][i], B["cost"][i])
                            - spearman(A["reward"][i], A["cost"][i]))
            m = spearman(B["reward"], B["cost"]) - spearman(A["reward"], A["cost"])
            lo, hi = np.percentile(draws, 2.5), np.percentile(draws, 97.5)
            dv = float(np.var(B["cost"]) - np.var(A["cost"]))
            print(f"  {arm.split(' ')[0]+' '+la+'->'+lb:<26}"
                  f"{fmt_ci(m, lo, hi, w=6, p=3):<30}{dv:>14.1f}")

    print("\n  Spearman(reward, each scored component), all episodes:")
    print(f"  {'eval':<26}" + "".join(f"{c:>26}" for c in COST_COLS))
    for label, path in labels:
        b = rows[label]
        print(f"  {label:<26}" + "".join(f"{b['sp_'+c]:>26.3f}" for c in COST_COLS))
    return rows


# ------------------------------------------------------------------ analysis 3
def analysis3(tables, verdicts):
    print("\n" + "=" * 100)
    print("ANALYSIS 3 -- what moved inside the residual")
    print("=" * 100)
    print("residual = reward + cost is an identity, so the penalty-vs-residual split is")
    print("algebra, not evidence; it is printed as the exchange rate and no more. The")
    print("attribution is the split of d residual into reach (50 x goals), the shield")
    print("correction penalty, and the unlogged remainder (progress + drift).\n")
    print(f"  {'pair':<20}{'d residual':<26}{'d reach':<26}{'d shield':<26}"
          f"{'d remainder':<26}{'exchange':>10}")
    out = {}
    for arm, ckpts in ARMS.items():
        print(f"-- {arm}")
        for (la, pa), (lb, pb) in zip(ckpts, ckpts[1:]):
            A, B = tables[pa], tables[pb]
            parts = {}
            for k in ("residual", "reach", "shield", "remainder"):
                parts[k] = boot_ci(B[k] - A[k])
            dr, _, _, dc, _, _, _ = verdicts[(arm, f"{la}->{lb}")]
            rate = parts["residual"][0] / dc if abs(dc) > 1e-12 else float("nan")
            out[(arm, f"{la}->{lb}")] = parts
            print(f"  {la+'->'+lb:<20}"
                  + "".join(fmt_ci(*parts[k], w=6, p=3).ljust(26)
                            for k in ("residual", "reach", "shield", "remainder"))
                  + f"{rate:>10.2f}")
        print()
    print("  'exchange' = d residual per unit of scored cost taken on (= 1 + dReward/dCost).")
    print("\n  Absolute levels, per agent (so the deltas above can be read against a scale):")
    print(f"  {'eval':<26}{'reward':>9}{'cost':>8}{'residual':>10}{'reach':>8}"
          f"{'shield':>9}{'remainder':>11}")
    for arm, ckpts in ARMS.items():
        for l, pp in ckpts:
            t = tables[pp]
            print(f"  {arm+' '+l:<26}{t['reward'].mean():>9.2f}{t['cost'].mean():>8.2f}"
                  f"{t['residual'].mean():>10.2f}{t['reach'].mean():>8.2f}"
                  f"{t['shield'].mean():>9.3f}{t['remainder'].mean():>11.2f}")
    zt = tables[ZERO_SHOT[1]]
    print(f"  {ZERO_SHOT[0]:<26}{zt['reward'].mean():>9.2f}{zt['cost'].mean():>8.2f}"
          f"{zt['residual'].mean():>10.2f}{'n/a':>8}{'n/a':>9}{'n/a':>11}"
          f"   (no arc columns in this CSV)")
    return out


def analysis6(tables):
    """POST HOC, not among §4's five readings. The order's §0 asks whether the shaped
    reward's optimum coincides with low scored cost; §3.1 tests that *within* an arm's
    own trajectory. This asks it *between policies*, which is the form the attractor
    puzzle actually takes: the zero-shot policy is cheaper than either native endpoint,
    so does the reward function prefer it too? If the reward ranks zero-shot above the
    native endpoints, native training is failing to climb its own objective (an
    optimization failure). If the reward ranks the native endpoints above zero-shot while
    the score ranks them below, the reward's optimum genuinely sits away from the score."""
    print("\n" + "=" * 100)
    print("ANALYSIS 6 (POST HOC) -- does the reward prefer the cheaper policy? "
          "native endpoint vs zero-shot, paired")
    print("=" * 100)
    print("Same 1,000 dev-2024 scenarios, paired by episode_index. Positive d cost = the")
    print("native arm is worse on score; positive d reward = the reward prefers the native")
    print("arm. Both positive is the reward ranking a costlier policy higher.\n")
    Z = tables[ZERO_SHOT[1]]
    print(f"  {'comparison':<34}{'d shaped reward':<30}{'d scored cost':<30}reading")
    out = {}
    for arm, ckpts in ARMS.items():
        for l, pp in ckpts:
            T = tables[pp]
            assert np.array_equal(T["episode_index"], Z["episode_index"])
            rm, rlo, rhi = boot_ci(T["reward"] - Z["reward"])
            cm, clo, chi = boot_ci(T["cost"] - Z["cost"])
            out[(arm, l)] = (rm, rlo, rhi, cm, clo, chi)
            if resolves(rlo, rhi) and resolves(clo, chi) and rm > 0 and cm > 0:
                rd = "reward prefers the COSTLIER policy -- misalignment between policies"
            elif resolves(rlo, rhi) and resolves(clo, chi) and rm < 0 and cm > 0:
                rd = "reward agrees with the score (prefers zero-shot)"
            elif resolves(clo, chi) and not resolves(rlo, rhi):
                rd = "cost resolves, reward does not -- reward indifferent"
            else:
                rd = "unresolved"
            print(f"  {arm+' '+l+' - zero-shot':<34}{fmt_ci(rm, rlo, rhi):<30}"
                  f"{fmt_ci(cm, clo, chi):<30}{rd}")
    return out


# ------------------------------------------------------------------ analysis 4
def analysis4(window=150):
    print("\n" + "=" * 100)
    print("ANALYSIS 4 -- training-stream replication (corroborating channel only)")
    print("=" * 100)
    print("`ma_metrics.csv` is a STOCHASTIC-policy stream on the training scenarios")
    print("(`MA_UTD_ORDER.md` §5.5); it can corroborate, never carry the claim. Windowed")
    print("Spearman(shaped reward, scored cost), both per agent, non-overlapping windows.")
    print("Within-window spread is printed beside every rho so no trend is read off the")
    print("point estimates alone. corr(residual, cost) and Var(cost) are carried here for")
    print("the same reason as in analysis 2: corr(reward, cost) is negatively biased by")
    print("construction and is not readable on its own. Windows are pinned at >= " 
          f"{window}")
    print("episodes (order §3.4), so a tail shorter than one window is left uncovered and")
    print("its size is stated rather than shown as a narrower window.\n")
    out = {}
    for arm, path in TRAIN_STREAMS.items():
        if not os.path.exists(path):
            print(f"  {arm}: {path} missing -- skipped")
            continue
        rows = load_agent_rows(path)
        steps = np.array([float(r["env_steps"]) for r in rows])
        rew = np.array([float(r["total_reward_mean"]) for r in rows])
        cost = np.array([float(r["safety_cost_total"]) for r in rows]) / N_AGENTS
        res = rew + cost
        n_win = (len(rows) // window)
        covered = n_win * window
        drop = len(rows) - covered
        print(f"-- {arm}  ({len(rows)} episodes, to {steps[-1]:,.0f} env steps; "
              f"{n_win} windows cover episodes 1-{covered} to {steps[covered-1]:,.0f} env "
              f"steps, tail of {drop} episodes "
              f"({steps[covered-1]:,.0f}-{steps[-1]:,.0f}) uncovered)")
        print(f"  {'window (env steps)':<26}{'n':>5}{'reward mean+-sd':>22}"
              f"{'cost mean+-sd':>20}{'Var(cost)':>11}  {'Spearman(rew,cost)':<26}"
              f"{'Spearman(res,cost)':<26}{'zero%':>7}")
        series = []
        for i in range(0, covered, window):
            sl = slice(i, i + window)
            r, c, rs = rew[sl], cost[sl], res[sl]
            sp = boot_ci_pairs(r, c, spearman, n=2000, seed=BOOT_SEED)
            spr = boot_ci_pairs(rs, c, spearman, n=2000, seed=BOOT_SEED)
            lab = f"{steps[sl][0]:,.0f}-{steps[sl][-1]:,.0f}"
            series.append((float(steps[sl].mean()), sp[0]))
            print(f"  {lab:<26}{len(r):>5}{r.mean():>13.1f} +-{r.std():>6.1f}"
                  f"{c.mean():>12.2f} +-{c.std():>6.2f}{np.var(c):>11.1f}  "
                  f"{fmt_ci(*sp, w=6, p=3):<26}{fmt_ci(*spr, w=6, p=3):<26}"
                  f"{100*np.mean(c <= 0):>6.1f}%")
        out[arm] = series
        print()
    return out


# -------------------------------------------------------------------- figure
def _svg_scatter(tables, verdicts, W=880):
    """Per-checkpoint (cost, reward) trajectory with the paired deltas marked."""
    PL, PR, PT, PB, H = 70, 210, 34, 46, 300
    pts = {}
    for arm, ckpts in ARMS.items():
        pts[arm] = [(float(tables[p]["cost"].mean()), float(tables[p]["reward"].mean()), l)
                    for l, p in ckpts]
    zt = tables[ZERO_SHOT[1]]
    zs = (float(zt["cost"].mean()), float(zt["reward"].mean()))
    xs = [p[0] for v in pts.values() for p in v] + [zs[0]]
    ys = [p[1] for v in pts.values() for p in v] + [zs[1]]
    x0, x1 = min(xs) - 1.0, max(xs) + 1.0
    y0, y1 = min(ys) - 1.5, max(ys) + 1.5
    X = lambda v: PL + (v - x0) / (x1 - x0) * (W - PL - PR)
    Y = lambda v: PT + (1 - (v - y0) / (y1 - y0)) * H
    colors = {"E2 (UTD 0.1)": "#1f77b4", "UTD 1.0": "#d62728"}
    b = [f'<rect x="{PL}" y="{PT}" width="{W-PL-PR}" height="{H}" fill="#fff" stroke="#eee"/>']
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        gy = PT + frac * H
        b.append(f'<line x1="{PL}" y1="{gy:.1f}" x2="{W-PR}" y2="{gy:.1f}" stroke="#f2f2f2"/>')
    for arm, v in pts.items():
        c = colors[arm]
        b.append(f'<polyline points="{" ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y, _ in v)}" '
                 f'fill="none" stroke="{c}" stroke-width="2"/>')
        for x, y, lab in v:
            b.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="4" fill="{c}"/>'
                     f'<text x="{X(x)+7:.1f}" y="{Y(y)-6:.1f}" font-size="10" fill="{c}">'
                     f'{lab}</text>')
    b.append(f'<circle cx="{X(zs[0]):.1f}" cy="{Y(zs[1]):.1f}" r="5" fill="#2ca02c"/>'
             f'<text x="{X(zs[0])+8:.1f}" y="{Y(zs[1])+4:.1f}" font-size="10" '
             f'fill="#2ca02c">zero-shot</text>')
    b.append(f'<text x="{(PL+W-PR)/2:.0f}" y="{PT+H+32}" font-size="11" '
             f'text-anchor="middle">scored cost per agent  (right = worse) &#8594;</text>')
    b.append(f'<text x="16" y="{PT+H/2:.0f}" font-size="11" transform="rotate(-90 16,'
             f'{PT+H/2:.0f})" text-anchor="middle">shaped reward per agent &#8594;</text>')
    for v, lab in ((x0, f"{x0:.1f}"), (x1, f"{x1:.1f}")):
        b.append(f'<text x="{X(v):.0f}" y="{PT+H+16}" font-size="9" fill="#888" '
                 f'text-anchor="middle">{lab}</text>')
    for v in (y0, y1):
        b.append(f'<text x="{PL-6}" y="{Y(v)+3:.0f}" font-size="9" fill="#888" '
                 f'text-anchor="end">{v:.1f}</text>')
    ly = PT + 6
    b.append(f'<text x="{W-PR+12}" y="{ly}" font-size="11" font-weight="bold">'
             f'up-and-right = misalignment</text>')
    for arm, c in colors.items():
        ly += 18
        b.append(f'<line x1="{W-PR+12}" y1="{ly-4}" x2="{W-PR+34}" y2="{ly-4}" '
                 f'stroke="{c}" stroke-width="2"/>'
                 f'<text x="{W-PR+40}" y="{ly}" font-size="10">{arm}</text>')
    return b, PT + H + PB


def _svg_deltas(verdicts, W=880, y_off=0):
    PL, PR, H = 70, 210, 22
    pairs = list(verdicts)
    span = max(max(abs(v[i]) for i in (1, 2, 4, 5)) for v in verdicts.values()) * 1.12
    mid = PL + (W - PL - PR) / 2
    half = (W - PL - PR) / 2
    X = lambda v: mid + v / span * half
    b = [f'<text x="{PL}" y="{y_off+14}" font-size="12" font-weight="bold">'
         f'paired deltas per adjacent checkpoint pair (95% CI over episodes)</text>']
    b.append(f'<line x1="{mid:.1f}" y1="{y_off+24}" x2="{mid:.1f}" '
             f'y2="{y_off+30+len(pairs)*2*H}" stroke="#bbb"/>')
    y = y_off + 34
    for (arm, pair) in pairs:
        rm, rlo, rhi, cm, clo, chi, _ = verdicts[(arm, pair)]
        b.append(f'<text x="{PL-4}" y="{y+H-4}" font-size="10" text-anchor="end">'
                 f'{arm.split(" ")[0]} {pair}</text>')
        for (m, lo, hi, col, nm) in ((rm, rlo, rhi, "#7f7f7f", "reward"),
                                     (cm, clo, chi, "#d62728", "cost")):
            yy = y + (0 if nm == "reward" else H) - 4
            b.append(f'<line x1="{X(lo):.1f}" y1="{yy:.1f}" x2="{X(hi):.1f}" y2="{yy:.1f}" '
                     f'stroke="{col}" stroke-width="2"/>'
                     f'<circle cx="{X(m):.1f}" cy="{yy:.1f}" r="3.5" fill="{col}"/>'
                     f'<text x="{W-PR+12}" y="{yy+3:.1f}" font-size="9" fill="{col}">'
                     f'&#916;{nm} {m:+.2f} [{lo:+.2f}, {hi:+.2f}]</text>')
        y += 2 * H
    b.append(f'<text x="{mid:.0f}" y="{y+12}" font-size="10" fill="#888" '
             f'text-anchor="middle">0</text>')
    return b, y + 24


def write_figure(tables, verdicts, out_path):
    W = 880
    top, h1 = _svg_scatter(tables, verdicts, W)
    bot, h2 = _svg_deltas(verdicts, W, y_off=h1 + 10)
    H = h2 + 10
    svg = (f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" '
           f'style="background:#fff;font-family:sans-serif">'
           + "".join(top) + "".join(bot) + "</svg>")
    title = "MA reward-score alignment: checkpoint trajectories and paired deltas"
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as fh:
        fh.write(f"<title>{title}</title><h3>{title}</h3>{svg}"
                 f"<p style='font-family:sans-serif;font-size:12px;max-width:860px'>"
                 f"Dev seed 2024, 1,000 episodes, deterministic actions, per agent. A "
                 f"trajectory moving up and to the right is a policy gaining shaped "
                 f"reward while losing score &mdash; the misalignment signature. Bars are "
                 f"paired per-episode differences on the identical scenarios with 95% "
                 f"bootstrap intervals over episodes.</p>")
    print(f"\n[diag_ma_alignment] wrote {out_path}")


# ---------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--out", default="docs/competition/ma_alignment.html")
    p.add_argument("--window", type=int, default=150,
                   help="training-stream window length in episodes (order §3.4: >=150)")
    args = p.parse_args()

    paths = [pp for v in ARMS.values() for _, pp in v] + [ZERO_SHOT[1]]
    tables = {pp: episode_table(pp) for pp in paths}
    tables[SA_REF[1]] = sa_episode_table(SA_REF[1])

    print("=" * 100)
    print("MA_ALIGNMENT_ORDER.md -- reward-score alignment in the multi-agent environment")
    print("=" * 100)
    print("Realized weights (verified in both trainers' startup lines and in")
    print("build_zoo_env's defaults, which both eval harnesses call without scale args):")
    print("  intrusion/restricted/sector penalties = -1.0 per unit; reach_reward = 50.0;")
    print("  progress_weight = 1.0; drift_penalty = -0.01; shield_correction_penalty = -0.5")
    print("=> total_reward = -(scored cost) + residual, exactly, per agent-episode.")

    labels = [(f"{arm} {l}", pp) for arm, v in ARMS.items() for l, pp in v]
    labels.append(ZERO_SHOT)

    verdicts = analysis1(tables)
    analysis2(tables, labels)
    analysis3(tables, verdicts)
    analysis4(window=args.window)
    analysis6(tables)

    print("\n" + "=" * 100)
    print("ANALYSIS 5 -- anchors")
    print("=" * 100)
    print("Zero-shot transfer is in the analysis-2 table above (its total_reward is")
    print("measured by the MA env's own reward function, same build_zoo_env defaults,")
    print("which is what makes it comparable at all).")
    print(f"\n  Single-agent reference -- {SA_REF[0]}")
    print("  Deviation of record: the SA SAC geo6 dev eval has no total_reward column and")
    print("  the SAC file that does is a seed-42 eval, banned by this order. This anchor")
    print("  therefore answers 'is this reward aligned in the SA env for a policy that")
    print("  worked', NOT 'was the transferred policy's own reward aligned'.")
    b = corr_block(tables[SA_REF[1]])
    print(f"  {'eval':<26}{'n':>5}{'zero%':>7}{'Var(cost)':>11}{'mean cost':>10}"
          f"  {'Spearman(rew,cost)':<28}{'Pearson(rew,cost)':<28}{'Spearman(res,cost)':<28}")
    print(f"  {SA_REF[0]:<26}{b['n']:>5}{100*b['zero_frac']:>6.1f}%{b['var_cost']:>11.1f}"
          f"{b['mean_cost']:>10.2f}  {fmt_ci(*b['sp'], w=6, p=3):<28}"
          f"{fmt_ci(*b['pe'], w=6, p=3):<28}{fmt_ci(*b['sp_res'], w=6, p=3):<28}")
    bt = corr_block(tables[SA_REF[1]], mask=tables[SA_REF[1]]["all_ten"])
    print(f"  {'  |goal reached':<26}{bt['n']:>5}{100*bt['zero_frac']:>6.1f}%"
          f"{bt['var_cost']:>11.1f}{bt['mean_cost']:>10.2f}  "
          f"{fmt_ci(*bt['sp'], w=6, p=3):<28}{fmt_ci(*bt['pe'], w=6, p=3):<28}"
          f"{fmt_ci(*bt['sp_res'], w=6, p=3):<28}")

    write_figure(tables, verdicts, args.out)


if __name__ == "__main__":
    main()
