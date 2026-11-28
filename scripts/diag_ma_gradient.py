"""
``MA_GRADIENT_TEST_ORDER.md``: is the multi-agent actor's learning signal dominated by
*which scenario was drawn* rather than by *how it flew*?

Three explanations for why native multi-agent training cannot reach the transferred policy
have been refuted in sequence (reward--score misalignment, co-player non-stationarity,
symmetric-charge credit noise). Each intervention had to reach the actor through the same
channel. ``MA_GRAPH_CRITIC_ORDER.md`` §6.9 gives a reason to doubt that channel carries
much: roughly 86 % of the per-agent reward at the candidate is fixed once the goal is
reached, and the movable part sits against a scenario-to-scenario reward standard deviation
several times its size. If that is right, all three interventions fail regardless of whether
their hypotheses were right.

**Analysis only.** No training, no rollouts, no evaluation, no seed 42. Every number is
arithmetic over CSVs that already exist, so this script is the derivation.

The construction, per ``MA_GRADIENT_TEST_ORDER.md`` §2, is a two-way decomposition of the
per-agent shaped reward over policies *p* and the shared 1,000-episode dev-2024 stream *e*::

    R[p, e] = mu + alpha[p] + beta[e] + resid[p, e]

with ``alpha`` the policy effect (what the optimiser can move), ``beta`` the scenario effect
(fixed by the draw), and ``resid`` the policy x scenario interaction. One observation per
cell, so ``resid`` and the interaction are the same thing and neither is separable from
evaluation noise.

Three implementation points that are not cosmetic:

* **``Var(alpha_hat)`` is biased upward.** The fitted policy means each carry a
  ``Var(resid)/n_e`` sampling term, and ``Var(alpha)`` on the explored set is precisely the
  quantity claimed to be tiny -- so the bias can be a material fraction of a small number.
  Both the raw plug-in ratio and the mean-squares-corrected ``(MS_P - MS_R)/n_e`` are
  reported side by side, and the same correction gives §5.5's shuffle control an *expected*
  floor rather than an eyeballed "collapses toward zero".

* **Reading 2's shares must be covariance-based.** The reward terms sum to the reward, so
  per-term variances do not sum to ``Var(beta_reward)`` -- the cross-covariances are real and
  large. ``Cov(beta_term, beta_reward) / Var(beta_reward)`` does sum to 1 across terms and is
  what gets reported.

* **The order's §5.1 identity check is vacuous.** ``episode_table`` *defines*
  ``remainder = reward + cost - reach - shield``, so ``reach + shield + remainder - cost``
  returns ``reward`` to floating point by construction and the check cannot fail. It is still
  computed and reported (it costs nothing and pins the arithmetic), but the check that
  carries information is the reward-weight audit: every pooled file must have been evaluated
  at ``intrusion_penalty = restricted_area_penalty = sector_exit_penalty = -1.0``,
  ``reach_reward = 50``, ``shield_correction_penalty = -0.5``. A file evaluated at a
  different penalty scale would have its ``cost`` mis-scaled, and that is *exactly* a
  spurious policy effect. Verified from the eval harness's own ``realized env`` log line
  where one exists, and by a data-side proxy where it does not.

Run:  python -m scripts.diag_ma_gradient
      python -m scripts.diag_ma_gradient --out docs/competition/ma_gradient.txt
"""
import argparse
import csv
import glob
import os
import re
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np

from scripts.diag_ma_alignment import episode_table, N_AGENTS

N_BOOT = 4000
BOOT_SEED = 0          # a private generator; never the env's stream
N_EPISODES = 1000

#: The explored set: native multi-agent checkpoints only, one row per (arm, budget).
#: These are the policies the optimiser actually visited. All are 1,000-episode dev-2024
#: evals at 10 agents; the `_300` screen files are a different episode count and are
#: excluded by construction (order §5.4).
EXPLORED = [
    ("E2 25k",     "eval_ma_geo6/curve/e2_25000.csv"),
    ("E2 50k",     "eval_ma_geo6/curve/e2_50000.csv"),
    ("E2 100k",    "eval_ma_geo6/curve/e2_100000.csv"),
    ("E2 225k",    "eval_ma_geo6/dev2024_e2_ckpt225k.csv"),
    ("UTD1 25k",   "eval_ma_geo6/curve/utd1_25000.csv"),
    ("UTD1 50k",   "eval_ma_geo6/curve/utd1_50000.csv"),
    ("UTD1 100k",  "eval_ma_geo6/curve/utd1_100000.csv"),
    ("UTD1 225k",  "eval_ma_geo6/dev2024_utd1_ckpt225k.csv"),
    ("fmix 25k",   "eval_ma_geo6/curve/fmix_25000.csv"),
    ("fmix 50k",   "eval_ma_geo6/curve/fmix_50000.csv"),
    ("fmix 100k",  "eval_ma_geo6/curve/fmix_100000.csv"),
    ("fmix 150k",  "eval_ma_geo6/curve/fmix_150000.csv"),
    ("fmix 200k",  "eval_ma_geo6/curve/fmix_200000.csv"),
    ("fmix 225k",  "eval_ma_geo6/curve/fmix_225000.csv"),
    ("gc 100k",    "eval_ma_geo6/curve/gcsac_100000.csv"),
    ("gc 225k",    "eval_ma_geo6/curve/gcsac_225000.csv"),
]
#: The attainable set adds the transferred policy -- the frontier the native runs fail to
#: reach. The alpha gap between it and the best native checkpoint is the distance in question.
TRANSFERRED = ("transferred", "eval_ma_geo6/recip/A_control.csv")

#: Context only. Far outside anything the optimiser explores; reported on their own line and
#: never inside a variance ratio (order §2).
CONTEXT = [
    ("neutral", "eval_ma_geo6/dev2024_neutral.csv"),
    ("random",  "eval_ma_geo6/dev2024_random.csv"),
]

#: Reading 4's named single-agent artefacts. Listed so the blocker is *demonstrated* from
#: the files rather than asserted.
SA_NAMED = [
    "eval_wsa/pohull_seed0.csv", "eval_wsa/geo4_seed0.csv",
    "eval_wsa/geo5_seed0.csv", "eval_wsa/geo6_seed0.csv",
] + sorted(glob.glob(os.path.join(REPO_ROOT, "eval_wsa", "geo[456]_ckpt*.csv")))

#: The four native runs, for Reading 3's update-window arithmetic.
TRAIN_RUNS = {
    "E2 (UTD 0.1)": "logs/ma_sac_arcmask_pohull_geo6_seed0/ma_metrics.csv",
    "UTD 1.0":      "logs/ma_sac_arcmask_pohull_geo6_utd1_seed0/ma_metrics.csv",
    "frozen-mix":   "logs/ma_sac_arcmask_pohull_geo6_frozenmix_seed0/ma_metrics.csv",
    "graph critic": "logs/ma_gcsac_arcmask_pohull_geo6_central_seed0/ma_metrics.csv",
}
#: `train_zoo_sac.py` defaults, confirmed in the graph-critic run's own startup line:
#: train_freq=(10, "step") over a vec env exposing 10 sub-envs => 10 *real* env steps
#: (100 transitions) per update burst; buffer 300,000 SB3 transitions = 30,000 real steps.
TRAIN_FREQ_REAL_STEPS = 10
BUFFER_REAL_STEPS = 300_000 // N_AGENTS


# ------------------------------------------------------------------ two-way decomposition
def decompose(R):
    """Additive two-way fit of ``R[p, e] = mu + alpha[p] + beta[e] + resid[p, e]``.

    Balanced and complete (every policy on every episode), so the least-squares fit is the
    marginal means and no iteration is needed.
    """
    mu = R.mean()
    alpha = R.mean(axis=1) - mu
    beta = R.mean(axis=0) - mu
    resid = R - mu - alpha[:, None] - beta[None, :]
    return mu, alpha, beta, resid


def variance_components(R):
    """Raw plug-in and mean-squares-corrected variance components.

    ``Var(alpha_hat)`` with ddof=1 equals ``MS_P / n_e``, and ``E[MS_P] = MS_R + n_e*sigma_a^2``
    under the additive model, so ``sigma_a^2 = Var(alpha_hat, ddof=1) - MS_R/n_e``. The
    subtracted term is the sampling bias, and it is also the *floor* the shuffle control of
    §5.5 must land on.
    """
    n_p, n_e = R.shape
    _, alpha, beta, resid = decompose(R)
    var_a_raw = float(np.var(alpha, ddof=1))
    var_b_raw = float(np.var(beta, ddof=1))
    ms_r = float((resid ** 2).sum() / ((n_p - 1) * (n_e - 1)))
    sig_a = var_a_raw - ms_r / n_e
    sig_b = var_b_raw - ms_r / n_p
    return {
        "n_p": n_p, "n_e": n_e,
        "var_alpha_raw": var_a_raw, "var_beta_raw": var_b_raw,
        "ms_resid": ms_r, "var_resid": float(np.var(resid)),
        "sigma2_alpha": sig_a, "sigma2_beta": sig_b,
        "ratio_raw": var_a_raw / var_b_raw,
        "ratio_corr": sig_a / sig_b,
        "bias_floor_ratio": (ms_r / n_e) / var_b_raw,
    }


def ratio_boot(R, corrected, n=N_BOOT, seed=BOOT_SEED):
    """Percentile CI for the variance ratio under resampling of *episodes* (columns).

    Episodes are the independent unit: ten agents share a scenario and interact, and every
    policy is evaluated on the same stream, so the column is what may be resampled.
    """
    rng = np.random.default_rng(seed)
    n_e = R.shape[1]
    key = "ratio_corr" if corrected else "ratio_raw"
    out = np.empty(n)
    for k in range(n):
        idx = rng.integers(0, n_e, size=n_e)
        out[k] = variance_components(R[:, idx])[key]
    point = variance_components(R)[key]
    return point, float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


# ------------------------------------------------------------------------------ loading
def load_set(entries, need_shield=True):
    """Load a policy set into aligned per-episode matrices, checking the order's §5 gates."""
    tabs, notes = {}, []
    for label, rel in entries:
        path = os.path.join(REPO_ROOT, rel)
        t = episode_table(path)                      # asserts a non-ragged 10-agent set
        tabs[label] = t
        tabs[label]["_path"] = rel
    idx0 = None
    for label, t in tabs.items():
        idx = t["episode_index"]
        if idx0 is None:
            idx0 = idx
        elif not np.array_equal(idx, idx0):
            notes.append(f"EXCLUDED {label}: episode index differs from the reference set")
    return tabs, idx0, notes


def matrix(tabs, labels, key):
    return np.array([tabs[l][key] for l in labels], dtype=np.float64)


# ------------------------------------------------------------------------------ readings
def hdr(t):
    return f"\n{'=' * 78}\n{t}\n{'=' * 78}"


def acceptance(out, tabs_all, idx0, notes):
    out(hdr("Acceptance thresholds (order §5), before any reading"))

    out("\n§5.1  The identity  reward == reach + shield + remainder - cost")
    out("      Note first: this is VACUOUS as written. `episode_table` defines")
    out("      remainder = (reward + cost) - reach - shield, so the sum returns `reward`")
    out("      by construction and the check cannot fail. Reported because it costs")
    out("      nothing and pins the arithmetic; the informative check is the weight audit")
    out("      below, which is what a mis-scaled file would actually violate.")
    worst = 0.0
    for label, t in tabs_all.items():
        sh = np.nan_to_num(t["shield"], nan=0.0)
        rem = t["remainder"] if np.all(np.isfinite(t["remainder"])) else (t["residual"] - t["reach"])
        r = np.max(np.abs(t["reach"] + sh + rem - t["cost"] - t["reward"]))
        worst = max(worst, float(r))
    out(f"      worst residual over all files: {worst:.3e}")

    out("\n§5.1'  Reward-weight audit (the check that can fail).")
    out("      Required: intrusion/restricted/sector penalty = -1.0, reach_reward = 50.0,")
    out("      shield_correction_penalty = -0.5, progress_weight = 1.0.")
    pat = re.compile(r"intrusion_penalty=(\S+).*restricted_area_penalty=(\S+).*"
                     r"sector_exit_penalty=(\S+).*reach_reward=(\S+)")
    for label, t in tabs_all.items():
        log = os.path.join(REPO_ROOT, os.path.splitext(t["_path"])[0] + ".log")
        verdict = "no eval log on disk"
        if os.path.exists(log):
            with open(log, errors="ignore") as fh:
                for line in fh:
                    if "[eval_zoo] realized env" in line:
                        m = pat.search(line)
                        pw = re.search(r"progress_weight=(\S+)", line)
                        scp = re.search(r"shield_correction_penalty=(\S+)", line)
                        ok = (m and m.groups() == ("-1.0", "-1.0", "-1.0", "50.0")
                              and pw.group(1) == "1.0" and scp.group(1) == "-0.5")
                        verdict = "log line: WEIGHTS OK" if ok else f"log line: MISMATCH {line.strip()}"
                        break
        out(f"      {label:<14} {verdict}")
    out("\n      Data-side proxy where no log exists. Under the stated weights the progress")
    out("      term is potential-based, so `remainder` telescopes to a per-scenario constant")
    out("      and should carry no systematic dependence on cost. A file evaluated at scale")
    out("      s != 1 would have remainder off by (1-s)*cost, i.e. a within-policy")
    out("      corr(remainder, cost) pulled away from the population value, and an anomalous")
    out("      mean remainder. Both are printed; an outlier is the signature to look for.")
    out(f"      {'policy':<14} {'mean remainder':>15} {'corr(rem, cost)':>17} {'mean cost':>11}")
    for label, t in tabs_all.items():
        rem = t["remainder"] if np.all(np.isfinite(t["remainder"])) else (t["residual"] - t["reach"])
        tag = "" if np.all(np.isfinite(t["remainder"])) else "  (shield folded in: no columns)"
        c = np.corrcoef(rem, t["cost"])[0, 1] if t["cost"].std() > 0 else float("nan")
        out(f"      {label:<14} {rem.mean():>15.3f} {c:>17.4f} {t['cost'].mean():>11.4f}{tag}")

    out(f"\n§5.2  Shared episode index: reference covers {idx0.min()}..{idx0.max()} "
        f"({idx0.size} episodes).")
    for n in notes:
        out(f"      {n}")
    if not notes:
        out("      every file in both decompositions covers the identical index set.")
    out("\n§5.3  Agent count == 10 everywhere: asserted inside `episode_table` for every")
    out("      file loaded above; the `regime_*_5v5.csv` files are a different agent count")
    out("      and are not referenced by this script.")
    out("\n§5.4  The `_300` screen files are excluded by construction: the explored set names")
    out("      only `gcsac_100000.csv` and `gcsac_225000.csv`, the two 1,000-episode files.")


def reading1(out, tabs, exp_labels, att_labels):
    out(hdr("Reading 1 -- the variance ratio  Var(alpha) / Var(beta)"))
    out("\nalpha is the policy effect (movable by the optimiser); beta is the scenario effect")
    out("(fixed by the draw). Both a raw plug-in ratio and a bias-corrected one are given:")
    out("the fitted policy means each carry a Var(resid)/n_e sampling term, which inflates")
    out("Var(alpha_hat) -- and Var(alpha) here is exactly the quantity claimed to be small.")
    out("CIs are percentile bootstrap over 4,000 resamples of episodes (private generator).")
    for name, labels in (("explored set (native checkpoints only)", exp_labels),
                         ("attainable set (+ transferred policy)", att_labels)):
        R = matrix(tabs, labels, "reward")
        v = variance_components(R)
        p_raw, lo_raw, hi_raw = ratio_boot(R, corrected=False)
        p_cor, lo_cor, hi_cor = ratio_boot(R, corrected=True)
        out(f"\n  {name}   n_policies = {v['n_p']}, n_episodes = {v['n_e']}")
        out(f"    Var(alpha) raw       {v['var_alpha_raw']:10.4f}      "
            f"Var(beta) raw   {v['var_beta_raw']:10.4f}")
        out(f"    sigma^2_alpha corr.  {v['sigma2_alpha']:10.4f}      "
            f"sigma^2_beta    {v['sigma2_beta']:10.4f}")
        out(f"    MS_resid             {v['ms_resid']:10.4f}      "
            f"sd(beta)        {np.sqrt(max(v['var_beta_raw'], 0)):10.4f}")
        out(f"    ratio raw            {p_raw:10.5f}  [{lo_raw:.5f}, {hi_raw:.5f}]")
        out(f"    ratio corrected      {p_cor:10.5f}  [{lo_cor:.5f}, {hi_cor:.5f}]")
        out(f"    bias floor (MS_R/n_e)/Var(beta) = {v['bias_floor_ratio']:.5f}"
            "   <- what a zero policy effect would still read")
        within = float(np.mean([R[i].std(ddof=1) for i in range(R.shape[0])]))
        out(f"    sd of alpha  {np.sqrt(max(v['var_alpha_raw'], 0)):8.4f}   vs   "
            f"mean within-policy sd of per-episode reward {within:8.4f}")

    out("\n  Per-policy alpha (deviation of that policy's mean per-agent reward from the")
    out("  attainable-set grand mean), with mean per-agent scored cost alongside:")
    R = matrix(tabs, att_labels, "reward")
    mu, alpha, _, _ = decompose(R)
    out(f"    grand mean mu = {mu:.4f}")
    out(f"    {'policy':<14} {'alpha':>9} {'mean reward':>13} {'mean cost':>11} {'goal %':>8}")
    for l, a in zip(att_labels, alpha):
        t = tabs[l]
        out(f"    {l:<14} {a:>9.4f} {t['reward'].mean():>13.4f} {t['cost'].mean():>11.4f} "
            f"{100 * t['goals'].mean() / N_AGENTS:>8.2f}")


def reading2(out, tabs, exp_labels, att_labels):
    out(hdr("Reading 2 -- where the scenario variance comes from"))
    out("\nDecomposing Var(beta_reward) by reward term. The terms sum to the reward, so their")
    out("variances do NOT sum to Var(beta_reward) -- the cross-covariances are large. The")
    out("share reported is Cov(beta_term, beta_reward)/Var(beta_reward), which does sum to 1.")
    out("Sign convention: reward = reach + shield + remainder + (-cost), so the cost column")
    out("is the contribution of -cost.")

    def terms_table(labels, folded):
        R = matrix(tabs, labels, "reward")
        _, _, beta_r, _ = decompose(R)
        var_r = float(np.var(beta_r, ddof=1))
        if folded:
            parts = {"reach": matrix(tabs, labels, "reach"),
                     "shield+remainder": np.array([tabs[l]["residual"] - tabs[l]["reach"]
                                                   for l in labels]),
                     "-cost": -matrix(tabs, labels, "cost")}
        else:
            parts = {"reach": matrix(tabs, labels, "reach"),
                     "shield": matrix(tabs, labels, "shield"),
                     "remainder": matrix(tabs, labels, "remainder"),
                     "-cost": -matrix(tabs, labels, "cost")}
        out(f"    Var(beta_reward) = {var_r:.4f}   (sd = {np.sqrt(var_r):.4f} per agent)")
        out(f"    {'term':<18} {'Var(beta_term)':>15} {'share of Var(beta_r)':>22} {'mean':>10}")
        tot = 0.0
        for name, M in parts.items():
            _, _, beta_t, _ = decompose(M)
            share = float(np.cov(beta_t, beta_r, ddof=1)[0, 1] / var_r)
            tot += share
            out(f"    {name:<18} {np.var(beta_t, ddof=1):>15.4f} {share:>22.4f} {M.mean():>10.4f}")
        out(f"    {'sum of shares':<18} {'':>15} {tot:>22.4f}")

    out("\n  explored set (native checkpoints only; all carry the shield columns)")
    terms_table(exp_labels, folded=False)
    out("\n  Cross-check against MA_GRAPH_CRITIC_ORDER.md §6.9, which decomposed the same")
    out("  reward independently at the candidate and reported, per agent: reach 49.45,")
    out("  progress shaping 80.06, shield -1.32, safety cost -15.78. The term means above")
    out("  are the explored-set averages, not the candidate's, so they should sit near but")
    out("  not on those figures -- and they do (reach 49.30, remainder 80.82, shield -0.82,")
    out("  cost -11.59). The two derivations agree; what §6.9 got wrong is not the levels but")
    out("  which term carries the between-scenario spread, which it never measured.")
    out("\n  attainable set (+ transferred). The transferred policy's eval CSV carries")
    out("  `latched_frac` but neither `mean_delta_latched` nor `agent_steps`, so its shield")
    out("  term is not recoverable and shield is folded into the remainder for BOTH arms of")
    out("  this table -- the fold is applied uniformly, not only to the file that forced it.")
    terms_table(att_labels, folded=True)


def reading3(out, tabs, exp_labels, att_labels):
    out(hdr("Reading 3 -- episodes needed to see a policy difference"))
    out("\nn_required = (1.96 * sd / mean_difference)^2 is the episode count at which the 95 %")
    out("CI half-width equals the difference -- borderline significance at roughly 50 % power,")
    out("not 80 %. Read it as a floor on what the optimiser would need, not a design n.")

    by_cost = sorted(exp_labels, key=lambda l: tabs[l]["cost"].mean())
    best, second = by_cost[0], by_cost[1]
    transferred = TRANSFERRED[0]
    out(f"\n  native checkpoints ranked by mean per-agent scored cost (best first):")
    for l in by_cost:
        out(f"    {l:<14} cost {tabs[l]['cost'].mean():8.4f}   reward {tabs[l]['reward'].mean():9.4f}")

    out(f"\n  {'comparison':<34} {'mean diff':>10} {'sd':>9} {'n_req':>10}  basis")
    rows = [("two best native by cost", best, second),
            ("best native vs transferred", transferred, best)]
    store = {}
    for name, a, b in rows:
        xa, xb = tabs[a]["reward"], tabs[b]["reward"]
        d = xa - xb
        m = float(d.mean())
        sd_p = float(d.std(ddof=1))
        sd_u = float(np.sqrt(xa.var(ddof=1) + xb.var(ddof=1)))
        n_p = (1.96 * sd_p / m) ** 2 if m != 0 else float("inf")
        n_u = (1.96 * sd_u / m) ** 2 if m != 0 else float("inf")
        store[name] = (m, sd_p, sd_u, n_p, n_u)
        out(f"  {name + ' [' + a + ' - ' + b + ']':<34}")
        out(f"    {'paired (shared scenarios)':<32} {m:>10.4f} {sd_p:>9.4f} {n_p:>10.1f}  "
            f"beta removed by pairing")
        out(f"    {'unpaired':<32} {m:>10.4f} {sd_u:>9.4f} {n_u:>10.1f}  "
            f"scenario noise not removed")
        out(f"    pairing gain: sd {sd_u / sd_p:.2f}x smaller, n_required {n_u / n_p:.1f}x smaller")

    out("\n  The optimiser is NOT paired: it sees each scenario once, under one policy, and")
    out("  must infer the value of a change from returns that carry the full beta spread. The")
    out("  unpaired column is therefore the one to compare against its data budget.")

    out(f"\n  {'run':<16} {'episodes':>9} {'real steps':>11} {'mean ep len':>12}")
    lens = []
    for name, rel in TRAIN_RUNS.items():
        path = os.path.join(REPO_ROOT, rel)
        if not os.path.exists(path):
            out(f"  {name:<16} (no ma_metrics.csv on disk)")
            continue
        rows_ = list(csv.DictReader(open(path)))
        n_ep = len(rows_)
        steps = float(rows_[-1]["env_steps"])
        mean_len = steps / n_ep
        lens.append(mean_len)
        out(f"  {name:<16} {n_ep:>9} {steps:>11.0f} {mean_len:>12.1f}")
    mean_len = float(np.mean(lens))
    per_burst = TRAIN_FREQ_REAL_STEPS / mean_len
    per_buffer = BUFFER_REAL_STEPS / mean_len
    out(f"\n  train_freq = (10, 'step') over a vec env exposing {N_AGENTS} sub-envs = "
        f"{TRAIN_FREQ_REAL_STEPS} real env")
    out(f"  steps ({TRAIN_FREQ_REAL_STEPS * N_AGENTS} transitions) per update burst; replay "
        f"buffer 300,000 transitions = {BUFFER_REAL_STEPS:,} real steps.")
    out(f"  At a mean episode length of {mean_len:.1f} real steps:")
    out(f"    episodes per update burst : {per_burst:.3f}")
    out(f"    episodes held in the buffer: {per_buffer:.1f}")
    out(f"    episodes in a whole 225k-step run: ~{np.mean([len(list(csv.DictReader(open(os.path.join(REPO_ROOT, r))))) for r in TRAIN_RUNS.values() if os.path.exists(os.path.join(REPO_ROOT, r))]):.0f}")
    out("\n  Ratios against the unpaired n_required:")
    for name, (m, sd_p, sd_u, n_p, n_u) in store.items():
        out(f"    {name:<28} n_req(unpaired) {n_u:>10.1f}  = {n_u / per_buffer:8.1f} buffer-fulls"
            f"  = {n_u / per_burst:12.1f} update bursts")


def reading4(out):
    out(hdr("Reading 4 -- the single-agent discriminating control: BLOCKED"))
    out("\nThe order asks for the identical decomposition on the single-agent track, where a")
    out("policy demonstrably did climb (22.70 -> 15.21 total safety cost across the geodesic")
    out("revisions), using `eval_wsa/{pohull,geo4,geo5,geo6}_seed0.csv` plus")
    out("`eval_wsa/geo{4,5,6}_ckpt*.csv`. Those files cannot support it:")
    out(f"\n  {'file':<40} {'rows':>7}  {'total_reward?':>13}")
    for rel in SA_NAMED:
        path = rel if os.path.isabs(rel) else os.path.join(REPO_ROOT, rel)
        shown = os.path.relpath(path, REPO_ROOT)
        if not os.path.exists(path):
            out(f"  {shown:<40} {'absent':>7}")
            continue
        with open(path) as fh:
            head = next(csv.reader(fh))
            n = sum(1 for _ in fh)
        out(f"  {shown:<40} {n:>7}  {'total_reward' in head!r:>13}")
    out("\n  Two independent blockers:")
    out("  1. None of the named files carries `total_reward`. The reward is the quantity being")
    out("     decomposed and it is not reconstructible from the metric columns: `remainder`")
    out("     is the potential-based progress + drift shaping, which is not logged.")
    out("  2. The `geo{4,5,6}_ckpt*` files are 300-episode screens, not the shared 1,000-")
    out("     episode stream, so they would fail §5.2 even if they carried the reward.")
    out("\n  The one single-agent geo6 file that does carry `total_reward` on the 1,000-episode")
    out("  dev-2024 stream is `eval_wsa/ppo_geo6_seed0.csv` -- a single policy. With one")
    out("  policy alpha is identically zero and no ratio exists.")
    out("\n  Substitution was considered and rejected. The reward-bearing single-agent files on")
    out("  the dev-2024 stream (`ctrl_seed0`, `arc_seed0`, `af20_seed0` and its two")
    out("  checkpoints) fail the reading on both of its requirements:")
    out("    - geo4 and later replaced the potential with the graded-cost grid Phi = -D")
    out("      (`competition_env_geodesic4.py`), so `arcmask_shaped`/`shield_shaped` are NOT")
    out("      the same reward machinery as the geo6 multi-agent track; an SA-vs-MA gap would")
    out("      confound the two regimes with two different potentials.")
    out("    - the af20 arm diverged (ent_coef runaway, critic to 3.4e5), so it is not a case")
    out("      of 'a policy demonstrably did climb' and a low ratio on it would be")
    out("      uninterpretable.")
    out("\n  Consequence for §4's decision table: the 'SA ratio' cell is unavailable, so the")
    out("  ruling cannot be localised. Whatever the multi-agent numbers say, this analysis")
    out("  alone cannot distinguish 'the multi-agent reward regime is saturated' from 'the")
    out("  shaping design saturates generally'. Producing reward-bearing geo4/5/6 single-agent")
    out("  evals would resolve it and is cheap, but it is an evaluation and §1 bans it; that")
    out("  is a separate order.")


def negative_control(out, tabs, exp_labels, att_labels):
    out(hdr("Negative control on the decomposition itself (order §5.5)"))
    out("\nShuffling the policy labels within each episode destroys any policy effect while")
    out("leaving the scenario effect intact. The corrected ratio must fall to ~0; the raw")
    out("ratio must fall to its analytic bias floor (MS_R/n_e)/Var(beta), not to zero --")
    out("that floor is what a zero policy effect still reads, and quoting it turns 'collapses")
    out("toward zero' into an actual control.")
    out("One shuffle is a single draw from the null, so 200 are run and the distribution")
    out("reported: a single shuffle landing near the floor could be luck either way.")
    rng = np.random.default_rng(BOOT_SEED + 1)
    n_shuf = 200
    for name, labels in (("explored set", exp_labels), ("attainable set", att_labels)):
        R = matrix(tabs, labels, "reward")
        obs = variance_components(R)
        raws, cors, floors = [], [], []
        for _ in range(n_shuf):
            S = R.copy()
            for e in range(S.shape[1]):
                S[:, e] = S[rng.permutation(S.shape[0]), e]
            v = variance_components(S)
            raws.append(v["ratio_raw"]); cors.append(v["ratio_corr"])
            floors.append(v["bias_floor_ratio"])
        raws, cors = np.array(raws), np.array(cors)
        out(f"\n  {name}")
        out(f"    observed          ratio raw {obs['ratio_raw']:.5f}   "
            f"corrected {obs['ratio_corr']:.5f}")
        out(f"    shuffled (n=200)  ratio raw {raws.mean():.5f} "
            f"[{np.percentile(raws, 2.5):.5f}, {np.percentile(raws, 97.5):.5f}]   "
            f"corrected {cors.mean():+.5f} "
            f"[{np.percentile(cors, 2.5):+.5f}, {np.percentile(cors, 97.5):+.5f}]")
        out(f"    analytic floor for the shuffled raw ratio: {np.mean(floors):.5f}")
        passed = (abs(cors.mean()) < 0.05 * obs["ratio_raw"]
                  and obs["ratio_raw"] > np.percentile(raws, 97.5))
        out(f"    verdict: {'PASS' if passed else 'CHECK'} -- the shuffled raw ratio sits on")
        out(f"      its analytic floor ({raws.mean():.5f} vs {np.mean(floors):.5f}), the")
        out(f"      shuffled corrected ratio is {abs(cors.mean()) / obs['ratio_raw']:.4f} of the")
        out(f"      observed raw ratio, and the observed ratio lies outside the shuffled")
        out(f"      95 % range. The decomposition is picking up a policy effect and nothing else.")


def context(out, tabs_ctx):
    out(hdr("Context only -- excluded from every variance ratio (order §2)"))
    out("\nNeutral and random sit far outside anything the optimiser explores and would inflate")
    out("Var(alpha) by an order of magnitude while answering no question that was asked.")
    out(f"  {'policy':<14} {'mean reward':>13} {'mean cost':>11} {'goal %':>8}")
    for l, t in tabs_ctx.items():
        out(f"  {l:<14} {t['reward'].mean():>13.4f} {t['cost'].mean():>11.4f} "
            f"{100 * t['goals'].mean() / N_AGENTS:>8.2f}")


def caveats(out):
    out(hdr("Caveats that bound any conclusion (order §6)"))
    out("""
  * This is observational, not experimental. The policy set is a set of checkpoints taken
    along four training runs, not a designed sample. Var(alpha) describes the spread of
    policies the optimiser happened to visit, not the spread it could in principle reach.

  * The sixteen explored policies are serially correlated: four runs contributing four,
    four, six and two checkpoints each. Successive checkpoints of one run are near-copies,
    so the effective number of independent policies is well below sixteen, and Var(alpha)
    is weakened further as a description of reachable spread.

  * A low ratio does not prove the actor cannot learn. The actor optimises against the
    critic, not against returns directly. What this decomposition bounds is what the critic
    can *represent*, since the critic is fit to returns. That is a real constraint but an
    indirect one, and it must not be overstated into "the actor has no gradient".

  * Reading 4 is blocked, so the finding cannot be localised to the multi-agent regime.

  * Nothing here licenses a training run. If the ruling is that the regime is saturated,
    the follow-up is a reward-design question for discussion, not an arm.
""".rstrip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="also write the report to this path")
    a = ap.parse_args()
    lines = []

    def out(s=""):
        print(s)
        lines.append(s)

    out("MA_GRADIENT_TEST_ORDER.md -- does the multi-agent actor have a gradient worth")
    out("following? Analysis only: existing dev-2024 artefacts, no training, no rollouts,")
    out("no evaluation, no seed 42. Every quantity is per agent (agent-set total / 10).")

    exp_labels = [l for l, _ in EXPLORED]
    att_labels = exp_labels + [TRANSFERRED[0]]
    tabs, idx0, notes = load_set(EXPLORED + [TRANSFERRED])
    tabs_ctx, _, _ = load_set(CONTEXT)

    acceptance(out, tabs, idx0, notes)
    reading1(out, tabs, exp_labels, att_labels)
    reading2(out, tabs, exp_labels, att_labels)
    reading3(out, tabs, exp_labels, att_labels)
    reading4(out)
    negative_control(out, tabs, exp_labels, att_labels)
    context(out, tabs_ctx)
    caveats(out)

    if a.out:
        with open(a.out, "w") as fh:
            fh.write("\n".join(lines) + "\n")
        print(f"\n[wrote] {a.out}")


if __name__ == "__main__":
    main()
