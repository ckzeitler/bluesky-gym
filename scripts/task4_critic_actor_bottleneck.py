"""
SAC_IMPROVEMENT_PLAN.md Task 4: is the critic or the actor the bottleneck?

Three measurements against a saved SAC model, in increasing order of decisiveness:

(a) Critic accuracy. For each of ~2000 logged decision steps from dev-2024 rollouts,
    compare Q(s, pi(s)) (min over the critic ensemble, matching the SAC training
    objective) against the realized soft discounted return G_t = sum gamma^k
    (r_k - ent_coef * log pi(a_k|s_k)) from that state under the deterministic
    policy. Truncated episodes (time-budget cutoff, not goal/failure) are bootstrapped
    with the critic's own estimate at the final observation rather than treated as
    zero-continuation. Reports bias (mean Q-G), explained variance, and bias
    conditioned on realized per-episode safety cost.

(b) Actor optimality gap. At each logged state, sample K=64 actions uniformly from
    [-1,1]^2, evaluate the critic on each, and compare Q(s, pi(s)) to max_a Q(s,a).

(c) The decisive test. Replace pi with "sample K=64 actions, take the critic's
    argmax" and evaluate on --argmax-episodes dev-2024 episodes (default 300),
    reusing the scored-metric CSV format from eval_competition_model.py so the
    two policies are directly comparable episode-by-episode (paired scenarios).

Run (from repo root):
    python -m scripts.task4_critic_actor_bottleneck \
        --model models/sac_shield_shaped_sac5m_seed0 --algo sac \
        --env shield_shaped --d-heading 45 --action-frequency 10 \
        --out-prefix eval_task4/control_seed0
"""
import argparse
import csv
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch as th
from stable_baselines3 import SAC

from scripts.eval_competition_model import build_env, METRIC_KEYS


# --------------------------------------------------------------------- helpers
def det_action_and_logprob(actor, obs_tensor):
    """Deterministic SAC action (tanh of the Gaussian mean) plus the log-prob of
    that exact action under the current squashed-Gaussian policy -- needed for
    the entropy term in the soft return, matching SAC's own train() bootstrap
    target (stable_baselines3/sac/sac.py:train)."""
    mean_actions, log_std, kwargs = actor.get_action_dist_params(obs_tensor)
    action = actor.action_dist.actions_from_params(mean_actions, log_std,
                                                     deterministic=True, **kwargs)
    actor.action_dist.proba_distribution(mean_actions, log_std)
    log_prob = actor.action_dist.log_prob(action)
    return action, log_prob


def critic_min_q(critic, obs_tensor, action_tensor):
    qs = th.cat(critic(obs_tensor, action_tensor), dim=1)
    return th.min(qs, dim=1, keepdim=True).values


def repeat_obs(obs_tensor, k):
    if isinstance(obs_tensor, dict):
        return {key: v.repeat(k, *([1] * (v.dim() - 1))) for key, v in obs_tensor.items()}
    return obs_tensor.repeat(k, *([1] * (obs_tensor.dim() - 1)))


def get_ent_coef(model):
    if model.log_ent_coef is not None:
        return float(th.exp(model.log_ent_coef.detach()))
    return float(model.ent_coef_tensor)


class CriticArgmaxPolicy:
    """predict()-compatible wrapper: sample K uniform actions, return the
    critic's argmax. Reused for eval_competition_model.py-style rollouts."""

    def __init__(self, model, k=64, seed=0):
        self.model = model
        self.k = k
        self.rng = np.random.default_rng(seed)

    def predict(self, obs, deterministic=True):
        obs_t, _ = self.model.policy.obs_to_tensor(obs)
        acts = self.rng.uniform(-1, 1, size=(self.k, 2)).astype(np.float32)
        acts_t = th.as_tensor(acts)
        obs_rep = repeat_obs(obs_t, self.k)
        with th.no_grad():
            qs = critic_min_q(self.model.critic, obs_rep, acts_t)
        best = int(th.argmax(qs).item())
        return acts[best], None


# ---------------------------------------------------------------------- parts
def rollout_dataset(model, env, eval_seed, target_steps):
    """Deterministic rollouts on the dev-2024 seed sequence, logging per-step
    Q(s, pi(s)) and enough to compute the realized soft return afterward.
    Stops once target_steps is reached, finishing the in-progress episode."""
    actor = model.actor
    critic = model.critic
    ent_coef = get_ent_coef(model)
    gamma = model.gamma

    records = []
    ep = 0
    total_steps = 0
    while total_steps < target_steps:
        obs, info = env.reset(seed=eval_seed if ep == 0 else None)
        term = trunc = False
        ep_records = []
        while not (term or trunc):
            obs_t, _ = model.policy.obs_to_tensor(obs)
            with th.no_grad():
                action_t, log_prob_t = det_action_and_logprob(actor, obs_t)
                q_t = critic_min_q(critic, obs_t, action_t)
            action_np = action_t.cpu().numpy()[0]
            q_val = float(q_t.item())
            logp_val = float(log_prob_t.item())
            obs, reward, term, trunc, info = env.step(action_np)
            ep_records.append(dict(reward=float(reward), q_pred=q_val, log_prob=logp_val))

        if trunc and not term:
            obs_t, _ = model.policy.obs_to_tensor(obs)
            with th.no_grad():
                action_t, log_prob_t = det_action_and_logprob(actor, obs_t)
                boot_q = critic_min_q(critic, obs_t, action_t)
            bootstrap = float(boot_q.item()) - ent_coef * float(log_prob_t.item())
        else:
            bootstrap = 0.0

        G = bootstrap
        for rec in reversed(ep_records):
            G = rec["reward"] - ent_coef * rec["log_prob"] + gamma * G
            rec["G"] = G

        ep_cost = (info.get("intrusion_time", 0.0) + info.get("time_in_restricted_area", 0.0)
                   + info.get("time_outside_sector", 0.0))
        for rec in ep_records:
            rec["episode_index"] = ep
            rec["episode_cost"] = ep_cost
            rec["episode_success"] = info.get("waypoint_reached", 0)
        records.extend(ep_records)
        total_steps += len(ep_records)
        ep += 1

    return records, ep


def critic_accuracy(records):
    q = np.array([r["q_pred"] for r in records])
    g = np.array([r["G"] for r in records])
    diff = q - g
    bias = float(diff.mean())
    var_g = float(g.var())
    explained_var = float(1.0 - diff.var() / var_g) if var_g > 0 else float("nan")

    cost = np.array([r["episode_cost"] for r in records])
    high = cost > 0
    low = ~high
    bias_high = float(diff[high].mean()) if high.any() else float("nan")
    bias_low = float(diff[low].mean()) if low.any() else float("nan")

    return dict(n=len(records), bias=bias, explained_variance=explained_var,
                bias_zero_cost_episodes=bias_low, bias_nonzero_cost_episodes=bias_high,
                n_zero_cost=int(low.sum()), n_nonzero_cost=int(high.sum()))


def actor_optimality_gap(model, env, eval_seed, target_steps, k=64, seed=0):
    """Re-rolls out (separately from rollout_dataset, which doesn't keep raw
    obs around to bound memory) logging Q(s, pi(s)) and max_a Q(s,a) over K
    uniform actions at each logged state."""
    actor = model.actor
    critic = model.critic
    rng = np.random.default_rng(seed)

    gaps = []
    q_preds = []
    ep = 0
    total_steps = 0
    while total_steps < target_steps:
        obs, info = env.reset(seed=eval_seed if ep == 0 else None)
        term = trunc = False
        while not (term or trunc):
            obs_t, _ = model.policy.obs_to_tensor(obs)
            with th.no_grad():
                action_t, _ = det_action_and_logprob(actor, obs_t)
                q_pi = critic_min_q(critic, obs_t, action_t)

                acts = rng.uniform(-1, 1, size=(k, 2)).astype(np.float32)
                acts_t = th.as_tensor(acts)
                obs_rep = repeat_obs(obs_t, k)
                q_rand = critic_min_q(critic, obs_rep, acts_t)
                max_q = float(q_rand.max().item())

            q_pi_val = float(q_pi.item())
            gaps.append(max_q - q_pi_val)
            q_preds.append(q_pi_val)

            action_np = action_t.cpu().numpy()[0]
            obs, reward, term, trunc, info = env.step(action_np)
            total_steps += 1
        ep += 1

    gaps = np.array(gaps)
    return dict(n=len(gaps), mean_gap=float(gaps.mean()), median_gap=float(np.median(gaps)),
                p90_gap=float(np.percentile(gaps, 90)), frac_gap_gt_0=float((gaps > 0).mean()))


def run_episodes(policy, env, eval_seed, episodes, tag):
    rows = []
    for ep in range(episodes):
        obs, info = env.reset(seed=eval_seed if ep == 0 else None)
        term = trunc = False
        while not (term or trunc):
            action, _ = policy.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(action)
        rows.append({"episode_index": ep, "config": tag, **{k: info[k] for k in METRIC_KEYS}})
    return rows


def write_csv(rows, path, extra_fields=()):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else list(extra_fields)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def summarize_episodes(rows, label):
    succ = np.array([r["waypoint_reached"] for r in rows], dtype=bool)
    total_cost = np.array([r["intrusion_time"] + r["time_in_restricted_area"]
                            + r["time_outside_sector"] for r in rows])
    flight_time = np.array([r["flight_time"] for r in rows])
    print(f"[{label}] n={len(rows)} goal={100 * succ.mean():.1f}% "
          f"total_safety_cost(all)={total_cost.mean():.2f} "
          f"total_safety_cost(success-cond)={total_cost[succ].mean() if succ.any() else float('nan'):.2f} "
          f"flight_time(success-cond)={flight_time[succ].mean() if succ.any() else float('nan'):.1f}")


# ------------------------------------------------------------------------ cli
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="path to saved SAC model (no .zip)")
    p.add_argument("--env", default="shield_shaped",
                   choices=["base", "v1", "base_shaped", "v1_shaped", "kin_shaped",
                            "geom_shaped", "goalrel_shaped", "shield_shaped"])
    p.add_argument("--d-heading", type=float, default=45.0)
    p.add_argument("--action-frequency", type=int, default=10)
    p.add_argument("--eval-seed", type=int, default=2024, help="dev seed, never 42")
    p.add_argument("--target-steps", type=int, default=2000,
                   help="logged decision steps for parts (a)/(b), plan default 2000")
    p.add_argument("--k", type=int, default=64, help="random actions sampled per state")
    p.add_argument("--argmax-episodes", type=int, default=300)
    p.add_argument("--out-prefix", required=True, help="e.g. eval_task4/control_seed0")
    args = p.parse_args()

    th.set_num_threads(1)
    model = SAC.load(args.model, device="cpu")

    print(f"[task4] loading model {args.model}, env={args.env} "
          f"d_heading={args.d_heading} action_frequency={args.action_frequency}")
    env = build_env(args.env, d_heading=args.d_heading, action_frequency=args.action_frequency)
    assert env.d_heading == args.d_heading and env.action_frequency == args.action_frequency, \
        "build_env silently dropped d_heading/action_frequency -- see TASK3_HYPERPARAM_SEARCH.md"

    # (a) critic accuracy
    records, n_eps = rollout_dataset(model, env, args.eval_seed, args.target_steps)
    acc = critic_accuracy(records)
    print(f"[task4a] critic accuracy over {acc['n']} steps / {n_eps} episodes: "
          f"bias(Q-G)={acc['bias']:.3f} explained_var={acc['explained_variance']:.3f} "
          f"bias|zero-cost eps(n={acc['n_zero_cost']})={acc['bias_zero_cost_episodes']:.3f} "
          f"bias|nonzero-cost eps(n={acc['n_nonzero_cost']})={acc['bias_nonzero_cost_episodes']:.3f}")
    write_csv(records, f"{args.out_prefix}_task4a_records.csv")

    # (b) actor optimality gap
    gap = actor_optimality_gap(model, env, args.eval_seed, args.target_steps, k=args.k)
    print(f"[task4b] actor optimality gap over {gap['n']} steps, K={args.k}: "
          f"mean={gap['mean_gap']:.3f} median={gap['median_gap']:.3f} "
          f"p90={gap['p90_gap']:.3f} frac(gap>0)={gap['frac_gap_gt_0']:.3f}")

    # (c) decisive test: critic-argmax rollout vs. the actor, same eval seed
    class ActorPolicy:
        def predict(self, obs, deterministic=True):
            return model.predict(obs, deterministic=deterministic)

    actor_rows = run_episodes(ActorPolicy(), env, args.eval_seed, args.argmax_episodes, "actor")
    argmax_policy = CriticArgmaxPolicy(model, k=args.k, seed=1)
    argmax_rows = run_episodes(argmax_policy, env, args.eval_seed, args.argmax_episodes, "critic_argmax")
    env.close()

    write_csv(actor_rows, f"{args.out_prefix}_task4c_actor.csv")
    write_csv(argmax_rows, f"{args.out_prefix}_task4c_argmax.csv")
    summarize_episodes(actor_rows, "task4c actor (pi)")
    summarize_episodes(argmax_rows, f"task4c critic-argmax (K={args.k})")

    with open(f"{args.out_prefix}_task4_summary.txt", "w") as f:
        f.write(f"model={args.model} env={args.env} d_heading={args.d_heading} "
                f"action_frequency={args.action_frequency} eval_seed={args.eval_seed}\n")
        f.write(f"(a) critic accuracy: {acc}\n")
        f.write(f"(b) actor optimality gap: {gap}\n")


if __name__ == "__main__":
    main()
