"""
ARS V2-t trainer for the competition env (``docs/competition/ALGORITHM_TRACKS.md``
Track B).

Optimises the *scored metric directly* -- no reward shaping, no credit
assignment across ~100 decisions:

    J(theta) = reach_bonus * waypoint_reached
               - (intrusion_time + time_in_restricted_area + time_outside_sector)

using common random numbers (CRN): theta+nu*delta and theta-nu*delta are each
evaluated on the *same* M scenario seeds every iteration, which differences
out scenario difficulty (51% of per-episode cost variance per
``PER_SCENARIO_DIAGNOSIS.md`` §2.2) instead of averaging over it.

Run (from repo root):
    python -m scripts.train_competition_ars --env shield_shaped --seed 0 \\
        --timesteps 1000000

Single-process: one rollout at a time, sequentially over the 2*N*M episodes
per iteration. BlueSky is a process-global singleton (one env per process),
same constraint as every other trainer in this repo.
"""
import argparse
import csv
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np

from core.ars import ARSOptimizer
from scripts.linear_policy import LinearPolicy, flatten_obs
from scripts.train_competition_sa import make_raw_env

# Scenario seeds drawn for CRN pairing must never collide with the two seeds
# used elsewhere in this project for held-out evaluation (ALGORITHM_TRACKS.md
# §5 traps: "do not draw CRN scenario seeds that collide with 42 or 2024").
# This range is far above both.
CRN_SEED_LO = 2_000_000
CRN_SEED_HI = 9_000_000

# A second, disjoint range reserved for the fixed diagnostic-eval scenario
# set (see --eval-every): never touched by CRN training draws, so this curve
# is never contaminated by the iteration-to-iteration scenario resampling
# that makes ars_iterations.csv's mean_return_all incomparable across
# iterations. Drawn from a CONSTANT generator seed (not --seed) so every
# training seed's diagnostic curve is evaluated on the identical held-out
# scenarios -- required for a cross-seed "return vs iteration" comparison.
EVAL_SEED_LO = 9_500_000
EVAL_SEED_HI = 9_600_000
FIXED_EVAL_RNG_SEED = 424242


def obs_keys_and_dim(env):
    keys = sorted(env.observation_space.spaces.keys())
    dim = int(sum(np.prod(env.observation_space[k].shape) for k in keys))
    return keys, dim


def episode_J(info, reach_bonus):
    return (reach_bonus * info["waypoint_reached"]
            - (info["intrusion_time"] + info["time_in_restricted_area"]
               + info["time_outside_sector"]))


def rollout(env, policy, keys, scenario_seed, reach_bonus, collect_states=True):
    """Run one episode with ``policy`` on scenario ``scenario_seed``.

    Returns (J, env_steps, states) where ``states`` is the list of flat raw
    (unnormalised) observations visited -- fed to the running normaliser
    after the whole iteration, per ARS V2 (never during the episode itself,
    which would make theta+/theta- see different stats).
    """
    obs, info = env.reset(seed=scenario_seed)
    states = []
    steps = 0
    done = False
    while not done:
        flat = flatten_obs(obs, keys)
        if collect_states:
            states.append(flat)
        action = policy.act(flat)
        obs, _reward, term, trunc, info = env.step(action)
        steps += 1
        done = term or trunc
    return episode_J(info, reach_bonus), steps, states


def evaluate_theta(env, policy, keys, eval_seeds, reach_bonus):
    """Deterministic eval of the current theta on a FIXED scenario set --
    this is the "return vs iteration" diagnostic ALGORITHM_TRACKS.md §7 asks
    for. ars_iterations.csv's mean_return_all is NOT this: it's computed on a
    fresh CRN scenario draw every iteration (needed for the theta+/theta-
    variance-reduction trick), so it is not comparable across iterations by
    itself. Uses whichever normaliser stats are currently frozen on
    ``policy`` -- no extra freeze() call here, so this never perturbs the
    freeze/update discipline the training loop depends on."""
    Js, goals, costs = [], [], []
    for s in eval_seeds:
        obs, info = env.reset(seed=int(s))
        done = False
        while not done:
            action = policy.act(flatten_obs(obs, keys))
            obs, _r, term, trunc, info = env.step(action)
            done = term or trunc
        Js.append(episode_J(info, reach_bonus))
        goals.append(info["waypoint_reached"])
        costs.append(info["intrusion_time"] + info["time_in_restricted_area"]
                     + info["time_outside_sector"])
    return float(np.mean(Js)), float(100 * np.mean(goals)), float(np.mean(costs))


def verify_zero_policy(env, keys, obs_dim, act_dim, n_scenarios, seed_base, reach_bonus):
    """Sanity check (ALGORITHM_TRACKS.md §5): theta=0 -> action [0,0] should be
    close to the neutral fly-straight baseline (~226 total safety cost on the
    anchor table, CLAUDE.md/ALGORITHM_TRACKS.md §0), confirming both the
    zero-init argument and this script's J computation in one check."""
    policy = LinearPolicy(obs_dim, act_dim)
    policy.normalizer.freeze()  # mean=0, std=1 (eps-regularised) at init: a no-op normaliser
    rng = np.random.default_rng(seed_base)
    seeds = rng.integers(CRN_SEED_LO, CRN_SEED_HI, size=n_scenarios)
    Js, goals, costs = [], [], []
    for s in seeds:
        obs, info = env.reset(seed=int(s))
        done = False
        while not done:
            action = policy.act(flatten_obs(obs, keys))
            assert np.allclose(action, 0.0), "theta=0 must emit the zero action"
            obs, _r, term, trunc, info = env.step(action)
            done = term or trunc
        Js.append(episode_J(info, reach_bonus))
        goals.append(info["waypoint_reached"])
        costs.append(info["intrusion_time"] + info["time_in_restricted_area"]
                     + info["time_outside_sector"])
    print(f"[verify-zero] n={n_scenarios} goal%={100*np.mean(goals):.1f} "
          f"mean_safety_cost={np.mean(costs):.1f} mean_J={np.mean(Js):.1f}")
    print(f"[verify-zero] per-seed safety cost: {[round(c, 1) for c in costs]}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", default="shield_shaped",
                   choices=["base", "v1", "base_shaped", "v1_shaped", "kin_shaped",
                            "geom_shaped", "goalrel_shaped", "shield_shaped"],
                   help="ALGORITHM_TRACKS.md §3.1: shield_shaped is the primary arm "
                        "(comparable to the W3 anchor); goalrel_shaped makes theta=0 "
                        "exactly fly-at-goal but changes the eval env tag.")
    p.add_argument("--seed", type=int, required=True,
                   help="run seed: seeds the direction RNG and the CRN scenario-seed RNG")
    p.add_argument("--timesteps", type=int, default=1_000_000,
                   help="cap in env-steps (decisions), checked between iterations -- NOT "
                        "exact: the loop can overshoot by up to one full iteration's "
                        "episode count (2*N*M episodes, each up to 300 decisions), "
                        "observed +10.5%% in the smoke test. Report the actual env_steps "
                        "reached, not this argument, as the budget number.")
    p.add_argument("--n-directions", type=int, default=8, help="ARS N")
    p.add_argument("--top-b", type=int, default=4, help="ARS b (top-b direction selection)")
    p.add_argument("--step-size", type=float, default=0.02, help="ARS alpha")
    p.add_argument("--noise-std", type=float, default=0.03, help="ARS nu (perturbation scale)")
    p.add_argument("--n-scenarios", type=int, default=8,
                   help="ARS M: CRN scenario seeds shared by theta+/theta- each iteration. "
                        "§5's starting point (16) assumed ~100 decisions/episode; the real "
                        "cap is up to 300 (episode_time_limit/action_frequency), so 1M "
                        "env-steps only buys ~13 iterations at the original M=16 -- halved "
                        "to 8 per §5's own fallback ('reduce M to 8 before reducing N', "
                        "since CRN pairing does most of the variance reduction) to roughly "
                        "double the number of updates at the same budget.")
    p.add_argument("--eval-every", type=int, default=5,
                   help="every N iterations, evaluate current theta on a FIXED held-out "
                        "scenario set (see --eval-scenarios) and log to ars_eval_curve.csv "
                        "-- this, not ars_iterations.csv's mean_return_all, is the real "
                        "return-vs-iteration diagnostic (ALGORITHM_TRACKS.md §7); 0 disables")
    p.add_argument("--eval-scenarios", type=int, default=20,
                   help="size of the fixed eval-curve scenario set, same seeds for every "
                        "training seed (see FIXED_EVAL_RNG_SEED)")
    p.add_argument("--reach-bonus", type=float, default=200.0,
                   help="J's goal-completion bonus (§5): keeps goal completion pinned "
                        "so the safety-cost term can't be minimised by just not trying")
    p.add_argument("--label", default="")
    p.add_argument("--models-dir", default=os.path.join(REPO_ROOT, "models"))
    p.add_argument("--logs-dir", default=os.path.join(REPO_ROOT, "logs"))
    p.add_argument("--checkpoint-every", type=int, default=0,
                   help="if >0, save a checkpoint every N iterations (0 = final model only)")
    p.add_argument("--verify-zero", action="store_true",
                   help="run the theta=0 sanity check (§5) on --n-scenarios CRN seeds "
                        "and exit without training")
    p.add_argument("--verify-crn", action="store_true",
                   help="assert reset(seed=s) reproduces an identical scenario, then exit")
    args = p.parse_args()

    tag = f"{args.env}{('_' + args.label) if args.label else ''}_seed{args.seed}"
    log_dir = os.path.join(args.logs_dir, f"ars_{tag}")
    os.makedirs(log_dir, exist_ok=True)

    env = make_raw_env(args.env, seed=args.seed)
    keys, obs_dim = obs_keys_and_dim(env)
    act_dim = env.action_space.shape[0]
    print(f"[ars] {tag}: obs_dim={obs_dim} act_dim={act_dim} keys={keys}")

    if args.verify_crn:
        s = CRN_SEED_LO + args.seed
        o1, i1 = env.reset(seed=s)
        snap1 = (env.goal_lat, env.goal_lon, env.scenario.obstacles[0].vertices[0])
        o2, i2 = env.reset(seed=s)
        snap2 = (env.goal_lat, env.goal_lon, env.scenario.obstacles[0].vertices[0])
        assert snap1 == snap2, "reset(seed=s) did not reproduce an identical scenario"
        assert all(np.allclose(o1[k], o2[k]) for k in o1), "obs differ on identical scenario"
        print(f"[verify-crn] OK: reset(seed={s}) is reproducible")
        return

    if args.verify_zero:
        verify_zero_policy(env, keys, obs_dim, act_dim, args.n_scenarios,
                            seed_base=args.seed, reach_bonus=args.reach_bonus)
        return

    ars = ARSOptimizer(dim=obs_dim * act_dim, n_directions=args.n_directions,
                       top_b=args.top_b, step_size=args.step_size,
                       noise_std=args.noise_std, direction_seed=args.seed)
    policy = LinearPolicy(obs_dim, act_dim)

    # Dedicated generator for CRN scenario-seed draws -- never env.np_random,
    # and disjoint from the direction RNG inside `ars` (ALGORITHM_TRACKS.md §5 traps).
    scenario_rng = np.random.default_rng(args.seed + 1)

    monitor_path = os.path.join(log_dir, "monitor.csv")
    iters_path = os.path.join(log_dir, "ars_iterations.csv")
    monitor_f = open(monitor_path, "w", newline="")
    monitor_f.write(f'#{json.dumps({"t_start": 0.0, "env_id": tag})}\n')
    monitor_w = csv.writer(monitor_f)
    monitor_w.writerow(["r", "l", "t"])  # r = episode J, l = env-steps -- SB3 Monitor format,
                                          # so scripts/plot_training_curves.py reads it unmodified.

    iters_f = open(iters_path, "w", newline="")
    iters_w = csv.writer(iters_f)
    iters_w.writerow(["iter", "env_steps", "mean_return_all", "mean_return_used",
                       "max_return", "sigma_r"])

    eval_curve_f = eval_curve_w = None
    eval_seeds = None
    if args.eval_every > 0:
        eval_seeds = np.random.default_rng(FIXED_EVAL_RNG_SEED).integers(
            EVAL_SEED_LO, EVAL_SEED_HI, size=args.eval_scenarios)
        eval_curve_f = open(os.path.join(log_dir, "ars_eval_curve.csv"), "w", newline="")
        eval_curve_w = csv.writer(eval_curve_f)
        eval_curve_w.writerow(["iter", "env_steps", "mean_J", "goal_pct", "mean_safety_cost"])

    total_env_steps = 0

    # Warm-start the normaliser at theta=0 (the initial ars.theta / policy.theta)
    # before any perturbation is evaluated. Without this, iteration 1's freeze()
    # sees n=0 -> an all-ones std (a true no-op), so iteration 1 trains against
    # effectively-raw observations while every later iteration normalises with
    # real running stats -- a first-iteration discontinuity in effective input
    # scale. Costs args.n_scenarios episodes, counted against the budget.
    warmup_seeds = scenario_rng.integers(CRN_SEED_LO, CRN_SEED_HI, size=args.n_scenarios)
    warmup_states = []
    for s in warmup_seeds:
        _J, steps, states = rollout(env, policy, keys, int(s), args.reach_bonus)
        total_env_steps += steps
        warmup_states.extend(states)
        monitor_w.writerow([f"{_J:.4f}", steps, f"{total_env_steps}"])
    policy.normalizer.update(np.array(warmup_states))
    print(f"[ars] normaliser warm-started on {args.n_scenarios} theta=0 episodes "
          f"({total_env_steps} env-steps)")

    it = 0
    while total_env_steps < args.timesteps:
        it += 1
        policy.normalizer.freeze()  # same stats for every rollout in this iteration
        deltas = ars.sample_directions()
        scenario_seeds = scenario_rng.integers(CRN_SEED_LO, CRN_SEED_HI, size=args.n_scenarios)

        returns_plus = np.zeros(args.n_directions)
        returns_minus = np.zeros(args.n_directions)
        all_states = []
        base_theta = ars.theta.copy()

        for i in range(args.n_directions):
            for sign, out in ((+1.0, returns_plus), (-1.0, returns_minus)):
                policy.theta = base_theta + sign * ars.noise_std * deltas[i]
                Js = []
                for s in scenario_seeds:
                    J, steps, states = rollout(env, policy, keys, int(s), args.reach_bonus)
                    Js.append(J)
                    total_env_steps += steps
                    all_states.extend(states)
                    monitor_w.writerow([f"{J:.4f}", steps, f"{total_env_steps}"])
                out[i] = float(np.mean(Js))

        diag = ars.update(deltas, returns_plus, returns_minus)
        policy.theta = ars.theta.copy()
        policy.normalizer.update(np.array(all_states))

        iters_w.writerow([it, total_env_steps, diag["mean_return_all"],
                          diag["mean_return_used"], diag["max_return"], diag["sigma_r"]])
        monitor_f.flush(); iters_f.flush()
        print(f"[ars] it={it} env_steps={total_env_steps} "
              f"mean_return_all={diag['mean_return_all']:+.1f} "
              f"max_return={diag['max_return']:+.1f} sigma_r={diag['sigma_r']:.2f}")

        if eval_curve_w is not None and it % args.eval_every == 0:
            mean_J, goal_pct, mean_cost = evaluate_theta(env, policy, keys, eval_seeds,
                                                         args.reach_bonus)
            eval_curve_w.writerow([it, total_env_steps, f"{mean_J:.4f}",
                                   f"{goal_pct:.2f}", f"{mean_cost:.4f}"])
            eval_curve_f.flush()
            print(f"[ars-eval] it={it} env_steps={total_env_steps} "
                  f"goal%={goal_pct:.1f} mean_safety_cost={mean_cost:.1f} mean_J={mean_J:+.1f}")

        if args.checkpoint_every and it % args.checkpoint_every == 0:
            ckpt_dir = os.path.join(args.models_dir, "checkpoints", f"ars_{tag}")
            os.makedirs(ckpt_dir, exist_ok=True)
            policy.save(os.path.join(ckpt_dir, f"ars_ckpt_{it}"), keys)

    monitor_f.close()
    iters_f.close()
    if eval_curve_f is not None:
        eval_curve_f.close()

    os.makedirs(args.models_dir, exist_ok=True)
    out = os.path.join(args.models_dir, f"ars_{tag}")
    policy.save(out, keys)
    print(f"[ars] saved {out}.npz ({total_env_steps} env-steps, {it} iterations)")
    env.close()


if __name__ == "__main__":
    main()
