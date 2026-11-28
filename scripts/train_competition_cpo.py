"""
PPO-Lagrangian trainer for the competition env (``docs/competition/ALGORITHM_TRACKS.md``
Track C).

Safety moves entirely into a constraint (``intrusion_time`` per episode <= ``--cost-limit``)
instead of a reward weight: ``--safety-scale 0`` on the shaped/shield env zeroes the
intrusion/restricted-area/sector-exit reward penalties (leaving ``reach_reward``,
the small constant ``drift_penalty=-0.01`` heading-alignment term, and progress shaping --
see ``ALGO_CPO.md`` §2 for the precise accounting, this is not claimed to be a *pure* task
reward, just a safety-penalty-free one), and a PID controller sets the Lagrange multiplier
each iteration from how far the realised episodic cost is from the limit.

Run (from repo root):
    python -m scripts.train_competition_cpo --env shield_shaped --seed 0 --cost-limit 80 \\
        --timesteps 1000000

BlueSky is a process-global singleton, so one env per process -- launch seeds/arms as
independent processes to parallelise (same constraint as every other trainer here).
"""
import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch

from scripts.cost_wrapper import EpisodicCostWrapper
from scripts.lagrangian_ppo import LagrangianPPO, LagrangianMultiInputPolicy
from scripts.train_competition_sa import make_raw_env as _sa_make_raw_env


def make_raw_env(tag, seed, d_heading=45.0, action_frequency=10, primary_cost="intrusion_time"):
    """Pure-task-reward env (all three safety penalty scales forced to 0) wrapped
    with EpisodicCostWrapper so `_get_reward` stays untouched -- the constraint's
    cost signal comes entirely from `info`, per ALGORITHM_TRACKS.md §6."""
    env = _sa_make_raw_env(tag, seed, intrusion_scale=0.0, restricted_scale=0.0,
                           sector_exit_scale=0.0, d_heading=d_heading,
                           action_frequency=action_frequency)
    return EpisodicCostWrapper(env, primary=primary_cost)


def build_env(tag, seed, log_dir, n_envs=1, **kw):
    """Same VecEnv construction pattern as train_competition_sa.build_env, with
    EpisodicCostWrapper inserted between the raw env and Monitor."""
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor
    from stable_baselines3.common.monitor import Monitor

    os.makedirs(log_dir, exist_ok=True)

    if n_envs == 1:
        env = make_raw_env(tag, seed, **kw)
        env.reset(seed=seed)
        return DummyVecEnv([lambda: Monitor(env, filename=os.path.join(log_dir, "monitor.csv"))])

    def _factory(rank):
        def _init():
            if REPO_ROOT not in sys.path:
                sys.path.insert(0, REPO_ROOT)
            env = make_raw_env(tag, seed + 1000 * rank, **kw)
            env.reset(seed=seed + 1000 * rank)
            return env
        return _init

    venv = SubprocVecEnv([_factory(i) for i in range(n_envs)], start_method="spawn")
    return VecMonitor(venv, filename=os.path.join(log_dir, "monitor.csv"))


PPO_KWARGS = dict(
    n_steps=2048, batch_size=256, n_epochs=10,
    gamma=0.99, gae_lambda=0.95, clip_range=0.2,
    ent_coef=0.0, learning_rate=3e-4,
    policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128])),
)
ROLLOUT_TRANSITIONS = 2048


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", default="shield_shaped",
                   choices=["base_shaped", "shield_shaped"],
                   help="ALGORITHM_TRACKS.md §3.1: shield_shaped is the primary arm; "
                        "run one seed on base_shaped as a sanity check")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--timesteps", type=int, default=1_000_000)
    p.add_argument("--cost-limit", type=float, required=True,
                   help="d: target episodic intrusion-seconds (sweep {40,60,80} per §6)")
    p.add_argument("--pid-kp", type=float, default=1e-2)
    p.add_argument("--pid-ki", type=float, default=1e-4)
    p.add_argument("--pid-kd", type=float, default=1e-2)
    p.add_argument("--primary-cost", default="intrusion_time",
                   choices=["intrusion_time", "time_in_restricted_area", "time_outside_sector"])
    p.add_argument("--d-heading", type=float, default=45.0)
    p.add_argument("--action-frequency", type=int, default=10)
    p.add_argument("--n-envs", type=int, default=2,
                   help="ALGORITHM_TRACKS.md §3.3: 2 for the shared-machine convention "
                        "(3 agents on one box); n_steps scales down so the rollout stays "
                        f"{ROLLOUT_TRANSITIONS} transitions")
    p.add_argument("--label", default="")
    p.add_argument("--models-dir", default=os.path.join(REPO_ROOT, "models"))
    p.add_argument("--logs-dir", default=os.path.join(REPO_ROOT, "logs"))
    p.add_argument("--checkpoint-freq", type=int, default=0,
                   help="if >0, save a checkpoint every N env steps")
    p.add_argument("--torch-threads", type=int, default=1)
    args = p.parse_args()

    torch.set_num_threads(args.torch_threads)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    tag = f"{args.env}{('_' + args.label) if args.label else ''}_d{int(args.cost_limit)}_seed{args.seed}"
    log_dir = os.path.join(args.logs_dir, f"cpo_{tag}")
    os.makedirs(log_dir, exist_ok=True)

    env = build_env(args.env, args.seed, log_dir, n_envs=args.n_envs,
                    d_heading=args.d_heading, action_frequency=args.action_frequency,
                    primary_cost=args.primary_cost)

    ppo_kwargs = dict(PPO_KWARGS)
    if args.n_envs > 1:
        if ROLLOUT_TRANSITIONS % args.n_envs:
            raise ValueError(f"--n-envs {args.n_envs} must divide {ROLLOUT_TRANSITIONS}")
        ppo_kwargs["n_steps"] = ROLLOUT_TRANSITIONS // args.n_envs

    model = LagrangianPPO(LagrangianMultiInputPolicy, env, cost_limit=args.cost_limit,
                          pid_kp=args.pid_kp, pid_ki=args.pid_ki, pid_kd=args.pid_kd,
                          seed=args.seed, verbose=1, device="cpu", **ppo_kwargs)
    model.diagnostics_csv_path = os.path.join(log_dir, "cpo_iterations.csv")
    print(f"[cpo] {tag}: {args.timesteps} steps, n_envs={args.n_envs}, "
          f"n_steps={ppo_kwargs['n_steps']}, cost_limit={args.cost_limit}, "
          f"primary_cost={args.primary_cost}")

    callback = None
    if args.checkpoint_freq > 0:
        from stable_baselines3.common.callbacks import CheckpointCallback
        ckpt_dir = os.path.join(args.models_dir, "checkpoints", f"cpo_{tag}")
        os.makedirs(ckpt_dir, exist_ok=True)
        callback = CheckpointCallback(save_freq=max(1, args.checkpoint_freq // max(args.n_envs, 1)),
                                      save_path=ckpt_dir, name_prefix="ckpt")
        print(f"[cpo] checkpointing every {args.checkpoint_freq} steps to {ckpt_dir}")

    model.learn(total_timesteps=args.timesteps, progress_bar=False, callback=callback)

    os.makedirs(args.models_dir, exist_ok=True)
    out = os.path.join(args.models_dir, f"cpo_{tag}")
    model.save(out)
    model.save_pid_state(out + "_pid.json")
    print(f"[cpo] saved {out}.zip (+ _pid.json), final lambda={model.pid.lam:.4f}, "
          f"final Jc_hat={model._last_jc_hat:.2f}")
    env.close()


if __name__ == "__main__":
    main()
