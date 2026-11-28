"""
W2 (``IMPROVEMENT_PLAN.md``): single-agent PPO with a privileged (asymmetric) critic.

Same idea as ``scripts/train_zoo_mappo.py`` (MAPPO for the multi-agent track),
ported to the single-agent Gymnasium env: the actor sees only the standard
local observation; the critic additionally sees ``_global`` (full intruder
routes, real obstacle polygons, remaining time budget, initial goal distance
-- ``bluesky_gym/envs/competition_env_central.py``). Reuses
``scripts/mappo_policy.py``'s ``CentralCriticPolicy``/``SplitExtractor``
wholesale -- both were written generically over a flat ``[local | global]``
Box, not specifically for the PettingZoo/MA case.

Run:
    python -m scripts.train_competition_central --seed 0 --timesteps 1000000
"""
import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

from scripts.flatten_concat_obs import FlattenConcatObs


def make_raw_env(seed, progress_weight=1.0, intrusion_scale=1.0, restricted_scale=1.0,
                 sector_exit_scale=1.0):
    from bluesky_gym.envs.competition_env_central import CompetitionEnvCentral
    sp = dict(intrusion_penalty=-1.0 * intrusion_scale,
              restricted_area_penalty=-1.0 * restricted_scale,
              sector_exit_penalty=-1.0 * sector_exit_scale)
    env = CompetitionEnvCentral(progress_weight=progress_weight, **sp)
    env = FlattenConcatObs(env)
    env.reset(seed=seed)
    return env


def build_env(seed, log_dir, n_envs=1, **kw):
    os.makedirs(log_dir, exist_ok=True)
    if n_envs == 1:
        env = make_raw_env(seed, **kw)
        venv = DummyVecEnv([lambda: Monitor(env, filename=os.path.join(log_dir, "monitor.csv"))])
        return venv, env.local_dim

    def _factory(rank):
        def _init():
            if REPO_ROOT not in sys.path:
                sys.path.insert(0, REPO_ROOT)
            return make_raw_env(seed + 1000 * rank, **kw)
        return _init

    # Don't construct a probe env in this (parent) process just to read local_dim --
    # CompetitionEnv.__init__ unconditionally calls bs.init(), and BlueSky is a
    # process-global singleton (CLAUDE.md). A parent-side probe collides with the
    # SubprocVecEnv children's own bs.init() and corrupts their observations
    # (manifests as a ragged/object-dtype obs array from SB3's _flatten_obs).
    # Read local_dim from an already-spawned worker instead.
    venv = SubprocVecEnv([_factory(i) for i in range(n_envs)], start_method="spawn")
    local_dim = venv.get_attr("local_dim")[0]
    return VecMonitor(venv, filename=os.path.join(log_dir, "monitor.csv")), local_dim


ROLLOUT_TRANSITIONS = 2048
PPO_KWARGS = dict(
    n_steps=2048, batch_size=256, n_epochs=10,
    gamma=0.99, gae_lambda=0.95, clip_range=0.2,
    ent_coef=0.0, learning_rate=3e-4,
    policy_kwargs=dict(net_arch=[128, 128]),
)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--timesteps", type=int, default=1_000_000)
    p.add_argument("--progress-weight", type=float, default=1.0)
    p.add_argument("--safety-scale", type=float, default=1.0)
    p.add_argument("--restricted-scale", type=float, default=None)
    p.add_argument("--sector-exit-scale", type=float, default=None)
    p.add_argument("--label", default="")
    p.add_argument("--models-dir", default=os.path.join(REPO_ROOT, "models"))
    p.add_argument("--logs-dir", default=os.path.join(REPO_ROOT, "logs"))
    p.add_argument("--n-envs", type=int, default=1)
    p.add_argument("--torch-threads", type=int, default=1)
    p.add_argument("--checkpoint-freq", type=int, default=0)
    args = p.parse_args()

    torch.set_num_threads(args.torch_threads)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    tag = f"central{('_' + args.label) if args.label else ''}_seed{args.seed}"
    log_dir = os.path.join(args.logs_dir, tag)
    restricted_scale = args.restricted_scale if args.restricted_scale is not None else args.safety_scale
    sector_exit_scale = args.sector_exit_scale if args.sector_exit_scale is not None else args.safety_scale

    venv, local_dim = build_env(args.seed, log_dir, n_envs=args.n_envs,
                                progress_weight=args.progress_weight,
                                intrusion_scale=args.safety_scale, restricted_scale=restricted_scale,
                                sector_exit_scale=sector_exit_scale)

    ppo_kwargs = dict(PPO_KWARGS)
    if args.n_envs > 1:
        if ROLLOUT_TRANSITIONS % args.n_envs:
            raise ValueError(f"--n-envs {args.n_envs} must divide {ROLLOUT_TRANSITIONS}")
        ppo_kwargs["n_steps"] = ROLLOUT_TRANSITIONS // args.n_envs
    policy_kwargs = dict(ppo_kwargs.pop("policy_kwargs"))
    policy_kwargs["features_extractor_kwargs"] = dict(local_dim=local_dim)

    from scripts.mappo_policy import CentralCriticPolicy
    model = PPO(CentralCriticPolicy, venv, seed=args.seed, verbose=1,
                policy_kwargs=policy_kwargs, **ppo_kwargs)
    print(f"[central] {tag}: {args.timesteps} steps, n_envs={args.n_envs}, local_dim={local_dim}")

    callback = None
    if args.checkpoint_freq > 0:
        from stable_baselines3.common.callbacks import CheckpointCallback
        ckpt_dir = os.path.join(args.models_dir, "checkpoints", tag)
        os.makedirs(ckpt_dir, exist_ok=True)
        callback = CheckpointCallback(save_freq=args.checkpoint_freq,
                                      save_path=ckpt_dir, name_prefix="ckpt")

    model.learn(total_timesteps=args.timesteps, progress_bar=False, callback=callback)

    os.makedirs(args.models_dir, exist_ok=True)
    out = os.path.join(args.models_dir, f"ppo_{tag}")
    model.save(out)
    print(f"[central] saved {out}.zip")
    venv.close()


if __name__ == "__main__":
    main()
