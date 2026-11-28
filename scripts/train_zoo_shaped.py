"""
Multi-agent PPO trainer on the shaped-reward zoo env (parameter sharing).

Same SuperSuit stack as the shipped train_zoo.py (single ParallelEnv exposed as
N homogeneous sub-envs behind one shared policy — required because BlueSky is a
process singleton), but on CompetitionZooEnvShaped (progress-to-goal shaping) so
the agents actually navigate instead of loitering. Saves the shared policy.

Run (from repo root):
    python -m scripts.train_zoo_shaped --seed 0 --timesteps 2000000 --n-agents 10
"""
import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import supersuit as ss
import torch
from gymnasium import spaces
from pettingzoo.utils import BaseParallelWrapper
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecMonitor
from supersuit.vector.sb3_vector_wrapper import SB3VecEnvWrapper

from bluesky_zoo.competition.competition_shaped import CompetitionZooEnvShaped


class FlattenObs(BaseParallelWrapper):
    """Flatten each agent's Dict observation into a 1-D Box (as in train_zoo.py)."""

    def __init__(self, env):
        super().__init__(env)
        self._flat = {a: spaces.flatten_space(env.observation_space(a))
                      for a in env.possible_agents}

    def observation_space(self, agent):
        return self._flat[agent]

    def _flatten(self, observations):
        return {a: spaces.flatten(self.env.observation_space(a), obs)
                for a, obs in observations.items()}

    def reset(self, seed=None, options=None):
        observations, infos = self.env.reset(seed=seed, options=options)
        return self._flatten(observations), infos

    def step(self, actions):
        observations, rewards, terminations, truncations, infos = self.env.step(actions)
        return self._flatten(observations), rewards, terminations, truncations, infos


def make_vec_env(n_agents, progress_weight, sector_penalty=-1.0, geom=False):
    EnvCls = CompetitionZooEnvShaped
    if geom:
        from bluesky_zoo.competition.competition_geom import CompetitionZooEnvGeomShaped
        EnvCls = CompetitionZooEnvGeomShaped
    env = EnvCls(render_mode=None, n_agents=n_agents,
                 progress_weight=progress_weight,
                 sector_exit_penalty=sector_penalty)
    env = FlattenObs(env)
    env = ss.black_death_v3(env)
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = SB3VecEnvWrapper(env)
    return VecMonitor(env)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--timesteps", type=int, default=2_000_000)
    p.add_argument("--n-agents", type=int, default=10)
    p.add_argument("--progress-weight", type=float, default=1.0)
    p.add_argument("--sector-penalty", type=float, default=1.0,
                   help="magnitude of the sector-exit penalty (stored negated)")
    p.add_argument("--label", default="", help="tag inserted into the model name")
    p.add_argument("--geom", action="store_true",
                   help="use the polygon-geometry obs env (Step 4)")
    p.add_argument("--models-dir", default=os.path.join(REPO_ROOT, "models"))
    args = p.parse_args()

    torch.set_num_threads(1)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    venv = make_vec_env(args.n_agents, args.progress_weight,
                        sector_penalty=-abs(args.sector_penalty), geom=args.geom)
    # NB: do NOT pass seed= to PPO — SB3 would call venv.seed(), which SuperSuit's
    # MarkovVectorEnv doesn't implement. Global np/torch seeds (above) suffice.
    model = PPO("MlpPolicy", venv,
                n_steps=512, batch_size=128, n_epochs=10,
                gae_lambda=0.95, gamma=0.99, ent_coef=0.0, learning_rate=3e-4,
                policy_kwargs=dict(net_arch=[128, 128]), verbose=1)
    print(f"[train_zoo_shaped] seed{args.seed}: {args.timesteps} steps, {args.n_agents} agents")
    model.learn(total_timesteps=args.timesteps, progress_bar=False)

    os.makedirs(args.models_dir, exist_ok=True)
    tag = f"ma_shaped{('_' + args.label) if args.label else ''}_seed{args.seed}"
    out = os.path.join(args.models_dir, f"ppo_{tag}")
    model.save(out)
    print(f"[train_zoo_shaped] saved {out}.zip")
    venv.close()


if __name__ == "__main__":
    main()
