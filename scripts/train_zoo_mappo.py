"""
Multi-agent MAPPO trainer: parameter-shared PPO with a CENTRALISED critic.

Same SuperSuit param-sharing stack as train_zoo_shaped.py, but on the centralised
env (Dict obs incl. `_global`) and with CentralCriticPolicy (critic sees the joint
state, actor sees only local). The Dict obs is kept (not flattened) so the policy
can route keys; SB3's MultiInputPolicy machinery handles the Dict VecEnv.

Run:  python -m scripts.train_zoo_mappo --seed 0 --timesteps 2000000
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

from bluesky_zoo.competition.competition_central import CompetitionZooEnvCentral, GLOBAL_PER_AGENT
from scripts.mappo_policy import CentralCriticPolicy


class FlattenConcatObs(BaseParallelWrapper):
    """Flatten each Dict obs to a Box in a controlled order: sorted local keys, then
    `_global` as the trailing block. Exposes ``local_dim`` so the policy can split.
    black_death requires Box spaces, hence the flatten."""

    def __init__(self, env, global_key="_global"):
        super().__init__(env)
        s0 = env.observation_space(env.possible_agents[0])
        self.global_key = global_key
        self.local_keys = sorted(k for k in s0.spaces if k != global_key)
        self.local_dim = int(sum(np.prod(s0[k].shape) for k in self.local_keys))
        self.global_dim = int(np.prod(s0[global_key].shape))
        box = spaces.Box(-np.inf, np.inf, (self.local_dim + self.global_dim,), np.float64)
        self._space = {a: box for a in env.possible_agents}

    def observation_space(self, agent):
        return self._space[agent]

    def _flat(self, observations):
        out = {}
        for a, o in observations.items():
            local = np.concatenate([np.asarray(o[k], np.float64).ravel() for k in self.local_keys])
            out[a] = np.concatenate([local, np.asarray(o[self.global_key], np.float64).ravel()])
        return out

    def reset(self, seed=None, options=None):
        obs, infos = self.env.reset(seed=seed, options=options)
        return self._flat(obs), infos

    def step(self, actions):
        obs, r, t, tr, i = self.env.step(actions)
        return self._flat(obs), r, t, tr, i


def make_vec_env(n_agents, progress_weight):
    env = CompetitionZooEnvCentral(render_mode=None, n_agents=n_agents,
                                   progress_weight=progress_weight)
    env = FlattenConcatObs(env)                  # Dict -> Box [local | global]
    local_dim = env.local_dim
    env = ss.black_death_v3(env)                 # keep dead agents (zero obs) to episode end
    env = ss.pettingzoo_env_to_vec_env_v1(env)   # N sub-envs, one shared policy
    env = SB3VecEnvWrapper(env)
    return VecMonitor(env), local_dim


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--timesteps", type=int, default=2_000_000)
    p.add_argument("--n-agents", type=int, default=10)
    p.add_argument("--progress-weight", type=float, default=1.0)
    p.add_argument("--models-dir", default=os.path.join(REPO_ROOT, "models"))
    args = p.parse_args()

    torch.set_num_threads(1)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    venv, local_dim = make_vec_env(args.n_agents, args.progress_weight)
    model = PPO(CentralCriticPolicy, venv,
                n_steps=512, batch_size=128, n_epochs=10,
                gae_lambda=0.95, gamma=0.99, ent_coef=0.0, learning_rate=3e-4,
                policy_kwargs=dict(net_arch=[128, 128],
                                   features_extractor_kwargs=dict(local_dim=local_dim)),
                verbose=1)
    print(f"[mappo] seed{args.seed}: {args.timesteps} steps, {args.n_agents} agents, centralised critic")
    model.learn(total_timesteps=args.timesteps, progress_bar=False)

    os.makedirs(args.models_dir, exist_ok=True)
    out = os.path.join(args.models_dir, f"ppo_ma_mappo_seed{args.seed}")
    model.save(out)
    print(f"[mappo] saved {out}.zip")
    venv.close()


if __name__ == "__main__":
    main()
