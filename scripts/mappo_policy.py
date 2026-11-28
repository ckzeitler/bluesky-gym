"""
Centralised-critic actor-critic policy for SB3 (MAPPO / CTDE).

The observation is a Dict containing the usual local keys plus a `_global` joint-state
key (see bluesky_zoo/competition/competition_central.py). This policy routes:
  * actor  (policy_layers): local keys only  -> decentralised execution
  * critic (value_layers) : local keys + `_global` -> centralised value function

Implemented with share_features_extractor=True and a features extractor that returns a
`(local, global)` tuple, consumed by a custom mlp_extractor exposing forward /
forward_actor / forward_critic — the three entry points SB3's ActorCriticPolicy uses.
"""
import numpy as np
import torch as th
from torch import nn
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


def _mlp(in_dim, arch, act):
    layers, last = [], in_dim
    for h in arch:
        layers += [nn.Linear(last, h), act()]
        last = h
    return nn.Sequential(*layers), last


class SplitExtractor(BaseFeaturesExtractor):
    """Split a flat Box obs [local | global] by index so actor and critic differ.

    The env flattens the Dict obs to a Box with the local features first and the
    `_global` joint-state vector as the trailing `global_dim` entries (see
    FlattenConcatObs). ``local_dim`` is passed via features_extractor_kwargs.
    """

    def __init__(self, observation_space, local_dim):
        self.local_dim = int(local_dim)
        self.global_dim = int(observation_space.shape[0]) - self.local_dim
        super().__init__(observation_space, features_dim=int(observation_space.shape[0]))

    def forward(self, obs):
        return obs[:, :self.local_dim], obs[:, self.local_dim:]


class SplitMlp(nn.Module):
    """mlp_extractor with an asymmetric critic (sees local + global)."""

    def __init__(self, local_dim, global_dim, arch, act):
        super().__init__()
        self.policy_layers, self.latent_dim_pi = _mlp(local_dim, arch, act)
        self.value_layers, self.latent_dim_vf = _mlp(local_dim + global_dim, arch, act)

    def forward(self, feats):
        local, glob = feats
        return self.policy_layers(local), self.value_layers(th.cat([local, glob], dim=1))

    def forward_actor(self, feats):
        return self.policy_layers(feats[0])

    def forward_critic(self, feats):
        local, glob = feats
        return self.value_layers(th.cat([local, glob], dim=1))


class CentralCriticPolicy(ActorCriticPolicy):
    """PPO policy on a flat [local | global] Box: actor uses local, critic uses both."""

    def __init__(self, *args, **kwargs):
        kwargs["features_extractor_class"] = SplitExtractor
        kwargs["share_features_extractor"] = True
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self):
        ldim = self.features_extractor.local_dim
        gdim = self.features_extractor.global_dim
        arch = self.net_arch["pi"] if isinstance(self.net_arch, dict) else (self.net_arch or [64, 64])
        self.mlp_extractor = SplitMlp(ldim, gdim, list(arch), self.activation_fn)
