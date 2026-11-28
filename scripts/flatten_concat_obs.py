"""
``FlattenConcatObs`` for the single-agent W2 (privileged-critic) track.

Deliberately its own module, imported normally by both
``train_competition_central.py`` and ``eval_competition_central.py`` --
**do not move this class into either of those** (or any other ``-m``-invoked
entry-point script). A class defined in a module that is run as ``__main__``
gets reconstructed "by value" by cloudpickle inside each ``SubprocVecEnv``
spawned child instead of being imported normally, and that reconstruction was
observed to silently lose the ``gymnasium.ObservationWrapper.reset()``
override -- `.reset()` falls back to the base `Wrapper.reset()` and returns
the raw Dict obs unflattened, which SB3's `_flatten_obs` then can't stack
into a homogeneous batch (surfaces as `TypeError: can't convert np.ndarray of
type numpy.object_...` deep in `collect_rollouts`, only at `--n-envs > 1`).
Confirmed by a minimal repro; keeping this class in its own always-imported
module is the fix, not a training-script detail.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces


class FlattenConcatObs(gym.ObservationWrapper):
    """Flatten the Dict obs to a Box: sorted local keys first, ``_global`` trailing.

    Mirrors ``scripts/train_zoo_mappo.py``'s wrapper of the same name (there a
    PettingZoo ``BaseParallelWrapper``; here a plain Gymnasium
    ``ObservationWrapper`` since this track has one agent). Exposes
    ``local_dim`` so ``CentralCriticPolicy`` can split the flat vector back
    into (actor, critic) halves.
    """

    def __init__(self, env, global_key="_global"):
        super().__init__(env)
        s0 = env.observation_space
        self.global_key = global_key
        self.local_keys = sorted(k for k in s0.spaces if k != global_key)
        self.local_dim = int(sum(np.prod(s0[k].shape) for k in self.local_keys))
        self.global_dim = int(np.prod(s0[global_key].shape))
        self.observation_space = spaces.Box(
            -np.inf, np.inf, (self.local_dim + self.global_dim,), np.float64)

    def observation(self, obs):
        local = np.concatenate([np.asarray(obs[k], np.float64).ravel() for k in self.local_keys])
        return np.concatenate([local, np.asarray(obs[self.global_key], np.float64).ravel()])
