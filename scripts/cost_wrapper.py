"""Episodic-cost extraction for Track C (CPO / PPO-Lagrangian,
``docs/competition/ALGORITHM_TRACKS.md`` §6).

The Lagrangian constraint needs ``c_t`` (a per-step cost, primarily
``Delta(intrusion_time)``) and the episodic total, without touching
``_get_reward``/``_update_metrics``/``_get_info`` (fixed by the competition
rules) and without adding safety terms back into the reward (the whole point
of this track is that safety lives entirely in the constraint).

Applied to the RAW env, one instance per process, BEFORE any VecEnv wrapping.
This placement matters and is not interchangeable with computing the delta
outside the wrapper (e.g. from consecutive VecEnv ``infos``): SB3's VecEnv
autoresets on ``done`` by calling the wrapped env's ``reset()`` immediately
after a terminal ``step()``, and a delta computed from cross-step diffing at
the VecEnv layer would straddle that reset and go hugely negative at every
episode boundary. Inside this wrapper, ``step()`` and ``reset()`` run
synchronously and see the real ``terminated``/``truncated`` flags directly
from the underlying env, so the tracked "previous cumulative value" is reset
exactly once per real episode start and every delta is computed within a
single, un-straddled episode.

Own importable module (not defined inside a ``-m``-invoked script) for the
same spawn-under-``SubprocVecEnv`` reason documented in ``flatten_concat_obs.py``
-- a class defined in ``__main__`` is reconstructed "by value" by cloudpickle
in a spawned child and can silently lose method overrides. That cost the W2
track a debugging session (``W2_PRIVILEGED_CRITIC.md``); keeping this wrapper
in its own module avoids repeating it here.
"""
import gymnasium as gym


class EpisodicCostWrapper(gym.Wrapper):
    """Adds ``info["cost"]`` (per-step delta of the primary constrained metric)
    and, on the terminal step of each episode, ``info["episode_cost"]`` (that
    episode's total) and the same for all three safety metrics
    (``info["cost_all"]`` / ``info["episode_cost_all"]``, dicts) for the
    multi-constraint variant.
    """

    METRIC_KEYS = ("intrusion_time", "time_in_restricted_area", "time_outside_sector")

    def __init__(self, env, primary="intrusion_time"):
        super().__init__(env)
        if primary not in self.METRIC_KEYS:
            raise ValueError(f"primary must be one of {self.METRIC_KEYS}, got {primary!r}")
        self.primary = primary
        self._prev = dict.fromkeys(self.METRIC_KEYS, 0.0)
        self._episode_cost = dict.fromkeys(self.METRIC_KEYS, 0.0)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        for k in self.METRIC_KEYS:
            self._prev[k] = float(info.get(k, 0.0))
            self._episode_cost[k] = 0.0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        deltas = {}
        for k in self.METRIC_KEYS:
            cur = float(info.get(k, 0.0))
            d = cur - self._prev[k]
            self._prev[k] = cur
            self._episode_cost[k] += d
            deltas[k] = d
        info["cost"] = deltas[self.primary]
        info["cost_all"] = deltas
        if terminated or truncated:
            info["episode_cost"] = self._episode_cost[self.primary]
            info["episode_cost_all"] = dict(self._episode_cost)
        return obs, reward, terminated, truncated, info
