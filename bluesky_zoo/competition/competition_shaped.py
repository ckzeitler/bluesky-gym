"""
Multi-agent shaped-reward env: the single-agent progress-shaping win, ported.

`CompetitionZooEnvShaped` adds the same potential-based progress-to-goal shaping
(Phi(s) = -goal_distance_nm) and larger reach_reward that fixed PPO loitering in
the single-agent env (goal completion 2% -> 99%), applied per agent. The scored
metrics (_update_metrics/_get_info) are untouched — only the training signal
changes. Progress is tracked per agent and reset each episode.

See bluesky_gym/envs/competition_env_shaped.py for the single-agent original.
"""
import bluesky as bs

from core.tools import kwikqdrdist
from bluesky_zoo.competition.competition import CompetitionZooEnv


class CompetitionZooEnvShaped(CompetitionZooEnv):
    """Multi-agent competition env + per-agent progress-to-goal reward shaping."""

    def __init__(self, *args, progress_weight=1.0, reach_reward=50.0, **kwargs):
        super().__init__(*args, reach_reward=reach_reward, **kwargs)
        self.progress_weight = progress_weight
        self._prev_goal_dist = {}

    def _goal_dist_nm(self, ac_id):
        idx = bs.traf.id2idx(ac_id)
        goal_lat, goal_lon = self._goal[ac_id]
        _, d = kwikqdrdist(bs.traf.lat[idx], bs.traf.lon[idx], goal_lat, goal_lon)
        return d

    def reset(self, *args, **kwargs):
        observations, infos = super().reset(*args, **kwargs)
        self._prev_goal_dist = {a: self._goal_dist_nm(a) for a in self.agents}
        return observations, infos

    def _get_reward(self, ac_id):
        base_r = super()._get_reward(ac_id)
        d = self._goal_dist_nm(ac_id)
        prev = self._prev_goal_dist.get(ac_id)
        progress = (prev - d) if prev is not None else 0.0
        self._prev_goal_dist[ac_id] = d
        return base_r + self.progress_weight * progress
