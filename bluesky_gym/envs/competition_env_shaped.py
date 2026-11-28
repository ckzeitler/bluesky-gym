"""
Reward fix: dense progress-to-goal shaping.

Step 1's paired eval showed PPO converging to a loiter-and-avoid local optimum
(goal completion ~2-3%, worse than the neutral baseline) under the base reward,
whose only goal signal is a one-off ``reach_reward=1.0`` — far too weak against
the per-step penalties dodged by NOT flying the conflict-dense direct path.

``ShapedRewardMixin`` adds a potential-based shaping term (Ng et al. 1999) with
potential Phi(s) = -distance_to_goal: each step earns ``progress_weight`` times
the NM of goal-distance closed. Potential-based shaping is policy-invariant (it
cannot change the optimal policy, only densify the learning signal), and it is
orthogonal to the observation design, so the Step-1 obs ablation can be re-run on
top by choosing the obs base class:

    CompetitionEnvShaped     = base obs   + shaped reward
    CompetitionEnvV1Shaped   = v1 obs      + shaped reward

The scored metrics (_update_metrics/_get_info) are untouched — only the training
signal changes.
"""
import bluesky as bs

from core.tools import kwikqdrdist
from bluesky_gym.envs.competition_env import CompetitionEnv
from bluesky_gym.envs.competition_env_v1 import CompetitionEnvV1


class ShapedRewardMixin:
    """Adds potential-based progress-to-goal shaping on top of the base reward."""

    def __init__(self, *args, progress_weight=0.2, reach_reward=50.0, **kwargs):
        super().__init__(*args, reach_reward=reach_reward, **kwargs)
        self.progress_weight = progress_weight
        self._prev_goal_dist_nm = None

    def _goal_dist_nm(self, ac_id):
        idx = bs.traf.id2idx(ac_id)
        _, d = kwikqdrdist(bs.traf.lat[idx], bs.traf.lon[idx],
                           self.goal_lat, self.goal_lon)
        return d

    def reset(self, *args, **kwargs):
        obs, info = super().reset(*args, **kwargs)
        self._prev_goal_dist_nm = self._goal_dist_nm(self.agent)
        return obs, info

    def _get_reward(self, ac_id):
        base_r = super()._get_reward(ac_id)
        d = self._goal_dist_nm(ac_id)
        progress = (self._prev_goal_dist_nm - d) if self._prev_goal_dist_nm is not None else 0.0
        self._prev_goal_dist_nm = d
        return base_r + self.progress_weight * progress


class CompetitionEnvShaped(ShapedRewardMixin, CompetitionEnv):
    """Base observation + shaped reward."""


class CompetitionEnvV1Shaped(ShapedRewardMixin, CompetitionEnvV1):
    """V1 observation (outstanding-command + clock) + shaped reward."""
