"""
Build-order Step 4 (multi-agent): polygon-aware obstacle geometry.

``CompetitionZooEnvGeomShaped`` adds the same polygon obstacle features as the
single-agent ``CompetitionEnvGeomShaped`` on top of the multi-agent shaped-reward
env (the adopted MA baseline). The features and their computation are shared
verbatim through ``PolygonGeomMixin`` / ``competition_geom``; only the space
wiring differs (PettingZoo keeps one shared space object per agent).

See bluesky_gym/envs/competition_env_geom.py for the single-agent original and
bluesky_gym/envs/competition_geom.py for the geometry.
"""

from bluesky_gym.envs.competition_geom import PolygonGeomMixin
from bluesky_zoo.competition.competition_shaped import CompetitionZooEnvShaped


class CompetitionZooEnvGeomShaped(PolygonGeomMixin, CompetitionZooEnvShaped):
    """Multi-agent shaped-reward env + polygon-aware obstacle geometry."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        base = self.observation_spaces[self.possible_agents[0]]
        extended = self._geom_extend_space(base)
        # spaces stay homogeneous: one shared object for every agent
        self.observation_spaces = {a: extended for a in self.possible_agents}

    def _get_obs(self, ac_id):
        return {**super()._get_obs(ac_id), **self._geom_obs(ac_id)}
