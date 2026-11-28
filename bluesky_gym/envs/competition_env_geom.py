"""
Build-order Step 4 (single-agent): polygon-aware obstacle geometry.

``CompetitionEnvGeom`` is a minimal, separable subclass of ``CompetitionEnv``
that *adds* the polygon features from ``competition_geom`` to the observation and
changes nothing else, so a paired ablation against ``CompetitionEnvShaped``
isolates the effect of the better static-geometry representation. The base
centroid+enclosing-radius obstacle features are kept (additive ablation, matching
how the Step 1 V1 ego features were tested), so a null result means the extra
geometric information does not bind rather than that it was swapped for something.

``CompetitionEnvGeomShaped`` layers the progress-to-goal reward shaping (the
adopted baseline) on top, so the only difference from the shaped baseline is the
obstacle observation.
"""

from bluesky_gym.envs.competition_env import CompetitionEnv
from bluesky_gym.envs.competition_env_shaped import ShapedRewardMixin
from bluesky_gym.envs.competition_geom import PolygonGeomMixin


class CompetitionEnvGeom(PolygonGeomMixin, CompetitionEnv):
    """CompetitionEnv + polygon-aware obstacle geometry (base reward)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.observation_space = self._geom_extend_space(self.observation_space)

    def _get_obs(self, ac_id):
        return {**super()._get_obs(ac_id), **self._geom_obs(ac_id)}


class CompetitionEnvGeomShaped(ShapedRewardMixin, CompetitionEnvGeom):
    """Polygon-aware obstacle geometry + progress-to-goal reward shaping."""
