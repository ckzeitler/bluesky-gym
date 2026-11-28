"""
W2 (``IMPROVEMENT_PLAN.md``): privileged (asymmetric) critic for single-agent.

Adds a ``_global`` observation key carrying scenario information ``_get_obs``
is not allowed to touch (``CLAUDE.md``'s information boundary): every
intruder's full route, every obstacle's real polygon, remaining time budget,
initial goal distance. This is legal because it feeds a VALUE function, not
an observation the deployed actor conditions its action on -- mirrors the
same asymmetry ``bluesky_zoo/competition/competition_central.py`` already
uses for MAPPO (``REPORT.md`` Sec.4.6/Sec.3.3), just carrying scenario state
instead of other agents' joint state (single-agent has no other agents).

Must be paired with ``CentralCriticPolicy`` (``scripts/mappo_policy.py``) via
the ``FlattenConcatObs`` wrapper in ``scripts/train_competition_central.py``
-- using this class with a plain ``MultiInputPolicy`` would hand the actor
privileged information and invalidate any submission built on it.
"""
import numpy as np
import bluesky as bs
from gymnasium import spaces

from core.scenario import resample_perimeter
from core.tools import kwikqdrdist
from bluesky_gym.envs.competition_env_shaped import CompetitionEnvShaped
from bluesky_gym.envs.common import functions as fn

GLOBAL_KEY = "_global"
ROUTE_WPTS = 3     # max waypoints per intruder route (core/scenario.py never emits more)
OBSTACLE_PTS = 8   # resampled boundary points per obstacle (core.scenario.resample_perimeter)


class CompetitionEnvCentral(CompetitionEnvShaped):
    """Base observation + shaped reward + a privileged ``_global`` key for CTDE."""

    def __init__(self, *args, pos_norm_nm=120.0, **kwargs):
        super().__init__(*args, **kwargs)
        self._pos_norm = pos_norm_nm
        gdim = self.n_intruders * ROUTE_WPTS * 2 + self.n_obstacles * OBSTACLE_PTS * 2 + 2
        self.global_dim = gdim
        self.observation_space = spaces.Dict({
            **self.observation_space.spaces,
            GLOBAL_KEY: spaces.Box(-np.inf, np.inf, shape=(gdim,), dtype=np.float64),
        })

    def reset(self, *args, **kwargs):
        self._init_goal_dist_nm = None  # lazily set on the first _global_state() call below
        return super().reset(*args, **kwargs)

    def _global_state(self):
        if self._init_goal_dist_nm is None:
            idx = bs.traf.id2idx(self.agent)
            _, self._init_goal_dist_nm = kwikqdrdist(
                bs.traf.lat[idx], bs.traf.lon[idx], self.goal_lat, self.goal_lon)

        center = np.array(self.scenario.center)
        parts = []
        for i in range(self.n_intruders):
            row = np.zeros(ROUTE_WPTS * 2)
            if i < len(self.scenario.intruder_routes):
                wps = self.scenario.intruder_routes[i].waypoints
                for j in range(ROUTE_WPTS):
                    src = wps[j] if j < len(wps) else wps[-1]
                    row[2 * j:2 * j + 2] = fn.latlong_to_nm(center, np.array(src)) / self._pos_norm
            parts.append(row)
        for k in range(self.n_obstacles):
            row = np.zeros(OBSTACLE_PTS * 2)
            if k < len(self.scenario.obstacles):
                verts = resample_perimeter(self.scenario.obstacles[k].vertices, OBSTACLE_PTS)
                for p in range(OBSTACLE_PTS):
                    row[2 * p:2 * p + 2] = fn.latlong_to_nm(center, verts[p]) / self._pos_norm
            parts.append(row)
        elapsed = self.metrics[self.agent]["flight_time"]
        remaining = 1.0 - elapsed / self.episode_time_limit
        parts.append(np.array([remaining, self._init_goal_dist_nm / self._pos_norm]))
        return np.concatenate(parts)

    def _get_obs(self, ac_id):
        return {**super()._get_obs(ac_id), GLOBAL_KEY: self._global_state()}
