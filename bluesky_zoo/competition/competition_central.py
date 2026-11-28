"""
Centralised-critic (MAPPO / CTDE) multi-agent env.

`CompetitionZooEnvCentral` extends the shaped-reward env with a `_global` joint-state
key in every agent's observation: a fixed-size vector describing ALL agents (position
relative to sector centre, heading, speed, alive flag), in canonical agent order,
zero-padded for agents that have already reached their goal.

The actor ignores `_global` (decentralised execution); the centralised critic
(see scripts/mappo_policy.py) consumes it for lower-variance, better-credit-assigned
value estimates in the non-stationary multi-agent setting. Scored metrics are
unchanged — `_global` only affects the learning signal, and the trained actor needs
only its local observation at execution time.
"""
import numpy as np
import bluesky as bs
from gymnasium import spaces

from bluesky_zoo.competition.competition_shaped import CompetitionZooEnvShaped

NM2KM = 1.852
GLOBAL_PER_AGENT = 5   # [dx_center, dy_center, cos_hdg, sin_hdg, alive]


class CompetitionZooEnvCentral(CompetitionZooEnvShaped):
    """Shaped MA env + a joint-state `_global` observation key for a centralised critic."""

    GLOBAL_KEY = "_global"

    def __init__(self, *args, pos_norm_nm=120.0, **kwargs):
        super().__init__(*args, **kwargs)
        self._pos_norm = pos_norm_nm
        gdim = GLOBAL_PER_AGENT * self.n_agents
        base = self.observation_spaces[self.possible_agents[0]].spaces
        obs_space = spaces.Dict({
            **base,
            self.GLOBAL_KEY: spaces.Box(-np.inf, np.inf, shape=(gdim,), dtype=np.float64),
        })
        self.observation_spaces = {a: obs_space for a in self.possible_agents}

    def _global_state(self):
        """Joint state over all possible agents, canonical order, zero-padded for dead ones."""
        clat, clon = self.scenario.center
        g = np.zeros((self.n_agents, GLOBAL_PER_AGENT), dtype=np.float64)
        for i, ac in enumerate(self.possible_agents):
            idx = bs.traf.id2idx(ac)
            if idx < 0:                         # reached goal / removed
                continue
            # position relative to sector centre in NM (x=north, y=east), normalized
            dlat = bs.traf.lat[idx] - clat
            dlon = bs.traf.lon[idx] - clon
            dx = dlat * 60.0
            dy = dlon * 60.0 * np.cos(np.deg2rad(clat))
            hr = np.deg2rad(bs.traf.hdg[idx])
            g[i] = [dx / self._pos_norm, dy / self._pos_norm, np.cos(hr), np.sin(hr), 1.0]
        return g.reshape(-1)

    def _get_obs(self, ac_id):
        return {**super()._get_obs(ac_id), self.GLOBAL_KEY: self._global_state()}
