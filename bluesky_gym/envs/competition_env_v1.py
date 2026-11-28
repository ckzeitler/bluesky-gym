"""
Build-order Step 1: close the observability holes.

`CompetitionEnvV1` is a minimal, separable subclass of `CompetitionEnv` that adds
exactly three ego scalars to the observation and changes nothing else, so an
ablation against the base env isolates their effect:

  * ``outstanding_hdg`` = wrap(selhdg - hdg) / d_heading
      The autopilot holds ``selhdg`` across decision windows, and the turn-rate
      limit means a commanded turn usually is NOT complete when the next decision
      arrives. The base obs shows current heading but not this committed-but-
      unfinished turn — a genuine partial-observability hole. Normalized by
      d_heading so |value| ~ 1 means "about one full heading command still owed".

  * ``outstanding_spd`` = (selspd - cas) / d_speed_ms
      Same argument for the speed setpoint. d_speed_ms is the realized m/s change
      per unit action (d_speed is applied in knots; see core/actions.py), so the
      normalizer matches the command scale.

  * ``time_remaining`` = clamp(1 - flight_time / episode_time_limit, 0, 1)
      The env truncates on simulated time and flight_time is scored, but the base
      obs has no clock, so the MDP is not Markov w.r.t. its own horizon.

Everything else (reward, action, scoring, all other obs components) is inherited
unchanged. Point `scripts.evaluate_competition.make_env` at this class to score it.
"""

import numpy as np
import bluesky as bs
from gymnasium import spaces

from bluesky_gym.envs.competition_env import CompetitionEnv
from core.actions import MpS2Kt


def _wrap180(deg):
    return ((deg + 180.0) % 360.0) - 180.0


class CompetitionEnvV1(CompetitionEnv):
    """CompetitionEnv + outstanding-command state + a horizon clock."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # realized m/s change per unit speed action (d_speed is in knots)
        self._d_speed_ms = self.d_speed / MpS2Kt
        # extend, don't rebuild: keep every inherited key identical
        self.observation_space = spaces.Dict({
            **self.observation_space.spaces,
            "outstanding_hdg":  spaces.Box(-np.inf, np.inf, shape=(1,), dtype=np.float64),
            "outstanding_spd":  spaces.Box(-np.inf, np.inf, shape=(1,), dtype=np.float64),
            "time_remaining":   spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float64),
        })

    def _ego_extra(self, ac_id):
        idx = bs.traf.id2idx(ac_id)
        # Autopilot heading setpoint is the target track (ap.trk); with no wind it
        # equals the commanded heading. selspd is the selected CAS (m/s). Both are
        # held across decision windows while the turn/accel completes (verified).
        outstanding_hdg = _wrap180(bs.traf.ap.trk[idx] - bs.traf.hdg[idx]) / self.d_heading
        outstanding_spd = (bs.traf.selspd[idx] - bs.traf.cas[idx]) / self._d_speed_ms
        frac = self.metrics[ac_id]["flight_time"] / self.episode_time_limit
        time_remaining = float(np.clip(1.0 - frac, 0.0, 1.0))
        return {
            "outstanding_hdg": np.array([outstanding_hdg], dtype=np.float64),
            "outstanding_spd": np.array([outstanding_spd], dtype=np.float64),
            "time_remaining":  np.array([time_remaining], dtype=np.float64),
        }

    def _get_obs(self, ac_id):
        return {**super()._get_obs(ac_id), **self._ego_extra(ac_id)}
