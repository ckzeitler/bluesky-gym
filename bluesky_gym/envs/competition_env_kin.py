"""
Build order Step 3: derived conflict kinematics.

`CompetitionEnvKinShaped` extends the working shaped-reward baseline
(`CompetitionEnvShaped` = base obs + progress shaping) with the two per-intruder
edge features CLAUDE.md flags as highest value, so a paired ablation against
`base_shaped` isolates their effect:

  * ``time_to_los``  — time (s) until the intruder enters the 5 NM separation
    ring, i.e. the first positive root of ``||r + v_rel * t|| = R_los``, clipped
    to [0, los_horizon] and normalized. 0 = already in LOS; 1 = no LOS within the
    horizon (diverging / passing clear). This is the single most predictive
    conflict feature and, unlike the base obs, is a direct lookahead.
  * ``in_intrusion`` — 1 if the intruder is currently within 5 NM, else 0. Gives
    the rising-edge / hysteresis signal the scored metric needs.

Intruders are sorted by current distance (same order as IntruderObservation), so
the new per-slot arrays align with the existing intruder slots; padding is 0 for
in_intrusion and 1 (no threat) for time_to_los. The CPA math clips and flags the
diverging case explicitly rather than passing inf/NaN through (per CLAUDE.md).
"""
import numpy as np
import bluesky as bs
from gymnasium import spaces

from bluesky_gym.envs.competition_env_shaped import CompetitionEnvShaped

NM2M = 1852.0


class CompetitionEnvKinShaped(CompetitionEnvShaped):
    """base obs + shaped reward + time-to-LOS / in_intrusion conflict kinematics."""

    def __init__(self, *args, los_horizon=300.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.los_horizon = los_horizon
        self.R_los = self.intrusion_distance * NM2M   # 5 NM in metres
        n = self.n_intruders
        self.observation_space = spaces.Dict({
            **self.observation_space.spaces,
            "time_to_los":  spaces.Box(0.0, 1.0, shape=(n,), dtype=np.float64),
            "in_intrusion": spaces.Box(0.0, 1.0, shape=(n,), dtype=np.float64),
        })

    def _time_to_los(self, rn, re, vrn, vre):
        """First positive t with ||r + v_rel t|| = R_los, else los_horizon."""
        a = vrn * vrn + vre * vre
        c = rn * rn + re * re - self.R_los * self.R_los
        if c <= 0.0:
            return 0.0                      # already inside the ring
        if a < 1e-9:
            return self.los_horizon         # no relative motion, not inside
        b = 2.0 * (rn * vrn + re * vre)
        disc = b * b - 4.0 * a * c
        if disc <= 0.0:
            return self.los_horizon         # never reaches the ring
        sq = np.sqrt(disc)
        t1 = (-b - sq) / (2.0 * a)
        t2 = (-b + sq) / (2.0 * a)
        t = min(t for t in (t1, t2) if t > 0.0) if (t1 > 0 or t2 > 0) else self.los_horizon
        return float(np.clip(t, 0.0, self.los_horizon))

    def _kin_feats(self, ac_id):
        n = self.n_intruders
        time_to_los = np.ones(n)            # pad = 1.0 (no threat)
        in_intrusion = np.zeros(n)          # pad = 0.0
        idx = bs.traf.id2idx(ac_id)
        others = [i for i in range(bs.traf.ntraf) if i != idx]
        if others:
            own_lat = bs.traf.lat[idx]; own_lon = bs.traf.lon[idx]
            olat = np.asarray([bs.traf.lat[j] for j in others])
            olon = np.asarray([bs.traf.lon[j] for j in others])
            # vectorized distance for the sort (same helper IntruderObservation uses)
            dist_nm = np.asarray(bs.tools.geo.kwikdist(
                np.full(len(others), own_lat), np.full(len(others), own_lon),
                olat, olon)).flatten()
            order = np.argsort(dist_nm)[:n]
            own_hr = np.deg2rad(bs.traf.hdg[idx]); own_tas = bs.traf.tas[idx]
            vn_own = np.cos(own_hr) * own_tas; ve_own = np.sin(own_hr) * own_tas
            for slot, k in enumerate(order):
                j = others[int(k)]
                qdr, d_nm = bs.tools.geo.kwikqdrdist(own_lat, own_lon,
                                                     bs.traf.lat[j], bs.traf.lon[j])
                d_m = d_nm * NM2M; qr = np.deg2rad(qdr)
                rn = d_m * np.cos(qr); re = d_m * np.sin(qr)
                jhr = np.deg2rad(bs.traf.hdg[j]); jtas = bs.traf.tas[j]
                vrn = np.cos(jhr) * jtas - vn_own
                vre = np.sin(jhr) * jtas - ve_own
                time_to_los[slot] = self._time_to_los(rn, re, vrn, vre) / self.los_horizon
                in_intrusion[slot] = 1.0 if d_nm < self.intrusion_distance else 0.0
        return {"time_to_los": time_to_los, "in_intrusion": in_intrusion}

    def _get_obs(self, ac_id):
        return {**super()._get_obs(ac_id), **self._kin_feats(ac_id)}
