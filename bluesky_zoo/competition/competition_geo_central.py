"""
``MA_GRAPH_CRITIC_ORDER.md`` §1.1: the ``ma_arcmask_pohull_geo6`` env plus a ``_global``
joint-state key, for the centralised graph critic.

One override -- ``_get_obs`` appends ``_global``; everything else is
``CompetitionZooEnvArcMaskGeo6`` verbatim. ``competition_central.py`` implements the same
pattern for the PPO-era shaped env with a 5-float per-agent block; this is a separate
class rather than a refactor of that one, because that class is the anchor of a reported
MAPPO result and its block layout must not move.

**The actor never sees ``_global``.** ``gymnasium.spaces.Dict`` sorts its keys, and ``_``
(0x5F) sorts below every lowercase letter, so under ``spaces.flatten`` the joint block
lands **first** in the flat vector, not last as ``mappo_policy.py``'s ``SplitExtractor``
assumes for its own env. Every consumer here computes the slice offset from the flattened
space (``global_slice``) and asserts it; no offset is written as a literal anywhere.

**Information boundary** (``MA_GRAPH_CRITIC_ORDER.md`` §1.6, carried to the report). Per
agent the block carries current position, heading and ground speed (surveillance-
observable), the two outstanding autopilot commands (Mode S EHS-downlinkable in reality;
not in any agent's own observation here), the arc-mask latch state, and **the agent's goal
position** -- intent information a real surveillance picture would not carry, admitted by
user ruling of 2026-09-01 on the principle that this is exactly what CTDE licenses. There
are no ``intruder_routes`` in the multi-agent env and nothing here reads any future state:
every field is current sim state or a fixed per-episode goal. The scoring layer is
untouched.

A **dead agent's block is exactly zero, alive flag included**. That is load-bearing
downstream: ``black_death_v3`` zero-pads a finished agent's whole observation, so a dead
agent's own block read out of its own row is zero either way, and the critic can recover
the joint state from the *diagonal* of the stacked rows without having to know which rows
are live first (see ``scripts/graph_critic_sac.py``).
"""
import numpy as np
import bluesky as bs
from gymnasium import spaces

from bluesky_gym.envs.common import functions as fn
from core.tools import kwikqdrdist
from bluesky_zoo.competition.competition_geo import CompetitionZooEnvArcMaskGeo6

#: Floats per agent in the ``_global`` block. The table in §1.1 of the order.
GLOBAL_PER_AGENT = 12

#: Normalisers, one per field group. Named rather than inlined because the critic's
#: edge features have to undo them to get back to NM and m/s.
POS_NORM_NM = 100.0        #: fields 1-2 and 8-9, position / goal relative to centroid
GS_NORM_MS = 150.0         #: field 5, ground speed (the task's nominal TAS)
SEL_HDG_NORM_DEG = 45.0    #: field 6, outstanding heading command (= d_heading)
SEL_SPD_NORM_MS = 3.43     #: field 7, outstanding speed command (the measured d CAS)
GOAL_DIST_NORM_KM = 170.0  #: field 10, great-circle distance to goal

NM2KM = 1.852

#: Field names in block order, for the validation script and the startup line.
GLOBAL_FIELDS = ("alive", "dx", "dy", "cos_hdg", "sin_hdg", "gs",
                 "sel_hdg_rel", "sel_spd_rel", "goal_dx", "goal_dy",
                 "goal_dist", "latched")


def _wrap180(a):
    """Signed angle in (-180, 180]. Same convention as ``core.actions._bound_angle``."""
    return (a + 180.0) % 360.0 - 180.0


class CompetitionZooEnvArcMaskGeoCentral(CompetitionZooEnvArcMaskGeo6):
    """geo6 arc-mask env + a ``_global`` joint-state key for the centralised critic."""

    GLOBAL_KEY = "_global"

    #: Marks the tag for ``describe_zoo_env`` and for the trainer's ``--algo`` guard.
    central = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        gdim = GLOBAL_PER_AGENT * self.n_agents
        base = self.observation_spaces[self.possible_agents[0]].spaces
        obs_space = spaces.Dict({
            **base,
            # Finite bounds would be a lie on `sel_spd_rel`, which is a ratio of two
            # quantities neither of which is clipped; -inf/inf matches every other
            # unbounded key already in this Dict.
            self.GLOBAL_KEY: spaces.Box(-np.inf, np.inf, shape=(gdim,),
                                        dtype=np.float64),
        })
        self.observation_spaces = {a: obs_space for a in self.possible_agents}
        self._sector_centroid_nm = None
        # Realized m/s per unit speed action, exactly as CompetitionEnvV1 computes it.
        # Used only to name the normaliser in the startup line; the field itself is
        # divided by the pinned SEL_SPD_NORM_MS so the block layout is a constant.
        self._d_speed_ms = self.d_speed / 1.94384449

    # ---------------------------------------------------------------- geometry
    def reset(self, *args, **kwargs):
        observations, infos = super().reset(*args, **kwargs)
        self._sector_centroid_nm = self._compute_sector_centroid_nm()
        # The parent's last act is to rebuild every observation against the real
        # guidance field; those were built before the centroid existed, so they carry a
        # zero-centroid `_global`. Rebuild once more rather than ship a first step whose
        # joint block is referenced to the wrong origin.
        observations = {a: self._get_obs(a) for a in self.agents}
        return observations, infos

    def _compute_sector_centroid_nm(self):
        """Area-weighted centroid of the sector polygon, in the (east, north) NM frame.

        ``fn.latlong_to_nm`` returns ``(north, east)`` (``core/scenario.py``'s frame);
        this class works in ``(east, north)`` throughout because the order's field table
        names ``dx`` east and ``dy`` north, so the axes are swapped once, here, and
        nowhere else.
        """
        from shapely.geometry import Polygon
        c = np.array(self.scenario.center, dtype=np.float64)
        ne = np.array([fn.latlong_to_nm(c, np.array(v, dtype=np.float64))
                       for v in self.scenario.sector], dtype=np.float64)
        en = ne[:, ::-1]                       # (north, east) -> (east, north)
        poly = Polygon(en)
        if not poly.is_valid or poly.area == 0.0:
            return en.mean(axis=0)             # degenerate ring: vertex mean
        return np.array([poly.centroid.x, poly.centroid.y], dtype=np.float64)

    def _en_nm(self, lat, lon):
        """A lat/lon as (east, north) NM relative to the sector centroid."""
        c = np.array(self.scenario.center, dtype=np.float64)
        ne = fn.latlong_to_nm(c, np.array([lat, lon], dtype=np.float64))
        return np.array([ne[1], ne[0]], dtype=np.float64) - self._sector_centroid_nm

    # ------------------------------------------------------------------- obs
    def _global_state(self):
        """The joint state, canonical ``possible_agents`` order, zeros for dead agents."""
        g = np.zeros((self.n_agents, GLOBAL_PER_AGENT), dtype=np.float64)
        if self._sector_centroid_nm is None:
            return g.reshape(-1)
        for i, ac in enumerate(self.possible_agents):
            idx = bs.traf.id2idx(ac)
            if idx < 0:                       # captured and deleted from the sim
                continue
            p = self._en_nm(bs.traf.lat[idx], bs.traf.lon[idx])
            hr = np.deg2rad(bs.traf.hdg[idx])
            # Autopilot setpoints, the accessors verified in competition_env_v1.py:57-61:
            # ap.trk is the target track (= commanded heading, no wind), selspd the
            # selected CAS in m/s. Both persist across decision windows.
            sel_hdg = _wrap180(bs.traf.ap.trk[idx] - bs.traf.hdg[idx])
            sel_spd = bs.traf.selspd[idx] - bs.traf.cas[idx]
            goal_lat, goal_lon = self._goal[ac]
            gp = self._en_nm(goal_lat, goal_lon)
            # core.tools.kwikqdrdist is the deterministic copy the env's own reward and
            # observation paths use; it returns NM.
            _, goal_nm = kwikqdrdist(bs.traf.lat[idx], bs.traf.lon[idx],
                                     goal_lat, goal_lon)
            goal_km = goal_nm * NM2KM
            st = self._agent_state.get(ac)
            latched = 1.0 if (st is not None and st._arc_latched) else 0.0
            g[i] = [1.0,
                    p[0] / POS_NORM_NM, p[1] / POS_NORM_NM,
                    np.cos(hr), np.sin(hr),
                    bs.traf.gs[idx] / GS_NORM_MS,
                    sel_hdg / SEL_HDG_NORM_DEG,
                    sel_spd / SEL_SPD_NORM_MS,
                    gp[0] / POS_NORM_NM, gp[1] / POS_NORM_NM,
                    goal_km / GOAL_DIST_NORM_KM,
                    latched]
        return g.reshape(-1)

    def _get_obs(self, ac_id):
        return {**super()._get_obs(ac_id), self.GLOBAL_KEY: self._global_state()}


def global_slice(flat_space, dict_space, key=CompetitionZooEnvArcMaskGeoCentral.GLOBAL_KEY):
    """``(start, stop)`` of ``key`` inside ``spaces.flatten(dict_space, .)``.

    Derived by flattening a one-hot Dict observation, never by arithmetic on assumed key
    order: the whole point of the leading-underscore surprise is that the offset must not
    be a literal anywhere.
    """
    probe = {}
    for k, sp in dict_space.spaces.items():
        probe[k] = np.ones(sp.shape, dtype=np.float64) if k == key \
            else np.zeros(sp.shape, dtype=np.float64)
    flat = spaces.flatten(dict_space, probe)
    idx = np.flatnonzero(flat)
    assert idx.size == dict_space[key].shape[0], "global block is not contiguous"
    start, stop = int(idx[0]), int(idx[-1]) + 1
    assert stop - start == idx.size, "global block is not contiguous"
    assert flat_space.shape[0] == flat.size
    return start, stop
