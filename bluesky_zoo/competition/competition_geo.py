"""
``MA_PORT_ORDER.md`` §3: the geo6 guidance field and route observability, per agent.

Multi-agent counterpart of the single-agent ``competition_env_geodesic4/5/6.py``
chain, collapsed into **one class** with the v5/v6 switches pinned as class
attributes. The single-agent line kept four files because each was a separate
experimental arm with its own trained models and results of record; here there is
only the deployed configuration, and carrying three retired arms into a new track
would create tags nothing will ever train.

What is inherited unchanged from the single-agent chain: the potential
(``Phi = -D`` over ``core.graded_grid``'s graded-cost grid Dijkstra), the v5
flyability floor, the v6 never-empty bearing estimator, the three route
observation keys and their conventions, the euclidean fallback on non-finite
``D``, and the snap case in which the route keys are bit-equal to the drift keys.

What the port changes:

* **One field per goal.** Ten agents have ten goals, so ``reset()`` builds ten
  graded fields from the single shared ``SafetyFilter``. Only the Dijkstra differs
  per agent; the static geometry behind it is common.
* **Per-agent route state.** ``_field``, the one-entry ``D`` cache, the route
  bearing/snap/degenerate record, the off-domain and unreachable flags, and the
  episode-level ``geo_disconnected`` flag are all keyed by ``ac_id`` inside
  ``_AgentGeoState``.
* **The reward hook.** The single-agent chain overrides ``_goal_dist_nm(ac_id)``
  and lets ``ShapedRewardMixin`` difference it against a scalar
  ``_prev_goal_dist_nm``; the multi-agent shaped env already keeps
  ``_prev_goal_dist`` as a per-agent dict and calls the same-named hook, so the
  override lands in exactly the same place and nothing else changes.

**No RNG.** The field build is pure geometry; ``reset()`` asserts the scenario
generator's bit-generator state is byte-identical either side of the whole
ten-field loop, so the seeded scenario stream cannot silently desynchronise.
"""
import time

import numpy as np
import bluesky as bs
from gymnasium import spaces

from core.actions import _bound_angle
from core.graded_grid import (build_graded_field, route_distance, route_bearing,
                              line_is_open, ROUTE_DIST_NORM, C_FLOOR_NM)
from bluesky_gym.envs.common import functions as fn
from bluesky_zoo.competition.competition import NM2KM
from bluesky_zoo.competition.competition_arcmask import (
    CompetitionZooEnvArcMask, _AgentArcState,
)


class _AgentGeoState(_AgentArcState):
    """Arc-mask state plus this agent's guidance field and route record."""

    __slots__ = (
        "_field", "_D_cache_key", "_D_cache_val",
        # CompetitionEnvArcMaskGeo4._reset_route_state
        "_last_route_bearing", "_last_route_degenerate", "_last_route_snap",
        "_last_geo_unreachable", "_last_geo_offdomain",
        # episode-level, set once at reset
        "_geo_disconnected",
    )

    def __init__(self):
        self._field = None
        self._geo_disconnected = False
        super().__init__()

    def reset(self):
        super().reset()
        self._reset_route_state()
        self._D_cache_key = None
        self._D_cache_val = None

    def _reset_route_state(self):
        """``CompetitionEnvArcMaskGeo4._reset_route_state``, per agent."""
        self._last_route_bearing = None
        self._last_route_degenerate = False
        # True when the snap case governed: the direct line was mask-clear, so the
        # route keys equal the drift keys exactly.
        self._last_route_snap = False
        # Structurally dead on the v4 chain and recorded as such (v6 §3.2): it fires
        # only on a non-finite D, and `route_distance`'s nearest-flyable fallback
        # never returns one. The condition it was meant to detect is reported by the
        # episode-level `_geo_disconnected` flag instead.
        self._last_geo_unreachable = False
        # The decision was taken from a cell the field does not cover -- inside a mask
        # hull, outside the sector, or inside the sub-C_FLOOR band the v5 floor removed.
        self._last_geo_offdomain = False


class CompetitionZooEnvArcMaskGeo6(CompetitionZooEnvArcMask):
    """Multi-agent arc-mask env + the geo6 graded-cost potential and route keys."""

    STATE_CLS = _AgentGeoState

    #: The arc-mask counters plus the guidance-field ones. ``route_steps`` is its own
    #: denominator rather than ``agent_steps``: the reward hook is also called once per
    #: agent from ``reset`` (to rebase the progress potential against the real field), so
    #: it runs one more time per episode than the decision counter does.
    EP_COUNT_KEYS = CompetitionZooEnvArcMask.EP_COUNT_KEYS + (
        "route_steps", "route_offdomain", "route_unreachable",
        "obs_steps", "route_snap", "route_degenerate",
    )

    #: v5 §2 flyability floor, NM.
    route_c_floor = C_FLOOR_NM
    #: v5 §3 heading tie-break in `route_bearing`.
    route_heading_tiebreak = True
    #: v6 §2 never-empty bearing estimator (furthest-clear-point scoring +
    #: off-domain projection).
    route_never_empty = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # MA_UTD_ORDER.md §3.2 / MA_PORT_RESULTS.md Conclusion 6. Class membership for the
        # two-class reporting, keyed by ac_id and computed once at reset from geometry
        # alone. Deliberately NOT fields of the per-agent state class: that class's field
        # set is asserted equal to the single-agent env's, and these have no single-agent
        # counterpart. Nothing here touches the scoring layer.
        self._unsolvable = {}
        self._goal_hull_depth = {}
        base = self.observation_spaces[self.possible_agents[0]].spaces
        obs_space = spaces.Dict({
            **base,
            "route_cos": spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float64),
            "route_sin": spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float64),
            "route_distance": spaces.Box(0.0, 2.0, shape=(1,), dtype=np.float64),
        })
        self.observation_spaces = {a: obs_space for a in self.possible_agents}
        # Lifetime counters, aggregated over agents, on the same terms as the
        # arc-mask's: never cleared by reset().
        self._route_steps = 0
        self._route_unreachable_steps = 0
        self._route_offdomain_steps = 0
        self._field_build_s = 0.0
        self._field_builds = 0

    # ------------------------------------------------------------------- reset
    def reset(self, *args, **kwargs):
        # Three-phase. The arc-mask parent already runs two: placeholder observations
        # during the base reset, then the real ones once the mask geometry exists. The
        # fields are built between those, so the observations the parent recomputes are
        # already field-aware; then the progress baselines are recomputed against the
        # real potential, because the parent chain's first `_prev_goal_dist` was
        # euclidean (it is taken before the shield -- and therefore the field -- exists).
        observations, infos = super().reset(*args, **kwargs)

        rng_state_before = self.np_random_state()
        t0 = time.perf_counter()
        for agent in self.agents:
            goal_nm = fn.latlong_to_nm(self._shield._center,
                                       np.array(self._goal[agent], dtype=np.float64))
            self._agent_state[agent]._field = build_graded_field(
                self._shield, goal_nm, per_obstacle=self.per_obstacle_hulls,
                c_floor=self.route_c_floor)
        self._field_build_s += time.perf_counter() - t0
        self._field_builds += len(self.agents)
        assert self.np_random_state() == rng_state_before, (
            "graded-field construction drew from the env's rng -- this would "
            "desynchronise the seeded scenario stream (CLAUDE.md RNG hygiene)")

        self._prev_goal_dist = {a: self._goal_dist_nm(a) for a in self.agents}
        self._unsolvable, self._goal_hull_depth = {}, {}
        for agent in self.agents:
            st = self._agent_state[agent]
            st._reset_route_state()
            st._D_cache_key = None
            st._D_cache_val = None
            self._set_geo_disconnected(agent)
            self._classify_goal(agent)
        observations = {a: self._get_obs(a) for a in self.agents}
        return observations, infos

    def np_random_state(self):
        """The scenario stream's bit-generator state.

        ``CompetitionZooEnv`` keeps its generator on ``self._np_random`` (there is no
        Gymnasium ``np_random`` property on a PettingZoo ``ParallelEnv``), so the
        single-agent RNG assertion is expressed through this accessor rather than
        reaching for an attribute that does not exist here.
        """
        return self._np_random.bit_generator.state

    def _set_geo_disconnected(self, ac_id):
        """Does this agent's start cell lie in a flyable component containing its goal?

        ``D`` is a Dijkstra from the goal cell over the flyable domain, so "the start
        cell has a finite ``D``" *is* the component test. Episode-level, because it is a
        property of the scenario-and-goal pair rather than of a step.
        """
        st = self._agent_state[ac_id]
        f = st._field
        if f is None:
            st._geo_disconnected = False
            return
        p = self._own_nm_now(ac_id)
        ci = int(np.clip(round((p[0] - f["origin"][0]) / f["pitch"]), 0, f["shape"][0] - 1))
        cj = int(np.clip(round((p[1] - f["origin"][1]) / f["pitch"]), 0, f["shape"][1] - 1))
        st._geo_disconnected = not bool(f["flyable"][ci, cj]
                                        and np.isfinite(f["D"][ci, cj]))

    def _classify_goal(self, ac_id):
        """Is this aircraft's goal reachable at all under the mask?

        Two geometric conditions, either of which makes the goal unattainable by a policy
        that respects the mask (`MA_PORT_RESULTS.md` §3.5):

        * the goal lies inside a forbidden hull, **deeper than the waypoint capture
          radius** -- so it cannot be captured from outside the hull either; or
        * the start is not in a flyable component containing the goal
          (`geo_disconnected`).

        Depth is the containing hull's minimum half-plane slack, which for a convex hull is
        exactly the distance to its nearest boundary. Pure geometry, evaluated once per
        episode at reset, and recorded rather than acted on: nothing in the observation,
        reward, action or scoring path reads these.
        """
        goal_nm = fn.latlong_to_nm(self._shield._center,
                                   np.array(self._goal[ac_id], dtype=np.float64))
        depth = 0.0
        for normals, offsets in self._arc_geom["hulls"]:
            slack = offsets - goal_nm @ normals.T
            if bool(np.all(slack >= 0.0)):
                depth = max(depth, float(slack.min()))
        capture_nm = self.distance_margin / NM2KM
        self._goal_hull_depth[ac_id] = depth
        self._unsolvable[ac_id] = bool(depth > capture_nm
                                       or self._agent_state[ac_id]._geo_disconnected)

    # ------------------------------------------------------------------ reward
    def _own_nm_now(self, ac_id):
        idx = bs.traf.id2idx(ac_id)
        return fn.latlong_to_nm(self._shield._center,
                                np.array([bs.traf.lat[idx], bs.traf.lon[idx]]))

    def _D_at(self, st, p):
        """``D`` at ``p`` on this agent's field, memoised on the exact position.

        Per agent, not shared: ten agents query in the same env step at ten different
        positions against ten different fields, so a single shared entry would both
        thrash and -- because the key is a position but the field is not part of it --
        be wrong. One entry per agent is enough, for the single-agent reason: that
        agent's position changes every step, so a stale hit is impossible.
        """
        key = (float(p[0]), float(p[1]))
        if st._D_cache_key == key:
            return st._D_cache_val
        val = float(route_distance(p[None, :], st._field)[0])
        st._D_cache_key, st._D_cache_val = key, val
        return val

    def _goal_dist_nm(self, ac_id):
        """``D`` at the aircraft, in NM -- the only reward hook, as in every variant.

        ``CompetitionZooEnvShaped._get_reward`` differences this against that agent's
        own ``_prev_goal_dist`` entry and multiplies by ``progress_weight``, so
        overriding it here changes the potential and nothing else.
        """
        st = self._agent_state.get(ac_id)
        if st is None or st._field is None:
            return super()._goal_dist_nm(ac_id)
        p = self._own_nm_now(ac_id)
        d = self._D_at(st, p)
        self._route_steps += 1
        ep = self._ep(ac_id)
        ep["route_steps"] += 1.0
        f = st._field
        ci = int(np.clip(round((p[0] - f["origin"][0]) / f["pitch"]), 0, f["shape"][0] - 1))
        cj = int(np.clip(round((p[1] - f["origin"][1]) / f["pitch"]), 0, f["shape"][1] - 1))
        st._last_geo_offdomain = not bool(f["flyable"][ci, cj])
        self._route_offdomain_steps += int(st._last_geo_offdomain)
        ep["route_offdomain"] += float(st._last_geo_offdomain)
        if not np.isfinite(d):
            # Disconnected at grid pitch. Euclidean for that step, counted.
            st._last_geo_unreachable = True
            self._route_unreachable_steps += 1
            ep["route_unreachable"] += 1.0
            return float(np.linalg.norm(p - f["goal"]))
        st._last_geo_unreachable = False
        return d

    # --------------------------------------------------------------------- obs
    def _route_features(self, ac_id):
        st = self._agent_state.get(ac_id)
        if st is None or st._field is None:
            # The parent chain calls _get_obs before the field exists; placeholders
            # there, and reset() recomputes the real observation afterwards.
            return 0.0, 0.0, 0.0
        idx = bs.traf.id2idx(ac_id)
        own_hdg = bs.traf.hdg[idx]
        goal_lat, goal_lon = self._goal[ac_id]
        p = self._own_nm_now(ac_id)
        if line_is_open(p, st._field):
            # The direct line clears 1.2 NM throughout, so its multiplier is 1 and it is
            # provably D-optimal -- the route bearing IS the goal bearing. Taken from the
            # same kwikqdrdist source `WaypointObservation` uses, so the route keys are
            # bit-equal to the drift keys here rather than merely close.
            qdr, _ = bs.tools.geo.kwikqdrdist(bs.traf.lat[idx], bs.traf.lon[idx],
                                              goal_lat, goal_lon)
            st._last_route_bearing = float(qdr)
            st._last_route_snap = True
            st._last_route_degenerate = False
            drift = np.deg2rad(_bound_angle(own_hdg - float(qdr)))
            d = self._D_at(st, p)
            if not np.isfinite(d):
                d = float(np.linalg.norm(p - st._field["goal"]))
            return (np.cos(drift), np.sin(drift),
                    float(np.clip(d / ROUTE_DIST_NORM, 0.0, 2.0)))
        st._last_route_snap = False
        g, ok = route_bearing(
            p[None, :], st._field,
            heading=(own_hdg if self.route_heading_tiebreak else None),
            never_empty=self.route_never_empty)
        if bool(ok[0]):
            # NM frame is (north, east), so atan2(east, north) is a compass bearing.
            bearing = float(np.degrees(np.arctan2(g[0, 1], g[0, 0])))
            st._last_route_degenerate = False
        else:
            qdr, _ = bs.tools.geo.kwikqdrdist(bs.traf.lat[idx], bs.traf.lon[idx],
                                              goal_lat, goal_lon)
            bearing = float(qdr)
            st._last_route_degenerate = True
        st._last_route_bearing = bearing
        drift = np.deg2rad(_bound_angle(own_hdg - bearing))
        d = self._D_at(st, p)
        if not np.isfinite(d):
            d = float(np.linalg.norm(p - st._field["goal"]))
        return np.cos(drift), np.sin(drift), float(np.clip(d / ROUTE_DIST_NORM, 0.0, 2.0))

    def _get_obs(self, ac_id):
        obs = super()._get_obs(ac_id)
        c, s, d = self._route_features(ac_id)
        st = self._agent_state.get(ac_id)
        if st is not None and st._field is not None:
            ep = self._ep(ac_id)
            ep["obs_steps"] += 1.0
            ep["route_snap"] += float(st._last_route_snap)
            ep["route_degenerate"] += float(st._last_route_degenerate)
        obs["route_cos"] = np.array([c], dtype=np.float64)
        obs["route_sin"] = np.array([s], dtype=np.float64)
        obs["route_distance"] = np.array([d], dtype=np.float64)
        return obs

    # -------------------------------------------------------- episode summary
    def _episode_summary(self):
        """The arc-mask summary plus the guidance field's per-agent exposure.

        ``geo_offdomain_frac`` is the number that matters most here: it is the share of
        an agent's decisions taken from a cell the field does not cover (inside a hull,
        outside the sector, or inside the sub-floor band). On the single-agent track a
        population mean of 0.033 against per-episode values of 0.17-0.55 is what
        identified the v5 failure mode, so it is worth having per episode from step one
        of training rather than reconstructed afterwards.
        """
        out = super()._episode_summary()
        for ac_id, d in out.items():
            c = self._ep_counts.get(ac_id, {})
            nr = max(1.0, float(c.get("route_steps", 0.0)))
            no = max(1.0, float(c.get("obs_steps", 0.0)))
            d["final_geo_offdomain_frac"] = c.get("route_offdomain", 0.0) / nr
            d["final_geo_unreachable_frac"] = c.get("route_unreachable", 0.0) / nr
            d["final_route_snap_frac"] = c.get("route_snap", 0.0) / no
            d["final_route_degenerate_frac"] = c.get("route_degenerate", 0.0) / no
            st = self._agent_state.get(ac_id)
            d["final_geo_disconnected"] = int(bool(st._geo_disconnected)) if st else 0
            d["final_unsolvable"] = int(bool(self._unsolvable.get(ac_id, False)))
            d["final_goal_hull_depth_nm"] = float(self._goal_hull_depth.get(ac_id, 0.0))
            # Conclusion 6's target behaviour on the unsolvable class: a *clean* failure is
            # a timeout that cost nothing -- no separation loss, no restricted-area entry,
            # no sector exit. Reported per aircraft; only meaningful for failures.
            m = self.metrics.get(ac_id, {})
            failed = not m.get("waypoint_reached", 0)
            cost = (m.get("intrusion_time", 0.0) + m.get("time_in_restricted_area", 0.0)
                    + m.get("time_outside_sector", 0.0))
            d["final_clean_failure"] = int(bool(failed and cost == 0.0))
        return out

    # -------------------------------------------------------------------- info
    def arc_info(self, ac_id):
        info = super().arc_info(ac_id)
        st = self._agent_state.get(ac_id)
        if st is None:
            return info
        info.update({
            "geo_unreachable": bool(st._last_geo_unreachable),
            "geo_offdomain": bool(st._last_geo_offdomain),
            "geo_route_snap": bool(st._last_route_snap),
            "geo_route_degenerate": bool(st._last_route_degenerate),
            "geo_disconnected": bool(st._geo_disconnected),
        })
        return info
