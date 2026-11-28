"""
GEODESIC_V4_GRADED.md §2 + §3: graded-cost grid potential, with the route made observable.

Two changes from `arcmask_pohull`, and they are two halves of one idea.

**The potential (§2).** Progress is shaped by ``Phi(p) = -D(p)`` where ``D`` is a graded-cost
grid Dijkstra from the goal over the mask-flyable region: every cell the aircraft may legally
occupy is on the grid, and a narrow gap is not forbidden but *expensive* -- up to 2x its
length at zero clearance. That is what retires the whole v2 fallback taxonomy: sealed
regions, fallback A, fallback B, the projection and the deep branch stop existing as
categories rather than being patched one at a time. See `core/graded_grid.py`.

**The observation (§3).** v2's measured mode-1 failure was not that the potential valued
escapes wrongly -- it valued them correctly -- but that its descent direction was
*unobservable*: `cos/sin_drift` points at the goal through the wall while the reward pays
for moving somewhere else entirely. Three keys close that hole:

* ``route_cos``/``route_sin`` -- the direction of the route out of here, expressed in the
  same convention as ``cos/sin_drift`` (drift = own heading minus target bearing), so in
  open space the two pairs very nearly coincide and the mapping between them is learnable
  everywhere rather than only in the few percent of states where they diverge. The bearing
  is the direction that most reduces remaining route cost over the next stretch, not the
  local slope of ``D``: see `core.graded_grid.route_bearing` for the measurements that
  forced that choice.
* ``route_distance`` -- ``D`` normalised by the 243 NM budget (3000 s x 150 m/s), clipped to
  [0, 2], so the policy can tell a route that fits in the time budget from one that does not.

The observation space therefore changes, which is why this is a new tag
(`arcmask_pohull_geo4`) and not a flag. Mask, scored metrics and termination are untouched;
no RNG enters the geometry path.
"""
import numpy as np
import bluesky as bs
from gymnasium import spaces

from core.graded_grid import (build_graded_field, route_distance, route_bearing,
                              line_is_open, ROUTE_DIST_NORM)
from core.actions import _bound_angle
from bluesky_gym.envs.common import functions as fn
from bluesky_gym.envs.competition_env_arcmask import CompetitionEnvArcMask


class CompetitionEnvArcMaskGeo4(CompetitionEnvArcMask):
    """Arc-mask env, graded-cost grid potential + route observability (v4).

    The two class attributes below are the v5 switches (`GEODESIC_V5_FLOOR.md`), pinned off
    here. They exist on this class rather than only on its v5 subclass so that the field
    build and the bearing query have a single implementation, and they are *explicit*
    rather than defaulted so that the arm of record stays reproducible after
    `core.graded_grid` grew the floor: with `route_c_floor = 0.0` the domain is the v4 one
    cell for cell, and with the tie-break off `route_bearing` is the v4 first-minimal
    argmin.
    """

    #: v5 §2 flyability floor, NM. 0.0 = v4 (a cell is flyable at any clearance).
    route_c_floor = 0.0
    #: v5 §3 heading tie-break in `route_bearing`. False = v4 (raw argmin).
    route_heading_tiebreak = False
    #: v6 §2 never-empty bearing estimator (furthest-clear-point scoring + off-domain
    #: projection). False = v5/v4 (all-probes-clear admission gate).
    route_never_empty = False

    def __init__(self, *args, **kwargs):
        self._field = None
        super().__init__(*args, **kwargs)
        self.observation_space = spaces.Dict({
            **self.observation_space.spaces,
            "route_cos": spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float64),
            "route_sin": spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float64),
            "route_distance": spaces.Box(0.0, 2.0, shape=(1,), dtype=np.float64),
        })
        self._reset_route_state()
        self._route_steps = 0
        self._route_unreachable_steps = 0
        self._route_offdomain_steps = 0
        # v6 §3.2: episode-level, set once at reset. See `_set_geo_disconnected`.
        self._geo_disconnected = False

    def _reset_route_state(self):
        self._last_route_bearing = None
        self._last_route_degenerate = False
        # True when the snap case governed: the direct line was mask-clear, so the route
        # keys equal the drift keys exactly.
        self._last_route_snap = False
        # A step whose cell is disconnected from the goal at grid pitch (a sub-0.75 NM
        # pinch). §2.3 expects ~0 of these and asks for them to be counted, not handled.
        #
        # **Structurally dead, and recorded as such** (v6 §3.2). It fires only when
        # `route_distance` returns a non-finite value, and `route_distance` never does:
        # `_bilinear` hands any patch with no usable corner to `_nearest_flyable`, which
        # returns the nearest *reachable* cell's D plus the euclidean distance to it. So
        # inside a component disconnected from the goal the potential silently becomes
        # "straight line to the nearest place that has a route" and this counter reads
        # zero -- 0.000 on all 1000 dev episodes of the v5 evaluation. The condition it was
        # meant to detect is now reported by the episode-level `geo_disconnected` flag
        # below; this attribute is retained only so the eval CSV's column set is stable
        # across arms.
        self._last_geo_unreachable = False
        # A step whose own cell is not in the flyable domain at all. Under v4 that means
        # inside a mask hull or outside the sector; under v5 it also means inside the
        # sub-C_FLOOR band, which is legal airspace the field no longer covers. Distinct
        # from `_last_geo_unreachable`, which fires only on infinite D: a band cell has no
        # D of its own and is served by the interpolator's nearest-flyable fallback, so
        # without this counter the floor's exposure would be invisible.
        self._last_geo_offdomain = False

    # ------------------------------------------------------------------- reset
    def reset(self, *args, **kwargs):
        # Two-phase for the same reason every geodesic variant is: the parent chain
        # computes the first `_prev_goal_dist_nm` before `CompetitionEnvShield` has reset
        # the SafetyFilter this field is built from, so that first value is euclidean and
        # the baseline is recomputed here against the real potential.
        self._field = None
        obs, info = super().reset(*args, **kwargs)
        self._reset_route_state()

        rng_state_before = self.np_random.bit_generator.state
        goal_nm = fn.latlong_to_nm(self._shield._center,
                                   np.array([self.goal_lat, self.goal_lon]))
        self._field = build_graded_field(self._shield, goal_nm,
                                         per_obstacle=self.per_obstacle_hulls,
                                         c_floor=self.route_c_floor)
        assert self.np_random.bit_generator.state == rng_state_before, (
            "graded-field construction drew from env.np_random -- this would "
            "desynchronise the seeded scenario stream (CLAUDE.md RNG hygiene)")

        self._prev_goal_dist_nm = self._goal_dist_nm(self.agent)
        self._reset_route_state()
        self._set_geo_disconnected()
        return self._get_obs(self.agent), info

    def _set_geo_disconnected(self):
        """v6 §3.2: does the start's flyable component contain the goal?

        `D` is a Dijkstra from the goal cell over the flyable domain, so "the start cell has
        a finite D" *is* the component test -- no extra machinery, and it is the same
        predicate the v6 bearing estimator and `_bilinear` use. Emitted as an episode-level
        eval column because it is a property of the scenario, not of a step, and because
        `geo_unreachable_frac` cannot report it (see `_reset_route_state`).
        """
        if self._field is None:
            self._geo_disconnected = False
            return
        f = self._field
        p = self._own_nm_now(self.agent)
        ci = int(np.clip(round((p[0] - f["origin"][0]) / f["pitch"]), 0, f["shape"][0] - 1))
        cj = int(np.clip(round((p[1] - f["origin"][1]) / f["pitch"]), 0, f["shape"][1] - 1))
        self._geo_disconnected = not bool(f["flyable"][ci, cj]
                                          and np.isfinite(f["D"][ci, cj]))

    # ------------------------------------------------------------------ reward
    def _own_nm_now(self, ac_id):
        idx = bs.traf.id2idx(ac_id)
        return fn.latlong_to_nm(self._shield._center,
                                np.array([bs.traf.lat[idx], bs.traf.lon[idx]]))

    def _D_at(self, p):
        """``D`` at ``p``, memoised on the exact position.

        The reward hook and the observation both query the same point in the same step, and
        the lookup is not free (bilinear over the grid). One entry is enough: the position
        changes every step, so a stale hit is impossible."""
        key = (float(p[0]), float(p[1]))
        if getattr(self, "_D_cache_key", None) == key:
            return self._D_cache_val
        val = float(route_distance(p[None, :], self._field)[0])
        self._D_cache_key, self._D_cache_val = key, val
        return val

    def _goal_dist_nm(self, ac_id):
        """``D`` at the aircraft, in NM -- the only reward hook, as in every variant."""
        if self._field is None:
            return super()._goal_dist_nm(ac_id)
        p = self._own_nm_now(ac_id)
        d = self._D_at(p)
        self._route_steps += 1
        f = self._field
        ci = int(np.clip(round((p[0] - f["origin"][0]) / f["pitch"]), 0, f["shape"][0] - 1))
        cj = int(np.clip(round((p[1] - f["origin"][1]) / f["pitch"]), 0, f["shape"][1] - 1))
        self._last_geo_offdomain = not bool(f["flyable"][ci, cj])
        self._route_offdomain_steps += int(self._last_geo_offdomain)
        if not np.isfinite(d):
            # §2.3: disconnected at grid pitch. Euclidean for that step, counted.
            self._last_geo_unreachable = True
            self._route_unreachable_steps += 1
            return float(np.linalg.norm(p - self._field["goal"]))
        self._last_geo_unreachable = False
        return d

    # ------------------------------------------------------------------- obs
    def _route_features(self, ac_id):
        if self._field is None:
            # The parent chain calls _get_obs once before the field (and even the shield's
            # frame origin) exists; placeholders there, and reset() recomputes the real
            # observation afterwards, exactly as CompetitionEnvArcMask does for the mask.
            return 0.0, 0.0, 0.0
        idx = bs.traf.id2idx(ac_id)
        own_hdg = bs.traf.hdg[idx]
        p = self._own_nm_now(ac_id)
        if line_is_open(p, self._field):
            # §3's snap case: the direct line clears 1.2 NM throughout, so its multiplier
            # is 1 and it is provably D-optimal -- the route bearing IS the goal bearing.
            # Taken from `kwikqdrdist`, the same source `WaypointObservation` uses, so the
            # route keys are bit-equal to the drift keys here rather than merely close.
            qdr, _ = bs.tools.geo.kwikqdrdist(bs.traf.lat[idx], bs.traf.lon[idx],
                                              self.goal_lat, self.goal_lon)
            self._last_route_bearing = float(qdr)
            self._last_route_snap = True
            self._last_route_degenerate = False
            drift = np.deg2rad(_bound_angle(own_hdg - float(qdr)))
            d = self._D_at(p)
            if not np.isfinite(d):
                d = float(np.linalg.norm(p - self._field["goal"]))
            return (np.cos(drift), np.sin(drift),
                    float(np.clip(d / ROUTE_DIST_NORM, 0.0, 2.0)))
        self._last_route_snap = False
        g, ok = route_bearing(
            p[None, :], self._field,
            heading=(own_hdg if self.route_heading_tiebreak else None),
            never_empty=self.route_never_empty)
        if bool(ok[0]):
            # NM frame is (north, east), so atan2(east, north) is a compass bearing --
            # the same convention `_bearing_deg` and the drift features use.
            bearing = float(np.degrees(np.arctan2(g[0, 1], g[0, 0])))
            self._last_route_degenerate = False
        else:
            # §3's degenerate rule: fall back to the goal bearing, which is what the drift
            # features already show, so the two pairs coincide exactly here.
            qdr, _ = bs.tools.geo.kwikqdrdist(bs.traf.lat[idx], bs.traf.lon[idx],
                                              self.goal_lat, self.goal_lon)
            bearing = float(qdr)
            self._last_route_degenerate = True
        self._last_route_bearing = bearing
        drift = np.deg2rad(_bound_angle(own_hdg - bearing))
        d = self._D_at(p)
        if not np.isfinite(d):
            d = float(np.linalg.norm(p - self._field["goal"]))
        return np.cos(drift), np.sin(drift), float(np.clip(d / ROUTE_DIST_NORM, 0.0, 2.0))

    def _get_obs(self, ac_id):
        obs = super()._get_obs(ac_id)
        c, s, d = self._route_features(ac_id)
        obs["route_cos"] = np.array([c], dtype=np.float64)
        obs["route_sin"] = np.array([s], dtype=np.float64)
        obs["route_distance"] = np.array([d], dtype=np.float64)
        return obs
