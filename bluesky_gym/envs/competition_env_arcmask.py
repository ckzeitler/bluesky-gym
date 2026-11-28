"""
WS-A (``docs/competition/PLAN.md`` §3, built to ``WSA_SPEC.md``): the arc-mask env.

Replaces the safety shield's *override* of the commanded heading with continuous
**action masking**. Static geometry defines a set of clear heading intervals; when
the policy's raw command falls in a blocked region the heading action is remapped
affinely onto the nearest clear interval instead of being overwritten. Executed
therefore **always equals** proposed, which structurally removes the three
mechanisms behind every failure in ``PLAN.md`` §6's closed ledger: the
flat-gradient region where different proposals produce the same flown heading,
the proposed/executed mismatch in the replay buffer, and policy-vs-shield
fighting. ``filter_heading`` is never called -- the override, escape, hold and
wall-follow branches are all dead code here.

Two properties worth stating because the design rests on them:

* **The correction penalty is escapable.** For any latched interval the remap has
  a fixed point ``a* = (lo + hi) / (90 - (hi - lo))`` with ``|a*| <= 1``, so a
  policy can always drive ``shield_correction_penalty`` to zero from inside the
  reachable action range. ``scripts/test_arcmask.py`` asserts this; a sign or
  scaling slip would silently turn the penalty into an unavoidable tax.
* **One geometry evaluation per env step, in ``_get_obs``** (WSA_SPEC §5's timing
  ruling). No simulated time passes between ``_get_obs`` and the next
  ``_get_action``, so the cached intervals are exactly the mapping the next
  action faces -- current-state constrainedness, not a prediction. The latch
  successor and ``vanish_count`` therefore update at observation time, and
  ``_get_action`` is pure arithmetic against the cache.

The signed and unsigned correction deltas are stored **separately and
independently**. The unsigned magnitude feeds the reward (a signed value there
would reward one turn direction and punish the other); the signed value feeds
``mask_prev_delta`` in the observation. Neither is reconstructed from the other
-- that swap is the trap recorded in ``WSB_RELABEL.md``.
"""
import numpy as np
import bluesky as bs
from gymnasium import spaces

from core.actions import _bound_angle, _finite_or_warn, fmt_hdg
from core.observations import IntruderObservation
from core.safety_filter import (
    build_mask_geometry, clear_mask, intervals_from_mask, containing_hull_index,
    inside_hull_query, fallback_heading_search, escape_interval, first_hazard_distance,
    remap_action, is_outside_sector, sector_return_interval,
    traffic_blocked_mask, traffic_fan_separation, graded_yield_intervals,
    TRAFFIC_FAN_NORM_NM, NM2M,
)
from core.rendering import draw_dashed_polygon, HULL_AMBER
from core.tools import kwikqdrdist
from bluesky_gym.envs.common import functions as fn
from bluesky_gym.envs.competition_env_shield import CompetitionEnvShield, _safe_action_value

# WSA_SPEC §2/§5. Pinned; not tunable.
ARC_STEP_DEG = 1.0        # probe spacing inside the reachable window -> 91 probes at +-45
FAN_BINS = 16             # clearance fan, centred every 22.5 deg from the nose
FAN_HORIZON_S = 60.0      # deliberately longer than the mask's tau_s = 30
ARC_POS_NORM = 1e5        # NORMALIZATION_AUDIT.md; baked in per PLAN.md §3

#: Sentinel for `_exec_traffic_clear`'s `blocked` argument. A plain `None` default
#: cannot serve: the control cone is only computed on a wedge tag, so `None` is a
#: *legitimate* value for the caller to pass ("this arm has no control cone"), and
#: treating it as "use the arm's own cone" silently scores the control counter off the
#: wedge's array. That is exactly what the first version of this did, and the control
#: tag's `traffic_mask_miss_ctrl` came back non-zero when it is defined to be unused.
_ARM_CONE = object()


def _arc_intersection(arc_a, arc_b):
    """Signed intersection of two absolute-heading arcs, each at most 90 deg wide.

    Returns ``(non_empty, length)``. ``length`` is 0 for a touching or degenerate
    overlap, which still counts as non-empty -- the fallback's degenerate
    intervals have zero width and would otherwise never track.
    """
    a1, a2 = arc_a
    b1 = a1 + _bound_angle(arc_b[0] - a1)
    b2 = b1 + (arc_b[1] - arc_b[0])
    lo, hi = max(a1, b1), min(a2, b2)
    return (hi >= lo), (hi - lo)


class CompetitionEnvArcMask(CompetitionEnvShield):
    """Base observation + shaped reward + continuous arc-mask on heading."""

    def __init__(self, *args, traffic_mask=False, per_obstacle_hulls=False,
                 graded_yield=False, traffic_wedge_deg=None, **kwargs):
        super().__init__(*args, **kwargs)
        # WSA_SPEC §2c. Default off, so the `arcmask_shaped` tag is byte-identical
        # to what seed 0 was trained on; `arcmask_traffic` sets it. Stage 1 adds no
        # observation key, so a model trained on `arcmask_shaped` runs here directly.
        self.traffic_mask = bool(traffic_mask)
        # THREEARM_HULL_YIELD.md's two switches. Both default off, so
        # `arcmask_traffic` -- the fourth cell of the factorial, evaluated from a
        # CSV rather than re-run -- stays bit-identical to what `wsa_traffic_s2`
        # was trained and scored under.
        #   per_obstacle_hulls: GEOM_POHULL.md, Arm A. Hazard set becomes the convex
        #     hull of each buffered obstacle instead of each overlap cluster's union.
        #   graded_yield: Arm B. The all-or-nothing traffic release becomes a tier
        #     ladder over d_block_nm, first-nonempty governs, full release terminal.
        # Neither changes the observation space: A changes what the same keys see,
        # B changes only which interval set a yielding step produces.
        self.per_obstacle_hulls = bool(per_obstacle_hulls)
        self.graded_yield = bool(graded_yield)
        # DIAG_SLATE_ORDER.md Part 3 -- the manoeuvre wedge, back-ported from the
        # multi-agent side (`MA_MASK_RECIP_ORDER.md` §1 arm B) with no other change.
        # The CPA test is evaluated at five intruder headings instead of one; the
        # predicate, the in-LOS exclusion, the yield rule and the fan are untouched,
        # and the offset list contains zero, so the blocked set is a superset of the
        # constant-velocity one. Default None keeps every existing tag -- and the
        # observation semantics its models were trained under -- byte-identical.
        self.traffic_wedge_deg = (None if traffic_wedge_deg is None
                                  else tuple(float(x) for x in traffic_wedge_deg))
        # The one baked-in observation rescale (PLAN.md §3): pos_norm=1e6 renders a
        # 5 NM conflict statistically indistinguishable from background traffic.
        # A pure rescale, no information loss -- but it makes the arc-mask-vs-control
        # comparison two-variable, which the write-up must state.
        self.intruder_obs = IntruderObservation(
            n=self.intruder_obs.n, sort_by="distance", frame="body",
            pos_norm=ARC_POS_NORM)
        self.observation_space = spaces.Dict({
            **self.observation_space.spaces,
            **self.intruder_obs.space(),
            "arc_lo": spaces.Box(-2.0, 2.0, shape=(1,), dtype=np.float64),
            "arc_hi": spaces.Box(-2.0, 2.0, shape=(1,), dtype=np.float64),
            "arc_latched": spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float64),
            "clearance_fan": spaces.Box(0.0, 1.0, shape=(FAN_BINS,), dtype=np.float64),
            "inside_hull": spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float64),
            # WSA_SPEC §2b.6, mirroring inside_hull. Needed because the fan's valence
            # inverts outside the sector: a short bin is the way back, not a threat.
            "outside_sector": spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float64),
            "mask_prev_flag": spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float64),
            "mask_prev_delta": spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float64),
            "prev_action_exec": spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float64),
            # WSA_SPEC §2c.6, stage 2. Present only on the traffic tag: it is the
            # gradation channel for the traffic mask and means nothing without it,
            # so `arcmask_shaped` keeps its exact stage-1 observation space and its
            # scored results stay valid records. The two tags' spaces diverge here,
            # which is intended -- the tags already differ in action semantics.
            **({"traffic_fan": spaces.Box(0.0, 1.0, shape=(FAN_BINS,),
                                          dtype=np.float64)}
               if self.traffic_mask else {}),
        })
        self._arc_geom = None
        self._reset_arc_counters()
        self._reset_arc_state()

    # ------------------------------------------------------------------ state
    def _reset_arc_state(self):
        # Cache written by _get_obs, consumed by the next _get_action.
        self._arc_intervals = []
        self._arc_latched = False
        self._arc_interval = None
        self._arc_hdg_at_obs = 0.0
        self._arc_reason = None            # None | "fallback" | "no_clear"
        # Record of the step just executed, read by the next _get_obs.
        self._last_mask_latched = False
        self._last_mask_delta_signed = 0.0
        self._last_exec_hdg = None
        self._last_latched_abs = None      # latched interval in absolute headings
        # Per-step event flags. Cumulative counters reset at every episode boundary,
        # so differencing them in a training callback would go negative; these are
        # what the windowed logging actually reads.
        self._last_arc_vanish = False
        self._last_arc_flip = False
        # The interval-set reason the *executed* action consumed. `_arc_reason` has
        # already moved on to the next observation's value by the time anything
        # outside the env reads it after `step()`, so latch it here instead.
        self._last_arc_reason = None
        # WSA_SPEC §2c. Cache half: the traffic-blocked probe array the next
        # _get_action consults, and whether that step's intervals were the
        # traffic-yielded static-only set (rule 4).
        self._arc_traffic_blocked = None
        # The control constant-velocity cone, computed alongside **only on a wedge
        # tag** (`MA_MASK_RECIP_ORDER.md` Deviation 2's arm-invariant reading of the
        # miss counter). Left at None on every other tag so the control code path is
        # bit-identical to the one the existing CSVs were produced under, and so the
        # extra CPA call is not paid where its answer is known to be the same array.
        self._arc_traffic_blocked_ctrl = None
        self._arc_traffic_frac = 0.0
        self._arc_traffic_yield = False
        # THREEARM Arm B. `_arc_traffic_tier` is the chosen `d_block_nm` in NM, or
        # None when the ladder ran out and full release governs; `_arc_traffic_release`
        # is True exactly on full-release steps. On the all-or-nothing arms every
        # yield is a full release, so tier is always None there and release_frac
        # coincides with yield_frac -- which is what makes the two arms comparable
        # on the same two columns.
        self._arc_traffic_tier = None
        self._arc_traffic_release = False
        # Executed-step half, read by ArcMaskInfo after step() returns.
        self._last_traffic_frac = 0.0
        self._last_traffic_yield = False
        self._last_traffic_miss = False
        self._last_traffic_tier = None
        self._last_traffic_release = False
        # GEOM_POHULL.md's `multi_hull_inside_frac` companion: the containing set at
        # observation time, so the executed step can be attributed to it.
        self._arc_inside_count = 0
        self._last_inside_count = 0
        # Whether the heading just executed was traffic-mask-clear, and the
        # intrusion_events count at the moment it was issued. `None` means "no
        # executed step to attribute an LOS onset to" -- the state both reset-time
        # _get_obs calls must see, so the miss counter cannot fire on a reset.
        self._traffic_exec_clear = False
        self._traffic_exec_clear_ctrl = False
        self._traffic_ev_baseline = None

    def _reset_arc_counters(self):
        """Lifetime counters. Deliberately **not** cleared by ``reset()``: these are
        diagnostics over a whole run, and an episode-scoped counter read from
        outside would look like it had gone backwards at every episode boundary."""
        self._arc_steps = 0
        self._arc_latched_steps = 0
        self._arc_delta_sum_latched = 0.0
        self._arc_vanish_count = 0
        self._arc_relatch_flips = 0
        self._arc_fallback_steps = 0
        self._arc_no_clear_steps = 0
        self._arc_escape_steps = 0
        self._arc_sector_return_steps = 0
        # §2b.4: structurally unreachable. Counted rather than assumed away, and the
        # diagnostic asserts it stays zero.
        self._arc_sector_impossible_steps = 0
        # Instrumentation hook for diag_arcmask.py's one-evaluation-per-step check.
        self._arc_mask_calls = 0
        self._arc_fan_calls = 0
        self._arc_traffic_calls = 0
        self._arc_traffic_fan_calls = 0
        # §2c.8. Cumulative by specification: a miss is a rare prediction failure,
        # and a windowed fraction of a rare event is mostly zeros.
        self._traffic_mask_miss = 0
        # The same onsets re-scored against the control cone. Stays at zero unless a
        # wedge tag is in force, where it is the counter comparable with the 43.9 %
        # single-agent reference; the harness writes it blank rather than 0 off a
        # wedge tag so "not computed" is never read as "no misses".
        self._traffic_mask_miss_ctrl = 0
        self._arc_traffic_yield_steps = 0
        # THREEARM Arm B counters. `_arc_tier_sum`/`_arc_tier_count` average over
        # **numeric-tier decisions only**: a full-release step has no `D_t`, and
        # folding a sentinel into the mean would corrupt it. `_arc_release_steps`
        # already carries the release information separately.
        self._arc_tier_sum = 0.0
        self._arc_tier_count = 0
        self._arc_release_steps = 0
        # GEOM_POHULL.md: steps whose own position was inside >= 2 hulls at once,
        # and inside >= 1, both over all decision steps. Structurally zero on cluster
        # geometry only if cluster hulls never overlap -- they can, so this is
        # measured on every arm rather than assumed.
        self._arc_inside_steps = 0
        self._arc_multi_hull_steps = 0

    def reset(self, *args, **kwargs):
        # Two-phase. The parent's reset calls _get_obs internally, before the new
        # scenario's geometry exists; _arc_geom is None there, so that call returns
        # placeholder arc keys and issues no geometry query. The observation is then
        # recomputed once below, which is the single real evaluation and is what
        # populates the cache the first _get_action consumes (WSA_SPEC §5).
        self._arc_geom = None
        obs, info = super().reset(*args, **kwargs)
        self._reset_arc_state()
        self._arc_geom = build_mask_geometry(
            self._shield, per_obstacle=self.per_obstacle_hulls)
        return self._get_obs(self.agent), info

    # -------------------------------------------------------------- geometry
    def _own_nm(self, ac_idx):
        return fn.latlong_to_nm(
            self._shield._center,
            np.array([bs.traf.lat[ac_idx], bs.traf.lon[ac_idx]]))

    def _goal_bearing(self, ac_idx):
        qdr, _ = kwikqdrdist(bs.traf.lat[ac_idx], bs.traf.lon[ac_idx],
                             self.goal_lat, self.goal_lon)
        return float(qdr)

    # -------------------------------------------------------------- rendering
    def _draw_world(self, canvas):
        """Draw the hull set **the mask actually uses**, not the parent's clusters.

        The parent overlays each overlap cluster's convex hull in dashed amber. Under
        ``per_obstacle_hulls`` that is the wrong outline: the hazard set is the convex
        hull of each buffered obstacle individually, and the cluster hull it replaces
        is exactly the object whose voids this arm exists to reopen. Rendering the
        superseded geometry would show a viewer the aircraft flying straight through
        a dashed boundary it is no longer constrained by.

        Render-only -- nothing here runs unless ``render_mode`` is set, and no branch
        touches dynamics, the observation or the metrics.
        """
        if not self.per_obstacle_hulls:
            return super()._draw_world(canvas)
        # Skip CompetitionEnvShield's cluster overlay by starting the MRO lookup
        # after it, then draw our own hull set on top of the base world.
        super(CompetitionEnvShield, self)._draw_world(canvas)
        center = np.array(self.scenario.center)
        for poly in self._shield._polys:
            hull = poly.convex_hull
            pts_ll = [fn.nm_to_latlong(center, np.array(pt))
                      for pt in hull.exterior.coords[:-1]]
            draw_dashed_polygon(canvas,
                                [self.projection.project(lat, lon) for lat, lon in pts_ll],
                                color=HULL_AMBER, width=2)

    # ------------------------------------------------------------------ traffic
    def _intruder_state(self, ac_idx):
        """Current intruder kinematics for the §2c mask: ``(rel_pos_nm, hdg, tas)``.

        Iterates ``self.intruder_ids`` with the same ``id2idx < 0`` guard
        ``_update_metrics`` uses, not ``range(bs.traf.ntraf)``: the scoring layer
        charges intrusions against exactly those ids, so masking against anything
        else would be a different predicate from the one being optimised.

        Relative position comes from ``core.tools.kwikqdrdist`` -- the deterministic
        copy the metric itself calls -- decomposed north/east, so the mask's 5.5 NM
        and the metric's 5 NM are measured with the same ruler. **Only current
        position, heading and speed are read; ``scenario.intruder_routes`` is not
        touched here or anywhere on this path** (WSA_SPEC §2c.1, Tier 0 assertion).
        """
        lat, lon = bs.traf.lat[ac_idx], bs.traf.lon[ac_idx]
        rel, hdgs, spds = [], [], []
        for int_id in self.intruder_ids:
            j = bs.traf.id2idx(int_id)
            if j < 0:
                continue                     # already deleted from the sim
            brg, d_nm = kwikqdrdist(lat, lon, bs.traf.lat[j], bs.traf.lon[j])
            rad = np.deg2rad(brg)
            rel.append((d_nm * np.cos(rad), d_nm * np.sin(rad)))
            hdgs.append(float(bs.traf.hdg[j]))
            spds.append(float(bs.traf.tas[j]))
        return (np.asarray(rel, dtype=np.float64).reshape(-1, 2),
                np.asarray(hdgs, dtype=np.float64),
                np.asarray(spds, dtype=np.float64))

    def _score_traffic_miss(self, ac_id):
        """§2c.8's ``traffic_mask_miss``: an LOS onset behind a mask-clear heading.

        The only honest measure of how often constant-velocity prediction fails in
        the direction that costs score. Evaluated here rather than in ``step()``
        because this runs immediately after the simulation loop and the baseline was
        taken immediately before it -- no ``step`` override, and none of the three
        sanctioned hooks moved. ``_traffic_ev_baseline is None`` means there was no
        executed step to attribute an onset to, which is what both reset-time
        ``_get_obs`` calls see.
        """
        if self._traffic_ev_baseline is None:
            self._last_traffic_miss = False
            return
        onset = self.metrics[ac_id]["intrusion_events"] > self._traffic_ev_baseline
        self._last_traffic_miss = bool(onset and self._traffic_exec_clear)
        if self._last_traffic_miss:
            self._traffic_mask_miss += 1
        # `traffic_mask_miss` answers "did the mask in force declare that heading
        # clear", which shifts meaning when the blocked set changes: the wedge blocks
        # headings the constant-velocity cone cleared, so an onset behind one of them
        # stops counting. This second counter holds the reference definition fixed.
        # Off a wedge tag `_traffic_exec_clear_ctrl` is never set, so it stays at zero.
        if bool(onset and self._traffic_exec_clear_ctrl):
            self._traffic_mask_miss_ctrl += 1
        self._traffic_ev_baseline = None

    # ------------------------------------------------------------ observation
    def _get_obs(self, ac_id):
        base = super()._get_obs(ac_id)
        ac_idx = bs.traf.id2idx(ac_id)
        hdg = float(bs.traf.hdg[ac_idx])
        goal_brg = self._goal_bearing(ac_idx)

        if self._arc_geom is None:
            return {**base, **self._arc_placeholder_keys(hdg, goal_brg)}

        self._score_traffic_miss(ac_id)

        speed = float(bs.traf.tas[ac_idx])
        own_nm = self._own_nm(ac_idx)
        # Cluster geometry keeps its cheap first-match query verbatim; per-obstacle
        # geometry returns the whole containing set, because overlapping hulls make
        # "the containing hull" a set rather than a scalar (GEOM_POHULL.md).
        inside = inside_hull_query(own_nm, self._arc_geom)
        self._arc_inside_count = (0 if inside is None
                                  else (1 if isinstance(inside, int) else len(inside)))
        outside_sec = is_outside_sector(own_nm, self._arc_geom)

        self._arc_mask_calls += 1
        mask = clear_mask(own_nm, hdg, speed, self.d_heading, ARC_STEP_DEG,
                          self._arc_geom, inside)

        # One read of bs.traf per step, shared by the mask, the tier ladder and the
        # fan. `traffic_blocked_mask` rebinds local names and never mutates the
        # caller's arrays, so this is behaviour-preserving against the two separate
        # reads it replaces (TRAFFIC_STAGE2 addendum item 3; the bit-identity
        # assertion in scripts/test_arcmask.py covers it).
        traffic_state = self._intruder_state(ac_idx) if self.traffic_mask else None

        traffic_blocked = None
        if self.traffic_mask:
            self._arc_traffic_calls += 1
            traffic_blocked = traffic_blocked_mask(
                hdg, speed, *traffic_state,
                window_deg=self.d_heading, step_deg=ARC_STEP_DEG,
                wedge_offsets_deg=self.traffic_wedge_deg)
            if self.traffic_wedge_deg is not None:
                # Second, independent call: the control cone on the same traffic
                # picture, for the arm-invariant miss counter. Gated on the wedge so
                # no existing tag pays for it or changes shape because of it. It does
                # NOT bump `_arc_traffic_calls`: that counter backs diag_arcmask.py's
                # one-geometry-evaluation-per-step invariant, which is about the mask
                # the aircraft flies, and the multi-agent port leaves it alone for the
                # same reason.
                self._arc_traffic_blocked_ctrl = traffic_blocked_mask(
                    hdg, speed, *traffic_state,
                    window_deg=self.d_heading, step_deg=ARC_STEP_DEG)
        self._arc_traffic_blocked = traffic_blocked
        self._arc_traffic_frac = (float(traffic_blocked.mean())
                                  if traffic_blocked is not None else 0.0)

        combined = mask if traffic_blocked is None else (mask & ~traffic_blocked)
        intervals = intervals_from_mask(combined, ARC_STEP_DEG)
        reason = None
        yielded = False
        tier = None
        released = False
        if not intervals and traffic_blocked is not None:
            # §2c.4, the load-bearing pin. Traffic is hard *when satisfiable*: if the
            # union empties the window but static alone does not, the traffic mask is
            # dropped for this step and the static intervals stand. Intrusion is a
            # per-second price, not a wall, and the mask must never turn it into one
            # -- so the recovery chain below is only ever reached by static geometry.
            # A yield is deliberately not a `reason`: the intervals are ordinary
            # static ones, not a degenerate recovery heading.
            static_intervals = intervals_from_mask(mask, ARC_STEP_DEG)
            if static_intervals:
                yielded = True
                if self.graded_yield:
                    # THREEARM Arm B: walk the tier ladder instead of releasing the
                    # traffic constraints wholesale. `yielded` is set above and NOT
                    # from the outcome, so `traffic_yield_frac` keeps its exact
                    # baseline trigger (5.5-joint unsatisfiable) and stays comparable
                    # across arms -- the tier reached is reported separately.
                    intervals, tier = graded_yield_intervals(
                        mask, hdg, speed, *traffic_state,
                        window_deg=self.d_heading, step_deg=ARC_STEP_DEG)
                    released = tier is None
                else:
                    intervals, released = static_intervals, True
        if not intervals:
            interval, reason = fallback_heading_search(
                own_nm, hdg, speed, self.d_heading, self._arc_geom, inside)
            if reason == "no_clear":
                # Nothing clear anywhere in 360 deg. Two recoveries, and §2b.7 fixes
                # their precedence: a buffered hull can straddle the sector edge, so
                # both conditions can hold at once and the hull is dealt with first.
                if self._arc_inside_count:
                    # Inside a hull: steer the shortest way out rather than collapsing
                    # to hold-heading, which keeps flying deeper (see escape_interval).
                    interval, reason = escape_interval(
                        own_nm, hdg, speed, self.d_heading, self._arc_geom, inside)
                elif outside_sec:
                    # Outside the sector: steer to the nearest boundary point, inward.
                    # The mirror of the hull escape, but the feasible set is a cone
                    # rather than the whole circle -- see sector_return_interval.
                    interval, reason = sector_return_interval(
                        own_nm, hdg, self.d_heading, self._arc_geom)
            intervals = [interval]

        latched, latched_iv = self._track_latch(intervals, hdg)

        self._arc_intervals = intervals
        self._arc_latched = latched
        self._arc_interval = latched_iv
        self._arc_hdg_at_obs = hdg
        self._arc_reason = reason
        self._arc_traffic_yield = yielded
        self._arc_traffic_tier = tier
        self._arc_traffic_release = released

        lo, hi = latched_iv if latched else (-self.d_heading, self.d_heading)
        drift = _bound_angle(hdg - goal_brg)

        self._arc_fan_calls += 1
        fan_d = max(speed, 1.0) * FAN_HORIZON_S / NM2M
        fan_hdgs = hdg + np.arange(FAN_BINS, dtype=np.float64) * (360.0 / FAN_BINS)
        fan = first_hazard_distance(own_nm, fan_hdgs, fan_d, self._arc_geom, inside,
                                    outside_sector=outside_sec) / fan_d

        traffic_fan = None
        if self.traffic_mask:
            # WSA_SPEC §2c.6. Same bins as the static fan, but a different quantity
            # entirely: predicted *separation*, not distance to a wall, and computed
            # over ALL intruders including the in-LOS ones §2c.3 drops from the mask.
            # (The arrays are re-read rather than reused from the mask call above.
            # An earlier comment here claimed that was necessary because the mask
            # filters them -- it is not: `traffic_blocked_mask` rebinds local names
            # and never mutates the caller's arrays, so this is one redundant
            # kwikqdrdist loop per step, left in place because the stage-2 model was
            # trained against it and the throughput gate passed with it.)
            self._arc_traffic_fan_calls += 1
            traffic_fan = np.clip(
                traffic_fan_separation(fan_hdgs, speed, *traffic_state)
                / TRAFFIC_FAN_NORM_NM, 0.0, 1.0)

        return {
            **base,
            "arc_lo": np.array([(drift + lo) / 180.0], dtype=np.float64),
            "arc_hi": np.array([(drift + hi) / 180.0], dtype=np.float64),
            "arc_latched": np.array([1.0 if latched else 0.0], dtype=np.float64),
            "clearance_fan": np.clip(fan, 0.0, 1.0).astype(np.float64),
            "inside_hull": np.array(
                [1.0 if self._arc_inside_count else 0.0], dtype=np.float64),
            "outside_sector": np.array([1.0 if outside_sec else 0.0], dtype=np.float64),
            "mask_prev_flag": np.array(
                [1.0 if self._last_mask_latched else 0.0], dtype=np.float64),
            "mask_prev_delta": np.array(
                [self._last_mask_delta_signed / 180.0], dtype=np.float64),
            "prev_action_exec": np.asarray(
                self._last_executed_action, dtype=np.float64).copy(),
            **({} if traffic_fan is None
               else {"traffic_fan": traffic_fan.astype(np.float64)}),
        }

    def _arc_placeholder_keys(self, hdg, goal_brg):
        """Arc keys for the parent reset's internal _get_obs, before geometry exists.

        That observation is discarded by our own ``reset`` -- these values exist
        only so the returned dict matches ``observation_space``, and computing them
        must not touch geometry (it would break the one-evaluation-per-step check).
        """
        drift = _bound_angle(hdg - goal_brg)
        return {
            "arc_lo": np.array([(drift - self.d_heading) / 180.0], dtype=np.float64),
            "arc_hi": np.array([(drift + self.d_heading) / 180.0], dtype=np.float64),
            "arc_latched": np.zeros(1, dtype=np.float64),
            "clearance_fan": np.ones(FAN_BINS, dtype=np.float64),
            "inside_hull": np.zeros(1, dtype=np.float64),
            "outside_sector": np.zeros(1, dtype=np.float64),
            "mask_prev_flag": np.zeros(1, dtype=np.float64),
            "mask_prev_delta": np.zeros(1, dtype=np.float64),
            "prev_action_exec": np.zeros(2, dtype=np.float64),
            **({"traffic_fan": np.ones(FAN_BINS, dtype=np.float64)}
               if self.traffic_mask else {}),
        }

    def _track_latch(self, intervals, hdg):
        """Carry the latch across a step: successor by maximal angular overlap.

        Runs at observation time, per WSA_SPEC §5's timing ruling, so the bounds
        the policy sees are the ones the next action is remapped into. On vanish
        (no current interval intersects the previous latched one) the interval
        nearest the previously *executed* heading is reselected and the event is
        counted rather than hidden.
        """
        self._last_arc_vanish = False
        if not self._last_mask_latched or self._last_latched_abs is None:
            return False, None

        best, best_len = None, -np.inf
        for lo, hi in intervals:
            non_empty, length = _arc_intersection(self._last_latched_abs, (hdg + lo, hdg + hi))
            if non_empty and length > best_len:
                best, best_len = (lo, hi), length
        if best is not None:
            return True, best

        self._arc_vanish_count += 1
        self._last_arc_vanish = True
        ref = _bound_angle((self._last_exec_hdg if self._last_exec_hdg is not None
                            else hdg) - hdg)
        return True, self._nearest_interval(ref, intervals)

    @staticmethod
    def _nearest_interval(rel_deg, intervals):
        """Interval nearest ``rel_deg`` by angular distance to its closest bound."""
        best, best_d = None, np.inf
        for lo, hi in intervals:
            d = 0.0 if lo <= rel_deg <= hi else min(abs(rel_deg - lo), abs(rel_deg - hi))
            if d < best_d - 1e-12:
                best, best_d = (lo, hi), d
        return best

    def _select_interval(self, rel_intended, intervals, goal_rel):
        """Latch selection: nearest to the intended heading, goal-biased tie-break.

        Tie-break 1 is the interval whose midpoint is closer to the goal bearing;
        tie-break 2 is the lower-bound interval, which the stable iteration order
        gives for free (``intervals`` is ascending in ``lo``).
        """
        best, best_key = None, None
        for lo, hi in intervals:
            d = 0.0 if lo <= rel_intended <= hi else min(abs(rel_intended - lo),
                                                         abs(rel_intended - hi))
            key = (round(d, 9), abs(_bound_angle(0.5 * (lo + hi) - goal_rel)))
            if best_key is None or key < best_key:
                best, best_key = (lo, hi), key
        return best

    # ----------------------------------------------------------------- action
    def _get_action(self, ac_id, action):
        """Pure arithmetic against the cache written by the preceding ``_get_obs``.

        Issues no geometry query of its own -- ``diag_arcmask.py`` asserts exactly
        one mask evaluation and one fan evaluation per env step, both in ``_get_obs``.
        """
        ac_idx = bs.traf.id2idx(ac_id)
        hdg_now = float(bs.traf.hdg[ac_idx])
        a = float(action[0])
        intended = _bound_angle(hdg_now + a * self.d_heading)
        # Taken before the simulation loop advances; _score_traffic_miss differences
        # against it in the _get_obs that runs immediately after (§2c.8).
        self._traffic_ev_baseline = (self.metrics[ac_id]["intrusion_events"]
                                     if self.traffic_mask else None)
        self._traffic_exec_clear = False
        self._traffic_exec_clear_ctrl = False

        if not _finite_or_warn(intended, ac_id, "CompetitionEnvArcMask intended heading"):
            # Same handling as the parent: no HDG command is issued, so there is no
            # correction to penalise and the executed heading is not representable.
            self._reset_shield_event()
            self._last_mask_latched = False
            self._last_mask_delta_signed = 0.0
            self._last_latched_abs = None
            self._last_arc_flip = False
            self._last_arc_reason = None
            self._last_traffic_frac = 0.0
            self._last_traffic_yield = False
            self._last_traffic_tier = None
            self._last_traffic_release = False
            self._last_executed_action[1] = _safe_action_value(action[1])
            self.speed_action.execute(ac_id, action[1])
            return

        intervals = self._arc_intervals
        rel_intended = _bound_angle(intended - self._arc_hdg_at_obs)
        released = any(lo <= rel_intended <= hi for lo, hi in intervals)

        if released or not intervals:
            exec_hdg, latched_now, interval = intended, False, None
        else:
            if self._arc_latched and self._arc_interval is not None:
                interval = self._arc_interval          # successor tracked at obs time
            else:
                goal_rel = _bound_angle(self._goal_bearing(ac_idx) - self._arc_hdg_at_obs)
                interval = self._select_interval(rel_intended, intervals, goal_rel)
            lo, hi = interval
            exec_rel = remap_action(a, lo, hi)
            exec_hdg = _bound_angle(self._arc_hdg_at_obs + exec_rel)
            latched_now = True

        signed = _bound_angle(exec_hdg - intended) if latched_now else 0.0
        # Two independent stores. The unsigned magnitude is what the inherited
        # _get_reward penalises; the signed value is what mask_prev_delta reports.
        # Neither may be derived from the other (WSB_RELABEL.md).
        self._last_shield_correction_deg = abs(signed)
        self._last_shield_correction_signed_deg = signed
        self._last_mask_delta_signed = signed
        self._last_shield_engaged = latched_now
        self._last_shield_branch = "latched" if latched_now else "clear"

        self._traffic_exec_clear = self._exec_traffic_clear(exec_hdg)
        self._traffic_exec_clear_ctrl = self._exec_traffic_clear(
            exec_hdg, blocked=self._arc_traffic_blocked_ctrl)
        exec_hdg_action = float(_bound_angle(exec_hdg - hdg_now) / self.d_heading)
        self._last_executed_hdg_action_raw = exec_hdg_action
        self._last_executed_action = np.array(
            [exec_hdg_action, _safe_action_value(action[1])], dtype=np.float64)

        self._update_arc_counters(latched_now, interval, abs(signed), hdg_now)
        self._last_mask_latched = latched_now
        self._last_exec_hdg = exec_hdg

        bs.stack.stack(f"HDG {ac_id} {fmt_hdg(exec_hdg)}")
        self.speed_action.execute(ac_id, action[1])

    def _exec_traffic_clear(self, exec_hdg, blocked=_ARM_CONE):
        """Was the heading about to be flown clear of the traffic mask?

        ``blocked`` overrides which blocked set is consulted, so the same probe-index
        arithmetic serves both the arm's own cone and the wedge tag's control cone
        with no second copy of it. Omitting it keeps the arm's own cone and the exact
        previous behaviour; passing ``None`` explicitly means "that cone does not
        exist on this tag" and answers False, which is why the default is a sentinel
        rather than ``None``.

        Read off the cached probe array rather than re-evaluated, so the
        one-evaluation-per-step invariant (WSA_SPEC §5, ``diag_arcmask.py`` check 5)
        holds unchanged. The executed heading is continuous while the array is on a
        1 deg grid, so this snaps by at most 0.5 deg -- acceptable in a diagnostic
        counter, and recorded here rather than left to be rediscovered.
        """
        blocked = self._arc_traffic_blocked if blocked is _ARM_CONE else blocked
        if blocked is None:
            return False
        n_half = (len(blocked) - 1) // 2
        rel = _bound_angle(exec_hdg - self._arc_hdg_at_obs)
        k = int(np.clip(round(rel / ARC_STEP_DEG) + n_half, 0, len(blocked) - 1))
        return not bool(blocked[k])

    def _update_arc_counters(self, latched_now, interval, delta_deg, hdg_now):
        self._arc_steps += 1
        self._last_arc_flip = False
        self._last_arc_reason = self._arc_reason
        # Latched here for the same reason as `_last_arc_reason`: by the time
        # anything outside the env reads these, `_arc_*` describes the interval set
        # the *next* action will consume, not the one just executed.
        self._last_traffic_frac = self._arc_traffic_frac
        self._last_traffic_yield = self._arc_traffic_yield
        self._last_traffic_tier = self._arc_traffic_tier
        self._last_traffic_release = self._arc_traffic_release
        self._last_inside_count = self._arc_inside_count
        if self._arc_inside_count:
            self._arc_inside_steps += 1
        if self._arc_inside_count >= 2:
            self._arc_multi_hull_steps += 1
        if self._arc_traffic_yield:
            self._arc_traffic_yield_steps += 1
        if self._arc_traffic_release:
            self._arc_release_steps += 1
        if self._arc_traffic_tier is not None:
            self._arc_tier_sum += float(self._arc_traffic_tier)
            self._arc_tier_count += 1
        if self._arc_reason == "fallback":
            self._arc_fallback_steps += 1
        elif self._arc_reason == "no_clear":
            self._arc_no_clear_steps += 1
        elif self._arc_reason == "escape":
            self._arc_escape_steps += 1
        elif self._arc_reason == "sector_return":
            self._arc_sector_return_steps += 1
        elif self._arc_reason == "sector_return_impossible":
            self._arc_sector_impossible_steps += 1
        if not latched_now:
            self._last_latched_abs = None
            return
        self._arc_latched_steps += 1
        self._arc_delta_sum_latched += delta_deg
        # A relatch flip is WSA_SPEC §3's "consecutive-step relatch to a *different*
        # interval". Note what does NOT count: the tracked successor's bounds drift
        # every step as the aircraft moves, and treating that as a flip would make
        # the counter a measure of forward motion rather than of the mask changing
        # its mind. Under successor tracking the only way consecutive latched steps
        # land on genuinely different arcs is a vanish at the preceding observation,
        # so this is a subset of vanish_count -- reading the two together says how
        # often a vanish actually cost the policy its arc.
        # `_last_mask_latched` is still the *previous* step's value here; it is
        # assigned after this call returns.
        if self._last_mask_latched and self._last_arc_vanish:
            self._arc_relatch_flips += 1
            self._last_arc_flip = True
        self._last_latched_abs = (self._arc_hdg_at_obs + interval[0],
                                  self._arc_hdg_at_obs + interval[1])
