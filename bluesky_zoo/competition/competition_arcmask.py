"""
``MA_PORT_ORDER.md`` §2: the arc-mask machinery, ported to the multi-agent env.

Multi-agent counterpart of ``bluesky_gym/envs/competition_env_arcmask.py``. The
geometry, the interval algebra, the latch, the affine remap and the traffic
velocity-obstacle mask are the *same code* -- every primitive lives in
``core.safety_filter`` and is called here unmodified. What the port changes is
ownership of state:

* **Static geometry is shared.** One ``SafetyFilter`` and one ``_arc_geom`` per
  episode, built at ``reset()`` from the scenario's obstacles and sector. Static
  hazards are agent-independent; only the queries against them are per-agent.
  (``SafetyFilter.reset`` also stores ``_goal_nm`` from ``scenario.agents[0]``,
  which is *not* a shared quantity -- it is read only by ``filter_heading``'s
  tangent-routing branch, which the arc-mask never calls. See
  ``MA_PORT_RESULTS.md`` Deviations.)
* **Everything episodic or per-step is per agent.** Every attribute the
  single-agent class writes per step or clears per episode is re-keyed by
  ``ac_id`` inside ``_AgentArcState``, whose field names are byte-identical to
  the single-agent attribute names so the correspondence is greppable and
  testable (``tests/test_ma_port.py`` asserts the field set against the
  single-agent source). A missed field would silently couple agents; the
  iteration-order isolation test is the detector.
* **Lifetime counters stay global**, aggregated across agents, on the same terms
  as the single-agent class: they are run diagnostics, and an episode-scoped
  counter read from outside would look like it had gone backwards at every
  episode boundary. They now advance ``n_agents`` times per env step.

The single-agent timing invariant -- "one geometry evaluation per env step, in
``_get_obs``; ``_get_action`` is pure arithmetic against the cache" -- becomes
one evaluation *per agent* per env step, and is still sound: ``CompetitionZooEnv.step``
applies every agent's action before any ``bs.sim.step()``, so no simulated time
passes between an agent's ``_get_obs`` and its next ``_get_action``.

**Information boundary.** ``_get_obs`` never reads ``self._goal[other]`` for any
other agent. The traffic mask consumes co-players' current position, heading and
speed only -- the same quantities a radar picture carries -- read through
``core.tools.kwikqdrdist``, the deterministic copy the scoring layer itself uses.
``scenario.intruder_routes`` is empty by construction in this env and is asserted
so anyway.
"""
import numpy as np
import bluesky as bs
from gymnasium import spaces

from core.actions import _bound_angle, _finite_or_warn, fmt_hdg
from core.observations import IntruderObservation
from core.safety_filter import (
    SafetyFilter, build_mask_geometry, clear_mask, intervals_from_mask,
    inside_hull_query, fallback_heading_search, escape_interval,
    first_hazard_distance, remap_action, is_outside_sector, sector_return_interval,
    traffic_blocked_mask, traffic_fan_separation, graded_yield_intervals,
    right_of_way_standon, TRAFFIC_FAN_NORM_NM, NM2M,
)
from core.rendering import draw_dashed_polygon, HULL_AMBER
from core.tools import kwikqdrdist
from bluesky_gym.envs.common import functions as fn
from bluesky_gym.envs.competition_env_arcmask import (
    ARC_STEP_DEG, FAN_BINS, FAN_HORIZON_S, ARC_POS_NORM, _arc_intersection,
)
from bluesky_zoo.competition.competition_shaped import CompetitionZooEnvShaped


def _safe_action_value(value):
    """0.0 for a non-finite action component (single-agent ``_safe_action_value``)."""
    return float(value) if np.isfinite(value) else 0.0


class _AgentArcState:
    """One agent's arc-mask state for one episode.

    Field names are deliberately identical to ``CompetitionEnvArcMask``'s instance
    attributes (leading underscore included), so the port is auditable by name:
    the union of the single-agent ``_reset_shield_event`` and ``_reset_arc_state``
    assignment sets is exactly this class's field set, and ``tests/test_ma_port.py``
    asserts that by parsing the single-agent source rather than trusting a
    transcription.
    """

    __slots__ = (
        # CompetitionEnvShield._reset_shield_event
        "_last_shield_correction_deg", "_last_shield_correction_signed_deg",
        "_last_shield_engaged", "_last_shield_branch",
        "_last_executed_action", "_last_executed_hdg_action_raw",
        # CompetitionEnvArcMask._reset_arc_state
        "_arc_intervals", "_arc_latched", "_arc_interval", "_arc_hdg_at_obs",
        "_arc_reason", "_last_mask_latched", "_last_mask_delta_signed",
        "_last_exec_hdg", "_last_latched_abs", "_last_arc_vanish", "_last_arc_flip",
        "_last_arc_reason", "_arc_traffic_blocked", "_arc_traffic_frac",
        "_arc_traffic_yield", "_arc_traffic_tier", "_arc_traffic_release",
        "_last_traffic_frac", "_last_traffic_yield", "_last_traffic_miss",
        "_last_traffic_tier", "_last_traffic_release", "_arc_inside_count",
        "_last_inside_count", "_traffic_exec_clear", "_traffic_ev_baseline",
        # MA_MASK_RECIP_ORDER.md §2. Multi-agent-only: the traffic-mask variants of
        # that order are an eval-side preview on this env, so these three have no
        # single-agent counterpart and are named in the field-set audit's allowlist.
        "_arc_traffic_blocked_ctrl", "_traffic_exec_clear_ctrl", "_arc_row_standon",
    )

    def __init__(self):
        self.reset()

    def reset(self):
        self._reset_shield_event()
        self._reset_arc_state()

    def _reset_shield_event(self):
        """``CompetitionEnvShield._reset_shield_event``, per agent."""
        # unsigned magnitude is the only one the reward reads
        self._last_shield_correction_deg = 0.0
        self._last_shield_correction_signed_deg = 0.0
        self._last_shield_engaged = False
        self._last_shield_branch = "none"
        self._last_executed_action = np.zeros(2, dtype=np.float64)
        self._last_executed_hdg_action_raw = 0.0

    def _reset_arc_state(self):
        """``CompetitionEnvArcMask._reset_arc_state``, per agent."""
        # cache written by _get_obs, consumed by the next _get_action
        self._arc_intervals = []
        self._arc_latched = False
        self._arc_interval = None
        self._arc_hdg_at_obs = 0.0
        self._arc_reason = None
        # record of the step just executed, read by the next _get_obs
        self._last_mask_latched = False
        self._last_mask_delta_signed = 0.0
        self._last_exec_hdg = None
        self._last_latched_abs = None
        self._last_arc_vanish = False
        self._last_arc_flip = False
        self._last_arc_reason = None
        # traffic mask: cache half, then executed-step half
        self._arc_traffic_blocked = None
        self._arc_traffic_frac = 0.0
        self._arc_traffic_yield = False
        self._arc_traffic_tier = None
        self._arc_traffic_release = False
        self._last_traffic_frac = 0.0
        self._last_traffic_yield = False
        self._last_traffic_miss = False
        self._last_traffic_tier = None
        self._last_traffic_release = False
        self._arc_inside_count = 0
        self._last_inside_count = 0
        self._traffic_exec_clear = False
        self._traffic_ev_baseline = None
        # MA_MASK_RECIP_ORDER.md §2: the control cone, always computed, so the
        # false-clear counter has an arm-invariant reading alongside the arm's own.
        self._arc_traffic_blocked_ctrl = None
        self._traffic_exec_clear_ctrl = False
        # arm C: {other_ac_id: True if own aircraft stands on for it}
        self._arc_row_standon = {}

    @classmethod
    def all_slots(cls):
        """Every slot on this class and its bases, in declaration order.

        ``cls.__slots__`` is the *subclass's own* slots only -- the geodesic state
        subclass would otherwise report five fields and hide the arc-mask's thirty-two.
        """
        names = []
        for klass in reversed(cls.__mro__):
            for name in getattr(klass, "__slots__", ()):
                if name not in names:
                    names.append(name)
        return tuple(names)

    def snapshot(self):
        """Plain-dict copy, for the per-agent isolation test."""
        out = {}
        for name in self.all_slots():
            v = getattr(self, name)
            out[name] = v.copy() if isinstance(v, np.ndarray) else v
        return out


class CompetitionZooEnvArcMask(CompetitionZooEnvShaped):
    """Multi-agent shaped env + the per-agent continuous arc-mask on heading."""

    #: state container; the geodesic subclass widens it
    STATE_CLS = _AgentArcState

    #: per-episode, per-agent counters summarised into the reset ``info`` (see
    #: ``_episode_summary``). The geodesic subclass extends this tuple.
    EP_COUNT_KEYS = (
        "agent_steps", "latched", "vanish", "relatch_flip", "fallback", "no_clear",
        "escape", "sector_return", "sector_return_impossible", "traffic_yield",
        "traffic_release", "traffic_miss", "inside_hull", "multi_hull",
        "delta_sum_latched", "traffic_blocked_frac_sum",
        # MA_MASK_RECIP_ORDER.md §2
        "traffic_miss_ctrl", "traffic_blocked_frac_ctrl_sum", "row_standon_sum",
        "row_pairs_sum",
    )

    def __init__(self, *args, traffic_mask=False, per_obstacle_hulls=False,
                 graded_yield=False, shield_tau_s=30.0, shield_margin_nm=None,
                 shield_margin_factor=1.5, shield_correction_penalty=-0.5,
                 traffic_wedge_deg=None, traffic_row=False,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.traffic_mask = bool(traffic_mask)
        # MA_MASK_RECIP_ORDER.md §1. Both default off, so `ma_arcmask_pohull_geo6`
        # constructs exactly the env it constructed before this order.
        self.traffic_wedge_deg = (None if traffic_wedge_deg is None
                                  else tuple(float(x) for x in traffic_wedge_deg))
        self.traffic_row = bool(traffic_row)
        self.per_obstacle_hulls = bool(per_obstacle_hulls)
        self.graded_yield = bool(graded_yield)
        self.shield_correction_penalty = shield_correction_penalty
        if shield_margin_nm is None:
            # CompetitionEnvShield's auto-formula, verbatim: size the buffer to the
            # worst-case per-decision travel distance, so a margin tuned at af=10 does
            # not silently under-cover at af=20.
            step_dist_nm = self.ac_spd * self.action_frequency / NM2M
            shield_margin_nm = max(1.0, shield_margin_factor * step_dist_nm)
        self.shield_margin_nm = float(shield_margin_nm)
        # One filter for all agents: it carries only static geometry (buffered
        # obstacle polygons, overlap clusters, sector). `filter_heading` -- the one
        # method that reads the per-agent-meaningless `_goal_nm` -- is never called
        # on the arc-mask path.
        self._shield = SafetyFilter(tau_s=shield_tau_s, margin_nm=self.shield_margin_nm)

        # The one baked-in observation rescale (PLAN.md §3 / NORMALIZATION_AUDIT.md):
        # pos_norm=1e6 renders a 5 NM conflict statistically indistinguishable from
        # background traffic. n = n_agents - 1 native slots, by ruling -- no
        # SA-compatibility padding in the env (MA_PORT_ORDER.md §2.5).
        self.intruder_obs = IntruderObservation(
            n=self.n_agents - 1, sort_by="distance", frame="body",
            pos_norm=ARC_POS_NORM)
        base = self.observation_spaces[self.possible_agents[0]].spaces
        obs_space = spaces.Dict({
            **base,
            **self.intruder_obs.space(),
            "arc_lo": spaces.Box(-2.0, 2.0, shape=(1,), dtype=np.float64),
            "arc_hi": spaces.Box(-2.0, 2.0, shape=(1,), dtype=np.float64),
            "arc_latched": spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float64),
            "clearance_fan": spaces.Box(0.0, 1.0, shape=(FAN_BINS,), dtype=np.float64),
            "inside_hull": spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float64),
            "outside_sector": spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float64),
            "mask_prev_flag": spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float64),
            "mask_prev_delta": spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float64),
            "prev_action_exec": spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float64),
            **({"traffic_fan": spaces.Box(0.0, 1.0, shape=(FAN_BINS,),
                                          dtype=np.float64)}
               if self.traffic_mask else {}),
        })
        # PettingZoo homogeneity: one shared space object for every agent.
        self.observation_spaces = {a: obs_space for a in self.possible_agents}

        self._arc_geom = None
        self._agent_state = {}
        self._ep_counts = {}
        self._reset_arc_counters()

    # ------------------------------------------------------------------ state
    def _st(self, ac_id):
        """This agent's state, created on demand (agents are fixed per episode)."""
        st = self._agent_state.get(ac_id)
        if st is None:
            st = self._agent_state[ac_id] = self.STATE_CLS()
        return st

    def _ep(self, ac_id):
        """This agent's per-episode counters.

        Deliberately not fields of ``_AgentArcState``: that class's field set is
        asserted equal to the single-agent env's per-step/per-episode attribute set, and
        adding counters to it would either break that audit or force matching dead
        attributes onto the single-agent env. These are a separate, purely
        multi-agent concern -- the training-time scored-metric telemetry the
        single-agent track gets from a gym wrapper and this track had no route to.
        """
        c = self._ep_counts.get(ac_id)
        if c is None:
            c = self._ep_counts[ac_id] = dict.fromkeys(self.EP_COUNT_KEYS, 0.0)
        return c

    def _reset_arc_counters(self):
        """Lifetime counters, aggregated over agents. Deliberately **not** cleared by
        ``reset()`` -- see the single-agent class. Each now advances once per agent
        per env step, so their denominator is agent-steps, not env steps."""
        self._arc_steps = 0
        self._arc_latched_steps = 0
        self._arc_delta_sum_latched = 0.0
        self._arc_vanish_count = 0
        self._arc_relatch_flips = 0
        self._arc_fallback_steps = 0
        self._arc_no_clear_steps = 0
        self._arc_escape_steps = 0
        self._arc_sector_return_steps = 0
        self._arc_sector_impossible_steps = 0
        self._arc_mask_calls = 0
        self._arc_fan_calls = 0
        self._arc_traffic_calls = 0
        self._arc_traffic_fan_calls = 0
        self._traffic_mask_miss = 0
        self._arc_traffic_yield_steps = 0
        self._arc_tier_sum = 0.0
        self._arc_tier_count = 0
        self._arc_release_steps = 0
        self._arc_inside_steps = 0
        self._arc_multi_hull_steps = 0

    # -------------------------------------------------------- episode summary
    def _episode_summary(self):
        """The finished episode's per-agent scored metrics and arc-mask rates.

        **Why this exists.** Under the SuperSuit training stack the terminal ``info``
        never reaches the learner: ``pettingzoo_env_to_vec_env_v1`` auto-resets when the
        episode ends and hands SB3 the *reset* infos at the step where ``done`` is True,
        so a callback reading infos at ``done`` sees a freshly zeroed metric dict. That
        is why the multi-agent track has no training-time scored curve
        (``ALGO_SAC_MA.md`` §4). Re-emitting the outgoing episode's numbers *in the reset
        infos* is the one place the data survives that hand-off, and it needs no wrapper
        and no change to the scoring layer -- ``_get_info`` still returns exactly the
        nine scored metrics, and every key added here is a new ``final_``-prefixed one.

        Rates are per decision step of that agent, so an agent that reached its goal at
        step 40 and one that flew the full episode are each normalised by their own
        flown length -- per-agent metrics are not exchangeable (``CLAUDE.md``), and a
        shared denominator would quietly assume they were.
        """
        out = {}
        for ac_id in self.possible_agents:
            m = self.metrics.get(ac_id)
            if m is None:
                continue
            c = self._ep_counts.get(ac_id, {})
            n = max(1.0, float(c.get("agent_steps", 0.0)))
            d = {f"final_{k}": v for k, v in m.items()}
            d["final_agent_steps"] = int(c.get("agent_steps", 0.0))
            d["final_latched_frac"] = c.get("latched", 0.0) / n
            d["final_mean_delta_latched"] = (
                c.get("delta_sum_latched", 0.0) / c["latched"] if c.get("latched") else 0.0)
            d["final_vanish_frac"] = c.get("vanish", 0.0) / n
            d["final_relatch_flip_frac"] = c.get("relatch_flip", 0.0) / n
            d["final_fallback_frac"] = c.get("fallback", 0.0) / n
            d["final_no_clear_frac"] = c.get("no_clear", 0.0) / n
            d["final_escape_frac"] = c.get("escape", 0.0) / n
            d["final_sector_return_frac"] = c.get("sector_return", 0.0) / n
            d["final_sector_return_impossible_frac"] = (
                c.get("sector_return_impossible", 0.0) / n)
            d["final_traffic_blocked_frac"] = c.get("traffic_blocked_frac_sum", 0.0) / n
            d["final_traffic_yield_frac"] = c.get("traffic_yield", 0.0) / n
            d["final_traffic_release_frac"] = c.get("traffic_release", 0.0) / n
            d["final_traffic_miss"] = int(c.get("traffic_miss", 0.0))
            d["final_traffic_miss_ctrl"] = int(c.get("traffic_miss_ctrl", 0.0))
            d["final_traffic_blocked_frac_ctrl"] = (
                c.get("traffic_blocked_frac_ctrl_sum", 0.0) / n)
            d["final_row_standon_frac"] = (
                c.get("row_standon_sum", 0.0) / c["row_pairs_sum"]
                if c.get("row_pairs_sum") else 0.0)
            d["final_inside_hull_frac"] = c.get("inside_hull", 0.0) / n
            d["final_multi_hull_frac"] = c.get("multi_hull", 0.0) / n
            out[ac_id] = d
        return out

    # ------------------------------------------------------------------ reset
    def reset(self, *args, **kwargs):
        # Two-phase, exactly as the single-agent class: the parent's reset calls
        # _get_obs for every agent before this episode's geometry exists. _arc_geom
        # is None there, so those calls return placeholder arc keys and issue no
        # geometry query. The observations are recomputed once below -- the single
        # real evaluation, and what populates the cache the first _get_action reads.
        # Taken before the parent's reset, which reinitialises `self.metrics`.
        summary = self._episode_summary() if self.metrics else {}
        self._arc_geom = None
        self._agent_state = {}
        self._ep_counts = {}
        observations, infos = super().reset(*args, **kwargs)
        self._shield.reset(self.scenario)
        self._arc_geom = build_mask_geometry(
            self._shield, per_obstacle=self.per_obstacle_hulls)
        for agent in self.agents:
            self._agent_state[agent] = self.STATE_CLS()
        observations = {a: self._get_obs(a) for a in self.agents}
        for ac_id, extra in summary.items():
            if ac_id in infos:
                infos[ac_id].update(extra)
        return observations, infos

    # -------------------------------------------------------------- geometry
    def _own_nm(self, ac_idx):
        return fn.latlong_to_nm(
            self._shield._center,
            np.array([bs.traf.lat[ac_idx], bs.traf.lon[ac_idx]]))

    def _goal_bearing(self, ac_id):
        """Bearing to **this agent's own** goal.

        Signature takes ``ac_id`` rather than the single-agent class's aircraft index:
        there is no ``self.goal_lat`` here, the goal is ``self._goal[ac_id]``, and an
        index would make it impossible to state which agent's goal is meant.
        """
        ac_idx = bs.traf.id2idx(ac_id)
        goal_lat, goal_lon = self._goal[ac_id]
        qdr, _ = kwikqdrdist(bs.traf.lat[ac_idx], bs.traf.lon[ac_idx], goal_lat, goal_lon)
        return float(qdr)

    # ------------------------------------------------------------------ traffic
    def _intruder_state(self, ac_id, with_ids=False):
        """Co-player kinematics for the traffic mask: ``(rel_pos_nm, hdg, tas)``.

        ``with_ids=True`` appends the parallel callsign list, so a per-intruder
        decision (``MA_MASK_RECIP_ORDER.md`` arm C's right-of-way roles) can be
        recorded against the aircraft it was made about without rebuilding the
        iteration -- one loop, one order, no chance of the two drifting apart.

        Iterates ``self.agents`` -- the live agents, exactly the set ``_update_metrics``
        charges intrusions against -- with the same ``id2idx < 0`` guard. Agents deleted
        on goal capture drop out, so the mask degrades toward static-only as traffic
        thins, which is correct and needs no special casing.

        **Only current position, heading and speed are read.** No goal, no route, no
        intent: ``self._goal[other]`` is never dereferenced here or anywhere on the
        observation path (``MA_PORT_ORDER.md`` §5.7, asserted in ``tests/test_ma_port.py``).
        Relative position comes from ``core.tools.kwikqdrdist``, the deterministic copy
        the metric itself calls, so the mask's 5.5 NM and the metric's 5 NM are measured
        with the same ruler.
        """
        ac_idx = bs.traf.id2idx(ac_id)
        lat, lon = bs.traf.lat[ac_idx], bs.traf.lon[ac_idx]
        rel, hdgs, spds, ids = [], [], [], []
        for other in self.agents:
            if other == ac_id:
                continue
            j = bs.traf.id2idx(other)
            if j < 0:
                continue
            brg, d_nm = kwikqdrdist(lat, lon, bs.traf.lat[j], bs.traf.lon[j])
            rad = np.deg2rad(brg)
            rel.append((d_nm * np.cos(rad), d_nm * np.sin(rad)))
            hdgs.append(float(bs.traf.hdg[j]))
            spds.append(float(bs.traf.tas[j]))
            ids.append(other)
        out = (np.asarray(rel, dtype=np.float64).reshape(-1, 2),
               np.asarray(hdgs, dtype=np.float64),
               np.asarray(spds, dtype=np.float64))
        return out + (ids,) if with_ids else out

    def _score_traffic_miss(self, ac_id, st):
        """An LOS onset behind a mask-clear heading (single-agent §2c.8, per agent)."""
        if st._traffic_ev_baseline is None:
            st._last_traffic_miss = False
            return
        onset = self.metrics[ac_id]["intrusion_events"] > st._traffic_ev_baseline
        st._last_traffic_miss = bool(onset and st._traffic_exec_clear)
        if st._last_traffic_miss:
            self._traffic_mask_miss += 1
            self._ep(ac_id)["traffic_miss"] += 1.0
        # MA_MASK_RECIP_ORDER.md §2: the same onset scored against the *control*
        # constant-velocity cone. `traffic_miss` answers "did the mask in force
        # declare that heading clear", which shifts meaning when the blocked set
        # changes; this one holds the §4 definition fixed across arms. On the
        # control arm the two are the same array and must agree exactly.
        if bool(onset and st._traffic_exec_clear_ctrl):
            self._ep(ac_id)["traffic_miss_ctrl"] += 1.0
        st._traffic_ev_baseline = None

    # ------------------------------------------------------------ observation
    def _get_obs(self, ac_id):
        base = super()._get_obs(ac_id)
        ac_idx = bs.traf.id2idx(ac_id)
        hdg = float(bs.traf.hdg[ac_idx])
        goal_brg = self._goal_bearing(ac_id)

        if self._arc_geom is None:
            return {**base, **self._arc_placeholder_keys(hdg, goal_brg)}

        st = self._st(ac_id)
        self._score_traffic_miss(ac_id, st)

        speed = float(bs.traf.tas[ac_idx])
        own_nm = self._own_nm(ac_idx)
        inside = inside_hull_query(own_nm, self._arc_geom)
        st._arc_inside_count = (0 if inside is None
                                else (1 if isinstance(inside, int) else len(inside)))
        outside_sec = is_outside_sector(own_nm, self._arc_geom)

        self._arc_mask_calls += 1
        mask = clear_mask(own_nm, hdg, speed, self.d_heading, ARC_STEP_DEG,
                          self._arc_geom, inside)

        # One read of bs.traf per agent-step, shared by the mask, the tier ladder and
        # the fan. `traffic_blocked_mask` rebinds local names and never mutates the
        # caller's arrays.
        traffic_state, traffic_ids = None, []
        if self.traffic_mask:
            *traffic_state, traffic_ids = self._intruder_state(ac_id, with_ids=True)
            traffic_state = tuple(traffic_state)

        traffic_blocked = None
        traffic_blocked_ctrl = None
        row_standon = None
        if self.traffic_mask:
            self._arc_traffic_calls += 1
            # MA_MASK_RECIP_ORDER.md §1 arm C: the right-of-way roles are decided once
            # per intruder per decision, from the current geometry, before any probe
            # heading is considered -- so the blocked set is the control's minus the
            # aircraft own has right of way over, and nothing else changes.
            if self.traffic_row:
                row_standon = right_of_way_standon(hdg, speed, *traffic_state)
                st._arc_row_standon = {i: bool(v)
                                       for i, v in zip(traffic_ids, row_standon)}
            else:
                st._arc_row_standon = {}
            traffic_blocked = traffic_blocked_mask(
                hdg, speed, *traffic_state,
                window_deg=self.d_heading, step_deg=ARC_STEP_DEG,
                wedge_offsets_deg=self.traffic_wedge_deg, drop_mask=row_standon)
            # §2's arm-invariant reading of the same counter. Computed on every arm,
            # control included, so the second path is exercised where its answer is
            # known: on the control arm the two arrays must be equal element-wise.
            traffic_blocked_ctrl = traffic_blocked_mask(
                hdg, speed, *traffic_state,
                window_deg=self.d_heading, step_deg=ARC_STEP_DEG)
        st._arc_traffic_blocked = traffic_blocked
        st._arc_traffic_blocked_ctrl = traffic_blocked_ctrl
        st._arc_traffic_frac = (float(traffic_blocked.mean())
                                if traffic_blocked is not None else 0.0)

        combined = mask if traffic_blocked is None else (mask & ~traffic_blocked)
        intervals = intervals_from_mask(combined, ARC_STEP_DEG)
        reason = None
        yielded = False
        tier = None
        released = False
        if not intervals and traffic_blocked is not None:
            # Traffic is hard *when satisfiable*: if the union empties the window but
            # static alone does not, the traffic mask is dropped for this step. In MA
            # this branch is expected to fire more often than in the single-agent env --
            # every co-player manoeuvres, so the joint cone set is denser -- which is
            # exactly why `traffic_yield_frac` is telemetry rather than an assertion.
            static_intervals = intervals_from_mask(mask, ARC_STEP_DEG)
            if static_intervals:
                yielded = True
                if self.graded_yield:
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
                # Hull first, then sector: a buffered hull can straddle the sector edge
                # and both conditions can hold at once (single-agent §2b.7).
                if st._arc_inside_count:
                    interval, reason = escape_interval(
                        own_nm, hdg, speed, self.d_heading, self._arc_geom, inside)
                elif outside_sec:
                    interval, reason = sector_return_interval(
                        own_nm, hdg, self.d_heading, self._arc_geom)
            intervals = [interval]

        latched, latched_iv = self._track_latch(st, intervals, hdg)

        st._arc_intervals = intervals
        st._arc_latched = latched
        st._arc_interval = latched_iv
        st._arc_hdg_at_obs = hdg
        st._arc_reason = reason
        st._arc_traffic_yield = yielded
        st._arc_traffic_tier = tier
        st._arc_traffic_release = released

        lo, hi = latched_iv if latched else (-self.d_heading, self.d_heading)
        drift = _bound_angle(hdg - goal_brg)

        self._arc_fan_calls += 1
        fan_d = max(speed, 1.0) * FAN_HORIZON_S / NM2M
        fan_hdgs = hdg + np.arange(FAN_BINS, dtype=np.float64) * (360.0 / FAN_BINS)
        fan = first_hazard_distance(own_nm, fan_hdgs, fan_d, self._arc_geom, inside,
                                    outside_sector=outside_sec) / fan_d

        traffic_fan = None
        if self.traffic_mask:
            # Predicted *separation*, not distance to a wall, over ALL co-players
            # including the in-LOS ones the mask drops.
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
                [1.0 if st._arc_inside_count else 0.0], dtype=np.float64),
            "outside_sector": np.array([1.0 if outside_sec else 0.0], dtype=np.float64),
            "mask_prev_flag": np.array(
                [1.0 if st._last_mask_latched else 0.0], dtype=np.float64),
            "mask_prev_delta": np.array(
                [st._last_mask_delta_signed / 180.0], dtype=np.float64),
            "prev_action_exec": np.asarray(
                st._last_executed_action, dtype=np.float64).copy(),
            **({} if traffic_fan is None
               else {"traffic_fan": traffic_fan.astype(np.float64)}),
        }

    def _arc_placeholder_keys(self, hdg, goal_brg):
        """Arc keys for the parent reset's internal _get_obs, before geometry exists."""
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

    def _track_latch(self, st, intervals, hdg):
        """Carry this agent's latch across a step: successor by maximal angular overlap."""
        st._last_arc_vanish = False
        if not st._last_mask_latched or st._last_latched_abs is None:
            return False, None

        best, best_len = None, -np.inf
        for lo, hi in intervals:
            non_empty, length = _arc_intersection(st._last_latched_abs,
                                                  (hdg + lo, hdg + hi))
            if non_empty and length > best_len:
                best, best_len = (lo, hi), length
        if best is not None:
            return True, best

        self._arc_vanish_count += 1
        st._last_arc_vanish = True
        ref = _bound_angle((st._last_exec_hdg if st._last_exec_hdg is not None
                            else hdg) - hdg)
        return True, self._nearest_interval(ref, intervals)

    @staticmethod
    def _nearest_interval(rel_deg, intervals):
        best, best_d = None, np.inf
        for lo, hi in intervals:
            d = 0.0 if lo <= rel_deg <= hi else min(abs(rel_deg - lo), abs(rel_deg - hi))
            if d < best_d - 1e-12:
                best, best_d = (lo, hi), d
        return best

    def _select_interval(self, rel_intended, intervals, goal_rel):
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
        """Pure arithmetic against the cache the preceding ``_get_obs`` wrote for
        this agent. Issues no geometry query of its own."""
        st = self._st(ac_id)
        ac_idx = bs.traf.id2idx(ac_id)
        hdg_now = float(bs.traf.hdg[ac_idx])
        a = float(action[0])
        intended = _bound_angle(hdg_now + a * self.d_heading)
        st._traffic_ev_baseline = (self.metrics[ac_id]["intrusion_events"]
                                   if self.traffic_mask else None)
        st._traffic_exec_clear = False
        st._traffic_exec_clear_ctrl = False

        if not _finite_or_warn(intended, ac_id, "CompetitionZooEnvArcMask intended heading"):
            # No HDG command is issued, so there is no correction to penalise and the
            # executed heading is not representable. Exactly the single-agent
            # handling: the six shield-event fields are cleared, then the arc-mask
            # record of the step -- and nothing else. The *cache* (`_arc_intervals`
            # and friends) is deliberately left standing; it describes the geometry
            # the next action faces, not this dropped one.
            st._reset_shield_event()
            st._last_mask_latched = False
            st._last_mask_delta_signed = 0.0
            st._last_latched_abs = None
            st._last_arc_flip = False
            st._last_arc_reason = None
            st._last_traffic_frac = 0.0
            st._last_traffic_yield = False
            st._last_traffic_tier = None
            st._last_traffic_release = False
            st._last_executed_action[1] = _safe_action_value(action[1])
            self.speed_action.execute(ac_id, action[1])
            return

        intervals = st._arc_intervals
        rel_intended = _bound_angle(intended - st._arc_hdg_at_obs)
        released = any(lo <= rel_intended <= hi for lo, hi in intervals)

        if released or not intervals:
            exec_hdg, latched_now, interval = intended, False, None
        else:
            if st._arc_latched and st._arc_interval is not None:
                interval = st._arc_interval          # successor tracked at obs time
            else:
                goal_rel = _bound_angle(self._goal_bearing(ac_id) - st._arc_hdg_at_obs)
                interval = self._select_interval(rel_intended, intervals, goal_rel)
            lo, hi = interval
            exec_rel = remap_action(a, lo, hi)
            exec_hdg = _bound_angle(st._arc_hdg_at_obs + exec_rel)
            latched_now = True

        signed = _bound_angle(exec_hdg - intended) if latched_now else 0.0
        # Two independent stores: the unsigned magnitude feeds _get_reward, the signed
        # value feeds mask_prev_delta. Neither is derived from the other.
        st._last_shield_correction_deg = abs(signed)
        st._last_shield_correction_signed_deg = signed
        st._last_mask_delta_signed = signed
        st._last_shield_engaged = latched_now
        st._last_shield_branch = "latched" if latched_now else "clear"

        st._traffic_exec_clear = self._exec_traffic_clear(st, exec_hdg)
        st._traffic_exec_clear_ctrl = self._exec_traffic_clear(
            st, exec_hdg, blocked=st._arc_traffic_blocked_ctrl)
        exec_hdg_action = float(_bound_angle(exec_hdg - hdg_now) / self.d_heading)
        st._last_executed_hdg_action_raw = exec_hdg_action
        st._last_executed_action = np.array(
            [exec_hdg_action, _safe_action_value(action[1])], dtype=np.float64)

        self._update_arc_counters(st, latched_now, interval, abs(signed), ac_id)
        st._last_mask_latched = latched_now
        st._last_exec_hdg = exec_hdg

        bs.stack.stack(f"HDG {ac_id} {fmt_hdg(exec_hdg)}")
        self.speed_action.execute(ac_id, action[1])

    def _exec_traffic_clear(self, st, exec_hdg, blocked=None):
        """Was the heading about to be flown clear of this agent's traffic mask?

        ``blocked`` overrides which blocked set is consulted, so the same probe-index
        arithmetic serves both the arm's own cone and the control cone
        (``MA_MASK_RECIP_ORDER.md`` §2) with no second copy of it.
        """
        blocked = st._arc_traffic_blocked if blocked is None else blocked
        if blocked is None:
            return False
        n_half = (len(blocked) - 1) // 2
        rel = _bound_angle(exec_hdg - st._arc_hdg_at_obs)
        k = int(np.clip(round(rel / ARC_STEP_DEG) + n_half, 0, len(blocked) - 1))
        return not bool(blocked[k])

    def _update_arc_counters(self, st, latched_now, interval, delta_deg, ac_id):
        ep = self._ep(ac_id)
        ep["agent_steps"] += 1
        ep["traffic_blocked_frac_sum"] += st._arc_traffic_frac
        if st._arc_traffic_blocked_ctrl is not None:
            ep["traffic_blocked_frac_ctrl_sum"] += float(
                st._arc_traffic_blocked_ctrl.mean())
        ep["row_standon_sum"] += float(sum(st._arc_row_standon.values()))
        ep["row_pairs_sum"] += float(len(st._arc_row_standon))
        ep["inside_hull"] += 1.0 if st._arc_inside_count else 0.0
        ep["multi_hull"] += 1.0 if st._arc_inside_count >= 2 else 0.0
        ep["traffic_yield"] += 1.0 if st._arc_traffic_yield else 0.0
        ep["traffic_release"] += 1.0 if st._arc_traffic_release else 0.0
        for name, reason in (("fallback", "fallback"), ("no_clear", "no_clear"),
                             ("escape", "escape"), ("sector_return", "sector_return"),
                             ("sector_return_impossible", "sector_return_impossible")):
            if st._arc_reason == reason:
                ep[name] += 1.0
        if latched_now:
            ep["latched"] += 1.0
            ep["delta_sum_latched"] += delta_deg
            if st._last_mask_latched and st._last_arc_vanish:
                ep["relatch_flip"] += 1.0
        if st._last_arc_vanish:
            ep["vanish"] += 1.0

        self._arc_steps += 1
        st._last_arc_flip = False
        st._last_arc_reason = st._arc_reason
        st._last_traffic_frac = st._arc_traffic_frac
        st._last_traffic_yield = st._arc_traffic_yield
        st._last_traffic_tier = st._arc_traffic_tier
        st._last_traffic_release = st._arc_traffic_release
        st._last_inside_count = st._arc_inside_count
        if st._arc_inside_count:
            self._arc_inside_steps += 1
        if st._arc_inside_count >= 2:
            self._arc_multi_hull_steps += 1
        if st._arc_traffic_yield:
            self._arc_traffic_yield_steps += 1
        if st._arc_traffic_release:
            self._arc_release_steps += 1
        if st._arc_traffic_tier is not None:
            self._arc_tier_sum += float(st._arc_traffic_tier)
            self._arc_tier_count += 1
        if st._arc_reason == "fallback":
            self._arc_fallback_steps += 1
        elif st._arc_reason == "no_clear":
            self._arc_no_clear_steps += 1
        elif st._arc_reason == "escape":
            self._arc_escape_steps += 1
        elif st._arc_reason == "sector_return":
            self._arc_sector_return_steps += 1
        elif st._arc_reason == "sector_return_impossible":
            self._arc_sector_impossible_steps += 1
        if not latched_now:
            st._last_latched_abs = None
            return
        self._arc_latched_steps += 1
        self._arc_delta_sum_latched += delta_deg
        # `_last_mask_latched` is still the *previous* step's value here.
        if st._last_mask_latched and st._last_arc_vanish:
            self._arc_relatch_flips += 1
            st._last_arc_flip = True
        st._last_latched_abs = (st._arc_hdg_at_obs + interval[0],
                                st._arc_hdg_at_obs + interval[1])

    # -------------------------------------------------------------- rendering
    def _draw_world(self, canvas):
        """Overlay the hull set the mask actually tests against.

        The scoring layer's own view -- sector, obstacle polygons, aircraft, goals --
        comes from the parent unchanged; this adds the buffered per-obstacle convex
        hulls in dashed amber, which is the geometry every clear-interval query is
        computed on. Without it a viewer sees aircraft giving a wide berth to obstacles
        for no visible reason, and cannot tell a mask deflection from a policy choice.

        Render-only. Nothing here runs unless ``render_mode`` is set, and no branch
        touches dynamics, the observation, the reward or the metrics. Mirrors
        ``CompetitionEnvArcMask._draw_world`` on the single-agent side.
        """
        super()._draw_world(canvas)
        if self._arc_geom is None or not self.per_obstacle_hulls:
            return
        center = np.array(self.scenario.center)
        for poly in self._shield._polys:
            hull = poly.convex_hull
            pts_ll = [fn.nm_to_latlong(center, np.array(pt))
                      for pt in hull.exterior.coords[:-1]]
            draw_dashed_polygon(
                canvas, [self.projection.project(lat, lon) for lat, lon in pts_ll],
                color=HULL_AMBER, width=2)

    # ----------------------------------------------------------------- reward
    def _get_reward(self, ac_id):
        base = super()._get_reward(ac_id)
        st = self._st(ac_id)
        return base + self.shield_correction_penalty * (
            st._last_shield_correction_deg / 180.0)

    # ------------------------------------------------------------------- info
    def step(self, actions):
        """``CompetitionZooEnv.step`` plus per-agent arc telemetry in ``info``.

        The scoring layer is untouched: ``_update_metrics`` and ``_get_info`` are
        neither overridden nor called differently, and every key added here is a new
        one (``MA_PORT_ORDER.md`` §3.1's "extra keys only"). This is the multi-agent
        stand-in for the single-agent ``ArcMaskInfo`` gym wrapper, which cannot be
        applied to a PettingZoo ``ParallelEnv``; doing it in ``step`` rather than in a
        wrapper keeps the telemetry inside the env tag, so no caller can construct the
        env without it.
        """
        observations, rewards, terminations, truncations, infos = super().step(actions)
        for agent, info in infos.items():
            info.update(self.arc_info(agent))
        return observations, rewards, terminations, truncations, infos

    def arc_info(self, ac_id):
        """Per-agent arc-mask telemetry for the step just executed."""
        st = self._agent_state.get(ac_id)
        if st is None:
            return {}
        reason = st._last_arc_reason
        return {
            "arcmask_latched": bool(st._last_mask_latched),
            "arcmask_delta_deg": float(st._last_shield_correction_deg),
            "arcmask_vanish": bool(st._last_arc_vanish),
            "arcmask_relatch_flip": bool(st._last_arc_flip),
            "arcmask_fallback": reason == "fallback",
            "arcmask_no_clear": reason == "no_clear",
            "arcmask_escape": reason == "escape",
            "arcmask_sector_return": reason == "sector_return",
            "arcmask_sector_return_impossible": reason == "sector_return_impossible",
            "arcmask_traffic_blocked_frac": float(st._last_traffic_frac),
            "arcmask_traffic_yield": bool(st._last_traffic_yield),
            "arcmask_traffic_miss": bool(st._last_traffic_miss),
            "arcmask_traffic_release": bool(st._last_traffic_release),
            "arcmask_inside_count": int(st._last_inside_count),
        }
