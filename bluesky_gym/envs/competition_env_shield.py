"""
W3 (``IMPROVEMENT_PLAN.md``): safety-shielded single-agent env.

Overrides ``_get_action`` (one of the three sanctioned hooks, per
``CLAUDE.md``): the commanded heading is computed exactly as
``HeadingAction`` would, then passed through ``core.safety_filter.SafetyFilter``
before being issued. Speed is untouched (delegates to the unchanged
``SpeedAction``) and the filter never reacts to traffic or the goal --
only to static obstacle/sector geometry, so the RL policy still owns all
goal-seeking and intruder-avoidance behaviour. An unshielded ablation is just
``CompetitionEnvShaped`` at the same config (already the anchor) -- no
separate class needed to isolate the shield's contribution.

Also overrides ``_get_reward`` to add a shield-correction penalty. Without it,
a policy that repeatedly commands headings the shield has to override pays no
training cost: the shield keeps scored ``time_in_restricted_area`` at exactly
0 by design, so the reward -- which only reads the scored metrics' deltas --
never sees the behaviour and has no gradient against it. Confirmed via traced
episodes (``shield-escape-fix-reward-gap`` memory): a policy can cycle
"shield forces a clear heading -> policy immediately commands back toward the
same obstacle" for an entire 3000s episode, never entering the true polygon
and never being penalised, while never making net progress to the goal
either. The correction-magnitude penalty gives the reward a continuous signal
for exactly this, independent of which case triggered it (single obstacle,
overlap seam, or sector boundary).
"""
import numpy as np
import bluesky as bs

from core.actions import _bound_angle, _finite_or_warn, fmt_hdg
from core.rendering import draw_dashed_polygon, HULL_AMBER
from core.safety_filter import SafetyFilter, NM2M
from bluesky_gym.envs.common import functions as fn
from bluesky_gym.envs.competition_env_shaped import CompetitionEnvShaped


def _safe_action_value(value):
    """0.0 for a non-finite action component.

    Only reached when the actor emits a non-finite output (``_finite_or_warn``);
    the command is dropped by BlueSky's parser either way, and 0.0 -- "no change
    commanded" -- is the closest representable truth. Cheap insurance that
    nothing non-finite reaches the replay buffer.
    """
    return float(value) if np.isfinite(value) else 0.0


class CompetitionEnvShield(CompetitionEnvShaped):
    """Base observation + shaped reward + a static-geometry safety shield on heading."""

    def __init__(self, *args, shield_tau_s=30.0, shield_margin_nm=None,
                 shield_margin_factor=1.5, shield_correction_penalty=-0.5,
                 shield_wall_follow_weight=0.5, shield_escape_persist_steps=10, **kwargs):
        super().__init__(*args, **kwargs)
        if shield_margin_nm is None:
            # Auto-size the buffer to the worst-case per-decision travel distance
            # (turn-rate limits mean a commanded evasive heading often doesn't
            # complete within one decision window -- CLAUDE.md's outstanding-
            # command note -- so treat a full step as reachable) rather than a
            # fixed constant that silently under-covers at larger
            # action_frequency values (e.g. af=20 doubles the per-step distance
            # a margin tuned for af=10 was never sized for).
            step_dist_nm = self.ac_spd * self.action_frequency / NM2M
            shield_margin_nm = max(1.0, shield_margin_factor * step_dist_nm)
        self._shield = SafetyFilter(tau_s=shield_tau_s, margin_nm=shield_margin_nm,
                                    wall_follow_weight=shield_wall_follow_weight,
                                    escape_persist_steps=shield_escape_persist_steps)
        # -0.5 is a first guess, not a validated value (see reward-sweep-safety-
        # backfires memory: cranking a safety-adjacent penalty too hard previously
        # made loitering *worse*, not better, by out-weighing the goal-reaching
        # pull -- exactly the failure this is meant to fix). Watch goal_pct and
        # this penalty's own windowed training metric together during training.
        self.shield_correction_penalty = shield_correction_penalty
        self._reset_shield_event()

    def _reset_shield_event(self):
        """Clear the per-step record of what the shield did.

        ``_last_shield_correction_deg`` is the **unsigned** magnitude and is the
        only one of these that feeds ``_get_reward`` -- it must stay unsigned,
        or the correction penalty would reward one turn direction and punish
        the other. The signed delta and the executed action exist for the
        training loop and (later) the observation, never for the reward.
        """
        self._last_shield_correction_deg = 0.0        # unsigned; reward reads this one
        self._last_shield_correction_signed_deg = 0.0  # WS-B item 2 / logging
        self._last_shield_engaged = False
        # Which SafetyFilter case fired (see its filter_heading). "hold" is the
        # one that matters for the relabel: the executed heading was computed at
        # an earlier step from an earlier position, so unlike every other branch
        # it is not a function of the state the critic is shown.
        self._last_shield_branch = "none"
        # Executed action in *action-space* units, i.e. what HeadingAction would
        # have had to be handed to produce the heading actually flown. With no
        # action yet issued the honest value is "no change commanded".
        self._last_executed_action = np.zeros(2, dtype=np.float64)
        self._last_executed_hdg_action_raw = 0.0      # pre-clip, to measure clip depth

    def reset(self, *args, **kwargs):
        obs, info = super().reset(*args, **kwargs)
        self._shield.reset(self.scenario)
        self._reset_shield_event()
        return obs, info

    def _get_action(self, ac_id, action):
        ac_idx = bs.traf.id2idx(ac_id)
        hdg_now = bs.traf.hdg[ac_idx]      # decision-time heading, the base for both deltas
        cand_hdg = _bound_angle(hdg_now + float(action[0]) * self.d_heading)
        # SafetyFilter.filter_heading's every fallback path returns cand_hdg
        # unchanged when no clear probe is found, so a non-finite cand_hdg would
        # otherwise reach bs.stack.stack as the literal string "nan". Guard here
        # rather than inside the filter, which has no reason to know about this
        # failure mode. (ALGO_SAC.md §6 attributed the observed BlueSky
        # ArgumentError to exactly such a non-finite actor output; that was
        # wrong -- the real cause was heading formatting, see core.actions.fmt_hdg.
        # This guard is still the right one for genuine NaN/inf, which fmt_hdg
        # cannot fix.)
        if not _finite_or_warn(cand_hdg, ac_id, "CompetitionEnvShield candidate heading"):
            # No HDG command is issued at all here, so the aircraft flies on
            # its outstanding selhdg and the heading action actually executed is
            # not representable. Record "no change commanded" rather than
            # propagating the non-finite value (observed ~once in 5M steps, see
            # core/actions._finite_or_warn).
            # Zeroing _last_shield_correction_deg here is deliberate and is the
            # pre-existing behaviour: no command was issued, so there is no
            # correction for _get_reward to penalise. Do not "fix" it to carry
            # the previous step's value forward.
            self._reset_shield_event()
            # The speed command *was* issued, so only the heading column is a
            # stand-in here -- unless the actor's whole output went non-finite,
            # in which case SpeedAction drops its command too.
            self._last_executed_action[1] = _safe_action_value(action[1])
            self.speed_action.execute(ac_id, action[1])
            return
        safe_hdg = self._shield.filter_heading(
            bs.traf.lat[ac_idx], bs.traf.lon[ac_idx], bs.traf.tas[ac_idx], cand_hdg)
        signed = _bound_angle(safe_hdg - cand_hdg)
        self._last_shield_branch = self._shield.last_branch
        self._last_shield_correction_deg = abs(signed)
        self._last_shield_correction_signed_deg = signed
        self._last_shield_engaged = abs(signed) > 1e-9
        # Invert HeadingAction: it flies _bound_angle(hdg_now + a * d_heading), so
        # the action equivalent to the executed heading is the minimal signed
        # delta from the decision-time heading, rescaled.
        #
        # Escape headings are not bounded by d_heading, so this lands outside
        # [-1, 1] on a few percent of steps. Recorded **unclipped**, deliberately.
        # There is nothing invalid about an out-of-range action -- the buffer is a
        # plain float array and Box's bounds describe what the actor emits, not
        # what a label may contain. And clipping is the worse of the two errors:
        # SAC's actor is tanh-squashed, so it can never propose |a| > 1, and a
        # clipped label puts a *false* value inside the reachable region, which is
        # exactly where Q accuracy drives policy improvement. An unclipped label
        # is true, and sits at a point the actor cannot reach, so it can only
        # affect the reachable region through function-approximation smoothing.
        # _bound_angle bounds the result to [-4, 4) at d_heading=45, so this is
        # not unbounded.
        exec_hdg_action = float(_bound_angle(safe_hdg - hdg_now) / self.d_heading)
        self._last_executed_hdg_action_raw = exec_hdg_action
        self._last_executed_action = np.array(
            [exec_hdg_action, _safe_action_value(action[1])], dtype=np.float64)
        bs.stack.stack(f"HDG {ac_id} {fmt_hdg(safe_hdg)}")
        self.speed_action.execute(ac_id, action[1])

    def _get_reward(self, ac_id):
        base = super()._get_reward(ac_id)
        return base + self.shield_correction_penalty * (self._last_shield_correction_deg / 180.0)

    def _draw_world(self, canvas):
        # Dashed overlay of the shield's precomputed overlap-cluster convex
        # hulls -- what filter_heading actually reasons about for escape/
        # tangent-routing decisions (see core/safety_filter.py's module
        # docstring), not just the raw per-obstacle fill underneath. Drawn
        # for every cluster, including single-obstacle ones, so a viewer can
        # confirm the hull the shield used for any given obstacle, not only
        # the merged multi-obstacle case.
        super()._draw_world(canvas)
        center = np.array(self.scenario.center)
        for cluster in self._shield._clusters:
            hull = cluster["hull"]
            pts_ll = [fn.nm_to_latlong(center, np.array(p)) for p in hull.exterior.coords[:-1]]
            pts_px = [self.projection.project(lat, lon) for lat, lon in pts_ll]
            draw_dashed_polygon(canvas, pts_px, color=HULL_AMBER, width=2)
