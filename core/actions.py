"""
All logic related to translating normalized actions into BlueSky commands.
Functions here are reused within gym and zoo environments.

Discrete actions are considered symmetric, the resolution defined through n_discrete
will be mirrored around 0 and equally distributed over the interval [0,|1|]
"""

import warnings

import numpy as np
import bluesky as bs
from gymnasium import spaces

from core.tools import kwikqdrdist

MpS2Kt = 1.94384


def _bound_angle(angle_deg):
    return ((angle_deg + 180) % 360) - 180


def _finite_or_warn(value, ac_id, what):
    """Guard against handing BlueSky's stack a non-finite command value.

    A NaN/inf here (observed once in ~5M SA-SAC training env-steps, traced to
    an occasional non-finite SAC actor output late in training when the
    critic/actor losses are still large and unconverged -- see ALGO_SAC.md
    §6 traps) reaches ``bs.stack.stack`` as the literal string "nan"/"inf",
    which BlueSky's command parser rejects with an ``ArgumentError`` it logs
    and swallows -- harmless to the run (the command is just dropped and the
    aircraft holds its previous command), but silent and untraced before this
    guard. Catch it at the boundary instead: warn once with the offending
    value so a real recurrence is visible, and let the caller skip the command.
    """
    if np.isfinite(value):
        return True
    warnings.warn(f"non-finite {what} command for {ac_id!r}: {value!r} -- "
                   "skipping (holding previous command).", RuntimeWarning, stacklevel=3)
    return False


def fmt_hdg(value):
    """Format a heading for a BlueSky stack command string.

    BlueSky validates the numeric branch of ``txt2hdg`` with

        txt.upper().replace("T","").replace("M","").replace(".","").replace("-","").isdigit()

    which **rejects scientific notation** -- the ``e`` fails ``isdigit()``. Python renders any
    ``|x| < 1e-4`` that way, so a plain ``f"HDG {ac_id} {hdg}"`` produced an unparseable command
    for near-north headings: ``txt2hdg`` fell through to its airport/navaid/aircraft-lookup
    branch and raised ``ArgumentError``, which BlueSky caught, logged, and swallowed. The command
    was dropped and the aircraft silently held its previous heading.

    Observed twice: once in ~5M steps of the ALGO_SAC runs (misattributed there to a non-finite
    actor output -- see the correction note in ``ALGO_SAC.md`` §6) and again at ~481k steps of
    ``shieldhull_persist1_relabel_seed0``, that second time with zero ``_finite_or_warn``
    warnings in the log, which is what proved the value was finite and the original diagnosis
    wrong. For ``hdg ~ U[-180, 180)`` the rate is ``P(|hdg| < 1e-4) = 5.6e-7`` per step -- ~2.8
    expected events per 5M steps, matching both observations.

    Fixed-point output is unconditionally parseable. Six decimals is ~1e-6 deg, far below any
    physically meaningful heading resolution (turn rate here is ~1.75 deg/s), so this is a
    formatting change only. ``_finite_or_warn`` remains the guard for NaN/inf, which this does
    not and cannot replace: ``f"{float('nan'):.6f}"`` is still ``"nan"``.

    ``SpeedAction`` stacks through the same style of parser but is deliberately left alone:
    speeds here are ~290 kt and never approach the scientific-notation threshold.
    """
    return f"{value:.6f}"


def _discrete_to_float(action, n_discrete):
    """Map a Discrete(2*n+1) index to a float in [-1, 1]. Index n → 0.0."""
    return (int(action) - n_discrete) / n_discrete


def combine_action_spaces(action_classes):
    """Merge a list of action classes into a single flat action space.

    All continuous → Box(-1, 1, shape=(N,)).
    All discrete   → MultiDiscrete([n1, n2, ...]).
    Mixed          → raises ValueError.
    """
    individual = [a.space() for a in action_classes]
    types = {type(s) for s in individual}
    if types == {spaces.Box}:
        n = sum(s.shape[0] for s in individual)
        return spaces.Box(-1.0, 1.0, shape=(n,), dtype=np.float64)
    if types == {spaces.Discrete}:
        return spaces.MultiDiscrete([s.n for s in individual])
    raise ValueError(
        "combine_action_spaces requires all-continuous or all-discrete action classes, "
        f"got {[type(s).__name__ for s in individual]}"
    )


class HeadingAction:
    """
    Relative heading change action.

    The action is a normalized value in [-1, 1] (continuous) or a Discrete
    index (discrete). The ownship heading is queried from the current BlueSky
    simulation state and the delta ``action * d_heading`` is applied.

    Parameters
    ----------
    d_heading : float
        Maximum heading change in degrees (maps action ±1 to ±d_heading°).
    n_discrete : int or None
        None → continuous Box space. Integer N → Discrete(2*N+1) space where
        index N is always the zero/no-change action.
    """

    def __init__(self, d_heading, n_discrete=None):
        self.d_heading = d_heading
        self.n_discrete = n_discrete

    def space(self):
        if self.n_discrete is None:
            return spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float64)
        return spaces.Discrete(2 * self.n_discrete + 1)

    def execute(self, ac_id, action):
        if self.n_discrete is not None:
            action = _discrete_to_float(action, self.n_discrete)
        ac_idx = bs.traf.id2idx(ac_id)
        new_hdg = _bound_angle(bs.traf.hdg[ac_idx] + float(action) * self.d_heading)
        if not _finite_or_warn(new_hdg, ac_id, "HeadingAction heading"):
            return
        bs.stack.stack(f"HDG {ac_id} {fmt_hdg(new_hdg)}")


class GoalRelativeHeadingAction:
    """
    Goal-relative (absolute) heading action — W1 in ``IMPROVEMENT_PLAN.md``.

    Unlike ``HeadingAction`` (a delta on the *current* heading, which makes
    exploration noise integrate into a random walk across steps), this class
    commands a heading relative to the current bearing *to the goal*:
    ``HDG = qdr(ac, goal) + action * d_heading``. The zero action always means
    "fly straight at the goal" rather than "keep doing whatever you were doing",
    so ``d_heading`` here is the maximum *deviation from direct track*, not a
    per-step turn rate — the bank-rate argument for keeping it at 45 degrees
    (see ``CLAUDE.md``) does not apply to this parameterisation.

    ``execute()`` needs the goal position, which is env/episode state, not
    action-class state. ``set_target`` is called once per ``reset()`` by the
    owning env so this class stays free of env references otherwise.

    Parameters
    ----------
    d_heading : float
        Maximum deviation from the direct-to-goal bearing, in degrees (maps
        action +-1 to +-d_heading deg either side of the goal bearing).
    n_discrete : int or None
        None -> continuous Box space. Integer N -> Discrete(2*N+1) space where
        index N is always the zero/direct-to-goal action.
    """

    def __init__(self, d_heading, n_discrete=None):
        self.d_heading = d_heading
        self.n_discrete = n_discrete
        self._goal_lat = None
        self._goal_lon = None

    def set_target(self, lat, lon):
        self._goal_lat = lat
        self._goal_lon = lon

    def space(self):
        if self.n_discrete is None:
            return spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float64)
        return spaces.Discrete(2 * self.n_discrete + 1)

    def execute(self, ac_id, action):
        if self._goal_lat is None:
            raise RuntimeError("GoalRelativeHeadingAction.set_target() must be called "
                                "(e.g. from the env's reset()) before execute()")
        if self.n_discrete is not None:
            action = _discrete_to_float(action, self.n_discrete)
        ac_idx = bs.traf.id2idx(ac_id)
        qdr, _ = kwikqdrdist(bs.traf.lat[ac_idx], bs.traf.lon[ac_idx],
                              self._goal_lat, self._goal_lon)
        new_hdg = _bound_angle(qdr + float(action) * self.d_heading)
        if not _finite_or_warn(new_hdg, ac_id, "GoalRelativeHeadingAction heading"):
            return
        bs.stack.stack(f"HDG {ac_id} {fmt_hdg(new_hdg)}")


class SpeedAction:
    """
    Relative airspeed change action.

    The action is a normalized value in [-1, 1] (continuous) or a Discrete
    index (discrete). The ownship CAS is queried from the current BlueSky
    simulation state and ``action * d_speed`` (m/s) is added before issuing
    a SPD command in knots.

    Parameters
    ----------
    d_speed : float
        Maximum speed change in knots (maps action ±1 to ±d_speed kts).
    n_discrete : int or None
        None → continuous Box space. Integer N → Discrete(2*N+1) space.
    """

    def __init__(self, d_speed, n_discrete=None):
        self.d_speed = d_speed
        self.n_discrete = n_discrete

    def space(self):
        if self.n_discrete is None:
            return spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float64)
        return spaces.Discrete(2 * self.n_discrete + 1)

    def execute(self, ac_id, action):
        if self.n_discrete is not None:
            action = _discrete_to_float(action, self.n_discrete)
        ac_idx = bs.traf.id2idx(ac_id)
        new_spd = (bs.traf.cas[ac_idx] + float(action) * self.d_speed / MpS2Kt) * MpS2Kt
        if not _finite_or_warn(new_spd, ac_id, "SpeedAction speed"):
            return
        bs.stack.stack(f"SPD {ac_id} {new_spd}")


class VerticalSpeedAction:
    """
    Vertical speed action (climb/descend).

    The action is a normalized value in [-1, 1] (continuous) or a Discrete
    index (discrete). Positive action → climb, negative → descend.

    BlueSky's autopilot (autopilot.py) replaces any selvs with |selvs| ≤ 0.1 m/s
    with vsdef (1500 fpm ≈ 7.62 m/s), causing spurious full-rate climbs for
    near-zero actions. For actions below this threshold we command level flight
    explicitly by setting selalt = current altitude, so the autopilot sees zero
    altitude error regardless of which vs it applies internally. Above the
    threshold, selalt is set proportionally (current_alt + vs * SELALT_HORIZON)
    so it is always far enough away to not be captured mid-episode.

    Parameters
    ----------
    vs_scale : float
        Vertical speed scale in m/s (maps action ±1 to ±vs_scale m/s).
    n_discrete : int or None
        None → continuous Box space. Integer N → Discrete(2*N+1) space.
    """

    # BlueSky autopilot.py line 361: selvs below this threshold is replaced by vsdef
    _BS_SELVS_THRESHOLD = 0.1  # m/s
    SELALT_HORIZON = 3600  # seconds — far enough to never be captured mid-episode

    def __init__(self, vs_scale, n_discrete=None):
        self.vs_scale = vs_scale
        self.n_discrete = n_discrete

    def space(self):
        if self.n_discrete is None:
            return spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float64)
        return spaces.Discrete(2 * self.n_discrete + 1)

    def execute(self, ac_id, action):
        if self.n_discrete is not None:
            action = _discrete_to_float(action, self.n_discrete)
        ac_idx = bs.traf.id2idx(ac_id)
        vs = float(action) * self.vs_scale
        if abs(vs) <= self._BS_SELVS_THRESHOLD:
            # Level flight: selalt = current altitude so the autopilot sees
            # zero error even though it will apply vsdef internally.
            bs.traf.selalt[ac_idx] = bs.traf.alt[ac_idx]
            bs.traf.selvs[ac_idx] = 0.0
        else:
            target_alt = max(0.0, bs.traf.alt[ac_idx] + vs * self.SELALT_HORIZON)
            bs.traf.selalt[ac_idx] = target_alt
            bs.traf.selvs[ac_idx] = vs


class AltitudeAction:
    """
    Relative altitude change action.

    The action is a normalized value in [-1, 1] (continuous) or a Discrete
    index (discrete). The ownship altitude is queried from the current BlueSky
    simulation state and ``action * d_altitude`` is added to get the new target
    altitude. BlueSky's autopilot then climbs/descends to that target at its
    default vertical speed (vsdef ≈ 7.62 m/s / 1500 fpm).

    This is the vertical analogue of HeadingAction: it commands where the
    aircraft should go rather than how fast it should be moving.

    Parameters
    ----------
    d_altitude : float
        Maximum altitude change in metres (maps action ±1 to ±d_altitude m).
    n_discrete : int or None
        None → continuous Box space. Integer N → Discrete(2*N+1) space.
    """

    def __init__(self, d_altitude, n_discrete=None):
        self.d_altitude = d_altitude
        self.n_discrete = n_discrete

    def space(self):
        if self.n_discrete is None:
            return spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float64)
        return spaces.Discrete(2 * self.n_discrete + 1)

    def execute(self, ac_id, action):
        if self.n_discrete is not None:
            action = _discrete_to_float(action, self.n_discrete)
        ac_idx = bs.traf.id2idx(ac_id)
        target_alt = bs.traf.alt[ac_idx] + float(action) * self.d_altitude
        # selvs = 0 intentionally triggers BlueSky's vsdef (1500 fpm) so the
        # aircraft climbs/descends at a sensible rate to reach the new target.
        bs.traf.selalt[ac_idx] = max(0.0, target_alt)
        bs.traf.selvs[ac_idx] = 0.0


# ---------------------------------------------------------------------------
# Rate action stubs — needed for safe RL / control barrier function
# applications where the derivative of the state is commanded.
# execute() raises NotImplementedError until the BlueSky command mapping
# is confirmed.
# ---------------------------------------------------------------------------

class HeadingRateAction:
    """
    Heading rate-of-change action (placeholder).

    Parameters
    ----------
    d_heading_rate : float
        Maximum heading rate in deg/s (maps action ±1 to ±d_heading_rate°/s).
    n_discrete : int or None
        None → continuous Box space. Integer N → Discrete(2*N+1) space.
    """

    def __init__(self, d_heading_rate, n_discrete=None):
        self.d_heading_rate = d_heading_rate
        self.n_discrete = n_discrete

    def space(self):
        if self.n_discrete is None:
            return spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float64)
        return spaces.Discrete(2 * self.n_discrete + 1)

    def execute(self, ac_id, action):
        raise NotImplementedError(
            "HeadingRateAction.execute() is not yet implemented — "
            "BlueSky heading-rate command mapping needs to be confirmed."
        )


class AccelerationAction:
    """
    Longitudinal acceleration action (placeholder).

    Parameters
    ----------
    d_accel : float
        Maximum acceleration in m/s² (maps action ±1 to ±d_accel m/s²).
    n_discrete : int or None
        None → continuous Box space. Integer N → Discrete(2*N+1) space.
    """

    def __init__(self, d_accel, n_discrete=None):
        self.d_accel = d_accel
        self.n_discrete = n_discrete

    def space(self):
        if self.n_discrete is None:
            return spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float64)
        return spaces.Discrete(2 * self.n_discrete + 1)

    def execute(self, ac_id, action):
        raise NotImplementedError(
            "AccelerationAction.execute() is not yet implemented — "
            "BlueSky longitudinal acceleration command mapping needs to be confirmed."
        )


class VerticalAccelerationAction:
    """
    Vertical acceleration action (placeholder).

    Parameters
    ----------
    d_vert_accel : float
        Maximum vertical acceleration in m/s² (maps action ±1 to ±d_vert_accel m/s²).
    n_discrete : int or None
        None → continuous Box space. Integer N → Discrete(2*N+1) space.
    """

    def __init__(self, d_vert_accel, n_discrete=None):
        self.d_vert_accel = d_vert_accel
        self.n_discrete = n_discrete

    def space(self):
        if self.n_discrete is None:
            return spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float64)
        return spaces.Discrete(2 * self.n_discrete + 1)

    def execute(self, ac_id, action):
        raise NotImplementedError(
            "VerticalAccelerationAction.execute() is not yet implemented — "
            "BlueSky vertical acceleration command mapping needs to be confirmed."
        )
