"""WS-B item 1 (``docs/competition/PLAN.md`` §4.1): replay-buffer relabelling.

Under ``CompetitionEnvShield`` the safety filter can replace the policy's
commanded heading before it reaches BlueSky. SAC then stores the *proposed*
action against the *resulting* transition, so every overridden step trains the
critic on an action that was never flown: Q(s, a_proposed) is fitted to the
return of a_executed. The actor is unaffected -- it samples fresh actions and
never reads the buffer's action column -- so this is a **critic-only** defect,
which is why the fix lives entirely at buffer-insert time and touches no SAC
internals.

Two pieces, deliberately split:

``ExecutedActionInfo``
    A plain ``gymnasium.Wrapper`` that copies the env's per-step record of what
    the shield did into ``info``. It exists rather than an override of
    ``_get_info`` because ``CLAUDE.md`` fixes ``_get_info``/``_update_metrics``
    as the scoring layer: keeping the extra keys in a wrapper means the eval
    path's ``info`` dicts are byte-identical to the ones the shipped metrics
    produce, and the "scoring layer untouched" claim stays literally true.
    ``info`` is also the only channel that survives ``SubprocVecEnv``'s process
    boundary, so reading the env attribute directly would not generalise.

``RelabelSAC``
    ``SAC`` with ``_store_transition`` overridden to swap ``buffer_action`` for
    the executed action before insert. Nothing else changes.

**This is a training-loop change, not an env change.** The wrapper adds only
``info`` keys -- observation space, action space, reward and dynamics are all
untouched -- so PLAN.md §2.3's new-env-tag rule does not apply and the eval env
stays exactly the class and parameters it already was. Under WS-A the arc-mask
makes executed == proposed by construction and this whole module becomes a
no-op; it is scaffolding for the current architecture, per §4.

Note on out-of-range labels: an escape heading is not bounded by ``d_heading``,
so on a few percent of steps the executed action falls outside ``Box(-1, 1)``.
It is stored **unclipped** -- see ``CompetitionEnvShield._get_action`` for the
argument (a clipped label is a *false* value inside the region the tanh-squashed
actor can actually reach, which is worse than a true value outside it).
``train/relabel_oor_frac`` logs the rate so the composition is reported rather
than assumed away.
"""
from collections import deque

import numpy as np
import gymnasium as gym
from stable_baselines3 import SAC


# Windowed-statistics length in env steps. 5000 is ~50 episodes at the 3000 s /
# af=10 episode budget -- long enough that the engaged fraction is not dominated
# by which scenario is currently running, short enough to still show a trend
# over a 3M-step run.
RELABEL_WINDOW = 5000

EXECUTED_KEY = "executed_action"
PROPOSED_KEY = "proposed_action"
ENGAGED_KEY = "shield_engaged"
RAW_KEY = "executed_hdg_action_raw"
BRANCH_KEY = "shield_branch"


class ExecutedActionInfo(gym.Wrapper):
    """Surface the shield's per-step record (executed action, engaged flag) in ``info``.

    A no-op on envs that carry no such record, so it is safe to apply
    unconditionally to any env tag.
    """

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        env = self.env.unwrapped
        executed = getattr(env, "_last_executed_action", None)
        if executed is not None:
            info[EXECUTED_KEY] = np.asarray(executed, dtype=np.float64).copy()
            # The action as the wrapper received it, for the paired check in
            # scripts/diag_relabel.py: under Box(-1, 1) this is what SB3 hands
            # the buffer, so logging both sides makes the identity-scaling
            # assumption testable instead of assumed.
            info[PROPOSED_KEY] = np.asarray(action, dtype=np.float64).copy()
            info[ENGAGED_KEY] = bool(getattr(env, "_last_shield_engaged", False))
            info[RAW_KEY] = float(getattr(env, "_last_executed_hdg_action_raw", 0.0))
            info[BRANCH_KEY] = str(getattr(env, "_last_shield_branch", "none"))
        return obs, reward, terminated, truncated, info


class RelabelSAC(SAC):
    """SAC that stores the executed action instead of the proposed one.

    ``_store_transition`` is the single insert point for the replay buffer in
    SB3's off-policy loop, and its ``infos`` argument is the same step's info
    dicts, so the relabel is aligned by construction. Counters are logged so a
    run can be audited after the fact: a relabel rate of zero means the plumbing
    silently broke, which otherwise looks exactly like "the shield never fired".
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Guard the assumption the relabel depends on. SB3 stores the *normalized*
        # action (``policy.scale_action``), which is the identity only when the
        # action space is already [-1, 1]; on any other Box the executed action
        # would be inserted in the wrong units.
        space = self.action_space
        if not (isinstance(space, gym.spaces.Box)
                and np.allclose(space.low, -1.0) and np.allclose(space.high, 1.0)):
            raise ValueError(
                "RelabelSAC requires a Box(-1, 1) action space so that SB3's "
                f"scale_action is the identity; got {space}")
        self._relabel_total = 0
        # Windowed, not cumulative. A lifetime running fraction asymptotes and
        # would flatten out exactly the trend worth reading -- whether the
        # engagement rate falls as the policy learns to stay clear -- which is
        # the failure mode TESTING.md's reporting standard is built around.
        self._relabel_window = deque(maxlen=RELABEL_WINDOW)

    def _store_transition(self, replay_buffer, buffer_action, new_obs, reward, dones, infos):
        buffer_action = np.array(buffer_action, copy=True)
        for i, info in enumerate(infos):
            executed = info.get(EXECUTED_KEY)
            if executed is None:
                continue
            engaged = bool(info.get(ENGAGED_KEY))
            self._relabel_total += 1
            self._relabel_window.append((
                engaged,
                abs(info.get(RAW_KEY, 0.0)) > 1.0,
                float(np.abs(executed[0] - buffer_action[i][0])) if engaged else 0.0,
                info.get(BRANCH_KEY) == "hold",
            ))
            buffer_action[i] = executed
        self._log_relabel_stats()
        super()._store_transition(replay_buffer, buffer_action, new_obs, reward, dones, infos)

    def _log_relabel_stats(self):
        if not self._relabel_window:
            return
        engaged = np.array([w[0] for w in self._relabel_window])
        oor = np.array([w[1] for w in self._relabel_window])
        delta = np.array([w[2] for w in self._relabel_window])
        hold = np.array([w[3] for w in self._relabel_window])
        n_eng = int(engaged.sum())
        self.logger.record("train/relabel_steps_total", self._relabel_total)
        self.logger.record("train/relabel_engaged_frac", float(engaged.mean()))
        self.logger.record("train/relabel_oor_frac", float(oor.mean()))
        # Share of relabelled steps whose executed heading came from the shield's
        # latch rather than from the current state. Those are relabelled to a
        # true-but-state-unpredictable action, so this is the part of the fix
        # whose value is not self-evident -- track it, don't average it away.
        self.logger.record("train/relabel_hold_frac",
                           float(hold[engaged].mean()) if n_eng else 0.0)
        # Mean over engaged steps only: averaging over all steps is dominated by
        # the zeros and hides how large a correction the critic was mislabelled
        # by when the shield did fire.
        self.logger.record("train/relabel_abs_delta_engaged",
                           float(delta[engaged].mean()) if n_eng else 0.0)
