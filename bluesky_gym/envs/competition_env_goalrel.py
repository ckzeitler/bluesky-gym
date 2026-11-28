"""
W1 (``IMPROVEMENT_PLAN.md``): goal-relative heading action.

Swaps the base ``HeadingAction`` (a delta on the *current* heading — exploration
noise integrates into a random walk, see ``CLAUDE.md``'s std-0.6 analysis) for
``GoalRelativeHeadingAction`` (a delta on the *bearing to the goal* — the zero
action is always "fly straight at the goal", so exploration noise perturbs
around a near-optimal baseline instead of accumulating). Observation and speed
action are unchanged; only the action-space *parameterisation* of heading
differs, layered on top of the shaped reward from Step 1.
"""
from core.actions import GoalRelativeHeadingAction, combine_action_spaces
from bluesky_gym.envs.competition_env_shaped import CompetitionEnvShaped


class CompetitionEnvGoalRelShaped(CompetitionEnvShaped):
    """Base observation + shaped reward + goal-relative heading action."""

    def __init__(self, *args, d_heading=45.0, **kwargs):
        super().__init__(*args, d_heading=d_heading, **kwargs)
        # Replace the delta-heading action with the goal-relative one; the
        # base __init__ already built self.speed_action, which is reused as-is.
        self.heading_action = GoalRelativeHeadingAction(d_heading=d_heading)
        self.action_space = combine_action_spaces([self.heading_action, self.speed_action])

    def reset(self, *args, **kwargs):
        obs, info = super().reset(*args, **kwargs)
        self.heading_action.set_target(self.goal_lat, self.goal_lon)
        return obs, info
