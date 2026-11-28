"""
Live training-time tracker for the competition's scored metrics (goal %, intrusion,
restricted-area, sector-exit, flight time) -- deliberately separate from whatever the
shaped reward happens to be, since the reward can be scaled/shaped arbitrarily and
doesn't by itself tell you which safety dimension is actually improving.

Cost: near zero. ``_update_metrics``/``_get_info`` (CLAUDE.md's fixed scoring layer)
already run every training step regardless; this callback only reads the ``info``
dict SB3 hands it at each episode boundary (the same dict ``Monitor``/``VecMonitor``
already inspect for ``episode``) and keeps a rolling window -- no extra env steps, no
extra checkpoints, no extra eval rollouts.

Caveats, both real and NOT resolved by this callback (see chat -- keep in mind when
reading the curves):
  1. Training rollouts use stochastic actions (SAC samples from its Gaussian; PPO
     samples from its policy distribution). The scored/deployed policy is evaluated
     deterministically (``eval_competition_model.py``'s default). These curves reflect
     the *exploring* policy -- a live training-health signal, not a preview of the
     deterministic eval number.
  2. Training scenarios are drawn from the run's own advancing RNG stream
     (``make_raw_env``'s ``env.reset(seed=seed)``), not the fixed dev-2024/seed-42
     held-out eval sequence. Different scenario distribution -- these curves tell you
     about trend direction, not a number comparable to the eval CSVs.

Logged keys (``train_metrics/*``), rolling window mean over the last ``window``
completed episodes, unconditioned on success (so they're defined even at 0% goal
rate, unlike the report's success-conditioned convention):
    goal_pct, intrusion_events, intrusion_time, restricted_area_events,
    time_in_restricted_area, sector_exit_events, time_outside_sector, flight_time
Plus ``train_metrics/flight_time_success_mean``, success-conditioned, only recorded
once at least ``min_success_for_flight_time`` successful episodes are in the window
(unconditioned flight_time is dominated by the 3000s truncation cost of failed
episodes -- CLAUDE.md's "always condition on success" -- so the raw mean above is
the honest live number, this is the closer-to-report-convention companion).
"""
from collections import deque

from stable_baselines3.common.callbacks import BaseCallback

METRIC_KEYS = [
    "waypoint_reached", "intrusion_events", "intrusion_time",
    "restricted_area_events", "time_in_restricted_area",
    "sector_exit_events", "time_outside_sector", "flight_time",
]


class CompetitionMetricsCallback(BaseCallback):
    """Track a rolling mean of the scored metrics from training-episode ``info`` dicts."""

    def __init__(self, window=100, min_success_for_flight_time=5, verbose=0):
        super().__init__(verbose)
        self.window = window
        self.min_success_for_flight_time = min_success_for_flight_time
        self._buffers = {k: deque(maxlen=window) for k in METRIC_KEYS}

    def _on_step(self) -> bool:
        dones = self.locals.get("dones")
        infos = self.locals.get("infos")
        if dones is None or infos is None:
            return True
        for done, info in zip(dones, infos):
            if not done:
                continue
            # VecEnv auto-reset semantics: infos[i] at the step where dones[i] is True
            # is still the terminal step's info -- the episode's final cumulative
            # metrics, before the next reset overwrites the observation.
            if not all(k in info for k in METRIC_KEYS):
                continue  # non-competition env / wrapper stripped info, skip quietly
            for k in METRIC_KEYS:
                self._buffers[k].append(info[k])
            self._record()
        return True

    def _record(self):
        n = len(self._buffers["waypoint_reached"])
        if n == 0:
            return
        goal_pct = 100.0 * sum(self._buffers["waypoint_reached"]) / n
        self.logger.record("train_metrics/goal_pct", goal_pct)
        self.logger.record("train_metrics/n_episodes_window", n)
        for k in METRIC_KEYS:
            if k == "waypoint_reached":
                continue
            self.logger.record(f"train_metrics/{k}", sum(self._buffers[k]) / n)

        succ_flight = [ft for ft, r in zip(self._buffers["flight_time"],
                                           self._buffers["waypoint_reached"]) if r]
        if len(succ_flight) >= self.min_success_for_flight_time:
            self.logger.record("train_metrics/flight_time_success_mean",
                               sum(succ_flight) / len(succ_flight))
