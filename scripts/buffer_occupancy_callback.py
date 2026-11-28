"""
``MA_BUFFER_ORDER.md`` §3: replay-buffer occupancy telemetry — the instrument Reading 4
is read from.

Reading 4 asks whether the three arms' *retention* actually differed. Without this the
arms are distinguishable only by the number on their launch line, and "the arm did
nothing" is indistinguishable from "the arm never engaged".

**What one row is.** Under ``black_death_v3`` every real BlueSky step advances all
``n_agents`` sub-envs together, so SB3 writes exactly **one buffer row per real env
step**, holding all ten agents' transitions in its ``n_envs`` columns. Rows written is
therefore the real-env-step counter, not the SB3 one.

**Resident episodes, twice.** The order derives it as ``rows resident ÷ running mean joint
steps per episode``. That estimator is reported, but it is not the primary number here:
episode length falls as the policy stops loitering, so a ratio against a *moving*
denominator drifts for reasons that have nothing to do with retention. The primary number
is **exact**: the callback records the buffer row index at every episode boundary, and a
circular buffer of capacity ``C`` holds precisely the last ``C`` rows written, so the
distinct episodes resident is the count of episodes whose row interval intersects that
window. Both are written, along with the mean-episode-length series needed to read them.

**Expect ``bufctl``'s curve to climb rather than sit flat.** At a fixed 30,000 rows,
resident episodes = 30,000 / mean length, and mean length falls over training. The order's
"must plateau at ~175" is a late-run statement about a converged episode length; a rising
early curve is the instrument working, not the arm failing to engage.

Run: nothing — imported by ``scripts/train_zoo_sac.py``.
"""
import csv
import os

from stable_baselines3.common.callbacks import BaseCallback

#: The sentinel that marks a reset info carrying a finished episode's summary — the same
#: key `MAMetricsCallback` keys on, so the two CSVs have one row per real episode and
#: their `episode` columns are joinable.
SENTINEL = "final_waypoint_reached"


class BufferOccupancyCallback(BaseCallback):
    """One CSV row per real episode: buffer position, fill, and residency."""

    def __init__(self, csv_path, n_agents, window=20, verbose=0):
        super().__init__(verbose)
        self.csv_path = csv_path
        self.n_agents = n_agents
        self.window = window
        self._episode = 0
        self._env_steps = 0
        #: Row index (== cumulative real env steps) at which each finished episode ended.
        self._bounds = []
        self._fields = None
        os.makedirs(os.path.dirname(os.path.abspath(csv_path)) or ".", exist_ok=True)

    def _on_step(self) -> bool:
        self._env_steps += 1
        infos = self.locals.get("infos") or []
        if sum(1 for i in infos if SENTINEL in i) != self.n_agents:
            return True
        self._episode += 1
        self._bounds.append(self._env_steps)
        self._write(self._row())
        return True

    def _row(self):
        rb = self.model.replay_buffer
        cap = int(rb.buffer_size)
        # **SB3 calls the callback before it stores the step's transition.** In
        # `OffPolicyAlgorithm.collect_rollouts` the order is env.step -> callback.on_step
        # -> `_store_transition`, so `rb.pos` and `rb.full` read here lag the env-step
        # counter by exactly one row. Everything derived below is stated as of *after*
        # this step's row lands -- which is the state every gradient step in the coming
        # interval actually sees -- and the raw `pos`/`full` are logged unmodified beside
        # it, with `pos_lag_ok` asserting the one-row relationship rather than assuming
        # it.
        written = self._env_steps
        resident = min(cap, written)
        full = written >= cap
        window_start = max(0, written - resident)

        # Exact: every episode whose row interval intersects [window_start, written).
        # `self._bounds[k]` is episode k+1's end row, so an episode is resident iff its
        # end row is strictly greater than the window start. The episode just finished is
        # always resident (its final row was written this step), so this is >= 1.
        n_exact = sum(1 for b in self._bounds if b > window_start)

        lengths = self._episode_lengths()
        mean_len_run = written / self._episode
        recent = lengths[-self.window:]
        mean_len_recent = sum(recent) / len(recent)

        return {
            "episode": self._episode,
            "env_steps": self._env_steps,
            "sb3_steps": int(self.num_timesteps),
            "capacity_rows": cap,
            "pos": int(rb.pos),
            "buffer_full_flag": int(bool(rb.full)),
            "pos_lag_ok": int(int(rb.pos) == (written - 1) % cap),
            "full": int(full),
            "rows_written": written,
            "rows_resident": resident,
            "fill_frac": resident / cap if cap else float("nan"),
            "episodes_resident_exact": n_exact,
            # The order's estimator, reported for continuity with §3's wording. The
            # running-mean form is the one §3 specifies; the trailing-window form is
            # added because the denominator moves.
            "episodes_resident_ratio_run": resident / mean_len_run,
            "episodes_resident_ratio_recent": resident / mean_len_recent,
            "mean_joint_steps_per_episode_run": mean_len_run,
            "mean_joint_steps_per_episode_recent": mean_len_recent,
            "episodes_generated": self._episode,
        }

    def _episode_lengths(self):
        prev, out = 0, []
        for b in self._bounds:
            out.append(b - prev)
            prev = b
        return out

    def _write(self, row):
        new = self._fields is None
        if new:
            self._fields = list(row)
        with open(self.csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self._fields, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)
        for k in ("rows_written", "rows_resident", "fill_frac",
                  "episodes_resident_exact", "episodes_resident_ratio_run",
                  "mean_joint_steps_per_episode_recent", "episodes_generated"):
            self.logger.record(f"buffer/{k}", row[k])
