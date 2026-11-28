"""
``MA_PORT_ORDER.md`` §4.2a: training-time scored metrics for the multi-agent track.

Closes the reporting gap ``ALGO_SAC_MA.md`` §4 flags -- that track has no training-time
scored curve at all -- and it is a *precondition* of the open-ended, user-stopped E2 run:
the stop ruling is made by watching goal %, intrusion, restricted-area and sector metrics
advance, not reward alone (reward is shaped and its scale says nothing about which safety
dimension is improving).

**Why the numbers arrive where they do.** Under the SuperSuit stack
``pettingzoo_env_to_vec_env_v1`` auto-resets the moment the episode ends and hands SB3 the
*reset* infos at the step where ``done`` is True, so the terminal metric dict is gone
before any callback sees it. The env therefore re-emits the finished episode's per-agent
numbers as ``final_*`` keys in those reset infos (see
``CompetitionZooEnvArcMask._episode_summary``); this callback reads them there. Nothing in
the scoring layer moved -- ``_get_info`` still returns exactly the nine scored metrics.

**Units, and the two that are easy to misread.**

* A row is one *real* episode -- one BlueSky scenario, all ``n_agents`` aircraft -- not one
  SB3 sub-env episode. Both step counters are written on every row: ``env_steps`` (real
  decisions, the unit ``T_budget_MA`` must be recorded in) and ``sb3_steps`` (the
  ``n_agents``-inflated number SB3 reports and ``--timesteps`` counts).
* Safety metrics are given twice: ``*_mean`` per aircraft and ``*_total`` summed over the
  agent set. The multi-agent totals are not comparable to single-agent ones -- ten scored
  aircraft, and every A-B intrusion charged to both parties (``CLAUDE.md``).
* ``flight_time`` is reported success-conditioned as well as raw, because a policy that
  never reaches the goal banks the full 3000 s and the raw mean rewards giving up slowly.

The same caveats as the single-agent callback apply and are not fixed by it: these are the
*exploring* policy on *training* scenarios, so they show trend direction, not a number
comparable to a deterministic dev-seed eval.

Run: nothing -- this is imported by ``scripts/train_zoo_sac.py``.
"""
import csv
import os
from collections import deque

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

#: The nine scored metrics, as they arrive (``final_``-prefixed) in the reset infos.
SCORED = ("waypoint_reached", "flight_time", "intrusion_events", "intrusion_time",
          "restricted_area_events", "time_in_restricted_area",
          "sector_exit_events", "time_outside_sector", "total_reward")

#: Per-agent arc-mask and guidance-field rates carried alongside them. Averaged over the
#: agent set; each agent's own rate is already normalised by its own flown length.
RATES = ("latched_frac", "mean_delta_latched", "vanish_frac", "relatch_flip_frac",
         "fallback_frac", "no_clear_frac", "escape_frac", "sector_return_frac",
         "sector_return_impossible_frac", "traffic_blocked_frac", "traffic_yield_frac",
         "traffic_release_frac", "inside_hull_frac", "multi_hull_frac",
         "geo_offdomain_frac", "geo_unreachable_frac", "route_snap_frac",
         "route_degenerate_frac")

#: Counted, not averaged. `unsolvable` and `clean_failure` are the two-class channels
#: (MA_PORT_RESULTS.md Conclusion 6): how many of the ten aircraft had a goal the mask
#: cannot reach, and how many failures cost nothing at all.
COUNTS = ("traffic_miss", "geo_disconnected", "agent_steps", "unsolvable",
          "clean_failure")

SENTINEL = "final_waypoint_reached"


class MAMetricsCallback(BaseCallback):
    """One CSV row per real episode, plus windowed ``train_metrics/*`` for the SB3 log."""

    def __init__(self, csv_path, n_agents, window=20, verbose=0):
        super().__init__(verbose)
        self.csv_path = csv_path
        self.n_agents = n_agents
        self.window = window
        self._episode = 0
        self._env_steps = 0
        self._fields = None
        self._recent = deque(maxlen=window)
        os.makedirs(os.path.dirname(os.path.abspath(csv_path)) or ".", exist_ok=True)

    # ------------------------------------------------------------------ hooks
    def _on_step(self) -> bool:
        # One callback invocation is one real env step: black_death_v3 advances all
        # n_agents sub-envs together, so `num_timesteps` moves by n_agents per call.
        self._env_steps += 1
        infos = self.locals.get("infos") or []
        rows = [i for i in infos if SENTINEL in i]
        if not rows:
            return True
        if len(rows) != self.n_agents:
            # Every agent's summary is emitted in the same reset, so a partial set means
            # the info channel is dropping entries -- report rather than average over a
            # silently truncated agent set.
            if self.verbose:
                print(f"[ma_metrics] episode {self._episode}: {len(rows)}/{self.n_agents} "
                      f"agent summaries present; row skipped")
            return True
        self._episode += 1
        self._write(self._summarise(rows))
        return True

    # ------------------------------------------------------------------ rows
    def _summarise(self, rows):
        def col(name):
            return np.array([float(r.get(f"final_{name}", np.nan)) for r in rows],
                            dtype=np.float64)

        reached = col("waypoint_reached")
        flight = col("flight_time")
        out = {
            "episode": self._episode,
            "env_steps": self._env_steps,
            "sb3_steps": int(self.num_timesteps),
            "n_agents": len(rows),
            "goal_pct": 100.0 * float(reached.mean()),
            "goal_count": int(reached.sum()),
        }
        for k in SCORED:
            if k == "waypoint_reached":
                continue
            v = col(k)
            out[f"{k}_mean"] = float(v.mean())
            out[f"{k}_total"] = float(v.sum())
        succ = flight[reached > 0.5]
        # nan, not 0: "no aircraft reached its goal this episode" is missing data, and a
        # zero there would drag any windowed mean toward a value no episode produced.
        out["flight_time_success_mean"] = float(succ.mean()) if succ.size else float("nan")
        # The competition's three occupancy costs, summed over the agent set. This is the
        # single number the E2 stop ruling is watched on, alongside goal %.
        # Two-class split of the episode, so a curve can be read on the solvable class
        # without a post-hoc join (the tail is scenario-driven, not policy-driven).
        unsolv = col("unsolvable")
        out["episode_unsolvable"] = int(bool(unsolv.sum() > 0))
        failed = reached < 0.5
        out["failures"] = int(failed.sum())
        out["clean_failures"] = int(col("clean_failure").sum())
        out["clean_failure_rate"] = (float(col("clean_failure").sum() / failed.sum())
                                     if failed.sum() else float("nan"))
        out["safety_cost_total"] = (out["intrusion_time_total"]
                                    + out["time_in_restricted_area_total"]
                                    + out["time_outside_sector_total"])
        for k in RATES:
            out[k] = float(np.nanmean(col(k)))
        for k in COUNTS:
            out[k] = float(col(k).sum())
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
        self._recent.append(row)
        self._record()

    def _record(self):
        n = len(self._recent)
        if not n:
            return
        self.logger.record("train_metrics/n_episodes_window", n)
        self.logger.record("train_metrics/env_steps", self._env_steps)
        for k in ("goal_pct", "safety_cost_total", "episode_unsolvable",
                  "clean_failure_rate", "intrusion_time_total",
                  "time_in_restricted_area_total", "time_outside_sector_total",
                  "intrusion_events_total", "restricted_area_events_total",
                  "sector_exit_events_total", "flight_time_mean",
                  "flight_time_success_mean"):
            vals = np.array([r[k] for r in self._recent], dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            if vals.size:
                self.logger.record(f"train_metrics/{k}", float(vals.mean()))
        for k in RATES + ("traffic_miss", "geo_disconnected"):
            vals = np.array([r[k] for r in self._recent], dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            if vals.size:
                self.logger.record(f"arcmask/{k}", float(vals.mean()))
