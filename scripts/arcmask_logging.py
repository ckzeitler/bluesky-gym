"""
Training-time logging for the WS-A arc-mask (``WSA_SPEC.md`` §7).

Two pieces, split for the same reason ``scripts/shield_relabel.py`` splits its own:

``ArcMaskInfo``
    A plain ``gymnasium.Wrapper`` copying the env's per-step arc record into
    ``info``. It is a wrapper rather than a ``_get_info`` override because
    ``CLAUDE.md`` fixes ``_get_info``/``_update_metrics`` as the scoring layer --
    keeping the extra keys outside it means the eval path's ``info`` dicts stay
    byte-identical to the ones the shipped metrics produce. ``info`` is also the
    only channel that survives a ``SubprocVecEnv`` process boundary. A no-op on
    envs carrying no arc record, so it is safe to apply unconditionally.

``ArcMaskStatsCallback``
    Shape borrowed from ``competition_metrics_callback.py`` (reads
    ``self.locals["infos"]``, skips quietly when keys are absent); windowing
    borrowed from ``RelabelSAC`` (a ``deque`` of per-step primitive tuples, all
    statistics recomputed from scratch each call, one cumulative counter
    alongside). ``RelabelSAC`` itself cannot host these: it is only instantiated
    behind ``--relabel-executed``, which hard-raises on any env but
    ``shield_shaped``.

Windowed, not cumulative, for the reason TESTING.md's reporting standard exists:
a lifetime running fraction asymptotes and flattens out exactly the trend worth
reading -- whether the policy leans on the mask more or less as it learns.

There is no TensorBoard in this environment. ``logger.record`` lands in
``logs/sac_<tag>/progress.csv``, which ``scripts/plot_training_curves.py``
consumes.
"""
from collections import deque

import numpy as np
import gymnasium as gym
from stable_baselines3.common.callbacks import BaseCallback

# 5000 env steps is ~50 episodes at the 3000 s / af=10 budget -- long enough that
# the latched fraction is not dominated by whichever scenario is running, short
# enough to still show a trend over a 3M-step run. Same value as RELABEL_WINDOW.
ARCMASK_WINDOW = 5000

LATCHED_KEY = "arcmask_latched"
DELTA_KEY = "arcmask_delta_deg"
VANISH_KEY = "arcmask_vanish"
FLIP_KEY = "arcmask_relatch_flip"
FALLBACK_KEY = "arcmask_fallback"
NO_CLEAR_KEY = "arcmask_no_clear"
ESCAPE_KEY = "arcmask_escape"
SECTOR_RETURN_KEY = "arcmask_sector_return"
SECTOR_IMPOSSIBLE_KEY = "arcmask_sector_return_impossible"
# WSA_SPEC §2c.8
TRAFFIC_FRAC_KEY = "arcmask_traffic_blocked_frac"
TRAFFIC_YIELD_KEY = "arcmask_traffic_yield"
TRAFFIC_MISS_KEY = "arcmask_traffic_miss"
# THREEARM_HULL_YIELD.md Arm B / GEOM_POHULL.md
TRAFFIC_TIER_KEY = "arcmask_traffic_tier"          # chosen D_t in NM, or None on release
TRAFFIC_RELEASE_KEY = "arcmask_traffic_release"    # terminal tier reached
INSIDE_COUNT_KEY = "arcmask_inside_count"          # how many hulls contain own position
# GEODESIC_SHAPING.md §3. Absent on every env but the geodesic one, where they record
# which of the two pinned fallbacks the potential took on this step.
GEO_FALLBACK_KEY = "geo_fallback"        # no node visible -> visibility test dropped
GEO_UNREACHABLE_KEY = "geo_unreachable"  # no finite-cost candidate -> euclidean step
GEO_DEEP_KEY = "geo_fallback_deep"       # requery after projection still saw no node
GEO_SEALED_KEY = "geo_sealed"            # decision taken inside a sealed pocket (v3)
# GEODESIC_V5_FLOOR.md §2: the decision was taken from a cell the field does not cover.
# Under v4 that means inside a hull or outside the sector; under v5 it also means inside
# the sub-C_FLOOR band, which is legal airspace the floor removed. The band is where the
# potential is served by the nearest-flyable fallback and where its only discontinuities
# live, so its residence is the floor's exposure and has to be visible during training,
# not reconstructed afterwards.
GEO_OFFDOMAIN_KEY = "geo_offdomain"


class ArcMaskInfo(gym.Wrapper):
    """Surface ``CompetitionEnvArcMask``'s per-step record in ``info``."""

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        env = self.env.unwrapped
        if hasattr(env, "_last_mask_latched"):
            info[LATCHED_KEY] = bool(env._last_mask_latched)
            info[DELTA_KEY] = float(getattr(env, "_last_shield_correction_deg", 0.0))
            info[VANISH_KEY] = bool(getattr(env, "_last_arc_vanish", False))
            info[FLIP_KEY] = bool(getattr(env, "_last_arc_flip", False))
            # `_last_arc_reason`, not `_arc_reason`: by the time `step()` returns,
            # `_arc_reason` describes the interval set the *next* action will consume.
            # Reading it here would report every fallback one step late.
            reason = getattr(env, "_last_arc_reason", None)
            info[FALLBACK_KEY] = reason == "fallback"
            info[NO_CLEAR_KEY] = reason == "no_clear"
            info[ESCAPE_KEY] = reason == "escape"
            info[SECTOR_RETURN_KEY] = reason == "sector_return"
            info[SECTOR_IMPOSSIBLE_KEY] = reason == "sector_return_impossible"
            # §2c.8. Zero on the `arcmask_shaped` tag (traffic mask off), which is
            # correct rather than missing: no traffic probe was ever blocked.
            info[TRAFFIC_FRAC_KEY] = float(getattr(env, "_last_traffic_frac", 0.0))
            info[TRAFFIC_YIELD_KEY] = bool(getattr(env, "_last_traffic_yield", False))
            info[TRAFFIC_MISS_KEY] = bool(getattr(env, "_last_traffic_miss", False))
            # THREEARM Arm B. `None` on every step that did not take a numeric tier
            # (including all-or-nothing arms, where a yield is always a full release)
            # -- the callback averages over numeric tiers only, because a full
            # release has no D_t and a sentinel would corrupt the mean.
            info[TRAFFIC_TIER_KEY] = getattr(env, "_last_traffic_tier", None)
            info[TRAFFIC_RELEASE_KEY] = bool(getattr(env, "_last_traffic_release", False))
            # GEOM_POHULL.md's multi_hull_inside_frac source.
            info[INSIDE_COUNT_KEY] = int(getattr(env, "_last_inside_count", 0))
            # GEODESIC_SHAPING.md §3's two counters. False on every non-geodesic
            # arc-mask tag, which is correct rather than missing: those envs have no
            # graph and their potential never falls back.
            info[GEO_FALLBACK_KEY] = bool(getattr(env, "_last_geo_fallback", False))
            info[GEO_UNREACHABLE_KEY] = bool(getattr(env, "_last_geo_unreachable", False))
            info[GEO_DEEP_KEY] = bool(getattr(env, "_last_geo_fallback_deep", False))
            info[GEO_SEALED_KEY] = bool(getattr(env, "_last_geo_sealed", False))
            info[GEO_OFFDOMAIN_KEY] = bool(getattr(env, "_last_geo_offdomain", False))
        return obs, reward, terminated, truncated, info


class ArcMaskStatsCallback(BaseCallback):
    """Windowed ``arcmask/*`` counters, recorded every step alongside SB3's own."""

    def __init__(self, window=ARCMASK_WINDOW, verbose=0):
        super().__init__(verbose)
        self._total = 0
        self._traffic_miss = 0
        self._window = deque(maxlen=window)

    def _on_step(self):
        for info in self.locals.get("infos", []) or []:
            if LATCHED_KEY not in info:
                continue          # not an arc-mask env, or the wrapper is missing
            self._total += 1
            self._window.append((
                bool(info[LATCHED_KEY]),
                float(info.get(DELTA_KEY, 0.0)),
                bool(info.get(VANISH_KEY, False)),
                bool(info.get(FLIP_KEY, False)),
                bool(info.get(FALLBACK_KEY, False)),
                bool(info.get(NO_CLEAR_KEY, False)),
                bool(info.get(ESCAPE_KEY, False)),
                bool(info.get(SECTOR_RETURN_KEY, False)),
                bool(info.get(SECTOR_IMPOSSIBLE_KEY, False)),
                float(info.get(TRAFFIC_FRAC_KEY, 0.0)),
                bool(info.get(TRAFFIC_YIELD_KEY, False)),
                info.get(TRAFFIC_TIER_KEY, None),
                bool(info.get(TRAFFIC_RELEASE_KEY, False)),
                int(info.get(INSIDE_COUNT_KEY, 0)),
                bool(info.get(GEO_FALLBACK_KEY, False)),
                bool(info.get(GEO_UNREACHABLE_KEY, False)),
                bool(info.get(GEO_DEEP_KEY, False)),
                bool(info.get(GEO_SEALED_KEY, False)),
                bool(info.get(GEO_OFFDOMAIN_KEY, False)),
            ))
            self._traffic_miss += int(bool(info.get(TRAFFIC_MISS_KEY, False)))
        self._record()
        return True

    def _record(self):
        if not self._window:
            return
        latched = np.array([w[0] for w in self._window])
        delta = np.array([w[1] for w in self._window])
        n_latched = int(latched.sum())
        self.logger.record("arcmask/steps_total", self._total)
        self.logger.record("arcmask/latched_frac", float(latched.mean()))
        # Mean over latched steps only: averaging in the zeros would hide how large
        # a remap the policy is actually being handed when the mask does bind.
        self.logger.record("arcmask/mean_delta_latched",
                           float(delta[latched].mean()) if n_latched else 0.0)
        self.logger.record("arcmask/vanish_count",
                           float(np.array([w[2] for w in self._window]).sum()))
        self.logger.record("arcmask/relatch_flips",
                           float(np.array([w[3] for w in self._window]).sum()))
        self.logger.record("arcmask/fallback_frac",
                           float(np.array([w[4] for w in self._window]).mean()))
        self.logger.record("arcmask/no_clear_frac",
                           float(np.array([w[5] for w in self._window]).mean()))
        # Added alongside §7's six: the shortest-way-out recovery is a distinct state
        # from "nothing is clear and nothing can be done", and conflating them would
        # hide whether the recovery is firing at all.
        self.logger.record("arcmask/escape_frac",
                           float(np.array([w[6] for w in self._window]).mean()))
        self.logger.record("arcmask/sector_return_frac",
                           float(np.array([w[7] for w in self._window]).mean()))
        # §2b.4 says this is unreachable except by a bug. Logged so a nonzero value is
        # visible in the training CSV rather than only in a diagnostic nobody re-ran.
        self.logger.record("arcmask/sector_return_impossible_frac",
                           float(np.array([w[8] for w in self._window]).mean()))
        # §2c.8. The first two are windowed like everything else above; the miss
        # count is cumulative by specification -- a windowed fraction of an event
        # this rare is almost all zeros and reads as a flat line.
        self.logger.record("arcmask/traffic_blocked_frac",
                           float(np.array([w[9] for w in self._window]).mean()))
        self.logger.record("arcmask/traffic_yield_frac",
                           float(np.array([w[10] for w in self._window]).mean()))
        self.logger.record("arcmask/traffic_mask_miss", self._traffic_miss)
        # THREEARM Arm B's two new channels, windowed on the same terms.
        # `traffic_yield_frac` above keeps its exact baseline trigger (the 5.5 joint
        # mask came up empty) regardless of which tier ends up governing, so these
        # two decompose it rather than redefining it.
        tiers = [w[11] for w in self._window if w[11] is not None]
        self.logger.record("arcmask/traffic_yield_tier_mean",
                           float(np.mean(tiers)) if tiers else float("nan"))
        self.logger.record("arcmask/traffic_release_frac",
                           float(np.array([w[12] for w in self._window]).mean()))
        # GEOM_POHULL.md: share of steps inside >= 2 hulls at once. Structurally
        # possible on cluster geometry too (two clusters' hulls may overlap even
        # though their polygons do not), so it is measured on every arm.
        inside = np.array([w[13] for w in self._window])
        self.logger.record("arcmask/inside_hull_frac", float((inside >= 1).mean()))
        self.logger.record("arcmask/multi_hull_inside_frac", float((inside >= 2).mean()))
        # GEODESIC_SHAPING.md §3, windowed on the same terms as everything above. Flat
        # zero on the euclidean tags; on the geodesic tag a rise in either is the
        # signal that the potential is spending time outside its graph.
        self.logger.record("geo/fallback_frac",
                           float(np.array([w[14] for w in self._window]).mean()))
        self.logger.record("geo/unreachable_frac",
                           float(np.array([w[15] for w in self._window]).mean()))
        # §3's deep fallback. Pinned as "expect 0"; logged so a nonzero value shows up
        # in the training CSV rather than only in a diagnostic nobody re-ran.
        self.logger.record("geo/fallback_deep_frac",
                           float(np.array([w[16] for w in self._window]).mean()))
        # GEODESIC_V3_SEALED.md §3.6. Flat zero on every tag but v3, where a rise means
        # the policy is spending more time in pockets the geometry calls escapeless.
        self.logger.record("geo/sealed_frac",
                           float(np.array([w[17] for w in self._window]).mean()))
        # GEODESIC_V5_FLOOR.md §2. Zero-by-construction on no tag: even v4 can sit inside
        # a hull. What v5 adds is the 0.5 NM band, so a rise here against the geo4 run is
        # the floor's cost, measured rather than assumed.
        self.logger.record("geo/offdomain_frac",
                           float(np.array([w[18] for w in self._window]).mean()))
