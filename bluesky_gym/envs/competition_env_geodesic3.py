"""
GEODESIC_V3_SEALED.md: the geodesic arm with sealed-pocket interiors repaired.

`CompetitionEnvArcMaskGeo` (v2) fixed the ring sinkhole but left one euclidean trap
standing, quarantined to sealed interiors. A **sealed region** is a mask-flyable pocket
the routing geometry declares goal-unreachable at 2.4 NM clearance: every node visible
from inside carries infinite Dijkstra cost, so fallback B serves plain euclidean -- and
euclidean points *deeper in*. Measured over the v2 validation, 128 of 146 sealed boundary
pairs read shorter on the sealed side (mean step 36 NM, max 190 NM), so the reward paid
the agent to enter a region it had already declared escapeless, and a timeout inside
banked the entry payment. The Step-0 join found this biting in flight: 6 of the 74
`wsa_geo2` evaluation failures sit inside or at the mouth of a sealed region, under both
the final model and its 500k checkpoint.

This subclass replaces those interior values with **mouth-value-plus-escape-distance**:
at `reset()` the sealed components are found, each component's mouth cells are seeded with
the adjacent non-sealed v2 value plus the step across, and a multi-source Dijkstra fills
the interior. The gradient inside a pocket therefore points out through its cheapest mouth
by construction, since values increase with distance from the seeds.

**The change is quarantined.** The only runtime difference is a table lookup for points
whose grid cell is sealed; every other point takes the v2 path untouched, so v3 and v2
agree bit-for-bit outside sealed interiors (`GEODESIC_V3_SEALED.md` §4.1, asserted in
`scripts/test_geodesic.py`). Observation space, mask, action semantics and the scored
metrics are inherited unchanged -- this remains a reward-and-tag change.

No RNG: the sealed table is pure geometry, and `reset()` asserts `env.np_random`'s
bit-generator state is unchanged across the build, as v2 does for the graph.
"""
import numpy as np

from core.geodesic import build_sealed_table
from bluesky_gym.envs.competition_env_geodesic import CompetitionEnvArcMaskGeo


class CompetitionEnvArcMaskGeo3(CompetitionEnvArcMaskGeo):
    """Arc-mask env, geodesic potential with repaired sealed interiors (v3)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._last_geo_sealed = False
        self._geo_sealed_steps = 0

    def reset(self, *args, **kwargs):
        obs, info = super().reset(*args, **kwargs)
        rng_state_before = self.np_random.bit_generator.state
        self._geo["sealed"] = build_sealed_table(self._geo)
        assert self.np_random.bit_generator.state == rng_state_before, (
            "sealed-table construction drew from env.np_random -- this would "
            "desynchronise the seeded scenario stream (CLAUDE.md RNG hygiene)")
        # The baseline was computed by the parent against the pre-table potential; recompute
        # so the first step's shaping delta is v3-vs-v3 rather than a jump between two
        # potentials, exactly as v2 does after building its graph.
        self._prev_goal_dist_nm = self._goal_dist_nm(self.agent)
        self._last_geo_sealed = False
        return obs, info

    def _goal_dist_nm(self, ac_id):
        d = super()._goal_dist_nm(ac_id)
        self._last_geo_sealed = bool(getattr(self, "_geo_last_sealed_flag", False))
        self._geo_sealed_steps += int(self._last_geo_sealed)
        return d
