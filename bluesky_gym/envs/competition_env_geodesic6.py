"""
GEODESIC_V6_BEARING.md: the never-empty bearing estimator and off-domain guidance.

Same observation semantics as `arcmask_pohull_geo5` -- the same three route keys, the same
reward hook, the same field, the same mask, metrics and termination. The reward field is
byte-for-byte v5's: the floor and the tie-break are inherited unchanged. What changes is
one thing, inside `route_bearing`, and it changes the *observation* rather than the
potential.

**The defect.** v5's estimator admits a direction only when its entire lookahead prefix
stays in the flyable, finite-D domain. That is a binary admission test on a geometry that
moves under the aircraft: a ray flips between admitted and rejected as a hull edge sweeps
across it, so the best endpoint value jumps by ~10 NM on a 0.75 NM move, and at a narrow
seam the admitted set can empty outright. The empty-set fallback is the goal bearing --
which points through the wall. Eight of the v5 arm's ten dev-2024 failures sit in exactly
that state: `geo_offdomain_frac` 0.17-0.55 against a population mean of 0.033, parked in
the sub-0.5 NM floor band at a seam until the 3000 s truncation, usually with zero safety
cost. The observation contradicts the reward precisely where guidance matters most.

**The fix, in two rules** (`core.graded_grid.route_bearing`, `never_empty=True`):

* every direction scores `D` at the furthest probe whose whole prefix stays in the domain,
  so a score always exists and blocked directions lose on merit rather than by exclusion;
* an off-domain point is projected onto the domain -- more than half a pitch out, the
  bearing points at the projection (re-enter first); within half a pitch, the route is
  evaluated from the projection.

The goal-bearing fallback survives only where the field has no in-domain cell at all, which
no dev scenario produces; `scripts/test_geodesic.py` asserts it is unreachable from
off-domain and seam states.

New tag because a model must be evaluated against the guidance it was trained on
(`PLAN.md` §2.3), even though here the observation space and the potential are both
unchanged from v5. The switch lives on `CompetitionEnvArcMaskGeo4` as a class attribute,
defaulted off, for the same reason v5's two do: `core.graded_grid` is shared, and a
module-level default would have changed every earlier arm's record retroactively.
"""
from bluesky_gym.envs.competition_env_geodesic5 import CompetitionEnvArcMaskGeo5


class CompetitionEnvArcMaskGeo6(CompetitionEnvArcMaskGeo5):
    """v5's env with the never-empty bearing estimator on."""

    route_never_empty = True
