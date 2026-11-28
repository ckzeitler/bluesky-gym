"""
GEODESIC_SHAPING.md: the arc-mask env with a geodesic progress potential.

``CompetitionEnvArcMask`` shapes progress with ``Phi(p) = -(euclidean distance to
goal)``, which has a local minimum in every concave pocket of the feasible set. Every
one of ``wsa_pohull``'s 26 dev-2024 failures is a full-3000 s timeout orbiting such a
pocket, mostly with zero safety cost: the mask is purely local, the policy has no
memory, and escaping costs ~30 consecutive negatively-shaped decisions, so the policy
correctly descends its own reward into the trap.

This subclass replaces the potential with ``Phi(p) = -(geodesic distance to goal)``
through the configuration-space geometry of ``core.geodesic`` -- the same hull set the
deployed mask tests against, inflated by a further 1.2 NM. Points inside that inflation
(the ~1.2 NM ring the policy may legally fly in, and the strip inside the sector
boundary) are handled by projection to the nearest feasible point and a requery there;
the first version's visibility-free minimum put a cliff at every ring edge and is the
documented failure this replaces (``GEODESIC_RESULTS.md`` §8). **Nothing else changes.**
The observation space, the arc mask, the action semantics, the scored metrics and the
termination conditions are inherited untouched; ``progress_weight`` and
``reach_reward`` keep their values. Potential-based shaping is policy-invariant (Ng et
al. 1999), so this cannot change the optimal policy -- only which of them the learner
can find.

It is a separate class, and ``arcmask_pohull_geo`` a separate env tag, for the
env-tag discipline of ``PLAN.md`` §2.3: the reward is not a scored metric, but the
training identity of a run has to name the reward it was trained under, and eval must
be able to reconstruct it.

**No RNG.** The graph is pure geometry. ``reset`` asserts the scenario generator's bit
generator state is byte-identical either side of the build, so the seeded scenario
stream cannot silently desynchronise (``CLAUDE.md``'s RNG-hygiene trap).
"""
import numpy as np
import bluesky as bs

from core.geodesic import INFLATE_NM, SIMPLIFY_NM, build_graph, geodesic_distance
from bluesky_gym.envs.common import functions as fn
from bluesky_gym.envs.competition_env_arcmask import CompetitionEnvArcMask


class CompetitionEnvArcMaskGeo(CompetitionEnvArcMask):
    """Arc-mask env, geodesic progress potential (GEODESIC_SHAPING.md §2)."""

    def __init__(self, *args, geo_inflate_nm=INFLATE_NM, geo_simplify_nm=SIMPLIFY_NM,
                 **kwargs):
        self._geo = None
        super().__init__(*args, **kwargs)
        self.geo_inflate_nm = float(geo_inflate_nm)
        self.geo_simplify_nm = float(geo_simplify_nm)
        self._reset_geo_state()
        # Lifetime counters, on the same terms as the arc-mask's: never cleared by
        # reset(), because an episode-scoped counter read from outside would look like
        # it had gone backwards at every episode boundary.
        self._geo_steps = 0
        self._geo_fallback_steps = 0
        self._geo_unreachable_steps = 0
        self._geo_deep_steps = 0

    def _reset_geo_state(self):
        # Per-step record of the query the reward just made. Booleans, read by
        # ArcMaskInfo and by the eval harness, matching the `_last_*` pattern the
        # arc-mask uses for everything the training loop needs to see.
        self._last_geo_fallback = False
        self._last_geo_unreachable = False
        # §3's deep fallback: the requery after projection still saw no node. Expected
        # ~0 -- it is only reachable when the projection failed to converge.
        self._last_geo_fallback_deep = False

    # ------------------------------------------------------------------- reset
    def reset(self, *args, **kwargs):
        # Two-phase, for the same reason CompetitionEnvArcMask's reset is: the parent
        # chain computes the first `_prev_goal_dist_nm` from inside
        # ShapedRewardMixin.reset, which runs *before* CompetitionEnvShield has reset
        # the SafetyFilter this graph is grown from. That first value is therefore the
        # euclidean one; the graph is built here, and the baseline recomputed against
        # it, so the first step's shaping delta is geodesic-vs-geodesic and not a
        # spurious jump between two different potentials.
        self._geo = None
        obs, info = super().reset(*args, **kwargs)
        self._reset_geo_state()

        rng_state_before = self.np_random.bit_generator.state
        goal_nm = fn.latlong_to_nm(self._shield._center,
                                   np.array([self.goal_lat, self.goal_lon]))
        self._geo = build_graph(self._shield, goal_nm,
                                per_obstacle=self.per_obstacle_hulls,
                                inflate_nm=self.geo_inflate_nm,
                                simplify_nm=self.geo_simplify_nm)
        assert self.np_random.bit_generator.state == rng_state_before, (
            "geodesic graph construction drew from env.np_random -- this would "
            "desynchronise the seeded scenario stream (CLAUDE.md RNG hygiene)")

        self._prev_goal_dist_nm = self._goal_dist_nm(self.agent)
        self._reset_geo_state()
        return obs, info

    # ------------------------------------------------------------------ reward
    def _goal_dist_nm(self, ac_id):
        """Geodesic distance to the goal in NM -- the only overridden hook.

        ``ShapedRewardMixin`` differences this between steps and multiplies by
        ``progress_weight``, so overriding it here changes the potential and nothing
        else. Before the graph exists (the parent chain's own reset call) this falls
        back to the inherited euclidean distance.
        """
        if self._geo is None:
            return super()._goal_dist_nm(ac_id)
        idx = bs.traf.id2idx(ac_id)
        own_nm = fn.latlong_to_nm(self._shield._center,
                                  np.array([bs.traf.lat[idx], bs.traf.lon[idx]]))
        d, fallback, unreachable, deep, sealed = geodesic_distance(own_nm[None, :], self._geo)
        # Surfaced for the v3 subclass's `geo_sealed_frac`; always False on v2, where the
        # graph carries no sealed table.
        self._geo_last_sealed_flag = bool(sealed[0])
        self._last_geo_fallback = bool(fallback[0])
        self._last_geo_unreachable = bool(unreachable[0])
        self._last_geo_fallback_deep = bool(deep[0])
        self._geo_steps += 1
        self._geo_fallback_steps += int(self._last_geo_fallback)
        self._geo_unreachable_steps += int(self._last_geo_unreachable)
        self._geo_deep_steps += int(self._last_geo_fallback_deep)
        return float(d[0])
