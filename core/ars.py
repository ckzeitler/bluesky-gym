"""Augmented Random Search, V2 with top-b direction selection ("V2-t").

Track B of ``docs/competition/ALGORITHM_TRACKS.md`` §5. This module is the pure
numerical search step only -- it never touches BlueSky, an env, or an
observation. That's deliberate: the whole point of a simulator-free optimiser
is that it's unit-testable without paying for a single simulated second (see
``__main__`` below), and because the failure mode this track is exposed to
(RNG hygiene -- perturbations leaking into ``env.np_random`` and silently
desynchronising the paired scenario sequence) is entirely a property of *this*
module's random source, so it needs to be checkable in isolation.

Observation normalisation is the caller's job (``scripts/linear_policy.py``).
Scenario-seed sampling for common-random-number pairing is also the caller's
job -- this optimiser only ever sees already-computed returns.
"""
import numpy as np


class ARSOptimizer:
    """ARS V2-t: sample N antithetic direction pairs, keep the top b by
    ``max(J+, J-)``, update along the survivors' finite-difference gradient.

    Usage per iteration::

        deltas = ars.sample_directions()                     # (N, dim)
        # caller evaluates, for i in range(N):
        #   J+[i] = mean over M CRN scenario seeds of J(theta + noise_std*deltas[i])
        #   J-[i] = mean over the SAME M seeds of J(theta - noise_std*deltas[i])
        diag = ars.update(deltas, J_plus, J_minus)
        # ars.theta is now the updated parameter vector

    Perturbation directions are drawn from a generator dedicated to this
    optimiser instance (seeded by ``direction_seed``), never from
    ``env.np_random`` -- that stream is reserved for the scenario sequence so
    paired (CRN) evaluation stays valid across the whole run.
    """

    def __init__(self, dim, n_directions=8, top_b=4, step_size=0.02, noise_std=0.03,
                 direction_seed=0):
        if top_b > n_directions:
            raise ValueError(f"top_b ({top_b}) cannot exceed n_directions ({n_directions})")
        self.dim = dim
        self.n_directions = n_directions
        self.top_b = top_b
        self.step_size = step_size
        self.noise_std = noise_std
        self.theta = np.zeros(dim, dtype=np.float64)
        self._rng = np.random.default_rng(direction_seed)
        self.n_updates = 0

    def sample_directions(self):
        """(n_directions, dim) i.i.d. standard-normal perturbation directions."""
        return self._rng.standard_normal((self.n_directions, self.dim))

    def update(self, deltas, returns_plus, returns_minus):
        """One ARS step. Mutates ``self.theta`` in place, returns a diagnostics dict.

        ``returns_plus[i]``/``returns_minus[i]`` must already be the *mean over
        the shared M CRN scenario seeds* for direction ``i`` -- this function
        does no averaging across scenarios itself, only across directions.
        """
        deltas = np.asarray(deltas, dtype=np.float64)
        returns_plus = np.asarray(returns_plus, dtype=np.float64)
        returns_minus = np.asarray(returns_minus, dtype=np.float64)
        if deltas.shape != (self.n_directions, self.dim):
            raise ValueError(f"deltas shape {deltas.shape} != {(self.n_directions, self.dim)}")
        if returns_plus.shape != (self.n_directions,) or returns_minus.shape != (self.n_directions,):
            raise ValueError("returns_plus/returns_minus must have shape (n_directions,)")

        # top-b by max(J+, J-) per direction -- NOT |J+ - J-| (ALGORITHM_TRACKS.md §5).
        best = np.maximum(returns_plus, returns_minus)
        order = np.argsort(-best)[: self.top_b]

        used_returns = np.concatenate([returns_plus[order], returns_minus[order]])
        sigma_r = float(used_returns.std())
        if sigma_r < 1e-8:
            # All top-b returns tied (e.g. iteration 0 against a flat reward
            # surface): skip scaling by a ~0 std instead of blowing up the step.
            sigma_r = 1e-8

        grad = np.zeros(self.dim, dtype=np.float64)
        for i in order:
            grad += (returns_plus[i] - returns_minus[i]) * deltas[i]
        self.theta = self.theta + (self.step_size / (self.top_b * sigma_r)) * grad
        self.n_updates += 1

        return dict(
            sigma_r=sigma_r,
            used_idx=order.copy(),
            mean_return_all=float(np.concatenate([returns_plus, returns_minus]).mean()),
            mean_return_used=float(used_returns.mean()),
            max_return=float(best.max()),
        )


if __name__ == "__main__":
    # Simulator-free self-test (python -m core.ars): J(theta) = -||theta -
    # target||^2 is maximised at theta == target. A working ARS update climbs
    # this without ever touching BlueSky -- exactly the property this module
    # is required to have.
    rng = np.random.default_rng(0)
    dim = 10
    target = rng.uniform(-1, 1, dim)

    def J(theta):
        return -np.sum((theta - target) ** 2)

    ars = ARSOptimizer(dim, n_directions=8, top_b=4, step_size=0.05, noise_std=0.1,
                       direction_seed=1)
    start_err = np.linalg.norm(ars.theta - target)
    for _ in range(400):
        deltas = ars.sample_directions()
        rp = np.array([J(ars.theta + ars.noise_std * d) for d in deltas])
        rm = np.array([J(ars.theta - ars.noise_std * d) for d in deltas])
        ars.update(deltas, rp, rm)
    final_err = np.linalg.norm(ars.theta - target)
    print(f"||theta - target||: {start_err:.4f} -> {final_err:.4f}")
    assert final_err < 0.1, "ARS failed to converge on the synthetic quadratic"

    # RNG hygiene check: two optimisers with the same direction_seed must draw
    # bit-identical directions, and a different seed must not collide.
    a = ARSOptimizer(dim, direction_seed=7)
    b = ARSOptimizer(dim, direction_seed=7)
    c = ARSOptimizer(dim, direction_seed=8)
    da, db, dc = a.sample_directions(), b.sample_directions(), c.sample_directions()
    assert np.array_equal(da, db), "same direction_seed must reproduce identical directions"
    assert not np.array_equal(da, dc), "different direction_seed must not collide"

    print("OK: core/ars.py self-test passed")
