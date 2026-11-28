"""Linear policy + running observation normaliser for the ARS/CMA-ES track
(``docs/competition/ALGORITHM_TRACKS.md`` §5).

Deliberately its own always-importable module (not defined inside
``train_competition_ars.py``) for the same reason ``flatten_concat_obs.py``
documents: a class defined in a ``-m``-invoked script is reconstructed "by
value" by cloudpickle inside a spawned worker and can silently lose method
overrides. This track's driver is single-process today, but the moment
perturbations get parallelised across ``SubprocVecEnv``-style workers (§5's
"Traps"), that pattern applies here too -- keeping it separate now avoids a
repeat of the W2 debugging session (``W2_PRIVILEGED_CRITIC.md``).
"""
import numpy as np


def flatten_obs(obs, keys):
    """Dict obs -> flat float64 vector, concatenated in the given (sorted) key
    order. Order must be identical between training and eval/save/load --
    callers pass an explicit ``sorted(...)`` key list rather than relying on
    dict/Gymnasium-Dict-space iteration order."""
    return np.concatenate([np.asarray(obs[k], dtype=np.float64).ravel() for k in keys])


class RunningNormalizer:
    """Welford running mean/std, frozen at the start of each ARS iteration.

    ARS's variance-reduction argument (CRN: theta+ and theta- see the *same*
    scenario seeds) only holds if they also see the *same* normalisation
    statistics -- updating mid-iteration would make the pair non-comparable.
    So: call ``freeze()`` once per iteration before any rollout, use
    ``normalize()`` (which reads the frozen snapshot) for every rollout in
    that iteration, then ``update()`` with everything collected, in
    preparation for the next iteration's ``freeze()``.
    """

    def __init__(self, dim, eps=1e-6):
        # eps only guards div-by-zero on a genuinely-constant dimension; it must
        # not set a floor that matters at real feature scales. The default obs
        # has features from ~1e-2 (x_r/y_r at pos_norm=1e6, per CLAUDE.md) to
        # O(1) (cos/sin features) -- an eps=1e-2 (an earlier version of this
        # class used that value) puts a hard floor of sqrt(eps)=0.1 on every
        # std, which *compresses* that imbalance instead of removing it (the
        # ~100x gap this normaliser exists to fix becomes ~10x). 1e-6 leaves
        # real small-but-nonzero stds alone.
        self.dim = dim
        self.eps = eps
        self.n = 0
        self.mean = np.zeros(dim, dtype=np.float64)
        self.m2 = np.zeros(dim, dtype=np.float64)
        self._frozen_mean = np.zeros(dim, dtype=np.float64)
        self._frozen_std = np.ones(dim, dtype=np.float64)

    @property
    def std(self):
        if self.n == 0:
            # No data yet (iteration 1's freeze()): normalize as a no-op
            # (mean 0, std 1) rather than sqrt(eps), which would silently
            # scale every raw observation by 1/sqrt(eps) instead of leaving
            # it alone.
            return np.ones(self.dim, dtype=np.float64)
        var = self.m2 / self.n
        return np.sqrt(var + self.eps)

    def update(self, x):
        """x: (dim,) or (T, dim) batch of raw (unnormalised) observations."""
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        for row in x:
            self.n += 1
            delta = row - self.mean
            self.mean = self.mean + delta / self.n
            delta2 = row - self.mean
            self.m2 = self.m2 + delta * delta2

    def freeze(self):
        self._frozen_mean = self.mean.copy()
        self._frozen_std = self.std.copy()

    def normalize(self, x):
        return (np.asarray(x, dtype=np.float64) - self._frozen_mean) / self._frozen_std


class LinearPolicy:
    """``action = clip(W @ normalize(obs), -1, 1)``, ``W`` is ``theta`` reshaped
    to ``(act_dim, obs_dim)``. No bias term -- ARS V2 relies on the observation
    normaliser to centre inputs, and ``theta=0`` giving ``action=[0, 0]``
    (hold current heading/speed) is exactly the "start from the neutral
    policy" property §5 wants; a bias would break that at init.
    """

    def __init__(self, obs_dim, act_dim=2, theta=None):
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.theta = (np.zeros(obs_dim * act_dim, dtype=np.float64) if theta is None
                       else np.array(theta, dtype=np.float64).reshape(-1).copy())
        self.normalizer = RunningNormalizer(obs_dim)

    @property
    def W(self):
        return self.theta.reshape(self.act_dim, self.obs_dim)

    def act(self, raw_obs_flat):
        x = self.normalizer.normalize(raw_obs_flat)
        a = self.W @ x
        return np.clip(a, -1.0, 1.0)

    def predict(self, obs, deterministic=True):
        """Eval-harness contract (``ALGORITHM_TRACKS.md`` §2): ``predict(obs,
        deterministic=True) -> (action, None)``. A linear policy has no other
        mode, so ``deterministic`` is accepted and ignored -- it is always
        deterministic. ``obs`` must already be the flat vector produced by
        ``flatten_obs`` with the same key order used at training time; the
        eval harness's env wrapper is responsible for that.
        """
        x = np.asarray(obs, dtype=np.float64).ravel()
        return self.act(x), None

    def save(self, path, obs_keys):
        """Save weights, normaliser stats, and the obs key order together --
        a policy without its normaliser (or without knowing which flat index
        is which key) is not reproducible (§5)."""
        np.savez(path, theta=self.theta, obs_dim=self.obs_dim, act_dim=self.act_dim,
                 norm_mean=self.normalizer.mean, norm_m2=self.normalizer.m2,
                 norm_n=self.normalizer.n, obs_keys=np.array(obs_keys))

    @classmethod
    def load(cls, path):
        d = np.load(path, allow_pickle=False)
        pol = cls(int(d["obs_dim"]), int(d["act_dim"]), theta=d["theta"])
        pol.normalizer.mean = d["norm_mean"]
        pol.normalizer.m2 = d["norm_m2"]
        pol.normalizer.n = int(d["norm_n"])
        pol.normalizer.freeze()
        obs_keys = [str(k) for k in d["obs_keys"]]
        return pol, obs_keys
