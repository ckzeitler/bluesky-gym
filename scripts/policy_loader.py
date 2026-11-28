"""Algorithm-agnostic policy loading for the eval harness.

Every entry returns an object exposing ``predict(obs, deterministic=True) -> (action, None)``
so ``eval_competition_model.py`` is unchanged apart from the dispatch call.
"""
# Unconditional, and at module scope on purpose. SB3 pickles a custom
# features_extractor_class *by reference*, so ``SAC.load`` on an attention-encoder
# model fails to resolve the class unless ``scripts.attn_extractor`` has been
# imported first. Module scope rather than inside ``_load_sac`` because the eval
# harnesses that call ``SAC.load`` directly (``preview_traffic_mask.py``) import
# this module for ``restrict_obs_to_policy`` and would otherwise miss it.
# Costs one torch import on a path that already imports torch everywhere.
from scripts import attn_extractor  # noqa: F401

def _load_ppo(path, **kw):
    from stable_baselines3 import PPO
    return PPO.load(path, device="cpu")


def _load_sac(path, **kw):
    from stable_baselines3 import SAC
    return SAC.load(path, device="cpu")


class _ARSPredictAdapter:
    """Wraps a loaded LinearPolicy so predict() takes the raw Dict obs the
    eval harness hands every other loader's model, not the flat vector the
    policy itself works in -- flattening with the exact obs_keys this policy
    was trained with (order matters) happens here, once, at load time."""

    def __init__(self, policy, obs_keys):
        self._policy = policy
        self._obs_keys = obs_keys

    def predict(self, obs, deterministic=True):
        from scripts.linear_policy import flatten_obs
        flat = flatten_obs(obs, self._obs_keys)
        return self._policy.predict(flat, deterministic=deterministic)


def _load_ars(path, **kw):
    """path is the .npz saved by LinearPolicy.save() (train_competition_ars.py),
    given without its extension (np.load below re-adds .npz if missing)."""
    from scripts.linear_policy import LinearPolicy
    npz_path = path if path.endswith(".npz") else path + ".npz"
    policy, obs_keys = LinearPolicy.load(npz_path)
    return _ARSPredictAdapter(policy, obs_keys)


def _load_graph_critic_sac(path, **kw):
    """MA_GRAPH_CRITIC_ORDER.md's centralised-graph-critic SAC.

    Two things this cannot do lazily. SB3 pickles ``policy_class`` **by reference**, so
    ``GraphCriticSACPolicy`` must already be importable when the zip is opened -- the same
    trap the module-scope ``attn_extractor`` import above documents. And the saved
    ``buffer_size`` is 300k joint rows of a 288-wide float64 observation; ``_setup_model``
    would allocate ~1.4 GB of replay buffer in every eval process for a model whose actor
    is all eval needs, so it is overridden to 1 on load. Only the actor is used at eval
    time (deterministic, on the local slice); the critic is never called.
    """
    from scripts.graph_critic_sac import GraphCriticSAC
    return GraphCriticSAC.load(path, device="cpu",
                               custom_objects={"buffer_size": 1})


def _load_cpo(path, **kw):
    """LagrangianPPO is a PPO subclass with an unmodified actor -- predict()
    already satisfies the eval-harness contract with no adapter needed."""
    from scripts.lagrangian_ppo import LagrangianPPO
    return LagrangianPPO.load(path, device="cpu")


LOADERS = {
    "ppo": _load_ppo,
    "sac": _load_sac,
    "graph_critic_sac": _load_graph_critic_sac,
    "ars": _load_ars,
    "cpo": _load_cpo,
}

def load_policy(path, algo="ppo", **kw):
    if algo not in LOADERS:
        raise ValueError(f"unknown --algo {algo!r}; known: {sorted(LOADERS)}")
    return LOADERS[algo](path, **kw)


def restrict_obs_to_policy(obs, model, _seen={}):
    """Drop observation keys the saved policy does not know about.

    Needed because the arc-mask env's Dict observation has outgrown the
    ``sac_arcmask_shaped_wsa_arc_seed0`` model by one key: ``outside_sector``
    landed with WSA_SPEC §2b's sector-return recovery, whose whole method was a
    **no-retrain** preview of the recovery *alone* -- deliberately not of its
    observation change, which no policy trained before it can consume. SB3's
    ``obs_to_tensor`` iterates the observation's keys and indexes the policy's
    space with each, so an extra key is a hard ``KeyError`` rather than something
    it ignores; without this, every no-retrain harness on that model is dead.

    Dropping is one-directional and audited: a key the policy *requires* and the
    env does not supply raises here rather than surfacing later as a silent
    shape error. The dropped set is printed once per process so a preview can
    never quietly be running on a different observation than it claims.
    """
    wanted = set(model.observation_space.spaces)
    missing = wanted - set(obs)
    if missing:
        raise KeyError(f"policy requires observation keys the env does not supply: "
                       f"{sorted(missing)}")
    dropped = tuple(sorted(set(obs) - wanted))
    if dropped and not _seen.get(dropped):
        _seen[dropped] = True
        print(f"[policy_loader] observation keys not consumed by this policy: "
              f"{list(dropped)}")
    return {k: v for k, v in obs.items() if k in wanted}
