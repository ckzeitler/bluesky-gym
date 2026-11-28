"""
Single-flag hybrid device training: CPU envs + CPU rollout, GPU update.

Motivation (measured -- see ``scripts/bench_netsize.py`` and ``bench/netsize.csv``):

  * Rollout inference runs at ``batch = n_envs`` (1-16), where CPU beats MPS at
    every network size up to width 2048 -- MPS has ~0.6 ms of fixed launch
    overhead that a small batch cannot amortise.
  * The PPO update runs at ``batch = batch_size`` (256), where MPS wins once the
    net is large enough: 2.3x at width 1024, and 3.9x for the CLAUDE.md attention
    encoder.

So the two phases want different devices. This module gives PPO one device for
rollout and another for ``train()``, exposed as ``--device hybrid``.

Two things this has to get right, both of which are silent failures otherwise:

1. **float64.** The competition obs spaces are float64 ``Box``, and
   ``DictRolloutBuffer.reset`` allocates with ``self.observation_space[key].dtype``
   -- so the buffer is float64 as well. MPS rejects float64 outright. ``Float32Obs``
   recasts the space, which is semantically a no-op (torch computes in float32
   regardless) and halves buffer memory traffic.
2. **Optimizer state.** ``nn.Module.to()`` moves parameters but NOT Adam's
   exp_avg / exp_avg_sq tensors. Moving the policy without them leaves optimizer
   state stranded on the old device.
"""
import numpy as np
import torch as th
from gymnasium import ObservationWrapper, spaces
from stable_baselines3 import PPO


def resolve_gpu():
    """Pick the available accelerator, or None."""
    if th.cuda.is_available():
        return "cuda"
    if th.backends.mps.is_available():
        return "mps"
    return None


class Float32Obs(ObservationWrapper):
    """Recast a Dict/Box observation space (and its observations) to float32.

    Required for any non-CPU device: MPS has no float64, and the rollout buffer
    inherits its dtype from the observation space.
    """

    def __init__(self, env):
        super().__init__(env)
        self.observation_space = self._cast_space(env.observation_space)

    @staticmethod
    def _cast_space(space):
        if isinstance(space, spaces.Dict):
            return spaces.Dict({k: Float32Obs._cast_space(v) for k, v in space.spaces.items()})
        if isinstance(space, spaces.Box) and space.dtype == np.float64:
            return spaces.Box(low=space.low.astype(np.float32),
                              high=space.high.astype(np.float32),
                              shape=space.shape, dtype=np.float32)
        return space

    def observation(self, obs):
        if isinstance(obs, dict):
            return {k: np.asarray(v, dtype=np.float32) for k, v in obs.items()}
        return np.asarray(obs, dtype=np.float32)


def _move_optimizer_state(optimizer, device):
    """nn.Module.to() does not move optimizer state tensors. Do it explicitly."""
    for state in optimizer.state.values():
        for k, v in state.items():
            if th.is_tensor(v):
                state[k] = v.to(device)


class HybridDevicePPO(PPO):
    """PPO that collects rollouts on one device and updates on another.

    Everything outside ``train()`` -- env stepping, rollout inference, GAE --
    stays on ``rollout_device``. Only the update, which runs at a batch size
    large enough to amortise kernel launches, moves to ``update_device``.
    """

    def __init__(self, *args, rollout_device="cpu", update_device=None, **kwargs):
        kwargs["device"] = rollout_device
        super().__init__(*args, **kwargs)
        self.rollout_device = th.device(rollout_device)
        self.update_device = th.device(update_device or rollout_device)
        self._hybrid = self.update_device != self.rollout_device

    def _switch(self, device):
        self.policy.to(device)
        _move_optimizer_state(self.policy.optimizer, device)
        self.device = device
        self.rollout_buffer.device = device

    def train(self):
        if not self._hybrid:
            return super().train()
        self._switch(self.update_device)
        try:
            return super().train()
        finally:
            self._switch(self.rollout_device)


def make_ppo(policy, env, device="cpu", **ppo_kwargs):
    """Build PPO for a device spec, including the 'hybrid' pseudo-device.

    Returns (model, resolved_description). Falls back to plain CPU with an
    explicit message if 'hybrid' is asked for on a machine with no accelerator.
    """
    if device != "hybrid":
        return PPO(policy, env, device=device, **ppo_kwargs), device

    gpu = resolve_gpu()
    if gpu is None:
        print("[hybrid] no CUDA/MPS accelerator found -- falling back to cpu")
        return PPO(policy, env, device="cpu", **ppo_kwargs), "cpu"

    model = HybridDevicePPO(policy, env, rollout_device="cpu",
                            update_device=gpu, **ppo_kwargs)
    return model, f"hybrid(rollout=cpu, update={gpu})"
