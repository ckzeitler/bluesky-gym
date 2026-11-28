"""
``MA_FROZEN_MIX_ORDER.md`` §1: training a multi-agent policy against **frozen** expert
co-players.

Half the population (5 of 10 callsigns) is flown by the transferred single-agent geo6
policy with its weights frozen; the other half is the learner. Nothing in the
environment changes -- same class, same tag, same scenario stream, same reward, same
mask, same metrics. What changes is *who supplies five of the ten action vectors during
training*, which is trainer-side and has no evaluation-side counterpart: the learner is
always deployed as all ten agents when it is scored.

Why it is built this way
------------------------

The SuperSuit stack (``FlattenObs -> black_death_v3 -> pettingzoo_env_to_vec_env_v1 ->
SB3VecEnvWrapper``) presents the ten-agent environment to SB3 as ten homogeneous
sub-environments. ``MixVecEnv`` sits directly on top of that and presents **five**: the
learner slots. The frozen slots' actions are computed inside ``step_async`` and spliced
into the ten-vector before it goes down the stack. Because SB3 only ever sees five
sub-environments, no frozen-slot transition can reach the replay buffer *by
construction* -- buffer purity is structural on that axis rather than filtered.

The second purity axis needs a filter. ``black_death_v3`` keeps an already-landed
agent's sub-environment alive with zero-observation, zero-reward dummy transitions for
the rest of the episode, and the order requires those out of the buffer too. They are
dropped by ``PureReplayBuffer``, which reads the ``_insert`` flag ``MixVecEnv`` writes
into every info dict. The flag is "this agent was live at the **start** of the step", so
the transition on which an agent leaves the simulation is kept (it carries the real
terminal observation and, on a goal capture, the reach reward) and everything after it
is dropped.

Episode boundaries, and the one place this deviates from E2
-----------------------------------------------------------

``black_death_par`` reports ``done`` for every sub-environment only on the extra empty
step after the last aircraft has left, so under E2 an aircraft's goal capture was stored
with ``done=False`` and bootstrapped through a chain of zero-observation dummies whose
value ``V(0)`` those same dummies trained toward zero. Dropping the dummies without
touching ``done`` would leave that bootstrap pointing at an untrained ``V(0)``.
``MixVecEnv`` therefore re-expresses ``done`` per learner slot as "this aircraft left the
simulation on this step" -- goal capture or truncation -- which is the single-agent
arm's own episode boundary and makes the dummy chain removable. Recorded as a deviation
in the order; the two changes (drop dummies, move ``done``) are one decision and cannot
be taken apart.

Slot assignment
---------------

Which five callsigns are the learner's is drawn fresh each episode from a dedicated
``np.random.Generator(PCG64(slot_seed))`` -- never the environment's generator, whose
state is the seeded scenario stream (``CLAUDE.md`` RNG hygiene). The mixture stays 5/5
for the whole run; only the assignment moves, so the learner sees every start/goal
geometry from both sides.
"""
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import supersuit as ss
from gymnasium import spaces
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.vec_env import VecEnvWrapper, VecMonitor
from supersuit.vector.sb3_vector_wrapper import SB3VecEnvWrapper

from bluesky_zoo.competition.build import build_zoo_env
from scripts.eval_sa_in_ma import pad_to_sa
from scripts.policy_loader import load_policy
from scripts.train_zoo_shaped import FlattenObs


class FlattenObsRaw(FlattenObs):
    """``FlattenObs`` that keeps the pre-flattening Dict observations.

    The frozen policy consumes the Dict observation, not the flattened vector, and it is
    the same Dict the environment just produced -- no unflatten round trip, and no second
    ``_get_obs`` call (``_get_obs`` is 43.8 % of an environment step on this tag, so
    recomputing it for five agents would be the dominant cost of the mixture).

    Only live agents appear: PettingZoo drops an agent from its observation dict the step
    after it leaves, which is exactly the set the frozen policy needs to act for.
    """

    def __init__(self, env):
        super().__init__(env)
        self.last_raw = {}

    def reset(self, seed=None, options=None):
        observations, infos = self.env.reset(seed=seed, options=options)
        self.last_raw = observations
        return self._flatten(observations), infos

    def step(self, actions):
        observations, rewards, terminations, truncations, infos = self.env.step(actions)
        self.last_raw = observations
        return (self._flatten(observations), rewards, terminations, truncations, infos)


class FrozenCoPlayer:
    """The transferred single-agent policy, deterministic, batched over its live slots.

    The 9 -> 10 intruder-slot padding is ``scripts.eval_sa_in_ma.pad_to_sa`` imported
    verbatim rather than reimplemented, so the trainer-side pathway is the eval-side
    pathway; §2.1 of the order checks that claim empirically against the transfer CSV.
    """

    def __init__(self, model_path, algo="sac"):
        self.model = load_policy(model_path, algo)
        space = self.model.observation_space
        self.keys = sorted(space.spaces)
        self.n_sa = int(space["x_r"].shape[0])
        self.path = model_path

    def act(self, obs_by_agent, agents):
        """One batched forward pass for ``agents``; returns an (n, act_dim) array."""
        padded = [pad_to_sa(obs_by_agent[a], self.n_sa) for a in agents]
        batch = {k: np.stack([o[k] for o in padded]) for k in self.keys}
        acts, _ = self.model.predict(batch, deterministic=True)
        return np.asarray(acts, dtype=np.float64)


class MixVecEnv(VecEnvWrapper):
    """Present ``n_learner`` of the ``n_agents`` sub-environments to SB3.

    ``venv`` must be the ``SB3VecEnvWrapper`` at the top of the SuperSuit stack;
    ``markov`` and ``raw`` are the ``MarkovVectorEnv`` and the underlying PettingZoo
    environment, both needed directly (see ``reset`` for the seeding reason and
    ``step_async`` for the liveness reason).
    """

    def __init__(self, venv, markov, raw, flat, frozen, n_learner=5, slot_seed=0):
        super().__init__(venv)
        self.n_agents = venv.num_envs
        self.n_learner = int(n_learner)
        assert 0 <= self.n_learner <= self.n_agents
        # SB3 sizes the replay buffer, the action batch and `num_timesteps` from this.
        # `n_learner=0` (the all-frozen fidelity check of §2.1) is legal and gives a
        # zero-width vector environment: that configuration is driven directly, never
        # handed to SB3.
        self.num_envs = self.n_learner
        self.reset_infos = [{} for _ in range(self.num_envs)]
        self.markov, self.raw, self.flat, self.frozen = markov, raw, flat, frozen
        self.possible_agents = list(raw.possible_agents)
        self.act_dim = int(venv.action_space.shape[0])
        # Dedicated generator: drawing the slot map from the environment's own stream
        # would desynchronise the seeded scenario sequence (CLAUDE.md RNG hygiene).
        self._rng = np.random.Generator(np.random.PCG64(slot_seed))
        self.perm = self._draw_perm()
        self.prev_perm = self.perm
        self._live_before = set()
        self.full_infos = [{} for _ in range(self.n_agents)]
        self.full_rewards = np.zeros(self.n_agents, dtype=np.float64)
        # Purity accounting, asserted rather than trusted (order §1, §2.2).
        self.n_learner_slot_steps = 0     # learner slots offered to SB3
        self.n_live_learner_steps = 0     # ... of which the aircraft was live
        self.n_episodes = 0
        self._ep_live_learner_steps = 0
        self.last_episode_live_steps = 0

    # ------------------------------------------------------------------ slots
    def _draw_perm(self):
        return self._rng.permutation(self.n_agents)

    def slot_map(self):
        """Learner/frozen assignment of the *current* episode, in callsign order."""
        learner = set(self.perm[:self.n_learner].tolist())
        return "".join("L" if i in learner else "F" for i in range(self.n_agents))

    def learner_indices(self, perm=None):
        p = self.perm if perm is None else perm
        return np.asarray(p[:self.n_learner], dtype=int)

    def frozen_indices(self, perm=None):
        p = self.perm if perm is None else perm
        return np.asarray(p[self.n_learner:], dtype=int)

    # ------------------------------------------------------------------ gym API
    def reset(self, seed=None, options=None):
        """Reset, seeding the scenario stream directly on the ``MarkovVectorEnv``.

        ``SB3VecEnvWrapper.reset(seed=...)`` forwards the seed to a ``seed()`` method
        ``MarkovVectorEnv`` does not have and then resets **without** it, so a seeded
        reset through that path is silently unseeded. Going straight to
        ``MarkovVectorEnv.reset(seed=...)`` -- which does accept one -- is the only way
        to pin the scenario stream, and pinning it is what §2.1 and §2.3 rest on.
        """
        obs, infos = self.markov.reset(seed=seed, options=options)
        self.perm = self._draw_perm()
        self.prev_perm = self.perm
        self._live_before = set()
        self.full_infos = list(infos)
        self._ep_live_learner_steps = 0
        self.reset_infos = [dict(infos[i]) for i in self.learner_indices()]
        return np.asarray(obs)[self.learner_indices()]

    def step_async(self, actions):
        # Liveness is read *before* the step: an aircraft that leaves during this step
        # was live at its start, so its transition is real and is kept.
        self._live_before = set(self.raw.agents)
        full = np.zeros((self.n_agents, self.act_dim), dtype=np.float64)
        acts = np.asarray(actions, dtype=np.float64).reshape(self.n_learner, self.act_dim) \
            if self.n_learner else np.zeros((0, self.act_dim))
        for k, i in enumerate(self.learner_indices()):
            full[i] = acts[k]
        # Sorted by callsign index, not by slot order: the batch a policy sees should
        # not depend on which permutation drew the slots. With every slot frozen this is
        # also bit-for-bit the batch `eval_sa_in_ma.py` builds, which is what makes the
        # §2.1 fidelity check a test of the shim rather than of batch ordering.
        # Membership is `self._live_before`, not `last_raw`'s keys: the environment
        # emits a terminal snapshot for an aircraft on the step it captures its goal, so
        # that aircraft is still in `last_raw` one step after it stopped existing.
        # Including it would leave the dynamics untouched (the wrapper chain drops the
        # action) but would change the *batch size* of the forward pass, and a torch
        # matmul is only bitwise reproducible at fixed batch shape. That is a 1e-16
        # action difference amplified by closed-loop flight into whole-second metric
        # differences -- measured, and the reason §2.1's fidelity check failed first.
        f_idx = sorted(self.frozen_indices().tolist())
        live = [(i, self.possible_agents[i]) for i in f_idx
                if self.possible_agents[i] in self._live_before]
        if live:
            f_acts = self.frozen.act(self.flat.last_raw, [a for _, a in live])
            for j, (i, _) in enumerate(live):
                full[i] = f_acts[j]
        self.venv.step_async(full)

    def step_wait(self):
        obs, rews, dones, infos = self.venv.step_wait()
        obs = np.asarray(obs)
        live_after = set(self.raw.agents)
        # `black_death_par` sets one shared done for every sub-env, and it is True only
        # on the extra empty step that follows the last aircraft's departure -- which is
        # also exactly when `MarkovVectorEnv` auto-resets. So all-True <=> reset.
        crossing = bool(np.all(dones))
        self.full_infos = list(infos)
        self.full_rewards = np.asarray(rews, dtype=np.float64)

        out_rew = np.zeros(self.num_envs, dtype=np.float32)
        out_done = np.zeros(self.num_envs, dtype=bool)
        out_infos = []
        for k, i in enumerate(self.learner_indices()):
            agent = self.possible_agents[i]
            was_live = agent in self._live_before
            out_rew[k] = rews[i]
            # The learner's episode boundary is its own aircraft leaving the simulation
            # (goal capture or truncation), not the ten-agent scenario ending.
            out_done[k] = bool(was_live and agent not in live_after)
            info = dict(infos[i])
            info["_insert"] = was_live
            out_infos.append(info)
            self.n_learner_slot_steps += 1
            if was_live:
                self.n_live_learner_steps += 1
                self._ep_live_learner_steps += 1

        if crossing:
            # The crossing step is all-dummy by construction (the environment has no
            # live aircraft on it), which is what makes it harmless to hand back the
            # *new* episode's observation while the rewards and dones above still
            # belong to the old permutation. Asserted, not assumed.
            assert not self._live_before, (
                "auto-reset crossing step had live aircraft -- the observation returned "
                "here belongs to the next episode and would be mispaired")
            self.prev_perm = self.perm
            self.perm = self._draw_perm()
            self.n_episodes += 1
            self.last_episode_live_steps = self._ep_live_learner_steps
            self._ep_live_learner_steps = 0
        return obs[self.learner_indices()], out_rew, out_done, out_infos

    def close(self):
        return self.venv.close()


class PureReplayBuffer(ReplayBuffer):
    """A replay buffer that refuses dummy transitions.

    Constructed with ``n_envs=1`` and fed one kept row at a time, so its capacity is the
    requested ``buffer_size`` in transitions -- the same total capacity E2's
    ``300_000 // 10`` per-env buffer had, and the same unit.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.n_envs == 1, "PureReplayBuffer must be built with n_envs=1"
        self.n_offered = 0
        self.n_inserted = 0

    def add(self, obs, next_obs, action, reward, done, infos):
        self.n_offered += len(infos)
        for i, info in enumerate(infos):
            if not info.get("_insert", True):
                continue
            self.n_inserted += 1
            super().add(obs[i:i + 1], next_obs[i:i + 1], action[i:i + 1],
                        np.asarray(reward)[i:i + 1], np.asarray(done)[i:i + 1], [info])


def build_mix_env(tag="ma_arcmask_pohull_geo6", n_agents=10, n_learner=5,
                  frozen_model="models/sac_arcmask_pohull_geo6_wsa_geo6_seed0",
                  frozen_algo="sac", slot_seed=0, monitor_path=None,
                  frozen=None, **env_kwargs):
    """The full stack. Returns ``(venv, mix, raw, frozen)``.

    ``venv`` is what SB3 trains on (``VecMonitor`` over ``MixVecEnv``); ``mix`` is the
    mixture wrapper, kept for its slot map and purity counters.
    """
    raw = build_zoo_env(tag, n_agents=n_agents, **env_kwargs)
    flat = FlattenObsRaw(raw)
    env = ss.black_death_v3(flat)
    markov = ss.pettingzoo_env_to_vec_env_v1(env)
    sb3env = SB3VecEnvWrapper(markov)
    if frozen is None:
        frozen = FrozenCoPlayer(frozen_model, frozen_algo)
    mix = MixVecEnv(sb3env, markov, raw, flat, frozen,
                    n_learner=n_learner, slot_seed=slot_seed)
    # `n_learner=0` is the all-frozen fidelity configuration: a zero-width vector
    # environment, which `VecMonitor` cannot wrap (SB3 reads `render_mode` off sub-env 0).
    # That configuration is driven directly and never trains, so the monitor is dropped.
    venv = mix if n_learner == 0 else VecMonitor(mix, filename=monitor_path)
    return venv, mix, raw, frozen


def flat_obs_dim(raw):
    return int(spaces.flatten_space(raw.observation_space(raw.possible_agents[0])).shape[0])
