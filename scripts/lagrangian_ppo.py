"""PPO-Lagrangian (Track C, ``docs/competition/ALGORITHM_TRACKS.md`` §6).

Not true CPO -- CPO's trust-region-with-constraint-projection is substantially
more implementation work and most of the benefit is in the dual (Lagrangian)
formulation, which this implements directly: a second value head estimates
the expected *cost* (primarily ``Delta(intrusion_time)``, see
``scripts/cost_wrapper.py``), its own GAE gives a cost advantage, and a
PID controller (Stooke, Achiam & Abbeel 2020) sets the Lagrange multiplier
``lambda`` from the gap between the rollout's realised episodic cost and the
constraint level ``d`` -- no reward-weight tuning, the safety objective is
specified as a target, not a price.

This module is a ``PPO`` subclass. Per the spawn trap documented in
``flatten_concat_obs.py``/``ALGO_SAC.md`` §4, it must stay its own importable
module and never be defined inline in a ``-m``-invoked script, or a
``SubprocVecEnv`` child reconstructs it "by value" via cloudpickle and can
silently lose overrides.
"""
import numpy as np
import torch as th
from torch.nn import functional as F
from typing import NamedTuple

from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import DictRolloutBuffer
from stable_baselines3.common.policies import BasePolicy, MultiInputActorCriticPolicy
from stable_baselines3.common.utils import explained_variance, obs_as_tensor


class PIDLagrangian:
    """PID controller on the constraint violation, used to set ``lambda``
    directly each iteration (Stooke et al. 2020) rather than a fixed-step dual
    ascent (which the doc explicitly asks to avoid -- plain ascent oscillates
    badly on episodic constraints; the derivative term damps that overshoot).

    This is a practical/simplified PID-Lagrangian, not a literal
    reproduction of every detail in the paper: the integral term accumulates
    ``k_i * error`` with anti-windup clipping to ``[integral_min, integral_max]``
    (so it can't drive lambda arbitrarily negative or run away unboundedly),
    and ``lambda`` itself is clamped to be non-negative. State (``integral``,
    ``prev_error``, ``lam``) persists across iterations, so it is saved and
    restored with the model (see ``LagrangianPPO.save_pid_state`` /
    ``load_pid_state``).
    """

    def __init__(self, cost_limit, k_p=1e-2, k_i=1e-4, k_d=1e-2,
                 integral_min=0.0, integral_max=100.0):
        self.cost_limit = cost_limit
        self.k_p, self.k_i, self.k_d = k_p, k_i, k_d
        self.integral_min, self.integral_max = integral_min, integral_max
        self.integral = 0.0
        self.prev_error = 0.0
        self.lam = 0.0

    def update(self, cost_estimate):
        """One PID step given this rollout's estimated episodic cost. Returns
        (lam, error) -- error = cost_estimate - cost_limit, positive when the
        constraint is violated."""
        error = float(cost_estimate) - self.cost_limit
        self.integral = float(np.clip(self.integral + self.k_i * error,
                                      self.integral_min, self.integral_max))
        derivative = error - self.prev_error
        self.prev_error = error
        self.lam = max(0.0, self.k_p * error + self.integral + self.k_d * derivative)
        return self.lam, error

    def state_dict(self):
        return dict(cost_limit=self.cost_limit, k_p=self.k_p, k_i=self.k_i, k_d=self.k_d,
                    integral=self.integral, prev_error=self.prev_error, lam=self.lam)

    def load_state_dict(self, d):
        for k, v in d.items():
            setattr(self, k, v)


class LagrangianDictRolloutBufferSamples(NamedTuple):
    observations: dict
    actions: th.Tensor
    old_values: th.Tensor
    old_log_prob: th.Tensor
    advantages: th.Tensor
    returns: th.Tensor
    old_cost_values: th.Tensor
    cost_advantages: th.Tensor
    cost_returns: th.Tensor


class LagrangianDictRolloutBuffer(DictRolloutBuffer):
    """``DictRolloutBuffer`` plus a parallel cost trajectory and its own GAE.

    Takes two extra keyword-only args, ``cost_gamma``/``cost_gae_lambda``
    (defaulting to the base class's ``gamma``/``gae_lambda`` if omitted --
    a deliberate simplification, not a claim that sharing the discount is
    theoretically optimal, noted in ``ALGO_CPO.md``), so the cost GAE can be
    configured independently via ``LagrangianPPO``'s constructor. ``add()``
    takes two extra positional args (``cost``, ``cost_value``) versus the
    base class, so callers must go through ``LagrangianPPO.collect_rollouts``
    rather than the base ``OnPolicyAlgorithm.collect_rollouts``.
    """

    def __init__(self, *args, cost_gamma=None, cost_gae_lambda=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.cost_gamma = cost_gamma if cost_gamma is not None else self.gamma
        self.cost_gae_lambda = cost_gae_lambda if cost_gae_lambda is not None else self.gae_lambda

    def reset(self):
        super().reset()
        self.costs = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.cost_values = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.cost_advantages = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.cost_returns = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)

    def add(self, obs, action, reward, episode_start, value, log_prob, cost, cost_value):
        self.costs[self.pos] = np.array(cost)
        self.cost_values[self.pos] = cost_value.clone().cpu().numpy().flatten()
        # base add() increments self.pos and sets self.full -- call last so
        # the index above still refers to the slot being filled this call.
        super().add(obs, action, reward, episode_start, value, log_prob)

    def compute_cost_returns_and_advantage(self, last_cost_values, dones):
        """Mirrors ``RolloutBuffer.compute_returns_and_advantage`` exactly,
        substituting cost for reward -- same TD(lambda)/GAE(lambda) estimator,
        same truncation-at-buffer-end bootstrap via ``last_cost_values``."""
        last_cost_values = last_cost_values.clone().cpu().numpy().flatten()
        last_gae_lam = 0
        for step in reversed(range(self.buffer_size)):
            if step == self.buffer_size - 1:
                next_non_terminal = 1.0 - dones.astype(np.float32)
                next_values = last_cost_values
            else:
                next_non_terminal = 1.0 - self.episode_starts[step + 1]
                next_values = self.cost_values[step + 1]
            delta = self.costs[step] + self.cost_gamma * next_values * next_non_terminal - self.cost_values[step]
            last_gae_lam = delta + self.cost_gamma * self.cost_gae_lambda * next_non_terminal * last_gae_lam
            self.cost_advantages[step] = last_gae_lam
        self.cost_returns = self.cost_advantages + self.cost_values

    def get(self, batch_size=None):
        assert self.full, ""
        indices = np.random.permutation(self.buffer_size * self.n_envs)
        if not self.generator_ready:
            for key, obs in self.observations.items():
                self.observations[key] = self.swap_and_flatten(obs)
            for tensor in ("actions", "values", "log_probs", "advantages", "returns",
                           "cost_values", "cost_advantages", "cost_returns"):
                self.__dict__[tensor] = self.swap_and_flatten(self.__dict__[tensor])
            self.generator_ready = True

        if batch_size is None:
            batch_size = self.buffer_size * self.n_envs
        start_idx = 0
        while start_idx < self.buffer_size * self.n_envs:
            yield self._get_samples(indices[start_idx: start_idx + batch_size])
            start_idx += batch_size

    def _get_samples(self, batch_inds, env=None):
        return LagrangianDictRolloutBufferSamples(
            observations={key: self.to_torch(obs[batch_inds]) for key, obs in self.observations.items()},
            actions=self.to_torch(self.actions[batch_inds].astype(np.float32, copy=False)),
            old_values=self.to_torch(self.values[batch_inds].flatten()),
            old_log_prob=self.to_torch(self.log_probs[batch_inds].flatten()),
            advantages=self.to_torch(self.advantages[batch_inds].flatten()),
            returns=self.to_torch(self.returns[batch_inds].flatten()),
            old_cost_values=self.to_torch(self.cost_values[batch_inds].flatten()),
            cost_advantages=self.to_torch(self.cost_advantages[batch_inds].flatten()),
            cost_returns=self.to_torch(self.cost_returns[batch_inds].flatten()),
        )


class LagrangianMultiInputPolicy(MultiInputActorCriticPolicy):
    """``MultiInputActorCriticPolicy`` (the Dict-obs actor-critic SB3 uses for
    ``MultiInputPolicy``) plus a second linear value head for the cost
    critic, reusing the same ``latent_vf`` the reward value head reads --
    no extra features-extractor or mlp_extractor forward pass, one extra
    ``nn.Linear``. The actor is untouched, so a saved/loaded
    ``LagrangianPPO``'s ``predict()`` already satisfies the eval-harness
    contract (``ALGORITHM_TRACKS.md`` §2) with zero extra wiring.
    """

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.cost_value_net = th.nn.Linear(self.mlp_extractor.latent_dim_vf, 1)
        if self.ortho_init:
            self.cost_value_net.apply(lambda m: self.init_weights(m, gain=1))
        # cost_value_net's params were created after the optimizer in _build();
        # rebuild the optimizer so they're actually included.
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def predict_cost_values(self, obs):
        # Match ActorCriticPolicy.predict_values exactly: dispatch straight to
        # BasePolicy.extract_features with the single (vf) extractor, bypassing
        # ActorCriticPolicy.extract_features's shared/unshared branching (which
        # is for the no-explicit-extractor call path, not this one).
        features = BasePolicy.extract_features(self, obs, self.vf_features_extractor)
        latent_vf = self.mlp_extractor.forward_critic(features)
        return self.cost_value_net(latent_vf)

    def evaluate_actions_and_cost(self, obs, actions):
        """Like ``evaluate_actions`` but also returns the cost-critic value,
        computed from the same ``latent_vf`` -- avoids a second features/mlp
        forward pass for what would otherwise be a second method call."""
        features = self.extract_features(obs)
        if self.share_features_extractor:
            latent_pi, latent_vf = self.mlp_extractor(features)
        else:
            pi_features, vf_features = features
            latent_pi = self.mlp_extractor.forward_actor(pi_features)
            latent_vf = self.mlp_extractor.forward_critic(vf_features)
        distribution = self._get_action_dist_from_latent(latent_pi)
        log_prob = distribution.log_prob(actions)
        values = self.value_net(latent_vf)
        cost_values = self.cost_value_net(latent_vf)
        entropy = distribution.entropy()
        return values, cost_values, log_prob, entropy


class LagrangianPPO(PPO):
    """PPO with a cost critic and a PID-controlled Lagrange multiplier.

    New constructor args beyond ``PPO``: ``cost_limit`` (``d`` in the spec),
    ``pid_kp``/``pid_ki``/``pid_kd`` (PID gains, defaults per §6:
    ``1e-2``/``1e-4``/``1e-2``), ``cost_gamma``/``cost_gae_lambda`` (default to
    ``gamma``/``gae_lambda``), ``cost_vf_coef`` (default = ``vf_coef``),
    ``normalize_cost_advantage`` (default True, independent of
    ``normalize_advantage`` -- §6's trap: "normalise each independently before
    combining or lambda's units become meaningless").
    """

    def __init__(self, policy, env, cost_limit=80.0, pid_kp=1e-2, pid_ki=1e-4, pid_kd=1e-2,
                 cost_gamma=None, cost_gae_lambda=None, cost_vf_coef=None,
                 normalize_cost_advantage=True, rollout_buffer_class=None, **kwargs):
        # cost_limit has a default purely so `LagrangianPPO.load()` -- which
        # constructs a bare, throwaway instance via `cls(policy=..., env=...,
        # _init_setup_model=False)` with none of these kwargs, then overwrites
        # `self.pid` (holding the REAL cost_limit) wholesale from the saved
        # state -- doesn't crash on a missing required argument. The value
        # passed here only matters for a genuinely new training run.
        if rollout_buffer_class is None:
            rollout_buffer_class = LagrangianDictRolloutBuffer
        # Resolve cost_gamma/cost_gae_lambda BEFORE super().__init__(), which is
        # where _setup_model() actually constructs the buffer -- self.gamma
        # doesn't exist yet at this point, so fall back to kwargs/PPO's own
        # defaults (0.99/0.95) the same way PPO itself would.
        resolved_cost_gamma = cost_gamma if cost_gamma is not None else kwargs.get("gamma", 0.99)
        resolved_cost_gae_lambda = cost_gae_lambda if cost_gae_lambda is not None else kwargs.get("gae_lambda", 0.95)
        rollout_buffer_kwargs = dict(kwargs.pop("rollout_buffer_kwargs", None) or {})
        rollout_buffer_kwargs.setdefault("cost_gamma", resolved_cost_gamma)
        rollout_buffer_kwargs.setdefault("cost_gae_lambda", resolved_cost_gae_lambda)
        super().__init__(policy, env, rollout_buffer_class=rollout_buffer_class,
                         rollout_buffer_kwargs=rollout_buffer_kwargs, **kwargs)
        self.cost_gamma = resolved_cost_gamma
        self.cost_gae_lambda = resolved_cost_gae_lambda
        self.cost_vf_coef = cost_vf_coef if cost_vf_coef is not None else self.vf_coef
        self.normalize_cost_advantage = normalize_cost_advantage
        self.pid = PIDLagrangian(cost_limit, k_p=pid_kp, k_i=pid_ki, k_d=pid_kd)
        # Carries the previous rollout's Jc_hat forward when a rollout completes
        # zero episodes (short rollout / long episode edge case) -- dividing by
        # zero completed episodes would otherwise silently corrupt the PID input.
        self._last_jc_hat = 0.0
        self.diagnostics_log = []  # list of dicts, one per train() call (iteration)
        # Settable by the driver after construction: if not None, train() appends
        # (and flushes) one row per iteration directly to this CSV, so the lambda
        # trace is inspectable during a long run rather than only after it ends.
        self.diagnostics_csv_path = None

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps):
        """Copy of ``OnPolicyAlgorithm.collect_rollouts`` (SB3 2.9.0) extended
        to also query the cost critic, read ``infos[i]["cost"]`` /
        ``["episode_cost"]`` (from ``scripts/cost_wrapper.py``), bootstrap
        truncated episodes' cost the same way SB3 bootstraps reward (§6's
        trap: skipping this biases the cost return at every 300-step
        truncation, which is most episodes here), and compute this rollout's
        Jc_hat (mean episodic cost over episodes that completed *within this
        rollout*, not mean per-step cost -- the constraint ``d`` is stated in
        aircraft-seconds per episode)."""
        assert self._last_obs is not None, "No previous observation was provided"
        self.policy.set_training_mode(False)

        n_steps = 0
        rollout_buffer.reset()
        if self.use_sde:
            self.policy.reset_noise(env.num_envs)

        callback.on_rollout_start()

        episode_cost_sum = 0.0
        episode_cost_n = 0
        episode_goal_sum = 0.0

        while n_steps < n_rollout_steps:
            if self.use_sde and self.sde_sample_freq > 0 and n_steps % self.sde_sample_freq == 0:
                self.policy.reset_noise(env.num_envs)

            with th.no_grad():
                obs_tensor = obs_as_tensor(self._last_obs, self.device)
                actions, values, log_probs = self.policy(obs_tensor)
                cost_values = self.policy.predict_cost_values(obs_tensor)
            actions = actions.cpu().numpy()

            clipped_actions = actions
            if isinstance(self.action_space, spaces.Box):
                if self.policy.squash_output:
                    clipped_actions = self.policy.unscale_action(clipped_actions)
                else:
                    clipped_actions = np.clip(actions, self.action_space.low, self.action_space.high)

            new_obs, rewards, dones, infos = env.step(clipped_actions)
            costs = np.array([float(info.get("cost", 0.0)) for info in infos], dtype=np.float32)

            self.num_timesteps += env.num_envs
            callback.update_locals(locals())
            if not callback.on_step():
                return False

            self._update_info_buffer(infos, dones)
            n_steps += 1

            if isinstance(self.action_space, spaces.Discrete):
                actions = actions.reshape(-1, 1)

            for idx, done in enumerate(dones):
                if done and infos[idx].get("terminal_observation") is not None:
                    terminal_obs_tensor = self.policy.obs_to_tensor(infos[idx]["terminal_observation"])[0]
                    if infos[idx].get("TimeLimit.truncated", False):
                        with th.no_grad():
                            terminal_value = self.policy.predict_values(terminal_obs_tensor)[0]
                        rewards[idx] += self.gamma * terminal_value.item()
                        with th.no_grad():
                            terminal_cost_value = self.policy.predict_cost_values(terminal_obs_tensor)[0]
                        costs[idx] += self.cost_gamma * terminal_cost_value.item()
                if done and "episode_cost" in infos[idx]:
                    episode_cost_sum += infos[idx]["episode_cost"]
                    episode_cost_n += 1
                    episode_goal_sum += float(infos[idx].get("waypoint_reached", 0.0))

            rollout_buffer.add(self._last_obs, actions, rewards, self._last_episode_starts,
                              values, log_probs, costs, cost_values)
            self._last_obs = new_obs
            self._last_episode_starts = dones

        with th.no_grad():
            obs_tensor = obs_as_tensor(new_obs, self.device)
            values = self.policy.predict_values(obs_tensor)
            last_cost_values = self.policy.predict_cost_values(obs_tensor)

        rollout_buffer.compute_returns_and_advantage(last_values=values, dones=dones)
        rollout_buffer.compute_cost_returns_and_advantage(last_cost_values=last_cost_values, dones=dones)

        if episode_cost_n > 0:
            self._last_jc_hat = episode_cost_sum / episode_cost_n
            self._last_goal_pct = episode_goal_sum / episode_cost_n
        # else: carry forward the previous estimate (self._last_jc_hat unchanged) --
        # a rollout with zero completed episodes tells us nothing new about Jc_hat.
        self._rollout_n_episodes = episode_cost_n

        callback.update_locals(locals())
        callback.on_rollout_end()
        return True

    def train(self):
        """Copy of ``PPO.train`` (SB3 2.9.0) extended with: the PID dual
        update (once per rollout, using this rollout's Jc_hat, applied before
        the epochs so every epoch this call uses the freshly-updated lambda);
        independently-normalised cost advantages; the combined policy loss
        ``(reward_surrogate + lambda * cost_surrogate) / (1 + lambda)`` (§6);
        and the cost-critic MSE loss added into the total loss with its own
        coefficient."""
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)

        lam, cost_error = self.pid.update(self._last_jc_hat)

        entropy_losses, pg_losses, value_losses, cost_value_losses = [], [], [], []
        clip_fractions = []
        continue_training = True

        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    actions = rollout_data.actions.long().flatten()

                values, cost_values, log_prob, entropy = self.policy.evaluate_actions_and_cost(
                    rollout_data.observations, actions)
                values = values.flatten()
                cost_values = cost_values.flatten()

                advantages = rollout_data.advantages
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
                cost_advantages = rollout_data.cost_advantages
                if self.normalize_cost_advantage and len(cost_advantages) > 1:
                    cost_advantages = (cost_advantages - cost_advantages.mean()) / (cost_advantages.std() + 1e-8)

                ratio = th.exp(log_prob - rollout_data.old_log_prob)

                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * th.clamp(ratio, 1 - clip_range, 1 + clip_range)
                reward_surrogate = -th.min(policy_loss_1, policy_loss_2).mean()

                # Cost surrogate uses max (not min): a conservative/pessimistic
                # bound on the COST increase, mirroring the reward surrogate's
                # pessimistic bound on improvement -- we must not underestimate
                # how much an action could raise the constrained cost.
                cost_loss_1 = cost_advantages * ratio
                cost_loss_2 = cost_advantages * th.clamp(ratio, 1 - clip_range, 1 + clip_range)
                cost_surrogate = th.max(cost_loss_1, cost_loss_2).mean()

                policy_loss = (reward_surrogate + lam * cost_surrogate) / (1.0 + lam)

                pg_losses.append(policy_loss.item())
                clip_fraction = th.mean((th.abs(ratio - 1) > clip_range).float()).item()
                clip_fractions.append(clip_fraction)

                if self.clip_range_vf is None:
                    values_pred = values
                else:
                    values_pred = rollout_data.old_values + th.clamp(
                        values - rollout_data.old_values, -clip_range_vf, clip_range_vf)
                value_loss = F.mse_loss(rollout_data.returns, values_pred)
                value_losses.append(value_loss.item())

                cost_value_loss = F.mse_loss(rollout_data.cost_returns, cost_values)
                cost_value_losses.append(cost_value_loss.item())

                if entropy is None:
                    entropy_loss = -th.mean(-log_prob)
                else:
                    entropy_loss = -th.mean(entropy)
                entropy_losses.append(entropy_loss.item())

                loss = (policy_loss + self.ent_coef * entropy_loss
                        + self.vf_coef * value_loss + self.cost_vf_coef * cost_value_loss)

                with th.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    approx_kl_div = th.mean((th.exp(log_ratio) - 1) - log_ratio).cpu().numpy()
                    approx_kl_divs.append(approx_kl_div)

                if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
                    continue_training = False
                    if self.verbose >= 1:
                        print(f"Early stopping at step {epoch} due to reaching max kl: {approx_kl_div:.2f}")
                    break

                self.policy.optimizer.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()

            self._n_updates += 1
            if not continue_training:
                break

        explained_var = explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten())
        cost_explained_var = explained_variance(self.rollout_buffer.cost_values.flatten(),
                                                self.rollout_buffer.cost_returns.flatten())

        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/cost_value_loss", np.mean(cost_value_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/loss", loss.item())
        self.logger.record("train/explained_variance", explained_var)
        self.logger.record("train/cost_explained_variance", cost_explained_var)
        self.logger.record("train/lambda", lam)
        self.logger.record("train/Jc_hat", self._last_jc_hat)
        self.logger.record("train/cost_error", cost_error)
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
        if self.clip_range_vf is not None:
            self.logger.record("train/clip_range_vf", clip_range_vf)

        row = dict(
            iter=len(self.diagnostics_log) + 1,
            timesteps=self.num_timesteps, lam=lam, Jc_hat=self._last_jc_hat,
            cost_error=cost_error, cost_limit=self.pid.cost_limit,
            pid_integral=self.pid.integral, n_episodes=self._rollout_n_episodes,
            goal_pct=getattr(self, "_last_goal_pct", float("nan")),
            cost_value_loss=float(np.mean(cost_value_losses)),
            cost_explained_variance=float(cost_explained_var),
        )
        self.diagnostics_log.append(row)
        if self.diagnostics_csv_path is not None:
            import csv
            import os
            write_header = not os.path.exists(self.diagnostics_csv_path)
            with open(self.diagnostics_csv_path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row.keys()))
                if write_header:
                    w.writeheader()
                w.writerow(row)

    def save_pid_state(self, path):
        import json
        with open(path, "w") as f:
            json.dump(self.pid.state_dict(), f)

    def load_pid_state(self, path):
        import json
        with open(path) as f:
            self.pid.load_state_dict(json.load(f))
