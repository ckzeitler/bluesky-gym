"""
``MA_FROZEN_MIX_ORDER.md``: multi-agent SAC trained against **frozen** expert co-players.

Five of the ten callsigns are flown by the frozen transferred single-agent geo6 policy;
the other five are the learner. The environment, its tag, its reward, its mask and its
scenario stream are untouched -- the mechanism under test is co-player *stationarity*,
and the only thing that moves is who supplies five of the ten action vectors during
training. Evaluation never uses the mixture: the learner is scored as all ten agents.

This is a separate entry point from ``train_zoo_sac.py`` rather than a flag on it. The
mixture changes the shape of the vector environment SB3 sees (five sub-environments, not
ten), the replay buffer class, and the episode boundary semantics; folding three
structural changes behind a flag on the trainer that produced the arms this run is
compared against would put the comparison arms one flag away from being rebuilt wrong.

Units, and the two that are easy to misread
-------------------------------------------

* ``--env-steps`` is **real BlueSky decision steps**, the unit ``T_budget_MA`` is
  recorded in. SB3's own ``num_timesteps`` advances by ``n_learner`` (5) per env step,
  not by ``n_agents`` (10) as it did for E2, because SB3 only sees the learner slots.
  Both counters are printed at startup and written on every telemetry row.
* Checkpoint files are named from ``num_timesteps``, so the file for env step *N* is
  ``ckpt_{5N}_steps.zip`` -- E2's multiplier was 10. The whole mapping is printed at
  startup so no evaluation has to re-derive it.

Run (from repo root):
    python -u -m scripts.train_zoo_sac_frozenmix --seed 0 --env-steps 227125 \
        --checkpoint-freq 25000 --label frozenmix
"""
import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import gc

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.logger import configure as configure_logger

from bluesky_zoo.competition.build import describe_zoo_env, ZOO_ENV_TAGS
from scripts.frozen_mix import PureReplayBuffer, build_mix_env, flat_obs_dim
from scripts.ma_metrics_callback import MAMetricsCallback, SENTINEL

#: E2 verbatim. `train_freq` is the one number that is not: SB3's off-policy collector
#: counts *vector* steps, and this stack presents 5 sub-environments where E2's presented
#: 10, so E2's `train_freq=10` would double the achieved update-to-data ratio. 20 holds
#: it at E2's 0.10 on learner slot-steps -- see the startup print, which states the ratio
#: on both defensible bases.
SAC_KWARGS = dict(
    buffer_size=300_000, learning_starts=10_000, batch_size=256,
    tau=0.005, gamma=0.99, ent_coef="auto", learning_rate=3e-4,
    train_freq=(20, "step"), gradient_steps=10,
    policy_kwargs=dict(net_arch=[256, 256]),
)

#: Scored columns split learner / frozen. Five of ten aircraft are the frontier policy,
#: so a pooled curve is half an expert's behaviour and would pass any smoke gate on the
#: first episode. The split is structural, not a post-hoc filter.
SPLIT_METRICS = ("intrusion_time", "time_in_restricted_area", "time_outside_sector",
                 "intrusion_events", "restricted_area_events", "sector_exit_events",
                 "flight_time", "total_reward")


class MixMetricsCallback(MAMetricsCallback):
    """``MAMetricsCallback`` plus the learner/frozen split and the slot map.

    Two overrides. ``_on_step`` swaps in the *full* ten-agent info list, because SB3 only
    ever hands this callback the five learner slots; ``_summarise`` appends the split
    columns and the purity counters. The parent's pooled columns are untouched and keep
    their meaning, so this run's ``ma_metrics.csv`` stays readable by the same plotter.
    """

    def __init__(self, csv_path, mix, buffer, n_agents=10, **kw):
        super().__init__(csv_path, n_agents=n_agents, **kw)
        self.mix = mix
        self.buffer = buffer
        self._last_inserted = 0
        self._purity_failures = 0

    def _on_step(self):
        saved = self.locals.get("infos")
        self.locals["infos"] = self.mix.full_infos
        try:
            return super()._on_step()
        finally:
            self.locals["infos"] = saved

    def _summarise(self, rows):
        out = super()._summarise(rows)
        perm = np.asarray(self.mix.prev_perm, dtype=int)
        n_l = self.mix.n_learner
        learner = perm[:n_l].tolist()
        groups = {"learner": learner, "frozen": perm[n_l:].tolist()}
        out["slot_map"] = "".join("L" if i in set(learner) else "F"
                                  for i in range(self.n_agents))

        def col(name, idx):
            return np.array([float(rows[i].get(f"final_{name}", np.nan)) for i in idx],
                            dtype=np.float64)

        for g, idx in groups.items():
            if not idx:
                continue
            reached = col("waypoint_reached", idx)
            out[f"{g}_n"] = len(idx)
            out[f"{g}_goal_pct"] = 100.0 * float(reached.mean())
            out[f"{g}_goal_count"] = int(reached.sum())
            cost = np.zeros(len(idx))
            for k in SPLIT_METRICS:
                v = col(k, idx)
                out[f"{g}_{k}_mean"] = float(v.mean())
            for k in ("intrusion_time", "time_in_restricted_area", "time_outside_sector"):
                cost = cost + col(k, idx)
            out[f"{g}_safety_cost_mean"] = float(cost.mean())
            # Per agent x 10: the agent-set-equivalent unit `plot_ma_progress`'s
            # reference levels and E2's `safety_cost_total` are stated in, so a 5-agent
            # learner curve is readable against them without arithmetic at reading time.
            out[f"{g}_safety_cost_total10"] = 10.0 * float(cost.mean())
            flight = col("flight_time", idx)
            succ = flight[reached > 0.5]
            out[f"{g}_flight_time_success_mean"] = (float(succ.mean()) if succ.size
                                                    else float("nan"))
            failed = reached < 0.5
            cf = col("clean_failure", idx)
            out[f"{g}_clean_failure_rate"] = (float(cf.sum() / failed.sum())
                                              if failed.sum() else float("nan"))
            out[f"{g}_unsolvable"] = float(col("unsolvable", idx).sum())

        # Buffer purity, asserted per episode rather than trusted. SB3 calls this
        # callback before `_store_transition` for the current step, and the current step
        # is the all-dummy crossing step, so the delta below covers exactly the finished
        # episode's steps.
        inserted = self.buffer.n_inserted - self._last_inserted
        self._last_inserted = self.buffer.n_inserted
        expected = self.mix.last_episode_live_steps
        out["inserted_transitions"] = inserted
        out["live_learner_steps"] = expected
        if inserted != expected:
            self._purity_failures += 1
            raise AssertionError(
                f"buffer purity violated at episode {self._episode}: inserted "
                f"{inserted} transitions, learner slots were live for {expected} steps")
        return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", default="ma_arcmask_pohull_geo6", choices=list(ZOO_ENV_TAGS))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--env-steps", type=int, default=227_125,
                   help="budget in REAL env steps (T_budget_MA). SB3 timesteps are "
                        "n_learner x this.")
    p.add_argument("--n-agents", type=int, default=10)
    p.add_argument("--n-learner", type=int, default=5)
    p.add_argument("--frozen-model",
                   default=os.path.join(REPO_ROOT, "models",
                                        "sac_arcmask_pohull_geo6_wsa_geo6_seed0"))
    p.add_argument("--frozen-algo", default="sac", choices=["sac", "ppo", "ars", "cpo"])
    p.add_argument("--slot-seed", type=int, default=0,
                   help="seed of the dedicated slot-assignment generator; never the "
                        "environment's own stream (CLAUDE.md RNG hygiene)")
    p.add_argument("--env-seed", type=int, default=None,
                   help="pin the training scenario stream. Default None reproduces E2, "
                        "whose stream was unseeded. Never 42.")
    p.add_argument("--label", default="frozenmix")
    p.add_argument("--models-dir", default=os.path.join(REPO_ROOT, "models"))
    p.add_argument("--logs-dir", default=os.path.join(REPO_ROOT, "logs"))
    p.add_argument("--gamma", type=float, default=SAC_KWARGS["gamma"])
    p.add_argument("--gradient-steps", type=int, default=SAC_KWARGS["gradient_steps"])
    p.add_argument("--train-freq", type=int, default=SAC_KWARGS["train_freq"][0])
    p.add_argument("--ent-coef", default=SAC_KWARGS["ent_coef"])
    p.add_argument("--net-arch", default="256,256")
    p.add_argument("--buffer-size", type=int, default=SAC_KWARGS["buffer_size"])
    p.add_argument("--learning-starts", type=int, default=SAC_KWARGS["learning_starts"])
    p.add_argument("--batch-size", type=int, default=SAC_KWARGS["batch_size"])
    p.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    p.add_argument("--torch-threads", type=int, default=1)
    p.add_argument("--d-heading", type=float, default=45.0)
    p.add_argument("--action-frequency", type=int, default=10)
    p.add_argument("--checkpoint-freq", type=int, default=25_000,
                   help="checkpoint every N REAL env steps")
    args = p.parse_args()
    assert args.env_seed != 42, "seed 42 is the scored set (CLAUDE.md RNG hygiene)"

    torch.set_num_threads(args.torch_threads)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    env_slug = args.env[3:] if args.env.startswith("ma_") else args.env
    tag = f"ma_sac_{env_slug}{('_' + args.label) if args.label else ''}_seed{args.seed}"
    log_dir = os.path.join(args.logs_dir, tag)
    os.makedirs(log_dir, exist_ok=True)

    venv, mix, raw_env, frozen = build_mix_env(
        tag=args.env, n_agents=args.n_agents, n_learner=args.n_learner,
        frozen_model=args.frozen_model, frozen_algo=args.frozen_algo,
        slot_seed=args.slot_seed, monitor_path=os.path.join(log_dir, "monitor.csv"),
        d_heading=args.d_heading, action_frequency=args.action_frequency)

    ent_coef = args.ent_coef
    try:
        ent_coef = float(ent_coef)
    except ValueError:
        pass

    sac_kwargs = dict(SAC_KWARGS)
    sac_kwargs.update(
        gamma=args.gamma, gradient_steps=args.gradient_steps, ent_coef=ent_coef,
        train_freq=(args.train_freq, "step"), batch_size=args.batch_size,
        buffer_size=args.buffer_size, learning_starts=args.learning_starts,
        policy_kwargs=dict(net_arch=[int(w) for w in args.net_arch.split(",")]),
    )
    # NB: do NOT pass seed= -- SB3 would call venv.seed(), which the SuperSuit stack
    # under this wrapper does not implement (the trap train_zoo_sac.py documents twice).
    model = SAC("MlpPolicy", venv, device=args.device, verbose=1, **sac_kwargs)

    # Buffer purity, axis two. Frozen-slot transitions cannot reach the buffer at all --
    # SB3 never sees those sub-environments -- but `black_death_v3`'s post-goal dummies
    # arrive on the learner slots and have to be filtered. n_envs=1 so `buffer_size` is
    # a transition count, the same total capacity E2's `300_000 // 10` per-env buffer had.
    model.replay_buffer = None      # free SB3's 5-env buffer before allocating ours
    gc.collect()
    model.replay_buffer = PureReplayBuffer(
        args.buffer_size, model.observation_space, model.action_space,
        device=model.device, n_envs=1, optimize_memory_usage=False,
        handle_timeout_termination=True)

    sb3_logger = configure_logger(log_dir, ["stdout", "csv"])
    model.set_logger(sb3_logger)

    if args.env_seed is not None:
        # Pin the scenario stream before SB3's own reset. SB3 resets again in
        # `_setup_learn`, which keeps the seeded generator and simply draws the next
        # scenario, so the stream stays deterministic and starts one scenario in.
        mix.reset(seed=args.env_seed)

    sb3_steps = args.env_steps * args.n_learner
    utd_slot = args.gradient_steps / (args.train_freq * args.n_learner)
    print(f"[frozenmix] {tag}")
    print(f"[frozenmix] realized env: {describe_zoo_env(args.env, raw_env)}")
    print(f"[frozenmix] frozen co-player: {frozen.path} ({args.frozen_algo}, "
          f"deterministic, {frozen.n_sa} intruder slots, padded from "
          f"{args.n_agents - 1}); {args.n_learner} learner slots / "
          f"{args.n_agents - args.n_learner} frozen slots, redrawn per episode from "
          f"PCG64({args.slot_seed})")
    print(f"[frozenmix] budget: {args.env_steps:,} real env steps = {sb3_steps:,} SB3 "
          f"timesteps (SB3 counts n_learner={args.n_learner} per env step, not "
          f"n_agents={args.n_agents}); env_seed={args.env_seed}")
    print(f"[frozenmix] update-to-data: train_freq=({args.train_freq}, 'step') x "
          f"{args.n_learner} learner slots = {args.train_freq * args.n_learner} "
          f"learner slot-steps per update burst; gradient_steps={args.gradient_steps} "
          f"=> UTD = {utd_slot:.3f} on learner slot-steps (E2 of record: 0.100). "
          f"On *inserted* transitions the ratio is higher by 1/live-share, because the "
          f"post-goal dummies E2 kept are dropped here; the realized value is reported "
          f"from the telemetry, not predicted.")
    print(f"[frozenmix] gradient updates over the budget: "
          f"~{args.env_steps // args.train_freq * args.gradient_steps:,} "
          f"(E2 of record: 226,120)")
    print(f"[frozenmix] replay buffer: {args.buffer_size:,} transitions, n_envs=1, "
          f"obs_dim={flat_obs_dim(raw_env)}. Its horizon in env steps is "
          f"buffer_size / inserted-per-env-step and is reported from the telemetry -- "
          f"E2's was 300,000/10 = 30,000 env steps.")
    ck = os.path.join(args.models_dir, "checkpoints", tag)
    print(f"[frozenmix] checkpoints every {args.checkpoint_freq:,} real env steps -> {ck}")
    print("[frozenmix] checkpoint name map (real env steps -> file): " + ", ".join(
        f"{n:,}->ckpt_{n * args.n_learner}_steps.zip"
        for n in range(args.checkpoint_freq, args.env_steps + 1, args.checkpoint_freq)))

    metrics_csv = os.path.join(log_dir, "ma_metrics.csv")
    callbacks = [MixMetricsCallback(metrics_csv, mix, model.replay_buffer,
                                    n_agents=args.n_agents)]
    print(f"[frozenmix] scored-metric telemetry -> {metrics_csv} (learner_* / frozen_* "
          f"splits, slot_map, and the per-episode purity counters)")
    os.makedirs(ck, exist_ok=True)
    callbacks.append(CheckpointCallback(save_freq=args.checkpoint_freq, save_path=ck,
                                        name_prefix="ckpt"))

    model.learn(total_timesteps=sb3_steps, progress_bar=False,
                callback=CallbackList(callbacks))

    os.makedirs(args.models_dir, exist_ok=True)
    out = os.path.join(args.models_dir, f"sac_{tag}")
    model.save(out)
    buf = model.replay_buffer
    print(f"[frozenmix] saved {out}.zip")
    print(f"[frozenmix] purity: {buf.n_inserted:,} of {buf.n_offered:,} offered learner "
          f"slot-steps inserted ({100.0 * buf.n_inserted / max(buf.n_offered, 1):.1f} %); "
          f"episodes {mix.n_episodes:,}; learner live steps "
          f"{mix.n_live_learner_steps:,} of {mix.n_learner_slot_steps:,}")
    if buf.n_inserted:
        per_env_step = buf.n_inserted / max(mix.n_learner_slot_steps / args.n_learner, 1)
        print(f"[frozenmix] realized inserted-per-env-step {per_env_step:.3f} => buffer "
              f"horizon {args.buffer_size / per_env_step:,.0f} env steps; realized UTD "
              f"on inserted transitions "
              f"{(args.gradient_steps / (args.train_freq * per_env_step)):.3f}")
    venv.close()


if __name__ == "__main__":
    main()
