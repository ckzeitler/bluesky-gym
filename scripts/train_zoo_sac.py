"""
Multi-agent SAC trainer on the shaped-reward zoo env (parameter sharing).

Same SuperSuit stack as ``train_zoo_shaped.py``'s IPPO (a single PettingZoo
ParallelEnv exposed as N homogeneous sub-envs behind one shared policy, required
because BlueSky is a process singleton) -- but with SB3 ``SAC`` instead of
``PPO``. This is the off-policy analogue of IPPO: parameter-shared, independent
learners, no centralised critic. ``CLAUDE.md`` flags off-policy + parameter
sharing + non-stationary co-players as a known MA instability risk that the
single-agent SAC result does not automatically extend past -- this run is the
test of that, not an assumed win.

``black_death_v3`` keeps a dead (already-landed) agent's sub-env alive with
dummy zero-reward transitions for the rest of the episode, so the VecEnv always
exposes exactly ``n_agents`` sub-envs -- SB3-counted timesteps are therefore
``n_agents`` per real BlueSky env step, not a variable count. **Every step count in
this script is in SB3 units**; the real-env-step number is printed alongside at
startup and written on every telemetry row, because that is the unit
``T_budget_MA`` has to be recorded in (``MA_PORT_ORDER.md`` §8.3).

``--env`` selects the environment tag, built through
``bluesky_zoo.competition.build.build_zoo_env`` -- the same dispatcher the eval
harness uses, so eval parity is structural rather than conventional
(``MA_PORT_ORDER.md`` §2.2). The realized configuration is printed at startup.

Run (from repo root):
    python -m scripts.train_zoo_sac --seed 0 --timesteps 2000000 --n-agents 10
    python -m scripts.train_zoo_sac --env ma_arcmask_pohull_geo6 --seed 0 \
        --timesteps 50000000 --checkpoint-freq 250000 --label geo6
"""
import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import supersuit as ss
import torch
from gymnasium import spaces
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.logger import configure as configure_logger
from stable_baselines3.common.vec_env import VecEnvWrapper, VecMonitor
from supersuit.vector.sb3_vector_wrapper import SB3VecEnvWrapper

from bluesky_zoo.competition.build import build_zoo_env, describe_zoo_env, ZOO_ENV_TAGS
from scripts.buffer_occupancy_callback import BufferOccupancyCallback
from scripts.ma_metrics_callback import MAMetricsCallback
from scripts.train_zoo_shaped import FlattenObs

#: Tags carrying the `_global` joint-state key. `--algo graph_critic_sac` requires one of
#: these and refuses anything else: without `_global` the centralised critic has no joint
#: state to read, and the failure would otherwise be a silent slice of local features.
CENTRAL_TAGS = ("ma_arcmask_pohull_geo6_central",)


class Float32Obs(VecEnvWrapper):
    """Cast the flat observation to float32, and say so in the observation space.

    The competition Dict spaces are float64, so ``spaces.flatten_space`` hands SB3 a
    float64 Box and the replay buffer allocates float64 storage. The flat-critic arm never
    noticed: SB3's ``preprocess_obs`` calls ``.float()`` inside every features extractor,
    so its policy always saw float32 anyway. The graph critic does notice, twice -- it
    reads the buffer tensors directly rather than through ``preprocess_obs``, and MPS has
    no float64 at all, so the **rollout** path dies in ``obs_as_tensor`` before any of the
    training code runs.

    Casting here rather than at sample time is numerically the same thing (one float64 ->
    float32 rounding either way, on values that are float64 only because the space says
    so) and additionally halves the 288-wide buffer from 1.4 GB to 0.7 GB. Applied only on
    the ``graph_critic_sac`` path, so every existing ``--algo sac`` invocation is
    untouched.
    """

    def __init__(self, venv):
        sp = venv.observation_space
        super().__init__(venv, observation_space=spaces.Box(
            sp.low.astype(np.float32), sp.high.astype(np.float32),
            sp.shape, dtype=np.float32))

    @staticmethod
    def _cast_infos(infos):
        # SB3 reads `terminal_observation` back out of the infos in `_store_transition`;
        # leaving it float64 puts the one observation per episode that matters most back
        # on the path this wrapper exists to fix.
        for info in infos:
            t = info.get("terminal_observation")
            if t is not None:
                info["terminal_observation"] = np.asarray(t, dtype=np.float32)
        return infos

    def reset(self):
        return np.asarray(self.venv.reset(), dtype=np.float32)

    def step_wait(self):
        obs, rew, done, infos = self.venv.step_wait()
        return np.asarray(obs, dtype=np.float32), rew, done, self._cast_infos(infos)


# Same starting point as the SA track (ALGORITHM_TRACKS.md §4), MlpPolicy since
# FlattenObs + black_death_v3 require a flat Box, not the Dict obs SA used.
SAC_KWARGS = dict(
    buffer_size=300_000, learning_starts=10_000, batch_size=256,
    tau=0.005, gamma=0.99, ent_coef="auto", learning_rate=3e-4,
    train_freq=(10, "step"), gradient_steps=10,     # UTD = 1.0
    policy_kwargs=dict(net_arch=[256, 256]),
)


def make_vec_env(tag="ma_shaped", n_agents=10, progress_weight=1.0,
                 intrusion_scale=1.0, restricted_scale=1.0, sector_exit_scale=1.0,
                 d_heading=45.0, action_frequency=10, shield_margin_nm=None,
                 monitor_path=None, return_raw=False, float32_obs=False):
    """The MA-SAC SuperSuit stack, with the env constructed through the tag builder."""
    raw = build_zoo_env(tag, n_agents=n_agents, progress_weight=progress_weight,
                        intrusion_scale=intrusion_scale,
                        restricted_scale=restricted_scale,
                        sector_exit_scale=sector_exit_scale,
                        d_heading=d_heading, action_frequency=action_frequency,
                        shield_margin_nm=shield_margin_nm)
    env = FlattenObs(raw)
    env = ss.black_death_v3(env)
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = SB3VecEnvWrapper(env)
    if float32_obs:
        env = Float32Obs(env)
    venv = VecMonitor(env, filename=monitor_path)
    return (venv, raw) if return_raw else venv


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", default="ma_shaped", choices=list(ZOO_ENV_TAGS),
                   help="environment tag, built through bluesky_zoo.competition.build. "
                        "Default ma_shaped is the pre-existing MA-SAC anchor, so the "
                        "flagless invocation is unchanged.")
    p.add_argument("--algo", default="sac", choices=["sac", "graph_critic_sac"],
                   help="`sac` is the E2 anchor (parameter-shared independent learners) "
                        "and is the default, so every existing invocation is unchanged. "
                        "`graph_critic_sac` is MA_GRAPH_CRITIC_ORDER.md's centralised "
                        "graph critic; it requires a _central env tag.")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--timesteps", type=int, default=2_000_000,
                   help="SB3 timesteps (= n_agents per real env step). For the E2 run "
                        "this is set effectively unbounded: the run is stopped by the "
                        "user, not by the counter (MA_PORT_ORDER.md §8.1).")
    p.add_argument("--n-agents", type=int, default=10)
    p.add_argument("--progress-weight", type=float, default=1.0)
    p.add_argument("--safety-scale", type=float, default=1.0,
                   help="base multiplier for intrusion/restricted/sector penalties "
                        "(each stored as -1.0*scale), matching train_competition_sac.py's "
                        "convention")
    p.add_argument("--intrusion-scale", type=float, default=None,
                   help="override multiplier for the intrusion penalty (default: --safety-scale)")
    p.add_argument("--restricted-scale", type=float, default=None,
                   help="override multiplier for the restricted-area penalty (default: --safety-scale)")
    p.add_argument("--sector-penalty", type=float, default=None,
                   help="override multiplier for the sector-exit penalty (default: --safety-scale). "
                        "Kept as --sector-penalty (not --sector-exit-scale) for backward "
                        "compatibility with the seed 0-2 runs already reported in ALGO_SAC_MA.md.")
    p.add_argument("--label", default="", help="tag inserted into the model name")
    p.add_argument("--models-dir", default=os.path.join(REPO_ROOT, "models"))
    p.add_argument("--logs-dir", default=os.path.join(REPO_ROOT, "logs"))
    p.add_argument("--gamma", type=float, default=SAC_KWARGS["gamma"])
    p.add_argument("--gradient-steps", type=int, default=SAC_KWARGS["gradient_steps"])
    p.add_argument("--train-freq", type=int, default=SAC_KWARGS["train_freq"][0],
                   help="gradient update every N *vector* steps. SB3's off-policy "
                        "collector counts vec steps, and the SuperSuit stack presents this "
                        "env as n_agents sub-envs, so one vec step is n_agents "
                        "transitions: the achieved update-to-data ratio is "
                        "gradient_steps / (train_freq * n_agents), NOT gradient_steps / "
                        "train_freq. The default 10 reproduces the MA-SAC anchor exactly "
                        "(UTD 0.10 at 10 agents); --train-freq 1 restores UTD 1.0, the "
                        "single-agent arm's cadence. See MA_PORT_RESULTS.md §5.4.")
    p.add_argument("--ent-coef", default=SAC_KWARGS["ent_coef"])
    p.add_argument("--net-arch", default="256,256")
    p.add_argument("--buffer-size", type=int, default=SAC_KWARGS["buffer_size"])
    p.add_argument("--learning-starts", type=int, default=SAC_KWARGS["learning_starts"])
    p.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    p.add_argument("--torch-threads", type=int, default=1)
    p.add_argument("--d-heading", type=float, default=45.0,
                   help="max heading command magnitude in degrees; coupled to "
                        "--action-frequency through turn-rate limits (CLAUDE.md)")
    p.add_argument("--action-frequency", type=int, default=10,
                   help="simulated seconds integrated per decision step")
    p.add_argument("--shield-margin-nm", type=float, default=None,
                   help="pin the arc-mask hull buffer in NM. Default None keeps the "
                        "auto-formula max(1.0, 1.5*v*af/1852), which is "
                        "action_frequency-dependent -- so varying --action-frequency "
                        "silently varies the margin too. Pin it to isolate af.")
    p.add_argument("--stream-seed", type=int, default=None,
                   help="seed the scenario stream. Default None reproduces the historical "
                        "behaviour of every native MA arm: CompetitionZooEnv.reset draws "
                        "its generator from OS entropy when no seed is given, and neither "
                        "this trainer nor the SuperSuit stack ever passed one, so the "
                        "training scenario sequence was irreproducible. Seeding it does "
                        "not change the distribution, only which draw is taken -- but it "
                        "does make two runs comparable scenario-for-scenario. Never pass "
                        "the dev-eval seed (2024) or 42.")
    p.add_argument("--checkpoint-freq", type=int, default=0,
                   help="if >0, save a checkpoint every N SB3 timesteps (= N/n_agents "
                        "real env steps) to <models-dir>/checkpoints/<tag>/")
    args = p.parse_args()
    if args.algo == "graph_critic_sac" and args.env not in CENTRAL_TAGS:
        p.error(f"--algo graph_critic_sac requires a joint-state env tag "
                f"({', '.join(CENTRAL_TAGS)}); got --env {args.env}")

    torch.set_num_threads(args.torch_threads)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # The env tag already carries its own `ma_` prefix; strip it so the run tag reads
    # `ma_sac_arcmask_pohull_geo6_...` rather than `ma_sac_ma_arcmask_...`.
    env_slug = args.env[3:] if args.env.startswith("ma_") else args.env
    algo_slug = "sac" if args.algo == "sac" else "gcsac"
    tag = (f"ma_{algo_slug}_{env_slug}"
           f"{('_' + args.label) if args.label else ''}_seed{args.seed}")
    log_dir = os.path.join(args.logs_dir, tag)
    os.makedirs(log_dir, exist_ok=True)

    intrusion_scale = args.intrusion_scale if args.intrusion_scale is not None else args.safety_scale
    restricted_scale = args.restricted_scale if args.restricted_scale is not None else args.safety_scale
    sector_scale = args.sector_penalty if args.sector_penalty is not None else args.safety_scale

    # NB: do NOT pass seed= to SAC -- SB3 would call venv.seed(), which
    # SuperSuit's MarkovVectorEnv doesn't implement (same trap as train_zoo_shaped.py).
    venv, raw_env = make_vec_env(
        args.env, n_agents=args.n_agents, progress_weight=args.progress_weight,
        intrusion_scale=abs(intrusion_scale), restricted_scale=abs(restricted_scale),
        sector_exit_scale=abs(sector_scale), d_heading=args.d_heading,
        action_frequency=args.action_frequency, shield_margin_nm=args.shield_margin_nm,
        monitor_path=os.path.join(log_dir, "monitor.csv"), return_raw=True,
        float32_obs=(args.algo == "graph_critic_sac"))

    if args.stream_seed is not None:
        if args.stream_seed in (42, 2024):
            p.error("--stream-seed 42 is the scored eval sequence and 2024 is the dev-eval "
                    "sequence; training on either destroys the evaluation it is scored on")
        # Seeding the raw env installs `_np_random`; every later reset arrives from the
        # SuperSuit stack without a seed, and `reset` only reseeds when a seed is given or
        # the generator is missing, so the stream continues deterministically from here.
        raw_env.reset(seed=args.stream_seed)
        # The warm-up phase (`learning_starts`) acts by `action_space.sample()`, whose
        # generator is seeded from OS entropy unless something seeds it. SB3 would do it
        # inside `set_random_seed` if a `seed=` were passed to the model, which this
        # trainer deliberately cannot do (SuperSuit's MarkovVectorEnv has no `.seed()`),
        # so it is done here. Without this the first ~3 episodes are different random
        # walks and two same-stream runs diverge before the first gradient step.
        venv.action_space.seed(args.stream_seed)
        print(f"[train_zoo_sac] scenario stream seeded with {args.stream_seed}, action "
              f"space sampler seeded with {args.stream_seed} "
              f"(the historical default is unseeded -- OS entropy)")
    else:
        print("[train_zoo_sac] scenario stream UNSEEDED (OS entropy), as in every "
              "previous native MA arm; this run is not reproducible scenario-for-scenario")

    ent_coef = args.ent_coef
    try:
        ent_coef = float(ent_coef)
    except ValueError:
        pass

    sac_kwargs = dict(SAC_KWARGS)
    sac_kwargs.update(
        gamma=args.gamma, gradient_steps=args.gradient_steps, ent_coef=ent_coef,
        train_freq=(args.train_freq, "step"),
        buffer_size=args.buffer_size, learning_starts=args.learning_starts,
        policy_kwargs=dict(net_arch=[int(w) for w in args.net_arch.split(",")]),
    )

    # NB: do NOT pass seed= here -- SB3's SAC._setup_model() calls
    # self.env.seed(seed) unconditionally when a seed is given, and SuperSuit's
    # MarkovVectorEnv has no .seed() (see the module docstring's spawn-trap
    # analogue and train_zoo_shaped.py's identical comment). Global np/torch
    # seeding above is sufficient.
    if args.algo == "sac":
        model = SAC("MlpPolicy", venv, device=args.device, verbose=1, **sac_kwargs)
        gstart = gstop = 0
    else:
        # The `_global` offsets come from the *flattened* space, never from key order:
        # gymnasium sorts Dict keys and `_global` therefore leads rather than trails
        # (MA_GRAPH_CRITIC_ORDER.md §1.1). Asserted here and again inside SliceExtractor.
        from scripts.graph_critic_sac import GraphCriticSAC, GraphCriticSACPolicy
        from bluesky_zoo.competition.competition_geo_central import global_slice
        dict_space = raw_env.observation_space(raw_env.possible_agents[0])
        gstart, gstop = global_slice(venv.observation_space, dict_space)
        model = GraphCriticSAC(GraphCriticSACPolicy, venv, device=args.device,
                               verbose=1, n_agents=args.n_agents,
                               global_start=gstart, global_stop=gstop, **sac_kwargs)
    if args.stream_seed is not None:
        # SAC's warm-up samples from *its own* copy of the action space, not the env's.
        model.action_space.seed(args.stream_seed)
    sb3_logger = configure_logger(log_dir, ["stdout", "csv"])
    model.set_logger(sb3_logger)

    print(f"[train_zoo_sac] {tag}: {args.timesteps} SB3 timesteps "
          f"(~{args.timesteps // args.n_agents} real env steps), {args.n_agents} agents, "
          f"device={args.device}, gamma={args.gamma}, gradient_steps={args.gradient_steps}, "
          f"ent_coef={ent_coef}, net_arch={sac_kwargs['policy_kwargs']['net_arch']}, "
          f"intrusion_scale={intrusion_scale}, restricted_scale={restricted_scale}, "
          f"sector_scale={sector_scale}")
    # The realized env, not the tag's advertised one: every geometry, mask and guidance
    # switch that actually took effect. A tag whose builder branch missed a switch is
    # invisible in the line above and obvious in this one (MA_PORT_ORDER.md §2.2).
    print(f"[train_zoo_sac] realized env: {describe_zoo_env(args.env, raw_env)}")
    if args.algo == "graph_critic_sac":
        from bluesky_zoo.competition.competition_geo_central import GLOBAL_PER_AGENT
        crit = model.policy.critic
        q0 = crit.q_networks[0]
        n_par = sum(p.numel() for p in crit.parameters())
        actor_in = model.policy.actor.features_extractor.local_dim
        # Every one of these is derived, never asserted from a literal: an off-by-one in
        # the slice would show up here as a wrong actor input dim rather than as a policy
        # that quietly trains on twelve joint-state floats it should never see.
        print(f"[train_zoo_sac] critic: {type(crit).__name__} x "
              f"{crit.n_critics}, hops={len(q0.hop_layers)}, "
              f"node_in={q0.node_in} (local {q0.local_dim} + action {q0.act_dim} + "
              f"global block {GLOBAL_PER_AGENT}), parameters {n_par:,}")
        print(f"[train_zoo_sac] _global slice [{gstart}, {gstop}) of "
              f"{venv.observation_space.shape[0]}; GLOBAL_PER_AGENT={GLOBAL_PER_AGENT}; "
              f"actor input dim {actor_in}")
        assert actor_in == venv.observation_space.shape[0] - (gstop - gstart)
    # The quantity that silently differed from the single-agent arm and had to be measured
    # post hoc on the first run (MA_PORT_RESULTS.md §5.4). Printed so it can never again be
    # a property of a run that nobody knew it had.
    utd = args.gradient_steps / (args.train_freq * args.n_agents)
    print(f"[train_zoo_sac] update-to-data: train_freq=({args.train_freq}, 'step') x "
          f"{args.n_agents} agents = {args.train_freq * args.n_agents} transitions per "
          f"update burst; gradient_steps={args.gradient_steps} => achieved UTD = {utd:.3f} "
          f"(single-agent arm of record: 0.99)")

    callbacks = []
    metrics_csv = os.path.join(log_dir, "ma_metrics.csv")
    callbacks.append(MAMetricsCallback(metrics_csv, n_agents=args.n_agents))
    print(f"[train_zoo_sac] scored-metric telemetry -> {metrics_csv} "
          f"(one row per real episode; env_steps and sb3_steps on every row)")

    # MA_BUFFER_ORDER.md §3. Unconditional and cheap (one CSV row per real episode, no
    # buffer traversal), so every future MA run records its own retention rather than
    # having it reconstructed post hoc -- which is exactly how the 30,000-row figure had
    # to be recovered for E2, UTD 1.0, frozen-mix and the graph critic.
    occ_csv = os.path.join(log_dir, "buffer_occupancy.csv")
    callbacks.append(BufferOccupancyCallback(occ_csv, n_agents=args.n_agents))
    rb = model.replay_buffer
    print(f"[train_zoo_sac] replay buffer: requested buffer_size={args.buffer_size:,}, "
          f"n_envs={rb.n_envs} => {rb.buffer_size:,} joint rows "
          f"(SB3 divides by n_envs); obs arrays "
          f"{rb.observations.nbytes / 1e9 + rb.next_observations.nbytes / 1e9:.2f} GB; "
          f"run writes {args.timesteps // args.n_agents:,} rows, so it "
          f"{'wraps' if args.timesteps // args.n_agents > rb.buffer_size else 'never wraps'}")
    print(f"[train_zoo_sac] buffer occupancy telemetry -> {occ_csv}")

    if args.checkpoint_freq > 0:
        from stable_baselines3.common.callbacks import CheckpointCallback
        ckpt_dir = os.path.join(args.models_dir, "checkpoints", tag)
        os.makedirs(ckpt_dir, exist_ok=True)
        # CheckpointCallback's save_freq counts callback invocations, i.e. real
        # env.step() calls (once per underlying BlueSky step, since black_death_v3
        # advances all n_agents sub-envs together) -- NOT SB3-counted timesteps
        # (num_timesteps, which increases by n_agents per call). --checkpoint-freq
        # is specified in timestep units (matching the SA trainer's convention and
        # this script's own --timesteps), so it must be divided down here.
        save_freq_calls = max(1, args.checkpoint_freq // args.n_agents)
        callbacks.append(CheckpointCallback(save_freq=save_freq_calls,
                                            save_path=ckpt_dir, name_prefix="ckpt"))
        print(f"[train_zoo_sac] checkpointing every {args.checkpoint_freq} SB3 steps "
              f"(= {save_freq_calls} real env steps) to {ckpt_dir}")

    model.learn(total_timesteps=args.timesteps, progress_bar=False,
                callback=CallbackList(callbacks))

    os.makedirs(args.models_dir, exist_ok=True)
    out = os.path.join(args.models_dir, f"sac_{tag}")
    model.save(out)
    print(f"[train_zoo_sac] saved {out}.zip")
    venv.close()


if __name__ == "__main__":
    main()
