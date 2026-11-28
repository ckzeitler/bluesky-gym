"""
Single-agent PPO trainer for the competition env (Build order Step 1+).

Trains one PPO policy on either the base ``CompetitionEnv`` (``--env base``) or the
Step-1 ``CompetitionEnvV1`` (``--env v1``), with identical hyperparameters so a
base-vs-v1 comparison isolates the observation change. Uses SB3 ``MultiInputPolicy``
(consumes the Dict obs directly). CSV logging only — no TensorBoard (removed from
this environment); metrics land in ``logs/<tag>_seed<seed>/``.

Run (from repo root):
    python -m scripts.train_competition_sa --env v1 --seed 0 --timesteps 1000000

BlueSky is a process-global singleton, so one env per process — launch seeds/configs
as independent processes to parallelise.
"""
import argparse
import os
import sys

# Ensure the local competition-branch packages win over any stale site-packages copy.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from scripts.competition_metrics_callback import CompetitionMetricsCallback


def make_raw_env(tag, seed, progress_weight=1.0,
                 intrusion_scale=1.0, restricted_scale=1.0, sector_exit_scale=1.0,
                 d_heading=45.0, action_frequency=10, shield_escape_persist_steps=None,
                 shield_margin_nm=None):
    """Construct one competition env. Called in-process (n_envs=1) or in a child."""
    # independent multipliers on the intrusion / restricted-area / sector-exit penalties (-1*scale each)
    sp = dict(intrusion_penalty=-1.0 * intrusion_scale,
              restricted_area_penalty=-1.0 * restricted_scale,
              sector_exit_penalty=-1.0 * sector_exit_scale)
    # d_heading/action_frequency are coupled through turn-rate limits (CLAUDE.md) and
    # must be swept jointly; passed to every env so the sweep isn't tag-specific.
    mdp = dict(d_heading=d_heading, action_frequency=action_frequency)
    # Explicit buffer override for the shield/arc-mask geometry. Default None keeps
    # CompetitionEnvShield's auto-formula max(1.0, 1.5*v*af/1852), which is
    # af-dependent -- so any run that varies action_frequency silently varies the
    # margin too (the Task 3 af=20 confound, AF20_COMMITMENT_TEST.md). Pinning it
    # makes action_frequency a single test variable.
    margin_kw = {} if shield_margin_nm is None else dict(shield_margin_nm=shield_margin_nm)
    if tag == "base":
        from bluesky_gym.envs.competition_env import CompetitionEnv
        env = CompetitionEnv(**mdp)
    elif tag == "v1":
        from bluesky_gym.envs.competition_env_v1 import CompetitionEnvV1
        env = CompetitionEnvV1(**mdp)
    elif tag == "base_shaped":
        from bluesky_gym.envs.competition_env_shaped import CompetitionEnvShaped
        env = CompetitionEnvShaped(progress_weight=progress_weight, **sp, **mdp)
    elif tag == "v1_shaped":
        from bluesky_gym.envs.competition_env_shaped import CompetitionEnvV1Shaped
        env = CompetitionEnvV1Shaped(progress_weight=progress_weight, **sp, **mdp)
    elif tag == "kin_shaped":
        from bluesky_gym.envs.competition_env_kin import CompetitionEnvKinShaped
        env = CompetitionEnvKinShaped(progress_weight=progress_weight, **sp, **mdp)
    elif tag == "geom_shaped":
        from bluesky_gym.envs.competition_env_geom import CompetitionEnvGeomShaped
        env = CompetitionEnvGeomShaped(progress_weight=progress_weight, **sp, **mdp)
    elif tag == "goalrel_shaped":
        from bluesky_gym.envs.competition_env_goalrel import CompetitionEnvGoalRelShaped
        env = CompetitionEnvGoalRelShaped(progress_weight=progress_weight, **sp, **mdp)
    elif tag == "shield_shaped":
        from bluesky_gym.envs.competition_env_shield import CompetitionEnvShield
        shield_kw = {}
        if shield_escape_persist_steps is not None:
            shield_kw["shield_escape_persist_steps"] = shield_escape_persist_steps
        env = CompetitionEnvShield(progress_weight=progress_weight, **sp, **mdp,
                                   **shield_kw, **margin_kw)
    elif tag == "arcmask_shaped":
        # WS-A: the shield's override replaced by continuous action masking. Same
        # hull geometry as shield_shaped (it subclasses CompetitionEnvShield), so
        # the WS-A comparison isolates mask-vs-override; the escape-persistence
        # flag has no meaning here and is deliberately not forwarded.
        from bluesky_gym.envs.competition_env_arcmask import CompetitionEnvArcMask
        env = CompetitionEnvArcMask(progress_weight=progress_weight, **sp, **mdp,
                                    **margin_kw)
    elif tag in ("arcmask_traffic", "arcmask_pohull", "arcmask_gyield", "arcmask_pgy"):
        # WSA_SPEC §2c: the same class with the velocity-obstacle traffic mask on.
        # A separate tag rather than a flag on `arcmask_shaped` (PLAN.md §2.3 env-tag
        # discipline) -- the action semantics differ, so eval must name it explicitly.
        #
        # THREEARM_HULL_YIELD.md's three arms parameterise that same env with two
        # boolean switches and nothing else; every other constructor argument is
        # bit-identical to `arcmask_traffic` (af=10, d_heading=45, margin auto,
        # tau_s=30, H_t=60, fan, obs, reward), which is what makes the four cells a
        # factorial rather than four different envs.
        #   arcmask_pohull -> Arm A: per-obstacle hulls, all-or-nothing yield
        #   arcmask_gyield -> Arm B: cluster hulls, graded yield
        #   arcmask_pgy    -> Arm C: both
        from bluesky_gym.envs.competition_env_arcmask import CompetitionEnvArcMask
        env = CompetitionEnvArcMask(
            progress_weight=progress_weight, traffic_mask=True,
            per_obstacle_hulls=tag in ("arcmask_pohull", "arcmask_pgy"),
            graded_yield=tag in ("arcmask_gyield", "arcmask_pgy"),
            **sp, **mdp, **margin_kw)
    elif tag == "arcmask_pohull_geo":
        # GEODESIC_SHAPING.md: `arcmask_pohull` with the geodesic progress potential.
        # Its own explicit branch rather than an entry in the tuple above, because
        # every switch has to be restated: the membership tests that give
        # `arcmask_pohull` its geometry (`tag in ("arcmask_pohull", "arcmask_pgy")`)
        # are all False for this tag, and a silent miss would train a run labelled
        # `wsa_geo` on cluster hulls with the traffic mask off -- invisible in the
        # trainer's startup line, which prints only af/d_heading/margin.
        from bluesky_gym.envs.competition_env_geodesic import CompetitionEnvArcMaskGeo
        env = CompetitionEnvArcMaskGeo(
            progress_weight=progress_weight, traffic_mask=True,
            per_obstacle_hulls=True, graded_yield=False,
            **sp, **mdp, **margin_kw)
    elif tag == "arcmask_pohull_geo3":
        # GEODESIC_V3_SEALED.md: v2's potential with sealed-pocket interiors repaired.
        # Explicit branch for the same reason the v2 tag has one -- every geometry switch
        # is keyed on the exact tag string and a silent miss trains a differently-shaped
        # env under the right label.
        from bluesky_gym.envs.competition_env_geodesic3 import CompetitionEnvArcMaskGeo3
        env = CompetitionEnvArcMaskGeo3(
            progress_weight=progress_weight, traffic_mask=True,
            per_obstacle_hulls=True, graded_yield=False,
            **sp, **mdp, **margin_kw)
    elif tag == "arcmask_pohull_geo4":
        # GEODESIC_V4_GRADED.md: graded-cost grid potential + the three route keys. The
        # observation space differs from every other arcmask tag, so eval must name this
        # tag exactly; explicit branch for the same reason the other geo tags have one.
        from bluesky_gym.envs.competition_env_geodesic4 import CompetitionEnvArcMaskGeo4
        env = CompetitionEnvArcMaskGeo4(
            progress_weight=progress_weight, traffic_mask=True,
            per_obstacle_hulls=True, graded_yield=False,
            **sp, **mdp, **margin_kw)
    elif tag == "arcmask_pohull_geo5":
        # GEODESIC_V5_FLOOR.md: the geo4 env with the flyability floor and the heading
        # tie-break on. Observation *semantics* are identical to geo4 -- same keys, same
        # shapes -- but the field behind them differs, so this is its own tag and eval must
        # name it exactly, for the same reason every other geo tag has an explicit branch.
        from bluesky_gym.envs.competition_env_geodesic5 import CompetitionEnvArcMaskGeo5
        env = CompetitionEnvArcMaskGeo5(
            progress_weight=progress_weight, traffic_mask=True,
            per_obstacle_hulls=True, graded_yield=False,
            **sp, **mdp, **margin_kw)
    elif tag == "arcmask_pohull_geo6":
        # GEODESIC_V6_BEARING.md: the geo5 env with the never-empty bearing estimator on.
        # The field, the reward hook and the observation keys are all v5's; what differs is
        # the direction `route_cos`/`route_sin` report at seams and off the domain. Own tag
        # for the usual reason -- a policy trained on one guidance signal must be evaluated
        # against that signal, not a neighbouring one.
        from bluesky_gym.envs.competition_env_geodesic6 import CompetitionEnvArcMaskGeo6
        env = CompetitionEnvArcMaskGeo6(
            progress_weight=progress_weight, traffic_mask=True,
            per_obstacle_hulls=True, graded_yield=False,
            **sp, **mdp, **margin_kw)
    elif tag == "arcmask_pohull_geo6_wedge":
        # DIAG_SLATE_ORDER.md Part 3: `arcmask_pohull_geo6` with the manoeuvre wedge
        # on the traffic mask and nothing else changed. Its own explicit branch for
        # this builder's stated reason -- every geometry switch is keyed on the exact
        # tag string, so a membership test would silently build cluster hulls under
        # the right label, and the trainer's startup line prints af/d_heading/margin,
        # not the switches.
        from bluesky_gym.envs.competition_env_geodesic6 import CompetitionEnvArcMaskGeo6
        from core.safety_filter import WEDGE_OFFSETS_DEG
        env = CompetitionEnvArcMaskGeo6(
            progress_weight=progress_weight, traffic_mask=True,
            per_obstacle_hulls=True, graded_yield=False,
            traffic_wedge_deg=WEDGE_OFFSETS_DEG,
            **sp, **mdp, **margin_kw)
    else:
        raise ValueError(f"unknown --env {tag!r}")
    # Seed the scenario RNG stream per training seed so different seeds see
    # different training scenarios (eval uses a separate held-out seed).
    env.reset(seed=seed)
    return env


def build_env(tag, seed, log_dir, n_envs=1, float32_obs=False, expose_executed=False,
              expose_arcmask=False, **kw):
    """Return a VecEnv.

    n_envs == 1  -> DummyVecEnv, byte-for-byte the pre-existing single-env path
                    (SB3 auto-wrapped it the same way). This is the regression anchor.
    n_envs > 1   -> SubprocVecEnv. BlueSky's globals (bs.sim/bs.traf/bs.stack) are a
                    singleton *per process*, so each child gets its own simulator;
                    'spawn' is forced because under 'fork' the child would inherit an
                    already-bs.init-ed module (and fork is the Linux default).

    expose_arcmask adds the ArcMaskInfo wrapper (WS-A §7) on the same terms.

    expose_executed adds the ExecutedActionInfo wrapper (WS-B item 1): extra ``info``
    keys only, so obs/action spaces and dynamics are unchanged and this does not make
    the env a different tag for eval-parity purposes. Applied inside _wrap so it lands
    in the child processes on the SubprocVecEnv path too, where ``info`` is the only
    channel back across the process boundary.
    """
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
    from stable_baselines3.common.vec_env import VecMonitor

    os.makedirs(log_dir, exist_ok=True)

    def _wrap(env):
        # float32 obs are required for any non-CPU device: MPS has no float64 and
        # the rollout buffer inherits its dtype from the observation space.
        if float32_obs:
            from scripts.hybrid_device import Float32Obs
            env = Float32Obs(env)
        if expose_executed:
            from scripts.shield_relabel import ExecutedActionInfo
            env = ExecutedActionInfo(env)
        if expose_arcmask:
            # WS-A §7 counters. Same rationale as expose_executed: extra ``info``
            # keys only, so obs/action spaces and dynamics are untouched and the
            # eval env needs no matching flag.
            from scripts.arcmask_logging import ArcMaskInfo
            env = ArcMaskInfo(env)
        return env

    if n_envs == 1:
        env = _wrap(make_raw_env(tag, seed, **kw))
        return DummyVecEnv([lambda: Monitor(
            env, filename=os.path.join(log_dir, "monitor.csv"))])

    def _factory(rank):
        def _init():
            if REPO_ROOT not in sys.path:      # spawn does not inherit sys.path edits
                sys.path.insert(0, REPO_ROOT)
            # Distinct scenario stream per worker, deterministic given --seed.
            return _wrap(make_raw_env(tag, seed + 1000 * rank, **kw))
        return _init

    venv = SubprocVecEnv([_factory(i) for i in range(n_envs)], start_method="spawn")
    # VecMonitor (not per-env Monitor) so episode stats survive the process boundary.
    return VecMonitor(venv, filename=os.path.join(log_dir, "monitor.csv"))


# Identical PPO hyperparameters for base and v1 (fair paired comparison).
# n_steps is the PER-ENV rollout length; ROLLOUT_TRANSITIONS is what must stay
# constant across n_envs so batch_size keeps its meaning and PPO sees the same
# amount of data per update (see TESTING.md Tier 2: equal budget, paired eval).
ROLLOUT_TRANSITIONS = 2048
PPO_KWARGS = dict(
    n_steps=2048, batch_size=256, n_epochs=10,
    gamma=0.99, gae_lambda=0.95, clip_range=0.2,
    ent_coef=0.0, learning_rate=3e-4,
    policy_kwargs=dict(net_arch=[128, 128]),
)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", choices=["base", "v1", "base_shaped", "v1_shaped", "kin_shaped",
                                     "geom_shaped", "goalrel_shaped", "shield_shaped",
                                     "arcmask_shaped", "arcmask_traffic", "arcmask_pohull",
                                     "arcmask_gyield", "arcmask_pgy", "arcmask_pohull_geo",
                                     "arcmask_pohull_geo3", "arcmask_pohull_geo4",
                                     "arcmask_pohull_geo5", "arcmask_pohull_geo6"],
                   required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--timesteps", type=int, default=1_000_000)
    p.add_argument("--progress-weight", type=float, default=1.0,
                   help="reward per NM of goal-distance closed (shaped envs only)")
    p.add_argument("--safety-scale", type=float, default=1.0,
                   help="base multiplier for both safety penalties (shaped envs)")
    p.add_argument("--restricted-scale", type=float, default=None,
                   help="override multiplier for the restricted-area penalty (default: --safety-scale)")
    p.add_argument("--sector-exit-scale", type=float, default=None,
                   help="override multiplier for the sector-exit penalty (default: --safety-scale)")
    p.add_argument("--d-heading", type=float, default=45.0,
                   help="max heading command magnitude in degrees (W1: for goalrel_shaped this "
                        "is the max deviation from direct-to-goal track, not a per-step turn "
                        "rate -- coupled to --action-frequency, sweep jointly)")
    p.add_argument("--action-frequency", type=int, default=10,
                   help="simulated seconds integrated per decision step")
    p.add_argument("--label", default="",
                   help="optional tag inserted into model/log names, e.g. a sweep id")
    p.add_argument("--models-dir", default=os.path.join(REPO_ROOT, "models"))
    p.add_argument("--logs-dir", default=os.path.join(REPO_ROOT, "logs"))
    p.add_argument("--n-envs", type=int, default=1,
                   help="parallel BlueSky worker processes (1 = original path). "
                        "n_steps is scaled down so the rollout stays "
                        f"{ROLLOUT_TRANSITIONS} transitions.")
    p.add_argument("--device", default="cpu",
                   choices=["auto", "cpu", "mps", "cuda", "hybrid"],
                   help="torch device. 'hybrid' = CPU envs + CPU rollout inference "
                        "+ GPU update, which is the only split that wins for a large "
                        "net (see bench/netsize.csv). CPU is fastest for the shipped "
                        "128x128 MLP.")
    p.add_argument("--torch-threads", type=int, default=1,
                   help="1 keeps N independent runs on N cores cleanly; raise it "
                        "only when a single run owns the machine")
    p.add_argument("--net-arch", default=None,
                   help="comma-separated hidden widths for the policy/value MLP "
                        "(default: PPO_KWARGS' 128,128). Exists so a PPO run can be "
                        "capacity-matched to an SAC arm trained at a different width -- "
                        "train_competition_sac.py has carried the same flag since the "
                        "attention track. Any value other than the default makes the run "
                        "NOT comparable to the repo's earlier 128x128 PPO results.")
    p.add_argument("--checkpoint-freq", type=int, default=0,
                   help="if >0, save a checkpoint every N env steps to "
                        "<models-dir>/checkpoints/<tag>/ (0 = final model only, "
                        "the original behaviour). Lets a scored metric (goal%%, "
                        "intrusion_time, ...) be evaluated at multiple points "
                        "during training, not just at the end -- those metrics "
                        "are never logged during training itself.")
    args = p.parse_args()

    torch.set_num_threads(args.torch_threads)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    tag = f"{args.env}{('_' + args.label) if args.label else ''}_seed{args.seed}"
    log_dir = os.path.join(args.logs_dir, tag)
    restricted_scale = args.restricted_scale if args.restricted_scale is not None else args.safety_scale
    sector_exit_scale = args.sector_exit_scale if args.sector_exit_scale is not None else args.safety_scale
    env = build_env(args.env, args.seed, log_dir, n_envs=args.n_envs,
                    float32_obs=args.device != "cpu",
                    progress_weight=args.progress_weight,
                    intrusion_scale=args.safety_scale, restricted_scale=restricted_scale,
                    sector_exit_scale=sector_exit_scale,
                    d_heading=args.d_heading, action_frequency=args.action_frequency)

    # Hold the rollout size constant across n_envs: PPO collects n_steps *per env*.
    ppo_kwargs = dict(PPO_KWARGS)
    if args.net_arch is not None:
        net_arch = [int(w) for w in args.net_arch.split(",")]
        ppo_kwargs["policy_kwargs"] = dict(PPO_KWARGS["policy_kwargs"], net_arch=net_arch)
    if args.n_envs > 1:
        if ROLLOUT_TRANSITIONS % args.n_envs:
            raise ValueError(f"--n-envs {args.n_envs} must divide {ROLLOUT_TRANSITIONS}")
        ppo_kwargs["n_steps"] = ROLLOUT_TRANSITIONS // args.n_envs

    from scripts.hybrid_device import make_ppo
    model, dev_desc = make_ppo("MultiInputPolicy", env, device=args.device,
                               seed=args.seed, verbose=1, **ppo_kwargs)
    print(f"[train] {tag}: {args.timesteps} steps, n_envs={args.n_envs}, "
          f"n_steps={ppo_kwargs['n_steps']}, device={dev_desc}, "
          f"net_arch={ppo_kwargs['policy_kwargs']['net_arch']}, "
          f"ent_coef={ppo_kwargs['ent_coef']}")
    # Realized geometry, not the flags -- same check train_competition_sac.py prints, and
    # for the same reason: a training env that silently differs from the one the arm is
    # compared against evaluates a different system (GEODESIC_RESULTS.md 12.9).
    raw = env.envs[0].unwrapped if hasattr(env, "envs") else None
    if raw is not None:
        try:
            print(f"[train] realized env: action_frequency={raw.action_frequency}, "
                  f"d_heading={raw.d_heading}, shield_margin_nm={raw._shield.margin_nm:.4f}")
        except AttributeError:
            print(f"[train] realized env: action_frequency={raw.action_frequency}, "
                  f"d_heading={raw.d_heading} (no shield)")

    callbacks = [CompetitionMetricsCallback()]
    if args.checkpoint_freq > 0:
        from stable_baselines3.common.callbacks import CheckpointCallback
        ckpt_dir = os.path.join(args.models_dir, "checkpoints", tag)
        os.makedirs(ckpt_dir, exist_ok=True)
        callbacks.append(CheckpointCallback(save_freq=args.checkpoint_freq,
                                            save_path=ckpt_dir, name_prefix="ckpt"))
        print(f"[train] checkpointing every {args.checkpoint_freq} steps to {ckpt_dir}")

    model.learn(total_timesteps=args.timesteps, progress_bar=False, callback=callbacks)

    os.makedirs(args.models_dir, exist_ok=True)
    out = os.path.join(args.models_dir, f"ppo_{tag}")
    model.save(out)
    print(f"[train] saved {out}.zip")
    env.close()


if __name__ == "__main__":
    main()
