"""
Single-agent SAC trainer for the competition env (Algorithm track A, ALGORITHM_TRACKS.md §4).

Hypothesis: conflicts are rare events and PPO discards every rollout after a single
update; an off-policy learner with a replay buffer revisits each rare high-cost
transition many times, and SAC's automatic entropy tuning targets a fixed entropy
rather than letting policy std drift with the safety-penalty scale (see CLAUDE.md
§Algorithm prior and IMPROVEMENT_PLAN.md §1.1).

Reuses ``make_raw_env`` / ``build_env`` from ``train_competition_sa.py`` unchanged --
same env tags, same RNG hygiene, same n_envs>1 SubprocVecEnv path. SB3 ``MultiInputPolicy``
consumes the Dict obs directly, same as PPO.

Per §3.1: train against ``shield_shaped`` primarily; run one seed on ``base_shaped``
as a sanity check.

Run (from repo root):
    python -m scripts.train_competition_sac --env shield_shaped --seed 0 --timesteps 1000000
"""
import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.logger import configure as configure_logger

from scripts.train_competition_sa import make_raw_env, build_env, ROLLOUT_TRANSITIONS  # noqa: F401
from scripts.competition_metrics_callback import CompetitionMetricsCallback


# Starting point from ALGORITHM_TRACKS.md §4. optimize_memory_usage is NOT set --
# incompatible with Dict observations (SB3 DictReplayBuffer). At ~131 floats/obs
# (measured on shield_shaped) a 300k buffer is ~630MB (obs + next_obs, float64) --
# comfortable, no need to shrink before launching.
SAC_KWARGS = dict(
    buffer_size=300_000, learning_starts=10_000, batch_size=256,
    tau=0.005, gamma=0.99, ent_coef="auto", learning_rate=3e-4,
    train_freq=(10, "step"), gradient_steps=10,     # UTD = 1.0, tune down if slow
    policy_kwargs=dict(net_arch=[256, 256]),
)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", choices=["base", "v1", "base_shaped", "v1_shaped", "kin_shaped",
                                     "geom_shaped", "goalrel_shaped", "shield_shaped",
                                     "arcmask_shaped", "arcmask_traffic",
                                     "arcmask_pohull", "arcmask_gyield",
                                     "arcmask_pgy", "arcmask_pohull_geo",
                                     "arcmask_pohull_geo3",
                                     "arcmask_pohull_geo4",
                                     "arcmask_pohull_geo5",
                                     "arcmask_pohull_geo6"], required=True)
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
    p.add_argument("--d-heading", type=float, default=45.0)
    p.add_argument("--action-frequency", type=int, default=10)
    p.add_argument("--shield-margin-nm", type=float, default=None,
                   help="pin the shield/arc-mask hull buffer in NM. Default None keeps "
                        "CompetitionEnvShield's auto-formula max(1.0, 1.5*v*af/1852), "
                        "which is action_frequency-dependent -- so varying --action-"
                        "frequency silently varies the margin too (the Task 3 af=20 "
                        "confound, AF20_COMMITMENT_TEST.md). Pin it to isolate af.")
    p.add_argument("--shield-escape-persist-steps", type=int, default=None,
                   help="shield_shaped only: override CompetitionEnvShield's "
                        "escape_persist_steps default (currently 10)")
    p.add_argument("--label", default="",
                   help="optional tag inserted into model/log names, e.g. a sweep id")
    p.add_argument("--models-dir", default=os.path.join(REPO_ROOT, "models"))
    p.add_argument("--logs-dir", default=os.path.join(REPO_ROOT, "logs"))
    # n_envs default is 1: SAC's train_freq=(10, "step") semantics under a VecEnv are
    # non-obvious in SB3's off-policy collector (it counts *vec* steps, not per-env
    # steps, so n_envs>1 silently changes the gradient-to-env-step ratio the §4
    # starting point assumes). Keep n_envs=1 until that's verified.
    p.add_argument("--n-envs", type=int, default=1)
    p.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"],
                   help="CLAUDE.md records GPU as a measured null for these net sizes "
                        "(MPS slower than CPU below width 512); default cpu.")
    p.add_argument("--torch-threads", type=int, default=1)
    p.add_argument("--gamma", type=float, default=SAC_KWARGS["gamma"],
                   help="episode is ~100 decisions; 0.99 gives an effective horizon "
                        "roughly equal to episode length (sweep: 0.99, 0.995)")
    p.add_argument("--gradient-steps", type=int, default=SAC_KWARGS["gradient_steps"],
                   help="UTD ratio numerator; sweep 5/10/20")
    p.add_argument("--ent-coef", default=SAC_KWARGS["ent_coef"],
                   help="'auto' or a fixed float")
    p.add_argument("--net-arch", default=None,
                   help="comma-separated hidden widths, e.g. 400,300 (default "
                        "256,256 with --features flat). With --features attn the "
                        "extractor does the representational work and the only "
                        "accepted value is 256; anything else is refused rather "
                        "than silently overridden by policy_kwargs.")
    p.add_argument("--features", choices=["flat", "attn"], default="flat",
                   help="`flat` is SB3's CombinedExtractor: every observation key "
                        "flattened and concatenated, the deployed default. `attn` "
                        "is NET_ATTN_SPEC.md §2's entity-attention extractor -- "
                        "ego-query attention over per-type token sets, "
                        "permutation-invariant over the intruder and obstacle "
                        "slots. Policy-side only: the env, observation space, "
                        "reward and mask are identical either way.")
    p.add_argument("--buffer-size", type=int, default=SAC_KWARGS["buffer_size"])
    p.add_argument("--learning-starts", type=int, default=SAC_KWARGS["learning_starts"])
    p.add_argument("--relabel-executed", action="store_true",
                   help="WS-B item 1: store the heading the shield actually flew in the "
                        "replay buffer instead of the one the policy proposed. Critic-only "
                        "fix; a no-op on envs without a shield. Training-loop change only "
                        "-- the env class and parameters are unchanged, so the eval env "
                        "needs no matching flag.")
    p.add_argument("--checkpoint-freq", type=int, default=0,
                   help="if >0, save a checkpoint every N env steps to "
                        "<models-dir>/checkpoints/<tag>/ (0 = final model only). "
                        "Lets the scored metrics be evaluated at multiple points "
                        "during training per TESTING.md's Reporting standard.")
    args = p.parse_args()

    # §3: the --net-arch flag and the extractor's policy_kwargs must not be able to
    # fight each other silently, so an incompatible combination is refused here
    # rather than overridden downstream.
    if args.features == "attn":
        if args.net_arch not in (None, "256"):
            p.error(f"--features attn pins net_arch=[256] (NET_ATTN_SPEC.md §3); got "
                    f"--net-arch {args.net_arch!r}. Drop the flag or pass 256.")
        net_arch = [256]
        from scripts.attn_extractor import EntityAttentionExtractor
        # Passed explicitly, not left to the SB3 default -- and False, which is
        # also what SACPolicy defaults to, but stating it is the point: the first
        # attempt ran shared and starved. Under sharing SB3 puts the extractor in
        # the ACTOR optimizer only (SACPolicy._build filters "features_extractor"
        # out of the critic's parameter list) and ContinuousCritic.forward computes
        # features under set_grad_enabled(False) -- "Learn the features extractor
        # using the policy loss only". The critic then fits Q-heads on a frozen
        # random projection. Unshared, each network shapes its own features, which
        # is what the zero-parameter flat extractor effectively gave the baseline.
        # NET_ATTN_SPEC.md §3, second correction of record.
        policy_kwargs = dict(net_arch=net_arch,
                             features_extractor_class=EntityAttentionExtractor,
                             features_extractor_kwargs={},
                             share_features_extractor=False)
    else:
        net_arch = [int(w) for w in (args.net_arch or "256,256").split(",")]
        policy_kwargs = dict(net_arch=net_arch)

    torch.set_num_threads(args.torch_threads)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    tag = f"{args.env}{('_' + args.label) if args.label else ''}_seed{args.seed}"
    log_dir = os.path.join(args.logs_dir, f"sac_{tag}")
    restricted_scale = args.restricted_scale if args.restricted_scale is not None else args.safety_scale
    sector_exit_scale = args.sector_exit_scale if args.sector_exit_scale is not None else args.safety_scale
    is_arcmask = args.env.startswith("arcmask_")
    env = build_env(args.env, args.seed, log_dir, n_envs=args.n_envs,
                    float32_obs=False,   # cpu-only track; keep obs float64, matches eval path
                    expose_executed=args.relabel_executed,
                    expose_arcmask=is_arcmask,
                    progress_weight=args.progress_weight,
                    intrusion_scale=args.safety_scale, restricted_scale=restricted_scale,
                    sector_exit_scale=sector_exit_scale,
                    d_heading=args.d_heading, action_frequency=args.action_frequency,
                    shield_escape_persist_steps=args.shield_escape_persist_steps,
                    shield_margin_nm=args.shield_margin_nm)

    ent_coef = args.ent_coef
    try:
        ent_coef = float(ent_coef)
    except ValueError:
        pass  # leave as "auto"

    sac_kwargs = dict(SAC_KWARGS)
    sac_kwargs.update(
        gamma=args.gamma, gradient_steps=args.gradient_steps, ent_coef=ent_coef,
        buffer_size=args.buffer_size, learning_starts=args.learning_starts,
        policy_kwargs=policy_kwargs,
    )

    if args.relabel_executed:
        if args.env != "shield_shaped":
            raise ValueError("--relabel-executed only has an effect on --env shield_shaped")
        from scripts.shield_relabel import RelabelSAC
        algo_cls = RelabelSAC
    else:
        algo_cls = SAC
    model = algo_cls("MultiInputPolicy", env, device=args.device, seed=args.seed,
                     verbose=1, **sac_kwargs)
    # §7.4 wants an entropy-coefficient trace and critic loss -- SB3 only emits those
    # through its own Logger (train/ent_coef, train/critic_loss); Monitor/VecMonitor
    # only captures episode returns. Wire CSV explicitly (the PPO trainer never did
    # this and lost the diagnostic).
    sb3_logger = configure_logger(log_dir, ["stdout", "csv"])
    model.set_logger(sb3_logger)

    # De-duplicated by tensor identity: with share_features_extractor=True the actor
    # and the critic hold the *same* extractor object, so summing the two parameter
    # lists would count it twice and report the unshared figure. Target networks are
    # excluded -- that is the convention the flat baseline's 332,806 is quoted under.
    _seen_params = {}
    for _module in (model.policy.actor, model.policy.critic):
        for p_ in _module.parameters():
            _seen_params[id(p_)] = p_.numel()
    n_trainable = sum(_seen_params.values())
    print(f"[train] sac_{tag}: {args.timesteps} steps, n_envs={args.n_envs}, "
          f"device={args.device}, gamma={args.gamma}, gradient_steps={args.gradient_steps}, "
          f"ent_coef={ent_coef}, net_arch={net_arch}, features={args.features}, "
          f"buffer_size={args.buffer_size}, relabel_executed={args.relabel_executed}")
    # §3 asks for the exact count at launch: this arm's bet is structure at roughly
    # constant capacity, and Task 3's finding was that capacity itself hurts.
    print(f"[train] trainable parameters (actor + critic, target excluded): "
          f"{n_trainable} "
          f"(share_features_extractor="
          f"{getattr(model.policy, 'share_features_extractor', None)})")
    # Print the REALIZED env geometry, not the flags. The shield margin auto-scales
    # with action_frequency unless pinned, and a silently-doubled margin is exactly
    # the failure that confounded Task 3's af=20 cell -- it is invisible in the flag
    # list and only shows up as an unexplained result hours later.
    try:
        print(f"[train] realized env: action_frequency="
              f"{env.get_attr('action_frequency')[0]}, d_heading="
              f"{env.get_attr('d_heading')[0]}, shield_margin_nm="
              f"{env.get_attr('_shield')[0].margin_nm:.4f}")
        # The geometry switches too, not just the flag list: every membership test that
        # selects per-obstacle hulls and the traffic mask is keyed on the exact tag
        # string, so a new tag that misses one trains a differently-shaped env under
        # the right label and nothing above would show it (GEODESIC_SHAPING.md, and
        # the AF20 margin confound before it).
        print(f"[train] realized geometry: per_obstacle_hulls="
              f"{env.get_attr('per_obstacle_hulls')[0]}, traffic_mask="
              f"{env.get_attr('traffic_mask')[0]}, graded_yield="
              f"{env.get_attr('graded_yield')[0]}")
    except (AttributeError, IndexError):
        pass   # envs without a shield (base/v1/shaped tags)
    try:
        # GEODESIC_SHAPING.md: the potential's graph, built at reset. A node count of
        # zero would mean a geodesic run whose potential is euclidean throughout.
        geo = env.get_attr('_geo')[0]
        print(f"[train] realized potential: geodesic, nodes={geo['n_nodes']}, "
              f"edges={geo['n_edges']}, inflate_nm="
              f"{env.get_attr('geo_inflate_nm')[0]}, build_ms="
              f"{1e3 * geo['build_time_s']:.2f}")
    except (AttributeError, IndexError, KeyError, TypeError):
        pass   # euclidean-potential tags

    # Always on: reads info already produced by the fixed scoring layer at each
    # episode boundary, no extra env steps. See competition_metrics_callback.py for
    # what it logs and the caveats (stochastic training actions, training-seed
    # scenario stream != held-out eval sequence).
    callbacks = [CompetitionMetricsCallback()]
    if is_arcmask:
        # WSA_SPEC §7. A counter stuck at zero looks exactly like "the mask never
        # engaged", so these are always on for the arc-mask tag, never optional.
        from scripts.arcmask_logging import ArcMaskStatsCallback
        callbacks.append(ArcMaskStatsCallback())
    if args.checkpoint_freq > 0:
        from stable_baselines3.common.callbacks import CheckpointCallback
        ckpt_dir = os.path.join(args.models_dir, "checkpoints", f"sac_{tag}")
        os.makedirs(ckpt_dir, exist_ok=True)
        callbacks.append(CheckpointCallback(save_freq=args.checkpoint_freq,
                                            save_path=ckpt_dir, name_prefix="ckpt"))
        print(f"[train] checkpointing every {args.checkpoint_freq} steps to {ckpt_dir}")

    model.learn(total_timesteps=args.timesteps, progress_bar=False, callback=callbacks)

    os.makedirs(args.models_dir, exist_ok=True)
    out = os.path.join(args.models_dir, f"sac_{tag}")
    model.save(out)
    print(f"[train] saved {out}.zip")
    env.close()


if __name__ == "__main__":
    main()
