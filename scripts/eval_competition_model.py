"""
Development evaluator for a trained single-agent competition policy.

Runs a saved PPO model deterministically on a fixed HELD-OUT seed (default 2024 —
NOT the scored seed 42, which must never be tuned against) for N episodes, and
writes one row of scored metrics per episode. Because scenario generation draws
only from the env's np_random at reset (independent of the policy), the k-th
episode is the SAME scenario for base and v1 given the same eval seed — so the
resulting CSVs are paired by episode index across configs.

Run (from repo root):
    python -m scripts.eval_competition_model --env v1 --model models/ppo_v1_seed0 \
        --eval-seed 2024 --episodes 200 --out eval/v1_seed0.csv
"""
import argparse
import csv
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch

from scripts.policy_loader import load_policy

METRIC_KEYS = [
    "waypoint_reached", "flight_time",
    "intrusion_events", "intrusion_time",
    "restricted_area_events", "time_in_restricted_area",
    "sector_exit_events", "time_outside_sector",
    "total_reward",
]


def build_env(tag, d_heading=45.0, action_frequency=10, shield_escape_persist_steps=None,
              shield_margin_nm=None, render_mode=None):
    # The eval env only needs matching OBSERVATIONS (scored metrics are reward-
    # independent); shaped variants share obs with their base/v1 parent. EXCEPT
    # goalrel_shaped, which changes the action space -- the eval env must be the
    # same class and use the same d_heading/action_frequency the model was
    # trained with (IMPROVEMENT_PLAN.md W1 / CLAUDE.md's coupled-hyperparameter note).
    if tag in ("base", "base_shaped"):
        from bluesky_gym.envs.competition_env import CompetitionEnv
        return CompetitionEnv(render_mode=render_mode)
    if tag in ("v1", "v1_shaped"):
        from bluesky_gym.envs.competition_env_v1 import CompetitionEnvV1
        return CompetitionEnvV1(render_mode=render_mode)
    if tag == "kin_shaped":
        from bluesky_gym.envs.competition_env_kin import CompetitionEnvKinShaped
        return CompetitionEnvKinShaped(render_mode=render_mode)
    if tag == "geom_shaped":
        from bluesky_gym.envs.competition_env_geom import CompetitionEnvGeomShaped
        return CompetitionEnvGeomShaped(render_mode=render_mode)
    if tag == "goalrel_shaped":
        from bluesky_gym.envs.competition_env_goalrel import CompetitionEnvGoalRelShaped
        return CompetitionEnvGoalRelShaped(d_heading=d_heading, action_frequency=action_frequency,
                                           render_mode=render_mode)
    if tag == "shield_shaped":
        # changes simulator behaviour (heading commands are projected away from
        # static hazards), so -- unlike the other shaped variants -- eval must use
        # this class, not the unshielded parent (IMPROVEMENT_PLAN.md W3).
        # d_heading/action_frequency forwarded (SAC_IMPROVEMENT_PLAN.md Task 3
        # Stage 2 trains shield_shaped at non-default values; the no-arg call
        # below was silently dropping them, always constructing the 45/10 default).
        from bluesky_gym.envs.competition_env_shield import CompetitionEnvShield
        shield_kw = {}
        if shield_escape_persist_steps is not None:
            shield_kw["shield_escape_persist_steps"] = shield_escape_persist_steps
        if shield_margin_nm is not None:
            shield_kw["shield_margin_nm"] = shield_margin_nm
        return CompetitionEnvShield(d_heading=d_heading, action_frequency=action_frequency,
                                    render_mode=render_mode, **shield_kw)
    if tag in ("arcmask_shaped", "arcmask_traffic", "arcmask_pohull", "arcmask_gyield",
               "arcmask_pgy"):
        # Changes both the action semantics (affine remap onto clear arcs) and the
        # observation space, so eval must use this exact class -- PLAN.md §2.3.
        # arcmask_traffic additionally carries WSA_SPEC §2c's velocity-obstacle
        # traffic mask; stage 1 adds no observation key, so the two tags share an
        # observation space and a model trained on one loads on the other.
        from bluesky_gym.envs.competition_env_arcmask import CompetitionEnvArcMask
        # shield_margin_nm must be forwarded for the same reason d_heading/
        # action_frequency are: the parent auto-sizes the hull buffer from
        # action_frequency, so an eval that only matches af still evaluates a
        # different geometry than a training run that pinned the margin
        # (AF20_COMMITMENT_TEST.md -- af=20 auto-yields 2.43 NM, not 1.215).
        margin_kw = ({} if shield_margin_nm is None
                     else dict(shield_margin_nm=shield_margin_nm))
        # THREEARM_HULL_YIELD.md's three arms: same class, two boolean switches, every
        # other parameter identical to `arcmask_traffic`. The switches change simulator
        # behaviour, so eval must set them exactly as training did -- the reason each
        # arm gets its own tag rather than a flag (PLAN.md §2.3 env-tag discipline).
        return CompetitionEnvArcMask(
            d_heading=d_heading, action_frequency=action_frequency,
            traffic_mask=(tag != "arcmask_shaped"),
            per_obstacle_hulls=tag in ("arcmask_pohull", "arcmask_pgy"),
            graded_yield=tag in ("arcmask_gyield", "arcmask_pgy"),
            render_mode=render_mode, **margin_kw)
    if tag == "arcmask_pohull_geo":
        # GEODESIC_SHAPING.md §2. Same env as `arcmask_pohull` with a different
        # potential; the reward does not touch the scored metrics, but the tag exists
        # so a run's training identity is reconstructible at eval (PLAN.md §2.3).
        # Every switch restated explicitly -- see the note in train_competition_sa.py.
        from bluesky_gym.envs.competition_env_geodesic import CompetitionEnvArcMaskGeo
        margin_kw = ({} if shield_margin_nm is None
                     else dict(shield_margin_nm=shield_margin_nm))
        return CompetitionEnvArcMaskGeo(
            d_heading=d_heading, action_frequency=action_frequency,
            traffic_mask=True, per_obstacle_hulls=True, graded_yield=False,
            render_mode=render_mode, **margin_kw)
    if tag == "arcmask_pohull_geo3":
        # GEODESIC_V3_SEALED.md §3. Same env as the v2 tag with the sealed-interior table;
        # eval must name it explicitly (PLAN.md §2.3 env-tag discipline).
        from bluesky_gym.envs.competition_env_geodesic3 import CompetitionEnvArcMaskGeo3
        margin_kw = ({} if shield_margin_nm is None
                     else dict(shield_margin_nm=shield_margin_nm))
        return CompetitionEnvArcMaskGeo3(
            d_heading=d_heading, action_frequency=action_frequency,
            traffic_mask=True, per_obstacle_hulls=True, graded_yield=False,
            render_mode=render_mode, **margin_kw)
    if tag == "arcmask_pohull_geo4":
        # GEODESIC_V4_GRADED.md §3: three extra observation keys, so a model trained here
        # does NOT load on any other tag and vice versa -- the env must match exactly.
        from bluesky_gym.envs.competition_env_geodesic4 import CompetitionEnvArcMaskGeo4
        margin_kw = ({} if shield_margin_nm is None
                     else dict(shield_margin_nm=shield_margin_nm))
        return CompetitionEnvArcMaskGeo4(
            d_heading=d_heading, action_frequency=action_frequency,
            traffic_mask=True, per_obstacle_hulls=True, graded_yield=False,
            render_mode=render_mode, **margin_kw)
    if tag == "arcmask_pohull_geo5":
        # GEODESIC_V5_FLOOR.md: same three keys as geo4, different field behind them. The
        # policy is trained against this field, so evaluating it on the geo4 tag would
        # score a different environment under the same observation space -- the one
        # mismatch this branch exists to prevent.
        from bluesky_gym.envs.competition_env_geodesic5 import CompetitionEnvArcMaskGeo5
        margin_kw = ({} if shield_margin_nm is None
                     else dict(shield_margin_nm=shield_margin_nm))
        return CompetitionEnvArcMaskGeo5(
            d_heading=d_heading, action_frequency=action_frequency,
            traffic_mask=True, per_obstacle_hulls=True, graded_yield=False,
            render_mode=render_mode, **margin_kw)
    if tag == "arcmask_pohull_geo6":
        # GEODESIC_V6_BEARING.md: same field and same three keys as geo5, different
        # estimator behind `route_cos`/`route_sin`. The observation the policy was trained
        # against is the thing that differs, so the tag discipline applies exactly as it
        # does when the space itself changes.
        from bluesky_gym.envs.competition_env_geodesic6 import CompetitionEnvArcMaskGeo6
        margin_kw = ({} if shield_margin_nm is None
                     else dict(shield_margin_nm=shield_margin_nm))
        return CompetitionEnvArcMaskGeo6(
            d_heading=d_heading, action_frequency=action_frequency,
            traffic_mask=True, per_obstacle_hulls=True, graded_yield=False,
            render_mode=render_mode, **margin_kw)
    if tag == "arcmask_pohull_geo6_wedge":
        # DIAG_SLATE_ORDER.md Part 3: `arcmask_pohull_geo6` plus the manoeuvre wedge on
        # the traffic mask, nothing else. Explicit branch, every switch restated, for
        # the same reason every geo tag above has one.
        from bluesky_gym.envs.competition_env_geodesic6 import CompetitionEnvArcMaskGeo6
        from core.safety_filter import WEDGE_OFFSETS_DEG
        margin_kw = ({} if shield_margin_nm is None
                     else dict(shield_margin_nm=shield_margin_nm))
        return CompetitionEnvArcMaskGeo6(
            d_heading=d_heading, action_frequency=action_frequency,
            traffic_mask=True, per_obstacle_hulls=True, graded_yield=False,
            traffic_wedge_deg=WEDGE_OFFSETS_DEG,
            render_mode=render_mode, **margin_kw)
    raise ValueError(f"unknown --env {tag!r}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", choices=["base", "v1", "base_shaped", "v1_shaped", "kin_shaped",
                                     "geom_shaped", "goalrel_shaped", "shield_shaped",
                                     "arcmask_shaped", "arcmask_traffic",
                                     "arcmask_pohull", "arcmask_gyield",
                                     "arcmask_pgy", "arcmask_pohull_geo",
                                     "arcmask_pohull_geo3",
                                     "arcmask_pohull_geo4",
                                     "arcmask_pohull_geo5",
                                     "arcmask_pohull_geo6",
                                     "arcmask_pohull_geo6_wedge"], required=True)
    p.add_argument("--model", required=True, help="path to saved model (no .zip)")
    p.add_argument("--algo", default="ppo", choices=["ppo", "sac", "ars", "cpo"],
                   help="which policy_loader entry to use")
    p.add_argument("--d-heading", type=float, default=45.0,
                   help="goalrel_shaped only -- must match the value used in training")
    p.add_argument("--action-frequency", type=int, default=10,
                   help="goalrel_shaped only -- must match the value used in training")
    p.add_argument("--shield-margin-nm", type=float, default=None,
                   help="shield_shaped/arcmask_* only -- must match the value used in "
                        "training. Default None keeps the class auto-formula "
                        "max(1.0, 1.5*v*action_frequency/1852), which is af-dependent.")
    p.add_argument("--shield-escape-persist-steps", type=int, default=None,
                   help="shield_shaped only -- must match the value used in training "
                        "(PLAN.md §2.3 env-tag discipline; default None keeps the class default of 10)")
    p.add_argument("--eval-seed", type=int, default=2024)
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--out", required=True)
    p.add_argument("--config", default=None,
                   help="config label written as a 'config' column (default: --env)")
    p.add_argument("--stochastic", action="store_true",
                   help="sample actions from the policy distribution (model.predict("
                        "deterministic=False)) instead of the default deterministic mode. "
                        "Sampling draws from torch's RNG only, never env.np_random, so the "
                        "scenario sequence for a given --eval-seed is identical to a "
                        "deterministic run and the two remain paired by episode_index. "
                        "torch.manual_seed(--eval-seed) is set for reproducibility of the "
                        "sampled actions themselves.")
    p.add_argument("--log-actions", default=None,
                   help="optional path to write a per-decision-step CSV: episode_index, step, "
                        "action_hdg, action_spd (raw policy output in [-1,1]), hdg/selhdg_trk "
                        "(deg) and cas/selspd (m/s) sampled just before the action is applied, "
                        "plus cas_after (m/s, sampled ~action_frequency seconds later, before "
                        "the next action) for measuring realized vs. commanded speed response.")
    args = p.parse_args()

    torch.set_num_threads(1)
    if args.stochastic:
        torch.manual_seed(args.eval_seed)
    env = build_env(args.env, d_heading=args.d_heading, action_frequency=args.action_frequency,
                    shield_escape_persist_steps=args.shield_escape_persist_steps,
                    shield_margin_nm=args.shield_margin_nm)
    # Realized geometry, not the flags -- an eval env that silently differs from the
    # training env evaluates a different system and the run is wasted (see the
    # matching print in train_competition_sac.py).
    try:
        print(f"[eval] realized env: action_frequency={env.action_frequency}, "
              f"d_heading={env.d_heading}, "
              f"shield_margin_nm={env._shield.margin_nm:.4f}")
    except AttributeError:
        print(f"[eval] realized env: action_frequency={env.action_frequency}, "
              f"d_heading={env.d_heading} (no shield)")
    model = load_policy(args.model, args.algo)

    action_log = None
    action_writer = None
    if args.log_actions:
        os.makedirs(os.path.dirname(os.path.abspath(args.log_actions)), exist_ok=True)
        action_log = open(args.log_actions, "w", newline="")
        action_writer = csv.DictWriter(action_log, fieldnames=[
            "episode_index", "step", "action_hdg", "action_spd",
            "hdg", "selhdg_trk", "cas", "selspd", "cas_after"])
        action_writer.writeheader()

    # tag the CSV with config + which training seed produced this model
    train_tag = os.path.basename(args.model)
    config = args.config if args.config is not None else args.env

    import bluesky as bs

    rows = []
    for ep in range(args.episodes):
        obs, info = env.reset(seed=args.eval_seed if ep == 0 else None)
        term = trunc = False
        step = 0
        while not (term or trunc):
            action, _ = model.predict(obs, deterministic=not args.stochastic)
            if action_writer is not None:
                idx = bs.traf.id2idx(env.agent)
                pre = dict(action_hdg=float(action[0]), action_spd=float(action[1]),
                           hdg=float(bs.traf.hdg[idx]), selhdg_trk=float(bs.traf.ap.trk[idx]),
                           cas=float(bs.traf.cas[idx]), selspd=float(bs.traf.selspd[idx]))
            obs, _, term, trunc, info = env.step(action)
            if action_writer is not None:
                idx = bs.traf.id2idx(env.agent)
                action_writer.writerow({"episode_index": ep, "step": step, **pre,
                                         "cas_after": float(bs.traf.cas[idx])})
            step += 1
        rows.append({"episode_index": ep, "model": train_tag, "env": args.env,
                     "config": config, **{k: info[k] for k in METRIC_KEYS}})
    env.close()
    if action_log is not None:
        action_log.close()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["episode_index", "model", "env", "config"] + METRIC_KEYS)
        w.writeheader()
        w.writerows(rows)
    succ = np.mean([r["waypoint_reached"] for r in rows])
    print(f"[eval] {train_tag} on seed {args.eval_seed}: {args.episodes} eps, "
          f"goal={100*succ:.1f}%, wrote {args.out}")


if __name__ == "__main__":
    main()
