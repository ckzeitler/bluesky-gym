"""
Official evaluation harness for the competition.

Runs the canonical scoring protocol — the **first 1000 episodes of seed 42** —
and prints the standard metrics table (plus a per-episode CSV you can share so
judges can reproduce the numbers). Seed 42 is set on the first reset only;
subsequent resets continue the same RNG stream, giving a deterministic,
reproducible sequence of scenarios.

Run it as a module from the repo root:

    python -m scripts.evaluate_competition --env sa                 # required track
    python -m scripts.evaluate_competition --env ma                 # stretch track
    python -m scripts.evaluate_competition --env sa --episodes 20   # quick check
    python -m scripts.evaluate_competition --env sa --model my_ppo   # your policy

The two functions in the EDIT block below are the only things a competitor
changes: point `make_env` at your env subclass / wrapper stack, and load your
trained policy in `load_policy`. Everything else — the fixed scoring params,
the scenario distribution, and the metrics — stays as-is.
"""

import argparse
import csv
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np

from bluesky_zoo.competition.build import ZOO_ENV_TAGS
from scripts.policy_loader import load_policy as _load_policy


SEED = 42            # official seed — do not change for a reported run
N_EPISODES = 1000    # official episode count
N_AGENTS_MA = 10     # fixed multi-agent competition config

# The nine scored metrics (produced by the fixed _update_metrics / _get_info).
METRIC_KEYS = [
    "waypoint_reached", "flight_time",
    "intrusion_events", "intrusion_time",
    "restricted_area_events", "time_in_restricted_area",
    "sector_exit_events", "time_outside_sector",
    "total_reward",
]


# ==================== EDIT THESE TWO FOR YOUR SUBMISSION ======================
def make_env(kind, n_agents=N_AGENTS_MA, sa_env_class="base", ma_env_class="base"):
    """Return the environment to evaluate.

    Default = the base competition env. Swap in your own subclass or wrapper
    stack here, e.g. ``return MyObsWrapper(gym.make("CompetitionEnv-v0"))``.
    Do NOT change the fixed scoring params (intrusion_distance, episode_time_limit,
    distance_margin, n_intruders/n_agents, n_obstacles, ...).

    ``sa_env_class`` (single-agent only) lets a submission point at an env
    subclass that changes simulator behaviour via one of the three sanctioned
    hooks (e.g. ``CompetitionEnvShield``'s ``_get_action`` -- CLAUDE.md's Design
    surface) -- the eval env must match whatever the model was actually trained
    on. Kept as a CLI-selectable dict (rather than hardcoding a rewrite of this
    function) so different tracks/checkpoints stay reproducible from one file.
    """
    if kind == "sa":
        if sa_env_class == "base":
            import gymnasium as gym
            import bluesky_gym
            bluesky_gym.register_envs()
            return gym.make("CompetitionEnv-v0")
        if sa_env_class == "shield_shaped":
            from bluesky_gym.envs.competition_env_shield import CompetitionEnvShield
            return CompetitionEnvShield()
        if sa_env_class in ("arcmask_shaped", "arcmask_traffic", "arcmask_pohull",
                            "arcmask_gyield", "arcmask_pgy", "arcmask_pohull_geo",
                            "arcmask_pohull_geo3", "arcmask_pohull_geo4",
                            "arcmask_pohull_geo5", "arcmask_pohull_geo6"):
            # The arc-mask family changes both the action semantics and the
            # observation space, so eval must use the exact training class
            # (PLAN.md §2.3 env-tag discipline). Delegated to the dev-seed
            # harness's own builder rather than re-implementing the switch
            # matrix here: that guarantees the seed-42 confirmation runs
            # byte-for-byte the same environment as every dev-2024 measurement
            # leading up to it, and leaves one place for the tags to be defined.
            # Reward shaping differs from the base env but is scoring-irrelevant
            # -- _update_metrics / _get_info are untouched, as are the fixed
            # scoring params (5 NM, 5 km, 3000 s, 10 intruders, 5 obstacles).
            from scripts.eval_competition_model import build_env
            return build_env(sa_env_class)
        raise ValueError(f"unknown --sa-env-class {sa_env_class!r}")
    if ma_env_class != "base":
        # Same reasoning as the arc-mask single-agent branch above, and the same
        # structure: the multi-agent arc-mask/geodesic family changes the action
        # semantics and the observation space, so eval must construct the exact
        # training class. Delegated to `build_zoo_env` -- the one dispatcher the
        # multi-agent trainer and every dev-seed eval already share
        # (`MA_SEED42_ORDER.md` §2) -- rather than re-implementing the tag switch
        # here. Scoring is untouched: `_update_metrics` / `_get_info`, the 5 NM /
        # 5 km / 3000 s world rules and n_agents/n_obstacles are all unchanged;
        # only reward shaping, the observation and the action mapping differ.
        from bluesky_zoo.competition.build import build_zoo_env
        return build_zoo_env(ma_env_class, n_agents=n_agents)
    from bluesky_zoo.competition_v0 import CompetitionZooEnv
    return CompetitionZooEnv(n_agents=n_agents)


def load_group_policy(model_path, algo, n_agents):
    """Return a ``group_act(observations, live) -> {agent: action}`` for a
    single-agent policy deployed as all N multi-agent agents (zero-shot transfer).

    Imported wholesale from the dev-seed transfer harness (``scripts/eval_sa_in_ma.py``)
    rather than reimplemented: one batched forward pass over the live agents in
    ``env.agents`` order, with that script's 9 -> 10 intruder-slot zero padding on the
    eval side. The batch composition has to be identical, not merely equivalent --
    batching the same policy over a different number of agents shifts the output at
    the 1e-16 level and closed-loop flight amplifies it into whole-second metric
    differences, which is why `MA_SEED42_ORDER.md` §2 requires one implementation.
    """
    from scripts.eval_sa_in_ma import sa_slot_count, transfer_actions
    model = _load_policy(model_path, algo)
    n_sa = sa_slot_count(model)
    space = model.observation_space
    padded_keys = set(space.spaces) if hasattr(space, "spaces") else set()
    print(f"[transfer] single-agent model expects {n_sa} intruder slots; "
          f"multi-agent provides {n_agents - 1}")

    def group_act(observations, live):
        return transfer_actions(model, observations, live, padded_keys, n_sa)
    # A factory of (env) so the native branch below, which needs the env's observation
    # space to flatten, can share one call signature with this one. Transfer does not
    # need the env and ignores it.
    return lambda env: group_act


def load_native_group_policy(model_path, algo):
    """Return an ``(env) -> group_act(observations, live)`` for a policy trained
    natively in the multi-agent env on one of the ``ZOO_ENV_TAGS``.

    Imported from ``scripts/eval_zoo_model.py`` rather than reimplemented, for the same
    reason as the transfer branch: that script produced every dev-seed reference these
    runs are gated against, and the batched forward pass over ``env.agents`` has to be
    the identical one.
    """
    from functools import partial
    from scripts.eval_zoo_model import flat_batch_actions
    model = _load_policy(model_path, algo)
    return lambda env: partial(flat_batch_actions, model, env)


def load_policy(kind, model_path=None, algo="ppo"):
    """Return an ``act(obs) -> action`` callable.

    Default is the neutral 'fly straight to the goal' policy. With --model and
    --algo set, loads a trained model through ``scripts/policy_loader.py`` (the
    same dispatch ``eval_competition_model.py`` uses for dev-seed evaluation),
    so the seed-42 confirmation run uses byte-for-byte the same loading path as
    every dev-seed measurement leading up to it.
    """
    if model_path is not None:
        model = _load_policy(model_path, algo)
        return lambda obs: model.predict(obs, deterministic=True)[0]
    return lambda obs: np.zeros(2, dtype=np.float32)
# =============================================================================


def run_single_agent(n_episodes, act, sa_env_class="base"):
    """One record (final info dict) per episode."""
    env = make_env("sa", sa_env_class=sa_env_class)
    records = []
    for ep in range(n_episodes):
        obs, info = env.reset(seed=SEED if ep == 0 else None)
        terminated = truncated = False
        while not (terminated or truncated):
            obs, _, terminated, truncated, info = env.step(act(obs))
        records.append(dict(info))
    env.close()
    return records


def run_multi_agent(n_episodes, act, n_agents, ma_env_class="base", group_act_factory=None):
    """One record per agent-episode (each agent's final info as it leaves).

    ``group_act_factory``, when given, is called with the constructed env and returns a
    callable that replaces the per-agent ``act`` with one call seeing every live agent at
    once -- needed by both the zero-shot transfer policy and a natively-trained
    multi-agent policy, whose reference dev-seed numbers come from a single batched
    forward pass. The default path (``group_act_factory=None``) is byte-for-byte the
    original per-agent loop.
    """
    env = make_env("ma", n_agents=n_agents, ma_env_class=ma_env_class)
    if ma_env_class != "base":
        from bluesky_zoo.competition.build import describe_zoo_env
        print(f"[eval] realized env: {describe_zoo_env(ma_env_class, env)}")
    group_act = group_act_factory(env) if group_act_factory is not None else None
    records = []
    for ep in range(n_episodes):
        observations, infos = env.reset(seed=SEED if ep == 0 else None)
        while env.agents:
            if group_act is not None:
                actions = group_act(observations, list(env.agents))
            else:
                actions = {a: act(observations[a]) for a in env.agents}
            observations, _, terminations, truncations, infos = env.step(actions)
            for a in infos:
                if terminations[a] or truncations[a]:
                    records.append(dict(infos[a]))
    env.close()
    return records


# Rows shown in the summary table: (label, metric key, transform).
SUMMARY_ROWS = [
    ("Goal completion rate [%]", "waypoint_reached", lambda x: 100.0 * x),
    ("Flight time [s]",          "flight_time",             None),
    ("Intrusion events",         "intrusion_events",        None),
    ("Intrusion time [s]",       "intrusion_time",          None),
    ("Restricted-area events",   "restricted_area_events",  None),
    ("Restricted-area time [s]", "time_in_restricted_area", None),
    ("Sector-exit events",       "sector_exit_events",      None),
    ("Time outside sector [s]",  "time_outside_sector",     None),
]


def summarize(records, label):
    """Print a Markdown metrics table. total_reward is reported separately
    because it comes from the competitor-defined reward, so it is not
    comparable across teams."""
    n = len(records)
    cols = {k: np.array([r[k] for r in records], dtype=float) for k in METRIC_KEYS}

    print(f"\n### {label} — mean over {n} {'episodes' if label.startswith('Single') else 'agent-episodes'} (seed {SEED})\n")
    print("| Metric | Mean | Std |")
    print("| --- | ---: | ---: |")
    for name, key, tf in SUMMARY_ROWS:
        vals = tf(cols[key]) if tf else cols[key]
        print(f"| {name} | {vals.mean():.3f} | {vals.std():.3f} |")
    print(f"\n_total_reward (own reward, not comparable across teams): "
          f"{cols['total_reward'].mean():.3f} ± {cols['total_reward'].std():.3f}_")


def write_csv(records, out_path):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["episode_index"] + METRIC_KEYS)
        writer.writeheader()
        for i, r in enumerate(records):
            writer.writerow({"episode_index": i, **{k: r[k] for k in METRIC_KEYS}})
    print(f"\nwrote per-episode metrics to {out_path}")


def evaluate(kind, n_episodes, n_agents, model_path, out_path, algo="ppo",
             sa_env_class="base", ma_env_class="base", ma_transfer=False,
             ma_native=False):
    if ma_transfer and ma_native:
        raise ValueError("--ma-transfer and --ma-native are mutually exclusive")
    if kind == "ma" and ma_transfer:
        if model_path is None:
            raise ValueError("--ma-transfer needs --model (the single-agent policy)")
        act, group_act = None, load_group_policy(model_path, algo, n_agents)
    elif kind == "ma" and ma_native:
        if model_path is None:
            raise ValueError("--ma-native needs --model (the multi-agent policy)")
        if ma_env_class == "base":
            # Unlike the transfer branch -- where eval_sa_in_ma's `missing` assert fires
            # on an observation key the env does not supply -- flattening has no such
            # guard: a geo6-trained policy flattened against the 19-key base
            # observation either mismatches on dimension or, worse, happens to fit and
            # produces silently wrong actions. The tag must be named explicitly.
            raise ValueError("--ma-native needs --ma-env-class naming the tag the model "
                             "was trained on; `base` is not a training tag")
        act, group_act = None, load_native_group_policy(model_path, algo)
    else:
        act, group_act = load_policy(kind, model_path, algo=algo), None
    if kind == "sa":
        records = run_single_agent(n_episodes, act, sa_env_class=sa_env_class)
        label = "Single-agent"
    else:
        records = run_multi_agent(n_episodes, act, n_agents,
                                  ma_env_class=ma_env_class,
                                  group_act_factory=group_act)
        label = "Multi-agent"
    summarize(records, label)
    write_csv(records, out_path or f"competition_eval_{kind}.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", choices=["sa", "ma", "both"], default="sa",
                        help="single-agent (required), multi-agent (stretch), or both")
    parser.add_argument("--episodes", type=int, default=N_EPISODES,
                        help=f"number of episodes (official: {N_EPISODES})")
    parser.add_argument("--n-agents", type=int, default=N_AGENTS_MA,
                        help=f"agents for the multi-agent env (fixed: {N_AGENTS_MA})")
    parser.add_argument("--model", default=None, help="trained model path (see load_policy)")
    parser.add_argument("--algo", default="ppo", choices=["ppo", "sac"],
                        help="policy_loader entry to use when --model is set")
    parser.add_argument("--sa-env-class", default="base",
                        choices=["base", "shield_shaped", "arcmask_shaped",
                                 "arcmask_traffic", "arcmask_pohull",
                                 "arcmask_gyield", "arcmask_pgy",
                                 "arcmask_pohull_geo", "arcmask_pohull_geo3",
                                 "arcmask_pohull_geo4", "arcmask_pohull_geo5",
                                 "arcmask_pohull_geo6"],
                        help="single-agent env subclass to evaluate on -- must match what "
                             "--model was actually trained on (CLAUDE.md Design surface)")
    parser.add_argument("--ma-env-class", default="base",
                        choices=["base"] + list(ZOO_ENV_TAGS),
                        help="multi-agent env tag to evaluate on -- must match what "
                             "--model was actually trained on. Default `base` is the "
                             "unshaped scoring env this script has always built; the "
                             "other values are built through "
                             "bluesky_zoo.competition.build.build_zoo_env.")
    parser.add_argument("--ma-transfer", action="store_true",
                        help="deploy the single-agent --model as all N multi-agent "
                             "agents (zero-shot transfer), using scripts/eval_sa_in_ma's "
                             "own batched forward pass and intruder-slot padding")
    parser.add_argument("--ma-native", action="store_true",
                        help="evaluate a policy trained natively in the multi-agent env "
                             "named by --ma-env-class, using scripts/eval_zoo_model's own "
                             "batched flattened forward pass. Mutually exclusive with "
                             "--ma-transfer.")
    parser.add_argument("--out", default=None, help="per-episode CSV output path")
    args = parser.parse_args()

    if args.episodes != N_EPISODES:
        print(f"NOTE: running {args.episodes} episodes — the official protocol is "
              f"{N_EPISODES} episodes of seed {SEED}.")

    kinds = ["sa", "ma"] if args.env == "both" else [args.env]
    for kind in kinds:
        evaluate(kind, args.episodes, args.n_agents, args.model,
                 args.out if args.env != "both" else None,
                 algo=args.algo, sa_env_class=args.sa_env_class,
                 ma_env_class=args.ma_env_class, ma_transfer=args.ma_transfer,
                 ma_native=args.ma_native)


if __name__ == "__main__":
    main()
