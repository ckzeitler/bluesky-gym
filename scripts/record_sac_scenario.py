"""
Record a GIF of a trained policy on one scenario from a seeded eval sequence.

Unlike ``scripts/record_competition_gifs.py`` (which rolls out the plain, unshielded
``CompetitionEnv-v0`` with a neutral fly-straight policy), this rolls out **the env the model
was actually trained and scored on**, selected by ``--env`` and built by the evaluation's own
``build_env`` — so the safety layer's effect on heading commands is visible in the animation,
and the drawn geometry is the geometry that env enforces.

Two things the name no longer says. ``--algo`` takes ``ppo`` as well as ``sac`` (added for the
like-for-like clip in ``ALGO_PPO_GEO6.md``), and the env is not fixed to
``CompetitionEnvShield`` — that is only what the default tag resolves to. A geodesic-arm model
cannot be rendered on the shield env in any case: the observation spaces differ (175 keys
against 172) and ``predict`` raises rather than silently rendering the wrong thing.

``--episode-index`` replays the eval harness's scenario-generation convention
(``eval_competition_model.py``): ``env.reset(seed=<eval-seed>)`` on episode 0, then
``env.reset(seed=None)`` for every later episode, advancing the same RNG stream. Passing the
same index used in the matching ``eval_*/*.csv`` row reproduces that exact scenario.

``--env`` selects the env tag, resolved through ``eval_competition_model.build_env`` so the
class and parameters are identical to the ones the model was scored on (PLAN.md §2.3). The
default keeps the original seed-42 / ``shield_shaped`` behaviour, so existing invocations are
unchanged. **Use ``--eval-seed 2024`` for anything that is not a validated submission
candidate** — seed 42 is the scored set and PLAN.md §2.2 reserves it.

Run (from repo root):
    python -m scripts.record_sac_scenario --model models/sac_shield_shaped_seed4 \
        --episode-index 624 --out docs/competition/sac_seed4_typical.gif

    python -m scripts.record_sac_scenario --env arcmask_shaped --eval-seed 2024 \
        --model models/sac_arcmask_shaped_wsa_arc_seed0 --episode-index 28 \
        --out docs/competition/wsa_arc_typical.gif
"""
import argparse
import json
import os
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from stable_baselines3 import SAC, PPO

from scripts.eval_competition_model import build_env
from scripts.policy_loader import restrict_obs_to_policy
from scripts.record_competition_gifs import save_gif

# All eight scored quantities a clip has to reproduce against its eval CSV row
# (SUBMISSION_VIDEO_ORDER.md §4.1): the six safety metrics plus task and efficiency.
METRIC_KEYS = ("waypoint_reached", "flight_time",
               "intrusion_events", "intrusion_time",
               "restricted_area_events", "time_in_restricted_area",
               "sector_exit_events", "time_outside_sector")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="path to a trained model (no .zip)")
    p.add_argument("--algo", default="sac", choices=["sac", "ppo"],
                   help="algorithm the checkpoint was trained with. The recorder was "
                        "SAC-only until the PPO port (ALGO_PPO_GEO6.md) needed a "
                        "like-for-like clip on the same scenario; nothing else about the "
                        "rollout differs, so a paired render is one flag apart.")
    p.add_argument("--episodes", default="",
                   help="comma-separated episode indices to capture in ONE pass. Every "
                        "episode up to the highest index has to be played out anyway (see "
                        "the replay note below), so recording N scenarios separately repeats "
                        "that work N times; this captures all of them in a single replay. "
                        "Output paths come from --out-dir/--prefix. Mutually exclusive with "
                        "--episode-index/--out.")
    p.add_argument("--out-dir", default="", help="destination directory for --episodes")
    p.add_argument("--prefix", default="ep", help="filename prefix for --episodes")
    p.add_argument("--episode-index", type=int, default=None,
                   help="episode index within the eval sequence to reproduce")
    p.add_argument("--env", default="shield_shaped",
                   help="env tag, resolved through eval_competition_model.build_env; "
                        "must be the class the model was trained and scored on")
    p.add_argument("--eval-seed", type=int, default=42,
                   help="eval sequence seed. Use 2024 for dev models -- seed 42 is the "
                        "scored set (PLAN.md §2.2)")
    p.add_argument("--shield-escape-persist-steps", type=int, default=None,
                   help="shield_shaped only -- must match the value used in training")
    p.add_argument("--out", default="")
    p.add_argument("--max-steps", type=int, default=400)
    p.add_argument("--max-frames", type=int, default=120,
                   help="frames kept per GIF. record_competition_gifs.save_gif "
                        "SUBSAMPLES above this (stride = ceil(n/max_frames)), and the "
                        "120 default silently halves the frame rate of any episode "
                        "longer than 119 decisions -- which is most of them. Pass a "
                        "value above the episode length (400 covers the 300-decision "
                        "3000 s truncation) when the clip has to keep one frame per "
                        "decision, e.g. for a time-aligned side-by-side.")
    p.add_argument("--metrics-json", default="",
                   help="write the captured episodes' scored metrics here as JSON, "
                        "keyed by episode index. The stdout line omits two of the six "
                        "safety metrics; a verification against an eval CSV needs all "
                        "of them, and parsing them back out of a log is worse.")
    args = p.parse_args()

    if args.episodes:
        if args.episode_index is not None or args.out:
            raise SystemExit("--episodes is mutually exclusive with --episode-index/--out")
        if not args.out_dir:
            raise SystemExit("--episodes requires --out-dir")
        wanted = sorted({int(x) for x in args.episodes.split(",") if x.strip()})
        os.makedirs(args.out_dir, exist_ok=True)
        outs = {e: os.path.join(args.out_dir, f"{args.prefix}{e}.gif") for e in wanted}
    else:
        if args.episode_index is None or not args.out:
            raise SystemExit("need --episode-index and --out (or --episodes and --out-dir)")
        wanted = [args.episode_index]
        outs = {args.episode_index: args.out}

    scored = {}
    model = (SAC if args.algo == "sac" else PPO).load(args.model, device="cpu")
    # render_mode must be set at construction: the pygame canvas is built in __init__.
    env = build_env(args.env, shield_escape_persist_steps=args.shield_escape_persist_steps,
                    render_mode="rgb_array")

    # Episodes before the target must be fully played out, not just reset past --
    # np_random is only drawn from at reset() for scenario generation, but empirically
    # skipping the step loop for earlier episodes still desyncs later scenarios (some
    # other per-episode state depends on episodes actually running), confirmed by
    # comparing against eval_seed42/*.csv: episode 0 reproduces exactly with no
    # fast-forwarding needed, episode 624 did not when earlier episodes were skipped.
    for ep in range(max(wanted) + 1):
        obs, info = env.reset(seed=args.eval_seed if ep == 0 else None)
        capture = ep in outs
        frames = [env.render()] if capture else None
        term = trunc = False
        steps = 0
        while not (term or trunc) and steps < args.max_steps:
            # The policy may have been trained on a narrower observation than this env
            # now emits (see policy_loader.restrict_obs_to_policy); a no-op when the
            # spaces match, which is the case for a freshly retrained model.
            action, _ = model.predict(restrict_obs_to_policy(obs, model), deterministic=True)
            obs, _, term, trunc, info = env.step(action)
            if capture:
                frames.append(env.render())
            steps += 1
        if capture:
            scored[ep] = {k: float(info[k]) for k in METRIC_KEYS}
            print(f"[record_sac_scenario] episode {ep}: "
                  + ", ".join(f"{k}={info[k]}" for k in METRIC_KEYS)
                  + f", {len(frames)} frames")
            save_gif(frames, outs[ep], max_frames=args.max_frames)
            print(f"    -> {outs[ep]}")
    env.close()
    if args.metrics_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.metrics_json)), exist_ok=True)
        with open(args.metrics_json, "w") as f:
            json.dump(scored, f, indent=1, sort_keys=True)
        print(f"[record_sac_scenario] wrote {args.metrics_json}")


if __name__ == "__main__":
    main()
