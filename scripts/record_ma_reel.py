"""
Record multi-scenario GIFs of a trained multi-agent policy.

``record_competition_gifs.py`` records a neutral policy on the base environment; this
variant loads a trained parameter-shared policy, builds the environment through
``bluesky_zoo.competition.build`` so the reel is recorded on the *same* tag the policy
was trained and scored on, and reuses that module's ``save_gif``.

Three things it can do that the base recorder cannot:

* ``--env`` selects an environment tag. This matters beyond reward: on the arc-mask tags
  the action semantics differ, so recording a mask-trained policy on the base environment
  would show a trajectory it never flies.
* ``--pad-sa`` zero-pads the per-intruder observation slots up to what a
  *single-agent*-trained model expects, so the zero-shot transfer arm can be filmed with
  the same shim ``eval_sa_in_ma.py`` scores it through.
* ``--per-seed-out`` writes one GIF per seed instead of concatenating, for side-by-side
  presentation rather than a reel.

Run (from repo root):
    python -m scripts.record_ma_reel --model models/ppo_ma_shaped_seed0 \
        --seeds 1 2 3 4 5 --out docs/media/competition/ma_shaped_reel.gif

    python -m scripts.record_ma_reel --env ma_arcmask_pohull_geo6 --algo sac --pad-sa \
        --model models/sac_arcmask_pohull_geo6_wsa_geo6_seed0 \
        --seeds 1 2 3 --per-seed-out docs/media/competition/geo6_ep
"""
import argparse
import json
import os
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")   # headless pygame
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
from gymnasium import spaces

from bluesky_zoo.competition.build import build_zoo_env, ZOO_ENV_TAGS
from scripts.policy_loader import load_policy
from scripts.record_competition_gifs import save_gif

# All eight scored quantities a clip has to reproduce against its eval CSV rows
# (SUBMISSION_VIDEO_ORDER.md §4.1). `restricted_area_events` and `sector_exit_events`
# were missing, so the two rising-edge counters could not be checked at all and the
# per-aircraft comparison was two cells short of the scoring layer.
METRIC_KEYS = ("waypoint_reached", "flight_time",
               "intrusion_events", "intrusion_time",
               "restricted_area_events", "time_in_restricted_area",
               "sector_exit_events", "time_outside_sector")


def _act_fn(model, env, pad_sa):
    """One batched forward pass for all live agents; the policy is parameter-shared."""
    space = model.observation_space
    keys = set(getattr(space, "spaces", {}))
    n_sa = int(space["x_r"].shape[0]) if "x_r" in keys else 0

    def act(obs, live):
        if pad_sa:
            from scripts.eval_sa_in_ma import pad_to_sa
            padded = [pad_to_sa(obs[a], n_sa) for a in live]
            batch = {k: np.stack([o[k] for o in padded]) for k in keys}
        else:
            batch = np.stack([spaces.flatten(env.observation_space(a), obs[a])
                              for a in live])
        acts, _ = model.predict(batch, deterministic=True)
        return {a: acts[i] for i, a in enumerate(live)}
    return act


def rollout(model, tag, seed, n_agents, pad_sa=False, max_steps=320):
    """Frames plus the episode's scored outcome, so a reel can be captioned honestly."""
    env = build_zoo_env(tag, n_agents=n_agents, render_mode="rgb_array")
    act = _act_fn(model, env, pad_sa)
    obs, _ = env.reset(seed=seed)
    frames = [env.render()]
    final = {}
    steps = 0
    while env.agents and steps < max_steps:
        live = list(env.agents)
        obs, _, terms, truncs, infos = env.step(act(obs, live))
        for a in list(infos):
            if terms.get(a) or truncs.get(a):
                final[a] = {k: float(infos[a][k]) for k in METRIC_KEYS}
        frames.append(env.render())
        steps += 1
    env.close()
    return frames, final


def replay_stream(model, tag, episode_indices, eval_seed, n_agents, pad_sa=False,
                  max_steps=320, progress_every=25):
    """Fly the **eval stream** and capture the requested positions in it.

    ``rollout`` above addresses a scenario by reset seed; the evaluation harnesses
    (``eval_sa_in_ma.py``, ``eval_zoo_model.py``) seed only episode 0 and pass
    ``seed=None`` thereafter, so an ``episode_index`` in those CSVs is a position in a
    stream and *not* a seed. Filming "episode 190 of the eval CSV" therefore needs this
    function, not ``rollout``.

    Earlier episodes are **played out in full**, not reset past: per-episode state beyond
    ``np_random`` affects later scenarios, so skipping the step loop desynchronises the
    stream (the finding recorded in ``record_sac_scenario.py``). A high index is slow.

    Several indices are captured in **one** pass, because the stream has to be flown out
    to the highest one regardless -- asking for five episodes separately repeats that
    flight five times. Returns ``{episode_index: (frames, {agent: metrics})}``.

    This lives here rather than in ``record_ma_pair.py`` so there is one implementation
    of the replay convention; that script imports it.
    """
    want = sorted({int(i) for i in episode_indices})
    if not want:
        raise ValueError("no episode indices given")
    env = build_zoo_env(tag, n_agents=n_agents, render_mode="rgb_array")
    act = _act_fn(model, env, pad_sa)
    captured = {}

    for ep in range(max(want) + 1):
        capture = ep in want
        obs, _ = env.reset(seed=eval_seed if ep == 0 else None)
        frames = [env.render()] if capture else None
        final = {}
        steps = 0
        while env.agents and steps < max_steps:
            live = list(env.agents)
            obs, _, terms, truncs, infos = env.step(act(obs, live))
            for a in list(infos):
                if terms.get(a) or truncs.get(a):
                    if capture:
                        final[a] = {k: float(infos[a][k]) for k in METRIC_KEYS}
            if capture:
                frames.append(env.render())
            steps += 1
        if capture:
            captured[ep] = (frames, final)
        if progress_every and (ep % progress_every == 0 or capture):
            print(f"    ... episode {ep}/{max(want)}"
                  + (f"  [captured, {len(frames)} frames]" if capture else ""),
                  flush=True)

    env.close()
    return captured


def summarise(final, n_agents):
    reached = sum(m["waypoint_reached"] for m in final.values())
    tot = lambda k: sum(m[k] for m in final.values())
    return {
        "reached": int(reached), "n_agents": n_agents,
        "intrusion_time": tot("intrusion_time"),
        "time_in_restricted_area": tot("time_in_restricted_area"),
        "time_outside_sector": tot("time_outside_sector"),
        "intrusion_events": int(tot("intrusion_events")),
        "cost": tot("intrusion_time") + tot("time_in_restricted_area")
                + tot("time_outside_sector"),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--algo", default="ppo", choices=["ppo", "sac", "ars", "cpo"])
    p.add_argument("--env", default="ma_shaped", choices=list(ZOO_ENV_TAGS))
    p.add_argument("--pad-sa", action="store_true",
                   help="zero-pad the per-intruder slots up to a single-agent-trained "
                        "model's count (the zero-shot transfer shim)")
    p.add_argument("--seeds", type=int, nargs="+", default=None,
                   help="reset seeds; env.reset(seed=N) per scenario. Mutually "
                        "exclusive with --episode-indices")
    p.add_argument("--episode-indices", default="",
                   help="comma-separated positions in the EVAL STREAM (the "
                        "episode_index column of eval_*/*.csv), replayed with "
                        "replay_stream. Not seeds -- see that function. Requires "
                        "--eval-seed and --per-seed-out")
    p.add_argument("--eval-seed", type=int, default=None,
                   help="seed of the eval stream for --episode-indices. Use 2024; "
                        "seed 42 is the scored set (PLAN.md §2.2)")
    p.add_argument("--metrics-json", default="",
                   help="write the captured episodes' per-aircraft scored metrics "
                        "here as JSON, for verification against an eval CSV")
    p.add_argument("--n-agents", type=int, default=10)
    p.add_argument("--out", default="", help="one concatenated reel GIF")
    p.add_argument("--per-seed-out", default="",
                   help="path prefix; writes <prefix>_seed<N>.gif per seed")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--max-frames", type=int, default=120)
    p.add_argument("--duration", type=int, default=80)
    args = p.parse_args()
    if not args.out and not args.per_seed_out:
        p.error("pass --out or --per-seed-out")
    if bool(args.seeds) == bool(args.episode_indices):
        p.error("pass exactly one of --seeds and --episode-indices: they address "
                "different things (a reset seed vs a position in the eval stream) "
                "and silently mixing them films the wrong scenario")

    model = load_policy(args.model, args.algo)
    gif_kw = dict(size=args.size, max_frames=args.max_frames, duration=args.duration)

    # ------------------------------------------------- eval-stream replay mode
    if args.episode_indices:
        if args.eval_seed is None:
            p.error("--episode-indices requires --eval-seed (the stream's seed)")
        if not args.per_seed_out:
            p.error("--episode-indices writes one GIF per episode; pass --per-seed-out")
        want = [int(x) for x in args.episode_indices.split(",") if x.strip()]
        captured = replay_stream(model, args.env, want, args.eval_seed,
                                 args.n_agents, pad_sa=args.pad_sa)
        scored = {}
        for ep in sorted(captured):
            frames, final = captured[ep]
            s = summarise(final, args.n_agents)
            scored[ep] = final
            print(f"[reel] stream episode {ep}: {len(frames)} frames | reached "
                  f"{s['reached']}/{s['n_agents']} | LOS {s['intrusion_time']:.0f} ac-s "
                  f"| restricted {s['time_in_restricted_area']:.0f} s | outside "
                  f"{s['time_outside_sector']:.0f} s | cost {s['cost']:.0f}", flush=True)
            save_gif(frames, f"{args.per_seed_out}_ep{ep}.gif", **gif_kw)
        if args.metrics_json:
            os.makedirs(os.path.dirname(os.path.abspath(args.metrics_json)),
                        exist_ok=True)
            with open(args.metrics_json, "w") as f:
                json.dump(scored, f, indent=1, sort_keys=True)
            print(f"[reel] wrote {args.metrics_json}")
        return

    reel = []
    for seed in args.seeds:
        frames, final = rollout(model, args.env, seed, args.n_agents, pad_sa=args.pad_sa)
        s = summarise(final, args.n_agents)
        print(f"[reel] seed {seed}: {len(frames)} frames | reached {s['reached']}/"
              f"{s['n_agents']} | LOS {s['intrusion_time']:.0f} ac-s | "
              f"restricted {s['time_in_restricted_area']:.0f} s | "
              f"outside {s['time_outside_sector']:.0f} s | cost {s['cost']:.0f}",
              flush=True)
        if args.per_seed_out:
            save_gif(frames, f"{args.per_seed_out}_seed{seed}.gif", **gif_kw)
        reel += frames
    if args.out:
        save_gif(reel, args.out, **gif_kw)


if __name__ == "__main__":
    main()
