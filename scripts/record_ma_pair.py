"""
Record the SAME multi-agent scenario under two policies, for a side-by-side comparison.

Why this exists rather than two calls to ``record_ma_reel.py``: the two scripts address
scenarios differently, and mixing them silently produces two clips of two *different*
scenarios under matching filenames.

* ``record_ma_reel.py`` takes ``--seeds`` and calls ``env.reset(seed=N)`` for each, so the
  scenario is generated fresh from that seed.
* the evaluation harnesses (``eval_sa_in_ma.py``, ``eval_zoo_model.py``) call
  ``env.reset(seed=<eval-seed>)`` on episode 0 and ``reset(seed=None)`` thereafter, so
  ``episode_index`` is a **position in a stream**, not a seed.

Episode 190 of ``eval_transfer/geo6_sa_in_ma_dev2024.csv`` is therefore not the scenario
``--seeds 190`` produces. This script replays the stream the way the evaluation does, so an
``--episode-index`` here means the same thing it means in the eval CSVs, and both policies
are filmed on that one scenario in a single invocation.

Earlier episodes are **played out in full**, not reset past: per-episode state beyond
``np_random`` affects later scenarios, so skipping the step loop desynchronises the stream
(the same finding recorded in ``record_sac_scenario.py``). A high ``--episode-index`` is
therefore slow — it flies every preceding episode, twice.

Run (from repo root):

    python -m scripts.record_ma_pair --episode-index 190 --eval-seed 2024 \\
        --env ma_arcmask_pohull_geo6 \\
        --model-a models/sac_arcmask_pohull_geo6_wsa_geo6_seed0 --pad-sa-a \\
        --label-a transferred \\
        --model-b models/checkpoints/ma_sac_arcmask_pohull_geo6_seed0/ckpt_2250000_steps \\
        --label-b trained \\
        --out-dir docs/media/competition/ma_pair \\
        --expect-a eval_transfer/geo6_sa_in_ma_dev2024.csv \\
        --expect-b eval_ma_geo6/dev2024_e2_ckpt225k.csv

``--pad-sa-a`` zero-pads the per-intruder slots for a single-agent-trained model, the same
shim ``eval_sa_in_ma.py`` scores that arm through. Pass it only for the arm that needs it.

Verification is not optional and is why ``--expect-*`` exists. Two checks run automatically:

1. **Metrics.** Each arm's episode totals are compared against the matching row block of its
   eval CSV. A mismatch means the stream desynchronised, and the clip is of a different
   scenario than the filename claims — invisible by eye, which is the whole problem.
2. **Geometry.** Frame 0 of the two clips is compared pixel-for-pixel. It is captured after
   ``reset()`` and before any action, so it carries scenario geometry and start states with
   no policy influence. Identical frame 0 is what licenses the phrase "same scenario".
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

from bluesky_zoo.competition.build import ZOO_ENV_TAGS
from scripts.policy_loader import load_policy
from scripts.record_competition_gifs import save_gif
from scripts.record_ma_reel import METRIC_KEYS, replay_stream, summarise


def replay_to(model, tag, episode_index, eval_seed, n_agents, pad_sa, max_steps=320):
    """One episode of the eval stream, as ``(frames, {agent: metrics})``.

    A thin shim over ``record_ma_reel.replay_stream``, which is now the single
    implementation of the stream-replay convention -- this file used to carry a second
    copy, and two copies of a reset convention is exactly how a clip ends up filmed on a
    different scenario than its filename claims (SUBMISSION_VIDEO_ORDER.md §3 asks for
    one implementation). ``replay_stream`` can capture several positions in one pass;
    this pairing workflow wants exactly one, so it unwraps a single-element result.
    """
    captured = replay_stream(model, tag, [episode_index], eval_seed, n_agents,
                             pad_sa=pad_sa, max_steps=max_steps)
    return captured[episode_index]


def expected_from_csv(path, episode_index):
    """Episode totals from an eval CSV: sum over the ten agent rows of one episode."""
    import csv as _csv
    rows = []
    with open(path, newline="") as f:
        for r in _csv.DictReader(f):
            if int(r["episode_index"]) == episode_index:
                rows.append(r)
    if not rows:
        return None
    tot = lambda k: sum(float(r[k]) for r in rows)
    return {
        "reached": int(tot("waypoint_reached")),
        "intrusion_time": tot("intrusion_time"),
        "time_in_restricted_area": tot("time_in_restricted_area"),
        "time_outside_sector": tot("time_outside_sector"),
        "intrusion_events": int(tot("intrusion_events")),
        "cost": tot("intrusion_time") + tot("time_in_restricted_area")
                + tot("time_outside_sector"),
    }


def check(label, got, want):
    """Compare an arm's rendered outcome against its eval row. Returns True if clean."""
    if want is None:
        print(f"  [{label}] no --expect CSV given; metrics UNVERIFIED")
        return True
    bad = []
    for k, v in want.items():
        g = got.get(k)
        if g is None or abs(float(g) - float(v)) > 1e-6:
            bad.append(f"{k}: rendered {g} vs CSV {v}")
    if bad:
        print(f"  [{label}] METRIC MISMATCH — the scenario stream is not aligned:")
        for b in bad:
            print(f"      {b}")
        return False
    print(f"  [{label}] metrics match the eval CSV ({len(want)} fields)")
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episode-index", type=int, required=True,
                   help="position in the eval stream, as in the eval CSVs' episode_index")
    p.add_argument("--eval-seed", type=int, default=2024,
                   help="dev seed. NOT 42 — that is the scored set")
    p.add_argument("--env", default="ma_arcmask_pohull_geo6", choices=list(ZOO_ENV_TAGS))
    p.add_argument("--n-agents", type=int, default=10)
    p.add_argument("--model-a", required=True)
    p.add_argument("--algo-a", default="sac", choices=["ppo", "sac", "ars", "cpo"])
    p.add_argument("--label-a", default="a")
    p.add_argument("--pad-sa-a", action="store_true",
                   help="pad intruder slots for a single-agent-trained model")
    p.add_argument("--expect-a", default="", help="eval CSV to verify arm A against")
    p.add_argument("--model-b", required=True)
    p.add_argument("--algo-b", default="sac", choices=["ppo", "sac", "ars", "cpo"])
    p.add_argument("--label-b", default="b")
    p.add_argument("--pad-sa-b", action="store_true")
    p.add_argument("--expect-b", default="", help="eval CSV to verify arm B against")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--max-frames", type=int, default=120)
    p.add_argument("--duration", type=int, default=80)
    p.add_argument("--child-arm", choices=["a", "b"], default=None,
                   help=argparse.SUPPRESS)   # internal: run one arm in this interpreter
    args = p.parse_args()

    # Output paths are built from the labels, so equal labels make the second arm silently
    # overwrite the first and the run still reports success. Refuse instead.
    if args.label_a == args.label_b:
        p.error(f"--label-a and --label-b are both {args.label_a!r}; the two arms would "
                f"write to the same file and one clip would be lost. Give them "
                f"different labels (e.g. --label-a transferred --label-b trained).")
    if os.path.abspath(args.model_a) == os.path.abspath(args.model_b):
        p.error("--model-a and --model-b are the same checkpoint; there is nothing to "
                "compare. Check the paths.")

    os.makedirs(args.out_dir, exist_ok=True)
    ep = args.episode_index
    gif_kw = dict(size=args.size, max_frames=args.max_frames, duration=args.duration)

    arms = {
        "a": (args.label_a, args.model_a, args.algo_a, args.pad_sa_a, args.expect_a),
        "b": (args.label_b, args.model_b, args.algo_b, args.pad_sa_b, args.expect_b),
    }

    # ------------------------------------------------------------------ child: one arm
    # BlueSky is a process-global singleton: `env.close()` shuts the simulation node down
    # and a second `build_zoo_env` in the same interpreter gets a dead node. So each arm
    # runs in its own subprocess (the pattern `scripts/diag_arcmask.py` uses for the same
    # reason), and hands the parent back only what the pairing check needs.
    if args.child_arm:
        label, model_path, algo, pad_sa, expect = arms[args.child_arm]
        print(f"[{label}] replaying to episode {ep} on {args.env} ({model_path})")
        model = load_policy(model_path, algo)
        frames, final = replay_to(model, args.env, ep, args.eval_seed,
                                  args.n_agents, pad_sa)
        got = summarise(final, args.n_agents)
        out = os.path.join(args.out_dir, f"{label}_ep{ep}.gif")
        save_gif(frames, out, **gif_kw)
        print(f"  [{label}] reached {got['reached']}/{args.n_agents}   "
              f"cost {got['cost']:.1f}   traffic {got['intrusion_time']:.1f}   "
              f"restricted {got['time_in_restricted_area']:.1f}   "
              f"sector {got['time_outside_sector']:.1f}")
        clean = check(label, got, expected_from_csv(expect, ep) if expect else None)
        np.savez(os.path.join(args.out_dir, f".{label}_ep{ep}.sidecar.npz"),
                 frame0=np.asarray(frames[0]), metrics=json.dumps(got), clean=clean)
        return 0 if clean else 1

    # ----------------------------------------------------------------- parent: both arms
    import subprocess
    ok = True
    for arm in ("a", "b"):
        label = arms[arm][0]
        r = subprocess.run([sys.executable, "-m", "scripts.record_ma_pair",
                            *sys.argv[1:], "--child-arm", arm], cwd=REPO_ROOT)
        if r.returncode != 0:
            print(f"  [{label}] subprocess exited {r.returncode}")
            ok = False

    side = {}
    for arm in ("a", "b"):
        label = arms[arm][0]
        f = os.path.join(args.out_dir, f".{label}_ep{ep}.sidecar.npz")
        if not os.path.exists(f):
            print(f"  [{label}] no sidecar written — that arm did not finish")
            return 1
        side[label] = np.load(f, allow_pickle=False)

    fa = side[args.label_a]["frame0"].astype(np.int16)
    fb = side[args.label_b]["frame0"].astype(np.int16)
    if fa.shape != fb.shape:
        print(f"  [pairing] FRAME SHAPE MISMATCH {fa.shape} vs {fb.shape}")
        ok = False
    else:
        diff = int((fa != fb).sum())
        if diff:
            print(f"  [pairing] frame 0 DIFFERS in {diff} of {fa.size} values — "
                  f"these are NOT the same scenario; do not present them as a pair")
            ok = False
        else:
            print(f"  [pairing] frame 0 identical ({fa.size} values) — same scenario")

    ca = json.loads(str(side[args.label_a]["metrics"]))["cost"]
    cb = json.loads(str(side[args.label_b]["metrics"]))["cost"]
    for arm in ("a", "b"):
        os.remove(os.path.join(args.out_dir, f".{arms[arm][0]}_ep{ep}.sidecar.npz"))
    print(f"\nepisode {ep}: {args.label_a} cost {ca:.1f}   {args.label_b} cost {cb:.1f}"
          f"   difference {cb - ca:+.1f}")
    print("ALL CHECKS PASSED" if ok else "CHECKS FAILED — see above; do not use these clips")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
