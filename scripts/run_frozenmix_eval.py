"""
``MA_FROZEN_MIX_ORDER.md`` §3: the scripted evaluation that runs after the counter ends.

Deploys each checkpoint of the frozen-mixture run as **all ten agents** on the standard
``ma_arcmask_pohull_geo6`` environment -- the mixture is a training curriculum and has no
evaluation-side counterpart -- for 1,000 deterministic dev-2024 episodes each. Nothing
here reads seed 42.

**Checkpoint names are in SB3 units and the multiplier is five, not ten.** SB3 counts one
timestep per *learner slot* per env step, and the mixture run has five of them, so the
checkpoint taken at real env step *N* is written as ``ckpt_{5N}_steps.zip``. E2's
multiplier was ten. The mapping is computed here rather than typed, because a wrong
mapping evaluates a real checkpoint at the wrong x position and nothing looks broken.

Concurrency is capped because BlueSky is a per-process singleton (so parallelism has to
be across processes) and this machine has four performance cores that other work also
uses. Each worker pins torch to one thread.

Run:
    python -m scripts.run_frozenmix_eval --tag ma_sac_arcmask_pohull_geo6_frozenmix_seed0
    python -m scripts.run_frozenmix_eval --tag ... --jobs 2 --episodes 1000
"""
import argparse
import os
import subprocess
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

#: §3's grid, in real env steps.
GRID = (25_000, 50_000, 100_000, 150_000, 200_000, 225_000)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", required=True, help="training run tag (checkpoint dir name)")
    p.add_argument("--env", default="ma_arcmask_pohull_geo6")
    p.add_argument("--n-learner", type=int, default=5,
                   help="SB3-timestep multiplier used when the checkpoints were named")
    p.add_argument("--grid", default=",".join(str(g) for g in GRID),
                   help="comma-separated real-env-step checkpoints")
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--prefix", default="fmix")
    p.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "eval_ma_geo6", "curve"))
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    assert args.seed != 42, "seed 42 is the scored set (CLAUDE.md RNG hygiene)"

    ck_dir = os.path.join(REPO_ROOT, "models", "checkpoints", args.tag)
    os.makedirs(args.out_dir, exist_ok=True)
    jobs = []
    for n in [int(x) for x in args.grid.split(",")]:
        model = os.path.join(ck_dir, f"ckpt_{n * args.n_learner}_steps")
        out = os.path.join(args.out_dir, f"{args.prefix}_{n}.csv")
        if not os.path.exists(model + ".zip"):
            print(f"[eval] MISSING {model}.zip -- env step {n:,} skipped")
            continue
        if os.path.exists(out):
            print(f"[eval] have {out} -- skipped")
            continue
        jobs.append((n, [sys.executable, "-u", "-m", "scripts.eval_zoo_model",
                         "--env", args.env, "--algo", "sac", "--model", model,
                         "--seed", str(args.seed), "--episodes", str(args.episodes),
                         "--torch-threads", "1", "--out", out]))
    for n, cmd in jobs:
        print(f"[eval] env step {n:,} -> {cmd[-1]}")
    if args.dry_run or not jobs:
        return

    running, t0 = [], time.perf_counter()
    while jobs or running:
        while jobs and len(running) < args.jobs:
            n, cmd = jobs.pop(0)
            log = open(os.path.join(args.out_dir, f"{args.prefix}_{n}.log"), "w")
            running.append((n, subprocess.Popen(cmd, cwd=REPO_ROOT, stdout=log,
                                                stderr=subprocess.STDOUT), log))
            print(f"[eval] launched {n:,} ({len(running)} running)", flush=True)
        time.sleep(5)
        for item in list(running):
            n, proc, log = item
            if proc.poll() is not None:
                log.close()
                running.remove(item)
                print(f"[eval] env step {n:,} finished rc={proc.returncode} "
                      f"at {time.perf_counter()-t0:.0f}s", flush=True)
    print(f"[eval] all done in {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
