"""
``MA_BUFFER_ORDER.md`` Reading 3: the checkpoint screen and confirmation for the three
replay-retention arms.

Two stages, the standing multi-agent rule (``MA_UTD_ORDER.md`` §7.3a, restated as the
graph-critic order's §5):

1. **Screen** every checkpoint of every arm on the first 300 dev-2024 episodes. Three arms
   x nine checkpoints = 27 screens. The whole screen is reported, not just the winner --
   E2's best checkpoint was its *earliest*, and reporting only the final one overstated the
   native-vs-transfer gap roughly two-fold.
2. **Confirm** each arm's selected checkpoint on all 1,000 dev-2024 episodes, **plus the
   225,000-step checkpoint of every arm regardless**, because that is the matched index
   against E2's 8.124 and UTD 1.0's 10.10.

Selection is on pooled cost per agent among checkpoints whose goal completion is not
resolved below the 97.79 % guard rail (the zero-shot transfer arm's goal rate), with the raw
cost-argmin printed alongside whenever the guard rail changes the answer.

Concurrency is 3 by default and every thread-pool variable is pinned, not just torch's:
``MA_UTD_ORDER.md`` Deviation 5 records a sweep launched at ``--torch-threads 1`` on the
expectation that it would sit cleanly on ten cores, where numpy/OpenBLAS kept its own pool,
load average reached 35 and the sweep took four hours instead of one.

Run:  python -m scripts.run_buffer_eval --stage screen
      python -m scripts.run_buffer_eval --stage confirm --checkpoints bufctl=25000,buf4x=50000
"""
import argparse
import os
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

ARMS = ("bufctl", "buf4x", "buffull")
ENV_TAG = "ma_arcmask_pohull_geo6"
#: The nine checkpoint indices, in real env steps -- the grid E2, UTD 1.0 and the graph
#: critic were evaluated at.
GRID = [25_000, 50_000, 75_000, 100_000, 125_000, 150_000, 175_000, 200_000, 225_000]
#: Confirmed on all 1,000 for every arm whatever the screen says: the matched index.
MATCHED = 225_000
DEV_SEED = 2024
OUT_DIR = os.path.join(REPO_ROOT, "eval_ma_geo6", "buffer")

THREAD_ENV = {k: "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                               "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                               "VECLIB_MAXIMUM_THREADS")}


def tag(arm):
    return f"ma_sac_arcmask_pohull_geo6_{arm}_seed0"


def ckpt_path(arm, env_steps):
    """CheckpointCallback names by SB3 steps, which are n_agents per real env step."""
    return os.path.join(REPO_ROOT, "models", "checkpoints", tag(arm),
                        f"ckpt_{env_steps * 10}_steps")


def out_path(arm, env_steps, episodes):
    stem = f"{arm}_{env_steps}" + ("_300" if episodes == 300 else "")
    return os.path.join(OUT_DIR, stem + ".csv")


def one(arm, env_steps, episodes, dry=False):
    ck = ckpt_path(arm, env_steps)
    if not os.path.exists(ck + ".zip"):
        return None, f"missing {os.path.basename(ck)}.zip"
    out = out_path(arm, env_steps, episodes)
    if os.path.exists(out):
        return None, f"exists {os.path.relpath(out, REPO_ROOT)}"
    cmd = [sys.executable, "-u", "-m", "scripts.eval_zoo_model",
           "--env", ENV_TAG, "--algo", "sac", "--model", ck,
           "--seed", str(DEV_SEED), "--episodes", str(episodes),
           "--n-agents", "10", "--torch-threads", "1", "--out", out]
    if dry:
        return None, " ".join(cmd)
    env = dict(os.environ, **THREAD_ENV)
    log = open(out.replace(".csv", ".log"), "w")
    return subprocess.Popen(cmd, cwd=REPO_ROOT, env=env, stdout=log,
                            stderr=subprocess.STDOUT), out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=["screen", "confirm"], required=True)
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--checkpoints", default="",
                   help="confirm stage: comma-separated arm=env_steps. The matched "
                        f"{MATCHED} is added for every arm whether named or not.")
    p.add_argument("--width", type=int, default=3, help="concurrent eval processes")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    bad = set(arms) - set(ARMS)
    if bad:
        p.error(f"unknown arm(s): {', '.join(sorted(bad))}")

    os.makedirs(OUT_DIR, exist_ok=True)
    if args.stage == "screen":
        jobs = [(a, s) for a in arms for s in GRID]
        episodes = 300
    else:
        jobs = []
        for item in args.checkpoints.split(","):
            item = item.strip()
            if not item:
                continue
            arm, _, step = item.partition("=")
            if arm not in ARMS or not step.isdigit():
                p.error(f"--checkpoints wants arm=env_steps entries; got {item!r}")
            jobs.append((arm, int(step)))
        for a in arms:
            if (a, MATCHED) not in jobs:
                jobs.append((a, MATCHED))
                print(f"[run_buffer_eval] adding {a}'s matched-index checkpoint "
                      f"{MATCHED} -- evaluated on all 1,000 regardless of the screen")
        jobs, episodes = sorted(set(jobs)), 1000

    print(f"[run_buffer_eval] {args.stage}: {len(jobs)} evaluations x {episodes} episodes "
          f"on dev seed {DEV_SEED}, width {args.width}")
    running, queue = [], list(jobs)
    while queue or running:
        while queue and len(running) < args.width:
            arm, step = queue.pop(0)
            proc, note = one(arm, step, episodes, args.dry_run)
            if proc is None:
                print(f"  skip {arm:>8} {step:>7}: {note}")
            else:
                print(f"  start {arm:>8} {step:>7} -> "
                      f"{os.path.relpath(note, REPO_ROOT)}", flush=True)
                running.append((arm, step, proc))
        if not running:
            break
        arm, step, proc = running.pop(0)
        rc = proc.wait()
        print(f"  done  {arm:>8} {step:>7}: exit {rc}", flush=True)
        if rc != 0:
            print(f"  !! see {os.path.relpath(out_path(arm, step, episodes), REPO_ROOT)}"
                  f".log")
    print("[run_buffer_eval] complete")


if __name__ == "__main__":
    main()
