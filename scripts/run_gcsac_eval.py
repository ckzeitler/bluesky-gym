"""
``MA_GRAPH_CRITIC_ORDER.md`` §5: the checkpoint evaluation sweep for the graph-critic arm.

Two stages, exactly as §5's mandatory selection rule states them
(inherited from ``MA_UTD_ORDER.md`` §7.3a):

1. **Screen** all nine checkpoints on the first 300 dev-2024 episodes.
2. **Confirm** the screen's best on all 1,000 -- **and the 225k checkpoint on all 1,000
   regardless**, because that is the matched-index pairing with E2's 8.12 and UTD 1.0's
   10.10. Both numbers are reported; §5 forbids dropping either.

Selection is on pooled cost per agent among checkpoints whose goal completion is not
resolved below the 97.79 % guard rail, with the raw cost-argmin printed alongside whenever
the guard rail changes the answer -- the standing rule, so the disclosure is structural.

Concurrency is deliberately modest. ``MA_UTD_ORDER.md`` Deviation 5 records a parallel
sweep launched at ``--torch-threads 1`` on the stated expectation that it would "sit
cleanly on ten cores"; that flag pins torch only, numpy/OpenBLAS keeps its own pool, load
average reached 35 and the sweep took four hours instead of one. ``OMP_NUM_THREADS`` and
friends are pinned here as well as ``--torch-threads``, and the default width is 3.

Run:  python -m scripts.run_gcsac_eval --stage screen
      python -m scripts.run_gcsac_eval --stage confirm --checkpoints 75000,225000
"""
import argparse
import os
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

TAG = "ma_gcsac_arcmask_pohull_geo6_central_seed0"
ENV_TAG = "ma_arcmask_pohull_geo6_central"
#: The nine checkpoint indices, in real env steps -- the same grid E2 and UTD 1.0 were
#: evaluated at (§3).
GRID = [25_000, 50_000, 75_000, 100_000, 125_000, 150_000, 175_000, 200_000, 225_000]
#: Always confirmed on all 1,000 whatever the screen says (§5).
MATCHED = 225_000
DEV_SEED = 2024
OUT_DIR = os.path.join(REPO_ROOT, "eval_ma_geo6", "curve")

#: One thread per library, not just torch. See the module docstring.
THREAD_ENV = {k: "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                               "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                               "VECLIB_MAXIMUM_THREADS")}


def ckpt_path(env_steps):
    """CheckpointCallback names by SB3 steps, which are n_agents per real env step."""
    return os.path.join(REPO_ROOT, "models", "checkpoints", TAG,
                        f"ckpt_{env_steps * 10}_steps")


def out_path(env_steps, episodes):
    stem = f"gcsac_{env_steps}" + ("_300" if episodes == 300 else "")
    return os.path.join(OUT_DIR, stem + ".csv")


def one(env_steps, episodes, dry=False):
    ck = ckpt_path(env_steps)
    if not os.path.exists(ck + ".zip"):
        return None, f"missing {os.path.basename(ck)}.zip"
    out = out_path(env_steps, episodes)
    if os.path.exists(out):
        return None, f"exists {os.path.relpath(out, REPO_ROOT)}"
    cmd = [sys.executable, "-u", "-m", "scripts.eval_zoo_model",
           "--env", ENV_TAG, "--algo", "graph_critic_sac", "--model", ck,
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
    p.add_argument("--checkpoints", default="",
                   help="confirm stage: comma-separated env-step indices. The matched "
                        f"{MATCHED} is added whether named or not (§5).")
    p.add_argument("--width", type=int, default=3, help="concurrent eval processes")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    if args.stage == "screen":
        todo, episodes = list(GRID), 300
    else:
        todo = [int(x) for x in args.checkpoints.split(",") if x.strip()]
        if MATCHED not in todo:
            todo.append(MATCHED)
            print(f"[run_gcsac_eval] adding the matched-index checkpoint {MATCHED} -- "
                  f"§5 evaluates it on all 1,000 regardless of the screen")
        todo, episodes = sorted(set(todo)), 1000

    print(f"[run_gcsac_eval] {args.stage}: {len(todo)} checkpoints x {episodes} episodes "
          f"on dev seed {DEV_SEED}, width {args.width}")
    running, queue = [], list(todo)
    while queue or running:
        while queue and len(running) < args.width:
            step = queue.pop(0)
            proc, note = one(step, episodes, args.dry_run)
            if proc is None:
                print(f"  skip {step:>7}: {note}")
            else:
                print(f"  start {step:>7} -> {os.path.relpath(note, REPO_ROOT)}")
                running.append((step, proc))
        if not running:
            break
        step, proc = running.pop(0)
        rc = proc.wait()
        print(f"  done  {step:>7}: exit {rc}")
        if rc != 0:
            print(f"  !! {step} failed; see "
                  f"{os.path.relpath(out_path(step, episodes), REPO_ROOT)}.log")
    print("[run_gcsac_eval] complete -- now run scripts.analyze_graph_critic")


if __name__ == "__main__":
    main()
