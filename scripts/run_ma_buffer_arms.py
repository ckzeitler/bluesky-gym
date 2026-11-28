"""
``MA_BUFFER_ORDER.md`` §1: the three replay-retention arms, run **sequentially**.

The order specifies three concurrent arms and sizes them at 10.7 GB of observation arrays.
Measured on this machine (``MA_BUFFER.md`` §2.2), three concurrent arms demand 12.0 GB
resident and swap 5.67 GB; the arms run one at a time peak at 6.8 GB and swap nothing. The
order's stated reason for including ``bufctl`` at all is *tree* contemporaneity, which
sequencing preserves exactly -- concurrency only ever bought wall clock. **User ruling
2026-09-03: fully sequential.**

Second user ruling of the same date: **seed the scenario stream** (``--stream-seed 7``).
The multi-agent training stream has never been seeded in any native arm; with it and the
warm-up action sampler seeded, two arms differing only in ``buffer_size`` are bit-identical
until the smaller buffer wraps (§2.5), which makes this a genuine one-variable design on a
single seed. 42 and 2024 are refused by the trainer -- they are the scored and dev-eval
sequences.

Control first, so Reading 5 (does ``bufctl`` reproduce E2?) lands before the two new arms
have finished and can be read as a tree-drift check on them.

Run (from repo root):
    python -m scripts.run_ma_buffer_arms
    python -m scripts.run_ma_buffer_arms --dry-run
    python -m scripts.run_ma_buffer_arms --arms buffull      # resume a single arm
"""
import argparse
import datetime
import os
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

#: label -> --buffer-size. Order is the run order.
ARMS = [("bufctl", 300_000), ("buf4x", 1_200_000), ("buffull", 2_271_250)]

ENV_TAG = "ma_arcmask_pohull_geo6"
SEED = 0
STREAM_SEED = 7
#: 2,271,250 SB3 steps = 227,125 real env steps = T_budget_MA. The counter ends each run;
#: there is no stop ruling on this order.
TIMESTEPS = 2_271_250
#: SB3 timestep units; the trainer divides by n_agents, so this is 25,000 real env steps --
#: the grid E2, UTD 1.0 and the graph critic were evaluated on.
CHECKPOINT_FREQ = 250_000
N_AGENTS = 10

LOG_DIR = os.path.join(REPO_ROOT, "logs", "ma_buffer")
#: The interpreter directly, never `conda run`: it buffers the child's stdout until exit,
#: which is what cost E2 its first launch (MA_PORT_RESULTS.md Deviation 12).
PYTHON = "/Users/cz/miniforge3/bin/python"


def cmd(label, buffer_size):
    return [PYTHON, "-u", "-m", "scripts.train_zoo_sac",
            "--env", ENV_TAG, "--seed", str(SEED), "--stream-seed", str(STREAM_SEED),
            "--timesteps", str(TIMESTEPS), "--buffer-size", str(buffer_size),
            "--checkpoint-freq", str(CHECKPOINT_FREQ), "--n-agents", str(N_AGENTS),
            "--torch-threads", "1", "--label", label]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arms", default="", help="comma-separated labels; default all, in order")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    todo = ARMS
    if args.arms:
        want = [a.strip() for a in args.arms.split(",") if a.strip()]
        todo = [a for a in ARMS if a[0] in want]
        missing = set(want) - {a[0] for a in todo}
        if missing:
            p.error(f"unknown arm(s): {', '.join(sorted(missing))}")

    os.makedirs(LOG_DIR, exist_ok=True)
    for label, size in todo:
        log_path = os.path.join(LOG_DIR, f"{label}.log")
        line = " ".join(cmd(label, size))
        if args.dry_run:
            print(f"[run_ma_buffer_arms] {label}: {line}")
            continue
        start = datetime.datetime.now()
        print(f"[run_ma_buffer_arms] {start:%Y-%m-%d %H:%M:%S} start {label} "
              f"(buffer_size={size:,}) -> {os.path.relpath(log_path, REPO_ROOT)}",
              flush=True)
        with open(log_path, "w") as f:
            f.write(f"# {line}\n# started {start:%Y-%m-%d %H:%M:%S}\n")
            f.flush()
            rc = subprocess.call(cmd(label, size), cwd=REPO_ROOT, stdout=f,
                                 stderr=subprocess.STDOUT)
        end = datetime.datetime.now()
        print(f"[run_ma_buffer_arms] {end:%Y-%m-%d %H:%M:%S} done {label}: exit {rc}, "
              f"{(end - start).total_seconds() / 3600:.2f} h", flush=True)
        if rc != 0:
            # Sequential by ruling: a failed arm is not a reason to burn hours on the next
            # one before the failure has been looked at.
            print(f"[run_ma_buffer_arms] halting: {label} exited {rc}", flush=True)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
