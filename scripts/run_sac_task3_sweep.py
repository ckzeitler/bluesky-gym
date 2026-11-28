"""
SAC_IMPROVEMENT_PLAN.md Task 3 driver: Stage 1 coordinate screening + Stage 2 joint
d_heading x action_frequency grid, all against shield_shaped at T_budget=3M
(TASK2_T_BUDGET.md), 2 seeds/cell. Stage 2 cells run first (mechanistic argument,
and the arm most exposed to the d_heading/action_frequency plumbing this session
just fixed on the eval side -- want any remaining bug to surface in hours, not
days). The plan's own table has 6 Stage-2 cells (not the "7" in its prose); this
driver uses the table.

Buffer size fixed at 1e6 for every cell (matches the Task-1 baseline the "current"
control rows reuse -- eval_sac5m/ckpt/seed{0,1}_step3000000.csv -- so buffer size
isn't a hidden confound on top of the swept factor).

Stage 2's af=5/af=20 cells hold SIMULATED SECONDS constant at the af=10 baseline's
3M x 10s = 30M sim-seconds (SAC_IMPROVEMENT_PLAN.md Task 3 Stage 2 note), so
timesteps scale inversely with action_frequency: af=5 -> 6M, af=10 -> 3M,
af=20 -> 1.5M. This also scales UTD/gradient count with env-steps (train_freq is
step-based) -- an inherent confound, not a bug, to be stated in the writeup.

Concurrency: HIGH for the first ~10h (user has no competing load on the machine
during that window), then drops to LOW for the remainder (user resuming normal
use). Skips any cell whose final model .zip already exists, so it's safe to
kill and re-launch. Runs the 300-episode dev-2024 eval for a cell inline when
that cell's training finishes (no separate polling watcher --
feedback_dont_duplicate_background_watchers.md) rather than a separate loop.

Launch (from repo root, backgrounded, survives terminal/session exit):
    caffeinate -i /Users/cz/miniforge3/bin/python -m scripts.run_sac_task3_sweep \
        > logs/task3_sweep/driver.log 2>&1 &
"""
import os
import subprocess
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = "/Users/cz/miniforge3/bin/python"
LOG_DIR = os.path.join(REPO_ROOT, "logs", "task3_sweep")
EVAL_DIR = os.path.join(REPO_ROOT, "eval_task3")
MODELS_DIR = os.path.join(REPO_ROOT, "models")

TRAIN_POOL_HIGH = 3  # resume after 2026-08-10 crash: forced 3-way throughout, user has
                      # daytime foreground load on the machine (was 6/3 split before the crash)
TRAIN_POOL_LOW = 3
EVAL_POOL = 2
HIGH_WINDOW_S = 10 * 3600
POLL_S = 20

BUFFER_SIZE = 1_000_000
SEEDS = [0, 1]

# (label, train_kwargs) -- train_kwargs are extra CLI flags beyond --env/--seed/
# --timesteps/--buffer-size/--label, which the driver always sets.
STAGE2 = [
    ("t3_dh20af5",  dict(d_heading=20, action_frequency=5,  timesteps=6_000_000)),
    ("t3_dh20af10", dict(d_heading=20, action_frequency=10, timesteps=3_000_000)),
    ("t3_dh45af5",  dict(d_heading=45, action_frequency=5,  timesteps=6_000_000)),
    ("t3_dh45af20", dict(d_heading=45, action_frequency=20, timesteps=1_500_000)),
    ("t3_dh90af5",  dict(d_heading=90, action_frequency=5,  timesteps=6_000_000)),
    ("t3_dh90af10", dict(d_heading=90, action_frequency=10, timesteps=3_000_000)),
]
STAGE1 = [
    ("t3_gamma0995",   dict(gamma=0.995)),
    ("t3_gamma0999",   dict(gamma=0.999)),
    ("t3_gs5",         dict(gradient_steps=5)),
    ("t3_gs20",        dict(gradient_steps=20)),
    ("t3_entcoef005",  dict(ent_coef=0.05)),
    ("t3_entcoef02",   dict(ent_coef=0.2)),
    ("t3_net400x300",  dict(net_arch="400,300")),
    ("t3_net512x512",  dict(net_arch="512,512")),
]
for _, kw in STAGE1:
    kw.setdefault("timesteps", 3_000_000)

CELLS = STAGE2 + STAGE1


def model_path(label, seed):
    return os.path.join(MODELS_DIR, f"sac_shield_shaped_{label}_seed{seed}.zip")


def eval_path(label, seed):
    return os.path.join(EVAL_DIR, f"{label}_seed{seed}.csv")


def build_jobs():
    jobs = []
    for label, kw in CELLS:
        d_heading = kw.get("d_heading", 45.0)
        action_frequency = kw.get("action_frequency", 10)
        for seed in SEEDS:
            jobs.append(dict(label=label, seed=seed, d_heading=d_heading,
                             action_frequency=action_frequency, **{
                                 k: v for k, v in kw.items()
                                 if k not in ("d_heading", "action_frequency")
                             }))
    return jobs


def train_cmd(job):
    cmd = [PY, "-m", "scripts.train_competition_sac",
           "--env", "shield_shaped", "--seed", str(job["seed"]),
           "--timesteps", str(job["timesteps"]),
           "--buffer-size", str(BUFFER_SIZE),
           "--label", job["label"],
           "--d-heading", str(job["d_heading"]),
           "--action-frequency", str(job["action_frequency"]),
           "--n-envs", "1", "--device", "cpu", "--torch-threads", "1"]
    if "gamma" in job:
        cmd += ["--gamma", str(job["gamma"])]
    if "gradient_steps" in job:
        cmd += ["--gradient-steps", str(job["gradient_steps"])]
    if "ent_coef" in job:
        cmd += ["--ent-coef", str(job["ent_coef"])]
    if "net_arch" in job:
        cmd += ["--net-arch", job["net_arch"]]
    return cmd


def eval_cmd(job):
    tag = f"{job['label']}_seed{job['seed']}"
    return [PY, "-m", "scripts.eval_competition_model",
            "--env", "shield_shaped", "--algo", "sac",
            "--model", model_path(job["label"], job["seed"])[:-len(".zip")],
            "--d-heading", str(job["d_heading"]),
            "--action-frequency", str(job["action_frequency"]),
            "--eval-seed", "2024", "--episodes", "300",
            "--config", tag,
            "--out", eval_path(job["label"], job["seed"])]


SUBPROC_ENV = dict(os.environ)
SUBPROC_ENV.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")


def launch(cmd, log_path):
    logf = open(log_path, "w")
    return subprocess.Popen(cmd, cwd=REPO_ROOT, env=SUBPROC_ENV,
                            stdout=logf, stderr=subprocess.STDOUT), logf


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(EVAL_DIR, exist_ok=True)
    start = time.time()

    jobs = build_jobs()
    queue = [j for j in jobs if not os.path.exists(model_path(j["label"], j["seed"]))]
    skipped = len(jobs) - len(queue)
    print(f"[driver] {len(jobs)} total cells, {skipped} already done, "
          f"{len(queue)} queued", flush=True)

    train_running = {}   # Popen -> (job, logf)
    eval_running = {}     # Popen -> (job, logf)
    eval_queue = []

    def train_pool_size():
        return TRAIN_POOL_HIGH if (time.time() - start) < HIGH_WINDOW_S else TRAIN_POOL_LOW

    while queue or train_running or eval_queue or eval_running:
        # reap finished training jobs
        for p in list(train_running):
            if p.poll() is not None:
                job, logf = train_running.pop(p)
                logf.close()
                tag = f"{job['label']}_seed{job['seed']}"
                if p.returncode == 0:
                    print(f"[driver] TRAIN DONE {tag} rc=0 -> queued for eval", flush=True)
                    eval_queue.append(job)
                else:
                    print(f"[driver] TRAIN FAILED {tag} rc={p.returncode}, "
                          f"see logs/task3_sweep/{tag}.log", flush=True)

        # reap finished eval jobs
        for p in list(eval_running):
            if p.poll() is not None:
                job, logf = eval_running.pop(p)
                logf.close()
                tag = f"{job['label']}_seed{job['seed']}"
                status = "ok" if p.returncode == 0 else f"FAILED rc={p.returncode}"
                print(f"[driver] EVAL {status} {tag}", flush=True)

        # launch more training jobs up to the current pool size
        pool = train_pool_size()
        while queue and len(train_running) < pool:
            job = queue.pop(0)
            tag = f"{job['label']}_seed{job['seed']}"
            print(f"[driver] TRAIN START {tag} (pool={pool}) {job}", flush=True)
            p, logf = launch(train_cmd(job), os.path.join(LOG_DIR, f"{tag}.log"))
            train_running[p] = (job, logf)

        # launch more eval jobs up to EVAL_POOL
        while eval_queue and len(eval_running) < EVAL_POOL:
            job = eval_queue.pop(0)
            tag = f"{job['label']}_seed{job['seed']}"
            print(f"[driver] EVAL START {tag}", flush=True)
            p, logf = launch(eval_cmd(job), os.path.join(LOG_DIR, f"eval_{tag}.log"))
            eval_running[p] = (job, logf)

        time.sleep(POLL_S)

    print(f"[driver] ALL {len(jobs)} CELLS COMPLETE at {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
