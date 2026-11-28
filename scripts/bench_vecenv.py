"""
Phase B1 spike: can BlueSky be vectorised across processes?

CLAUDE.md and TESTING.md both say "no SubprocVecEnv". That rule is about the
*within-process* singleton (``bs.sim``, ``bs.traf``, ``bs.stack`` are module
globals). Separate OS processes each get their own interpreter and their own
BlueSky -- and ``scripts/multi_processing_example.py`` already does exactly this
on ``SectorCREnv-v0``. This script tests whether it holds for the competition env.

Checks, in order:
  1. Feasibility  -- N children each run their own BlueSky without collision.
  2. Independence -- children produce distinct observations and advance separately.
  3. Scaling      -- aggregate env-steps/s vs n_envs, to find the knee.

Run (from repo root, on an IDLE machine):
    python -m scripts.bench_vecenv --n-envs 1,2,4,8,10 --steps 300

``start_method="spawn"`` is forced: under ``fork`` the child would inherit an
already-``bs.init``-ed module, which is the likeliest failure mode and would also
diverge between macOS (spawn default) and Linux (fork default).
"""
import argparse
import csv
import os
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np


def make_env_fn(tag, seed):
    """Module-level factory -> picklable for the spawn start method."""
    def _init():
        # Re-insert on the child: spawn does not inherit sys.path edits reliably.
        if REPO_ROOT not in sys.path:
            sys.path.insert(0, REPO_ROOT)
        from scripts.bench_throughput import build_sa
        env = build_sa(tag)
        env.reset(seed=seed)
        return env
    return _init


def run(tag, n_envs, steps, start_method="spawn"):
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    fns = [make_env_fn(tag, 1000 + i) for i in range(n_envs)]
    if n_envs == 1:
        venv = DummyVecEnv(fns)              # regression anchor: today's path
        kind = "dummy"
    else:
        venv = SubprocVecEnv(fns, start_method=start_method)
        kind = f"subproc-{start_method}"

    obs = venv.reset()

    # --- independence: children must not be lock-stepped clones ---
    # Hash the FULL observation per env, not one key: several keys (airspeed in
    # particular) are identical across envs at reset by construction, so a
    # single-key check reports false collisions.
    def _fingerprints(o):
        if isinstance(o, dict):
            flat = np.concatenate(
                [np.asarray(o[k]).reshape(n_envs, -1) for k in sorted(o)], axis=1)
        else:
            flat = np.asarray(o).reshape(n_envs, -1)
        return {row.tobytes() for row in flat}

    n_unique = len(_fingerprints(obs))

    t0 = time.perf_counter()
    for _ in range(steps):
        actions = np.stack([venv.action_space.sample() for _ in range(n_envs)])
        obs, rew, done, info = venv.step(actions)
    wall = time.perf_counter() - t0
    venv.close()

    total = steps * n_envs
    return dict(env=tag, kind=kind, n_envs=n_envs, steps_per_env=steps,
                total_env_steps=total, wall_s=wall,
                env_steps_per_s=total / wall,
                sim_seconds_per_s=total * 10 / wall,   # action_frequency=10, DT=1
                unique_first_obs=n_unique)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", default="base_shaped")
    p.add_argument("--n-envs", default="1,2,4,8,10")
    p.add_argument("--steps", type=int, default=300, help="steps per child env")
    p.add_argument("--start-method", default="spawn", choices=["spawn", "fork", "forkserver"])
    p.add_argument("--out", default=os.path.join(REPO_ROOT, "bench"))
    args = p.parse_args()

    counts = [int(x) for x in args.n_envs.split(",")]
    try:
        load1 = os.getloadavg()[0]
        ncpu = os.cpu_count() or 1
        if load1 > 0.5 * ncpu:
            print(f"\n  !! load average {load1:.1f} on {ncpu} cores -- machine is BUSY.")
            print("     Scaling numbers will be wrong. Re-run when idle.\n")
    except (AttributeError, OSError):
        pass

    rows = []
    base = None
    for n in counts:
        print(f"\n== n_envs={n} ({args.env}) ==")
        try:
            r = run(args.env, n, args.steps, args.start_method)
        except Exception as e:
            print(f"  FAILED: {type(e).__name__}: {e}")
            rows.append(dict(env=args.env, n_envs=n, error=f"{type(e).__name__}: {e}"[:300]))
            continue
        if base is None:
            base = r["env_steps_per_s"]
        r["speedup_vs_1"] = r["env_steps_per_s"] / base
        rows.append(r)
        print(f"  {r['env_steps_per_s']:8.1f} env-steps/s  "
              f"({r['speedup_vs_1']:.2f}x)  "
              f"{r['sim_seconds_per_s']:,.0f} sim-s/s  "
              f"unique first obs: {r['unique_first_obs']}/{n}")

    ok = [r for r in rows if "error" not in r]
    if ok:
        print("\n" + f"{'n_envs':>7}{'st/s':>10}{'speedup':>10}{'per-env':>10}{'unique':>8}")
        print("-" * 45)
        for r in ok:
            print(f"{r['n_envs']:>7}{r['env_steps_per_s']:>10.1f}"
                  f"{r['speedup_vs_1']:>9.2f}x{r['env_steps_per_s']/r['n_envs']:>10.1f}"
                  f"{r['unique_first_obs']:>6}/{r['n_envs']}")

        best = max(ok, key=lambda r: r["env_steps_per_s"])
        print(f"\n== Gate B1 ==")
        print(f"  best: n_envs={best['n_envs']} at {best['env_steps_per_s']:.1f} env-steps/s "
              f"({best['speedup_vs_1']:.2f}x over n_envs=1)")
        four = next((r for r in ok if r["n_envs"] == 4), None)
        if four:
            verdict = "PASS" if four["speedup_vs_1"] >= 3.0 else "FAIL"
            print(f"  gate (>=3x at n_envs=4): {verdict} ({four['speedup_vs_1']:.2f}x)")

    if rows:
        os.makedirs(args.out, exist_ok=True)
        path = os.path.join(args.out, "vecenv_scaling.csv")
        keys = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"\n[bench] wrote {path}")


if __name__ == "__main__":
    main()
