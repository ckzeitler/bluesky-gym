"""
``MA_FROZEN_MIX_ORDER.md`` §2: the pre-launch validation of the frozen-mixture trainer.

Five checks, one mode each. Every mode that touches BlueSky has to run in its **own
interpreter** -- BlueSky is a process-global singleton, and two environments in one
process leak state into each other in exactly the way that makes a paired diagnostic
read as a real effect (the identical-dynamics / divergent-metrics tell). ``--mode all``
therefore re-invokes this file as subprocesses rather than looping in place.

* ``fidelity``  -- §2.1. Ten frozen slots, zero learner slots, 20 episodes on dev seed
  2024. The resulting per-agent scored metrics are compared against the *existing*
  zero-shot transfer evaluation on the same scenarios. Agreement proves the trainer-side
  padding shim and deterministic pathway are the eval harness's, before anything trains.
* ``rngtrace``  -- §2.3. Dumps the environment's bit-generator state after every reset.
  Run once with the mixture and once without; the two traces must be identical, which is
  the standing pairing property (the slot generator must never touch the scenario stream).
  The environment draws from its generator only in ``reset``, so the state after reset
  *k* is a complete fingerprint of the stream regardless of what the policies did.
* ``throughput`` -- §2.4. Env steps per second with and without the frozen forward pass.
* ``compare``   -- reads what the other modes wrote and prints the verdicts.

§2.2 (buffer purity) and §2.5 (the smoke gate) are not modes here: purity is asserted
per episode inside ``MixMetricsCallback`` on every run, and the smoke gate is a short
invocation of the real trainer. Both are exercised by the smoke run, which is the
≥20-episode evidence §2.2 asks for.

Run:
    python -m scripts.validate_frozen_mix --mode all --out-dir eval_ma_geo6/frozenmix_val
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch

# Pinned to 1, not for speed: the reference transfer evaluation was produced with one
# torch thread, and a multi-threaded matmul reduces in a different order. The resulting
# 1e-16 action difference is amplified by 3,000 simulated seconds of closed-loop flight
# into whole-second differences in `flight_time` -- which is what §2.1 would then read as
# a shim failure.
torch.set_num_threads(1)

METRIC_KEYS = ["waypoint_reached", "flight_time", "intrusion_events", "intrusion_time",
               "restricted_area_events", "time_in_restricted_area",
               "sector_exit_events", "time_outside_sector"]
TRANSFER_CSV = os.path.join(REPO_ROOT, "eval_transfer", "geo6_sa_in_ma_dev2024.csv")


def _mix(n_learner, tag, slot_seed=0, frozen_model=None):
    from scripts.frozen_mix import build_mix_env
    kw = {} if frozen_model is None else dict(frozen_model=frozen_model)
    venv, mix, raw, frozen = build_mix_env(tag=tag, n_agents=10, n_learner=n_learner,
                                           slot_seed=slot_seed, **kw)
    return mix, raw


def _run_episodes(mix, raw, n_episodes, seed, on_reset=None, collect=False):
    """Drive the mixture wrapper directly for ``n_episodes`` whole episodes.

    Learner slots (if any) act with the zero action -- this file never trains; it only
    needs the environment stepped. Returns the per-episode ``final_*`` summaries when
    ``collect`` is set.
    """
    act_dim = mix.act_dim
    mix.reset(seed=seed)
    if on_reset:
        on_reset(0, raw)
    out, ep = [], 0
    while ep < n_episodes:
        mix.step_async(np.zeros((mix.n_learner, act_dim)))
        _, _, _, _ = mix.step_wait()
        if mix.n_episodes > ep:
            ep = mix.n_episodes
            if collect:
                out.append([dict(i) for i in mix.full_infos])
            if on_reset:
                on_reset(ep, raw)
    return out


# ------------------------------------------------------------------ §2.1 fidelity
def mode_fidelity(args):
    mix, raw = _mix(0, args.env, frozen_model=args.frozen_model)
    t0 = time.perf_counter()
    eps = _run_episodes(mix, raw, args.episodes, args.seed, collect=True)
    rows = []
    for e, infos in enumerate(eps):
        for i, inf in enumerate(infos):
            if "final_waypoint_reached" not in inf:
                raise SystemExit(f"episode {e} agent slot {i} has no final_* summary")
            rows.append({"episode_index": e, "agent": raw.possible_agents[i],
                         **{k: float(inf[f"final_{k}"]) for k in METRIC_KEYS}})
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["episode_index", "agent"] + METRIC_KEYS)
        w.writeheader(); w.writerows(rows)
    print(f"[fidelity] {len(rows)} agent-episodes over {len(eps)} episodes in "
          f"{time.perf_counter()-t0:.0f}s -> {args.out}")


# ------------------------------------------------------------------ §2.3 rng trace
def mode_rngtrace(args):
    mix, raw = _mix(args.n_learner, args.env, slot_seed=args.slot_seed,
                    frozen_model=args.frozen_model)
    states = []

    def snap(ep, env):
        st = env.np_random_state()
        states.append(json.dumps(st, sort_keys=True, default=str))

    _run_episodes(mix, raw, args.episodes, args.seed, on_reset=snap)
    with open(args.out, "w") as f:
        json.dump({"n_learner": args.n_learner, "seed": args.seed,
                   "episodes": args.episodes, "states": states}, f)
    print(f"[rngtrace] n_learner={args.n_learner}: {len(states)} reset states -> {args.out}")


# ------------------------------------------------------------------ §2.4 throughput
def mode_throughput(args):
    mix, raw = _mix(args.n_learner, args.env, frozen_model=args.frozen_model)
    mix.reset(seed=args.seed)
    act = np.zeros((mix.n_learner, mix.act_dim))
    for _ in range(20):                       # warm the field/mask caches
        mix.step_async(act); mix.step_wait()
    t0 = time.perf_counter()
    for _ in range(args.steps):
        mix.step_async(act); mix.step_wait()
    dt = time.perf_counter() - t0
    res = {"n_learner": args.n_learner, "steps": args.steps, "seconds": dt,
           "env_steps_per_s": args.steps / dt}
    with open(args.out, "w") as f:
        json.dump(res, f)
    print(f"[throughput] n_learner={args.n_learner}: {res['env_steps_per_s']:.2f} "
          f"env steps/s over {args.steps} steps -> {args.out}")


# ------------------------------------------------------------------ compare
def _load_transfer(n_episodes):
    with open(TRANSFER_CSV) as f:
        rows = [r for r in csv.DictReader(f) if int(r["episode_index"]) < n_episodes]
    return {(int(r["episode_index"]), r["agent"]):
            {k: float(r[k]) for k in METRIC_KEYS} for r in rows}


def mode_compare(args):
    d = args.out_dir
    ok = True
    print("=" * 92)
    print("MA_FROZEN_MIX_ORDER.md §2 -- pre-launch validation")
    print("=" * 92)

    # -- §2.1
    path = os.path.join(d, "fidelity_allfrozen.csv")
    with open(path) as f:
        mine = {(int(r["episode_index"]), r["agent"]):
                {k: float(r[k]) for k in METRIC_KEYS} for r in csv.DictReader(f)}
    n_ep = max(k[0] for k in mine) + 1
    ref = _load_transfer(n_ep)
    missing = sorted(set(mine) - set(ref))
    print(f"\n§2.1 frozen-policy fidelity -- {len(mine)} agent-episodes over {n_ep} "
          f"episodes, against {os.path.relpath(TRANSFER_CSV, REPO_ROOT)}")
    if missing:
        print(f"  MISMATCHED KEYS: {missing[:5]}"); ok = False
    worst = {}
    for k in METRIC_KEYS:
        diffs = np.array([mine[a][k] - ref[a][k] for a in mine if a in ref])
        worst[k] = (float(np.abs(diffs).max()), float(diffs.mean()))
        flag = "" if worst[k][0] == 0.0 else "   <-- differs"
        print(f"  {k:28s} max|diff| {worst[k][0]:12.6g}   mean diff {worst[k][1]:+12.6g}{flag}")
    exact = all(v[0] == 0.0 for v in worst.values())
    print("  verdict: " + ("EXACT agreement on every scored metric" if exact
                            else "NOT exact -- see the rows flagged above"))
    ok = ok and exact

    # -- §2.3
    a = json.load(open(os.path.join(d, "rng_mix_on.json")))
    b = json.load(open(os.path.join(d, "rng_mix_off.json")))
    same = a["states"] == b["states"]
    print(f"\n§2.3 slot-assignment RNG isolation -- {len(a['states'])} reset states, "
          f"mixture on (n_learner={a['n_learner']}) vs off (n_learner={b['n_learner']})")
    first = next((i for i, (x, y) in enumerate(zip(a["states"], b["states"])) if x != y),
                 None)
    print("  verdict: " + ("scenario stream BIT-IDENTICAL" if same
                            else f"DIVERGES at reset {first}"))
    ok = ok and same

    # -- §2.4
    on = json.load(open(os.path.join(d, "throughput_mix.json")))
    off = json.load(open(os.path.join(d, "throughput_nomix.json")))
    print(f"\n§2.4 throughput (gating nothing; the machine is shared)")
    print(f"  with the frozen co-players    {on['env_steps_per_s']:6.2f} env steps/s")
    print(f"  without (all slots learner)   {off['env_steps_per_s']:6.2f} env steps/s")
    print(f"  cost of the mixture           "
          f"{100*(1 - on['env_steps_per_s']/off['env_steps_per_s']):+5.1f} %")

    print("\n" + "=" * 92)
    print(f"OVERALL: {'PASS' if ok else 'FAIL'}")
    print("=" * 92)
    return 0 if ok else 1


# ------------------------------------------------------------------ driver
def mode_all(args):
    d = args.out_dir
    os.makedirs(d, exist_ok=True)
    jobs = [
        ["--mode", "fidelity", "--episodes", str(args.episodes),
         "--out", os.path.join(d, "fidelity_allfrozen.csv")],
        ["--mode", "rngtrace", "--n-learner", "5", "--episodes", str(args.rng_episodes),
         "--out", os.path.join(d, "rng_mix_on.json")],
        ["--mode", "rngtrace", "--n-learner", "10", "--episodes", str(args.rng_episodes),
         "--out", os.path.join(d, "rng_mix_off.json")],
        ["--mode", "throughput", "--n-learner", "5", "--steps", str(args.steps),
         "--out", os.path.join(d, "throughput_mix.json")],
        ["--mode", "throughput", "--n-learner", "10", "--steps", str(args.steps),
         "--out", os.path.join(d, "throughput_nomix.json")],
    ]
    for j in jobs:
        cmd = [sys.executable, "-u", "-m", "scripts.validate_frozen_mix",
               "--env", args.env, "--seed", str(args.seed),
               "--frozen-model", args.frozen_model] + j
        print(f"\n$ {' '.join(cmd[3:])}", flush=True)
        r = subprocess.run(cmd, cwd=REPO_ROOT)
        if r.returncode:
            raise SystemExit(f"mode failed: {j}")
    args.out_dir = d
    return mode_compare(args)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", required=True,
                   choices=["all", "fidelity", "rngtrace", "throughput", "compare"])
    p.add_argument("--env", default="ma_arcmask_pohull_geo6")
    p.add_argument("--frozen-model",
                   default=os.path.join(REPO_ROOT, "models",
                                        "sac_arcmask_pohull_geo6_wsa_geo6_seed0"))
    p.add_argument("--seed", type=int, default=2024,
                   help="dev seed. NOT 42 (CLAUDE.md RNG hygiene).")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--rng-episodes", type=int, default=12)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--n-learner", type=int, default=5)
    p.add_argument("--slot-seed", type=int, default=0)
    p.add_argument("--out", default="")
    p.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "eval_ma_geo6",
                                                     "frozenmix_val"))
    args = p.parse_args()
    assert args.seed != 42, "seed 42 is the scored set (CLAUDE.md RNG hygiene)"
    fn = {"all": mode_all, "fidelity": mode_fidelity, "rngtrace": mode_rngtrace,
          "throughput": mode_throughput, "compare": mode_compare}[args.mode]
    rc = fn(args)
    sys.exit(rc or 0)


if __name__ == "__main__":
    main()
