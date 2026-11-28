"""
``MA_BUFFER_ORDER.md`` §2: pre-launch validation for the replay-retention arms.

**One arm per process.** Two independent reasons, both of which have bitten this project
before:

1. Constructing three models in one interpreter would allocate all 10.7 GB of observation
   arrays during the very check that exists to decide whether 10.7 GB fits.
2. BlueSky is a process singleton, so two zoo envs in one interpreter share leaked global
   state (see the paired-diagnostics incident recorded in ``MA_PORT_RESULTS.md``'s
   deviations). §2.4's scenario-stream check is only meaningful across processes.

The three per-arm reports are summed on paper by ``--summary``, which reads the JSON each
arm writes rather than constructing anything itself.

Checks, numbered as the order numbers them:

* §2.1 buffer allocation -- ``model.replay_buffer.buffer_size == args.buffer_size //
  n_agents``, plus the allocated ``observations.shape``/``.nbytes`` and the total across
  every array the buffer owns (obs, next_obs, actions, rewards, dones, timeouts).
* §2.2 memory headroom -- this arm's total against ``psutil.virtual_memory()``; the
  three-arm sum is ``--summary``'s job.
* §2.3 ``bufctl`` reproduces E2 -- 30,000 rows, byte-identical allocation.
* §2.4 RNG hygiene -- ``--first-episode`` rolls one episode under a fixed-action policy
  and writes the scored metrics, to be compared across arms. Two parts, because the
  training stream turns out not to be seeded at all (``CompetitionZooEnv.reset`` calls
  ``seeding.np_random(None)`` when no seed is given, i.e. OS entropy, and neither the
  trainer nor the SuperSuit stack ever passes one -- true of every native multi-agent arm,
  not something this order introduces):

  - ``--stream-seed N`` seeds the raw env before the rollout, so the three arms *can* be
    compared on an identical stream. This is the check §2.4 intends.
  - the env's generator state is recorded immediately before and immediately after the
    model is constructed, which is the direct form of "the buffer change does not touch
    ``env.np_random``".

Run (from repo root):
    python -m scripts.validate_ma_buffer --arm bufctl
    python -m scripts.validate_ma_buffer --arm bufctl --first-episode
    python -m scripts.validate_ma_buffer --summary
"""
import argparse
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

#: The three arms of §1, keyed by label. `rows` is the *expected* joint-row count under the
#: `buffer_size // n_envs` division B1 settled; asserted, never assumed.
ARMS = {
    "bufctl":  300_000,
    "buf4x":   1_200_000,
    "buffull": 2_271_250,
}
ENV_TAG = "ma_arcmask_pohull_geo6"
N_AGENTS = 10
OUT_DIR = os.path.join(REPO_ROOT, "logs", "ma_buffer", "validation")


def buffer_report(rb):
    """Every array the replay buffer owns, with its shape, dtype and nbytes."""
    names = ("observations", "next_observations", "actions", "rewards", "dones",
             "timeouts")
    arrays, total = {}, 0
    for n in names:
        a = getattr(rb, n, None)
        if a is None:
            continue
        arrays[n] = dict(shape=list(a.shape), dtype=str(a.dtype), nbytes=int(a.nbytes))
        total += int(a.nbytes)
    return arrays, total


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", choices=sorted(ARMS))
    p.add_argument("--summary", action="store_true",
                   help="sum the per-arm JSON reports; constructs nothing")
    p.add_argument("--first-episode", action="store_true",
                   help="§2.4: also roll one episode and record its scored metrics")
    p.add_argument("--n-agents", type=int, default=N_AGENTS)
    p.add_argument("--stream-seed", type=int, default=None,
                   help="§2.4: seed the scenario stream before the rollout so the arms "
                        "are comparable. The training runs themselves are unseeded, "
                        "exactly as every previous native MA arm was.")
    args = p.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    if args.summary:
        return summarise("" if args.stream_seed is None
                         else f"_seed{args.stream_seed}")
    if not args.arm:
        p.error("one of --arm or --summary is required")

    import numpy as np
    import psutil
    import torch
    from stable_baselines3 import SAC
    from scripts.train_zoo_sac import make_vec_env, SAC_KWARGS

    buffer_size = ARMS[args.arm]
    torch.set_num_threads(1)
    np.random.seed(0)
    torch.manual_seed(0)

    venv, raw = make_vec_env(ENV_TAG, n_agents=args.n_agents, progress_weight=1.0,
                             intrusion_scale=1.0, restricted_scale=1.0,
                             sector_exit_scale=1.0, d_heading=45.0,
                             action_frequency=10, shield_margin_nm=None,
                             monitor_path=None, return_raw=True)
    if args.stream_seed is not None:
        # Seeding the raw env installs `_np_random`; the SuperSuit stack's later
        # unseeded reset keeps it (`reset` only reseeds when seed is not None or the
        # generator is missing), so the stream continues deterministically from here.
        raw.reset(seed=args.stream_seed)
    rng_before = raw.np_random_state() if hasattr(raw, "np_random_state") else None

    vm_before = psutil.virtual_memory()
    rss_before = psutil.Process().memory_info().rss

    sac_kwargs = dict(SAC_KWARGS)
    sac_kwargs.update(buffer_size=buffer_size)
    model = SAC("MlpPolicy", venv, device="cpu", verbose=0, **sac_kwargs)
    rb = model.replay_buffer
    rng_after = raw.np_random_state() if hasattr(raw, "np_random_state") else None

    expected_rows = max(buffer_size // args.n_agents, 1)
    arrays, total = buffer_report(rb)
    rss_after = psutil.Process().memory_info().rss
    vm = psutil.virtual_memory()

    rep = {
        "arm": args.arm,
        "requested_buffer_size": buffer_size,
        "n_envs": int(rb.n_envs),
        "buffer_size_rows": int(rb.buffer_size),
        "expected_rows": int(expected_rows),
        "rows_match": int(rb.buffer_size) == int(expected_rows),
        "obs_dim": int(venv.observation_space.shape[0]),
        "obs_dtype": str(venv.observation_space.dtype),
        "arrays": arrays,
        "buffer_nbytes_total": total,
        "buffer_gb": total / 1e9,
        "process_rss_gb_before_buffer": rss_before / 1e9,
        "process_rss_gb_after_buffer": rss_after / 1e9,
        "rss_delta_gb": (rss_after - rss_before) / 1e9,
        "vm_total_gb": vm.total / 1e9,
        "vm_available_gb_before": vm_before.available / 1e9,
        "vm_available_gb_after": vm.available / 1e9,
        "stream_seed": args.stream_seed,
        "rng_state_before_model": repr(rng_before),
        "rng_untouched_by_construction": rng_before == rng_after,
    }

    print(f"[validate_ma_buffer] arm {args.arm}: requested buffer_size={buffer_size:,}, "
          f"n_envs={rep['n_envs']}, allocated rows={rep['buffer_size_rows']:,} "
          f"(expected {expected_rows:,}) -> "
          f"{'MATCH' if rep['rows_match'] else 'MISMATCH'}")
    print(f"[validate_ma_buffer] flat obs dim {rep['obs_dim']} ({rep['obs_dtype']})")
    for n, a in arrays.items():
        print(f"    {n:<18} {str(tuple(a['shape'])):<22} {a['dtype']:<8} "
              f"{a['nbytes']/1e9:8.4f} GB")
    print(f"[validate_ma_buffer] buffer total {total/1e9:.4f} GB; process RSS "
          f"{rss_before/1e9:.2f} -> {rss_after/1e9:.2f} GB "
          f"(delta {rep['rss_delta_gb']:.2f} GB)")
    print(f"[validate_ma_buffer] system: total {vm.total/1e9:.2f} GB, available "
          f"{vm_before.available/1e9:.2f} -> {vm.available/1e9:.2f} GB")
    print(f"[validate_ma_buffer] §2.4 scenario generator state unchanged by model "
          f"construction: {rep['rng_untouched_by_construction']} "
          f"(stream seed {args.stream_seed})")

    if args.arm == "bufctl":
        # §2.3: the pinned E2 configuration is 300,000 // 10 = 30,000 rows.
        rep["e2_rows"] = 30_000
        rep["reproduces_e2_rows"] = int(rb.buffer_size) == 30_000
        print(f"[validate_ma_buffer] §2.3 E2 reproduction: 30,000 rows -> "
              f"{'MATCH' if rep['reproduces_e2_rows'] else 'MISMATCH'}")

    if args.first_episode:
        rep["first_episode"] = first_episode(venv, raw, args.n_agents)

    stem = args.arm + ("" if args.stream_seed is None else f"_seed{args.stream_seed}")
    with open(os.path.join(OUT_DIR, f"{stem}.json"), "w") as f:
        json.dump(rep, f, indent=2)
    print(f"[validate_ma_buffer] wrote {os.path.relpath(f.name, REPO_ROOT)}")
    venv.close()


def first_episode(venv, raw, n_agents):
    """§2.4: roll episode 0 under a deterministic zero-action policy.

    Zero actions, not policy actions: the point is the *scenario stream*, and a fixed
    action sequence makes the rollout a pure function of the env's RNG. If the buffer
    change touched ``env.np_random`` -- it cannot, but the check is cheap and the failure
    mode is silent -- the scored metrics of this episode differ across arms.
    """
    import numpy as np
    from scripts.ma_metrics_callback import SCORED

    obs = venv.reset()
    act = np.zeros((n_agents,) + venv.action_space.shape, dtype=np.float32)
    steps, summaries = 0, None
    while steps < 400:
        obs, rew, done, infos = venv.step(act)
        steps += 1
        rows = [i for i in infos if "final_waypoint_reached" in i]
        if len(rows) == n_agents:
            summaries = rows
            break
    if summaries is None:
        return {"steps": steps, "note": "no episode summary within 400 steps"}
    out = {"steps": steps}
    for k in SCORED:
        v = np.array([float(r.get(f"final_{k}", np.nan)) for r in summaries])
        out[k + "_mean"] = float(np.nanmean(v))
        out[k + "_total"] = float(np.nansum(v))
    # The scenario itself, independent of any policy: where the aircraft started.
    out["goal_pct"] = 100.0 * float(
        np.mean([float(r["final_waypoint_reached"]) for r in summaries]))
    return out


def summarise(suffix=""):
    """Sum the per-arm reports. Constructs nothing; reads only the JSON on disk."""
    import psutil
    reps = {}
    for arm in ARMS:
        path = os.path.join(OUT_DIR, f"{arm}{suffix}.json")
        if os.path.exists(path):
            with open(path) as f:
                reps[arm] = json.load(f)
    if not reps:
        print("[validate_ma_buffer] no per-arm reports in "
              f"{os.path.relpath(OUT_DIR, REPO_ROOT)}; run --arm first")
        return
    vm = psutil.virtual_memory()
    print(f"{'arm':<9} {'requested':>11} {'rows':>9} {'expected':>9} {'obs GB':>8} "
          f"{'buffer GB':>10} {'RSS GB':>8}")
    total = 0.0
    for arm in sorted(ARMS, key=lambda a: ARMS[a]):
        r = reps.get(arm)
        if not r:
            print(f"{arm:<9} {'(not yet run)':>11}")
            continue
        og = r["arrays"]["observations"]["nbytes"] / 1e9
        total += r["buffer_gb"]
        print(f"{arm:<9} {r['requested_buffer_size']:>11,} {r['buffer_size_rows']:>9,} "
              f"{r['expected_rows']:>9,} {og:>8.3f} {r['buffer_gb']:>10.3f} "
              f"{r['process_rss_gb_after_buffer']:>8.2f}")
    print(f"\n§2.2 concurrent total across {len(reps)} arm(s): {total:.3f} GB of buffer, "
          f"plus ~{sum(r['process_rss_gb_before_buffer'] for r in reps.values()):.2f} GB "
          f"of interpreters/BlueSky/torch")
    print(f"     system total {vm.total/1e9:.2f} GB, available now "
          f"{vm.available/1e9:.2f} GB, used {vm.used/1e9:.2f} GB")
    fe = {a: r.get("first_episode") for a, r in reps.items() if r.get("first_episode")}
    if len(fe) > 1:
        seeds = {a: reps[a].get("stream_seed") for a in fe}
        rngok = {a: reps[a].get("rng_untouched_by_construction") for a in fe}
        print(f"\n§2.4 stream seed per arm: {seeds}")
        print(f"§2.4 generator untouched by model construction: {rngok}")
        print("\n§2.4 first episode under zero actions, across arms:")
        keys = sorted(set().union(*[set(v) for v in fe.values()]) - {"note"})
        print(f"{'key':<34} " + " ".join(f"{a:>14}" for a in fe))
        for k in keys:
            print(f"{k:<34} " + " ".join(f"{fe[a].get(k, float('nan')):>14.4f}"
                                         for a in fe))
        ident = all(all(abs(fe[a].get(k, 0) - list(fe.values())[0].get(k, 0)) < 1e-12
                        for k in keys) for a in fe)
        print(f"identical across arms: {ident}")


if __name__ == "__main__":
    main()
