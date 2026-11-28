"""
Tier -1 throughput instrumentation (GPU-acceleration evaluation, Phase A).

Answers the question no existing artifact answers: **what fraction of training
wall-clock is env stepping vs. policy forward vs. PPO update?** Without that
split there is no basis for deciding whether a GPU can help.

Modelled on ``scripts/test_geom.py::test_throughput`` (perf_counter around a
random-action rollout), extended to a per-component breakdown and persisted to
CSV instead of only printed.

Run (from repo root, on an IDLE machine):
    python -m scripts.bench_throughput --env base_shaped --steps 2000
    python -m scripts.bench_throughput --env all --steps 2000 --out bench/

BlueSky is a process-global singleton, so this measures one env per process.
Timings taken under CPU contention are meaningless for this decision -- check
that no training runs are live before trusting the numbers.
"""
import argparse
import csv
import os
import statistics
import sys
import time

# Ensure the local competition-branch packages win over any stale site-packages copy.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np

SA_ENVS = ["base", "base_shaped", "v1_shaped", "kin_shaped", "geom_shaped"]
MA_ENVS = ["ma_shaped", "ma_geom_shaped", "ma_central",
           "ma_arcmask_pohull", "ma_arcmask_pohull_geo6",
           # MA_MASK_RECIP_ORDER.md §3.3: throughput per arm, recorded, gating nothing.
           "ma_arcmask_pohull_geo6_wedge", "ma_arcmask_pohull_geo6_row",
           "ma_arcmask_pohull_geo6_wr"]


# --------------------------------------------------------------------- builders
def build_sa(tag, n_intruders=10, n_obstacles=5):
    kw = dict(n_intruders=n_intruders, n_obstacles=n_obstacles)
    if tag == "base":
        from bluesky_gym.envs.competition_env import CompetitionEnv
        return CompetitionEnv(**kw)
    if tag == "base_shaped":
        from bluesky_gym.envs.competition_env_shaped import CompetitionEnvShaped
        return CompetitionEnvShaped(**kw)
    if tag == "v1_shaped":
        from bluesky_gym.envs.competition_env_shaped import CompetitionEnvV1Shaped
        return CompetitionEnvV1Shaped(**kw)
    if tag == "kin_shaped":
        from bluesky_gym.envs.competition_env_kin import CompetitionEnvKinShaped
        return CompetitionEnvKinShaped(**kw)
    if tag == "geom_shaped":
        from bluesky_gym.envs.competition_env_geom import CompetitionEnvGeomShaped
        return CompetitionEnvGeomShaped(**kw)
    if tag == "shield_shaped":
        from bluesky_gym.envs.competition_env_shield import CompetitionEnvShield
        return CompetitionEnvShield(**kw)
    if tag == "arcmask_shaped":
        from bluesky_gym.envs.competition_env_arcmask import CompetitionEnvArcMask
        return CompetitionEnvArcMask(**kw)
    if tag in ("arcmask_traffic", "arcmask_pohull", "arcmask_gyield", "arcmask_pgy"):
        # WSA_SPEC §2c: the same class with the velocity-obstacle mask and (stage 2)
        # the traffic fan on. This is the tag §6's <=15% throughput budget applies to.
        # THREEARM_HULL_YIELD.md's three arms add two switches with a cost budget of
        # their own: per-obstacle hulls are 5 convex clips per probe call instead of
        # ~2-3 (GEOM_POHULL.md), and graded yield is <=10 extra vectorised mask calls
        # on the ~0.2 % of decisions that yield (Arm B.7).
        from bluesky_gym.envs.competition_env_arcmask import CompetitionEnvArcMask
        return CompetitionEnvArcMask(
            traffic_mask=True,
            per_obstacle_hulls=tag in ("arcmask_pohull", "arcmask_pgy"),
            graded_yield=tag in ("arcmask_gyield", "arcmask_pgy"), **kw)
    if tag == "arcmask_pohull_geo":
        # GEODESIC_SHAPING.md §4: the <=15 % budget for this tag is measured against
        # `arcmask_pohull`, whose switches it restates exactly (the membership tests
        # above are all False for this tag).
        from bluesky_gym.envs.competition_env_geodesic import CompetitionEnvArcMaskGeo
        return CompetitionEnvArcMaskGeo(
            traffic_mask=True, per_obstacle_hulls=True, graded_yield=False, **kw)
    if tag == "arcmask_pohull_geo3":
        from bluesky_gym.envs.competition_env_geodesic3 import CompetitionEnvArcMaskGeo3
        return CompetitionEnvArcMaskGeo3(
            traffic_mask=True, per_obstacle_hulls=True, graded_yield=False, **kw)
    if tag == "arcmask_pohull_geo4":
        from bluesky_gym.envs.competition_env_geodesic4 import CompetitionEnvArcMaskGeo4
        return CompetitionEnvArcMaskGeo4(
            traffic_mask=True, per_obstacle_hulls=True, graded_yield=False, **kw)
    if tag == "arcmask_pohull_geo5":
        from bluesky_gym.envs.competition_env_geodesic5 import CompetitionEnvArcMaskGeo5
        return CompetitionEnvArcMaskGeo5(
            traffic_mask=True, per_obstacle_hulls=True, graded_yield=False, **kw)
    if tag == "arcmask_pohull_geo6":
        from bluesky_gym.envs.competition_env_geodesic6 import CompetitionEnvArcMaskGeo6
        return CompetitionEnvArcMaskGeo6(
            traffic_mask=True, per_obstacle_hulls=True, graded_yield=False, **kw)
    raise ValueError(f"unknown SA env {tag!r}")


def build_ma(tag, n_agents=10, n_obstacles=5):
    kw = dict(n_agents=n_agents, n_obstacles=n_obstacles)
    if tag == "ma_shaped":
        from bluesky_zoo.competition.competition_shaped import CompetitionZooEnvShaped
        return CompetitionZooEnvShaped(**kw)
    if tag == "ma_geom_shaped":
        from bluesky_zoo.competition.competition_geom import CompetitionZooEnvGeomShaped
        return CompetitionZooEnvGeomShaped(**kw)
    if tag == "ma_central":
        from bluesky_zoo.competition.competition_central import CompetitionZooEnvCentral
        return CompetitionZooEnvCentral(**kw)
    if tag.startswith("ma_arcmask_pohull"):
        # MA_PORT_ORDER.md §6.1. The reference these are read against is `ma_shaped`,
        # the tag the MA-SAC anchor trained on. Per ruling 3 the number is recorded for
        # the write-up and for wall-clock planning and gates nothing: the mask does one
        # 91-probe static evaluation, one velocity-obstacle pass and one 16-ray fan per
        # *agent* per env step where the single-agent env does one of each, and the geo
        # tag additionally builds one graded field per goal at every reset.
        from bluesky_zoo.competition.build import build_zoo_env
        return build_zoo_env(tag, **kw)
    raise ValueError(f"unknown MA env {tag!r}")


# ------------------------------------------------------------------ instrument
class Accum:
    """Wall-time accumulator for a monkeypatched method."""

    def __init__(self):
        self.t = 0.0
        self.n = 0

    def wrap(self, fn):
        def inner(*a, **kw):
            t0 = time.perf_counter()
            try:
                return fn(*a, **kw)
            finally:
                self.t += time.perf_counter() - t0
                self.n += 1
        return inner


def instrument(env):
    """Patch the four cost centres on a competition env instance + bs.sim.step.

    Returns {name: Accum}. Patches are instance-level, so they die with the env.
    """
    import bluesky as bs

    acc = {k: Accum() for k in
           ("bs_sim_step", "_update_metrics", "_get_obs", "_get_reward", "_get_action")}

    # bs.sim.step is looked up on the instance at call time -> instance attr wins.
    bs.sim.step = acc["bs_sim_step"].wrap(bs.sim.step)

    for name in ("_update_metrics", "_get_obs", "_get_reward", "_get_action"):
        if hasattr(env, name):
            setattr(env, name, acc[name].wrap(getattr(env, name)))
    return acc


def _restore_bs():
    """Undo the bs.sim.step patch so repeated benches in one process don't nest."""
    import bluesky as bs
    if "step" in vars(bs.sim):
        del bs.sim.step


# ----------------------------------------------------------------- env benches
def bench_bs_sim_step(n=2000):
    """Raw bs.sim.step() rate with no env wrapper, no metrics, no obs."""
    import bluesky as bs
    env = build_sa("base")           # sets up traffic + DT 1;FF
    env.reset(seed=1)
    t0 = time.perf_counter()
    for _ in range(n):
        bs.sim.step()
    dt = time.perf_counter() - t0
    env.close()
    return n / dt


def bench_sa(tag, steps=2000, seed=1):
    env = build_sa(tag)
    env.reset(seed=seed)
    # Gymnasium's reset(seed=) seeds env.np_random only, leaving action_space.sample()
    # on a fresh unseeded generator -- so two arms of a throughput comparison saw
    # different action sequences and the gap between them carried avoidable variance.
    # Seeding it makes the comparison paired on the input; trajectories can still
    # diverge, because the arms have different dynamics, which is the point.
    env.action_space.seed(seed)
    acc = instrument(env)

    t0 = time.perf_counter()
    n, episodes = 0, 0
    for _ in range(steps):
        _, _, term, trunc, _ = env.step(env.action_space.sample())
        n += 1
        if term or trunc:
            env.reset()
            episodes += 1
    wall = time.perf_counter() - t0
    af = env.action_frequency
    env.close()
    _restore_bs()

    return dict(
        env=tag, kind="sa", steps=n, episodes=episodes, wall_s=wall,
        env_steps_per_s=n / wall,
        sim_steps_per_s=acc["bs_sim_step"].n / wall,
        sim_seconds_per_s=acc["bs_sim_step"].n * 1.0 / wall,
        action_frequency=af,
        **{f"t_{k}": v.t for k, v in acc.items()},
        **{f"pct_{k}": 100.0 * v.t / wall for k, v in acc.items()},
        pct_accounted=100.0 * sum(v.t for v in acc.values()) / wall,
    )


def bench_ma(tag, steps=500, n_agents=10, seed=1):
    env = build_ma(tag, n_agents=n_agents)
    env.reset(seed=seed)
    acc = instrument(env)

    t0 = time.perf_counter()
    n, episodes, agent_steps = 0, 0, 0
    for _ in range(steps):
        if not env.agents:
            env.reset()
            episodes += 1
            continue
        actions = {a: env.action_space(a).sample() for a in env.agents}
        agent_steps += len(actions)
        _, _, term, trunc, _ = env.step(actions)
        n += 1
        if not env.agents or all(term.values()) or all(trunc.values()):
            env.reset()
            episodes += 1
    wall = time.perf_counter() - t0
    af = env.action_frequency
    env.close()
    _restore_bs()

    return dict(
        env=tag, kind="ma", steps=n, episodes=episodes, wall_s=wall,
        env_steps_per_s=n / wall,
        agent_steps_per_s=agent_steps / wall,     # the inflated number SB3 logs
        sim_steps_per_s=acc["bs_sim_step"].n / wall,
        sim_seconds_per_s=acc["bs_sim_step"].n * 1.0 / wall,
        action_frequency=af,
        **{f"t_{k}": v.t for k, v in acc.items()},
        **{f"pct_{k}": 100.0 * v.t / wall for k, v in acc.items()},
        pct_accounted=100.0 * sum(v.t for v in acc.values()) / wall,
    )


# -------------------------------------------------------------- policy benches
def _batched_obs(space, batch):
    """Stack `batch` samples of a Dict/Box obs space into a batched numpy struct."""
    import gymnasium as gym
    samples = [space.sample() for _ in range(batch)]
    if isinstance(space, gym.spaces.Dict):
        return {k: np.stack([s[k] for s in samples]).astype(np.float32) for k in space.spaces}
    return np.stack(samples).astype(np.float32)


def bench_predict(tag, devices=("cpu", "mps"), batches=(1, 8, 16, 64, 256, 2048),
                  reps=50, net_arch=(128, 128)):
    """Time policy forward passes at several batch sizes on each device.

    Uses an untrained policy -- forward cost is weight-independent.
    """
    import torch
    from stable_baselines3 import PPO

    env = build_sa(tag)
    env.reset(seed=1)
    rows = []
    for dev in devices:
        if dev == "mps" and not torch.backends.mps.is_available():
            continue
        if dev == "cuda" and not torch.cuda.is_available():
            continue
        model = PPO("MultiInputPolicy", env, device=dev,
                    policy_kwargs=dict(net_arch=list(net_arch)), verbose=0)
        policy = model.policy
        policy.set_training_mode(False)
        for b in batches:
            obs = _batched_obs(env.observation_space, b)
            with torch.no_grad():                       # warmup + lazy MPS init
                for _ in range(5):
                    policy.predict(obs, deterministic=True)
            _sync(dev)
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter()
                with torch.no_grad():
                    policy.predict(obs, deterministic=True)
                _sync(dev)
                ts.append(time.perf_counter() - t0)
            rows.append(dict(env=tag, device=dev, batch=b,
                             ms_median=1e3 * statistics.median(ts),
                             ms_mean=1e3 * statistics.mean(ts),
                             samples_per_s=b / statistics.median(ts)))
        del model
    env.close()
    _restore_bs()
    return rows


def _sync(dev):
    import torch
    if dev == "mps":
        torch.mps.synchronize()
    elif dev == "cuda":
        torch.cuda.synchronize()


def bench_update(tag, devices=("cpu", "mps"), n_steps=2048, batch_size=256,
                 n_epochs=10, reps=3, net_arch=(128, 128)):
    """Time PPO.train() (n_epochs over a full rollout buffer), excluding rollout.

    learn() is called once to populate the buffer, then train() is timed directly.
    """
    import torch
    from stable_baselines3 import PPO

    rows = []
    for dev in devices:
        if dev == "mps" and not torch.backends.mps.is_available():
            continue
        if dev == "cuda" and not torch.cuda.is_available():
            continue
        env = build_sa(tag)
        env.reset(seed=1)
        model = PPO("MultiInputPolicy", env, device=dev, n_steps=n_steps,
                    batch_size=batch_size, n_epochs=n_epochs,
                    policy_kwargs=dict(net_arch=list(net_arch)), verbose=0)
        t0 = time.perf_counter()
        try:
            model.learn(total_timesteps=n_steps, progress_bar=False)  # fills the buffer
        except TypeError as e:
            # Known blocker: the competition obs spaces are float64 Box, and SB3's
            # obs_as_tensor hands float64 straight to the device. MPS has no float64.
            print(f"  {dev}: TRAINING UNSUPPORTED -- {e}")
            rows.append(dict(env=tag, device=dev, n_steps=n_steps,
                             batch_size=batch_size, n_epochs=n_epochs,
                             update_s_median=float("nan"), learn_2048_s=float("nan"),
                             update_pct_of_learn=float("nan"), error=str(e)[:200]))
            del model
            env.close()
            _restore_bs()
            continue
        learn_s = time.perf_counter() - t0

        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            model.train()
            _sync(dev)
            ts.append(time.perf_counter() - t0)
        rows.append(dict(env=tag, device=dev, n_steps=n_steps, batch_size=batch_size,
                         n_epochs=n_epochs,
                         update_s_median=statistics.median(ts),
                         learn_2048_s=learn_s,
                         update_pct_of_learn=100.0 * statistics.median(ts) / learn_s))
        del model
        env.close()
        _restore_bs()
    return rows


# ------------------------------------------------------------------------ main
def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    for r in rows:                       # union, stable order
        for k in r:
            if k not in keys:
                keys.append(k)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"[bench] wrote {path}")


def fmt_env_table(rows):
    hdr = f"{'env':<16}{'st/s':>9}{'simS/s':>9}{'bsStep':>8}{'metrics':>9}{'obs':>8}{'rew':>7}{'act':>7}{'acct':>7}"
    out = [hdr, "-" * len(hdr)]
    for r in rows:
        out.append(
            f"{r['env']:<16}{r['env_steps_per_s']:>9.1f}{r['sim_seconds_per_s']:>9.0f}"
            f"{r['pct_bs_sim_step']:>7.1f}%{r['pct__update_metrics']:>8.1f}%"
            f"{r['pct__get_obs']:>7.1f}%{r['pct__get_reward']:>6.1f}%"
            f"{r['pct__get_action']:>6.1f}%{r['pct_accounted']:>6.1f}%")
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", default="base_shaped",
                   help="SA/MA env tag, comma-separated, or 'all' / 'sa' / 'ma'")
    p.add_argument("--steps", type=int, default=2000, help="SA env steps per bench")
    p.add_argument("--ma-steps", type=int, default=500)
    p.add_argument("--n-agents", type=int, default=10)
    p.add_argument("--devices", default="cpu,mps", help="comma-separated torch devices")
    p.add_argument("--out", default=os.path.join(REPO_ROOT, "bench"))
    p.add_argument("--skip-torch", action="store_true",
                   help="env timings only (no policy/update benches)")
    p.add_argument("--skip-env", action="store_true")
    args = p.parse_args()

    if args.env == "all":
        tags = SA_ENVS + MA_ENVS
    elif args.env == "sa":
        tags = list(SA_ENVS)
    elif args.env == "ma":
        tags = list(MA_ENVS)
    else:
        tags = [t.strip() for t in args.env.split(",") if t.strip()]

    devices = tuple(d.strip() for d in args.devices.split(",") if d.strip())
    os.makedirs(args.out, exist_ok=True)

    _warn_if_busy()

    if not args.skip_env:
        print("\n== raw bs.sim.step() rate (no env wrapper) ==")
        raw = bench_bs_sim_step(n=2000)
        print(f"  {raw:,.0f} sim steps/s  ->  {raw:,.0f} simulated seconds/s")
        write_csv(os.path.join(args.out, "raw_sim_step.csv"),
                  [dict(bs_sim_steps_per_s=raw)])

        env_rows = []
        for t in tags:
            print(f"\n== env breakdown: {t} ==")
            r = bench_ma(t, steps=args.ma_steps, n_agents=args.n_agents) if t in MA_ENVS \
                else bench_sa(t, steps=args.steps)
            env_rows.append(r)
            print(f"  {r['env_steps_per_s']:.1f} env-steps/s, "
                  f"{r['sim_seconds_per_s']:.0f} sim-s/s, "
                  f"{r['pct_accounted']:.1f}% accounted")
        print("\n" + fmt_env_table(env_rows))
        write_csv(os.path.join(args.out, "env_breakdown.csv"), env_rows)

    if not args.skip_torch:
        sa_tag = next((t for t in tags if t in SA_ENVS), "base_shaped")
        print(f"\n== policy forward: {sa_tag} ==")
        prows = bench_predict(sa_tag, devices=devices)
        for r in prows:
            print(f"  {r['device']:<5} batch {r['batch']:>5}: "
                  f"{r['ms_median']:>8.3f} ms  ({r['samples_per_s']:>10,.0f} samples/s)")
        write_csv(os.path.join(args.out, "predict.csv"), prows)

        print(f"\n== PPO update (n_epochs=10 over 2048): {sa_tag} ==")
        urows = bench_update(sa_tag, devices=devices)
        for r in urows:
            print(f"  {r['device']:<5}: update {r['update_s_median']:.3f} s, "
                  f"rollout+update(2048) {r['learn_2048_s']:.1f} s "
                  f"-> update is {r['update_pct_of_learn']:.1f}% of a PPO iteration")
        write_csv(os.path.join(args.out, "update.csv"), urows)

        _verdict(env_rows if not args.skip_env else None, urows)


def _verdict(env_rows, update_rows):
    """Gate A: state the env-vs-torch split as a single number."""
    if not env_rows or not update_rows:
        return
    cpu = next((r for r in update_rows if r["device"] == "cpu"), update_rows[0])
    print("\n== Gate A ==")
    print(f"  PPO update is {cpu['update_pct_of_learn']:.1f}% of a full "
          f"rollout+update iteration on {cpu['device']}.")
    print("  Everything else is env-side Python. If this is <15%, a GPU cannot")
    print("  deliver more than that fraction as speedup, no matter how well used.")


def _warn_if_busy():
    """Contended benchmarks are worthless -- refuse to be quiet about it."""
    try:
        load1 = os.getloadavg()[0]
    except (AttributeError, OSError):
        return
    ncpu = os.cpu_count() or 1
    if load1 > 0.5 * ncpu:
        print(f"\n  !! load average {load1:.1f} on {ncpu} cores -- machine is BUSY.")
        print("     These timings will understate throughput. Re-run when idle.\n")


if __name__ == "__main__":
    main()
