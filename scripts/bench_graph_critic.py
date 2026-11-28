"""
``MA_GRAPH_CRITIC_ORDER.md`` §1.4 / §2.9: the throughput gate.

The graph critic moves the SAC update from ~1 % of an iteration (``CLAUDE.md``'s MLP
finding) to a material share, because the MADDPG-form actor loss needs N critic passes
per batch. §1.4 makes the device a **measured** wall-clock choice, not a preference, and
§2.9 makes "the run projects to complete inside 24 h" a launch gate with halt-and-record
as the failure branch -- explicitly *not* "reduce ``gradient_steps`` or ``batch_size``".

This runs the real ``train()`` inner loop shapes on synthetic tensors: one full gradient
step is a target pass, a critic-loss pass, the tiled actor pass, and both backward passes.
Synthetic rather than on a live buffer because the timing depends only on shapes -- and
running it before the env plumbing exists is the point, since the gate can kill the arm.

The projection adds E2's measured env+rollout cost (5,443 s for the same 227,125 real env
steps, ``logs/ma_sac_arcmask_pohull_geo6_seed0/progress.csv``), which is the part this
arm inherits unchanged.

Run:  python -m scripts.bench_graph_critic --steps 30
      python -m scripts.bench_graph_critic --steps 30 --devices cpu,mps --threads 1,8
"""
import argparse
import os
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch as th

from scripts.graph_critic_sac import GraphCriticPair, edge_features, joint_state
from bluesky_zoo.competition.competition_geo_central import GLOBAL_PER_AGENT

#: E2's whole-run wall clock for the same real-env-step budget (its progress.csv tail).
E2_WALL_S = 5443.0
#: T_budget_MA in real env steps; one gradient step per real env step at UTD 0.1
#: (train_freq=(10, 'step') x gradient_steps=10).
T_BUDGET_ENV_STEPS = 227_125


def synth(B, N, local_dim, act_dim, device, seed=0):
    """A joint batch with the same shapes and roughly the same scale as the real one."""
    g = th.Generator(device="cpu").manual_seed(seed)
    gdim = N * GLOBAL_PER_AGENT
    G = th.zeros(B, N, N, GLOBAL_PER_AGENT)
    blocks = th.randn(B, N, GLOBAL_PER_AGENT, generator=g) * 0.4
    blocks[..., 0] = 1.0
    # 15 % of agents dead, as a mid-episode joint state would be.
    dead = th.rand(B, N, generator=g) < 0.15
    blocks[dead] = 0.0
    for j in range(N):
        G[:, :, j, :] = blocks[:, j, :].unsqueeze(1)
    for j in range(N):
        G[:, j, :, :][dead[:, j]] = 0.0
    obs = th.cat([G.reshape(B, N, gdim),
                  th.randn(B, N, local_dim, generator=g)], dim=-1)
    acts = th.rand(B, N, act_dim, generator=g) * 2 - 1
    rew = th.randn(B, N, generator=g)
    done = th.zeros(B, N)
    return (obs.to(device), acts.to(device), rew.to(device), done.to(device))


def one_gradient_step(critic, target, actor_mlp, obs, acts, rew, done, gdim, N):
    """Exactly the tensor work of ``GraphCriticSAC.train``'s inner loop, once."""
    local, G, alive = joint_state(obs, gdim)
    e, gate, live = edge_features(G, alive)
    n_live = alive.sum().clamp_min(1.0)

    a_pi = th.tanh(actor_mlp(local.reshape(-1, local.shape[-1]))).reshape(*acts.shape)
    logp = a_pi.pow(2).sum(-1)

    with th.no_grad():
        nq = th.stack(target(local.unsqueeze(0), G.unsqueeze(0), a_pi.detach().unsqueeze(0),
                             e, gate, live), dim=0).min(dim=0).values.squeeze(0)
        target_q = rew + (1.0 - done) * 0.99 * nq

    cur = critic(local.unsqueeze(0), G.unsqueeze(0), acts.unsqueeze(0), e, gate, live)
    closs = sum(0.5 * (((q.squeeze(0) - target_q) ** 2) * alive).sum() / n_live
                for q in cur)
    closs.backward()

    q_diag = th.stack(critic.q_maddpg(local, G, acts.detach(), a_pi, e, gate, live),
                      dim=0).min(dim=0).values
    aloss = ((0.1 * logp - q_diag.transpose(0, 1)) * alive).sum() / n_live
    for prm in critic.parameters():
        prm.requires_grad_(False)
    aloss.backward()
    for prm in critic.parameters():
        prm.requires_grad_(True)
    return float(closs.item()), float(aloss.item())


def bench(device, threads, B, N, local_dim, act_dim, steps, warmup=3):
    th.set_num_threads(threads)
    gdim = N * GLOBAL_PER_AGENT
    critic = GraphCriticPair(local_dim, act_dim).to(device)
    target = GraphCriticPair(local_dim, act_dim).to(device)
    target.load_state_dict(critic.state_dict())
    actor_mlp = th.nn.Sequential(th.nn.Linear(local_dim, 256), th.nn.ReLU(),
                                 th.nn.Linear(256, 256), th.nn.ReLU(),
                                 th.nn.Linear(256, act_dim)).to(device)
    obs, acts, rew, done = synth(B, N, local_dim, act_dim, device)

    def sync():
        if device == "mps":
            th.mps.synchronize()
        elif device == "cuda":
            th.cuda.synchronize()

    for _ in range(warmup):
        critic.zero_grad(); actor_mlp.zero_grad()
        one_gradient_step(critic, target, actor_mlp, obs, acts, rew, done, gdim, N)
    sync()
    t0 = time.perf_counter()
    for _ in range(steps):
        critic.zero_grad(); actor_mlp.zero_grad()
        one_gradient_step(critic, target, actor_mlp, obs, acts, rew, done, gdim, N)
    sync()
    return (time.perf_counter() - t0) / steps


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--devices", default="cpu,mps")
    p.add_argument("--threads", default="1,8",
                   help="torch CPU thread counts to try; ignored on mps/cuda")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--n-agents", type=int, default=10)
    p.add_argument("--local-dim", type=int, default=168,
                   help="flat local observation width, MEASURED from the env "
                        "(ma_arcmask_pohull_geo6 = 168; the order's 175 is a slip)")
    p.add_argument("--act-dim", type=int, default=2)
    args = p.parse_args()

    n_par = sum(p.numel() for p in
                GraphCriticPair(args.local_dim, args.act_dim).parameters())
    print(f"[bench_graph_critic] B={args.batch_size} N={args.n_agents} "
          f"local_dim={args.local_dim} -> node input "
          f"{args.local_dim + args.act_dim + GLOBAL_PER_AGENT}; "
          f"twin-critic parameters {n_par:,}")
    print(f"[bench_graph_critic] budget: {T_BUDGET_ENV_STEPS:,} real env steps = "
          f"{T_BUDGET_ENV_STEPS:,} gradient steps at UTD 0.1; E2's env+MLP wall clock "
          f"for the same budget was {E2_WALL_S:,.0f} s")
    print(f"\n  {'device':<8}{'threads':>8}{'s / grad step':>16}"
          f"{'projected update h':>22}{'projected total h':>21}{'gate':>8}")
    rows = []
    for dev in [d.strip() for d in args.devices.split(",") if d.strip()]:
        if dev == "mps" and not th.backends.mps.is_available():
            print(f"  {dev:<8}{'-':>8}{'unavailable':>16}")
            continue
        tl = [int(t) for t in args.threads.split(",")] if dev == "cpu" else [0]
        for t in tl:
            per = bench(dev, max(1, t), args.batch_size, args.n_agents,
                        args.local_dim, args.act_dim, args.steps)
            upd_h = per * T_BUDGET_ENV_STEPS / 3600.0
            tot_h = upd_h + E2_WALL_S / 3600.0
            ok = "PASS" if tot_h <= 24.0 else "FAIL"
            print(f"  {dev:<8}{(t or '-'):>8}{per:>16.4f}{upd_h:>22.2f}"
                  f"{tot_h:>21.2f}{ok:>8}")
            rows.append((dev, t, per, tot_h))
    if rows:
        best = min(rows, key=lambda r: r[2])
        print(f"\n  fastest: device={best[0]} threads={best[1] or '-'} "
              f"({best[2]*1000:.1f} ms/gradient step, {best[3]:.2f} h projected total)")
        print("  Gate is 24 h (§1.4). A failure on every device is halt-and-record; "
              "gradient_steps and batch_size are pinned and must not be reduced.")


if __name__ == "__main__":
    main()
