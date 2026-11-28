"""
Does the GPU verdict change with a larger policy+critic?

Phase A established that the PPO update is ~2% of a training iteration for the
shipped 128x128 MLP, so a GPU cannot help. That is a statement about *this*
network. This script finds where the answer flips, by sweeping network size and
batch size on each device and reporting three things:

  1. The CPU/MPS crossover -- how big must the net be before the accelerator wins?
  2. Fwd+bwd (the PPO update path), measured on raw torch with float32 synthetic
     data. This deliberately bypasses SB3: the competition obs spaces are float64
     Box and SB3 hands float64 straight to the device, which MPS rejects outright,
     so the update path cannot otherwise be measured on MPS at all.
  3. The projected effect on training wall-clock via Amdahl's law against the
     measured env-step cost -- because a device win only matters if the work it
     accelerates is a meaningful share of the iteration.

Also benchmarks an attention encoder matching the CLAUDE.md "Message passing"
design (~28 tokens), which is the realistic larger architecture on the roadmap.

Run:  python -m scripts.bench_netsize --env-steps-per-s 143
"""
import argparse
import csv
import os
import statistics
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch
import torch.nn as nn

OBS_DIM = 131          # CompetitionEnv base observation
ACT_DIM = 2
WIDTHS = [64, 128, 256, 512, 1024, 2048, 4096]
ROLLOUT_BATCHES = [1, 4, 8, 16]      # rollout inference: batch == n_envs
UPDATE_BATCH = 256                   # PPO minibatch


def mlp(width, depth=2, obs=OBS_DIM):
    layers, d = [], obs
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.Tanh()]
        d = width
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Shape-matched stand-in for SB3's ActorCriticPolicy at a given width."""

    def __init__(self, width, depth=2, obs=OBS_DIM):
        super().__init__()
        self.pi = mlp(width, depth, obs)
        self.vf = mlp(width, depth, obs)
        self.act = nn.Linear(width, ACT_DIM)
        self.val = nn.Linear(width, 1)

    def forward(self, x):
        return self.act(self.pi(x)), self.val(self.vf(x))


class AttnEncoder(nn.Module):
    """CLAUDE.md 'Message passing': per-type projection + self-attention over ~28
    tokens (1 ego + 10 aircraft + 5 obstacles + 12 sector/ray), then ego readout."""

    def __init__(self, d_model=128, n_tokens=28, n_heads=4, n_layers=2, feat=14):
        super().__init__()
        self.n_tokens = n_tokens
        self.feat = feat
        self.proj = nn.Linear(feat, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward=4 * d_model,
            batch_first=True, dropout=0.0)
        self.enc = nn.TransformerEncoder(layer, n_layers)
        self.act = nn.Linear(d_model, ACT_DIM)
        self.val = nn.Linear(d_model, 1)

    def forward(self, x):                       # x: (B, n_tokens, feat)
        h = self.enc(self.proj(x))
        ego = h[:, 0]
        return self.act(ego), self.val(ego)


def _sync(dev):
    if dev == "mps":
        torch.mps.synchronize()
    elif dev == "cuda":
        torch.cuda.synchronize()


def time_forward(model, x, dev, reps=60):
    model.eval()
    with torch.no_grad():
        for _ in range(8):
            model(x)
        _sync(dev)
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            model(x)
            _sync(dev)
            ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def time_fwd_bwd(model, x, dev, reps=30):
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)

    def one():
        opt.zero_grad(set_to_none=True)
        a, v = model(x)
        (a.square().mean() + v.square().mean()).backward()
        opt.step()

    for _ in range(5):
        one()
    _sync(dev)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        one()
        _sync(dev)
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def devices_available(requested):
    out = []
    for d in requested:
        if d == "mps" and not torch.backends.mps.is_available():
            continue
        if d == "cuda" and not torch.cuda.is_available():
            continue
        out.append(d)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--devices", default="cpu,mps")
    p.add_argument("--env-steps-per-s", type=float, default=143.0,
                   help="measured env throughput, for the Amdahl projection")
    p.add_argument("--n-epochs", type=int, default=10)
    p.add_argument("--rollout", type=int, default=2048,
                   help="transitions per PPO rollout")
    p.add_argument("--out", default=os.path.join(REPO_ROOT, "bench"))
    args = p.parse_args()

    devs = devices_available([d.strip() for d in args.devices.split(",") if d.strip()])
    torch.set_num_threads(1)
    rows = []

    # ---------------------------------------------------------------- forward
    print("\n== rollout inference: forward pass, batch = n_envs ==")
    print(f"{'width':>7}{'batch':>7}" + "".join(f"{d+' ms':>12}" for d in devs) + f"{'winner':>10}")
    print("-" * (14 + 12 * len(devs) + 10))
    for w in WIDTHS:
        for b in ROLLOUT_BATCHES:
            res = {}
            for d in devs:
                m = ActorCritic(w).to(d)
                x = torch.randn(b, OBS_DIM, device=d)
                res[d] = time_forward(m, x, d)
                del m
            win = min(res, key=res.get)
            rows.append(dict(kind="forward", arch=f"mlp{w}x2", width=w, batch=b,
                             **{f"ms_{d}": 1e3 * res[d] for d in devs}, winner=win))
            print(f"{w:>7}{b:>7}" + "".join(f"{1e3*res[d]:>12.3f}" for d in devs)
                  + f"{win:>10}")

    # ---------------------------------------------------------------- fwd+bwd
    print(f"\n== PPO update path: fwd+bwd+step, batch={UPDATE_BATCH} ==")
    print(f"{'width':>7}{'params':>12}" + "".join(f"{d+' ms':>12}" for d in devs)
          + f"{'winner':>10}{'speedup':>9}")
    print("-" * (19 + 12 * len(devs) + 19))
    upd = {}
    for w in WIDTHS:
        res = {}
        n_par = None
        for d in devs:
            m = ActorCritic(w).to(d)
            n_par = sum(q.numel() for q in m.parameters())
            x = torch.randn(UPDATE_BATCH, OBS_DIM, device=d)
            res[d] = time_fwd_bwd(m, x, d)
            del m
        win = min(res, key=res.get)
        sp = max(res.values()) / min(res.values())
        upd[w] = res
        rows.append(dict(kind="fwd_bwd", arch=f"mlp{w}x2", width=w, batch=UPDATE_BATCH,
                         params=n_par, **{f"ms_{d}": 1e3 * res[d] for d in devs},
                         winner=win))
        print(f"{w:>7}{n_par:>12,}" + "".join(f"{1e3*res[d]:>12.3f}" for d in devs)
              + f"{win:>10}{sp:>8.2f}x")

    # -------------------------------------------------------------- attention
    print("\n== attention encoder (CLAUDE.md 'Message passing', 28 tokens) ==")
    print(f"{'d_model':>8}{'batch':>7}{'mode':>10}"
          + "".join(f"{d+' ms':>12}" for d in devs) + f"{'winner':>10}")
    print("-" * (25 + 12 * len(devs) + 10))
    for d_model in (128, 256):
        for b, mode in ((1, "fwd"), (8, "fwd"), (UPDATE_BATCH, "fwd+bwd")):
            res = {}
            for d in devs:
                m = AttnEncoder(d_model=d_model).to(d)
                x = torch.randn(b, 28, 14, device=d)
                res[d] = (time_fwd_bwd(m, x, d) if mode == "fwd+bwd"
                          else time_forward(m, x, d))
                del m
            win = min(res, key=res.get)
            rows.append(dict(kind=f"attn_{mode}", arch=f"attn{d_model}", width=d_model,
                             batch=b, **{f"ms_{d}": 1e3 * res[d] for d in devs},
                             winner=win))
            print(f"{d_model:>8}{b:>7}{mode:>10}"
                  + "".join(f"{1e3*res[d]:>12.3f}" for d in devs) + f"{win:>10}")

    _amdahl(upd, devs, args)

    if rows:
        os.makedirs(args.out, exist_ok=True)
        path = os.path.join(args.out, "netsize.csv")
        keys = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(path, "w", newline="") as f:
            w_ = csv.DictWriter(f, fieldnames=keys)
            w_.writeheader()
            w_.writerows(rows)
        print(f"\n[bench] wrote {path}")


def _amdahl(upd, devs, args):
    """A device win only matters if it moves total wall-clock."""
    if not upd or "cpu" not in devs:
        return
    env_s = args.rollout / args.env_steps_per_s          # rollout env cost
    n_minibatches = args.rollout / UPDATE_BATCH
    print(f"\n== projected training iteration ({args.rollout} transitions, "
          f"env at {args.env_steps_per_s:.0f} st/s) ==")
    print(f"  env time per rollout: {env_s:.1f} s")
    print(f"{'width':>7}{'update s':>11}{'update %':>10}{'best dev':>10}"
          f"{'max speedup':>13}")
    print("-" * 51)
    for w, res in upd.items():
        cpu_u = res["cpu"] * args.n_epochs * n_minibatches
        best = min(res.values()) * args.n_epochs * n_minibatches
        bestd = min(res, key=res.get)
        pct = 100.0 * cpu_u / (env_s + cpu_u)
        speedup = (env_s + cpu_u) / (env_s + best)
        print(f"{w:>7}{cpu_u:>11.2f}{pct:>9.1f}%{bestd:>10}{speedup:>12.3f}x")
    print("\n  'max speedup' is the whole-iteration gain from moving the update to the")
    print("  best device, holding the env cost fixed. Rollout inference is excluded")
    print("  (it runs at batch=n_envs, where the table above shows CPU winning).")


if __name__ == "__main__":
    main()
