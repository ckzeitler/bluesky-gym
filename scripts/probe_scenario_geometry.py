"""Dump the scenario geometry at reset of each --indices episode, replaying the eval stream.

§6 of UNSHIELDED_REEL_ORDER.md asks whether episode k is the same scenario across two arms.
The order's frame-0 pixel test cannot answer that here: the candidate env draws amber hull
overlays that base_shaped does not (§2), so frame 0 differs for rendering reasons alone.
This compares the geometry itself instead: sector, obstacle polygons, agent start/goal/
heading/speed, and a hash of the intruder routes (hashed, never inspected -- the routes are
the information boundary in CLAUDE.md). Run **one arm per process**: BlueSky is a per-process
singleton and two envs in one interpreter leak state into each other.

Run (from repo root, once per arm, then diff the JSON):
    python -m scripts.probe_scenario_geometry --env base_shaped --algo ppo \
        --model models/ppo_base_shaped_seed1 --eval-seed 2024 --indices 1,127,146 \
        --out-prefix /tmp/geom_noshield
"""
import argparse, hashlib, json, os, sys
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from stable_baselines3 import SAC, PPO
from scripts.eval_competition_model import build_env
from scripts.policy_loader import restrict_obs_to_policy

p = argparse.ArgumentParser()
p.add_argument("--env", required=True)
p.add_argument("--algo", default="sac", choices=["sac", "ppo"])
p.add_argument("--model", required=True)
p.add_argument("--eval-seed", type=int, default=2024)
p.add_argument("--indices", required=True, help="comma-separated episode indices")
p.add_argument("--out-prefix", required=True)
a = p.parse_args()

model = (SAC if a.algo == "sac" else PPO).load(a.model, device="cpu")
env = build_env(a.env)

def rnd(x, n=6):
    if isinstance(x, (list, tuple)):
        return [rnd(v, n) for v in x]
    return round(float(x), n)

want = sorted({int(x) for x in a.indices.split(",")})
for ep in range(max(want) + 1):
    obs, info = env.reset(seed=a.eval_seed if ep == 0 else None)
    if ep in want:
        s = env.scenario
        dump = {
            "env": a.env, "episode_index": ep,
            "center": rnd(list(s.center)),
            "sector": rnd([list(v) for v in s.sector]),
            "obstacles": [{"kind": o.kind, "vertices": rnd([list(v) for v in o.vertices])}
                          for o in s.obstacles],
            "agents": [{"ac_id": g.ac_id, "start": rnd(list(g.start)), "goal": rnd(list(g.goal)),
                        "heading": rnd(g.heading), "speed": rnd(g.speed)} for g in s.agents],
            # routes are the information boundary (CLAUDE.md); hashed, never inspected
            "n_intruder_routes": len(s.intruder_routes),
            "intruder_route_hash": hashlib.sha256(
                json.dumps([[r.ac_id, rnd([list(w) for w in r.waypoints]), rnd(r.speed)]
                            for r in s.intruder_routes], sort_keys=True).encode()).hexdigest(),
        }
        out = f"{a.out_prefix}_ep{ep}.json"
        json.dump(dump, open(out, "w"), indent=1, sort_keys=True)
        print("wrote", out)
        if ep == max(want):
            break
    term = trunc = False
    steps = 0
    while not (term or trunc) and steps < 400:
        act, _ = model.predict(restrict_obs_to_policy(obs, model), deterministic=True)
        obs, _, term, trunc, info = env.step(act)
        steps += 1
env.close()
