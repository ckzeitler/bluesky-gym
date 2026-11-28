"""Reset-only scenario-geometry probe for the three multi-agent env classes in play.

MA_SEED42_ORDER.md §5.3 asks that the scenario stream be verified identical across the
three sources before their episodes are paired. No policy is loaded, no step is taken and
no scored metric is produced: this replays the seeded reset sequence and dumps the
scenario geometry at the sampled indices. `scenario.intruder_routes` is hashed, never
inspected (CLAUDE.md information boundary) -- and is empty by construction in the MA env.
One arm per process: BlueSky is a per-process singleton.
"""
import argparse, hashlib, json, os, sys
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

p = argparse.ArgumentParser()
p.add_argument("--arm", required=True, choices=["base", "geo6", "central"])
p.add_argument("--seed", type=int, required=True)
p.add_argument("--indices", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()

if a.arm == "base":                     # row C, exactly as evaluate_competition builds it
    from bluesky_zoo.competition_v0 import CompetitionZooEnv
    env = CompetitionZooEnv(n_agents=10)
elif a.arm == "geo6":                   # row A
    from bluesky_zoo.competition.build import build_zoo_env
    env = build_zoo_env("ma_arcmask_pohull_geo6", n_agents=10)
else:                                   # row B, exactly as eval_zoo_mappo builds it
    from bluesky_zoo.competition.competition_central import CompetitionZooEnvCentral
    from scripts.train_zoo_mappo import FlattenConcatObs
    env = FlattenConcatObs(CompetitionZooEnvCentral(n_agents=10))

def rnd(x, n=6):
    if isinstance(x, (list, tuple)):
        return [rnd(v, n) for v in x]
    return round(float(x), n)

want = sorted({int(x) for x in a.indices.split(",")})
out = []
for ep in range(max(want) + 1):
    env.reset(seed=a.seed if ep == 0 else None)
    if ep in want:
        s = (env.env if hasattr(env, "env") else env).scenario
        out.append({
            "arm": a.arm, "episode_index": ep, "center": rnd(list(s.center)),
            "sector": rnd([list(v) for v in s.sector]),
            "obstacles": [{"kind": o.kind, "vertices": rnd([list(v) for v in o.vertices])}
                          for o in s.obstacles],
            "agents": [{"ac_id": g.ac_id, "start": rnd(list(g.start)), "goal": rnd(list(g.goal)),
                        "heading": rnd(g.heading), "speed": rnd(g.speed)} for g in s.agents],
            "n_intruder_routes": len(s.intruder_routes),
            "intruder_route_hash": hashlib.sha256(
                json.dumps([[r.ac_id, rnd([list(w) for w in r.waypoints]), rnd(r.speed)]
                            for r in s.intruder_routes], sort_keys=True).encode()).hexdigest(),
        })
        print(f"[probe:{a.arm}] ep {ep} captured", flush=True)
env.close()
json.dump(out, open(a.out, "w"), indent=1, sort_keys=True)
print(f"[probe:{a.arm}] wrote {a.out}")
