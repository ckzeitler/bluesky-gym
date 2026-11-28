"""``SA_TURN_ATTRIBUTION_ORDER.md`` §2 -- a 1 Hz state log of the candidate's dev-2024 run.

One evaluation rollout, no training, nothing in the environment changed. The rollout is
byte-for-byte the one that produced ``eval_wsa/geo6_seed0.csv``: same harness construction
as ``scripts/preview_traffic_mask.py`` (same env tag, same model, one seeded ``reset`` and
unseeded resets after it, ``torch.manual_seed(0)``, deterministic prediction through
``restrict_obs_to_policy``), with a per-simulated-second reader bolted on.

**The hook.** The single-agent env calls ``_update_metrics(self.agent)`` once per simulated
second inside ``step()``, and once with ``dt=0.0`` at the end of ``reset()``. That is the
only 1 Hz signal in the env. The multi-agent precedent (``diag_wedge_misses.py``) captured
onsets by substituting a recording ``dict`` for ``_in_intrusion_with``; the single-agent env
has no such container -- ``_intruders_in_intrusion`` is a plain ``set`` **reassigned** each
call, so a container substitution cannot see it. The hook here is therefore a wrapper on the
instance's bound ``_update_metrics``:

    orig = env._update_metrics
    def logged(ac_id, dt=None):
        orig(ac_id, dt)      # the fixed scoring layer runs first, unchanged
        record(...)          # then read: never before, never instead
    env._update_metrics = logged

**This is a deviation from the multi-agent precedent** and is recorded as one. It is
acceptable because the original is called unconditionally and first, nothing it computes is
altered, and the exact per-episode counter reproduction (§4.1, checked by
``scripts/analyze_turn_attribution.py``) would break under any perturbation of the scoring
layer.

Recorded per simulated second, after the scoring layer has run:

* episode index -- **derived from the stream**, incremented on each ``flight_time == 0``
  sample, not from the driving loop's counter (``preview_traffic_mask`` resets at the *end*
  of an iteration, so the loop counter is one behind at the next episode's t=0 sample);
* ``t`` -- the post-call ``flight_time``, which is the simulated second the sample belongs
  to (``dt`` is a fixed 1 s and the reset sample charges 0);
* ego ``lat/lon/hdg/tas``, and the same four for every intruder id in ``env.intruder_ids``
  (NaN where ``id2idx < 0``, i.e. already deleted from the sim);
* the contents of ``env._intruders_in_intrusion`` **after** the call -- the scoring layer's
  own LOS set, so the derived counters are the scored ones and not a re-derivation;
* the decision in force and its traffic-mask certification (``_traffic_exec_clear``, set in
  ``_get_action`` before the sim loop and not cleared until the next one). Undefined at the
  reset sample, where it is stale from the previous episode: written as -1 there.

``scenario.intruder_routes`` is written to ``routes.json`` for the §3.1 turn-detection
cross-check only. It is offline diagnostic data, read after ``reset()`` returns and never on
an observation path (``SA_TURN_ATTRIBUTION_ORDER.md`` §1, ``CLAUDE.md`` information
boundaries).

**Storage deviation.** The order asks for parquet; this environment has no ``pyarrow``, and
installing one for a diagnostic is not worth mutating the environment for. The log is written
as ``float64``/``int`` numpy shards (``states_geo6_XXX.npz``), one per ``--shard-episodes``
episodes, which is columnar, ~10x smaller than the CSV alternative, and read back
episode-by-episode by the analysis.

Run (from repo root):
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    python -m scripts.diag_turn_attribution --episodes 1000 --out-dir eval_wsa/turn_attr
"""
import argparse
import csv
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch
import bluesky as bs
from stable_baselines3 import SAC

from scripts.eval_competition_model import build_env
from scripts.policy_loader import restrict_obs_to_policy

METRIC_KEYS = ["waypoint_reached", "flight_time", "intrusion_events", "intrusion_time",
               "restricted_area_events", "time_in_restricted_area",
               "sector_exit_events", "time_outside_sector"]

#: Eval config is fixed at 10 intruders; the slot axis is sized from the scenario anyway so
#: a differently-sized scenario would be a hard failure rather than a silent truncation.
N_SLOTS = 10


class _StateLog:
    """Per-second accumulator, flushed to npz shards."""

    def __init__(self, out_dir, shard_episodes):
        self.out_dir = out_dir
        self.shard_episodes = shard_episodes
        self.shard_idx = 0
        self._reset_buffers()
        self.episodes_in_shard = 0
        self.paths = []

    def _reset_buffers(self):
        self.ep, self.t, self.dec, self.clear, self.yielded = [], [], [], [], []
        self.ego = []            # (lat, lon, hdg, tas)
        self.int_lat, self.int_lon, self.int_hdg, self.int_tas, self.int_los = \
            [], [], [], [], []

    def add(self, ep, t, dec, clear, yielded, ego, ilat, ilon, ihdg, itas, ilos):
        self.ep.append(ep); self.t.append(t); self.dec.append(dec)
        self.clear.append(clear); self.yielded.append(yielded)
        self.ego.append(ego)
        self.int_lat.append(ilat); self.int_lon.append(ilon)
        self.int_hdg.append(ihdg); self.int_tas.append(itas); self.int_los.append(ilos)

    def end_episode(self):
        self.episodes_in_shard += 1
        if self.episodes_in_shard >= self.shard_episodes:
            self.flush()

    def flush(self):
        if not self.ep:
            return
        path = os.path.join(self.out_dir, f"states_geo6_{self.shard_idx:03d}.npz")
        np.savez_compressed(
            path,
            ep=np.asarray(self.ep, dtype=np.int32),
            t=np.asarray(self.t, dtype=np.int32),
            dec=np.asarray(self.dec, dtype=np.int32),
            exec_clear=np.asarray(self.clear, dtype=np.int8),
            traffic_yield=np.asarray(self.yielded, dtype=np.int8),
            ego=np.asarray(self.ego, dtype=np.float64),
            int_lat=np.asarray(self.int_lat, dtype=np.float64),
            int_lon=np.asarray(self.int_lon, dtype=np.float64),
            int_hdg=np.asarray(self.int_hdg, dtype=np.float64),
            int_tas=np.asarray(self.int_tas, dtype=np.float64),
            int_los=np.asarray(self.int_los, dtype=np.int8),
        )
        self.paths.append(path)
        print(f"[log] wrote {path} ({len(self.ep)} rows)", flush=True)
        self.shard_idx += 1
        self.episodes_in_shard = 0
        self._reset_buffers()


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", default="arcmask_pohull_geo6")
    p.add_argument("--model", default="models/sac_arcmask_pohull_geo6_wsa_geo6_seed0")
    p.add_argument("--eval-seed", type=int, default=2024)
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--out-dir", default="eval_wsa/turn_attr")
    p.add_argument("--shard-episodes", type=int, default=100)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Exactly preview_traffic_mask.py's construction -- the harness the CSV of record came
    # from. Any difference here would show up as a §4.1 mismatch, which is the point.
    torch.set_num_threads(1)
    torch.manual_seed(0)
    env = build_env(args.env)
    model = SAC.load(args.model, device="cpu")

    log = _StateLog(args.out_dir, args.shard_episodes)
    state = dict(ep=-1, dec=-1)

    orig_update = env._update_metrics

    def logged(ac_id, dt=None):
        orig_update(ac_id, dt)                       # fixed scoring layer, first, unchanged
        t = float(env.metrics[ac_id]["flight_time"])
        if t == 0.0:                                 # the reset sample: a new episode began
            state["ep"] += 1
            state["dec"] = -1
        idx = bs.traf.id2idx(ac_id)
        ego = (float(bs.traf.lat[idx]), float(bs.traf.lon[idx]),
               float(bs.traf.hdg[idx]), float(bs.traf.tas[idx]))
        ilat = np.full(N_SLOTS, np.nan); ilon = np.full(N_SLOTS, np.nan)
        ihdg = np.full(N_SLOTS, np.nan); itas = np.full(N_SLOTS, np.nan)
        ilos = np.zeros(N_SLOTS, dtype=np.int8)
        in_los = env._intruders_in_intrusion
        for s, int_id in enumerate(env.intruder_ids):
            j = bs.traf.id2idx(int_id)
            if j < 0:
                continue                             # deleted from the sim; stays NaN
            ilat[s] = float(bs.traf.lat[j]); ilon[s] = float(bs.traf.lon[j])
            ihdg[s] = float(bs.traf.hdg[j]); itas[s] = float(bs.traf.tas[j])
            ilos[s] = int(int_id in in_los)
        # Undefined at the reset sample -- `_traffic_exec_clear` is then the previous
        # episode's last decision, and letting that leak into an attribution would be a bug.
        if state["dec"] < 0:
            clear = yielded = -1
        else:
            clear = int(bool(env._traffic_exec_clear))
            yielded = int(bool(env._last_traffic_yield))
        log.add(state["ep"], int(round(t)), state["dec"], clear, yielded,
                ego, ilat, ilon, ihdg, itas, ilos)

    env._update_metrics = logged                     # installed BEFORE the first reset

    rows = []
    routes = {}
    obs, _ = env.reset(seed=args.eval_seed)
    for ep in range(args.episodes):
        assert state["ep"] == ep, f"stream episode {state['ep']} != loop episode {ep}"
        # Offline cross-check data only (order §1/§3.1): read after reset, never on an
        # observation path.
        routes[ep] = [dict(ac_id=r.ac_id, speed=float(r.speed),
                           waypoints=[[float(a), float(b)] for a, b in r.waypoints])
                      for r in env.scenario.intruder_routes]
        assert len(routes[ep]) <= N_SLOTS, "more intruders than log slots"
        miss0 = env._traffic_mask_miss
        n_steps = 0
        term = trunc = False
        while not (term or trunc):
            a, _ = model.predict(restrict_obs_to_policy(obs, model), deterministic=True)
            state["dec"] = n_steps
            obs, _, term, trunc, info = env.step(np.asarray(a, dtype=np.float64).ravel())
            n_steps += 1
        rows.append(dict(episode_index=ep, decision_steps=n_steps,
                         traffic_mask_miss=env._traffic_mask_miss - miss0,
                         **{k: info[k] for k in METRIC_KEYS}))
        log.end_episode()
        if ep + 1 < args.episodes:
            obs, _ = env.reset()
    env.close()
    log.flush()

    with open(os.path.join(args.out_dir, "episodes.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out_dir, "routes.json"), "w") as fh:
        json.dump(routes, fh)

    print(f"[log] {len(rows)} eps, goal={100*np.mean([r['waypoint_reached'] for r in rows]):.1f}%, "
          f"intrusion_events={sum(r['intrusion_events'] for r in rows)}, "
          f"intrusion_time={sum(r['intrusion_time'] for r in rows):.0f}, "
          f"mask_miss={sum(r['traffic_mask_miss'] for r in rows)}, "
          f"wrote {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
