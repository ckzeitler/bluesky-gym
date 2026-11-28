"""
SA->MA zero-shot transfer test (build order Step 5; ``MA_PORT_ORDER.md`` §7 = E1).

Deploys a single-agent-trained policy as all N agents in the multi-agent env and scores
it. ``CLAUDE.md``'s pre-registered hypothesis: a policy that learned to shoulder 100 % of
the avoidance burden against non-reactive intruders should over-react when ten copies
meet (reciprocal over-avoidance), underperforming a natively-trained MA policy.
``MA_TRANSITION.md`` §2.3 extends the same hypothesis from the policy to the *mask*: the
velocity-obstacle cone assumes the other aircraft holds its velocity, which is wrong in a
correlated way exactly during mutual conflicts.

The single-agent observation has 10 intruder slots; the multi-agent env exposes
``n_agents - 1 = 9``. The 9 -> 10 zero padding (the single-agent env's own empty-slot
convention) lives **entirely on this eval side** -- the env keeps its native size, by
ruling (``MA_PORT_ORDER.md`` §2.5). Only the seven per-intruder keys are padded; the
mask, fan and route keys are not per-intruder and pass through unchanged.

Four pre-registered diagnostics beyond the scored metrics, all per agent-episode:

* ``reversal_rate`` -- share of in-conflict decisions at which the executed heading delta
  changed sign. The oscillation signature: two agents diverting, seeing the cone clear,
  reverting, and re-blocking.
* ``mutual_yield`` -- decisions at which this agent's traffic mask yielded (its joint
  window came up empty) while a co-player it is in LOS with yielded in the same window.
  A one-sided yield is ordinary; a simultaneous one is the mask-level analogue of both
  parties giving way at once.
* ``traffic_miss`` -- an LOS onset behind a heading the mask had just declared clear, i.e.
  a constant-velocity prediction failure in the direction that costs score. The
  single-agent stage-1 reference is 195 of 444 onsets (``WSA_ARCMASK.md`` §11); §2.3
  predicts this grows in MA, where every intruder manoeuvres by construction.
* ``los_seconds_per_event`` -- ``intrusion_time / intrusion_events``, from the scored
  metrics, so it is measured at the metric layer's true 1 s sampling rather than at
  decision resolution. Units are aircraft-seconds per event (``CLAUDE.md``).

No conclusions are drawn here: the script prints numbers and the pre-registered reading.

Run:  python -m scripts.eval_sa_in_ma --model models/ppo_base_shaped_seed4 --episodes 500
      python -m scripts.eval_sa_in_ma --env ma_arcmask_pohull_geo6 --algo sac \\
          --model models/sac_arcmask_pohull_geo6_wsa_geo6_seed0 \\
          --seed 2024 --episodes 1000 --out eval_transfer/geo6_sa_in_ma.csv
"""
import argparse
import csv
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch

from bluesky_zoo.competition.build import build_zoo_env, describe_zoo_env, ZOO_ENV_TAGS
from scripts.policy_loader import load_policy

METRIC_KEYS = ["waypoint_reached", "flight_time", "intrusion_events", "intrusion_time",
               "restricted_area_events", "time_in_restricted_area",
               "sector_exit_events", "time_outside_sector", "total_reward"]
# Per-intruder keys that differ in length between the single-agent (10) and
# multi-agent (n_agents - 1) observations. Everything else is per-ownship.
INTRUDER_KEYS = ["x_r", "y_r", "vx_r", "vy_r", "cos_track", "sin_track",
                 "intruder_distance"]
DIAG_KEYS = ["decisions", "conflict_decisions", "reversals", "reversal_rate",
             "mutual_yield", "traffic_miss", "los_seconds_per_event",
             # two-class reporting (MA_PORT_RESULTS.md Conclusion 6)
             "unsolvable", "goal_hull_depth_nm", "clean_failure", "geo_disconnected",
             # MA_MASK_RECIP_ORDER.md §2's mechanism panel. `traffic_miss` is scored
             # against whichever cone the arm flies; `traffic_miss_ctrl` re-scores the
             # same onsets against the control constant-velocity cone, so the
             # false-clear share stays comparable to MA_PORT_RESULTS.md §4 when the
             # blocked set changes underneath it.
             "traffic_miss_ctrl", "traffic_blocked_frac", "traffic_blocked_frac_ctrl",
             "traffic_yield_frac", "traffic_release_frac", "latched_frac",
             "row_standon_frac", "row_onset_standon", "row_onset_giveway",
             "row_onset_unclassified"]

#: Summary keys pulled straight off the env's per-agent episode record.
SUMMARY_KEYS = ("traffic_miss", "unsolvable", "goal_hull_depth_nm", "clean_failure",
                "geo_disconnected", "traffic_miss_ctrl", "traffic_blocked_frac",
                "traffic_blocked_frac_ctrl", "traffic_yield_frac",
                "traffic_release_frac", "latched_frac", "row_standon_frac")


def pad_to_sa(obs, n_sa):
    """Zero-pad the multi-agent agent's intruder arrays up to the single-agent slot count."""
    out = dict(obs)
    for k in INTRUDER_KEYS:
        if k not in obs:
            continue
        v = np.asarray(obs[k], dtype=np.float64)
        if v.shape[0] < n_sa:
            out[k] = np.concatenate([v, np.zeros(n_sa - v.shape[0], dtype=np.float64)])
    return out


def sa_slot_count(model):
    """Intruder-slot count the single-agent model's observation space expects."""
    space = model.observation_space
    return int(space["x_r"].shape[0]) if "x_r" in getattr(space, "spaces", {}) else 0


def transfer_actions(model, obs, live, padded_keys, n_sa):
    """One batched forward pass of a single-agent policy over every live MA agent.

    The single implementation of the transfer action path, shared with
    ``scripts/evaluate_competition.py``'s ``--ma-transfer`` branch
    (``MA_SEED42_ORDER.md`` §2): the padding, the batch composition and the agent
    order all have to be identical, because batching a forward pass over a
    different number of agents moves the result at the 1e-16 level and closed-loop
    flight amplifies that into whole-second metric differences.
    """
    padded = [pad_to_sa(obs[a], n_sa) for a in live]
    batch = {k: np.stack([o[k] for o in padded]) for k in padded_keys}
    acts, _ = model.predict(batch, deterministic=True)
    return {a: acts[i] for i, a in enumerate(live)}


class _Diagnostics:
    """The four §7 per-encounter counters, accumulated per agent over one episode."""

    def __init__(self, agents):
        self.prev_sign = {a: 0 for a in agents}
        self.decisions = {a: 0 for a in agents}
        self.conflict_decisions = {a: 0 for a in agents}
        self.reversals = {a: 0 for a in agents}
        self.mutual_yield = {a: 0 for a in agents}
        # MA_MASK_RECIP_ORDER.md §5.3: which right-of-way role this agent held toward
        # the co-player it lost separation with. Attribution is at decision resolution
        # -- a partner that entered and left inside one 10 s window is not seen -- and
        # the roles are the ones in force during the step just flown, snapshotted
        # before it, not the ones the post-step observation has already recomputed.
        self.prev_partners = {a: set() for a in agents}
        self.row_onset = {a: [0, 0, 0] for a in agents}     # standon / giveway / n.c.

    def observe(self, env, live, roles_before=None):
        """Called immediately after ``step``, while the env still holds the step's record."""
        state = getattr(env, "_agent_state", {})
        yielded = {a: bool(getattr(state[a], "_last_traffic_yield", False))
                   for a in live if a in state}
        for a in live:
            st = state.get(a)
            if st is None:
                continue
            self.decisions[a] += 1
            partners = env._in_intrusion_with.get(a, set())
            if not partners:
                # Sign history is only meaningful inside an encounter; reset it so a
                # reversal cannot be charged across two unrelated conflicts.
                self.prev_sign[a] = 0
                continue
            self.conflict_decisions[a] += 1
            delta = float(np.asarray(st._last_executed_action)[0])
            sign = 0 if abs(delta) < 1e-6 else (1 if delta > 0 else -1)
            if sign and self.prev_sign[a] and sign != self.prev_sign[a]:
                self.reversals[a] += 1
            if sign:
                self.prev_sign[a] = sign
            if yielded.get(a) and any(yielded.get(p) for p in partners):
                self.mutual_yield[a] += 1

    def observe_onsets(self, env, live, roles_before):
        """Right-of-way role at each new loss of separation. Runs for every arm; the
        role map is empty unless the arm's mask carries the convention."""
        for a in live:
            partners = env._in_intrusion_with.get(a, set())
            roles = (roles_before or {}).get(a, {})
            for p in partners - self.prev_partners[a]:
                if p not in roles:
                    self.row_onset[a][2] += 1
                elif roles[p]:
                    self.row_onset[a][0] += 1
                else:
                    self.row_onset[a][1] += 1
            self.prev_partners[a] = set(partners)

    def row(self, a, metrics):
        n_conf = self.conflict_decisions[a]
        events = metrics["intrusion_events"]
        return {
            "decisions": self.decisions[a],
            "conflict_decisions": n_conf,
            "reversals": self.reversals[a],
            "reversal_rate": (self.reversals[a] / n_conf) if n_conf else float("nan"),
            "mutual_yield": self.mutual_yield[a],
            "los_seconds_per_event": (metrics["intrusion_time"] / events) if events
                                     else float("nan"),
            "row_onset_standon": self.row_onset[a][0],
            "row_onset_giveway": self.row_onset[a][1],
            "row_onset_unclassified": self.row_onset[a][2],
        }


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="a single-agent-trained model")
    p.add_argument("--algo", default="ppo", choices=["ppo", "sac", "ars", "cpo"],
                   help="which policy_loader entry to use")
    p.add_argument("--env", default="ma_base", choices=list(ZOO_ENV_TAGS),
                   help="multi-agent tag to deploy into. It must match the env the "
                        "single-agent model was trained on in everything but agent "
                        "count -- the action semantics differ between tags.")
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--n-agents", type=int, default=10)
    p.add_argument("--seed", type=int, default=2024,
                   help="dev seed. NOT 42: this is a development measurement and seed 42 "
                        "is the scored set (CLAUDE.md RNG hygiene).")
    p.add_argument("--out", default=os.path.join(REPO_ROOT, "eval_transfer", "sa_in_ma.csv"))
    p.add_argument("--torch-threads", type=int, default=1,
                   help="1 keeps N parallel eval processes on N cores cleanly")
    args = p.parse_args()

    torch.set_num_threads(args.torch_threads)
    model = load_policy(args.model, args.algo)
    space = model.observation_space
    n_sa = sa_slot_count(model)
    env = build_zoo_env(args.env, n_agents=args.n_agents)
    print(f"[transfer] realized env: {describe_zoo_env(args.env, env)}")
    print(f"[transfer] single-agent model expects {n_sa} intruder slots; "
          f"multi-agent provides {args.n_agents - 1}")

    env_space = env.observation_space(env.possible_agents[0])
    padded_keys = set(space.spaces) if hasattr(space, "spaces") else set()
    missing = padded_keys - set(env_space.spaces)
    assert not missing, (f"the model requires observation keys this env does not "
                         f"supply: {sorted(missing)} -- wrong --env for this model")
    dropped = sorted(set(env_space.spaces) - padded_keys)
    if dropped:
        print(f"[transfer] env keys the model does not consume: {dropped}")

    rows = []
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed if ep == 0 else None)
        diag = _Diagnostics(env.possible_agents)
        ep_rows = {}
        while env.agents:
            # One batched forward pass for every live agent, as eval_zoo_model does:
            # the policy is parameter-shared, so all ten padded observations stack.
            live = list(env.agents)
            actions = transfer_actions(model, obs, live, padded_keys, n_sa)
            # Snapshotted before the step: `_arc_row_standon` is an observation-time
            # cache, so after `step` it already describes the *next* decision.
            state = getattr(env, "_agent_state", {})
            roles_before = {a: dict(getattr(state[a], "_arc_row_standon", {}) or {})
                            for a in live if a in state}
            obs, _, terms, truncs, infos = env.step(actions)
            diag.observe(env, live)
            diag.observe_onsets(env, live, roles_before)
            for a in list(infos):
                if terms.get(a) or truncs.get(a):
                    m = {k: infos[a][k] for k in METRIC_KEYS}
                    ep_rows[a] = {"episode_index": ep, "agent": a, **m, **diag.row(a, m)}
        summary = env._episode_summary() if hasattr(env, "_episode_summary") else {}
        for a, row in ep_rows.items():
            sm = summary.get(a, {})
            for k in SUMMARY_KEYS:
                row[k] = sm.get(f"final_{k}", 0)
        rows.extend(ep_rows[a] for a in sorted(ep_rows))
    env.close()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["episode_index", "agent"] + METRIC_KEYS + DIAG_KEYS,
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    def mean(k):
        v = np.array([r[k] for r in rows], dtype=np.float64)
        v = v[np.isfinite(v)]
        return float(v.mean()) if v.size else float("nan")

    n_ep = len({r["episode_index"] for r in rows})
    onsets = sum(r["intrusion_events"] for r in rows)
    misses = sum(r["traffic_miss"] for r in rows)
    misses_ctrl = sum(r["traffic_miss_ctrl"] for r in rows)
    print(f"[transfer] {len(rows)} agent-eps over {n_ep} episodes")
    print(f"  goal                    {100*mean('waypoint_reached'):.1f} %")
    print(f"  intrusion_time    /agent {mean('intrusion_time'):.2f}   "
          f"/agent-set {mean('intrusion_time')*args.n_agents:.1f}")
    print(f"  restricted        /agent {mean('time_in_restricted_area'):.2f}")
    print(f"  outside sector    /agent {mean('time_outside_sector'):.2f}")
    print(f"  total safety cost /agent-set "
          f"{args.n_agents*(mean('intrusion_time') + mean('time_in_restricted_area') + mean('time_outside_sector')):.1f}")
    print(f"  flight_time       /agent {mean('flight_time'):.1f}")
    print("  -- pre-registered transfer diagnostics --")
    print(f"  reversal_rate (in conflict)  {mean('reversal_rate'):.4f}")
    print(f"  mutual_yield  /agent-ep      {mean('mutual_yield'):.3f}")
    print(f"  traffic_miss                 {misses} of {onsets} LOS onsets "
          f"({100*misses/onsets:.1f} %)" if onsets else
          "  traffic_miss                 no LOS onsets recorded")
    print(f"  los_seconds_per_event        {mean('los_seconds_per_event'):.2f} "
          f"(aircraft-seconds per event)")
    print("  -- MA_MASK_RECIP_ORDER.md mechanism panel --")
    print(f"  traffic_miss_ctrl            {misses_ctrl} of {onsets} LOS onsets "
          f"({100*misses_ctrl/onsets:.1f} %)" if onsets else
          "  traffic_miss_ctrl            no LOS onsets recorded")
    print(f"  blocked frac (arm / control) {mean('traffic_blocked_frac'):.4f} / "
          f"{mean('traffic_blocked_frac_ctrl'):.4f}")
    print(f"  yield frac / release frac    {mean('traffic_yield_frac'):.4f} / "
          f"{mean('traffic_release_frac'):.4f}")
    print(f"  latched frac                 {mean('latched_frac'):.4f}")
    print(f"  right-of-way stand-on frac   {mean('row_standon_frac'):.4f}")
    print(f"  LOS onsets by role  stand-on {sum(r['row_onset_standon'] for r in rows)}  "
          f"give-way {sum(r['row_onset_giveway'] for r in rows)}  "
          f"unclassified {sum(r['row_onset_unclassified'] for r in rows)}")
    print(f"  wrote {args.out}")
    print("  Reading (pre-registered, CLAUDE.md + MA_TRANSITION.md §2.3): symmetric "
          "over-correction predicts a raised reversal_rate and mutual_yield against the "
          "single-agent arm, and a traffic_miss share above the 195/444 = 43.9 % "
          "single-agent stage-1 reference.")


if __name__ == "__main__":
    main()
