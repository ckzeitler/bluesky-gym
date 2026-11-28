"""``DIAG_SLATE_ORDER.md`` Part 2 -- residual-miss decomposition for the manoeuvre-wedge arm.

Arm B halves the loss-of-separation onsets and still books 53.2 % of them behind a
heading its mask had just declared clear. This re-runs that arm's evaluation --
**same tag, same policy, same seed stream, eval only, no training** -- with per-event
geometry logged, so the residue can be split into the three classes the order pins:

* **(a) arc/sampling residue** -- the co-player's cumulative heading change over the
  interval is inside the +-17.5 degree cone the wedge already samples, so a bounded
  widening of the cone could in principle have covered it;
* **(b) multi-window manoeuvre** -- the turn exceeds what one decision window buys, so
  covering it means a cone wider than one window of co-player authority, which trades
  directly against blocking cost;
* **(c) recovery-authority endgame** -- at the last decision before the onset **no
  heading own aircraft could actually reach** (+-17.5 degrees in one 10 s window at the
  fixed 25 degree bank) was clear. No cone width fixes this one; it belongs to in-LOS
  behaviour or to acceptance.

Precedence is pinned here rather than left implicit: **(c) is assigned first**, because
it is the class defined by ego having had no option at all, and the remainder is then
split by turn magnitude. (a)/(b) partition a magnitude; (c) is a different axis.

Two intervals are measured for every onset, not one, because the narrow reading makes
class (b) empty by construction:

* the **certifying interval**, from the decision whose executed heading was declared
  clear to the onset. The env resets its onset baseline every decision, so this is
  always at most one 10 s window, and at 1.747 deg/s a co-player cannot turn more than
  17.5 degrees inside it. This is the interval the reproduced 199/374 counters are
  defined against.
* the **clear-streak interval**, from the first decision of the maximal run of
  consecutive decisions in which *that same co-player* was continuously predicted clear
  on the heading own aircraft flew, to the onset. This is the interval over which the
  prediction was actually being trusted, and it is where a multi-window manoeuvre can
  show up.

Cumulative heading change is **total absolute turning**, accumulated at the metric
layer's 1 s sampling -- not the net difference, which cancels a turn and a turn back.

Instrumentation is observational only. Nothing in the environment is modified:

* onsets are captured by installing a recording ``dict`` in place of
  ``self._in_intrusion_with``, whose ``__setitem__`` the fixed ``_update_metrics``
  already calls once per aircraft per simulated second. ``_update_metrics`` is not
  touched, not overridden and not wrapped -- it is the fixed scoring layer.
* decision state is captured by wrapping ``_get_action`` on the instance, which runs
  through to the real hook and then reads the cache it wrote.
* "was any reachable heading clear" is read off ``_arc_intervals`` plus the yield and
  fallback flags, which together determine the combined static-and-traffic clear set
  exactly: a yielded or fallback step is one whose combined set was empty, and on every
  other step ``_arc_intervals`` **is** the combined set's interval list.

The order's gate runs before any reading: the aggregate counters must reproduce the
374 onsets / 199 misses / 53.2 % of record, or the script exits non-zero.

Run (from repo root):
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \\
    python -m scripts.diag_wedge_misses --episodes 1000 \\
        --out eval_ma_geo6/recip/B_wedge_events.csv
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
import bluesky as bs

from bluesky_zoo.competition.build import build_zoo_env, describe_zoo_env
from scripts.policy_loader import load_policy
from scripts.eval_sa_in_ma import pad_to_sa
from core.actions import _bound_angle
from core.safety_filter import (
    _cpa_separations, _unit_vectors, D_BLOCK_NM, TRAFFIC_HORIZON_S, WEDGE_OFFSETS_DEG,
)

#: An A320's heading authority in one 10 s decision window at BlueSky's fixed 25 deg
#: nominal bank (omega = g tan(phi)/V ~ 1.747 deg/s at 150 m/s). The same number the
#: wedge's outermost offset is, and for the same reason -- it is what one party can do
#: before the next decision arrives.
REACH_DEG = 17.5

#: Counters of record for the arm this re-runs (`MA_MASK_RECIP_ORDER.md` §6.6).
EXPECT_ONSETS, EXPECT_MISS, EXPECT_MISS_CTRL = 374, 199, 202

EVENT_FIELDS = [
    "episode_index", "ego", "partner", "t_onset",
    "cert_t", "cert_interval_s", "cert_turn_deg", "cert_range_nm",
    "cert_sep_arm_nm", "cert_sep_ctrl_nm", "cert_in_los",
    "exec_clear_union", "exec_clear_ctrl_union", "reachable_clear",
    "reachable_clear_deg", "yielded", "reason",
    "streak_decisions", "streak_t", "streak_interval_s", "streak_turn_deg",
    "streak_range0_nm", "ego_turn_cert_deg", "ego_turn_streak_deg",
    "counted_as_miss",
]


class _OnsetRecorder(dict):
    """Drop-in for ``env._in_intrusion_with``.

    ``_update_metrics`` writes this dict once per aircraft per simulated second, after
    ``bs.sim.step()`` and after ``sim_time`` has advanced, so the assignment is a
    complete, correctly-timestamped edge signal for free. Reading it is the only way
    to get 1 s onset resolution without touching the fixed scoring layer.
    """

    def __init__(self, env, onsets, turn_cum):
        super().__init__()
        self._env = env
        self._onsets = onsets          # list of (ego, partner, t)
        self._turn = turn_cum          # ac_id -> cumulative |delta hdg|, degrees
        self._last_hdg = {}
        self._t = None

    def _sample_headings(self, t):
        """One heading sample per simulated second, shared by every aircraft. Total
        absolute turning, so a turn and a turn back do not cancel."""
        for a in self._env.agents:
            j = bs.traf.id2idx(a)
            if j < 0:
                continue
            h = float(bs.traf.hdg[j])
            prev = self._last_hdg.get(a)
            if prev is not None:
                self._turn[a] = self._turn.get(a, 0.0) + abs(_bound_angle(h - prev))
            self._last_hdg[a] = h
        self._t = t

    def __setitem__(self, ac_id, now):
        t = float(self._env.sim_time)
        if t != self._t:
            self._sample_headings(t)
        prev = self.get(ac_id)
        if prev is not None:
            for p in set(now) - set(prev):
                # The accumulator is snapshotted *here*, at the onset second. Reading
                # it after the episode ends would report turning that happened long
                # after the event -- the first version of this did, and produced
                # "cumulative heading changes" of several hundred degrees over a
                # seven-second interval, which is what caught it.
                self._onsets.append((ac_id, p, t,
                                     self._turn.get(p, 0.0), self._turn.get(ac_id, 0.0)))
        super().__setitem__(ac_id, now)


def _reachable_clear(st):
    """Was any heading own aircraft can reach in one window clear at this decision?

    ``_arc_intervals`` is the combined static-and-traffic clear set whenever that set
    was non-empty; when it was empty the env substitutes the static-only set (a yield)
    or a recovery interval (a fallback), and both cases are flagged. So the flags plus
    the intervals decide this exactly, with no second geometry evaluation and no change
    to the env.

    Returns ``(clear, width_deg)`` -- the width is the reachable clear measure, kept so
    "barely clear" and "wide open" are distinguishable in the records.
    """
    if bool(getattr(st, "_arc_traffic_yield", False)) or st._arc_reason is not None:
        return False, 0.0
    width = 0.0
    for lo, hi in (st._arc_intervals or []):
        a, b = max(float(lo), -REACH_DEG), min(float(hi), REACH_DEG)
        if b > a:
            width += b - a
        elif b == a:
            width += 0.0
    return width > 0.0, width


def _partner_clear(sep):
    """Did this co-player leave the flown heading unblocked, by the mask's own rule?

    ``sep`` is ``(arm_cone_separation, control_cone_separation, range)``. A co-player
    already inside ``d_block`` is dropped from the blocked set by the in-LOS exclusion,
    so it does not block regardless of predicted separation -- which is a real class of
    residual miss, not an artefact, and is reported separately.
    """
    arm, _ctrl, rng = sep
    if np.isfinite(rng) and rng < D_BLOCK_NM:
        return True
    return bool(np.isfinite(arm)) and arm >= D_BLOCK_NM


def _partner_separations(env, ac_id, exec_hdg, speed):
    """Predicted minimum separation on the flown heading, per co-player, both cones.

    The arm cone is the wedge's: the minimum over the five sampled intruder headings,
    which is exactly what ``traffic_blocked_mask`` reduces with ``any(sep < d_block)``.
    The control cone is the single constant-velocity sample. Neither applies the mask's
    in-LOS exclusion -- co-players already inside the ring are kept and flagged, since
    dropping them here would hide the geometry the decomposition is about.
    """
    rel, hdgs, spds, ids = env._intruder_state(ac_id, with_ids=True)
    rel = np.asarray(rel, dtype=np.float64).reshape(-1, 2)
    hdgs = np.asarray(hdgs, dtype=np.float64).reshape(-1)
    spds = np.asarray(spds, dtype=np.float64).reshape(-1)
    if rel.shape[0] == 0:
        return {}
    dirs = _unit_vectors(np.array([float(exec_hdg)]))
    sep_ctrl = _cpa_separations(dirs, speed, rel, hdgs, spds, TRAFFIC_HORIZON_S)[0]
    offs = np.asarray(WEDGE_OFFSETS_DEG, dtype=np.float64)
    rel_w = np.repeat(rel, offs.size, axis=0)
    hdg_w = (hdgs[:, None] + offs[None, :]).reshape(-1)
    spd_w = np.repeat(spds, offs.size)
    sep_arm = _cpa_separations(dirs, speed, rel_w, hdg_w, spd_w,
                               TRAFFIC_HORIZON_S)[0].reshape(-1, offs.size).min(axis=1)
    rng = np.linalg.norm(rel, axis=1)
    return {p: (float(sep_arm[i]), float(sep_ctrl[i]), float(rng[i]))
            for i, p in enumerate(ids)}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", default="ma_arcmask_pohull_geo6_wedge")
    p.add_argument("--model",
                   default="models/sac_arcmask_pohull_geo6_wsa_geo6_seed0")
    p.add_argument("--algo", default="sac")
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--n-agents", type=int, default=10)
    p.add_argument("--torch-threads", type=int, default=1)
    p.add_argument("--out", default=os.path.join(REPO_ROOT, "eval_ma_geo6", "recip",
                                                 "B_wedge_events.csv"))
    p.add_argument("--no-gate", action="store_true",
                   help="skip the counter-reproduction gate (for short smoke runs only; "
                        "the order requires the gate before anything is read)")
    a = p.parse_args()

    torch.set_num_threads(a.torch_threads)
    model = load_policy(a.model, a.algo)
    space = model.observation_space
    n_sa = int(space["x_r"].shape[0]) if "x_r" in getattr(space, "spaces", {}) else 0
    env = build_zoo_env(a.env, n_agents=a.n_agents)
    print(f"[part2] realized env: {describe_zoo_env(a.env, env)}")
    padded_keys = set(space.spaces)

    real_get_action = env._get_action
    events, tot_onsets, tot_miss, tot_miss_ctrl, tot_events = [], 0, 0, 0, 0

    for ep in range(a.episodes):
        obs, _ = env.reset(seed=a.seed if ep == 0 else None)
        onsets, turn_cum = [], {}
        rec = _OnsetRecorder(env, onsets, turn_cum)
        # Aircraft that begin the episode already inside 5 NM of one another are onsets
        # at t=0 booked inside `reset`, before the recorder can be installed. Seeded in
        # rather than lost, so the reproduced onset total is the metric layer's.
        for k, v in env._in_intrusion_with.items():
            if v:
                for q in v:
                    onsets.append((k, q, 0.0, 0.0, 0.0))
            rec[k] = v
        rec._sample_headings(0.0)
        env._in_intrusion_with = rec

        # ego -> list of decision records, oldest first. One episode's worth; the
        # streak walk-back never leaves the episode.
        hist = {ag: [] for ag in env.possible_agents}

        def _wrapped(ac_id, action, _real=real_get_action):
            _real(ac_id, action)
            st = env._agent_state[ac_id]
            idx = bs.traf.id2idx(ac_id)
            if idx < 0 or st._last_exec_hdg is None:
                return
            clear, width = _reachable_clear(st)
            hist[ac_id].append({
                "t": float(env.sim_time),
                "exec_clear": bool(st._traffic_exec_clear),
                "exec_clear_ctrl": bool(st._traffic_exec_clear_ctrl),
                "reachable_clear": clear,
                "reachable_clear_deg": width,
                "yielded": bool(st._arc_traffic_yield),
                "reason": st._arc_reason or "",
                "sep": _partner_separations(env, ac_id, st._last_exec_hdg,
                                            float(bs.traf.tas[idx])),
                "turn": dict(turn_cum),
            })

        env._get_action = _wrapped
        try:
            while env.agents:
                live = list(env.agents)
                padded = [pad_to_sa(obs[x], n_sa) for x in live]
                batch = {k: np.stack([o[k] for o in padded]) for k in padded_keys}
                acts, _ = model.predict(batch, deterministic=True)
                obs, _, _, _, _ = env.step({x: acts[i] for i, x in enumerate(live)})
        finally:
            env._get_action = real_get_action

        summary = env._episode_summary()
        ep_onsets = sum(int(s.get("final_intrusion_events", 0) or 0)
                        for s in summary.values())
        # `final_intrusion_events` is not in the summary on every build; fall back to
        # the metric layer itself, which is the definition either way.
        if not ep_onsets:
            ep_onsets = sum(int(m["intrusion_events"]) for m in env.metrics.values())
        tot_onsets += ep_onsets
        tot_miss += sum(int(s.get("final_traffic_miss", 0) or 0)
                        for s in summary.values())
        tot_miss_ctrl += sum(int(s.get("final_traffic_miss_ctrl", 0) or 0)
                             for s in summary.values())
        tot_events += len(onsets)

        for ego, partner, t_on, turn_now, ego_now in onsets:
            h = hist.get(ego) or []
            cert = None
            for r in reversed(h):
                if r["t"] < t_on:
                    cert = r
                    break
            if cert is None:
                events.append({"episode_index": ep, "ego": ego, "partner": partner,
                               "t_onset": t_on, "cert_t": "", "cert_interval_s": "",
                               "counted_as_miss": 0})
                continue
            k = h.index(cert)
            sep = cert["sep"].get(partner, (float("nan"),) * 3)
            # The maximal run of consecutive decisions, ending at the certifying one,
            # in which this co-player did not block the heading own aircraft actually
            # flew -- the mask's own per-intruder predicate, so a co-player already
            # inside `d_block` counts as not blocking, because §2c.3's in-LOS exclusion
            # drops it from the mask entirely. Absence of the co-player breaks the run.
            j = k
            while j - 1 >= 0:
                s = h[j - 1]["sep"].get(partner)
                if s is None or not _partner_clear(s):
                    break
                j -= 1
            streak = h[j]
            events.append({
                "episode_index": ep, "ego": ego, "partner": partner, "t_onset": t_on,
                "cert_t": cert["t"], "cert_interval_s": t_on - cert["t"],
                "cert_turn_deg": turn_now - cert["turn"].get(partner, turn_now),
                "cert_range_nm": sep[2], "cert_sep_arm_nm": sep[0],
                "cert_sep_ctrl_nm": sep[1],
                "cert_in_los": int(np.isfinite(sep[2]) and sep[2] < D_BLOCK_NM),
                "exec_clear_union": int(cert["exec_clear"]),
                "exec_clear_ctrl_union": int(cert["exec_clear_ctrl"]),
                "reachable_clear": int(cert["reachable_clear"]),
                "reachable_clear_deg": cert["reachable_clear_deg"],
                "yielded": int(cert["yielded"]), "reason": cert["reason"],
                "streak_decisions": k - j + 1, "streak_t": streak["t"],
                "streak_interval_s": t_on - streak["t"],
                "streak_turn_deg": turn_now - streak["turn"].get(partner, turn_now),
                "streak_range0_nm": (streak["sep"].get(partner) or (0, 0, float("nan")))[2],
                "ego_turn_cert_deg": ego_now - cert["turn"].get(ego, ego_now),
                "ego_turn_streak_deg": ego_now - streak["turn"].get(ego, ego_now),
                "counted_as_miss": int(cert["exec_clear"]),
            })
        if (ep + 1) % 100 == 0:
            print(f"[part2] {ep + 1}/{a.episodes} episodes, {tot_onsets} onsets, "
                  f"{tot_miss} misses", flush=True)
    env.close()

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=EVENT_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(events)
    print(f"[part2] wrote {a.out}: {len(events)} onset records")

    # ---------------------------------------------------------------- the gate
    print(f"[gate] metric-layer onsets      {tot_onsets}  (of record {EXPECT_ONSETS})")
    print(f"[gate] recorded onset events    {tot_events}")
    print(f"[gate] traffic_miss             {tot_miss}  (of record {EXPECT_MISS})")
    print(f"[gate] traffic_miss_ctrl        {tot_miss_ctrl}  "
          f"(of record {EXPECT_MISS_CTRL})")
    if tot_onsets:
        print(f"[gate] false-clear share        "
              f"{100.0 * tot_miss / tot_onsets:.1f} %  (of record 53.2 %)")
    if not a.no_gate:
        bad = [f"onsets {tot_onsets} != {EXPECT_ONSETS}" if tot_onsets != EXPECT_ONSETS else "",
               f"events {tot_events} != onsets {tot_onsets}" if tot_events != tot_onsets else "",
               f"miss {tot_miss} != {EXPECT_MISS}" if tot_miss != EXPECT_MISS else "",
               f"miss_ctrl {tot_miss_ctrl} != {EXPECT_MISS_CTRL}"
               if tot_miss_ctrl != EXPECT_MISS_CTRL else ""]
        bad = [b for b in bad if b]
        if bad:
            print("[gate] FAILED: " + "; ".join(bad))
            sys.exit(1)
        print("[gate] PASS -- the counters of record reproduce; the records are readable")


if __name__ == "__main__":
    main()
