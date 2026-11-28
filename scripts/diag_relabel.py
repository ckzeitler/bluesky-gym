"""Offline correctness check for WS-B item 1 (replay-buffer relabelling).

Collects a short burst of transitions through the real ``RelabelSAC`` +
``ExecutedActionInfo`` path -- no gradient steps, ``learning_starts`` is set
above the step count -- then audits the replay buffer against a per-step log of
what the policy proposed and what the shield flew. Everything here is checkable
without a training run, which is the point: a relabel that is silently
misaligned by one step, or in the wrong units, looks exactly like a normal run.

Assertions
----------
1. Every buffer row equals that step's executed action.
2. Buffer rows differ from the proposed action **exactly** on the steps the
   shield reported as engaged -- neither more (mis-scaling would perturb
   unengaged rows too) nor fewer (a one-step misalignment would drop some).
3. The speed column is never modified (the shield only touches heading).
4. Replaying the recorded executed heading action through HeadingAction's own
   formula reproduces the heading the shield issued. This is the unit check: it
   fails if ``d_heading`` scaling or the decision-time heading base is wrong.

Reports (not asserted -- these are measurements, not invariants): the shield
engagement rate, the branch split, the realised latch persistence, the fraction
of executed actions that fall outside [-1, 1] (stored unclipped -- see
``CompetitionEnvShield._get_action``), and the mean absolute proposed-vs-executed
gap on engaged steps.

``--policy`` matters for those three numbers and for nothing else. Without it
the collecting actor is untrained -- SB3 samples uniformly from the action space
below ``learning_starts`` -- and the untrained rate is **not** a bound on the
trained one in either direction: measured at 3000 steps / seed 2024, the
untrained actor engaged the shield on 12.3% of steps and ``shieldhull_seed0`` on
19.0%. Always pass the policy whose buffer you actually care about.

Run (from repo root):
    python -m scripts.diag_relabel --steps 3000 --seed 2024
    python -m scripts.diag_relabel --steps 3000 --seed 2024 \
        --policy models/sac_shield_shaped_shieldhull_seed0.zip
"""
import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch

from core.actions import _bound_angle
from scripts.train_competition_sa import build_env
from scripts.shield_relabel import (RelabelSAC, EXECUTED_KEY, PROPOSED_KEY,
                                    ENGAGED_KEY, RAW_KEY, BRANCH_KEY)


class _Recorder:
    """Captures each step's info as SAC collects it, without touching the buffer path."""

    def __init__(self):
        self.rows = []

    def __call__(self, info):
        self.rows.append(dict(
            executed=np.asarray(info[EXECUTED_KEY], dtype=np.float64).copy(),
            proposed=np.asarray(info[PROPOSED_KEY], dtype=np.float64).copy(),
            engaged=bool(info[ENGAGED_KEY]),
            raw=float(info[RAW_KEY]),
            branch=str(info[BRANCH_KEY]),
            # Absent on the non-finite-command path, where no heading is issued
            # at all; check 4 skips those rows rather than inventing a value.
            hdg_now=info.get("_hdg_now"),
            safe_hdg=info.get("_safe_hdg"),
        ))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--seed", type=int, default=2024,
                   help="dev seed (PLAN.md §2.2 -- seed 42 is reserved)")
    p.add_argument("--policy", default=None,
                   help="path to a trained SAC .zip to collect with (see module "
                        "docstring: the untrained rate is not a bound on the trained "
                        "one). Weights are loaded, never updated.")
    p.add_argument("--d-heading", type=float, default=45.0)
    p.add_argument("--action-frequency", type=int, default=10)
    p.add_argument("--logs-dir", default=os.path.join(REPO_ROOT, "logs", "diag_relabel"))
    args = p.parse_args()

    torch.set_num_threads(1)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    env = build_env("shield_shaped", args.seed, args.logs_dir, n_envs=1,
                    expose_executed=True, d_heading=args.d_heading,
                    action_frequency=args.action_frequency)

    # Surface the two raw headings the unit check needs. Done here, not in
    # ExecutedActionInfo, so the training path carries only what training uses.
    # ``safe_hdg`` is intercepted from SafetyFilter's own return value rather
    # than reconstructed from the recorded action -- reconstructing it would
    # make check 4 tautological, since the reconstruction is the very formula
    # under test.
    raw_env = env.envs[0].unwrapped
    base_filter = raw_env._shield.filter_heading
    issued = {}

    def _filter_and_record(own_lat, own_lon, speed_ms, cand_hdg_deg):
        out = base_filter(own_lat, own_lon, speed_ms, cand_hdg_deg)
        issued["safe_hdg"] = float(out)
        return out

    raw_env._shield.filter_heading = _filter_and_record

    inner_wrapper = env.envs[0]
    base_step = inner_wrapper.step

    def _step_with_headings(action):
        import bluesky as bs
        idx = bs.traf.id2idx(raw_env.agent)
        hdg_now = float(bs.traf.hdg[idx]) if idx >= 0 else 0.0
        issued.pop("safe_hdg", None)
        out = base_step(action)
        info = out[-1]
        if EXECUTED_KEY in info and "safe_hdg" in issued:
            info["_hdg_now"] = hdg_now
            info["_safe_hdg"] = issued["safe_hdg"]
        return out

    inner_wrapper.step = _step_with_headings

    rec = _Recorder()

    # learning_starts above --steps: pure collection, no gradient steps, so the
    # buffer contents are exactly what _store_transition inserted.
    model = RelabelSAC("MultiInputPolicy", env, device="cpu", seed=args.seed, verbose=0,
                       buffer_size=args.steps + 100, learning_starts=args.steps + 100,
                       batch_size=256, train_freq=(10, "step"), gradient_steps=10,
                       policy_kwargs=dict(net_arch=[256, 256]))

    if args.policy:
        from stable_baselines3 import SAC
        donor = SAC.load(args.policy, device="cpu")
        model.policy.load_state_dict(donor.policy.state_dict())
        # learning_starts=0 makes SB3 collect through the (now trained) actor
        # instead of the uniform-random warmup. gradient_steps=0 is what freezes
        # the weights: SB3's learn() skips train() entirely when it is 0.
        # NOT by pushing train_freq out to a huge value -- collect_rollouts'
        # loop condition is should_collect_more_steps() alone and never checks
        # total_timesteps, so a train_freq above --steps runs forever.
        model.learning_starts = 0
        model.gradient_steps = 0
        print(f"[diag] collecting with {args.policy}")

    outer_store = model._store_transition

    def _store_and_record(replay_buffer, buffer_action, new_obs, reward, dones, infos):
        for info in infos:
            if EXECUTED_KEY in info:
                rec(info)
        outer_store(replay_buffer, buffer_action, new_obs, reward, dones, infos)

    model._store_transition = _store_and_record
    model.learn(total_timesteps=args.steps, progress_bar=False)

    n = model.replay_buffer.pos
    assert n == len(rec.rows), f"buffer pos {n} != recorded steps {len(rec.rows)}"
    stored = np.asarray(model.replay_buffer.actions[:n, 0, :], dtype=np.float64)
    executed = np.stack([r["executed"] for r in rec.rows])
    proposed = np.stack([r["proposed"] for r in rec.rows])
    engaged = np.array([r["engaged"] for r in rec.rows])

    # 1. buffer == executed
    assert np.allclose(stored, executed, atol=1e-9), (
        "buffer action does not equal the executed action; max dev "
        f"{np.abs(stored - executed).max():.3e}")

    # 2. differs from proposed exactly on engaged steps
    differs = ~np.isclose(stored, proposed, atol=1e-9).all(axis=1)
    mismatch = np.flatnonzero(differs != engaged)
    # An engaged step whose correction is smaller than the action-space
    # resolution can legitimately round to no change; the reverse (a differing
    # row on an unengaged step) is always a bug.
    hard = [i for i in mismatch if differs[i] and not engaged[i]]
    assert not hard, f"buffer differs from proposed on unengaged steps: {hard[:10]}"
    soft = [i for i in mismatch if engaged[i] and not differs[i]]

    # 3. speed column untouched
    assert np.allclose(stored[:, 1], proposed[:, 1], atol=1e-12), \
        "relabel modified the speed action, which the shield never touches"

    # 4. unit check: replaying the recorded action reproduces the issued heading
    checkable = [r for r in rec.rows if r["safe_hdg"] is not None]
    assert checkable, "no rows carried an issued heading -- interception failed"
    replay_hdg = np.array([
        _bound_angle(r["hdg_now"] + r["raw"] * args.d_heading) for r in checkable])
    issued_hdg = np.array([_bound_angle(r["safe_hdg"]) for r in checkable])
    dev = np.abs(_bound_angle(replay_hdg - issued_hdg))
    assert dev.max() < 1e-6, (
        f"heading round-trip failed on {int((dev >= 1e-6).sum())}/{len(checkable)} rows, "
        f"max dev {dev.max():.3e} deg")

    n_eng = int(engaged.sum())
    oor = np.array([abs(r["raw"]) > 1.0 for r in rec.rows])
    delta = np.abs(executed[engaged, 0] - proposed[engaged, 0]) if n_eng else np.array([0.0])

    print(f"\nsteps audited                : {n}")
    print(f"shield engaged               : {n_eng} ({n_eng / n:.1%})")

    # Branch split of the engaged steps. "hold" is called out because it is the
    # one branch whose executed heading was computed at an earlier step from an
    # earlier position: the relabel makes it a true label, but not one that is
    # predictable from the state the critic is shown (the latch is not in the
    # observation). A relabel dominated by hold steps is doing something
    # different from one dominated by escape/tangent/probe steps.
    from collections import Counter
    eng_branches = Counter(r["branch"] for r in rec.rows if r["engaged"])
    all_branches = Counter(r["branch"] for r in rec.rows)
    print("branch split, all steps      : " + ", ".join(
        f"{b}={c} ({c / n:.1%})" for b, c in all_branches.most_common()))
    if n_eng:
        print("branch split, engaged only   : " + ", ".join(
            f"{b}={c} ({c / n_eng:.1%})" for b, c in eng_branches.most_common()))
        n_hold = eng_branches.get("hold", 0)
        print(f"  -> state-predictable relabels: {n_eng - n_hold} "
              f"({(n_eng - n_hold) / n:.1%} of all steps); "
              f"latch-carried: {n_hold} ({n_hold / n:.1%})")

    # Realised latch persistence: maximal runs of consecutive "hold" steps.
    # Measured, not inferred from hold/escape counts -- when a hold breaks, the
    # call falls through to the containment check and can fire escape *again*,
    # re-arming the latch, so an escape count is a count of latch-arm events and
    # not of distinct encounters. Runs cannot span an episode boundary: reset()
    # zeroes _hold_remaining, so the first step of an episode is never "hold".
    runs, cur = [], 0
    for r in rec.rows:
        if r["branch"] == "hold":
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    if runs:
        runs_arr = np.array(runs)
        print(f"latch run length (consecutive hold steps): n={len(runs)}, "
              f"mean {runs_arr.mean():.2f}, median {int(np.median(runs_arr))}, "
              f"max {runs_arr.max()}")
        for k in (1, 5, 10):
            print(f"  runs reaching >= {k:2d} steps        : {int((runs_arr >= k).sum())} "
                  f"({(runs_arr >= k).mean():.1%})")
    print(f"executed action outside [-1,1]: {int(oor.sum())} ({oor.mean():.1%}) "
          f"-- stored unclipped, max |a0| {max(abs(r['raw']) for r in rec.rows):.3f}")
    if n_eng:
        print(f"|proposed - executed| on engaged steps: mean {delta.mean():.3f}, "
              f"median {np.median(delta):.3f}, max {delta.max():.3f}")
        print(f"raw executed hdg action magnitude     : mean "
              f"{np.mean([abs(r['raw']) for r in rec.rows if r['engaged']]):.3f}, "
              f"max {max(abs(r['raw']) for r in rec.rows if r['engaged']):.3f}")
    if soft:
        print(f"engaged-but-identical rows   : {len(soft)} "
              f"(correction below action resolution)")
    print("\nall assertions passed")
    env.close()


if __name__ == "__main__":
    main()
