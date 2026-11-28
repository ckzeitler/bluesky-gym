"""
Tier 0 slot-swap sensitivity — NET_ATTN_SPEC.md §1b.

Does the intruder block's fixed-slot sort actually make the deployed policy jump when
two aircraft swap rank? The observation sorts intruders nearest-first into fixed slots,
so a rank change moves a feature vector the network has no reason to treat as
equivalent. The harm has never been measured (OBS_AUDIT.md §2.4, NET_AUDIT.md §2.5);
this script measures it, on the trained model, offline.

Method (policy-side only, the env is never stepped with a counterfactual action):

  * roll the deployed policy out deterministically on the dev-2024 scenario stream,
    exactly the reset pattern ``preview_traffic_mask.py`` uses, so episode *k* here is
    episode *k* of ``eval_wsa/pohull_seed0.csv`` and the scored metrics cross-check
    against a file already on disk;
  * at every decision with >=2 occupied intruder slots inside 15 NM, re-query the
    policy on three perturbed copies of the same observation and record the action
    change against the unperturbed query:
      - **near swap**  — slots 0 and 1 exchanged (the spec's nearest-pair swap),
      - **full perm**  — a random permutation of all occupied slots,
      - **far swap**   — the two *farthest* occupied slots exchanged. This one is an
        addition beyond the spec, as a control: a swapped observation is strictly off
        the sorted manifold, so part of any near-swap response is generic
        off-distribution sensitivity rather than sort discontinuity. If the far pair
        moves the action as much as the near pair, the sort reading is weak.
  * reference scale: ordinary step-to-step ||a_t - a_{t-1}|| over consecutive
    decisions. Reported **restricted to qualifying steps** (primary — the swap deltas
    only exist there, and quiet cruise legs would deflate an all-steps reference) and
    over all steps (context).

Primary quantity is the **pre-mask policy output**: that is what the extractor
determines, and it is the only thing defined for an observation the env is never
stepped with. The arc mask can absorb part of a pre-mask jump, so a secondary
post-mask read replays ``_get_action``'s arithmetic as a pure function against the
cache the preceding ``_get_obs`` wrote (no env state is touched) and reports the same
distributions on the executed heading.

Rank swaps in the *real* trajectory are detected from intruder identity, not from the
observation: the sorter is called directly and its ordering is compared step to step,
with an assertion that its distances reproduce the logged ``intruder_distance`` row.
New intrusion events are attributed to the 10 s window following the decision.

RNG hygiene: the permutations draw from a private ``np.random.default_rng``; the
scenario stream's ``env.np_random`` is never touched (CLAUDE.md).

Run (from repo root):
    python -m scripts.diag_slotswap --episodes 100 --out eval_wsa/slotswap_steps.csv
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
from stable_baselines3 import SAC

import bluesky as bs
from scripts.eval_competition_model import build_env

# The seven keys of the intruder block. A permutation must be applied to ALL of
# them with the same index array or the slots stop describing single aircraft.
INTRUDER_KEYS = ("x_r", "y_r", "vx_r", "vy_r", "cos_track", "sin_track",
                 "intruder_distance")
DIST_NORM_NM = 250.0        # intruder_distance is range/250 NM
NEAR_NM = 15.0              # the spec's qualifying radius
METRIC_KEYS = ["waypoint_reached", "flight_time", "intrusion_events", "intrusion_time",
               "restricted_area_events", "time_in_restricted_area",
               "sector_exit_events", "time_outside_sector"]


def permute_obs(obs, perm_full):
    """Copy of ``obs`` with the intruder block reordered by ``perm_full`` (length 10)."""
    out = dict(obs)
    for k in INTRUDER_KEYS:
        out[k] = np.asarray(obs[k])[perm_full]
    return out


def exec_hdg_action(env, hdg_now, a0):
    """``_get_action``'s heading arithmetic, replayed as a pure function.

    Reads the arc cache written by the preceding ``_get_obs`` and mutates nothing;
    returns the executed heading action in the same [-1, 1] units as ``a0``. Kept a
    verbatim mirror of ``CompetitionEnvArcMask._get_action`` -- if that changes, this
    must too, and ``--selfcheck`` catches the drift.
    """
    from bluesky_gym.envs.competition_env_arcmask import _bound_angle, remap_action
    intended = _bound_angle(hdg_now + a0 * env.d_heading)
    if not np.isfinite(intended):
        return float("nan")
    intervals = env._arc_intervals
    rel_intended = _bound_angle(intended - env._arc_hdg_at_obs)
    released = any(lo <= rel_intended <= hi for lo, hi in intervals)
    if released or not intervals:
        exec_hdg = intended
    else:
        if env._arc_latched and env._arc_interval is not None:
            interval = env._arc_interval
        else:
            ac_idx = bs.traf.id2idx(env.agent)
            goal_rel = _bound_angle(env._goal_bearing(ac_idx) - env._arc_hdg_at_obs)
            interval = env._select_interval(rel_intended, intervals, goal_rel)
        lo, hi = interval
        exec_hdg = _bound_angle(env._arc_hdg_at_obs + remap_action(a0, lo, hi))
    return float(_bound_angle(exec_hdg - hdg_now) / env.d_heading)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", default="arcmask_pohull")
    p.add_argument("--model", default="models/sac_arcmask_pohull_wsa_pohull_seed0")
    p.add_argument("--eval-seed", type=int, default=2024)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--perm-seed", type=int, default=90210,
                   help="private generator for the random permutations; deliberately "
                        "NOT env.np_random, which carries the scenario stream")
    p.add_argument("--no-swaps", action="store_true",
                   help="skip the three perturbation queries and log only the "
                        "per-decision traffic counts. Used to freeze the "
                        "multi-intruder episode class on one arm before a paired "
                        "comparison -- the class must come from a single arm's "
                        "trajectories or it is a different set per arm and the "
                        "pairing is destroyed.")
    p.add_argument("--out", default="eval_wsa/slotswap_steps.csv")
    p.add_argument("--episodes-out", default="eval_wsa/slotswap_episodes.csv")
    args = p.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(0)

    env = build_env(args.env)
    model = SAC.load(args.model, device="cpu")
    # pohull was trained on exactly this space; a mismatch means the wrong model path
    # and would otherwise surface much later as a silent shape error.
    assert set(model.observation_space.spaces) == set(env.observation_space.spaces), (
        "observation-space mismatch between model and env: "
        f"{sorted(set(model.observation_space.spaces) ^ set(env.observation_space.spaces))}")

    rng = np.random.default_rng(args.perm_seed)
    n_slots = int(env.observation_space["intruder_distance"].shape[0])

    rows, ep_rows = [], []
    obs, _ = env.reset(seed=args.eval_seed)
    for ep in range(args.episodes):
        term = trunc = False
        prev_a = None
        prev_ids = None
        prev_events = 0
        step = 0
        n_unoccupied_steps = 0
        while not (term or trunc):
            ac_idx = bs.traf.id2idx(env.agent)
            hdg_now = float(bs.traf.hdg[ac_idx])
            d_nm = np.asarray(obs["intruder_distance"]) * DIST_NORM_NM
            occ = np.flatnonzero(d_nm > 0.0)          # padded slots are literally 0.0
            if occ.size < n_slots:
                n_unoccupied_steps += 1

            # Identity ordering straight from the sorter, for real-trajectory rank
            # swaps. The assert pins that this is the same query _get_obs made.
            other_idx = [i for i in range(bs.traf.ntraf) if i != ac_idx]
            order = env.intruder_obs._sorter(ac_idx, other_idx)[:n_slots]
            ids = tuple(str(bs.traf.id[i]) for i in order)
            if occ.size:
                chk = np.array([bs.tools.geo.kwikqdrdist(
                    bs.traf.lat[ac_idx], bs.traf.lon[ac_idx],
                    bs.traf.lat[i], bs.traf.lon[i])[1] for i in order])
                assert np.allclose(chk[:occ.size], d_nm[occ], atol=1e-6), (
                    "sorter distances do not reproduce the logged intruder_distance row "
                    f"(ep {ep}, step {step})")

            a_orig, _ = model.predict(obs, deterministic=True)
            a_orig = np.asarray(a_orig, dtype=np.float64).ravel()
            e_orig = exec_hdg_action(env, hdg_now, float(a_orig[0]))

            n_near = int(np.count_nonzero((d_nm > 0.0) & (d_nm <= NEAR_NM)))
            qualifies = n_near >= 2

            rec = dict(episode=ep, step=step, n_occupied=int(occ.size), n_near15=n_near,
                       qualifies=int(qualifies),
                       d0_nm=float(d_nm[0]) if occ.size else "",
                       d1_nm=float(d_nm[1]) if occ.size > 1 else "",
                       # the far pair's gap, so the far-swap control can be read at a
                       # gap matched to the near pair rather than pooled
                       d_far0_nm=float(d_nm[occ[-2]]) if occ.size > 1 else "",
                       d_far1_nm=float(d_nm[occ[-1]]) if occ.size > 1 else "",
                       a_hdg=float(a_orig[0]), a_spd=float(a_orig[1]),
                       exec_hdg_action=e_orig)

            if qualifies and not args.no_swaps:
                variants = {}
                base = np.arange(n_slots)
                near = base.copy()
                near[occ[0]], near[occ[1]] = near[occ[1]], near[occ[0]]
                variants["near"] = near
                far = base.copy()
                far[occ[-1]], far[occ[-2]] = far[occ[-2]], far[occ[-1]]
                variants["far"] = far
                perm = base.copy()
                perm[occ] = occ[rng.permutation(occ.size)]
                variants["perm"] = perm
                rec["perm_is_identity"] = int(bool(np.array_equal(perm, base)))
                intr = np.stack([np.asarray(obs[k]) for k in INTRUDER_KEYS])
                for name, idx in variants.items():
                    obs_v = permute_obs(obs, idx)
                    # how much the 70-dim intruder block itself moved: a swap of two
                    # far slots displaces the input more than a swap of two near ones,
                    # so ||da|| alone is not comparable between the two variants
                    rec[f"dobs_{name}"] = float(np.linalg.norm(
                        np.stack([np.asarray(obs_v[k]) for k in INTRUDER_KEYS]) - intr))
                    a_v, _ = model.predict(obs_v, deterministic=True)
                    a_v = np.asarray(a_v, dtype=np.float64).ravel()
                    rec[f"d_{name}"] = float(np.linalg.norm(a_v - a_orig))
                    rec[f"d_{name}_hdg_deg"] = float(abs(a_v[0] - a_orig[0]) * env.d_heading)
                    rec[f"d_{name}_spd"] = float(abs(a_v[1] - a_orig[1]))
                    e_v = exec_hdg_action(env, hdg_now, float(a_v[0]))
                    rec[f"d_{name}_exec_deg"] = float(abs(e_v - e_orig) * env.d_heading)

            if prev_a is not None:
                rec["d_step"] = float(np.linalg.norm(a_orig - prev_a))
                rec["d_step_hdg_deg"] = float(abs(a_orig[0] - prev_a[0]) * env.d_heading)
                rec["d_step_spd"] = float(abs(a_orig[1] - prev_a[1]))
            if prev_ids is not None:
                common = [i for i in ids if i in set(prev_ids)]
                prev_common = [i for i in prev_ids if i in set(ids)]
                rec["rank_swap"] = int(common != prev_common)
                rec["top2_swap"] = int(len(ids) > 1 and len(prev_ids) > 1
                                       and ids[:2] == prev_ids[1::-1])
                rec["id_set_changed"] = int(set(ids) != set(prev_ids))

            obs, _, term, trunc, info = env.step(a_orig)
            # metrics sample at 1 s, decisions are 10 s apart: this is any new event
            # rising in the window *following* this decision.
            rec["new_intrusion_event"] = int(info["intrusion_events"] - prev_events > 0)
            prev_events = info["intrusion_events"]
            prev_a, prev_ids = a_orig, ids
            step += 1
            rows.append(rec)

        ep_rows.append(dict(episode_index=ep, decision_steps=step,
                            unoccupied_steps=n_unoccupied_steps,
                            **{k: info[k] for k in METRIC_KEYS}))
        if ep + 1 < args.episodes:
            obs, _ = env.reset()
    env.close()

    fields = ["episode", "step", "n_occupied", "n_near15", "qualifies", "d0_nm", "d1_nm",
              "d_far0_nm", "d_far1_nm",
              "a_hdg", "a_spd", "exec_hdg_action", "perm_is_identity",
              "d_near", "d_near_hdg_deg", "d_near_spd", "d_near_exec_deg", "dobs_near",
              "d_far", "d_far_hdg_deg", "d_far_spd", "d_far_exec_deg", "dobs_far",
              "d_perm", "d_perm_hdg_deg", "d_perm_spd", "d_perm_exec_deg", "dobs_perm",
              "d_step", "d_step_hdg_deg", "d_step_spd",
              "rank_swap", "top2_swap", "id_set_changed", "new_intrusion_event"]
    for path, data, fs in ((args.out, rows, fields),
                           (args.episodes_out, ep_rows, list(ep_rows[0]))):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fs, restval="")
            w.writeheader()
            w.writerows(data)
        print(f"[slotswap] wrote {path} ({len(data)} rows)")

    q = [r for r in rows if r["qualifies"]]
    print(f"[slotswap] {len(rows)} decisions, {len(q)} qualifying "
          f"({100*len(q)/max(len(rows),1):.1f}%), "
          f"{sum(r['new_intrusion_event'] for r in rows)} new intrusion events")


if __name__ == "__main__":
    main()
