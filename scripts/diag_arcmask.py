"""
Static validation for the WS-A arc-mask env (``WSA_SPEC.md`` §6). No training.

Drives ``CompetitionEnvArcMask`` with a random policy and asserts the five
properties the design rests on, plus one extra:

1. **Safety property.** Every executed heading, re-tested under the same §2
   query at the same position, comes back clear -- except on steps whose
   interval set came from the beyond-window fallback, whose counts are reported
   rather than asserted. A discretisation tolerance applies: interval bounds
   come from 1-degree-spaced probe centres while ``exec_rel`` is continuous, so
   an executed heading can sit up to half a probe outside the true clear region.
   Every such case is reported with its margin; only a failure more than one
   probe step *inside* a nominally clear run is a hard failure.
2. **Identity when unconstrained.** Unlatched steps fly exactly what the policy
   asked for. This is the property the whole workstream exists to obtain.
3. **Observation invariants**, including the §5 bounds convention and the
   reset values of the previous-step keys at every episode's first step.
4. **RNG pairing.** Two runs at the same seed produce identical scenario
   sequences and identical step logs -- nothing draws from ``env.np_random``
   except the env (PLAN.md §2.4). The random policy here therefore has its own
   ``np.random.Generator``. Each rollout runs in its **own subprocess**: BlueSky
   is a process-global singleton (CLAUDE.md), so a second env instance in the
   same interpreter inherits the first's simulator state and the comparison
   would measure that leakage rather than RNG hygiene.
5. **Obs/action consistency and the one-evaluation-per-step rule** (§5's timing
   ruling): the executed relative heading lies inside the ``[arc_lo, arc_hi]``
   of the *immediately preceding* observation, and ``_get_action`` triggers no
   geometry evaluation of its own.

Extra: ``_arc_hdg_at_obs`` is asserted equal to the live heading at decision
time. No simulated time passes between ``_get_obs`` and the next ``_get_action``,
so any drift there means the cache has desynchronised from the aircraft and
every interval bound is being applied against the wrong reference.

Run (from repo root):
    python -m scripts.diag_arcmask --steps 3000 --seed 2024
"""
import argparse
import os
import pickle
import subprocess
import sys
from collections import Counter

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch

import bluesky as bs
import bluesky_gym.envs.competition_env_arcmask as arcmod
from core.actions import _bound_angle
from core.safety_filter import (
    clear_mask, containing_hull_index, inside_hull_query, _inside_set)

STEP_DEG = arcmod.ARC_STEP_DEG
FLAG_KEYS = ("arc_latched", "inside_hull", "mask_prev_flag")
# Steps whose executed heading cannot pass the clear test by construction: the
# beyond-window fallback and the shortest-way-out escape both knowingly command a
# blocked heading (there is no clear one), so check 1 cannot cover them. Their size
# is reported instead, because it is the part of the safety property left untested.
EXEMPT_REASONS = ("fallback", "no_clear", "escape", "sector_return",
                  "sector_return_impossible")
PREV_KEYS = ("mask_prev_flag", "mask_prev_delta", "prev_action_exec")


class _GeomCounter:
    """Counts calls to the module-level geometry functions, wherever they come from.

    The env keeps its own ``_arc_mask_calls``/``_arc_fan_calls``, but those only
    increment on the paths that were written to increment them. Patching the
    module symbols catches a stray geometry call from anywhere, which is the
    thing check 5 is actually claiming does not happen.
    """

    NAMES = ("clear_mask", "intervals_from_mask", "fallback_heading_search",
             "first_hazard_distance", "containing_hull_index", "inside_hull_query",
             "traffic_blocked_mask", "traffic_fan_separation", "graded_yield_intervals")

    def __init__(self):
        self.counts = Counter()
        self._originals = {}

    def __enter__(self):
        for name in self.NAMES:
            original = getattr(arcmod, name)
            self._originals[name] = original

            def wrapped(*a, _n=name, _f=original, **kw):
                self.counts[_n] += 1
                return _f(*a, **kw)

            setattr(arcmod, name, wrapped)
        return self

    def __exit__(self, *exc):
        for name, original in self._originals.items():
            setattr(arcmod, name, original)

    def total(self):
        return sum(self.counts.values())


def run(seed, steps, policy_path=None, verbose=True, tag="arcmask_shaped",
        action_frequency=10, shield_margin_nm=None):
    """One instrumented rollout. Returns (records, log_signature, counters).

    Every record separates the two halves of a step, because they describe
    different moments and conflating them silently invalidates check 1: the
    ``obs_*`` fields come from the observation the action *consumed* (the
    previous step's, at the position the mask was evaluated at), while the
    ``act_*`` fields come from the ``_get_action`` that consumed it. No
    simulated time passes between those two, which is exactly why the safety
    re-test may use the observation's position.
    """
    from scripts.train_competition_sa import make_raw_env
    from scripts.policy_loader import restrict_obs_to_policy

    env = make_raw_env(tag, seed, action_frequency=action_frequency,
                       shield_margin_nm=shield_margin_nm)
    # Dedicated generator: drawing actions from env.np_random would desynchronise
    # the scenario stream and silently destroy check 4 (PLAN.md §2.4).
    rng = np.random.default_rng(seed)
    model = None
    if policy_path is not None:
        from stable_baselines3 import SAC
        model = SAC.load(policy_path, device="cpu")

    records, signature = [], []
    obs_rec, act_rec = {}, {}
    _episode_outside_total = 0.0

    raw_get_obs, raw_get_action = env._get_obs, env._get_action

    with _GeomCounter() as geom:
        def get_obs(ac_id):
            before_mask, before_fan = env._arc_mask_calls, env._arc_fan_calls
            before_tfan = env._arc_traffic_fan_calls
            out = raw_get_obs(ac_id)
            if env._arc_geom is None:
                # The parent reset's internal _get_obs, before the new scenario's
                # geometry exists. That observation is discarded by the env's own
                # two-phase reset and must not be instrumented or counted.
                return out
            idx = bs.traf.id2idx(ac_id)
            obs_rec.clear()
            obs_rec.update(
                obs_mask_delta=env._arc_mask_calls - before_mask,
                obs_fan_delta=env._arc_fan_calls - before_fan,
                # WSA_SPEC §2c.6 / TRAFFIC_STAGE2 item 1: counted separately from the
                # static fan, and expected to be 1 on the traffic tag and 0 on the
                # static one -- so a fan that silently stopped being computed shows up
                # here rather than as an unexplained training regression.
                obs_traffic_fan_delta=env._arc_traffic_fan_calls - before_tfan,
                traffic_fan_on=bool(env.traffic_mask),
                own_nm=env._own_nm(idx),
                speed=float(bs.traf.tas[idx]),
                # THREEARM/GEOM_POHULL: on per-obstacle geometry this is the whole
                # containing set, not a single index -- every inside-mode rule is a
                # set rule there. Cluster geometry still returns None-or-int.
                inside=inside_hull_query(env._own_nm(idx), env._arc_geom),
                hdg_at_obs=env._arc_hdg_at_obs,
                depth=_hull_depth(env._own_nm(idx), env._arc_geom,
                                  inside_hull_query(env._own_nm(idx), env._arc_geom)),
                arc_lo=float(out["arc_lo"][0]),
                arc_hi=float(out["arc_hi"][0]),
                arc_latched=float(out["arc_latched"][0]),
                reason=env._arc_reason,
                # Reference, not a copy: the geometry object is rebuilt once per
                # episode and is exactly what this mask was evaluated against.
                geom=env._arc_geom,
                drift=_bound_angle(env._arc_hdg_at_obs - env._goal_bearing(idx)),
                obs=out)
            return out

        def get_action(ac_id, action):
            before = geom.total()
            idx = bs.traf.id2idx(ac_id)
            hdg_now = float(bs.traf.hdg[idx])
            raw_get_action(ac_id, action)
            act_rec.clear()
            act_rec.update(
                action_geom_calls=geom.total() - before,
                hdg_now=hdg_now,
                intended=_bound_angle(hdg_now + float(action[0]) * env.d_heading),
                exec_hdg=env._last_exec_hdg,
                latched=bool(env._last_mask_latched),
                signed=float(env._last_mask_delta_signed))

        env._get_obs, env._get_action = get_obs, get_action

        def reset_record(o):
            r = dict(o)
            r.update(episode_step=0, exec_hdg=None, latched=False, depth=o.get("depth"),
                     action_geom_calls=0, is_reset=True)
            return r

        try:
            obs, _ = env.reset(seed=seed)
            signature.append(_scenario_signature(env))
            records.append(reset_record(obs_rec))
            episode_step = 0
            for _ in range(steps):
                if model is None:
                    action = rng.uniform(-1.0, 1.0, size=2)
                else:
                    # Stochastic: a deterministic policy explores a narrow slice of
                    # the state space, and the exempt regimes are exactly the tail.
                    # Sampling draws from torch's RNG, never env.np_random.
                    # `outside_sector` post-dates the only trained arc-mask model;
                    # without this filter --policy is a hard KeyError. See
                    # policy_loader.restrict_obs_to_policy.
                    action, _ = model.predict(restrict_obs_to_policy(obs, model),
                                              deterministic=False)
                    action = np.asarray(action, dtype=np.float64).ravel()
                decision = dict(obs_rec)          # the obs this action will consume
                obs, reward, terminated, truncated, _ = env.step(action)
                episode_step += 1
                rec = dict(act_rec)
                rec.update(
                    episode_step=episode_step, is_reset=False,
                    obs=obs,
                    obs_mask_delta=obs_rec["obs_mask_delta"],
                    obs_fan_delta=obs_rec["obs_fan_delta"],
                    # Decision-time geometry and position -- NOT the post-step ones.
                    own_nm=decision["own_nm"], speed=decision["speed"],
                    inside=decision["inside"], hdg_at_obs=decision["hdg_at_obs"],
                    reason=decision["reason"], geom=decision["geom"],
                    depth=decision["depth"],
                    drift=decision["drift"],
                    arc=(decision["arc_lo"], decision["arc_hi"], decision["arc_latched"]))
                records.append(rec)
                signature.append((round(float(rec["exec_hdg"] or 0.0), 9),
                                  round(float(reward), 9)))
                if terminated or truncated:
                    _episode_outside_total += float(
                        env.metrics[env.agent]["time_outside_sector"])
                    obs, _ = env.reset()
                    signature.append(_scenario_signature(env))
                    records.append(reset_record(obs_rec))
                    episode_step = 0
        finally:
            env._get_obs, env._get_action = raw_get_obs, raw_get_action
            counters = dict(
                outside_s=_episode_outside_total, latched=env._arc_latched_steps,
                steps=env._arc_steps,
                vanish=env._arc_vanish_count, flips=env._arc_relatch_flips,
                fallback=env._arc_fallback_steps, no_clear=env._arc_no_clear_steps,
                escape=env._arc_escape_steps, sector_return=env._arc_sector_return_steps,
                sector_impossible=env._arc_sector_impossible_steps,
                traffic_yield=env._arc_traffic_yield_steps,
                traffic_miss=env._traffic_mask_miss,
                traffic_calls=env._arc_traffic_calls,
                # THREEARM Arm B / GEOM_POHULL.md counters.
                tier_sum=env._arc_tier_sum, tier_count=env._arc_tier_count,
                release=env._arc_release_steps,
                inside_steps=env._arc_inside_steps,
                multi_hull=env._arc_multi_hull_steps)
            env.close()
    return records, signature, counters


def _hull_depth(own_nm, geometry, inside_hull):
    """Distance from an interior point to the containing hull boundary it is deepest in.

    Per-obstacle geometry can put the point inside several hulls at once
    (GEOM_POHULL.md), in which case this reports the **deepest** containment --
    the "containing hull" the pin designates. With one containing hull the two
    forms coincide, which keeps the cluster arms' printed depths unchanged.
    """
    inside = _inside_set(inside_hull)
    if not inside:
        return None
    own = np.asarray(own_nm, dtype=np.float64)
    depths = []
    for idx in inside:
        normals, offsets = geometry["hulls"][idx]
        depths.append(float(np.min(offsets - normals @ own)))
    return max(depths)


def check_escape_recovery(records):
    """Does the shortest-way-out recovery actually reduce depth, and does it end?

    Reported rather than asserted step-by-step: turn rate is ~1.75 deg/s, so an
    aircraft pointed the wrong way keeps going deeper for a few decisions while it
    swings round. The property that matters is per *run*: depth at the end below
    depth at the start, and the run terminating.
    """
    runs, cur = [], []
    for r in records:
        if not r["is_reset"] and r["reason"] == "escape":
            cur.append(r)
        elif cur:
            runs.append(cur); cur = []
    if cur:
        runs.append(cur)
    if not runs:
        print("  [+] escape recovery: never entered in this rollout")
        return
    lens = [len(run) for run in runs]
    deltas = [(run[-1]["depth"] - run[0]["depth"])
              for run in runs if run[0]["depth"] is not None and run[-1]["depth"] is not None]
    shallower = sum(1 for d in deltas if d < 0)
    print(f"  [+] escape recovery: {len(runs)} runs, lengths {sorted(lens, reverse=True)[:8]}, "
          f"max depth {max(r['depth'] for run in runs for r in run if r['depth'] is not None):.2f} NM")
    print(f"      depth change over a run: {shallower}/{len(deltas)} end shallower than they "
          f"started; mean {np.mean(deltas):+.2f} NM, worst {max(deltas):+.2f} NM")


def _scenario_signature(env):
    """A cheap fingerprint of the drawn scenario, for the pairing check."""
    obstacles = tuple(tuple(map(tuple, o.vertices)) for o in env.scenario.obstacles)
    return (round(env.goal_lat, 9), round(env.goal_lon, 9),
            tuple(tuple(v) for v in env.scenario.sector), obstacles)


# ------------------------------------------------------------------- checks
def check_safety_property(records):
    soft, hard = [], []
    for i, r in enumerate(records):
        if r["is_reset"] or r["reason"] in EXEMPT_REASONS:
            continue
        ok = clear_mask(r["own_nm"], r["exec_hdg"], r["speed"], 0.0, STEP_DEG,
                        r["geom"], r["inside"])[0]
        if ok:
            continue
        rel = _bound_angle(r["exec_hdg"] - r["hdg_at_obs"])
        lo, hi = _denorm_arc(r)
        margin = min(rel - lo, hi - rel) if lo <= rel <= hi else -1.0
        (hard if margin > STEP_DEG else soft).append((i, rel, lo, hi, margin))
    exempt = [r for r in records
              if not r["is_reset"] and r["reason"] in EXEMPT_REASONS]
    n_steps = sum(1 for r in records if not r["is_reset"])
    n_fb = sum(1 for r in exempt if r["reason"] == "fallback")
    n_nc = sum(1 for r in exempt if r["reason"] == "no_clear")
    n_es = sum(1 for r in exempt if r["reason"] == "escape")
    n_sr = sum(1 for r in exempt if r["reason"] == "sector_return")
    frac = len(exempt) / max(n_steps, 1)
    print(f"  [1] safety property: {n_steps} steps, of which {len(exempt)} ({frac:.2%}) are "
          f"STRUCTURALLY EXEMPT under §2's fallback rule "
          f"({n_fb} fallback, {n_nc} no-clear, {n_es} escape, {n_sr} sector-return) "
          f"and are not tested")
    print(f"      on the remaining {n_steps - len(exempt)}: {len(soft)} within one probe step "
          f"of a bound (discretisation, reported), {len(hard)} hard failures")
    for i, rel, lo, hi, m in soft[:5]:
        print(f"        soft step {i}: rel={rel:.3f} in [{lo:.1f}, {hi:.1f}], margin {m:.3f} deg")
    for i, rel, lo, hi, m in hard[:5]:
        print(f"        HARD step {i}: rel={rel:.3f} in [{lo:.1f}, {hi:.1f}], margin {m:.3f} deg")
    assert not hard, (f"{len(hard)} executed headings are blocked by more than one probe "
                      f"step inside a nominally clear run")


def _denorm_arc(rec):
    """Back to signed degrees relative to the decision heading, from rel-goal/180."""
    lo, hi, _ = rec["arc"]
    drift = rec["drift"]
    return lo * 180.0 - drift, hi * 180.0 - drift


def check_identity_when_unconstrained(records):
    worst, n = 0.0, 0
    for r in records:
        if r["is_reset"] or r["latched"]:
            continue
        n += 1
        worst = max(worst, abs(_bound_angle(r["exec_hdg"] - r["intended"])))
    print(f"  [2] identity when unconstrained: {n} unlatched steps, "
          f"max |exec - intended| = {worst:.3e} deg")
    assert worst < 1e-9, f"unlatched step deviates by {worst} deg"


def check_obs_invariants(records):
    n_deg = 0
    for i, r in enumerate(records):
        obs = r["obs"]
        for k, v in obs.items():
            v = np.asarray(v, dtype=np.float64)
            assert np.all(np.isfinite(v)), f"step {i}: non-finite in {k!r}: {v}"
        fan = np.asarray(obs["clearance_fan"])
        assert np.all((fan >= 0.0) & (fan <= 1.0)), f"step {i}: clearance_fan out of [0,1]: {fan}"
        if "traffic_fan" in obs:
            tfan = np.asarray(obs["traffic_fan"])
            assert tfan.shape == fan.shape, f"step {i}: traffic_fan shape {tfan.shape}"
            assert np.all((tfan >= 0.0) & (tfan <= 1.0)), \
                f"step {i}: traffic_fan out of [0,1]: {tfan}"
        for k in FLAG_KEYS:
            val = float(np.asarray(obs[k]).ravel()[0])
            assert val in (0.0, 1.0), f"step {i}: {k} = {val} not a flag"
        lo, hi = float(obs["arc_lo"][0]), float(obs["arc_hi"][0])
        assert lo <= hi, f"step {i}: arc_lo {lo} > arc_hi {hi}"
        width = (hi - lo) * 180.0
        assert width <= 90.0 + 1e-9, f"step {i}: arc width {width} deg exceeds the window"
        if float(obs["arc_latched"][0]) == 1.0:
            if width <= 1e-9:
                n_deg += 1        # degenerate fallback interval, permitted by §5
            else:
                assert width > 0.0, f"step {i}: latched interval has non-positive width"
        if r["episode_step"] == 0:
            for k in PREV_KEYS:
                v = np.asarray(obs[k], dtype=np.float64)
                assert np.allclose(v, 0.0), f"episode step 0: {k} = {v}, expected reset value"
    print(f"  [3] obs invariants: {len(records)} steps clean; {n_deg} latched steps on a "
          f"degenerate (fallback) interval")


def check_obs_action_consistency(records):
    bad_geom = [i for i, r in enumerate(records) if r.get("action_geom_calls", 0) != 0]
    bad_obs = [i for i, r in enumerate(records)
               if r.get("obs_mask_delta") != 1 or r.get("obs_fan_delta") != 1
               or r.get("obs_traffic_fan_delta", 0) != int(r.get("traffic_fan_on", False))]
    outside = []
    for i, r in enumerate(records):
        if r["is_reset"] or not r["latched"]:
            continue
        rel = _bound_angle(r["exec_hdg"] - r["hdg_at_obs"])
        lo, hi = _denorm_arc(r)
        if not (lo - 1e-6 <= rel <= hi + 1e-6):
            outside.append((i, rel, lo, hi))
    print(f"  [5] obs/action consistency: {len(bad_geom)} steps with geometry in _get_action, "
          f"{len(bad_obs)} steps not at exactly one mask + one fan (+ one traffic "
          f"fan, traffic tag only) evaluation, "
          f"{len(outside)} executed headings outside the reported arc")
    for i, rel, lo, hi in outside[:5]:
        print(f"        step {i}: rel={rel:.4f} outside [{lo:.4f}, {hi:.4f}]")
    assert not bad_geom, f"_get_action issued geometry queries on {len(bad_geom)} steps"
    assert not bad_obs, f"{len(bad_obs)} steps deviate from one geometry evaluation per step"
    assert not outside, f"{len(outside)} executed headings fall outside the observed arc"


def check_hdg_cache(records):
    worst = max((abs(_bound_angle(r["hdg_now"] - r["hdg_at_obs"]))
                 for r in records if not r["is_reset"]), default=0.0)
    print(f"  [+] cache sync: max |hdg_at_decision - hdg_at_obs| = {worst:.3e} deg")
    assert worst < 1e-9, ("the interval cache is being applied against a different heading "
                          f"than it was computed at (drift {worst} deg)")


def _subprocess_signature(args, tag):
    """One rollout in a fresh interpreter, so BlueSky's globals start clean."""
    path = os.path.join(REPO_ROOT, f".diag_arcmask_sig_{tag}.pkl")
    cmd = [sys.executable, "-m", "scripts.diag_arcmask", "--steps", str(args.steps),
           "--seed", str(args.seed), "--env", args.env, "--dump-signature", path,
           "--action-frequency", str(args.action_frequency)]
    if args.shield_margin_nm is not None:
        cmd += ["--shield-margin-nm", str(args.shield_margin_nm)]
    if args.policy:
        cmd += ["--policy", args.policy]
    subprocess.run(cmd, cwd=REPO_ROOT, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        with open(path, "rb") as fh:
            return pickle.load(fh)
    finally:
        os.remove(path)


def check_sector_return(records, counters):
    """§2b.4: `sector_return_impossible` is a bug, not a geometry case -- assert it.

    Also reports whether the recovery actually reduces the excursion, the sector-side
    twin of check_escape_recovery.
    """
    imp = counters["sector_impossible"]
    runs, cur = [], []
    for r in records:
        if not r["is_reset"] and r["reason"] == "sector_return":
            cur.append(r)
        elif cur:
            runs.append(cur); cur = []
    if cur:
        runs.append(cur)
    if not runs:
        print(f"  [+] sector return: never entered in this rollout "
              f"(sector_return_impossible = {imp})")
    else:
        lens = [len(x) for x in runs]
        print(f"  [+] sector return: {len(runs)} runs, lengths {sorted(lens, reverse=True)[:8]}, "
              f"sector_return_impossible = {imp}")
    assert imp == 0, (f"sector_return_impossible fired {imp} times; §2b.4 pins the entry cone "
                      f"as structurally nonempty, so this is a bug, not a geometry case")


def check_pairing(sig_a, sig_b):
    same_len = len(sig_a) == len(sig_b)
    first = next((i for i, (x, y) in enumerate(zip(sig_a, sig_b)) if x != y), None)
    print(f"  [4] pairing: {len(sig_a)} vs {len(sig_b)} log entries, "
          f"first divergence at {first}")
    assert same_len, "the two runs produced different-length logs"
    assert first is None, f"runs diverge at log entry {first}"


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--env", default="arcmask_shaped",
                   choices=["arcmask_shaped", "arcmask_traffic", "arcmask_pohull",
                            "arcmask_pohull_geo",
                            "arcmask_gyield", "arcmask_pgy"],
                   help="which arc-mask tag to validate. The §6 checks are written "
                        "against the static mask and hold unchanged with WSA_SPEC "
                        "§2c's traffic mask on: traffic only ever removes headings "
                        "from the clear set, and a §2c.4 yield restores the "
                        "static-only intervals, so every executed heading is still "
                        "static-clear.")
    p.add_argument("--seed", type=int, default=2024,
                   help="dev seed; seed 42 is the scored eval set and is never used here")
    p.add_argument("--policy", default=None,
                   help="path to a saved SAC model on this obs space (no .zip). The "
                        "exempt regimes -- fallback and no-clear -- are policy-driven "
                        "tail states a random policy barely visits, so validating with "
                        "one understates how much of the safety property is untested. "
                        "WSA_SPEC §6 says no trained policy exists for this obs space; "
                        "that was true when written and is not now.")
    p.add_argument("--action-frequency", type=int, default=10,
                   help="decision interval in simulated seconds. Nothing in the mask "
                        "machinery is af-dependent except call cadence, so the §6 "
                        "assertions must pass unchanged at any value -- a failure "
                        "here is plumbing, not design (AF20_COMMITMENT_TEST.md).")
    p.add_argument("--shield-margin-nm", type=float, default=None,
                   help="pin the hull buffer instead of letting the parent auto-size "
                        "it from action_frequency. Pass the same value the training "
                        "run pins.")
    p.add_argument("--skip-pairing", action="store_true",
                   help="skip check 4, which needs two further rollouts")
    p.add_argument("--dump-signature", default=None,
                   help=argparse.SUPPRESS)   # internal: check 4's subprocess mode
    args = p.parse_args()

    if args.dump_signature:
        _, signature, _ = run(args.seed, args.steps, args.policy, tag=args.env,
                              action_frequency=args.action_frequency,
                              shield_margin_nm=args.shield_margin_nm)
        with open(args.dump_signature, "wb") as fh:
            pickle.dump(signature, fh)
        return

    torch.set_num_threads(1)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print(f"WS-A arc-mask static validation -- {args.env}, {args.steps} steps, "
          f"seed {args.seed}, action_frequency={args.action_frequency}, "
          f"shield_margin_nm={args.shield_margin_nm if args.shield_margin_nm is not None else 'auto'}\n")
    records, sig_a, counters = run(args.seed, args.steps, args.policy, tag=args.env,
                                   action_frequency=args.action_frequency,
                                   shield_margin_nm=args.shield_margin_nm)

    check_safety_property(records)
    check_identity_when_unconstrained(records)
    check_obs_invariants(records)
    check_obs_action_consistency(records)
    check_hdg_cache(records)
    check_escape_recovery(records)
    check_sector_return(records, counters)

    if args.skip_pairing:
        print("  [4] pairing: skipped (--skip-pairing)")
    else:
        check_pairing(_subprocess_signature(args, 0), _subprocess_signature(args, 1))

    steps = max(counters["steps"], 1)
    print("\nreported, not asserted:")
    print(f"  latched fraction   {counters['latched'] / steps:.4f} "
          f"({counters['latched']}/{steps})")
    print(f"  vanish events      {counters['vanish']}")
    print(f"  relatch flips      {counters['flips']}")
    print(f"  fallback steps     {counters['fallback']}")
    print(f"  no-clear steps     {counters['no_clear']}")
    print(f"  escape steps       {counters['escape']}")
    print(f"  sector-return steps {counters['sector_return']}")
    # WSA_SPEC §2c. Zero across the board on the static tag, which is the point:
    # `arcmask_shaped` must be unchanged by the traffic code being present.
    print(f"  traffic evaluations {counters['traffic_calls']}")
    print(f"  traffic yields     {counters['traffic_yield']}")
    print(f"  traffic mask miss  {counters['traffic_miss']}")
    # THREEARM Arm B. `tier_count` averages over numeric-tier decisions only -- a
    # full release has no D_t and a sentinel would corrupt the mean; `release`
    # carries that information separately. On the all-or-nothing arms every yield
    # is a release, so tier_count is 0 and release == traffic_yield by construction.
    tier_mean = (counters["tier_sum"] / counters["tier_count"]
                 if counters["tier_count"] else float("nan"))
    print(f"  graded tiers taken {counters['tier_count']} (mean D_t {tier_mean:.3f} NM)")
    print(f"  full releases      {counters['release']}")
    # GEOM_POHULL.md's multi_hull_inside_frac, over all decision steps.
    print(f"  inside >=1 hull    {counters['inside_steps']} "
          f"({counters['inside_steps'] / steps:.4f})")
    print(f"  multi_hull_inside_frac {counters['multi_hull'] / steps:.4f} "
          f"({counters['multi_hull']}/{steps})")
    print(f"  time_outside_sector {counters['outside_s']:.1f} aircraft-s over completed episodes")
    print(f"  policy             {args.policy or 'random (dedicated Generator)'}")
    print("\nall assertions passed")


if __name__ == "__main__":
    main()
