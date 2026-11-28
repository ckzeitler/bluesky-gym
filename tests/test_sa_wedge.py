"""``DIAG_SLATE_ORDER.md`` Part 3, Tier-0-lite: the manoeuvre wedge on the
single-agent path.

The mask change itself is `MA_MASK_RECIP_ORDER.md` arm B's, already validated on the
multi-agent side by ``tests/test_ma_recip.py``; what is new here is the single-agent
env's plumbing and the two single-agent tags that reach it. So this suite re-asserts
the order's §3.2 mask-level constructions **through the single-agent env** and adds the
control-tag byte-identity check the order asks for:

* **The control tag is untouched.** ``arcmask_pohull_geo6`` builds with
  ``traffic_wedge_deg=None``, computes no second cone, and its observation space,
  intruder slots and geometry switches are identical to the wedge tag's -- so a policy
  trained on one runs on the other and the paired preview is a mask comparison, not an
  environment comparison. The full version of this check is the 3-episode reproduction
  of ``eval_wsa/geo6_seed0.csv`` that runs alongside the sweep.
* **The wedge only ever adds blocking.** Its offset list contains zero, so its blocked
  set is a superset of the constant-velocity one; asserted over random geometries and
  structurally, not just on the constructions.
* **The §3.2 constructions**, posed to the mask through the single-agent env's own
  call path: an intruder abeam to starboard at 6 NM on the same heading is cleared by
  the constant-velocity cone and blocked by the wedge; the same geometry at 12 NM
  clears under both.
* **RNG hygiene and the route boundary** on the new tag, since a new tag is a new code
  path into ``_get_obs`` and both properties are per-tag assertions on this project.

Every env-level probe runs in its own interpreter: BlueSky's globals are a
process-global singleton and two envs in one process silently share simulator state.

Run (from repo root):
    python -m tests.test_sa_wedge
"""
import json
import os
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np

from core.safety_filter import (
    traffic_blocked_mask, _cpa_separations, _unit_vectors,
    WEDGE_OFFSETS_DEG, D_BLOCK_NM, TRAFFIC_HORIZON_S,
)

OWN_SPD = 150.0            # m/s TAS, this task's ac_spd
WINDOW, STEP = 45.0, 1.0   # the arc-mask's probe window and pitch
DEV_SEED = 2024
N_DECISIONS = 1200         # zero-action decisions per env probe, across episodes
CONTROL_TAG = "arcmask_pohull_geo6"
WEDGE_TAG = "arcmask_pohull_geo6_wedge"

_checks = []


def check(fn):
    _checks.append(fn)
    return fn


def _blocked(rel, hdgs, spds, **kw):
    return traffic_blocked_mask(0.0, OWN_SPD, rel, hdgs, spds,
                                window_deg=WINDOW, step_deg=STEP, **kw)


def _sep(probe_hdg, rel_nm, int_hdg, int_spd=OWN_SPD, own_spd=OWN_SPD):
    return float(_cpa_separations(
        _unit_vectors(np.array([float(probe_hdg)])), own_spd,
        np.asarray([rel_nm], dtype=np.float64), np.asarray([float(int_hdg)]),
        np.asarray([float(int_spd)]), TRAFFIC_HORIZON_S)[0, 0])


def _ahead_index():
    return int(round(WINDOW / STEP))


# ------------------------------------------------------- the constructions (§3.2)
@check
def wedge_blocks_the_turn_in_at_six_miles():
    """Intruder abeam to starboard at 6 NM on the same heading.

    Constant-velocity separation is a flat 6 NM at every probe, so the control cone
    clears straight ahead; a turn of 15 degrees toward own track brings predicted
    separation inside the 5.5 NM block distance, and the wedge -- which samples the
    intruder at +-17.5 -- blocks it.
    """
    rel = np.array([[0.0, 6.0]])          # (north, east) NM: due east of own
    hdgs, spds = np.array([0.0]), np.array([OWN_SPD])
    ahead = _ahead_index()

    assert _sep(0.0, rel[0], 0.0) >= D_BLOCK_NM, "flat 6 NM geometry is not flat"
    assert not _blocked(rel, hdgs, spds)[ahead], "control blocks a 6 NM parallel track"
    assert _sep(0.0, rel[0], -15.0) < D_BLOCK_NM, (
        "a 15 deg turn into own track does not breach the block distance")
    assert _blocked(rel, hdgs, spds,
                    wedge_offsets_deg=WEDGE_OFFSETS_DEG)[ahead], (
        "the wedge does not block the turn-in it exists to cover")


@check
def wedge_does_not_blanket_block_at_range():
    """The same geometry at 12 NM: the worst wedge sample still clears, so range --
    not turn direction -- is what separates blocked from clear. The wedge samples
    +-17.5 symmetrically, because a co-player can turn either way."""
    rel = np.array([[0.0, 12.0]])
    hdgs, spds = np.array([0.0]), np.array([OWN_SPD])
    ahead = _ahead_index()
    worst = min(_sep(0.0, rel[0], off) for off in WEDGE_OFFSETS_DEG)
    assert worst >= D_BLOCK_NM, f"worst wedge sample at 12 NM closes to {worst:.2f} NM"
    assert not _blocked(rel, hdgs, spds)[ahead]
    assert not _blocked(rel, hdgs, spds, wedge_offsets_deg=WEDGE_OFFSETS_DEG)[ahead]


@check
def wedge_blocked_set_is_a_superset():
    """Over random traffic pictures the wedge never *un*-blocks a heading the
    constant-velocity cone blocked. Structural -- the offset list contains zero -- and
    the property the ``miss <= missCtrl`` inequality in the results rests on."""
    rng = np.random.default_rng(7)         # own generator, never env._np_random
    for _ in range(500):
        n = int(rng.integers(1, 11))
        rel = rng.uniform(-40.0, 40.0, size=(n, 2))
        hdgs = rng.uniform(0.0, 360.0, size=n)
        spds = rng.uniform(120.0, 180.0, size=n)
        ctrl = _blocked(rel, hdgs, spds)
        wedge = _blocked(rel, hdgs, spds, wedge_offsets_deg=WEDGE_OFFSETS_DEG)
        assert bool(np.all(wedge | ~ctrl)), "wedge un-blocked a control-blocked heading"


@check
def wedge_defaults_are_inert():
    """``traffic_blocked_mask`` with the wedge argument at its default returns the
    array it returned before the argument existed, element for element."""
    rng = np.random.default_rng(11)
    for _ in range(200):
        n = int(rng.integers(1, 11))
        rel = rng.uniform(-40.0, 40.0, size=(n, 2))
        hdgs = rng.uniform(0.0, 360.0, size=n)
        spds = rng.uniform(120.0, 180.0, size=n)
        a = _blocked(rel, hdgs, spds)
        b = _blocked(rel, hdgs, spds, wedge_offsets_deg=None)
        assert np.array_equal(a, b)


# --------------------------------------------------------------- the two SA tags
@check
def the_tags_differ_in_exactly_one_switch():
    out = _in_subprocess("build_switches")
    ctrl, wedge = out[CONTROL_TAG], out[WEDGE_TAG]
    assert ctrl["traffic_wedge_deg"] is None, ctrl
    assert wedge["traffic_wedge_deg"] == list(WEDGE_OFFSETS_DEG), wedge
    for k in ("cls", "traffic_mask", "per_obstacle_hulls", "graded_yield",
              "shield_margin_nm", "d_heading", "action_frequency",
              "shield_correction_penalty", "progress_weight",
              "intrusion_penalty", "restricted_area_penalty", "sector_exit_penalty",
              "reach_reward", "obs_keys", "intruder_slots", "obs_space"):
        assert ctrl[k] == wedge[k], f"{k}: {ctrl[k]!r} != {wedge[k]!r}"


@check
def control_tag_computes_no_second_cone():
    """The control cone is gated on the wedge, so the control tag's code path is the
    one its existing evaluation CSVs were produced under and pays nothing extra."""
    out = _in_subprocess("step", CONTROL_TAG)
    assert out["ctrl_present"] == 0, out
    assert out["miss_ctrl"] == 0, out


@check
def wedge_tag_wires_both_cones_and_they_differ():
    """On the wedge tag both arrays exist at every decision, and the wedge's is a
    strict superset often enough that the second counter is measuring something."""
    out = _in_subprocess("step", WEDGE_TAG)
    assert out["ctrl_present"] == out["compared"], out
    assert out["superset_violations"] == 0, out
    assert out["differing"] > 0, "the wedge never differed from the control cone"
    assert out["frac_arm"] >= out["frac_ctrl"], out


@check
def rng_hygiene_on_the_new_tag():
    for tag in (CONTROL_TAG, WEDGE_TAG):
        out = _in_subprocess("step", tag)
        assert out["rng_unchanged"], f"{tag} drew from env._np_random while stepping"


@check
def route_boundary_holds_on_the_new_tag():
    """The Tier 0 assertion: nothing on the mask path dereferences the intruders'
    future waypoint lists, on the new tag as on every other."""
    for tag in (CONTROL_TAG, WEDGE_TAG):
        out = _in_subprocess("routes", tag)
        assert out["obs_reads_routes"] is False, tag


# ------------------------------------------------------------------ subprocess
def _in_subprocess(what, tag=None):
    cmd = [sys.executable, os.path.abspath(__file__), "--worker", what]
    if tag:
        cmd += ["--tag", tag]
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO_ROOT)
    assert p.returncode == 0, f"worker {what} {tag} failed:\n{p.stdout}\n{p.stderr}"
    return json.loads(p.stdout.strip().splitlines()[-1])


def _describe(env):
    space = env.observation_space
    return {
        "cls": type(env).__name__,
        "traffic_mask": bool(env.traffic_mask),
        "per_obstacle_hulls": bool(env.per_obstacle_hulls),
        "graded_yield": bool(env.graded_yield),
        "traffic_wedge_deg": (None if env.traffic_wedge_deg is None
                              else list(env.traffic_wedge_deg)),
        "shield_margin_nm": float(env._shield.margin_nm),
        "d_heading": float(env.d_heading),
        "action_frequency": int(env.action_frequency),
        "shield_correction_penalty": float(env.shield_correction_penalty),
        "progress_weight": float(env.progress_weight),
        "intrusion_penalty": float(env.intrusion_penalty),
        "restricted_area_penalty": float(env.restricted_area_penalty),
        "sector_exit_penalty": float(env.sector_exit_penalty),
        "reach_reward": float(env.reach_reward),
        "obs_keys": sorted(space.spaces),
        "intruder_slots": int(space["x_r"].shape[0]),
        "obs_space": str(space),
    }


def _worker(what, tag):
    from scripts.eval_competition_model import build_env

    if what == "build_switches":
        out = {}
        for t in (CONTROL_TAG, WEDGE_TAG):
            env = build_env(t)
            out[t] = _describe(env)
            env.close()
        print(json.dumps(out))
        return

    env = build_env(tag)
    obs, _ = env.reset(seed=DEV_SEED)

    if what == "routes":
        # The single-agent scenario *does* carry intruder routes; the assertion is
        # that the observation never dereferences them. Replaced by a tripwire whose
        # __getitem__/__iter__ raises, then one full observation is built.
        class _Tripwire(list):
            def __getitem__(self, k):
                raise AssertionError("_get_obs dereferenced scenario.intruder_routes")

            def __iter__(self):
                raise AssertionError("_get_obs iterated scenario.intruder_routes")

        real = env.scenario.intruder_routes
        env.scenario.intruder_routes = _Tripwire(real)
        touched = False
        try:
            env._get_obs(env.agent)
        except AssertionError:
            touched = True
        finally:
            env.scenario.intruder_routes = real
        env.close()
        print(json.dumps({"obs_reads_routes": touched}))
        return

    # RNG hygiene is a within-episode property: `reset()` draws the next scenario from
    # this very generator by design (the seeded eval sequence comes from it), so the
    # baseline is re-taken after every reset and the comparison is against the last one.
    state0 = env._np_random.bit_generator.state
    compared = differing = ctrl_present = violations = 0
    frac_arm = frac_ctrl = 0.0
    # Enough decisions to see traffic at all: a single zero-action episode can run its
    # whole length with no intruder inside the mask's horizon, which is what a first
    # 40-step version of this check measured (blocked fraction 0.0000 on both cones --
    # a vacuous pass, not agreement). Episodes are chained through `reset()` on the
    # tag's own stream, exactly as the evaluation harness does.
    steps = 0
    while steps < N_DECISIONS:
        obs, _, term, trunc, _ = env.step(np.zeros(2, dtype=np.float64))
        steps += 1
        arm, ctrl = env._arc_traffic_blocked, env._arc_traffic_blocked_ctrl
        if arm is not None:
            compared += 1
            frac_arm += float(arm.mean())
            if ctrl is not None:
                ctrl_present += 1
                frac_ctrl += float(ctrl.mean())
                differing += int(not np.array_equal(arm, ctrl))
                violations += int(not np.all(arm | ~ctrl))
        if term or trunc:
            obs, _ = env.reset()
            state0 = env._np_random.bit_generator.state
    state1 = env._np_random.bit_generator.state
    miss_ctrl = int(env._traffic_mask_miss_ctrl)
    env.close()
    n_arm, n_ctrl = max(1, compared), max(1, ctrl_present)
    print(json.dumps({"compared": compared, "ctrl_present": ctrl_present,
                      "differing": differing, "superset_violations": violations,
                      "frac_arm": frac_arm / n_arm, "frac_ctrl": frac_ctrl / n_ctrl,
                      "miss_ctrl": miss_ctrl,
                      "rng_unchanged": state0 == state1}))


def main():
    if "--worker" in sys.argv:
        what = sys.argv[sys.argv.index("--worker") + 1]
        tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else None
        _worker(what, tag)
        return
    failed = 0
    for fn in _checks:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL  {fn.__name__}: {exc}")
    print(f"\n{len(_checks) - failed} of {len(_checks)} checks pass")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
