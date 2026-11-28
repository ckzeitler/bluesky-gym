"""
``MA_MASK_RECIP_ORDER.md`` §3: validation for the traffic-mask reciprocity variants.

Everything here runs without training and without touching seed 42. Three groups:

* **Arm A is byte-identical.** The variant switches default off, the control tag builds
  with both off, and ``traffic_blocked_mask`` with the new arguments at their defaults
  returns the same array it did before they existed. The order's regression anchor is a
  full 1000-episode rerun against ``eval_transfer/geo6_sa_in_ma_dev2024.csv``; this is
  the cheap part of it that fails fast.
* **Closed-form constructions, one per variant** (§3.2). The wedge blocks a probe that
  the constant-velocity cone clears exactly when a 15 degree intruder turn into the path
  would cost separation, and does not blanket-block at range; the right-of-way rule
  classifies a crossing, a head-on and an overtaking pair the way the order pins them.
* **Pair consistency** (§3.2, last sentence). The literal bands do *not* deliver it --
  the violation rate is measured here rather than asserted away -- and the repaired rule
  does, over 500 random geometries.

Plus RNG hygiene (§3.3): no arm draws from ``env._np_random`` while stepping.

Run (from repo root):
    python -m tests.test_ma_recip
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
    traffic_blocked_mask, right_of_way_standon, _cpa_separations, _unit_vectors,
    WEDGE_OFFSETS_DEG, ROW_HEADON_DEG, ROW_OVERTAKE_DEG, D_BLOCK_NM, TRAFFIC_HORIZON_S,
)

OWN_SPD = 150.0            # m/s TAS, this task's ac_spd
WINDOW, STEP = 45.0, 1.0   # the arc-mask's probe window and pitch
DEV_SEED = 2024

_checks = []


def check(fn):
    _checks.append(fn)
    return fn


def _sep(probe_hdg, rel_nm, int_hdg, int_spd=OWN_SPD, own_spd=OWN_SPD):
    """Minimum predicted separation, one probe against one intruder, in NM."""
    return float(_cpa_separations(
        _unit_vectors(np.array([float(probe_hdg)])), own_spd,
        np.asarray([rel_nm], dtype=np.float64), np.asarray([float(int_hdg)]),
        np.asarray([float(int_spd)]), TRAFFIC_HORIZON_S)[0, 0])


def _blocked(rel, hdgs, spds, **kw):
    return traffic_blocked_mask(0.0, OWN_SPD, rel, hdgs, spds,
                                window_deg=WINDOW, step_deg=STEP, **kw)


def _ahead_index():
    """Probe index of the zero-offset (straight-ahead) heading."""
    return int(round(WINDOW / STEP))


# ------------------------------------------------------- arm A is byte-identical
@check
def test_default_arguments_leave_the_mask_untouched():
    """The new arguments are inert at their defaults, elementwise, over random inputs."""
    rng = np.random.default_rng(7)
    for _ in range(200):
        j = int(rng.integers(0, 10))
        rel = rng.uniform(-40.0, 40.0, size=(j, 2))
        hdgs = rng.uniform(0.0, 360.0, size=j)
        spds = rng.uniform(100.0, 220.0, size=j)
        base = _blocked(rel, hdgs, spds)
        assert np.array_equal(base, _blocked(rel, hdgs, spds, wedge_offsets_deg=None))
        assert np.array_equal(base, _blocked(rel, hdgs, spds, drop_mask=None))
        assert np.array_equal(base, _blocked(rel, hdgs, spds,
                                             drop_mask=np.zeros(j, dtype=bool)))


@check
def test_control_tag_builds_with_both_switches_off():
    """§1's tag discipline: tag A must construct the env it constructed before."""
    out = _in_subprocess("build_switches")
    assert out["ma_arcmask_pohull_geo6"] == [None, False], out
    assert out["ma_arcmask_pohull_geo6_wedge"] == [list(WEDGE_OFFSETS_DEG), False], out
    assert out["ma_arcmask_pohull_geo6_row"] == [None, True], out
    assert out["ma_arcmask_pohull_geo6_wr"] == [list(WEDGE_OFFSETS_DEG), True], out


@check
def test_dropping_every_intruder_empties_the_blocked_set():
    """The drop mask's extreme: right of way over everyone is static-only masking."""
    # Three intruders converging from ahead and both bows -- the control blocks a
    # large part of the window, so an empty result after the drop is informative.
    rel = np.array([[6.0, 0.0], [5.0, 3.0], [5.0, -3.0]])
    hdgs, spds = np.array([180.0, 210.0, 150.0]), np.full(3, OWN_SPD)
    assert _blocked(rel, hdgs, spds).any(), "geometry too benign to be a test"
    assert not _blocked(rel, hdgs, spds, drop_mask=np.ones(3, dtype=bool)).any()


@check
def test_the_wedge_only_ever_adds_blocking():
    """Superset property: the wedge's offset list contains 0, so it cannot un-block."""
    rng = np.random.default_rng(13)
    for _ in range(200):
        j = int(rng.integers(1, 8))
        rel = rng.uniform(-30.0, 30.0, size=(j, 2))
        hdgs, spds = rng.uniform(0.0, 360.0, j), rng.uniform(100.0, 220.0, j)
        base = _blocked(rel, hdgs, spds)
        wedged = _blocked(rel, hdgs, spds, wedge_offsets_deg=WEDGE_OFFSETS_DEG)
        assert np.all(wedged | ~base), "the wedge un-blocked a probe the control blocked"


# --------------------------------------------------- §3.2 (B): the manoeuvre wedge
@check
def test_wedge_blocks_the_probe_a_fifteen_degree_turn_would_cost():
    """§3.2 (B). Own heading 000; the intruder is abeam to starboard at 6 NM on the
    *same* heading, so the constant-velocity cone reads a flat 6 NM at every probe --
    no closure at all, comfortably outside the 5.5 NM block distance. A 15 degree turn
    toward own track brings it inside within the 60 s horizon. The wedge, whose widest
    sample is the 17.5 degrees an A320 can actually turn in one decision window, sees
    that and blocks; the control does not.
    """
    rel, ihdg = np.array([[0.0, 6.0]]), np.array([0.0])
    spds = np.array([OWN_SPD])
    k = _ahead_index()

    assert _sep(0.0, rel[0], 0.0) > D_BLOCK_NM
    assert _sep(0.0, rel[0], -15.0) < D_BLOCK_NM, "the 15 deg turn must cost separation"

    assert not _blocked(rel, ihdg, spds)[k], "control must clear the straight-ahead probe"
    assert _blocked(rel, ihdg, spds, wedge_offsets_deg=WEDGE_OFFSETS_DEG)[k], \
        "the wedge must block it"


@check
def test_wedge_does_not_blanket_block_at_range():
    """§3.2 (B), the reverse case: the same geometry at 12 NM stays clear in both.

    The wedge is direction-agnostic by construction -- it samples +-17.5 symmetrically,
    because a co-player can turn either way -- so the variable that separates "blocks"
    from "stays clear" is range, not the sign of the turn. Two consequences are checked
    here on the 6 NM case moved out to 12 NM: a turn away leaves the pair diverging, so
    the predicted separation is unchanged at the current range; and the turn *toward*
    own track, the sample that blocked at 6 NM, now closes by only ~1.5 NM and still
    clears. Both cones clear the probe.
    """
    rel, ihdg = np.array([[0.0, 12.0]]), np.array([0.0])
    spds = np.array([OWN_SPD])
    k = _ahead_index()
    assert _sep(0.0, rel[0], 15.0) == _sep(0.0, rel[0], 0.0) == 12.0, "turn-away diverges"
    closing_in = _sep(0.0, rel[0], -17.5)
    assert D_BLOCK_NM < closing_in < 12.0, closing_in
    assert not _blocked(rel, ihdg, spds)[k]
    assert not _blocked(rel, ihdg, spds, wedge_offsets_deg=WEDGE_OFFSETS_DEG)[k]


@check
def test_wedge_offsets_are_the_pinned_heading_authority():
    """17.5 deg is one decision window at 25 deg bank, 150 m/s -- not a tuning knob."""
    omega = 9.80665 * np.tan(np.deg2rad(25.0)) / OWN_SPD      # rad/s
    assert abs(np.degrees(omega) * 10.0 - 17.5) < 0.2, np.degrees(omega) * 10.0
    assert WEDGE_OFFSETS_DEG == (-17.5, -8.75, 0.0, 8.75, 17.5)


# ------------------------------------------------------ §3.2 (C): right of way
def _row_pair(own_hdg, own_spd, rel_nm, int_hdg, int_spd, repair=True):
    """Both sides of one pair, the intruder's view built from ``-rel`` so a mirrored
    frame in the rule cannot pass by being applied twice."""
    rel = np.asarray([rel_nm], dtype=np.float64)
    a = right_of_way_standon(own_hdg, own_spd, rel, [int_hdg], [int_spd],
                             repair=repair)[0]
    b = right_of_way_standon(int_hdg, int_spd, -rel, [own_hdg], [own_spd],
                             repair=repair)[0]
    return bool(a), bool(b)


@check
def test_crossing_pair_the_aircraft_with_the_other_to_port_stands_on():
    """§3.2 (C). Own heading 000; the intruder bears 315 (port bow) at 7.07 NM heading
    090, converging. Own has it to port and stands on; the intruder has own to
    starboard and gives way -- exactly one of the pair, and it is the pinned one.
    """
    rel = [5.0, -5.0]                       # bearing -45 from own nose
    own_standon, int_standon = _row_pair(0.0, OWN_SPD, rel, 90.0, OWN_SPD)
    assert own_standon and not int_standon, (own_standon, int_standon)


@check
def test_head_on_pair_keeps_both_cones():
    """§3.2 (C). Reciprocal courses, dead ahead: nobody drops anybody."""
    own_standon, int_standon = _row_pair(0.0, OWN_SPD, [8.0, 0.0], 180.0, OWN_SPD)
    assert not own_standon and not int_standon


@check
def test_overtaking_pair_only_the_overtaker_keeps_its_cone():
    """§3.2 (C). The intruder closes from dead astern at a higher speed; it is the
    overtaker, so it gives way (keeps its cone) and own aircraft stands on."""
    own_standon, int_standon = _row_pair(0.0, OWN_SPD, [-8.0, 0.0], 0.0, 170.0)
    assert own_standon and not int_standon, (own_standon, int_standon)


@check
def test_a_non_closing_pair_is_left_alone():
    """Not a conflicting pair: no role, full cone, i.e. control behaviour."""
    own_standon, int_standon = _row_pair(0.0, OWN_SPD, [-8.0, 0.0], 0.0, 130.0)
    assert not own_standon and not int_standon


@check
def test_pair_consistency_over_random_geometries():
    """§3.2's assertion, and the measurement that motivates the one deviation.

    The literal bands admit pairs where **both** aircraft stand on outside the head-on
    band -- own heading 000 with the other at relative bearing +160 on the same track
    is the closed form. The rate is measured here rather than assumed; the repaired
    rule has none. Own generator, never ``env._np_random`` (``CLAUDE.md`` RNG hygiene).
    """
    rng = np.random.default_rng(20240828)
    n, literal_both, repaired_both, roles = 500, 0, 0, [0, 0, 0]
    n_conf, conf_both = 0, 0
    for _ in range(n):
        own_hdg, int_hdg = rng.uniform(0.0, 360.0, 2)
        own_spd, int_spd = rng.uniform(110.0, 210.0, 2)
        brg, dist = rng.uniform(-180.0, 180.0), rng.uniform(1.0, 30.0)
        rel = [dist * np.cos(np.deg2rad(brg)), dist * np.sin(np.deg2rad(brg))]
        la, lb = _row_pair(own_hdg, own_spd, rel, int_hdg, int_spd, repair=False)
        ra, rb = _row_pair(own_hdg, own_spd, rel, int_hdg, int_spd, repair=True)
        literal_both += int(la and lb)
        repaired_both += int(ra and rb)
        roles[0] += int(ra and not rb)
        roles[1] += int(rb and not ra)
        roles[2] += int(not ra and not rb)
        # The rate over the pairs the mask actually acts on: those whose predicted
        # separation on the current heading already breaches the block distance inside
        # the horizon. Random bearings and ranges include many non-conflicts, and the
        # conditional rate is the operationally relevant one.
        if _sep(own_hdg, rel, int_hdg, int_spd, own_spd) < D_BLOCK_NM:
            n_conf += 1
            conf_both += int(la and lb)
    print(f"    literal both-stand-on: {literal_both}/{n} "
          f"({100.0 * literal_both / n:.1f} %); repaired: {repaired_both}/{n}; "
          f"repaired split one-sided {roles[0] + roles[1]}, neither {roles[2]}")
    print(f"    conditioned on a predicted conflict on the current heading: "
          f"{conf_both}/{n_conf} "
          f"({100.0 * conf_both / n_conf if n_conf else float('nan'):.1f} %)")
    assert literal_both > 0, ("the literal rule was consistent on this draw -- the "
                             "deviation's justification is no longer measured, revisit it")
    assert repaired_both == 0, f"{repaired_both} pairs still both stand on"

    # The closed-form counterexample itself, so the deviation has a named case.
    rel160 = [10.0 * np.cos(np.deg2rad(160.0)), 10.0 * np.sin(np.deg2rad(160.0))]
    assert _row_pair(0.0, 150.0, rel160, 0.0, 160.0, repair=False) == (True, True)
    assert _row_pair(0.0, 150.0, rel160, 0.0, 160.0, repair=True) == (True, False)


@check
def test_row_bands_are_the_pinned_numbers():
    assert (ROW_HEADON_DEG, ROW_OVERTAKE_DEG) == (15.0, 112.5)


@check
def test_right_of_way_only_ever_relaxes_the_mask():
    """Arm C drops intruders and never adds any, so its blocked set is a subset of the
    control's. Stated as a property because it is what makes arm C's guard rails
    (goal completion, flight time) nearly free and its verdict rest on intrusion."""
    rng = np.random.default_rng(17)
    strictly_smaller = 0
    for _ in range(200):
        j = int(rng.integers(1, 8))
        rel = rng.uniform(-25.0, 25.0, size=(j, 2))
        hdgs, spds = rng.uniform(0.0, 360.0, j), rng.uniform(100.0, 220.0, j)
        drop = right_of_way_standon(0.0, OWN_SPD, rel, hdgs, spds)
        base = _blocked(rel, hdgs, spds)
        rowed = _blocked(rel, hdgs, spds, drop_mask=drop)
        assert np.all(base | ~rowed), "arm C blocked a probe the control cleared"
        strictly_smaller += int(rowed.sum() < base.sum())
    assert strictly_smaller > 0, "the drop mask never bit -- the test is vacuous"


# ------------------------------------------------------------- env-level wiring
@check
def test_control_cone_is_wired_and_the_arms_actually_differ():
    """§2's arm-invariant counter. On arm A the two blocked arrays are equal at every
    agent-step; on the variants they differ at least once, which is what proves the
    switch reaches the mask rather than sitting unread on the env."""
    for tag, must_differ in (("ma_arcmask_pohull_geo6", False),
                             ("ma_arcmask_pohull_geo6_wedge", True),
                             ("ma_arcmask_pohull_geo6_row", True),
                             ("ma_arcmask_pohull_geo6_wr", True)):
        out = _in_subprocess("cone_diff", tag)
        assert out["compared"] > 100, out
        if must_differ:
            assert out["differing"] > 0, f"{tag}: variant never changed the cone"
        else:
            assert out["differing"] == 0, f"{tag}: control cone drifted from the arm's"
        print(f"    {tag}: {out['differing']}/{out['compared']} agent-steps differ, "
              f"blocked frac arm {out['frac_arm']:.4f} vs control {out['frac_ctrl']:.4f}")


@check
def test_no_arm_draws_from_the_env_generator_while_stepping():
    """§3.3 RNG hygiene. The seed-2024 scenario stream is drawn from ``env._np_random``
    at reset; a variant that drew from it mid-episode would silently desynchronise the
    paired comparison the whole order rests on."""
    for tag in ("ma_arcmask_pohull_geo6", "ma_arcmask_pohull_geo6_wedge",
                "ma_arcmask_pohull_geo6_row", "ma_arcmask_pohull_geo6_wr"):
        out = _in_subprocess("rng", tag)
        assert out["unchanged"], f"{tag} drew from env._np_random during stepping"


@check
def test_route_information_boundary_holds_on_every_arm():
    """The standing Tier 0 assertion, re-run per arm: no intruder route is dereferenced
    and the multi-agent env's route table is empty by construction."""
    for tag in ("ma_arcmask_pohull_geo6_wedge", "ma_arcmask_pohull_geo6_row",
                "ma_arcmask_pohull_geo6_wr"):
        out = _in_subprocess("routes", tag)
        assert out["routes_empty"], tag


# ------------------------------------------------------------------ subprocess
def _in_subprocess(what, tag=None):
    """BlueSky is a process-global singleton, so every env-level probe gets its own
    interpreter (``MA_PORT_RESULTS.md`` §2's last paragraph)."""
    cmd = [sys.executable, os.path.abspath(__file__), "--worker", what]
    if tag:
        cmd += ["--tag", tag]
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO_ROOT)
    assert p.returncode == 0, f"worker {what} {tag} failed:\n{p.stdout}\n{p.stderr}"
    return json.loads(p.stdout.strip().splitlines()[-1])


def _worker(what, tag):
    from bluesky_zoo.competition.build import build_zoo_env, ZOO_ENV_TAGS

    if what == "build_switches":
        out = {}
        for t in ZOO_ENV_TAGS:
            if not t.startswith("ma_arcmask_pohull_geo6"):
                continue
            env = build_zoo_env(t)
            w = env.traffic_wedge_deg
            out[t] = [None if w is None else list(w), bool(env.traffic_row)]
            env.close()
        print(json.dumps(out))
        return

    env = build_zoo_env(tag)
    obs, _ = env.reset(seed=DEV_SEED)

    if what == "routes":
        routes = getattr(env.scenario, "intruder_routes", None)
        print(json.dumps({"routes_empty": not routes}))
        env.close()
        return

    state0 = env._np_random.bit_generator.state
    compared = differing = 0
    frac_arm = frac_ctrl = 0.0
    for _ in range(40):
        if not env.agents:
            break
        actions = {a: np.zeros(2, dtype=np.float32) for a in env.agents}
        env.step(actions)
        for a in env.agents:
            st = env._agent_state[a]
            arm, ctrl = st._arc_traffic_blocked, st._arc_traffic_blocked_ctrl
            if arm is None or ctrl is None:
                continue
            compared += 1
            differing += int(not np.array_equal(arm, ctrl))
            frac_arm += float(arm.mean())
            frac_ctrl += float(ctrl.mean())
    state1 = env._np_random.bit_generator.state
    env.close()
    n = max(1, compared)
    print(json.dumps({"compared": compared, "differing": differing,
                      "frac_arm": frac_arm / n, "frac_ctrl": frac_ctrl / n,
                      "unchanged": state0 == state1}))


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
