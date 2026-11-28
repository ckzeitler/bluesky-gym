"""
``MA_PORT_ORDER.md`` §5: Tier 0 validation for the multi-agent geo6 port.

All of it must pass before any training minute is spent (§6's gate: correctness
gates, throughput does not). Nothing here trains, and nothing here touches seed 42.

The checks, and why each exists:

1. **Spaces, shapes, finiteness** over full episodes on three seeded scenarios --
   the cheap net that catches a mis-declared space or a NaN leaking out of the
   geometry.
2. **Cross-env equivalence.** The single-agent ``arcmask_pohull_geo6`` env and the
   multi-agent port are given scenarios with identical static geometry and an
   identical ego agent, with the multi-agent co-players parked beyond 100 NM. At a
   grid of matched positions the static clear-interval bounds, the clearance fan,
   the three route keys and ``D`` must agree. This is the check that catches a
   silently different frame, padding or normalisation -- the failure mode that
   would otherwise surface only as a bad training run.
3. **Traffic-mask caller correctness** on a two-agent construction whose blocked set
   is computable in closed form, plus the two structural assertions (self is never in
   its own intruder arrays; in-LOS co-players reach the mask, which excludes them).
4. **Per-agent state isolation** -- the detector for the §2.2 audit having missed an
   attribute. Agent iteration order must not change anything, and forcing one agent's
   latch must not move any other agent's.
5. **RNG pairing** -- the seeded scenario stream is unchanged by the port.
6. **Snap-case bit-equality** -- where the direct line is open the route keys are the
   drift keys exactly, not approximately.
7. **Information boundary** -- ``_get_obs`` dereferences no other agent's goal, and
   ``scenario.intruder_routes`` is empty.
8. **The single-agent suites still pass** -- the port is additive by construction, and
   these are the detector for that claim.

**Why subprocesses.** BlueSky is a process-global singleton, so two competition envs
in one interpreter share ``bs.traf``, the area filter and the stack. The failure is
silent: dynamics look identical while metrics and geometry diverge. Every check that
needs two envs -- 2, 5, 8 -- therefore runs each env in its own child process and
compares serialised results. This file doubles as its own worker (``--worker``).

Run (from repo root):
    python -m tests.test_ma_port
"""
import argparse
import json
import os
import pickle
import subprocess
import sys
import tempfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np

TAG = "ma_arcmask_pohull_geo6"
DEV_SEED = 2024
FAR_NM = 140.0          # co-player parking distance for the equivalence check (>100 NM)
BOUND_EPS = 1e-9        # see test_spaces_shapes_and_finiteness_over_full_episodes

_checks = []


def check(fn):
    _checks.append(fn)
    return fn


# ------------------------------------------------------------------ utilities
def _scenario(seed=DEV_SEED, n_agents=10, n_obstacles=5):
    """A scenario built without touching BlueSky, so the parent stays env-free."""
    from core.scenario import ScenarioGenerator
    rng = np.random.default_rng(seed)
    return ScenarioGenerator(n_obstacles=n_obstacles, n_intruders=0,
                             n_agents=n_agents, agent_speed=150.0).generate(rng)


def _run_worker(mode, payload):
    """Run one worker in a fresh interpreter and return its JSON result."""
    with tempfile.TemporaryDirectory() as tmp:
        in_path = os.path.join(tmp, "in.pkl")
        out_path = os.path.join(tmp, "out.json")
        with open(in_path, "wb") as f:
            pickle.dump(payload, f)
        proc = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--worker", mode,
             "--in", in_path, "--out", out_path],
            cwd=REPO_ROOT, capture_output=True, text=True)
        if not os.path.exists(out_path):
            raise AssertionError(
                f"worker {mode!r} produced no output\n--- stdout ---\n{proc.stdout[-2000:]}"
                f"\n--- stderr ---\n{proc.stderr[-3000:]}")
        with open(out_path) as f:
            return json.load(f)


def _build(n_agents=10, n_obstacles=5, **kw):
    from bluesky_zoo.competition.build import build_zoo_env
    return build_zoo_env(TAG, n_agents=n_agents, n_obstacles=n_obstacles, **kw)


def _max_abs_diff(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(a - b))) if a.size else 0.0


# =========================================================== 1. spaces / finite
@check
def test_spaces_shapes_and_finiteness_over_full_episodes():
    """§5.1: every agent, every key, every step of three seeded episodes."""
    env = _build()
    space = env.observation_space(env.possible_agents[0])
    rng = np.random.default_rng(7)
    for ep, seed in enumerate((DEV_SEED, DEV_SEED + 1, DEV_SEED + 2)):
        obs, infos = env.reset(seed=seed)
        assert set(obs) == set(env.agents), "reset returned observations for the wrong agent set"
        n_steps = 0
        while env.agents:
            for a, o in obs.items():
                assert set(o) == set(space.spaces), (
                    f"ep{ep} {a}: observation keys {sorted(set(o) ^ set(space.spaces))} "
                    f"differ from the declared space")
                for k, v in o.items():
                    arr = np.asarray(v)
                    assert arr.shape == space[k].shape, f"ep{ep} {a}.{k}: {arr.shape} != {space[k].shape}"
                    assert np.all(np.isfinite(arr)), f"ep{ep} {a}.{k}: non-finite {arr}"
                    # BOUND_EPS, not exact containment. `prev_action_exec` is
                    # `_bound_angle(exec_hdg - hdg_now) / d_heading`, which lands exactly
                    # on +-1 whenever the policy commands the full deflection and the mask
                    # does not bind; the division then rounds a handful of those to
                    # 1 + 1.3e-15. Measured over 8638 agent-steps: 0.046 % of values, max
                    # excess 1.3e-15. The single-agent env declares and produces the same
                    # bound, so this is inherited float behaviour at the boundary, not a
                    # semantic range violation -- and clipping the observation would
                    # silently diverge from the single-agent values rather than fix
                    # anything. The bound stays pinned (MA_PORT_ORDER.md §2.5).
                    lo = np.asarray(space[k].low) - BOUND_EPS
                    hi = np.asarray(space[k].high) + BOUND_EPS
                    assert np.all(arr >= lo) and np.all(arr <= hi), (
                        f"ep{ep} {a}.{k}: out of bounds {arr}")
            acts = {a: rng.uniform(-1.0, 1.0, size=2) for a in env.agents}
            obs, rew, term, trunc, infos = env.step(acts)
            n_steps += 1
            for a, r in rew.items():
                assert np.isfinite(r), f"ep{ep} {a}: non-finite reward {r}"
        assert n_steps > 0
    env.close()


@check
def test_staggered_goal_captures_keep_every_survivor_consistent():
    """§5.1, the path random actions never reach: agents finishing at different times.

    An agent that reaches its goal has its final observation taken *inside* the simulation
    loop, and is then deleted -- which shifts every ``bs.traf`` index above it. Survivors
    are observed afterwards, against a shorter agent list and renumbered traffic arrays.
    Random actions almost never capture a goal, so a rollout-based check leaves this whole
    branch untested; here the captures are forced, by placing an agent on its own goal
    immediately before the step that should terminate it.

    Three things are asserted across it: survivors' observations stay finite, in-space and
    *correct for the survivor* (a stale index would silently hand one agent another's
    position); the guidance-distance cache still hits on the querying agent's own current
    position; and the finished agents' episode summaries survive their deletion, which is
    what the eval harness reads after the episode is over.
    """
    import bluesky as bs
    import bluesky_gym.envs.common.functions as fn
    from core.tools import kwikqdrdist

    env = _build(n_agents=5)
    space = env.observation_space(env.possible_agents[0])
    obs, _ = env.reset(seed=DEV_SEED)
    rng = np.random.default_rng(23)
    finished, cache_hits = [], 0

    for t in range(60):
        if not env.agents:
            break
        # Retire one agent every few steps by putting it on its goal.
        if t % 6 == 5 and len(env.agents) > 1:
            victim = env.agents[0]
            idx = bs.traf.id2idx(victim)
            bs.traf.lat[idx], bs.traf.lon[idx] = env._goal[victim]
            finished.append(victim)
        acts = {a: rng.uniform(-1.0, 1.0, size=2) for a in env.agents}
        n_live = len(env.agents)
        calls_before = env._arc_mask_calls
        obs, rew, terms, truncs, infos = env.step(acts)

        # The timing invariant the whole cached-interval design rests on: exactly one
        # geometry evaluation per agent per env step. An agent that captures its goal is
        # observed inside the simulation loop and a survivor after it, so this is the
        # step where a double evaluation (or a skipped one) would appear.
        assert env._arc_mask_calls - calls_before == n_live, (
            f"step {t}: {env._arc_mask_calls - calls_before} mask evaluations for "
            f"{n_live} live agents -- one per agent per step is the invariant")

        for a in env.agents:                       # survivors only
            o = obs[a]
            for k, v in o.items():
                arr = np.asarray(v)
                assert np.all(np.isfinite(arr)), f"step {t} {a}.{k}: non-finite"
                lo = np.asarray(space[k].low) - BOUND_EPS
                hi = np.asarray(space[k].high) + BOUND_EPS
                assert np.all(arr >= lo) and np.all(arr <= hi), f"step {t} {a}.{k}: {arr}"
            # The distance-to-goal observation must describe THIS agent. A stale index
            # after a deletion would put a neighbour's geometry in its slot, and the
            # value would still be finite and in range -- so it is checked against the
            # scoring layer's own ruler rather than merely bounds-checked.
            i = bs.traf.id2idx(a)
            _, d_nm = kwikqdrdist(bs.traf.lat[i], bs.traf.lon[i], *env._goal[a])
            # WaypointObservation reports km, normalised by 170.
            obs_nm = float(o["waypoint_distance"][0]) * 170.0 / 1.852
            assert abs(obs_nm - d_nm) < 1e-3, (
                f"step {t} {a}: waypoint_distance describes another aircraft "
                f"(obs {obs_nm:.3f} NM vs {d_nm:.3f} NM)")
            # The cache key is this agent's current position, so the reward hook and the
            # observation share one evaluation rather than racing each other.
            st = env._agent_state[a]
            p = env._own_nm_now(a)
            assert st._D_cache_key == (float(p[0]), float(p[1])), (
                f"step {t} {a}: guidance cache holds {st._D_cache_key}, not this agent's "
                f"current position {(float(p[0]), float(p[1]))}")
            cache_hits += 1

    assert len(finished) >= 3, f"only {len(finished)} forced captures -- test is vacuous"
    assert cache_hits > 50
    # What the eval harness reads once the episode is over: the finished agents' rows must
    # still be there, with their own flown length, not the episode's.
    summary = env._episode_summary()
    lengths = set()
    for a in finished:
        assert a in summary, f"{a} vanished from the episode summary when it was deleted"
        assert summary[a]["final_waypoint_reached"] == 1, f"{a} was not scored as reached"
        assert summary[a]["final_agent_steps"] > 0
        lengths.add(summary[a]["final_agent_steps"])
    assert len(lengths) == len(finished), (
        f"finished agents share a decision count {sorted(lengths)} -- the per-agent "
        f"denominators are collapsing to an episode-level one")
    env.close()


# ================================================== 2. cross-env equivalence (SA)
def _equivalence_payload():
    """One scenario, the probe grid, and the two side-specific agent layouts."""
    from core.scenario import AgentSpec
    import bluesky_gym.envs.common.functions as fn

    sc = _scenario()
    centre = np.array(sc.center)
    sector_nm = np.array([fn.latlong_to_nm(centre, np.array(v)) for v in sc.sector])
    lo, hi = sector_nm.min(axis=0), sector_nm.max(axis=0)
    # Probe grid over the sector's bounding box, deliberately overspilling it a little
    # so the outside-sector and inside-hull branches are exercised too.
    pad = 0.08 * (hi - lo)
    xs = np.linspace(lo[0] - pad[0], hi[0] + pad[0], 14)
    ys = np.linspace(lo[1] - pad[1], hi[1] + pad[1], 14)
    probes = []
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            ll = fn.nm_to_latlong(centre, np.array([x, y]))
            probes.append([float(ll[0]), float(ll[1]), float((37 * (i + 3 * j)) % 360)])

    ego = sc.agents[0]
    # Multi-agent side: the same ego, co-players parked beyond 100 NM on a ring and
    # heading outward, so their velocity-obstacle cones cannot reach the ego within
    # the mask's 60 s horizon (150 m/s x 60 s is about 5 NM).
    far = []
    for k, spec in enumerate(sc.agents[1:], start=1):
        brg = 360.0 * k / max(1, len(sc.agents) - 1)
        rad = np.deg2rad(brg)
        pos = fn.nm_to_latlong(centre, np.array([FAR_NM * np.cos(rad),
                                                 FAR_NM * np.sin(rad)]))
        far.append(AgentSpec(ac_id=spec.ac_id, start=(float(pos[0]), float(pos[1])),
                             goal=spec.goal, heading=brg, speed=spec.speed))
    return {"scenario": sc, "ego": ego, "far": far, "probes": probes}


@check
def test_cross_env_equivalence_with_the_single_agent_geo6_env():
    """§5.2: identical static geometry + a distant co-player set => identical geometry keys."""
    payload = _equivalence_payload()
    sa = _run_worker("probe_sa", payload)
    ma = _run_worker("probe_ma", payload)
    assert sa["n"] == ma["n"] == len(payload["probes"])

    # Scalar/vector keys that must agree to floating-point tolerance. The angular ones
    # are compared at 1e-2 degrees (CLAUDE.md Frames: kwikqdrdist is an equirectangular
    # approximation and meridian convergence over the sector is ~1.2 deg, so a tighter
    # bound would be chasing geodesy) -- but both sides run the identical code on the
    # identical geometry, so in practice they agree far tighter and the assertion says so.
    for key, tol in (("arc_lo", 1e-9), ("arc_hi", 1e-9), ("arc_latched", 0.0),
                     ("clearance_fan", 1e-9), ("inside_hull", 0.0),
                     ("outside_sector", 0.0), ("route_cos", 1e-9),
                     ("route_sin", 1e-9), ("route_distance", 1e-9),
                     ("D", 1e-9), ("route_snap", 0.0), ("route_degenerate", 0.0)):
        d = _max_abs_diff(sa[key], ma[key])
        assert d <= tol, f"{key}: max |SA - MA| = {d:.3e} > {tol:.0e}"

    # The comparison is only meaningful if the probes actually visited the branches.
    assert 0 < sum(sa["inside_hull"]) , "no probe landed inside a hull -- grid too coarse"
    assert 0 < sum(sa["outside_sector"]), "no probe landed outside the sector"
    assert 0 < sum(sa["route_snap"]) < len(sa["route_snap"]), (
        "probes hit only one of the snap / non-snap route branches")


# ================================================== 3. traffic-mask caller
@check
def test_traffic_mask_caller_on_a_two_agent_construction():
    """§5.3: closed-form blocked set, self-exclusion, in-LOS handling."""
    import bluesky as bs
    import bluesky_gym.envs.common.functions as fn
    from core.safety_filter import traffic_blocked_mask, D_BLOCK_NM
    from bluesky_gym.envs.competition_env_arcmask import ARC_STEP_DEG

    env = _build(n_agents=3)
    env.reset(seed=DEV_SEED)
    ego, b, c = env.possible_agents[0], env.possible_agents[1], env.possible_agents[2]
    centre = np.array(env.scenario.center)

    def place(ac_id, north_nm, east_nm, hdg, tas=150.0):
        idx = bs.traf.id2idx(ac_id)
        ll = fn.nm_to_latlong(centre, np.array([north_nm, east_nm]))
        bs.traf.lat[idx], bs.traf.lon[idx] = ll[0], ll[1]
        bs.traf.hdg[idx] = hdg
        bs.traf.tas[idx] = tas

    # Head-on: ego at the origin flying north, B 14 NM due north flying south. The
    # distance is chosen from the physics so the answer is informative rather than
    # saturated: closing at 300 m/s the pair covers 9.7 NM inside the 60 s horizon, so at
    # 14 NM the nose is blocked and the window edges are not (61 of 91 probes blocked).
    # Beyond ~16 NM nothing blocks and below ~12 NM everything does; both are correct and
    # both are vacuous as a test of the caller.
    place(ego, 0.0, 0.0, 0.0)
    place(b, 14.0, 0.0, 180.0)
    place(c, 0.0, FAR_NM, 90.0)          # far away and diverging

    rel, hdgs, spds = env._intruder_state(ego)
    assert rel.shape == (2, 2), f"expected two co-players, got {rel.shape}"
    # Self must never appear: no row at zero range.
    assert np.min(np.hypot(rel[:, 0], rel[:, 1])) > 1.0, "own aircraft is in its own arrays"
    order = np.argsort(np.hypot(rel[:, 0], rel[:, 1]))
    near = rel[order[0]]
    assert abs(near[0] - 14.0) < 0.2 and abs(near[1]) < 0.2, f"B at {near}, expected (14, 0)"
    assert abs(hdgs[order[0]] - 180.0) < 1e-6
    assert abs(spds[order[0]] - 150.0) < 1e-6

    # The caller's arrays, fed to the untouched primitive, must reproduce the mask the
    # env computes -- and the head-on cone must be a non-empty, symmetric-ish block
    # straddling the nose.
    blocked = traffic_blocked_mask(0.0, 150.0, rel, hdgs, spds,
                                   window_deg=env.d_heading, step_deg=ARC_STEP_DEG)
    n = len(blocked)
    assert n == int(2 * env.d_heading / ARC_STEP_DEG) + 1
    assert blocked[n // 2], "head-on: flying straight at the co-player is not blocked"
    assert not blocked[0] and not blocked[-1], (
        "head-on at 14 NM: a full-deflection turn should clear the cone")
    # Closed form: a heading is blocked iff the constant-velocity closest approach over
    # the horizon is under D_BLOCK_NM. Every probe is checked against a direct simulation
    # of that definition. Probes whose brute-force minimum lands within one sampling
    # step of the threshold are skipped rather than asserted -- the primitive solves the
    # CPA analytically and the reference samples it, so a disagreement there measures the
    # sampling grid, not the mask.
    for k in range(n):
        hdg = -env.d_heading + k * ARC_STEP_DEG
        own_v = 150.0 * np.array([np.cos(np.deg2rad(hdg)), np.sin(np.deg2rad(hdg))])
        int_v = 150.0 * np.array([np.cos(np.deg2rad(180.0)), np.sin(np.deg2rad(180.0))])
        t = np.arange(0.0, 60.0 + 1e-9, 0.05)[:, None]
        sep = np.linalg.norm(near[None, :] + (int_v - own_v)[None, :] * t / 1852.0, axis=1)
        if abs(sep.min() - D_BLOCK_NM) < 0.02:
            continue
        expect = bool(sep.min() < D_BLOCK_NM)
        assert bool(blocked[k]) == expect, (
            f"probe {hdg:+.0f} deg: mask says {bool(blocked[k])}, "
            f"brute-force min separation {sep.min():.2f} NM vs {D_BLOCK_NM}")

    # Closer in, the whole window blocks. That is the correct answer -- there is no
    # heading inside +-45 deg that keeps 5.5 NM -- and it is the state the env's yield
    # rule exists for: traffic is hard only when satisfiable, so an empty joint window
    # releases the traffic constraints for that step rather than becoming a wall.
    place(b, 11.0, 0.0, 180.0)
    rel_c, hdgs_c, spds_c = env._intruder_state(ego)
    assert traffic_blocked_mask(0.0, 150.0, rel_c, hdgs_c, spds_c,
                                window_deg=env.d_heading, step_deg=ARC_STEP_DEG).all()

    # In-LOS exclusion: the caller passes an in-LOS co-player through unfiltered (it is
    # in the arrays), and the primitive is what drops it from the mask.
    place(b, 2.0, 0.0, 180.0)
    rel2, hdgs2, spds2 = env._intruder_state(ego)
    assert np.min(np.hypot(rel2[:, 0], rel2[:, 1])) < 5.0, (
        "the caller filtered an in-LOS co-player out of the arrays -- it must not")
    blocked2 = traffic_blocked_mask(0.0, 150.0, rel2, hdgs2, spds2,
                                    window_deg=env.d_heading, step_deg=ARC_STEP_DEG)
    assert not blocked2.any(), "an in-LOS co-player should be excluded from the mask"
    env.close()


# ================================================== 4. per-agent isolation
@check
def test_agent_iteration_order_changes_nothing():
    """§5.4a: permuting the agent order leaves every observation and reward identical."""
    a = _run_worker("order", {"reverse": False})
    b = _run_worker("order", {"reverse": True})
    assert len(a["steps"]) == len(b["steps"]) > 0
    for t, (sa, sb) in enumerate(zip(a["steps"], b["steps"])):
        assert set(sa["obs"]) == set(sb["obs"]), f"step {t}: agent sets differ"
        for agent in sa["obs"]:
            for k in sa["obs"][agent]:
                d = _max_abs_diff(sa["obs"][agent][k], sb["obs"][agent][k])
                assert d == 0.0, (
                    f"step {t} {agent}.{k}: agent iteration order changed the "
                    f"observation by {d:.3e} -- per-agent state is coupled")
            assert sa["rew"][agent] == sb["rew"][agent], (
                f"step {t} {agent}: reward changed with iteration order")


@check
def test_forcing_one_agents_latch_moves_no_other_agent():
    """§5.4b: the latch is per-agent state, not shared."""
    env = _build(n_agents=5)
    env.reset(seed=DEV_SEED)
    import bluesky as bs
    victim = env.agents[0]
    st = env._agent_state[victim]
    hdg = float(bs.traf.hdg[bs.traf.id2idx(victim)])
    # A latched interval the current geometry cannot possibly match exactly, so the
    # successor search has to run and the latch has to survive as *this agent's*.
    st._last_mask_latched = True
    st._last_latched_abs = (hdg - 7.0, hdg + 3.0)
    st._last_exec_hdg = hdg

    before = {a: env._agent_state[a].snapshot() for a in env.agents}
    for a in env.agents:
        env._get_obs(a)

    assert env._agent_state[victim]._arc_latched, "the forced latch did not survive"
    for a in env.agents:
        if a == victim:
            continue
        s = env._agent_state[a]
        assert not s._arc_latched, f"{a} latched because {victim} did"
        assert s._last_latched_abs is None, f"{a} inherited {victim}'s latched interval"
        assert not s._last_mask_latched, f"{a} inherited {victim}'s latch flag"
        assert before[a]["_last_mask_latched"] is False
    env.close()


@check
def test_per_agent_state_field_set_matches_the_single_agent_source():
    """§2.2: the audit is a parsed fact, not a transcription.

    The union of the single-agent classes' per-episode/per-step assignment sets must be
    exactly the multi-agent per-agent state's field set. A field added to the
    single-agent env and forgotten here would silently become shared.
    """
    import ast
    from bluesky_zoo.competition.competition_arcmask import _AgentArcState
    from bluesky_zoo.competition.competition_geo import _AgentGeoState

    def assigned(path, method):
        tree = ast.parse(open(os.path.join(REPO_ROOT, path)).read())
        names = set()
        found = False
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == method:
                found = True
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Assign):
                        for t in sub.targets:
                            for at in ast.walk(t):
                                if (isinstance(at, ast.Attribute)
                                        and isinstance(at.value, ast.Name)
                                        and at.value.id == "self"):
                                    names.add(at.attr)
        assert found, f"{path}: {method} not found -- the audit is stale"
        return names

    # MA_MASK_RECIP_ORDER.md §2 adds three per-agent fields that exist only here: that
    # order is a multi-agent eval-side preview and deliberately leaves the single-agent
    # env untouched, so there is nothing for them to correspond to. Named explicitly
    # rather than by relaxing the check to one direction -- the sa->ma direction is what
    # stops a new single-agent field silently becoming shared, and the ma->sa direction
    # is what stops transcription noise; both are still enforced outside this list.
    MA_ONLY_ARC_FIELDS = {"_arc_traffic_blocked_ctrl", "_traffic_exec_clear_ctrl",
                          "_arc_row_standon"}

    sa_arc = (assigned("bluesky_gym/envs/competition_env_shield.py", "_reset_shield_event")
              | assigned("bluesky_gym/envs/competition_env_arcmask.py", "_reset_arc_state"))
    ma_arc = set(_AgentArcState.all_slots())
    assert sa_arc == ma_arc - MA_ONLY_ARC_FIELDS, (
        f"arc state drifted: single-agent-only {sorted(sa_arc - ma_arc)}, "
        f"multi-agent-only {sorted(ma_arc - MA_ONLY_ARC_FIELDS - sa_arc)}")
    assert MA_ONLY_ARC_FIELDS <= ma_arc, (
        f"the allowlist is stale: {sorted(MA_ONLY_ARC_FIELDS - ma_arc)} no longer exist")

    sa_route = assigned("bluesky_gym/envs/competition_env_geodesic4.py", "_reset_route_state")
    ma_geo = set(_AgentGeoState.all_slots()) - ma_arc
    missing = sa_route - ma_geo
    assert not missing, f"route state fields not per-agent in the port: {sorted(missing)}"
    # The three extra fields are the ones the single-agent class keeps outside
    # `_reset_route_state`: the field itself, its one-entry D cache, and the
    # episode-level disconnected flag.
    assert ma_geo - sa_route == {"_field", "_D_cache_key", "_D_cache_val",
                                 "_geo_disconnected"}, sorted(ma_geo - sa_route)


# ================================================== 5. RNG pairing
@check
def test_seeded_scenario_stream_is_unchanged_by_the_port():
    """§5.5: the port must not perturb the seeded scenario sequence."""
    base = _run_worker("stream", {"tag": "ma_shaped"})
    port = _run_worker("stream", {"tag": TAG})
    assert base["stream"] == port["stream"], (
        "the seeded scenario sequence differs between the base MA env and the port -- "
        "something on the port's path drew from the env's rng")
    assert len(base["stream"]) >= 8


# ================================================== 6. snap-case bit equality
@check
def test_snap_case_route_keys_are_bit_equal_to_the_drift_keys():
    """§5.6: where the direct line is open, the route bearing IS the goal bearing."""
    env = _build()
    rng = np.random.default_rng(3)
    seen = 0
    for seed in (DEV_SEED, DEV_SEED + 1, DEV_SEED + 2):
        obs, _ = env.reset(seed=seed)
        for _ in range(25):
            if not env.agents:
                break
            for a in env.agents:
                if not env._agent_state[a]._last_route_snap:
                    continue
                seen += 1
                o = obs[a]
                assert float(o["route_cos"][0]) == float(o["cos_drift"][0]), (
                    f"{a}: snap-case route_cos {o['route_cos'][0]!r} != "
                    f"cos_drift {o['cos_drift'][0]!r}")
                assert float(o["route_sin"][0]) == float(o["sin_drift"][0]), (
                    f"{a}: snap-case route_sin {o['route_sin'][0]!r} != "
                    f"sin_drift {o['sin_drift'][0]!r}")
            obs, _, _, _, _ = env.step({a: rng.uniform(-1, 1, 2) for a in env.agents})
    assert seen > 20, f"only {seen} snap-case agent-steps observed -- test is vacuous"
    env.close()


# ================================================== 7. information boundary
@check
def test_get_obs_reads_no_other_agents_goal():
    """§5.7: the observation path dereferences only the observing agent's goal."""
    class _AuditedGoals(dict):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.reads = []

        def __getitem__(self, key):
            self.reads.append(key)
            return super().__getitem__(key)

    env = _build()
    env.reset(seed=DEV_SEED)
    audited = _AuditedGoals(env._goal)
    env._goal = audited
    for a in env.agents:
        audited.reads.clear()
        env._get_obs(a)
        others = sorted({k for k in audited.reads if k != a})
        assert not others, (
            f"_get_obs({a}) dereferenced other agents' goals: {others} -- the intent "
            f"boundary is broken (CLAUDE.md Information boundaries)")
        assert audited.reads, f"_get_obs({a}) read no goal at all -- the audit is inert"
    assert env.scenario.intruder_routes == [], (
        "this env has no scripted intruders; intruder_routes must be empty")
    env.close()


# ================================================== 8. single-agent suites green
@check
def test_single_agent_suites_still_pass():
    """§5.8: the port is additive; these suites are the detector for that claim."""
    for mod in ("scripts.test_arcmask", "scripts.test_geodesic",
                "scripts.test_actions", "scripts.test_geom"):
        proc = subprocess.run([sys.executable, "-m", mod], cwd=REPO_ROOT,
                              capture_output=True, text=True)
        assert proc.returncode == 0, (
            f"{mod} failed (rc={proc.returncode})\n{proc.stdout[-3000:]}\n{proc.stderr[-2000:]}")


# ===================================================================== workers
def _worker_probe(payload, side):
    """Record the geometry-derived observation keys at each probe position."""
    import bluesky as bs
    from core.scenario import Scenario

    sc = payload["scenario"]
    ego = payload["ego"]
    if side == "sa":
        from bluesky_gym.envs.competition_env_geodesic6 import CompetitionEnvArcMaskGeo6
        scen = Scenario(center=sc.center, sector=sc.sector, obstacles=sc.obstacles,
                        agents=[ego], intruder_routes=[])
        env = CompetitionEnvArcMaskGeo6(scenario=scen, n_intruders=0, n_obstacles=len(sc.obstacles),
                                        traffic_mask=True, per_obstacle_hulls=True,
                                        graded_yield=False)
        env.reset(seed=DEV_SEED)
        ac_id = env.agent
    else:
        from bluesky_zoo.competition.build import build_zoo_env
        scen = Scenario(center=sc.center, sector=sc.sector, obstacles=sc.obstacles,
                        agents=[ego] + list(payload["far"]), intruder_routes=[])
        env = build_zoo_env(TAG, scenario=scen, n_obstacles=len(sc.obstacles))
        env.reset(seed=DEV_SEED)
        ac_id = ego.ac_id

    out = {k: [] for k in ("arc_lo", "arc_hi", "arc_latched", "clearance_fan",
                           "inside_hull", "outside_sector", "route_cos", "route_sin",
                           "route_distance", "D", "route_snap", "route_degenerate")}
    idx = bs.traf.id2idx(ac_id)
    for lat, lon, hdg in payload["probes"]:
        bs.traf.lat[idx], bs.traf.lon[idx], bs.traf.hdg[idx] = lat, lon, hdg
        bs.traf.tas[idx] = 150.0
        obs = env._get_obs(ac_id)
        st = env if side == "sa" else env._agent_state[ac_id]
        for k in ("arc_lo", "arc_hi", "arc_latched", "inside_hull", "outside_sector",
                  "route_cos", "route_sin", "route_distance"):
            out[k].append(float(np.asarray(obs[k]).ravel()[0]))
        out["clearance_fan"].append([float(v) for v in np.asarray(obs["clearance_fan"])])
        out["D"].append(float(env._goal_dist_nm(ac_id)))
        out["route_snap"].append(float(bool(st._last_route_snap)))
        out["route_degenerate"].append(float(bool(st._last_route_degenerate)))
    env.close()
    return {"n": len(payload["probes"]), **out}


def _worker_order(payload):
    """One short rollout, optionally with the agent iteration order reversed."""
    from bluesky_zoo.competition.build import build_zoo_env
    env = build_zoo_env(TAG, n_agents=3)
    obs, _ = env.reset(seed=DEV_SEED)
    rng = np.random.default_rng(11)
    steps = []
    for _ in range(12):
        if not env.agents:
            break
        # Draw in a canonical order so both arms get the *same* action for the same
        # agent; only the order the env iterates them in is the variable under test.
        # (Drawing in `env.agents` order made the reversed arm hand different actions to
        # different agents from step 1 on, which is a different experiment entirely.)
        live = [a for a in env.possible_agents if a in env.agents]
        acts = {a: rng.uniform(-1.0, 1.0, size=2) for a in live}
        if payload["reverse"]:
            env.agents = list(reversed(env.agents))
            acts = {a: acts[a] for a in reversed(live)}
        obs, rew, _, _, _ = env.step(acts)
        steps.append({"obs": {a: {k: np.asarray(v).ravel().tolist()
                                  for k, v in o.items()} for a, o in obs.items()},
                      "rew": {a: float(r) for a, r in rew.items()}})
    env.close()
    return {"steps": steps}


def _worker_stream(payload):
    """The seeded scenario sequence, as a hashable digest per episode."""
    import hashlib
    from bluesky_zoo.competition.build import build_zoo_env
    env = build_zoo_env(payload["tag"])
    stream = []
    for i in range(10):
        env.reset(seed=DEV_SEED if i == 0 else None)
        sc = env.scenario
        blob = repr((sc.center, sc.sector,
                     [o.vertices for o in sc.obstacles],
                     [(a.ac_id, a.start, a.goal, a.heading, a.speed) for a in sc.agents]))
        stream.append(hashlib.sha1(blob.encode()).hexdigest())
    env.close()
    return {"stream": stream}


def _worker_main():
    p = argparse.ArgumentParser()
    p.add_argument("--worker", required=True)
    p.add_argument("--in", dest="in_path", required=True)
    p.add_argument("--out", dest="out_path", required=True)
    args = p.parse_args()
    with open(args.in_path, "rb") as f:
        payload = pickle.load(f)
    if args.worker == "probe_sa":
        result = _worker_probe(payload, "sa")
    elif args.worker == "probe_ma":
        result = _worker_probe(payload, "ma")
    elif args.worker == "order":
        result = _worker_order(payload)
    elif args.worker == "stream":
        result = _worker_stream(payload)
    else:
        raise ValueError(args.worker)
    with open(args.out_path, "w") as f:
        json.dump(result, f)


def main():
    failed = 0
    for fn in _checks:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
        except Exception as exc:            # noqa: BLE001 -- test runner
            failed += 1
            print(f"  FAIL  {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"{len(_checks) - failed}/{len(_checks)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    if "--worker" in sys.argv:
        _worker_main()
    else:
        sys.exit(main())
