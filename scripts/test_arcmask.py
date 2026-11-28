"""
Tier 0 unit tests for the WS-A arc-mask interval machinery (``WSA_SPEC.md`` §6).

Pure functions only -- no BlueSky stepping and no trained policy, so this runs in
seconds and is the first thing to re-run after touching ``core/safety_filter.py``.
The env-level checks (safety property, obs invariants, RNG pairing, the
one-geometry-evaluation-per-step rule) live in ``scripts/diag_arcmask.py``.

Two of the six tests are worth more than the other four:

* ``test_matches_path_clear`` is what makes §2's "the existing ``_path_clear``
  predicate **verbatim**" a checkable claim instead of an asserted one. The
  vectorised numpy mask and the original shapely predicate are compared probe for
  probe on real reset scenarios, which settles boundary tangency and non-convex
  sector geometry empirically rather than by argument.
* ``test_remap_fixed_point`` guards the escapability of the correction penalty.
  See ``core.safety_filter.remap_action``.

Run (from repo root):
    python -m scripts.test_arcmask
"""
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
from shapely.geometry import Polygon

from core.safety_filter import (
    SafetyFilter, build_mask_geometry, clear_mask, intervals_from_mask,
    containing_hull_index, containing_hull_indices, inside_hull_query,
    graded_yield_intervals, GRADED_YIELD_TIERS,
    first_hazard_distance, remap_action, escape_interval,
    probe_length_nm, ESCAPE_SWEEP_DEG, MIN_INTERVAL_DEG, NM2M,
    is_outside_sector, nearest_sector_point, sector_entry_distance, sector_return_interval,
    traffic_blocked_mask, traffic_fan_separation,
    TRAFFIC_HORIZON_S, D_BLOCK_NM, TRAFFIC_FAN_NORM_NM,
    _bound_angle, _clip_ray_convex, _unit_vectors,
)

WINDOW_DEG = 45.0
STEP_DEG = 1.0
# A speed chosen so that probe_length == tau_s NM exactly, which keeps the hand
# geometry below readable in NM rather than in metres-per-second.
SPEED_30NM = 30.0 * NM2M / 30.0


class _StubFilter:
    """Minimal stand-in for a reset ``SafetyFilter``, for hand-built geometry."""

    def __init__(self, hull_polys, sector_poly, tau_s=30.0):
        self._clusters = [{"hull": p} for p in hull_polys]
        self._sector = sector_poly
        self.tau_s = tau_s


def _square(north, east, half):
    return Polygon([(north - half, east - half), (north + half, east - half),
                    (north + half, east + half), (north - half, east + half)])


def _big_sector(half=200.0):
    return _square(0.0, 0.0, half)


# --------------------------------------------------------------------- tests
def test_square_ahead_gives_two_intervals():
    """A square hull dead ahead splits the reachable window into exactly two arcs."""
    geom = build_mask_geometry(_StubFilter([_square(10.0, 0.0, 2.0)], _big_sector()))
    own = np.array([0.0, 0.0])
    mask = clear_mask(own, 0.0, SPEED_30NM, WINDOW_DEG, STEP_DEG, geom, None)
    intervals = intervals_from_mask(mask, STEP_DEG)
    assert len(intervals) == 2, f"expected 2 intervals, got {len(intervals)}: {intervals}"
    (lo1, hi1), (lo2, hi2) = intervals
    assert lo1 == -WINDOW_DEG and hi2 == WINDOW_DEG, f"arcs should reach the window edges: {intervals}"
    # The square subtends +-atan2(2, 8) = +-14.04 deg at the closest corner pair.
    assert -15.0 <= hi1 <= -13.0, f"left arc ends at {hi1}, expected near -14"
    assert 13.0 <= lo2 <= 15.0, f"right arc starts at {lo2}, expected near +14"
    assert lo1 < lo2, "intervals must come back ascending in lo (tie-break 2 relies on it)"
    print(f"  square-ahead: {intervals} -- ok")


def test_inside_hull_yields_exit_intervals_only():
    """Inside a hull the predicate switches to exit-and-do-not-re-enter."""
    inner = _square(0.0, 0.0, 3.0)
    # A narrow slab to the north: reachable after exiting `inner`, so it blocks the
    # near-nose probes while the window edges stay clear.
    slab = Polygon([(10.0, -4.0), (50.0, -4.0), (50.0, 4.0), (10.0, 4.0)])
    geom = build_mask_geometry(_StubFilter([inner, slab], _big_sector()))
    own = np.array([0.0, 0.0])

    assert containing_hull_index(own, geom) == 0, "own position should be inside hull 0"

    # Normal mode from an interior point is structurally all-blocked: that is the
    # buffer trap the inside-hull mode exists to replace (Task 6's diagnosis).
    normal = clear_mask(own, 0.0, SPEED_30NM, WINDOW_DEG, STEP_DEG, geom, None)
    assert not normal.any(), "normal mode from inside a hull must block every probe"

    inside = clear_mask(own, 0.0, SPEED_30NM, WINDOW_DEG, STEP_DEG, geom, 0)
    intervals = intervals_from_mask(inside, STEP_DEG)
    assert inside.any(), "inside-hull mode must find an exit"
    assert not inside.all(), "the second hull must still block the near-nose probes"
    assert all(abs(lo) <= WINDOW_DEG and abs(hi) <= WINDOW_DEG for lo, hi in intervals)
    n_half = (len(inside) - 1) // 2
    assert not inside[n_half], "dead ahead runs into the slab and must be blocked"
    print(f"  inside-hull: {intervals} -- ok")


def test_mask_to_intervals_round_trip():
    """Hand-built masks, including the sub-3-degree discard rule."""
    def angles(n_half):
        return (np.arange(2 * n_half + 1) - n_half) * STEP_DEG

    n_half = 45
    m = np.zeros(2 * n_half + 1, dtype=bool)
    m[0:11] = True        # -45 .. -35, width 10
    m[20:24] = True       # -25 .. -22, width 3  (exactly at the threshold, kept)
    m[40:43] = True       # -5 .. -3,   width 2  (discarded)
    m[80:91] = True       # +35 .. +45, width 10
    got = intervals_from_mask(m, STEP_DEG)
    a = angles(n_half)
    want = [(a[0], a[10]), (a[20], a[23]), (a[80], a[90])]
    assert got == want, f"got {got}, want {want}"
    assert all((hi - lo) >= MIN_INTERVAL_DEG for lo, hi in got)

    assert intervals_from_mask(np.zeros(91, dtype=bool), STEP_DEG) == []
    assert intervals_from_mask(np.ones(91, dtype=bool), STEP_DEG) == [(-45.0, 45.0)]
    # A lone clear probe is width 0 and must not survive the discard rule.
    lone = np.zeros(91, dtype=bool); lone[45] = True
    assert intervals_from_mask(lone, STEP_DEG) == []
    print("  mask -> intervals round-trip (incl. 3-degree discard) -- ok")


def test_remap_monotone_linear():
    """`a -> exec_rel` is affine, hits both bounds, and is monotone non-decreasing."""
    rng = np.random.default_rng(7)
    for _ in range(200):
        lo, hi = np.sort(rng.uniform(-45.0, 45.0, size=2))
        assert abs(remap_action(-1.0, lo, hi) - lo) < 1e-12
        assert abs(remap_action(+1.0, lo, hi) - hi) < 1e-12
        a = np.sort(rng.uniform(-1.0, 1.0, size=9))
        vals = np.array([remap_action(x, lo, hi) for x in a])
        assert np.all(np.diff(vals) >= -1e-12), f"not monotone on [{lo}, {hi}]"
        # Affine: second differences vanish under evenly spaced inputs.
        even = np.linspace(-1.0, 1.0, 11)
        v = np.array([remap_action(x, lo, hi) for x in even])
        assert np.max(np.abs(np.diff(v, 2))) < 1e-9
    # Degenerate interval: one heading for every action.
    assert remap_action(-1.0, 7.0, 7.0) == remap_action(0.3, 7.0, 7.0) == 7.0
    print("  remap monotone/affine incl. endpoints and degenerate -- ok")


def test_remap_fixed_point():
    """Every interval admits a reachable action that incurs zero correction.

    This is the mechanism PLAN.md §3's success condition rests on. Without it the
    correction penalty is an unavoidable tax rather than something the policy can
    learn its way out of, and the failure would only show up as an unexplained
    regression after hours of training.
    """
    rng = np.random.default_rng(11)
    cases = [np.sort(rng.uniform(-45.0, 45.0, size=2)) for _ in range(500)]
    cases += [np.array([-45.0, 45.0]),          # identity map: every a is a fixed point
              np.array([12.0, 12.0]),           # degenerate
              np.array([-45.0, -45.0]), np.array([45.0, 45.0])]
    for lo, hi in cases:
        width = hi - lo
        if abs(width - 90.0) < 1e-12:
            for a in (-1.0, -0.25, 0.0, 0.6, 1.0):
                assert abs(remap_action(a, lo, hi) - 45.0 * a) < 1e-9
            continue
        a_star = (lo + hi) / (90.0 - width)
        assert abs(a_star) <= 1.0 + 1e-12, f"fixed point {a_star} unreachable on [{lo}, {hi}]"
        delta = remap_action(a_star, lo, hi) - 45.0 * a_star
        assert abs(delta) < 1e-9, f"fixed point off by {delta} deg on [{lo}, {hi}]"
    print(f"  remap fixed point reachable and exact on {len(cases)} intervals -- ok")


def test_matches_path_clear(n_positions=120, seed=2024):
    """Vectorised `clear_mask` == shapely `_path_clear`, probe for probe.

    Real reset scenarios, real buffered hulls, real sector -- including sample
    positions that land inside a hull, where `_path_clear` is structurally
    all-blocked and the mask (in normal mode) must reproduce that exactly.
    """
    from bluesky_gym.envs.competition_env_shield import CompetitionEnvShield

    env = CompetitionEnvShield()
    rng = np.random.default_rng(seed)
    total = mismatches = inside_samples = 0
    try:
        for ep in range(4):
            env.reset(seed=seed if ep == 0 else None)
            sf = env._shield
            geom = build_mask_geometry(sf)
            lo_nm = np.min(np.asarray(sf._sector.exterior.coords), axis=0)
            hi_nm = np.max(np.asarray(sf._sector.exterior.coords), axis=0)
            length = probe_length_nm(SPEED_30NM, geom)
            for _ in range(n_positions // 4):
                own = rng.uniform(lo_nm, hi_nm)
                hdg = rng.uniform(-180.0, 180.0)
                if containing_hull_index(own, geom) is not None:
                    inside_samples += 1
                got = clear_mask(own, hdg, SPEED_30NM, WINDOW_DEG, STEP_DEG, geom, None)
                n_half = (len(got) - 1) // 2
                for k, val in enumerate(got):
                    want = sf._path_clear(own, hdg + (k - n_half) * STEP_DEG, length)
                    total += 1
                    if bool(val) != bool(want):
                        mismatches += 1
                        if mismatches <= 5:
                            print(f"    MISMATCH own={own} hdg={hdg + (k - n_half) * STEP_DEG:.1f} "
                                  f"vectorised={bool(val)} shapely={bool(want)}")
    finally:
        env.close()
    rate = mismatches / max(total, 1)
    print(f"  path_clear equivalence: {total} probe comparisons, {inside_samples} "
          f"inside-hull sample positions, {mismatches} mismatches ({rate:.2e})")
    assert mismatches == 0, f"{mismatches}/{total} probes disagree with shapely _path_clear"


def test_fan_inside_hull_is_exit_distance():
    """The fan's inside-hull mode reports the way out, not a wall of zeros."""
    inner = _square(0.0, 0.0, 3.0)
    slab = Polygon([(10.0, -4.0), (50.0, -4.0), (50.0, 4.0), (10.0, 4.0)])
    geom = build_mask_geometry(_StubFilter([inner, slab], _big_sector()))
    own = np.array([0.0, 0.0])
    hdgs = np.arange(16, dtype=np.float64) * 22.5
    d = first_hazard_distance(own, hdgs, 30.0, geom, 0)
    assert np.all(d > 0.0), "inside-hull fan must not degenerate to all zeros"
    assert np.all(d <= 3.0 * np.sqrt(2.0) + 1e-9), f"exit distances exceed the hull: {d}"
    # Outside the same hull the fan reads the hazard, not the exit.
    far = np.array([-20.0, 0.0])
    assert containing_hull_index(far, geom) is None
    d_out = first_hazard_distance(far, hdgs, 30.0, geom, None)
    assert abs(d_out[0] - 17.0) < 1e-6, f"north bin should hit the hull at 17 NM, got {d_out[0]}"
    print(f"  fan inside-hull exit distances {np.round(d, 2)} -- ok")


def test_escape_interval_points_at_nearest_boundary():
    """The recovery steers the shortest way out, clamped into the reachable window.

    Deeper than the probe reach nothing exits within `tau_s`, the interval list is
    empty and the beyond-window search finds nothing either -- the state where the
    pre-fix rule returned `(0, 0)` and flew straight on. The replacement must pick
    the minimum-exit direction, which for a convex hull and an interior point is the
    direction of the nearest boundary point.
    """
    hull = _square(0.0, 0.0, 10.0)          # +-10 NM, far larger than any probe reach
    geom = build_mask_geometry(_StubFilter([hull], _big_sector()))

    # own at (3, 0): nearest boundary is the north edge, 7 NM away, bearing 0 deg.
    own = np.array([3.0, 0.0])
    assert containing_hull_index(own, geom) == 0
    for hdg, want_rel in ((0.0, 0.0), (20.0, -20.0), (90.0, -45.0)):
        (lo, hi), reason = escape_interval(own, hdg, SPEED_30NM, WINDOW_DEG, geom, 0)
        assert reason == "escape", reason
        assert lo == hi, f"escape must be a degenerate interval, got ({lo}, {hi})"
        assert abs(lo - want_rel) <= ESCAPE_SWEEP_DEG, (
            f"hdg {hdg}: escape rel {lo}, expected ~{want_rel} (nearest boundary is due north)")
    # Heading exactly opposite the escape bearing: both turn directions reach it
    # equally, and _bound_angle's half-open [-180, 180) picks left. Either is
    # correct; what matters is that it is a full-window turn and is deterministic.
    (lo, _), _ = escape_interval(own, 180.0, SPEED_30NM, WINDOW_DEG, geom, 0)
    assert abs(abs(lo) - WINDOW_DEG) < 1e-9, f"expected a full +-45 turn, got {lo}"
    (again, _), _ = escape_interval(own, 180.0, SPEED_30NM, WINDOW_DEG, geom, 0)
    assert again == (lo, lo)[0], "escape direction must be deterministic at the 180-deg tie"

    # own at (0, 4): nearest boundary is the east edge, 6 NM away, bearing +90 deg.
    own = np.array([0.0, 4.0])
    (lo, _), _ = escape_interval(own, 90.0, SPEED_30NM, WINDOW_DEG, geom, 0)
    assert abs(lo) <= ESCAPE_SWEEP_DEG, f"escape rel {lo}, expected ~0 when already heading east"

    # Executing the escape must actually reduce depth, unlike holding heading.
    def depth(p):
        n, d = geom["hulls"][0]
        return float(np.min(d - n @ p))
    own = np.array([3.0, 0.0])
    (rel, _), _ = escape_interval(own, 0.0, SPEED_30NM, WINDOW_DEG, geom, 0)
    step_nm = 0.81                                    # ~150 m/s over a 10 s decision
    moved = own + step_nm * np.array([np.cos(np.deg2rad(rel)), np.sin(np.deg2rad(rel))])
    assert depth(moved) < depth(own) - 0.5, (
        f"escape did not reduce depth: {depth(own):.2f} -> {depth(moved):.2f} NM")

    # Outside any hull there is no defined shortest way out; hold heading, as before.
    (lo, hi), reason = escape_interval(np.array([50.0, 50.0]), 0.0, SPEED_30NM,
                                       WINDOW_DEG, geom, None)
    assert (lo, hi, reason) == (0.0, 0.0, "no_clear")
    print("  escape interval targets the nearest boundary, clamps to the window, "
          "reduces depth -- ok")


def _entry_cone_mask(own, verts, hdgs):
    """Analytic: which headings from `own` ever reach the polygon (finite entry)."""
    return np.isfinite(sector_entry_distance(own, hdgs, {"sector": verts}))


def test_sector_return_projection_enters():
    """§2b.2: the projection heading always enters, from any exterior point."""
    sector = _square(0.0, 0.0, 10.0)
    geom = build_mask_geometry(_StubFilter([], sector))
    verts = geom["sector"]
    for own in (np.array([20.0, 0.0]), np.array([0.0, -18.0]), np.array([14.0, 13.0]),
                np.array([-25.0, 4.0]), np.array([10.5, 10.5])):
        assert is_outside_sector(own, geom), f"{own} should be outside"
        foot, dist = nearest_sector_point(own, geom)
        brg = float(np.degrees(np.arctan2(foot[1] - own[1], foot[0] - own[0])))
        d = sector_entry_distance(own, np.array([brg]), geom)[0]
        assert np.isfinite(d), f"projection heading from {own} does not enter"
        assert abs(d - dist) < 1e-6, f"entry at {d}, projection distance {dist}"
        (lo, hi), reason = sector_return_interval(own, 0.0, WINDOW_DEG, geom)
        assert reason == "sector_return" and lo == hi and abs(lo) <= WINDOW_DEG
    print("  sector return: projection enters, distance matches, interval degenerate -- ok")


def test_sector_entry_excludes_non_cone_rays():
    """§2b.3, the naive-mirror trap: non-entering rays are infinite, never clamped."""
    sector = _square(0.0, 0.0, 10.0)
    geom = build_mask_geometry(_StubFilter([], sector))
    own = np.array([20.0, 0.0])                       # due north of the square
    hdgs = np.arange(0.0, 360.0, 1.0)
    d = sector_entry_distance(own, hdgs, geom)
    assert np.isinf(d).any(), "no ray was marked infeasible -- the exclusion is not happening"
    assert np.isfinite(d).any(), "no ray enters at all"
    # Analytic cone: corners (10,+-10) subtend +-135 deg, so |bearing| > 135 enters.
    ang = np.array([abs(_bound_angle(h)) for h in hdgs])
    want = ang > 135.0 + 1e-9
    got = np.isfinite(d)
    disagree = int((want != got).sum())
    assert disagree <= 2, f"{disagree} headings disagree with the analytic entry cone"
    # The contrast that matters: the hull escape's every-heading-exits vs this.
    hull_geom = build_mask_geometry(_StubFilter([_square(0.0, 0.0, 10.0)], _big_sector()))
    n, o = hull_geom["hulls"][0]
    _, t_exit, valid = _clip_ray_convex(np.array([0.0, 0.0]), _unit_vectors(hdgs), n, o)
    assert valid.all() and np.isfinite(t_exit).all(), \
        "inside a hull every heading must exit -- that is the asymmetry being pinned"
    print(f"  sector entry cone: {int(np.isfinite(d).sum())}/360 headings enter, rest infinite; "
          f"inside a hull 360/360 exit -- ok")


def test_entry_cone_nonempty_for_random_exterior_points():
    """§2b.4: 'no entry direction found' must be unreachable, not merely rare."""
    rng = np.random.default_rng(3)
    sector = _square(0.0, 0.0, 10.0)
    geom = build_mask_geometry(_StubFilter([], sector))
    hdgs = np.arange(0.0, 360.0, 1.0)
    n_out = 0
    for _ in range(1000):
        own = rng.uniform(-120.0, 120.0, size=2)
        if not is_outside_sector(own, geom):
            continue
        n_out += 1
        assert np.isfinite(sector_entry_distance(own, hdgs, geom)).any(), \
            f"empty entry cone at {own} -- structurally impossible, so this is a bug"
        assert sector_return_interval(own, 0.0, WINDOW_DEG, geom)[1] == "sector_return", \
            f"sector_return_impossible at {own}"
    print(f"  entry cone nonempty on all {n_out} random exterior points -- ok")


def test_mode_precedence_both_flags():
    """§2b.7: a buffered hull can straddle the sector edge; inside-hull wins."""
    sector = _square(0.0, 0.0, 10.0)
    hull = _square(12.0, 0.0, 4.0)                    # spans north 8..16, straddles the edge
    geom = build_mask_geometry(_StubFilter([hull], sector))
    own = np.array([13.0, 0.0])
    assert containing_hull_index(own, geom) == 0, "own should be inside the hull"
    assert is_outside_sector(own, geom), "own should also be outside the sector"
    hdgs = np.arange(16, dtype=np.float64) * 22.5
    fan_hull = first_hazard_distance(own, hdgs, 60.0, geom, 0, outside_sector=True)
    assert np.all(fan_hull <= 4.0 * np.sqrt(2.0) + 1e-9), \
        f"with both flags the fan must use hull-exit distances, got {fan_hull}"
    fan_sector = first_hazard_distance(own, hdgs, 60.0, geom, None, outside_sector=True)
    assert fan_sector.max() > 4.0 * np.sqrt(2.0), "sector mode should read further than hull exit"
    print("  mode precedence: both flags set, inside-hull governs the fan -- ok")


def test_fan_saturation_outside_sector():
    """§2b.6: rays that never enter saturate at 1.0, and only those."""
    sector = _square(0.0, 0.0, 10.0)
    geom = build_mask_geometry(_StubFilter([], sector))
    own = np.array([20.0, 0.0])
    hdgs = np.arange(16, dtype=np.float64) * 22.5
    D = 60.0
    fan = np.clip(first_hazard_distance(own, hdgs, D, geom, None, outside_sector=True) / D, 0, 1)
    enters = np.isfinite(sector_entry_distance(own, hdgs, geom))
    assert np.allclose(fan[~enters], 1.0), f"non-entering bins must saturate: {fan[~enters]}"
    assert np.all(fan[enters] < 1.0), f"entering bins must read short: {fan[enters]}"
    assert enters.sum() > 0 and (~enters).sum() > 0, "synthetic case must exercise both"
    print(f"  fan outside sector: {int(enters.sum())}/16 bins finite, "
          f"{int((~enters).sum())} saturated at 1.0 by design -- ok")


def test_env_level_sector_return():
    """End-to-end: place the aircraft far outside the sector and let the env recover.

    The unit tests above cover the geometry; this covers the wiring -- flag, reason,
    counter, and that the executed heading actually closes the excursion. It needs a
    forced state because no policy reaches it in a short rollout: a random policy never
    gets more than ~1 NM outside (measured), and the trained 155-dim model predates the
    `outside_sector` key so it cannot be loaded here.
    """
    import bluesky as bs
    from bluesky_gym.envs.competition_env_arcmask import CompetitionEnvArcMask
    from bluesky_gym.envs.common import functions as fn
    from shapely.geometry import Point

    env = CompetitionEnvArcMask()
    try:
        env.reset(seed=2024)
        sector = env._shield._sector
        centre = np.array(sector.centroid.coords[0])
        # 30 NM beyond the boundary, straight out from the centroid -- well past the
        # ~2.4 NM probe reach, so every ordinary probe is blocked.
        far = centre + (np.array(sector.exterior.coords[0]) - centre) * 1.0
        out_nm = centre + (far - centre) / np.linalg.norm(far - centre) * \
            (np.linalg.norm(far - centre) + 30.0)
        lat, lon = fn.nm_to_latlong(env._shield._center, out_nm)
        idx = bs.traf.id2idx(env.agent)
        bs.traf.lat[idx], bs.traf.lon[idx] = lat, lon
        bs.traf.hdg[idx] = float(np.degrees(np.arctan2(*(out_nm - centre)[::-1])))  # facing out

        obs = env._get_obs(env.agent)            # refresh the cache at the new position
        assert float(obs["outside_sector"][0]) == 1.0, "outside_sector flag not set"
        assert float(obs["inside_hull"][0]) == 0.0, "should not be inside a hull out here"
        assert env._arc_reason == "sector_return", \
            f"expected sector_return, got {env._arc_reason!r}"
        assert np.all((np.asarray(obs["clearance_fan"]) >= 0) &
                      (np.asarray(obs["clearance_fan"]) <= 1))

        d0 = sector.distance(Point(env._own_nm(idx)))
        for _ in range(25):
            env.step(np.array([0.0, 0.0]))       # any action: the interval is degenerate
            if env._arc_reason != "sector_return":
                break
        d1 = sector.distance(Point(env._own_nm(bs.traf.id2idx(env.agent))))
        assert env._arc_sector_impossible_steps == 0, "sector_return_impossible fired"
        assert env._arc_sector_return_steps > 0, "counter did not move"
        assert d1 < d0 - 1.0, f"excursion did not close: {d0:.2f} -> {d1:.2f} NM"
        print(f"  env-level sector return: {d0:.1f} -> {d1:.1f} NM outside over "
              f"{env._arc_sector_return_steps} recovery steps, impossible=0 -- ok")
    finally:
        env.close()


def test_pos_norm_rescale():
    """The arc-mask env really does carry ``pos_norm=1e5``.

    This is the deliberate second variable in the WS-A arm and the thing the
    write-up's attribution caveat rests on, but nothing else checks it:
    ``IntruderObservation.space()`` is ``Box(-inf, inf)``, so a silent revert to
    the 1e6 default would pass every shape and containment test.

    One env only -- BlueSky is a process-global singleton, so the reference
    observation is built from a second ``IntruderObservation`` reading the same
    live traffic rather than from a second env.
    """
    from bluesky_gym.envs.competition_env_arcmask import CompetitionEnvArcMask, ARC_POS_NORM
    from core.observations import IntruderObservation

    env = CompetitionEnvArcMask()
    try:
        assert env.intruder_obs.pos_norm == ARC_POS_NORM == 1e5, (
            f"env carries pos_norm={env.intruder_obs.pos_norm}, expected 1e5")
        obs, _ = env.reset(seed=2024)
        rng = np.random.default_rng(0)
        for _ in range(20):
            obs, _, term, trunc, _ = env.step(rng.uniform(-1.0, 1.0, size=2))
            if term or trunc:
                obs, _ = env.reset()
        reference = IntruderObservation(n=env.intruder_obs.n, sort_by="distance",
                                        frame="body", pos_norm=1_000_000)
        ref = reference.observe(env.agent)
        for key in ("x_r", "y_r"):
            live, base = np.asarray(obs[key]), np.asarray(ref[key])
            occupied = np.abs(base) > 1e-12
            assert occupied.any(), "no live intruders to compare against"
            ratio = live[occupied] / base[occupied]
            assert np.allclose(ratio, 10.0, rtol=1e-9), (
                f"{key}: pos_norm ratio {ratio} != 10, so the rescale is not in effect")
        scale = np.max(np.abs(np.asarray(obs["x_r"])))
        print(f"  pos_norm rescale in effect (x_r/y_r exactly 10x the 1e6 default; "
              f"max |x_r| = {scale:.3f}) -- ok")
    finally:
        env.close()


# ---------------------------------------------------------------------------
# WSA_SPEC §2c -- the velocity-obstacle traffic mask.
#
# The static tests above lean on a speed chosen to make probe_length readable in
# NM. These lean on one chosen to make the *cone* readable: at 0.5 NM/s the own
# aircraft covers 30 NM in the 60 s horizon, so a stationary intruder's blocked
# set is the plain angular half-width arcsin(D_BLOCK/d) and can be checked
# against a closed form rather than against another implementation. Real own
# speed (150 m/s -> 4.86 NM in 60 s) never reaches CPA against anything far
# enough away to escape the in-LOS exclusion, so the clean cone does not exist
# there; that is a fact about the deployed geometry, not about the code, and the
# reference test below covers the deployed regime by brute force instead.
# ---------------------------------------------------------------------------

FAST_MS = 0.5 * NM2M            # 0.5 NM/s -> 30 NM reach over TRAFFIC_HORIZON_S
CRUISE_MS = 150.0               # the task's actual ac_spd


def _traffic_offsets(window_deg=WINDOW_DEG, step_deg=STEP_DEG):
    n_half = int(round(window_deg / step_deg))
    return np.arange(-n_half, n_half + 1, dtype=np.float64) * step_deg


def _bearing_pos(brg_deg, dist_nm):
    """Relative position of a contact at ``brg_deg`` true, ``dist_nm`` away."""
    rad = np.deg2rad(brg_deg)
    return [dist_nm * np.cos(rad), dist_nm * np.sin(rad)]


def _min_sep_sampled(rel, own_hdg, own_ms, int_hdg, int_ms, dt, horizon=TRAFFIC_HORIZON_S):
    """Brute-force minimum separation by time sampling. The reference."""
    t = np.arange(0.0, horizon + 0.5 * dt, dt)
    v = (_unit_vectors(int_hdg) * (int_ms / NM2M)
         - _unit_vectors(own_hdg) * (own_ms / NM2M))
    return float(np.min(np.linalg.norm(np.asarray(rel)[None, :] + v[None, :] * t[:, None],
                                       axis=1)))


def test_traffic_head_on_symmetric_cone():
    """§2c.2: a contact dead ahead blocks a cone, and mirror geometry mirrors it."""
    offsets = _traffic_offsets()

    # (a) stationary contact 20 NM dead ahead: the blocked set is exactly the
    # angular half-width arcsin(D_BLOCK / d), because own reach (30 NM) exceeds
    # the along-track distance to CPA at every angle in the window.
    d_nm = 20.0
    mask = traffic_blocked_mask(0.0, FAST_MS, [[d_nm, 0.0]], [0.0], [0.0],
                                WINDOW_DEG, STEP_DEG)
    half = np.degrees(np.arcsin(D_BLOCK_NM / d_nm))
    expected = np.abs(offsets) <= np.floor(half)
    assert np.array_equal(mask, expected), \
        f"cone bounds off: blocked {offsets[mask].min():.0f}..{offsets[mask].max():.0f}, " \
        f"analytic half-width {half:.2f} deg"

    # (b) genuine head-on at the deployed speeds -- contact closing along the line
    # of sight. The geometry is mirror-symmetric about the nose, so the mask must
    # be too, exactly. 14 NM is chosen to sit inside the reachable band: at cruise
    # the pair closes at most 2*150 m/s * 60 s = 9.7 NM, so nothing beyond ~15 NM
    # can be blocked at all and nothing much inside ~12 NM leaves the window
    # anything clear. That narrowness is a real property of the deployed geometry
    # and is why §2c.4's yield rule is load-bearing rather than defensive.
    mask = traffic_blocked_mask(0.0, CRUISE_MS, [[14.0, 0.0]], [180.0], [CRUISE_MS],
                                WINDOW_DEG, STEP_DEG)
    assert mask[len(mask) // 2], "head-on contact does not block straight ahead"
    assert not mask.all(), "head-on contact blocked the entire window"
    assert np.array_equal(mask, mask[::-1]), "head-on cone is not symmetric"
    assert np.all(np.diff(np.flatnonzero(mask)) == 1), "blocked set is not contiguous"
    print(f"  head-on: analytic cone +-{np.floor(half):.0f} deg matched exactly; "
          f"closing cone symmetric, width {int(mask.sum())} of {len(mask)} probes -- ok")


def test_traffic_crossing_is_one_sided():
    """§2c.2: a crossing contact blocks the side it is crossing into, not both."""
    offsets = _traffic_offsets()
    # 25 NM dead ahead, tracking east at cruise speed while own runs at the
    # synthetic 0.5 NM/s: own gets there, and the contact has moved right by the
    # time it does, so the blocked cone must sit right of the nose rather than on
    # it. (The deployed-speed version of this case blocks nothing at all -- own
    # covers 4.9 NM in the horizon and a perpendicular contact does not close.)
    mask = traffic_blocked_mask(0.0, FAST_MS, [[25.0, 0.0]], [90.0], [CRUISE_MS],
                                WINDOW_DEG, STEP_DEG)
    assert mask.any(), "crossing contact blocks nothing"
    assert not mask.all(), "crossing contact blocked the entire window"
    blocked = offsets[mask]
    assert np.all(np.diff(np.flatnonzero(mask)) == 1), "blocked set is not contiguous"
    assert not np.array_equal(mask, mask[::-1]), "crossing cone came out symmetric"
    assert blocked.mean() > 2.0, f"cone not shifted toward the crossing: {blocked.mean():.1f}"
    assert blocked.min() > -WINDOW_DEG, "cone reaches the far edge of the window"
    # Stationary contact 30 deg off the nose: the analytic one-sided case.
    mask = traffic_blocked_mask(0.0, FAST_MS, [_bearing_pos(30.0, 20.0)], [0.0], [0.0],
                                WINDOW_DEG, STEP_DEG)
    half = np.degrees(np.arcsin(D_BLOCK_NM / 20.0))
    assert not mask[offsets <= 0].any(), "off-nose contact blocked the opposite side"
    assert abs(offsets[mask].min() - np.ceil(30.0 - half)) <= 1.0, "near edge misplaced"
    print(f"  crossing: cone centred at {blocked.mean():+.1f} deg (nose = 0), "
          f"off-nose contact blocks {offsets[mask].min():.0f}..{offsets[mask].max():.0f} "
          f"deg only -- ok")


def test_traffic_in_los_excluded():
    """§2c.3: a contact already inside D_BLOCK contributes nothing to the mask.

    Not a nicety -- an aircraft inside the ring is inside it at t=0 for *every*
    candidate heading, so including it would block the entire window at the one
    moment steering authority matters most.
    """
    near = [[4.0, 0.0]]                                  # 4 NM < D_BLOCK = 5.5
    far = [[12.0, 0.0]]
    alone = traffic_blocked_mask(0.0, CRUISE_MS, near, [180.0], [CRUISE_MS],
                                 WINDOW_DEG, STEP_DEG)
    assert not alone.any(), f"in-LOS contact blocked {int(alone.sum())} probes"

    far_only = traffic_blocked_mask(0.0, CRUISE_MS, far, [180.0], [CRUISE_MS],
                                    WINDOW_DEG, STEP_DEG)
    both = traffic_blocked_mask(0.0, CRUISE_MS, near + far, [180.0, 180.0],
                                [CRUISE_MS, CRUISE_MS], WINDOW_DEG, STEP_DEG)
    assert np.array_equal(both, far_only), "the in-LOS contact changed the mask"
    # The 0.5 NM band between the scored ring (5 NM) and D_BLOCK (5.5) counts as
    # in-LOS for masking while the metric has charged nothing. Asserted, not fixed.
    band = traffic_blocked_mask(0.0, CRUISE_MS, [[5.2, 0.0]], [180.0], [CRUISE_MS],
                                WINDOW_DEG, STEP_DEG)
    assert not band.any(), "the 5.0-5.5 NM band is not being excluded"
    print(f"  in-LOS exclusion: near contact blocks 0 probes, far contact "
          f"{int(far_only.sum())}, union identical to far-alone -- ok")


def test_traffic_cpa_matches_brute_force():
    """The closed-form CPA against time sampling, 1000 random pairs.

    The mask returns a boolean, not a distance, so the closed-form minimum is
    recovered by bisecting on ``d_block_nm`` -- monotone by construction, and
    bracketed above by the current separation so the bisection never wanders into
    the in-LOS exclusion branch and reads the resulting ``False`` as "no conflict".

    Two grids, deliberately. dt=0.01 s is the accuracy reference: agreement there
    is a statement about the algebra. dt=1 s -- the simulator's own sampling rate,
    and the resolution the work order named -- can only be checked one-sided: a
    grid minimum is never below the true minimum, and at 300 m/s closure the grid
    error alone is ~0.08 NM, well above any 0.01 NM tolerance. Recording the
    tension rather than loosening the tolerance to hide it.
    """
    rng = np.random.default_rng(11)
    worst_fine = worst_coarse = 0.0
    for _ in range(1000):
        d0 = float(rng.uniform(D_BLOCK_NM, 40.0))
        rel = _bearing_pos(float(rng.uniform(-180.0, 180.0)), d0)
        own_hdg = float(rng.uniform(-180.0, 180.0))
        own_ms = float(rng.uniform(100.0, 250.0))
        int_hdg = float(rng.uniform(-180.0, 180.0))
        int_ms = float(rng.uniform(100.0, 250.0))

        lo, hi = 0.0, d0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            blocked = traffic_blocked_mask(own_hdg, own_ms, [rel], [int_hdg], [int_ms],
                                           0.0, 1.0, d_block_nm=mid)[0]
            lo, hi = (lo, mid) if blocked else (mid, hi)
        closed_form = 0.5 * (lo + hi)

        fine = _min_sep_sampled(rel, own_hdg, own_ms, int_hdg, int_ms, 0.01)
        coarse = _min_sep_sampled(rel, own_hdg, own_ms, int_hdg, int_ms, 1.0)
        worst_fine = max(worst_fine, abs(closed_form - fine))
        worst_coarse = max(worst_coarse, closed_form - coarse)

    assert worst_fine < 0.01, f"closed form vs dt=0.01 s grid: {worst_fine:.4f} NM"
    assert worst_coarse < 1e-6, \
        f"closed form exceeded the dt=1 s grid minimum by {worst_coarse:.6f} NM"
    print(f"  CPA vs brute force, 1000 pairs: max |closed form - dt=0.01 s| = "
          f"{worst_fine:.5f} NM; never above the dt=1 s grid minimum -- ok")


def test_traffic_route_boundary():
    """Tier 0 integrity check, extended to the traffic mask (WSA_SPEC §2c.1).

    The velocity-obstacle predictor is the one piece of this project with an
    obvious incentive to cheat: ``scenario.intruder_routes`` holds every
    intruder's complete future waypoint list, and reading it would turn a
    constant-velocity guess into perfect foresight. ``test_geom.py`` asserts the
    boundary for the geometry observation; this asserts it for the mask, which is
    a different code path and the one that post-dates that test.

    Poison the attribute and drive a full ``step()`` -- the observation (where the
    mask **and, since stage 2, the traffic fan** are evaluated) and the action
    (where the cache is consumed). The fan is the newer temptation of the two: it
    reports predicted separation, and future waypoints would make that prediction
    exact.
    """
    import bluesky as bs
    from bluesky_gym.envs.competition_env_arcmask import CompetitionEnvArcMask

    class Boom(list):
        def __getitem__(self, i):
            raise AssertionError("the traffic mask dereferenced intruder_routes")

        def __iter__(self):
            raise AssertionError("the traffic mask iterated intruder_routes")

    env = CompetitionEnvArcMask(traffic_mask=True)
    try:
        env.reset(seed=2024)
        saved = env.scenario.intruder_routes
        env.scenario.intruder_routes = Boom(saved)
        try:
            for _ in range(5):
                env._get_obs(env.agent)
                env.step(np.array([0.3, 0.0]))
        finally:
            env.scenario.intruder_routes = saved
    finally:
        env.close()
    print("  route boundary: mask + action ran 5 steps against a poisoned "
          "intruder_routes -- ok")


def test_env_level_traffic_yield():
    """§2c.4/§2c.5, end-to-end: traffic yields when it would empty the window.

    The rule that stops an intrusion -- a per-second price -- from being converted
    into a trap, which is the sector-departure lesson applied in advance. Forced
    rather than sampled: surrounding the ownship closely enough that all 91 probes
    are traffic-blocked is not a state a rollout reliably produces.
    """
    import bluesky as bs
    from bluesky_gym.envs.competition_env_arcmask import CompetitionEnvArcMask
    from bluesky_gym.envs.common import functions as fn
    from core.safety_filter import clear_mask as _clear_mask

    def _surround(env):
        """Ring the ownship with converging contacts just outside the LOS ring."""
        idx = bs.traf.id2idx(env.agent)
        own_nm = env._own_nm(idx)
        hdg = float(bs.traf.hdg[idx])
        for k, int_id in enumerate(env.intruder_ids):
            j = bs.traf.id2idx(int_id)
            if j < 0:
                continue
            brg = hdg + (k * 36.0)                     # spread over the full circle
            pos = own_nm + np.array(_bearing_pos(brg, 6.0))
            lat, lon = fn.nm_to_latlong(env._shield._center, pos)
            bs.traf.lat[j], bs.traf.lon[j] = lat, lon
            bs.traf.hdg[j] = _bound_angle(brg + 180.0)  # closing on the ownship
        return own_nm, hdg

    env = CompetitionEnvArcMask(traffic_mask=True)
    try:
        env.reset(seed=2024)
        own_nm, hdg = _surround(env)
        speed = float(bs.traf.tas[bs.traf.id2idx(env.agent)])
        static = _clear_mask(own_nm, hdg, speed, env.d_heading, 1.0, env._arc_geom,
                             containing_hull_index(own_nm, env._arc_geom))
        assert static.any(), "static geometry already blocks the window -- bad test state"

        env._get_obs(env.agent)
        assert env._arc_traffic_frac == 1.0, \
            f"traffic blocked only {env._arc_traffic_frac:.2f} of the window"
        assert env._arc_traffic_yield, "yield rule did not fire on a fully blocked window"
        assert env._arc_reason is None, \
            f"a yield reached the static recovery chain: reason={env._arc_reason!r}"
        assert env._arc_intervals == intervals_from_mask(static, 1.0), \
            "yielded intervals are not the static-only ones"
    finally:
        env.close()

    # Negative control: identical forced state, traffic mask off -> no yield, and
    # the same static intervals arrived at without the rule firing at all.
    env = CompetitionEnvArcMask(traffic_mask=False)
    try:
        env.reset(seed=2024)
        _surround(env)
        env._get_obs(env.agent)
        assert not env._arc_traffic_yield, "yield fired with the traffic mask off"
        assert env._arc_traffic_frac == 0.0, "traffic fraction nonzero with the mask off"
        assert env._arc_traffic_blocked is None, "traffic mask evaluated while off"
        assert env._arc_traffic_calls == 0, "traffic mask called while off"
    finally:
        env.close()
    print("  env-level yield: window 100% traffic-blocked, static intervals stood, "
          "no recovery reason; mask-off control clean -- ok")


# ---------------------------------------------------------------------------
# WSA_SPEC §2c.6 -- the traffic fan (stage 2). Same predictor as the mask,
# reduced with min instead of thresholded with any, and deliberately NOT
# subject to the in-LOS exclusion.
# ---------------------------------------------------------------------------

FAN_BINS_16 = 16


def _fan_headings(own_hdg=0.0, n=FAN_BINS_16):
    """The env's fan bin layout: n bins every 360/n deg, first one on the nose."""
    return own_hdg + np.arange(n, dtype=np.float64) * (360.0 / n)


def test_traffic_fan_head_on_analytic():
    """A head-on contact puts a hand-computable value in the nose bin.

    Both aircraft on the same line closing at ``v_own + v_int``, so over the 60 s
    horizon the separation shrinks by exactly that much and, as long as it has not
    passed through zero, the minimum is the value at t = H. Nothing to integrate.
    """
    d0, own_ms, int_ms = 14.0, CRUISE_MS, CRUISE_MS
    sep = traffic_fan_separation(_fan_headings(), own_ms, [[d0, 0.0]], [180.0], [int_ms])
    closure_nm = (own_ms + int_ms) / NM2M * TRAFFIC_HORIZON_S
    assert abs(sep[0] - (d0 - closure_nm)) < 1e-9, \
        f"nose bin {sep[0]:.6f}, expected {d0 - closure_nm:.6f}"
    # Directly astern (bin 8 = 180 deg) is opening, so the minimum is taken at t=0.
    assert abs(sep[FAN_BINS_16 // 2] - d0) < 1e-9, \
        f"astern bin {sep[FAN_BINS_16 // 2]:.6f}, expected the current range {d0}"
    # Empty sky reads the norm exactly, so the observation is a flat 1.0.
    empty = traffic_fan_separation(_fan_headings(), own_ms, np.zeros((0, 2)), [], [])
    assert np.all(empty == TRAFFIC_FAN_NORM_NM), "empty-traffic fan is not the norm"
    print(f"  fan head-on: nose bin {sep[0]:.4f} NM = {d0} - {closure_nm:.4f} closure; "
          f"astern bin holds {d0} NM; empty sky flat at the norm -- ok")


def test_traffic_fan_includes_in_los():
    """§2c.6 vs §2c.3: the fan carries the intruders the hard mask has released.

    This is the whole reason the fan exists for stage 2. An intruder inside
    ``D_BLOCK`` contributes nothing to ``traffic_blocked_mask`` by design, so
    without the fan it is invisible to the policy at exactly the moment it needs
    to fly an exit. The asymmetry is asserted here rather than described, because a
    copy-pasted ``keep`` filter would silently reintroduce it and the only symptom
    would be a policy that never learns to leave a LOS.
    """
    near = [[3.0, 0.0]]                                   # 3 NM < D_BLOCK = 5.5
    mask = traffic_blocked_mask(0.0, CRUISE_MS, near, [180.0], [CRUISE_MS],
                                WINDOW_DEG, STEP_DEG)
    sep = traffic_fan_separation(_fan_headings(), CRUISE_MS, near, [180.0], [CRUISE_MS])
    assert not mask.any(), "the hard mask did not release the in-LOS contact"
    assert sep.min() < D_BLOCK_NM, "the fan did not carry the in-LOS contact"
    fan = np.clip(sep / TRAFFIC_FAN_NORM_NM, 0.0, 1.0)
    assert np.all((fan >= 0.0) & (fan <= 1.0))
    assert fan.max() > fan.min(), "the fan is flat -- no directional information"
    # The exit guidance itself: turning away must read better than holding into it.
    assert fan[FAN_BINS_16 // 2] > fan[0], \
        f"astern ({fan[FAN_BINS_16 // 2]:.3f}) not better than nose ({fan[0]:.3f})"
    print(f"  fan in-LOS: mask blocks 0 probes, fan reads {sep.min():.2f} NM min; "
          f"nose {fan[0]:.3f} vs astern {fan[FAN_BINS_16 // 2]:.3f} -- ok")


def test_traffic_fan_matches_brute_force():
    """The fan against dt=0.01 s time sampling, 1000 random pairs.

    Direct this time -- the fan returns a distance, so unlike the mask there is
    nothing to bisect for. Tolerance follows the corrected convention recorded in
    §11.2: 0.01 NM against a fine grid, never against the dt=1 s grid, whose own
    discretisation error at closure speeds is ~0.08 NM.
    """
    rng = np.random.default_rng(29)
    worst_fine = worst_coarse = 0.0
    for _ in range(1000):
        # No D_BLOCK floor on the range: the fan must be right inside the ring too.
        d0 = float(rng.uniform(0.5, 40.0))
        rel = _bearing_pos(float(rng.uniform(-180.0, 180.0)), d0)
        own_hdg = float(rng.uniform(-180.0, 180.0))
        own_ms = float(rng.uniform(100.0, 250.0))
        int_hdg = float(rng.uniform(-180.0, 180.0))
        int_ms = float(rng.uniform(100.0, 250.0))

        got = float(traffic_fan_separation([own_hdg], own_ms, [rel], [int_hdg], [int_ms])[0])
        fine = _min_sep_sampled(rel, own_hdg, own_ms, int_hdg, int_ms, 0.01)
        coarse = _min_sep_sampled(rel, own_hdg, own_ms, int_hdg, int_ms, 1.0)
        worst_fine = max(worst_fine, abs(got - fine))
        worst_coarse = max(worst_coarse, got - coarse)

    assert worst_fine < 0.01, f"fan vs dt=0.01 s grid: {worst_fine:.4f} NM"
    assert worst_coarse < 1e-6, f"fan exceeded the dt=1 s grid minimum by {worst_coarse:.6f}"

    # Reduction over intruders is a min, and agrees with per-intruder evaluation.
    rel = [_bearing_pos(b, d) for b, d in ((10.0, 12.0), (-40.0, 8.0), (170.0, 25.0))]
    hdg, spd = [200.0, 90.0, 5.0], [CRUISE_MS] * 3
    joint = traffic_fan_separation(_fan_headings(), CRUISE_MS, rel, hdg, spd)
    singles = np.stack([traffic_fan_separation(_fan_headings(), CRUISE_MS, [rel[j]],
                                               [hdg[j]], [spd[j]]) for j in range(3)])
    assert np.allclose(joint, singles.min(axis=0), atol=1e-12), "reduction is not a min"
    print(f"  fan vs brute force, 1000 pairs: max |fan - dt=0.01 s| = {worst_fine:.5f} NM; "
          f"never above the dt=1 s grid minimum; 3-intruder reduction is min -- ok")


def test_traffic_fan_is_obs_only():
    """The stage-2 key must not perturb dynamics (TRAFFIC_STAGE2 item 1).

    ``arcmask_traffic`` gains an observation and nothing else, which is what makes
    the stage-1 scored CSVs remain valid records rather than describing a dead
    config. Asserted by driving a fixed action sequence and comparing the executed
    headings against the same env with the fan suppressed.
    """
    import bluesky as bs
    import bluesky_gym.envs.competition_env_arcmask as arcmod
    from bluesky_gym.envs.competition_env_arcmask import CompetitionEnvArcMask

    actions = [np.array([np.sin(k * 0.7), np.cos(k * 0.3)]) for k in range(40)]

    def rollout(suppress_fan):
        real = arcmod.traffic_fan_separation
        if suppress_fan:
            arcmod.traffic_fan_separation = lambda h, *a, **k: np.zeros(len(h))
        env = CompetitionEnvArcMask(traffic_mask=True)
        try:
            env.reset(seed=2024)
            trace = []
            for a in actions:
                env.step(a)
                idx = bs.traf.id2idx(env.agent)
                trace.append((float(bs.traf.lat[idx]), float(bs.traf.lon[idx]),
                              float(bs.traf.hdg[idx]), float(bs.traf.tas[idx])))
            return np.asarray(trace)
        finally:
            env.close()
            arcmod.traffic_fan_separation = real

    a, b = rollout(False), rollout(True)
    assert np.array_equal(a, b), \
        f"the fan changed dynamics: max delta {np.abs(a - b).max():.3e}"
    print(f"  fan is obs-only: {len(actions)} forced steps, trajectories bit-identical "
          f"with the fan zeroed -- ok")


# ---------------------------------------------------------------------------
# GEOM_POHULL.md -- per-obstacle hulls (THREEARM_HULL_YIELD.md Arm A).
#
# The change is one line in build_mask_geometry (skip the cluster-union step),
# but it turns "the containing hull" from a scalar into a set, and the three
# inside-mode rules below are what that costs. The cluster path is untouched --
# every test above still exercises it, which is the reproducibility guarantee
# GEOM_POHULL.md's Change section asks for.
# ---------------------------------------------------------------------------

# Two squares that genuinely overlap, so the cluster path puts them in ONE
# cluster whose convex hull fills in the L-shaped notch between them. The notch
# is real clear airspace: outside both obstacles, inside the cluster hull.
_POHULL_A = _square(10.0, 0.0, 4.0)        # north 6..14, east -4..4
_POHULL_B = _square(16.0, 6.0, 4.0)        # north 12..20, east 2..10
_NOTCH_POINT = (16.0, -1.0)                # outside both squares, inside their hull


class _StubPolyFilter(_StubFilter):
    """``_StubFilter`` that also carries the raw polygon list ``per_obstacle`` reads.

    ``build_mask_geometry(..., per_obstacle=True)`` hulls ``_polys`` individually
    instead of hulling each cluster's union, so a stub must supply both to let one
    scenario be built either way and compared.
    """

    def __init__(self, polys, hull_polys, sector_poly, tau_s=30.0):
        super().__init__(hull_polys, sector_poly, tau_s=tau_s)
        self._polys = polys


def _pohull_stub():
    from shapely.ops import unary_union
    union = unary_union([_POHULL_A, _POHULL_B])
    return _StubPolyFilter([_POHULL_A, _POHULL_B], [union.convex_hull], _big_sector())


def test_pohull_frees_the_cluster_hull_void():
    """The notch a cluster hull swallows is clear again under per-obstacle hulls.

    This is GEOM_POHULL.md's decisive measurement in miniature: 28/1000 dev goals
    sit inside a cluster hull and 0/1000 inside any raw-buffered obstacle, so the
    unreachability is purely the unioning artifact. Here the probe runs from
    (16, -10) to (16, -0.5) -- it crosses the cluster hull's boundary edge (which
    at north 16 sits at east -2) and touches neither square.
    """
    from shapely.geometry import Point
    assert not _POHULL_A.contains(Point(*_NOTCH_POINT))
    assert not _POHULL_B.contains(Point(*_NOTCH_POINT))
    stub = _pohull_stub()
    assert stub._clusters[0]["hull"].contains(Point(*_NOTCH_POINT)), \
        "test geometry is wrong: the notch point is not inside the cluster hull"

    own = np.array([16.0, -10.0])
    # Probe exactly 9.5 NM, so it ends inside the notch and stops short of B.
    speed = 9.5 * NM2M / stub.tau_s
    cluster_geom = build_mask_geometry(stub)
    po_geom = build_mask_geometry(stub, per_obstacle=True)
    assert len(po_geom["hulls"]) == 2 and len(cluster_geom["hulls"]) == 1

    kw = dict(window_deg=0.0, step_deg=1.0)      # a single probe, due east
    blocked = clear_mask(own, 90.0, speed, geometry=cluster_geom, inside_hull=None, **kw)
    clear = clear_mask(own, 90.0, speed, geometry=po_geom, inside_hull=(), **kw)
    assert not blocked[0], "cluster hull did not block the probe -- bad test geometry"
    assert clear[0], "per-obstacle hulls still block the notch probe"
    print("  per-obstacle hulls: cluster hull blocks the notch probe, per-obstacle "
          "hulls clear it -- ok")


def test_pohull_deepest_containment():
    """A point inside two hulls reports both, deepest first (the inside-mode pin)."""
    geom = build_mask_geometry(_pohull_stub(), per_obstacle=True)
    # In the overlap of A and B. Depth in A is 0.2 (north edge at 14); depth in B
    # is 1.5 (east edge at 2), so B -- index 1 -- is the "containing hull".
    own = np.array([13.8, 3.5])
    idxs = containing_hull_indices(own, geom)
    assert idxs == (1, 0), f"expected (1, 0) deepest-first, got {idxs}"
    assert inside_hull_query(own, geom) == (1, 0)
    # Outside everything -> empty tuple, not None: the set form is the primitive.
    assert containing_hull_indices(np.array([100.0, 100.0]), geom) == ()
    # And the cluster path is untouched: still None-or-int, first match.
    cluster_geom = build_mask_geometry(_pohull_stub())
    assert inside_hull_query(own, cluster_geom) == 0
    assert inside_hull_query(np.array([100.0, 100.0]), cluster_geom) is None
    print("  per-obstacle inside mode: deepest-containment order (1, 0), empty tuple "
          "outside, cluster path still None-or-int -- ok")


def test_pohull_probe_exits_every_containing_hull():
    """Inside k hulls: clear iff the probe leaves ALL of them and enters no other.

    Hand-checkable at the overlap point (13, 3): due north exits A at 1 NM and B at
    7 NM, so a 5 NM probe leaves A but is still inside B and must read blocked; a
    9 NM probe leaves both and must read clear. Testing only the deepest hull, or
    only the first, would pass the 5 NM case and fly the aircraft into B.
    """
    geom = build_mask_geometry(_pohull_stub(), per_obstacle=True)
    own = np.array([13.0, 3.0])
    inside = containing_hull_indices(own, geom)
    assert set(inside) == {0, 1}, inside
    for probe_nm, expect_clear in ((5.0, False), (9.0, True)):
        speed = probe_nm * NM2M / geom["tau_s"]
        mask = clear_mask(own, 0.0, speed, 0.0, 1.0, geom, inside)
        assert bool(mask[0]) is expect_clear, \
            f"{probe_nm} NM probe due north: expected clear={expect_clear}"
    print("  per-obstacle inside mode: 5 NM probe still inside hull B -> blocked, "
          "9 NM probe exits both -> clear -- ok")


def test_pohull_fan_reports_union_exit():
    """Inside several hulls the fan reports the exit of their **union**.

    Every containing hull's ray interval brackets t=0, so along any ray the union
    is connected and its exit is the largest per-hull exit -- 7 NM due north from
    (13, 3), not A's 1 NM. Reporting A's would tell the policy it is out when it is
    not, which is exactly the degenerate-fan failure the inside-hull ruling exists
    to prevent.
    """
    geom = build_mask_geometry(_pohull_stub(), per_obstacle=True)
    own = np.array([13.0, 3.0])
    inside = containing_hull_indices(own, geom)
    d = first_hazard_distance(own, [0.0, 180.0, 90.0, 270.0], 100.0, geom, inside)
    # north: exits A at 14 (1 NM), B at 20 (7 NM) -> union exit 7
    # south: exits A at 6 (7 NM), B at 12 (1 NM) -> union exit 7
    # east:  exits A at 4 (1 NM), B at 10 (7 NM) -> union exit 7
    # west:  exits A at -4 (7 NM), B at 2 (1 NM) -> union exit 7
    assert np.allclose(d, 7.0), f"union exit distances {d}, expected 7.0 each"
    # A hull beyond the exit is ignored while inside (§5's inside-hull fan ruling).
    far = _StubPolyFilter([_POHULL_A, _POHULL_B, _square(40.0, 3.0, 2.0)],
                          [_POHULL_A], _big_sector())
    geom_far = build_mask_geometry(far, per_obstacle=True)
    d_far = first_hazard_distance(own, [0.0], 100.0, geom_far,
                                  containing_hull_indices(own, geom_far))
    assert np.allclose(d_far, 7.0), f"a hull beyond the exit changed the fan: {d_far}"
    print("  per-obstacle fan: union exit 7.0 NM in all four cardinal bins, hull "
          "beyond the exit ignored -- ok")


def test_pohull_single_hull_is_bit_identical():
    """One containing hull -> the set rules reduce to the pre-existing scalar ones.

    The property the fourth cell of the factorial rests on: `arcmask_traffic` is
    evaluated from a CSV, not re-run, so the containing-set refactor must be a
    no-op wherever only one hull contains the point -- which is every step on
    cluster geometry with non-overlapping hulls.
    """
    geom = build_mask_geometry(_StubPolyFilter(
        [_square(10.0, 0.0, 4.0)], [_square(10.0, 0.0, 4.0)], _big_sector()))
    rng = np.random.default_rng(2024)
    for _ in range(200):
        own = rng.uniform(-3.5, 3.5, size=2) + np.array([10.0, 0.0])
        hdg = float(rng.uniform(-180.0, 180.0))
        speed = float(rng.uniform(50.0, 300.0))
        scalar = clear_mask(own, hdg, speed, WINDOW_DEG, STEP_DEG, geom, 0)
        as_set = clear_mask(own, hdg, speed, WINDOW_DEG, STEP_DEG, geom, (0,))
        assert np.array_equal(scalar, as_set)
        d_scalar = first_hazard_distance(own, [hdg, hdg + 90.0], 100.0, geom, 0)
        d_set = first_hazard_distance(own, [hdg, hdg + 90.0], 100.0, geom, (0,))
        assert np.array_equal(d_scalar, d_set)
    print("  single containing hull: scalar and set forms bit-identical over 200 "
          "random interior states (mask and fan) -- ok")


# ---------------------------------------------------------------------------
# THREEARM_HULL_YIELD.md Arm B -- the graded-yield tier ladder.
# ---------------------------------------------------------------------------

def test_graded_yield_synthetic_squeeze():
    """5.5 empty, 5.0 empty, 4.5 nonempty -> tier 4.5 governs, nose stays blocked.

    One stationary contact 6.928 NM dead ahead, own at 150 m/s. Over the 60 s
    horizon the ownship covers 4.86 NM, so predicted minimum separation runs from
    |6.928 - 4.86| = 2.07 NM on the nose to 4.90 NM at the window edges: under 5.0
    everywhere in the window, over 4.5 at the edges. The ladder must therefore stop
    at 4.5 rather than falling through to full release, and the arcs it returns must
    still exclude the deepest-conflict heading.
    """
    static = np.ones(91, dtype=bool)
    traffic = ([[6.928, 0.0]], [0.0], [0.0])
    for d_block, expect_empty in ((5.5, True), (5.0, True), (4.5, False)):
        blocked = traffic_blocked_mask(0.0, 150.0, *traffic, window_deg=WINDOW_DEG,
                                       step_deg=STEP_DEG, d_block_nm=d_block)
        empty = not intervals_from_mask(static & ~blocked, STEP_DEG)
        assert empty is expect_empty, f"d_block={d_block}: empty={empty}"

    intervals, tier = graded_yield_intervals(static, 0.0, 150.0, *traffic,
                                             window_deg=WINDOW_DEG, step_deg=STEP_DEG)
    assert tier == 4.5, f"ladder chose tier {tier}, expected 4.5"
    assert intervals == [(-45.0, -41.0), (41.0, 45.0)], intervals
    assert not any(lo <= 0.0 <= hi for lo, hi in intervals), \
        "the deepest-conflict heading survived the chosen tier"
    # Terminal tier: with the whole ladder unsatisfiable, full release returns the
    # static-only intervals and reports no numeric tier. Nineteen contacts at 6 NM
    # every 10 deg over the forward hemisphere, each flying straight at the ownship
    # -- every heading in the window closes to well inside 1 NM within the horizon,
    # so no rung clears and the pinned terminal behaviour has to take over.
    brgs = np.arange(-90.0, 91.0, 10.0)
    wall = ([_bearing_pos(b, 6.0) for b in brgs], brgs + 180.0,
            [150.0] * len(brgs))
    released, tier_r = graded_yield_intervals(static, 0.0, 150.0, *wall,
                                              window_deg=WINDOW_DEG, step_deg=STEP_DEG)
    assert tier_r is None, f"expected full release, got tier {tier_r}"
    assert released == intervals_from_mask(static, STEP_DEG)
    print(f"  graded yield: 5.5/5.0 empty, ladder stopped at 4.5 -> {intervals}, nose "
          f"still blocked; head-on wall falls through to full release -- ok")


def test_graded_yield_bit_identity_at_the_top_tier():
    """The pinned property: a nonempty 5.5 joint mask reproduces the baseline exactly.

    This is what keeps `arcmask_gyield`/`arcmask_pgy` comparable with the
    `wsa_traffic_s2` CSV they are read against -- the switch may only change what
    happens on steps the baseline was already yielding on. Asserted as a function-
    level property over random states rather than as a two-env rollout, because two
    envs in one interpreter share BlueSky's global simulator and the comparison
    would measure that leakage instead.
    """
    rng = np.random.default_rng(4242)
    n_checked = n_tiered = 0
    for _ in range(400):
        static = np.ones(91, dtype=bool)
        # Punch random static blocks in, so the static mask is not trivially full.
        for _ in range(rng.integers(0, 3)):
            a = int(rng.integers(0, 91))
            static[a:a + int(rng.integers(1, 20))] = False
        n_int = int(rng.integers(1, 8))
        traffic = (rng.uniform(-25.0, 25.0, size=(n_int, 2)),
                   rng.uniform(-180.0, 180.0, size=n_int),
                   rng.uniform(80.0, 250.0, size=n_int))
        hdg, speed = float(rng.uniform(-180.0, 180.0)), float(rng.uniform(80.0, 250.0))
        blocked = traffic_blocked_mask(hdg, speed, *traffic, window_deg=WINDOW_DEG,
                                       step_deg=STEP_DEG, d_block_nm=D_BLOCK_NM)
        baseline = intervals_from_mask(static & ~blocked, STEP_DEG)
        intervals, tier = graded_yield_intervals(static, hdg, speed, *traffic,
                                                 window_deg=WINDOW_DEG, step_deg=STEP_DEG)
        if baseline:
            n_checked += 1
            assert tier == D_BLOCK_NM, f"nonempty 5.5 joint mask chose tier {tier}"
            assert intervals == baseline, f"{intervals} != {baseline}"
        elif tier is not None:
            n_tiered += 1
    assert n_checked > 50, f"only {n_checked} nonempty-5.5 states -- weak test"
    print(f"  graded yield bit-identity: {n_checked}/400 random states had a nonempty "
          f"5.5 joint mask, all reproduced the baseline intervals exactly "
          f"({n_tiered} of the rest took a lower tier) -- ok")


def test_graded_yield_satisfiability_is_not_monotone():
    """Arm B.3, demonstrated rather than asserted in prose.

    A smaller ``D_t`` blocks less per intruder but re-admits intruders the previous
    rung's in-LOS exclusion had dropped (both thresholds are the same parameter by
    design, Arm B.2), so the joint mask can empty again further down the ladder.
    That is the whole reason the loop is a first-nonempty scan with a guaranteed
    terminal tier rather than a bisection or an early exit.
    """
    static = np.ones(91, dtype=bool)
    # One contact at 5.2 NM: inside the 5.5 exclusion band (dropped at tier 5.5),
    # outside it at every lower tier (a live constraint from 5.0 down).
    traffic = ([[5.2, 0.0]], [0.0], [0.0])
    empties = []
    for d_block in GRADED_YIELD_TIERS:
        blocked = traffic_blocked_mask(0.0, 150.0, *traffic, window_deg=WINDOW_DEG,
                                       step_deg=STEP_DEG, d_block_nm=d_block)
        empties.append(not intervals_from_mask(static & ~blocked, STEP_DEG))
    assert empties[0] is False, "the 5.5 rung should be clear (contact is excluded)"
    assert any(empties), ("no rung emptied -- this state no longer demonstrates "
                          f"non-monotonicity: {empties}")
    print(f"  tier satisfiability is not monotone: empty-by-tier {empties} over "
          f"{list(GRADED_YIELD_TIERS)} -- ok")


def test_env_level_graded_yield():
    """End-to-end: the same forced squeeze, graded arm vs all-or-nothing arm.

    Runs the two arms in **separate env constructions in sequence** rather than
    side by side, and asserts on the counters each writes, because the two would
    otherwise share BlueSky's process-global simulator.
    """
    import bluesky as bs
    from bluesky_gym.envs.competition_env_arcmask import CompetitionEnvArcMask
    from bluesky_gym.envs.common import functions as fn

    def _squeeze(env):
        """Put every intruder on the nose at the ladder's sensitive range."""
        idx = bs.traf.id2idx(env.agent)
        own_nm = env._own_nm(idx)
        hdg = float(bs.traf.hdg[idx])
        for k, int_id in enumerate(env.intruder_ids):
            j = bs.traf.id2idx(int_id)
            if j < 0:
                continue
            # Fan them tightly around the nose so the 5.5 cone covers the window
            # but the lower tiers do not.
            brg = hdg + (k - 4.5) * 2.0
            pos = own_nm + np.array(_bearing_pos(brg, 6.9))
            bs.traf.lat[j], bs.traf.lon[j] = fn.nm_to_latlong(env._shield._center, pos)
            bs.traf.hdg[j] = brg                    # flying away: nearly stationary rel.
            bs.traf.tas[j] = 1.0

    results = {}
    for graded in (False, True):
        env = CompetitionEnvArcMask(traffic_mask=True, graded_yield=graded)
        try:
            env.reset(seed=2024)
            _squeeze(env)
            env._get_obs(env.agent)
            results[graded] = dict(yielded=env._arc_traffic_yield,
                                   tier=env._arc_traffic_tier,
                                   release=env._arc_traffic_release,
                                   intervals=list(env._arc_intervals),
                                   reason=env._arc_reason)
        finally:
            env.close()

    off, on = results[False], results[True]
    assert off["yielded"] and on["yielded"], \
        f"the forced squeeze did not trigger a yield on both arms: {results}"
    assert off["tier"] is None and off["release"], \
        f"all-or-nothing arm reported a tier: {off}"
    assert on["reason"] is None, f"graded yield reached the recovery chain: {on}"
    if on["tier"] is not None:
        assert not on["release"]
        assert on["intervals"] != off["intervals"], \
            "graded yield chose a tier but returned the full-release intervals"
    print(f"  env-level graded yield: all-or-nothing released "
          f"({len(off['intervals'])} static arcs); graded took tier {on['tier']} "
          f"with {len(on['intervals'])} arc(s), release={on['release']} -- ok")


def test_env_level_pohull_geometry_switch():
    """The `per_obstacle_hulls` switch reaches the env's geometry, and only there.

    Cheap, but it is the thing that would silently make Arm A a duplicate of the
    baseline: a switch that never reaches `build_mask_geometry` produces a
    perfectly healthy training run measuring nothing.
    """
    from bluesky_gym.envs.competition_env_arcmask import CompetitionEnvArcMask
    counts = {}
    for per_obstacle in (False, True):
        env = CompetitionEnvArcMask(traffic_mask=True, per_obstacle_hulls=per_obstacle)
        try:
            env.reset(seed=2024)
            counts[per_obstacle] = (len(env._arc_geom["hulls"]),
                                    env._arc_geom["per_obstacle"],
                                    len(env._shield._polys))
        finally:
            env.close()
    assert counts[False][1] is False and counts[True][1] is True
    assert counts[True][0] == counts[True][2], \
        f"per-obstacle geometry has {counts[True][0]} hulls for {counts[True][2]} obstacles"
    assert counts[False][0] <= counts[True][0], counts
    print(f"  env geometry switch: {counts[False][0]} cluster hulls vs "
          f"{counts[True][0]} per-obstacle hulls on the same seed-2024 scenario -- ok")


def main():
    print("Tier 0 -- WS-A arc-mask interval machinery (WSA_SPEC.md §6)")
    test_square_ahead_gives_two_intervals()
    test_inside_hull_yields_exit_intervals_only()
    test_mask_to_intervals_round_trip()
    test_remap_monotone_linear()
    test_remap_fixed_point()
    test_fan_inside_hull_is_exit_distance()
    test_escape_interval_points_at_nearest_boundary()
    test_sector_return_projection_enters()
    test_sector_entry_excludes_non_cone_rays()
    test_entry_cone_nonempty_for_random_exterior_points()
    test_mode_precedence_both_flags()
    test_fan_saturation_outside_sector()
    test_env_level_sector_return()
    test_pos_norm_rescale()
    test_matches_path_clear()
    test_traffic_head_on_symmetric_cone()
    test_traffic_crossing_is_one_sided()
    test_traffic_in_los_excluded()
    test_traffic_cpa_matches_brute_force()
    test_traffic_route_boundary()
    test_env_level_traffic_yield()
    test_traffic_fan_head_on_analytic()
    test_traffic_fan_includes_in_los()
    test_traffic_fan_matches_brute_force()
    test_traffic_fan_is_obs_only()
    # GEOM_POHULL.md / THREEARM_HULL_YIELD.md
    test_pohull_frees_the_cluster_hull_void()
    test_pohull_deepest_containment()
    test_pohull_probe_exits_every_containing_hull()
    test_pohull_fan_reports_union_exit()
    test_pohull_single_hull_is_bit_identical()
    test_graded_yield_synthetic_squeeze()
    test_graded_yield_bit_identity_at_the_top_tier()
    test_graded_yield_satisfiability_is_not_monotone()
    test_env_level_pohull_geometry_switch()
    test_env_level_graded_yield()
    print("\nall passed")


if __name__ == "__main__":
    main()
