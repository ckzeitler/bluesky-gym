"""
Analytic tests for the geodesic potential (``GEODESIC_SHAPING.md`` §5.1, §5.2).

Synthetic geometry only -- no simulator, no scenario stream, no seed 42. The offline
sweep, the no-local-minimum grid descent and the continuity probe live in
``scripts/validate_geodesic.py``; the two env-level identity checks (observation space
unchanged, ``env.np_random`` untouched by the build) are at the bottom here because
they need the env class rather than the geometry.

Run: python -m scripts.test_geodesic
"""
import math
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
from shapely.geometry import Polygon

from core.geodesic import build_graph, geodesic_distance, INTERIOR_EPS_NM


class StubFilter:
    """The three attributes ``core.geodesic`` reads off a reset ``SafetyFilter``.

    A stub rather than a real filter because these tests want exact control of the
    hull polygons: a real one would put them through the lat/lon round trip and the
    ``margin_nm`` buffer, neither of which is under test here.
    """

    def __init__(self, polys, sector):
        self._polys = [Polygon(p) for p in polys]
        self._clusters = [dict(hull=Polygon(p).convex_hull) for p in polys]
        self._sector = Polygon(sector)
        self._center = np.array([52.0, 4.0])


BIG_SECTOR = [(-60, -60), (60, -60), (60, 60), (-60, 60)]
# Two mask hulls leaving a 1.5 NM gap: wider than zero, so the aircraft may legally fly
# through and the pocket has a mouth, but narrower than the 2.4 NM the routing geometry
# needs, so the inflated hulls overlap and the far side is sealed. This is exactly the
# geometry v3 exists for, and it is what §5.3's sealed cells are made of.
PINCHED_WALL = [[(-2, -60), (2, -60), (2, -0.75), (-2, -0.75)],
                [(-2, 0.75), (2, 0.75), (2, 60), (-2, 60)]]
SQUARE = [(-5, -5), (5, -5), (5, 5), (-5, 5)]
# The same wall with a 0.8 NM gap: every point in it is within 0.4 NM of a hull, i.e. below
# the v5 flyability floor whatever the grid alignment, and no aircraft with a 2.66 NM turn
# radius could thread it. v4 routes through it and v5 must close it -- and, since the wall
# spans the sector, closing it must disconnect the two sides rather than divert around.
RAZOR_WALL = [[(-2, -60), (2, -60), (2, -0.4), (-2, -0.4)],
              [(-2, 0.4), (2, 0.4), (2, 60), (-2, 60)]]

_checks = []


def check(fn):
    _checks.append(fn)
    return fn


def _phi(p, g, mode="project"):
    d, fb, un, deep, _sealed = geodesic_distance(
        np.asarray(p, dtype=np.float64)[None, :], g, fallback_mode=mode)
    return float(d[0]), bool(fb[0]), bool(un[0]), bool(deep[0])


# ------------------------------------------------------------------ §5.1 exactness
@check
def test_clear_line_is_exactly_euclidean():
    """With nothing between p and the goal, Phi is the euclidean potential to 1e-9.

    The goal is a graph node at cost 0, so this is a property of the query, not a
    coincidence: any visible node can only add length.
    """
    sf = StubFilter([], BIG_SECTOR)
    g = build_graph(sf, (20.0, 0.0), inflate_nm=1.2, simplify_nm=0.1)
    for p in [(-20.0, 0.0), (0.0, 30.0), (-40.0, -25.0), (19.9, 0.1)]:
        d, fb, un, _dp = _phi(p, g)
        euclid = math.hypot(20.0 - p[0], 0.0 - p[1])
        assert abs(d - euclid) < 1e-9, (p, d, euclid)
        assert not fb and not un, (p, fb, un)

    # And again with a hull present but well off the line of sight.
    sf = StubFilter([[(-5, 30), (5, 30), (5, 40), (-5, 40)]], BIG_SECTOR)
    g = build_graph(sf, (20.0, 0.0), inflate_nm=1.2, simplify_nm=0.1)
    d, fb, un, _dp = _phi((-20.0, 0.0), g)
    assert abs(d - 40.0) < 1e-9, d
    assert not fb and not un


# ------------------------------------------------------- §5.2 analytic tangent path
@check
def test_square_hull_uninflated_matches_hand_computed_tangent_path():
    """One square hull between start and goal, inflation off.

    The taut path from (-20, 0) to (20, 0) around the square [-5, 5]^2 bends at the two
    top corners: |S->(-5,5)| + 10 + |(5,5)->G|. Inflation is off so the hull is exactly
    the square and the comparison is exact, isolating the graph from the offsetting.
    """
    sf = StubFilter([SQUARE], BIG_SECTOR)
    g = build_graph(sf, (20.0, 0.0), inflate_nm=0.0, simplify_nm=0.0)
    expected = 2 * math.hypot(15.0, 5.0) + 10.0
    d, fb, un, _dp = _phi((-20.0, 0.0), g)
    assert not fb and not un
    assert abs(d - expected) < 1e-9, (d, expected)


def _rounded_rect_path_len(half=5.0, r=1.2, sx=20.0):
    """Hand-computed geodesic around a square inflated by ``r``.

    Two tangent segments from (+-sx, 0) to the top corner circles, two arcs, and the
    flat top run between the corner circles at y = half + r. ``theta`` is the turn at
    each arc: the tangent leaves the start at ``atan2(half, sx-half) + asin(r/d)`` and
    the top run is horizontal.
    """
    d = math.hypot(sx - half, half)
    tangent = math.sqrt(d * d - r * r)
    theta = math.atan2(half, sx - half) + math.asin(r / d)
    return 2 * tangent + 2 * r * theta + 2 * half


@check
def test_square_hull_inflated_matches_rounded_rectangle_geodesic():
    """Same square, inflated by 1.2 NM, against the analytic rounded-rectangle path.

    ``buffer`` polygonises each corner arc and ``simplify`` thins it further, so the
    graph's answer is a chord path *inscribed* in the true rounded boundary and comes
    in slightly short. Both tolerances below are that inscription error, not slack:
    the un-simplified 8-segment quadrant has sagitta r(1-cos 11.25 deg) = 0.023 NM, and
    0.1 NM simplification adds its own tolerance on top.
    """
    expected = _rounded_rect_path_len()
    sf = StubFilter([SQUARE], BIG_SECTOR)

    g = build_graph(sf, (20.0, 0.0), inflate_nm=1.2, simplify_nm=0.0)
    d_fine, _, _, _ = _phi((-20.0, 0.0), g)
    assert d_fine <= expected + 1e-9, (d_fine, expected)
    assert expected - d_fine < 0.05, (d_fine, expected)

    g = build_graph(sf, (20.0, 0.0), inflate_nm=1.2, simplify_nm=0.1)
    d_simpl, _, _, _ = _phi((-20.0, 0.0), g)
    assert d_simpl <= expected + 1e-9, (d_simpl, expected)
    assert expected - d_simpl < 0.25, (d_simpl, expected)


@check
def test_inflation_clears_the_raw_polygon():
    """Every point of the geodesic path stays >= inflate_nm - simplify_nm off the raw
    hull -- the property that makes the potential agree with the mask about which space
    is real, rather than routing along a boundary the mask would block."""
    sf = StubFilter([SQUARE], BIG_SECTOR)
    g = build_graph(sf, (20.0, 0.0), inflate_nm=1.2, simplify_nm=0.1)
    raw = Polygon(SQUARE)
    from shapely.geometry import Point
    for node in g["nodes"][1:]:
        assert raw.distance(Point(node)) >= 1.2 - 0.1 - 1e-9, node


# --------------------------------------------------------------------- fallbacks
@check
def test_fallback_a_inside_a_hull():
    """Inside inflated geometry, §3's revised fallback A projects to the nearest feasible
    point and requeries there, rather than dropping the visibility test."""
    sf = StubFilter([SQUARE], BIG_SECTOR)
    g = build_graph(sf, (20.0, 0.0), inflate_nm=1.2, simplify_nm=0.1)
    d, fb, un, deep = _phi((0.0, 0.0), g)
    assert fb and not un and not deep, (d, fb, un, deep)
    assert np.isfinite(d) and d > 0.0


@check
def test_fallback_b_when_the_goal_component_is_sealed():
    """A wall of two overlapping hulls splitting the sector: every node the far side
    can see is at infinite Dijkstra cost, so §3's fallback B hands back the euclidean
    potential for that step instead of an infinity."""
    wall_lo = [(-2, -60), (2, -60), (2, 5), (-2, 5)]
    wall_hi = [(-2, -5), (2, -5), (2, 60), (-2, 60)]
    sf = StubFilter([wall_lo, wall_hi], BIG_SECTOR)
    g = build_graph(sf, (20.0, 0.0), inflate_nm=1.2, simplify_nm=0.1)
    p = (-20.0, 0.0)
    d, fb, un, _dp = _phi(p, g)
    assert un, (d, fb, un)
    assert abs(d - math.hypot(40.0, 0.0)) < 1e-9, d


@check
def test_ring_edge_is_continuous_and_points_out():
    """The v2 property, in miniature: crossing an inflated hull's boundary must not step
    the potential, and inside the ring the gradient must point out of the hull.

    Under the superseded fallback (`fallback_mode="v1"`) the same probe steps by the full
    through-wall shortcut, which is the defect this replaces -- asserted here too, so the
    test fails if the two modes are ever accidentally aliased.
    """
    sf = StubFilter([SQUARE], BIG_SECTOR)
    g = build_graph(sf, (20.0, 0.0), inflate_nm=1.2, simplify_nm=0.1)
    # A point on the far (goal-opposite) side of the hull, just outside and just inside.
    poly = g["hull_polys"][0]
    b = np.array([poly.bounds[0], 0.0])          # leftmost boundary point, faces away
    eps = 0.01
    out_p, in_p = b + np.array([-eps, 0.0]), b + np.array([eps, 0.0])
    d_out = _phi(out_p, g)[0]
    d_in, fb_in, _, _ = _phi(in_p, g)
    assert fb_in, "a point inside the inflated hull must take fallback A"
    assert abs(d_out - d_in) < 0.1, (d_out, d_in)      # continuous across the ring edge

    # ... and deeper in the ring the potential still grows toward the hull.
    deeper = _phi(b + np.array([0.5, 0.0]), g)[0]
    assert deeper > d_in, (deeper, d_in)

    # The superseded rule steps by the through-wall shortcut at the same place.
    v1_in = _phi(in_p, g, mode="v1")[0]
    assert d_out - v1_in > 5.0, (d_out, v1_in)


@check
def test_projection_lands_in_the_feasible_set():
    from core.geodesic import project_to_feasible, outside_feasible
    sf = StubFilter([SQUARE, [(12, -6), (20, -6), (20, 6), (12, 6)]], BIG_SECTOR)
    g = build_graph(sf, (40.0, 0.0), inflate_nm=1.2, simplify_nm=0.1)
    pts = np.array([[0.0, 0.0], [16.0, 0.0], [6.5, 0.0], [-59.9, 59.9], [-100.0, 0.0]])
    proj, converged = project_to_feasible(pts, g)
    assert converged.all(), (proj, converged)
    assert not outside_feasible(proj, g).any()
    # and the projection is the nearest such point, so it never moves a feasible point
    feasible = np.array([[-30.0, 30.0]])
    p2, _ = project_to_feasible(feasible, g)
    assert np.allclose(p2, feasible)


# ------------------------------------------------------------------ graph hygiene
@check
def test_nodes_pruned_inside_other_hulls_and_outside_the_sector():
    a = [(-10, -10), (0, -10), (0, 0), (-10, 0)]
    b = [(-5, -5), (5, -5), (5, 5), (-5, 5)]            # swallows a's (0,0) corner
    sf = StubFilter([a, b], BIG_SECTOR)
    g = build_graph(sf, (40.0, 40.0), inflate_nm=1.2, simplify_nm=0.1)
    from core.geodesic import _strictly_inside
    for k, hull in enumerate(g["hulls"]):
        inside = _strictly_inside(g["nodes"][1:], hull)
        # A node may sit on its own hull's boundary but never strictly inside any hull.
        assert not inside.any(), (k, g["nodes"][1:][inside])
    # ... and every node is inside the eroded sector.
    assert all(g["sector_eroded"].buffer(1e-9).contains(
        __import__("shapely").geometry.Point(n)) for n in g["nodes"][1:])


@check
def test_build_is_deterministic_and_draws_no_random_numbers():
    sf = StubFilter([SQUARE, [(20, 20), (30, 20), (30, 30), (20, 30)]], BIG_SECTOR)
    state = np.random.get_state()
    g1 = build_graph(sf, (40.0, 0.0), inflate_nm=1.2, simplify_nm=0.1)
    g2 = build_graph(sf, (40.0, 0.0), inflate_nm=1.2, simplify_nm=0.1)
    after = np.random.get_state()
    assert state[1].tolist() == after[1].tolist() and state[2] == after[2]
    assert np.array_equal(g1["nodes"], g2["nodes"])
    assert np.array_equal(g1["cost"], g2["cost"])


@check
def test_potential_is_monotone_along_a_shortest_path():
    """Walking the graph's own shortest path toward the goal never increases Phi --
    the property the shaping term is differencing."""
    sf = StubFilter([SQUARE], BIG_SECTOR)
    g = build_graph(sf, (20.0, 0.0), inflate_nm=1.2, simplify_nm=0.1)
    p = np.array([-20.0, 0.0])
    prev = _phi(p, g)[0]
    # step along the straight line to the best visible node, 0.5 NM at a time
    nodes, cost = g["nodes"], g["cost"]
    d = np.linalg.norm(nodes - p[None, :], axis=1) + cost
    target = nodes[int(np.argmin(np.where(np.isfinite(d), d, np.inf)))]
    step = 0.5 * (target - p) / np.linalg.norm(target - p)
    for _ in range(20):
        p = p + step
        cur = _phi(p, g)[0]
        assert cur <= prev + 1e-9, (p, cur, prev)
        prev = cur


# ------------------------------------------------------------------- v3 sealed
@check
def test_v3_is_quarantined_to_sealed_interiors():
    """§4.1's regression guard, in miniature: with a sealed table attached, every
    non-sealed point must give **exactly** the v2 value, bit for bit."""
    from core.geodesic import build_sealed_table
    sf = StubFilter(PINCHED_WALL, BIG_SECTOR)
    g = build_graph(sf, (20.0, 0.0), inflate_nm=1.2, simplify_nm=0.1)
    table = build_sealed_table(g)
    assert table is not None, "the sealed-side component should be detected"
    g3 = dict(g)
    g3["sealed"] = table

    rng = np.random.default_rng(7)          # sample placement only; no env RNG
    pts = rng.uniform(-55, 55, size=(4000, 2))
    d2 = geodesic_distance(pts, g)[0]
    d3, _fb, _un, _dp, sealed = geodesic_distance(pts, g3)
    assert sealed.any(), "no sampled point landed in the sealed region"
    assert not sealed.all(), "every sampled point landed in the sealed region"
    same = ~sealed
    assert np.array_equal(d2[same], d3[same]), (
        f"{int((d2[same] != d3[same]).sum())} non-sealed points changed")


@check
def test_v3_sealed_interior_points_outward():
    """Inside a sealed pocket the value must grow with distance from the mouth, so the
    gradient points out -- the property the whole change exists for."""
    from core.geodesic import build_sealed_table
    sf = StubFilter(PINCHED_WALL, BIG_SECTOR)
    g = build_graph(sf, (20.0, 0.0), inflate_nm=1.2, simplify_nm=0.1)
    table = build_sealed_table(g)
    assert table is not None
    g3 = dict(g)
    g3["sealed"] = table
    # March away from the wall on the sealed side; D must increase monotonically.
    xs = np.arange(-6.0, -40.0, -2.0)
    pts = np.stack([xs, np.zeros_like(xs)], axis=1)
    d3, _f, _u, _dp, sealed = geodesic_distance(pts, g3)
    keep = sealed & np.isfinite(d3)
    assert keep.sum() >= 5, keep.sum()
    v = d3[keep]
    assert np.all(np.diff(v) > -1e-9), v
    # ... and every sealed point reads *further* than under v2, which is the lure being
    # removed: v2 served the euclidean distance to a goal it had already declared
    # unreachable, v3 serves mouth-value-plus-escape-distance, which can only be larger.
    d2 = geodesic_distance(pts, g)[0][keep]
    assert np.all(v > d2 - 1e-9), np.c_[d2, v]
    # No magnitude threshold here on purpose: in this synthetic the mouth lies straight
    # between the pocket and the goal, so escaping costs almost nothing and the correction
    # is inherently small (~0.35 NM). How large the lure actually is on real geometry is a
    # measurement, not a unit test -- see the sealed-mouth gradient check.


# ------------------------------------------------------------------ v4 graded grid
@check
def test_v4_clearance_multiplier_shape():
    """§2.2's `m(c)`: 1 in open space, 2 at zero clearance, quadratic between, capped."""
    from core.graded_grid import clearance_multiplier as m
    assert abs(m(1.2) - 1.0) < 1e-12
    assert abs(m(5.0) - 1.0) < 1e-12
    assert abs(m(0.0) - 2.0) < 1e-12
    assert abs(m(0.6) - 1.25) < 1e-12          # (0.6/1.2)^2 = 0.25
    assert abs(m(-3.0) - 2.0) < 1e-12          # clipped, never above the cap
    c = np.linspace(0.0, 1.2, 50)
    assert np.all(np.diff(m(c)) <= 1e-12), "must be non-increasing in clearance"


@check
def test_v4_field_has_no_local_minima_and_no_sealed_category():
    """The property the whole redesign turns on: every flyable cell either descends or is
    the goal cell, with no 'unreachable' category short of a sub-pitch pinch."""
    from core.graded_grid import build_graded_field
    sf = StubFilter(PINCHED_WALL, BIG_SECTOR)   # the gap v2 declared sealed
    goal = np.array([20.0, 0.0])
    f = build_graded_field(sf, goal, pitch=0.75)
    D, fly = f["D"], f["flyable"]
    assert f["n_unreachable"] == 0, f["n_unreachable"]
    n_i, n_j = f["shape"]
    gc = np.unravel_index(np.argmin(np.where(fly, D, np.inf)), f["shape"])
    stuck = 0
    for i, j in np.argwhere(fly):
        if (i, j) == gc:
            continue
        best = min((D[a, b] for a, b in
                    ((i-1, j), (i+1, j), (i, j-1), (i, j+1),
                     (i-1, j-1), (i-1, j+1), (i+1, j-1), (i+1, j+1))
                    if 0 <= a < n_i and 0 <= b < n_j and fly[a, b]), default=np.inf)
        stuck += int(best >= D[i, j] - 1e-12)
    assert stuck == 0, f"{stuck} cells have no descending neighbour"


@check
def test_v4_route_gradient_points_along_the_route():
    """`route_cos/sin` must encode the descent direction: stepping along the reported
    gradient must lower D."""
    from core.graded_grid import build_graded_field, route_bearing, route_distance
    sf = StubFilter([SQUARE], BIG_SECTOR)
    f = build_graded_field(sf, np.array([20.0, 0.0]), pitch=0.75)
    pts = np.array([[-20.0, 0.0], [-10.0, 8.0], [0.0, 12.0], [10.0, -9.0]])
    g, ok = route_bearing(pts, f)
    assert ok.all(), ok
    d0 = route_distance(pts, f)
    d1 = route_distance(pts + 3.0 * g, f)
    assert np.all(d1 < d0), np.c_[d0, d1]


@check
def test_v4_obs_keys_shapes_bounds_and_rng():
    """§5.6 Tier 0: the three new keys are finite, in bounds, correctly shaped, and the
    field build leaves `env.np_random` untouched."""
    from bluesky_gym.envs.competition_env_geodesic4 import CompetitionEnvArcMaskGeo4
    env = CompetitionEnvArcMaskGeo4(traffic_mask=True, per_obstacle_hulls=True)
    obs, _ = env.reset(seed=11)
    for k in ("route_cos", "route_sin", "route_distance"):
        assert k in env.observation_space.spaces, k
        assert obs[k].shape == (1,), (k, obs[k].shape)
        assert np.isfinite(obs[k]).all(), (k, obs[k])
        assert env.observation_space.spaces[k].contains(obs[k]), (k, obs[k])
    assert abs(obs["route_cos"][0] ** 2 + obs["route_sin"][0] ** 2 - 1.0) < 1e-9
    state = env.np_random.bit_generator.state
    for _ in range(5):
        obs, _r, term, trunc, _i = env.step(np.array([0.3, 0.0]))
        for k in ("route_cos", "route_sin", "route_distance"):
            assert np.isfinite(obs[k]).all() and env.observation_space.spaces[k].contains(obs[k])
        if term or trunc:
            break
    assert env.np_random.bit_generator.state == state, "stepping drew from the scenario RNG"


@check
def test_v4_snap_states_make_route_keys_equal_drift_keys():
    """§5.5 amended, the convention test: wherever the direct line is mask-clear the route
    keys must equal the drift keys **exactly**, not approximately -- both come from the
    same `kwikqdrdist` call, so any difference means the conventions have drifted apart."""
    from bluesky_gym.envs.competition_env_geodesic4 import CompetitionEnvArcMaskGeo4
    env = CompetitionEnvArcMaskGeo4(traffic_mask=True, per_obstacle_hulls=True)
    snap_seen = 0
    obs, _ = env.reset(seed=5)
    for ep in range(6):
        for _ in range(60):
            obs, _r, term, trunc, _i = env.step(np.array([0.2, 0.0]))
            if env._last_route_snap:
                snap_seen += 1
                assert obs["route_cos"][0] == obs["cos_drift"][0], (
                    obs["route_cos"][0], obs["cos_drift"][0])
                assert obs["route_sin"][0] == obs["sin_drift"][0], (
                    obs["route_sin"][0], obs["sin_drift"][0])
            if term or trunc:
                break
        obs, _ = env.reset()
        if snap_seen > 200:
            break
    assert snap_seen > 0, "no snap state encountered; the case is unexercised"


# ---------------------------------------------------------- v5 floor + tie-break
@check
def test_v5_floor_is_a_noop_at_zero_and_clears_the_band_above_it():
    """The floor's two defining properties, on one geometry.

    At `c_floor = 0` nothing is removed -- this is what keeps the v4 arm reproducible after
    the module grew the switch -- and above it every surviving cell clears the floor, which
    is the invariant the route-clearance assertion rests on."""
    from core.graded_grid import build_graded_field
    sf = StubFilter([SQUARE], BIG_SECTOR)
    goal = np.array([20.0, 0.0])
    f0 = build_graded_field(sf, goal, pitch=0.75, c_floor=0.0)
    f5 = build_graded_field(sf, goal, pitch=0.75, c_floor=0.5)
    assert f0["n_floor_removed"] == 0, f0["n_floor_removed"]
    assert f0["c_floor"] == 0.0
    assert f5["n_floor_removed"] > 0, "the 0.5 NM band around the hull cannot be empty"
    assert np.all(f5["clearance"][f5["flyable"]] >= 0.5 - 1e-12)
    # The floor only ever removes cells, so the v5 domain is a subset of the v4 one.
    assert np.all(f0["flyable"][f5["flyable"]])


@check
def test_v5_floor_lengthens_D_and_never_shortens_it():
    """§2.4's regression guard in miniature: closing cells cannot shorten any route."""
    from core.graded_grid import build_graded_field
    sf = StubFilter([SQUARE], BIG_SECTOR)
    goal = np.array([20.0, 0.0])
    f0 = build_graded_field(sf, goal, pitch=0.75, c_floor=0.0)
    f5 = build_graded_field(sf, goal, pitch=0.75, c_floor=0.5)
    both = f0["flyable"] & f5["flyable"] & np.isfinite(f0["D"]) & np.isfinite(f5["D"])
    assert both.sum() > 1000
    assert np.all(f5["D"][both] >= f0["D"][both] - 1e-9)
    assert np.any(f5["D"][both] > f0["D"][both] + 1e-9), "no route lengthened at all"


@check
def test_v5_floor_closes_a_razor_gap_and_says_so():
    """The defect of record: a 0.8 NM gap is priced, not forbidden, under v4.

    v4 gives the far side a finite D through the slot -- the field mandates threading it.
    v5 removes the slot, and because the wall spans the sector there is no way around, so
    the far side becomes disconnected: infinite D, euclidean fallback, counted. That is the
    honest segmented verdict, and it is what §2.3 pins."""
    from core.graded_grid import build_graded_field
    sf = StubFilter(RAZOR_WALL, BIG_SECTOR)
    goal = np.array([20.0, 0.0])
    far = np.array([-20.0, 0.0])
    ox, oy = -60.0, -60.0
    ci, cj = int(round((far[0] - ox) / 0.75)), int(round((far[1] - oy) / 0.75))
    f0 = build_graded_field(sf, goal, pitch=0.75, c_floor=0.0)
    f5 = build_graded_field(sf, goal, pitch=0.75, c_floor=0.5)
    assert np.isfinite(f0["D"][ci, cj]), "v4 should route through the razor gap"
    assert not np.isfinite(f5["D"][ci, cj]), "v5 must not mandate an unflyable slot"
    assert f5["n_unreachable"] > 0


@check
def test_v5_tiebreak_is_exactly_v4_without_a_heading():
    """`heading=None` must be bit-identical to v4, or the two arms differ by more than the
    two switches they are supposed to differ by."""
    from core.graded_grid import build_graded_field, route_bearing
    sf = StubFilter([SQUARE], BIG_SECTOR)
    f = build_graded_field(sf, np.array([20.0, 0.0]), pitch=0.75)
    pts = np.array([[-20.0, 0.0], [-10.0, 8.0], [0.0, 12.0], [10.0, -9.0], [-6.0, -6.0]])
    a, ok_a = route_bearing(pts, f)
    b, ok_b = route_bearing(pts, f, heading=None)
    assert np.array_equal(a, b) and np.array_equal(ok_a, ok_b)


@check
def test_v5_tiebreak_splits_a_symmetric_ridge_by_heading():
    """The flicker fix, on the geometry that creates flicker.

    Dead astern of a symmetric obstacle both ways round are equally good, so the raw argmin
    picks whichever direction happens to index first and flips as the point moves. With a
    heading the choice follows the heading -- opposite headings must give opposite sides --
    and the chosen direction must still be inside the tie window, i.e. this buys commitment
    without buying a longer route."""
    from core.graded_grid import build_graded_field, route_bearing, TIE_EPS_NM
    sf = StubFilter([SQUARE], BIG_SECTOR)
    f = build_graded_field(sf, np.array([20.0, 0.0]), pitch=0.75)
    p = np.array([[-20.0, 0.0]])
    _, _, det = route_bearing(p, f, return_detail=True)
    up, _, det_up = route_bearing(p, f, heading=45.0, return_detail=True)
    dn, _, det_dn = route_bearing(p, f, heading=-45.0, return_detail=True)
    assert det_up["n_tied"][0] > 1, "no tie to break on a symmetric ridge"
    assert up[0, 1] > 0 and dn[0, 1] < 0, (up, dn)
    for d in (det_up, det_dn):
        assert d["d_selected"][0] <= d["d_min"][0] + TIE_EPS_NM + 1e-9
    # Self-reinforcing: having chosen a side, flying it keeps the choice.
    q = p + 3.0 * up
    again, _ = route_bearing(q, f, heading=float(np.degrees(np.arctan2(up[0, 1], up[0, 0]))))
    assert again[0, 1] > 0, again


@check
def test_v5_env_switches_and_keys():
    """Tier 0 for the v5 tag, plus the pin that keeps v4 reproducible: the two arms differ
    by exactly the two class attributes, and geo4 still builds a floorless field."""
    from bluesky_gym.envs.competition_env_geodesic4 import CompetitionEnvArcMaskGeo4
    from bluesky_gym.envs.competition_env_geodesic5 import CompetitionEnvArcMaskGeo5
    from core.graded_grid import C_FLOOR_NM
    assert CompetitionEnvArcMaskGeo4.route_c_floor == 0.0
    assert CompetitionEnvArcMaskGeo4.route_heading_tiebreak is False
    assert CompetitionEnvArcMaskGeo5.route_c_floor == C_FLOOR_NM
    assert CompetitionEnvArcMaskGeo5.route_heading_tiebreak is True
    env = CompetitionEnvArcMaskGeo5(traffic_mask=True, per_obstacle_hulls=True)
    obs, _ = env.reset(seed=13)
    assert env.observation_space == CompetitionEnvArcMaskGeo4(
        traffic_mask=True, per_obstacle_hulls=True).observation_space
    assert env._field["c_floor"] == C_FLOOR_NM and env._field["n_floor_removed"] > 0
    assert np.all(env._field["clearance"][env._field["flyable"]] >= C_FLOOR_NM - 1e-12)
    for k in ("route_cos", "route_sin", "route_distance"):
        assert obs[k].shape == (1,) and np.isfinite(obs[k]).all()
        assert env.observation_space.spaces[k].contains(obs[k]), (k, obs[k])
    state = env.np_random.bit_generator.state
    for _ in range(5):
        obs, _r, term, trunc, _i = env.step(np.array([0.3, 0.0]))
        for k in ("route_cos", "route_sin", "route_distance"):
            assert np.isfinite(obs[k]).all()
        assert isinstance(env._last_geo_offdomain, bool)
        if term or trunc:
            break
    assert env.np_random.bit_generator.state == state, "stepping drew from the scenario RNG"


# ------------------------------------------------ v6 never-empty bearing estimator
@check
def test_v6_default_reproduces_v5_bit_for_bit():
    """`never_empty=False` must be the v5 estimator exactly.

    §4.2 replays the v5 walker's own states through the v6 rule, so the v5 rule has to stay
    callable and unchanged or the control is gone -- the same argument v5's Deviation 2 made
    for keeping the floor and the tie-break as switches."""
    from core.graded_grid import build_graded_field, route_bearing
    sf = StubFilter([SQUARE], BIG_SECTOR)
    f = build_graded_field(sf, np.array([20.0, 0.0]), pitch=0.75, c_floor=0.5)
    pts = np.array([[-20.0, 0.0], [-10.0, 8.0], [0.0, 12.0], [10.0, -9.0], [-6.0, -6.0]])
    for hdg in (None, 30.0, -120.0):
        a, ok_a = route_bearing(pts, f, heading=hdg)
        b, ok_b = route_bearing(pts, f, heading=hdg, never_empty=False)
        assert np.array_equal(a, b) and np.array_equal(ok_a, ok_b), hdg


@check
def test_v6_is_v5_where_every_ray_is_clear():
    """The regression bar for open space, as an equality rather than a distribution.

    Where every direction's whole lookahead is in the domain, the furthest clear point *is*
    the endpoint, so the scores are v5's scores and the choice is v5's choice. §6's "open
    space must not move" watch has this exact subset behind it."""
    from core.graded_grid import build_graded_field, route_bearing
    sf = StubFilter([SQUARE], BIG_SECTOR)
    f = build_graded_field(sf, np.array([20.0, 0.0]), pitch=0.75, c_floor=0.5)
    # Far from the hull and well inside the sector: at these points the 25 NM lookahead is
    # bounded by half the distance to the goal, and no ray leaves the domain.
    pts = np.array([[-30.0, 30.0], [-25.0, 35.0], [-35.0, 25.0], [-28.0, 33.0]])
    a, ok_a, det_a = route_bearing(pts, f, heading=45.0, return_detail=True)
    b, ok_b, det_b = route_bearing(pts, f, heading=45.0, never_empty=True,
                                   return_detail=True)
    assert ok_a.all() and ok_b.all()
    # All rays clear means the score was taken at the last probe of every direction.
    assert np.all(det_b["frac_blocked_immediately"] == 0.0), det_b
    assert np.array_equal(a, b), (a, b)
    assert np.allclose(det_a["d_selected"], det_b["d_selected"])


@check
def test_v6_never_returns_the_degenerate_branch_off_domain_or_at_a_seam():
    """§2.5's assertion: the goal-bearing fallback is unreachable from any off-domain state.

    Three off-domain classes on one geometry -- deep inside a hull, inside the 0.5 NM floor
    band, and (on the razor wall) inside a component the goal is not in. v5 returns "no
    candidate" at every one and the env then reports the goal bearing, which points through
    the wall; v6 must return a usable direction at all of them."""
    from core.graded_grid import build_graded_field, route_bearing, in_domain
    sf = StubFilter([SQUARE], BIG_SECTOR)
    f = build_graded_field(sf, np.array([20.0, 0.0]), pitch=0.75, c_floor=0.5)
    band = np.array([[5.3, 0.0], [-5.2, 2.0], [0.0, 5.25]])     # inside the floor band
    deep = np.array([[0.0, 0.0], [2.0, -2.0]])                  # inside the hull
    off = np.vstack([band, deep])
    ind, _, _ = in_domain(off, f)
    assert not ind.any(), "test points are supposed to be off-domain"
    _, ok5 = route_bearing(off, f, heading=0.0)
    assert not ok5.any(), "v5 is supposed to fail here; if it does not, the case moved"
    _, ok6, det6 = route_bearing(off, f, heading=0.0, never_empty=True, return_detail=True)
    assert ok6.all(), (ok6, det6["branch"])

    sf2 = StubFilter(RAZOR_WALL, BIG_SECTOR)
    f2 = build_graded_field(sf2, np.array([20.0, 0.0]), pitch=0.75, c_floor=0.5)
    far = np.array([[-20.0, 0.0], [-30.0, 10.0]])               # disconnected component
    ind2, ci2, cj2 = in_domain(far, f2)
    assert f2["flyable"][ci2, cj2].all() and not ind2.any(), (
        "the disconnected cells must be flyable-but-infinite, or the predicate under test "
        "is not the one that matters")
    _, ok5b = route_bearing(far, f2, heading=0.0)
    assert not ok5b.any()
    _, ok6b, _ = route_bearing(far, f2, heading=0.0, never_empty=True, return_detail=True)
    assert ok6b.all(), "a disconnected component must still get a direction"


@check
def test_v6_projection_is_the_cell_the_potential_prices():
    """The point of the whole change: the observation must aim at what the reward pays for.

    `Phi` off the domain is `_nearest_flyable` -- the nearest cell with a finite route, plus
    the euclidean distance to it. v6's projection has to be that same cell, tie-breaking
    included, or the two disagree again in a new place."""
    from core.graded_grid import (build_graded_field, project_to_domain, route_distance,
                                  _nearest_flyable)
    sf = StubFilter([SQUARE], BIG_SECTOR)
    f = build_graded_field(sf, np.array([20.0, 0.0]), pitch=0.75, c_floor=0.5)
    off = np.array([[0.0, 0.0], [5.3, 0.0], [-5.2, 2.0], [2.0, -2.0]])
    proj, dist = project_to_domain(off, f)
    ox, oy = f["origin"]
    h = f["pitch"]
    pi = np.round((proj[:, 0] - ox) / h).astype(int)
    pj = np.round((proj[:, 1] - oy) / h).astype(int)
    phi_direct = f["D"][pi, pj] + dist
    phi_env = _nearest_flyable(off, f, f["D"])
    assert np.allclose(phi_direct, phi_env), (phi_direct, phi_env)
    # `route_distance` equals that only where `_bilinear` has no usable corner at all --
    # within a cell of the domain it still interpolates from the corners that survive, and
    # the two agree in the limit rather than pointwise. Deep inside a hull there is no such
    # corner, so the projection is the whole of the potential there.
    deep = np.array([[0.0, 0.0], [2.0, -2.0]])
    assert np.allclose(route_distance(deep, f), _nearest_flyable(deep, f, f["D"]))


@check
def test_v6_offdomain_branch_classification_and_the_domain_edge_step():
    """§2.2's two branches, and the reason only one of them is reachable.

    The domain test is a cell test -- a point is off-domain when the cell it *rounds to* is
    off-domain -- because that is the test the probe scan applies to its own `t = 0` probe,
    and the two must agree or rule 1 can be handed a point whose first probe it rejects.
    That has a consequence for the pinned half-pitch threshold: if p rounds to an off-domain
    cell, then p lies on that cell's side of every bisector, so its distance to any
    in-domain cell centre exceeds half the spacing to it, i.e. **> 0.375 NM for an axis
    neighbour and > 0.53 for a diagonal one**. The "evaluate from the projection" branch is
    therefore unreachable at the pinned threshold, and every off-domain state takes the
    re-entry branch. Asserted here rather than left to be discovered in the eval.

    What survives is one discontinuity, at the domain edge itself: in-domain the bearing is
    the route, one cell out it is the direction back into the domain. Measured, not
    asserted -- the order's count-don't-assert clause governs it.
    """
    from core.graded_grid import (build_graded_field, route_bearing, project_to_domain,
                                  in_domain, OFFDOMAIN_REENTRY_NM)
    sf = StubFilter([SQUARE], BIG_SECTOR)
    f = build_graded_field(sf, np.array([20.0, 0.0]), pitch=0.75, c_floor=0.5)
    # From open space west of the hull, through the floor band, into the hull interior.
    xs = np.linspace(-8.0, -3.0, 200)
    pts = np.stack([xs, np.zeros_like(xs)], axis=1)
    ind, _, _ = in_domain(pts, f)
    proj, dist = project_to_domain(pts, f)
    g, ok, det = route_bearing(pts, f, heading=180.0, never_empty=True, return_detail=True)
    assert ok.all()
    out = ~ind
    assert ind.any() and out.any()
    assert np.all(det["branch"][ind] == 0), det["branch"][ind]
    # The unreachability claim, as a measurement on this geometry and not only an argument.
    assert dist[out].min() > OFFDOMAIN_REENTRY_NM, dist[out].min()
    assert np.all(det["branch"][out] == 2), det["branch"][out]
    # The re-entry branch points at the domain: moving along it must reduce the distance to
    # the projection, which is what "re-enter first" means.
    assert np.all(np.sum(g[out] * (proj[out] - pts[out]), axis=1) > 0.0)
    # The domain-edge step, in degrees, at the last in-domain / first off-domain pair.
    k = int(np.where(out)[0][0])
    a = np.degrees(np.arctan2(g[k - 1, 1], g[k - 1, 0]))
    b = np.degrees(np.arctan2(g[k, 1], g[k, 0]))
    step = abs((b - a + 180.0) % 360.0 - 180.0)
    assert 0.0 <= step <= 180.0
    print(f"        (domain-edge bearing step on this geometry: {step:.1f} deg)")


@check
def test_v6_env_switch_keys_and_disconnected_flag():
    """Tier 0 for the v6 tag: the switch is on, the observation space has not moved, the
    three route keys stay in bounds and finite, the estimator never reports degenerate, and
    the scenario RNG is untouched by stepping."""
    from bluesky_gym.envs.competition_env_geodesic4 import CompetitionEnvArcMaskGeo4
    from bluesky_gym.envs.competition_env_geodesic5 import CompetitionEnvArcMaskGeo5
    from bluesky_gym.envs.competition_env_geodesic6 import CompetitionEnvArcMaskGeo6
    from core.graded_grid import C_FLOOR_NM
    assert CompetitionEnvArcMaskGeo4.route_never_empty is False
    assert CompetitionEnvArcMaskGeo5.route_never_empty is False
    assert CompetitionEnvArcMaskGeo6.route_never_empty is True
    assert CompetitionEnvArcMaskGeo6.route_c_floor == C_FLOOR_NM
    assert CompetitionEnvArcMaskGeo6.route_heading_tiebreak is True
    env = CompetitionEnvArcMaskGeo6(traffic_mask=True, per_obstacle_hulls=True)
    obs, _ = env.reset(seed=13)
    assert env.observation_space == CompetitionEnvArcMaskGeo4(
        traffic_mask=True, per_obstacle_hulls=True).observation_space
    assert isinstance(env._geo_disconnected, bool)
    state = env.np_random.bit_generator.state
    # The snap branch returns before `route_bearing` is called at all, so v6 cannot move
    # it; asserted here anyway on whatever snap states this rollout happens to visit, so
    # the claim is checked under `route_never_empty=True` rather than only under geo4's
    # copy of the same test.
    for _ in range(8):
        obs, _r, term, trunc, _i = env.step(np.array([0.6, 0.0]))
        for k in ("route_cos", "route_sin", "route_distance"):
            assert np.isfinite(obs[k]).all()
            assert env.observation_space.spaces[k].contains(obs[k]), (k, obs[k])
        assert not env._last_route_degenerate, "the goal-bearing fallback fired under v6"
        if env._last_route_snap:
            assert np.isclose(obs["route_cos"][0], obs["cos_drift"][0])
            assert np.isclose(obs["route_sin"][0], obs["sin_drift"][0])
        if term or trunc:
            break
    assert env.np_random.bit_generator.state == state, "stepping drew from the scenario RNG"


@check
def test_v6_path_length_is_at_most_the_cost_and_matches_a_straight_run():
    """§3.1's correction, and the inequality that makes it one-directional.

    Every edge weight is its octile length times a multiplier >= 1, so the geometric length
    of the D-optimal route is at most D. In open space the multiplier is exactly 1 and the
    two coincide."""
    from core.graded_grid import build_graded_field, route_path_length
    sf = StubFilter([SQUARE], BIG_SECTOR)
    goal = np.array([20.0, 0.0])
    f = build_graded_field(sf, goal, pitch=0.75, c_floor=0.5, with_predecessors=True)
    ox, oy = f["origin"]
    h = f["pitch"]
    for p in ([-20.0, 0.0], [-10.0, 8.0], [0.0, 12.0], [10.0, -9.0], [30.0, 20.0]):
        ci = int(round((p[0] - ox) / h))
        cj = int(round((p[1] - oy) / h))
        L = route_path_length(f, (ci, cj))
        assert L <= f["D"][ci, cj] + 1e-9, (p, L, f["D"][ci, cj])
        assert L >= np.linalg.norm(np.array(p) - goal) - 2.0, (p, L)
    # Open space, straight shot: cost and length agree.
    ci = int(round((30.0 - ox) / h))
    cj = int(round((20.0 - oy) / h))
    assert abs(route_path_length(f, (ci, cj)) - f["D"][ci, cj]) < 1e-6


# --------------------------------------------------------------- env-level identity
@check
def test_env_observation_space_and_rng_are_untouched():
    """The geodesic env must be observationally identical to `arcmask_pohull` (this is
    a reward-and-tag change), and its graph build must not draw from the scenario RNG."""
    from bluesky_gym.envs.competition_env_arcmask import CompetitionEnvArcMask
    from bluesky_gym.envs.competition_env_geodesic import CompetitionEnvArcMaskGeo
    base = CompetitionEnvArcMask(traffic_mask=True, per_obstacle_hulls=True)
    geo = CompetitionEnvArcMaskGeo(traffic_mask=True, per_obstacle_hulls=True)
    assert base.observation_space == geo.observation_space
    assert base.action_space == geo.action_space
    # Same scenario from the same seed: the graph build is downstream of every draw.
    b_obs, _ = base.reset(seed=7)
    b_goal = (base.goal_lat, base.goal_lon)
    del base
    g_obs, _ = geo.reset(seed=7)
    assert (geo.goal_lat, geo.goal_lon) == b_goal
    assert set(b_obs) == set(g_obs)
    assert geo._geo["n_nodes"] > 1
    # reset() itself asserts the bit-generator state either side of the build; assert
    # the assertion is live by checking a second reset still tracks the same stream.
    state = geo.np_random.bit_generator.state
    geo.reset()
    assert geo.np_random.bit_generator.state != state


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
    sys.exit(main())
