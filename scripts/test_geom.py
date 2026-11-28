"""
Tier 0 static tests for the Step-4 polygon-aware obstacle geometry.

No training. Verifies, on real seeded scenarios:
  * obs shape / finite / bounds for both SA and MA envs
  * inside-flag correctness vs BlueSky's own checkInside (the metric's source)
  * nearest-boundary distance vs an independent shapely computation
  * body-frame rotation invariance (rotate ownship heading + world -> same body obs)
  * the route-information boundary (geom obs never touches scenario.intruder_routes)
  * per-step throughput budget vs the base env

Run from repo root:  python -m scripts.test_geom
"""
import sys, os, time
sys.path.insert(0, "/Users/cz/bluesky-gym")

import numpy as np
import gymnasium as gym
from shapely.geometry import Point, Polygon

import bluesky as bs
import bluesky_gym.envs.common.functions as fn
from bluesky_gym.envs.competition_env_geom import CompetitionEnvGeomShaped
from bluesky_gym.envs.competition_env_shaped import CompetitionEnvShaped
from bluesky_gym.envs import competition_geom as G

NM2KM = 1.852
FAILS = []

def check(name, cond, detail=""):
    tag = "PASS" if cond else "FAIL"
    print(f"  [{tag}] {name}" + (f" — {detail}" if detail else ""))
    if not cond:
        FAILS.append(name)


def test_sa_shape_finite_bounds():
    print("\n== SA: shape / finite / bounds ==")
    env = CompetitionEnvGeomShaped(n_intruders=10, n_obstacles=5)
    obs, _ = env.reset(seed=42)
    space = env.observation_space
    # every geom key present, right shape, inside space, finite
    for k in G.GEOM_KEYS:
        check(f"key present: {k}", k in obs)
        check(f"shape {k}", obs[k].shape == (5,), str(obs[k].shape))
        check(f"finite {k}", np.all(np.isfinite(obs[k])))
    check("obs in observation_space", space.contains(obs))
    # inside flag is 0/1; cos/sin within [-1,1]
    for k in G.GEOM_KEYS:
        if k == "obstacle_inside":
            check("inside is 0/1", set(np.unique(obs[k])).issubset({0.0, 1.0}))
        elif k != "obstacle_signed_dist":
            check(f"{k} in [-1,1]", np.all(np.abs(obs[k]) <= 1.0 + 1e-9))
    # step a few times, keep checking finiteness + containment
    ok_fin, ok_con = True, True
    for _ in range(50):
        obs, *_ , term, trunc, _ = env.step(env.action_space.sample())
        ok_fin &= all(np.all(np.isfinite(obs[k])) for k in G.GEOM_KEYS)
        ok_con &= space.contains(obs)
        if term or trunc:
            obs, _ = env.reset()
    check("finite over 50 steps", ok_fin)
    check("contained over 50 steps", ok_con)
    env.close()


def test_inside_flag_vs_bluesky():
    """The inside flag (pure ray-cast) must agree with BlueSky's checkInside,
    which is what the scored metric time_in_restricted_area uses."""
    print("\n== SA: inside flag vs BlueSky checkInside ==")
    env = CompetitionEnvGeomShaped(n_intruders=10, n_obstacles=5)
    agree = total = disagreements = 0
    inside_seen = 0
    for seed in range(8):
        obs, _ = env.reset(seed=seed)
        for _ in range(120):
            obs, *_, term, trunc, _ = env.step(env.action_space.sample())
            idx = bs.traf.id2idx(env.agent)
            lat, lon, alt = bs.traf.lat[idx], bs.traf.lon[idx], bs.traf.alt[idx]
            # BlueSky truth per obstacle
            bs_inside = any(
                env._check_inside(name, lat, lon, alt)
                for name in env._obstacle_area_names)
            geom_inside = bool(np.any(obs["obstacle_inside"] > 0.5))
            total += 1
            agree += (bs_inside == geom_inside)
            disagreements += (bs_inside != geom_inside)
            inside_seen += bs_inside
            if term or trunc:
                break
    check("inside flag agrees with BlueSky",
          disagreements == 0, f"{agree}/{total} agree, {inside_seen} inside-samples")
    env.close()


def test_nearest_dist_vs_shapely():
    print("\n== geom core: nearest distance vs shapely ==")
    rng = np.random.default_rng(0)
    max_err = 0.0
    for _ in range(200):
        # random polygon (star-shaped, like the scenario generator)
        nv = rng.integers(3, 9)
        ang = np.sort(rng.uniform(0, 2*np.pi, nv))
        r = rng.uniform(5, 20, nv)
        xs = r*np.cos(ang)*rng.uniform(1, 2.5)
        ys = r*np.sin(ang)
        verts = np.column_stack([xs, ys])
        poly = Polygon(verts)
        if not poly.is_valid:
            continue
        p = rng.uniform(-40, 40, 2)
        _, d_geom = G._nearest_boundary_vec(p, verts)
        d_shp = poly.exterior.distance(Point(p))
        max_err = max(max_err, abs(d_geom - d_shp))
    check("nearest-boundary dist matches shapely", max_err < 1e-6, f"max_err={max_err:.2e} NM")

    # inside test vs shapely on the same setup
    print("\n== geom core: inside test vs shapely ==")
    mism = 0
    for _ in range(400):
        nv = rng.integers(3, 9)
        ang = np.sort(rng.uniform(0, 2*np.pi, nv))
        r = rng.uniform(5, 20, nv)
        verts = np.column_stack([r*np.cos(ang)*rng.uniform(1, 2.5), r*np.sin(ang)])
        poly = Polygon(verts)
        if not poly.is_valid:
            continue
        p = rng.uniform(-25, 25, 2)
        # avoid the measure-zero boundary where the two conventions can differ
        if poly.exterior.distance(Point(p)) < 1e-6:
            continue
        mism += (G._point_in_poly(p, verts) != poly.contains(Point(p)))
    check("inside test matches shapely", mism == 0, f"{mism} mismatches / ~400")


def test_body_frame_rotation_invariance():
    """Rotate the ownship heading and the whole world by the same angle about the
    ownship: the body-frame geom features must be (approximately) unchanged."""
    print("\n== geom core: body-frame rotation invariance ==")
    rng = np.random.default_rng(3)
    polys = []
    for _ in range(5):
        c = rng.uniform(-30, 30, 2)
        nv = rng.integers(3, 9)
        ang = np.sort(rng.uniform(0, 2*np.pi, nv))
        r = rng.uniform(5, 20, nv)
        polys.append(c + np.column_stack([r*np.cos(ang)*1.8, r*np.sin(ang)]))
    own = np.array([0.0, 0.0])
    hdg0 = 30.0
    base = G.geom_features(own, hdg0, polys, 5)

    def rot(v, deg):
        a = np.deg2rad(deg)
        # rotate an (north,east) vector by +deg in the NE plane
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        return v @ R.T

    max_diff = 0.0
    for dpsi in (17.0, 90.0, -123.0):
        rpolys = [own + rot(pp - own, dpsi) for pp in polys]
        rot_feat = G.geom_features(own, hdg0 + dpsi, rpolys, 5)
        for k in G.GEOM_KEYS:
            max_diff = max(max_diff, float(np.max(np.abs(base[k] - rot_feat[k]))))
    check("body-frame features rotation-invariant", max_diff < 1e-9, f"max_diff={max_diff:.2e}")


def test_route_boundary():
    """Tier 0 assertion: the geom observe path must never dereference the
    intruders' future routes. Poison scenario.intruder_routes and confirm
    _geom_obs still works."""
    print("\n== SA: route-information boundary ==")
    env = CompetitionEnvGeomShaped(n_intruders=10, n_obstacles=5)
    env.reset(seed=42)
    class Boom(list):
        def __getitem__(self, i):
            raise AssertionError("geom obs dereferenced scenario.intruder_routes")
    saved = env.scenario.intruder_routes
    env.scenario.intruder_routes = Boom(saved)
    try:
        _ = env._geom_obs(env.agent)
        check("geom obs ignores intruder_routes", True)
    except AssertionError as e:
        check("geom obs ignores intruder_routes", False, str(e))
    finally:
        env.scenario.intruder_routes = saved
    env.close()


def test_ma_shape():
    print("\n== MA: shape / finite / bounds ==")
    from bluesky_zoo.competition.competition_geom import CompetitionZooEnvGeomShaped
    env = CompetitionZooEnvGeomShaped(n_agents=10, n_obstacles=5)
    obs, _ = env.reset(seed=42)
    a0 = env.agents[0]
    space = env.observation_space(a0)
    ok = True
    for a in env.agents:
        for k in G.GEOM_KEYS:
            ok &= obs[a][k].shape == (5,) and np.all(np.isfinite(obs[a][k]))
        ok &= space.contains(obs[a])
    check("all agents: geom keys shaped/finite/contained", ok)
    env.close()


def test_throughput():
    print("\n== SA: throughput (geom vs base) ==")
    def bench(EnvCls, n=400):
        env = EnvCls(n_intruders=10, n_obstacles=5)
        env.reset(seed=1)
        t0 = time.perf_counter()
        steps = 0
        for _ in range(n):
            _, _, term, trunc, _ = env.step(env.action_space.sample())
            steps += 1
            if term or trunc:
                env.reset()
        dt = time.perf_counter() - t0
        env.close()
        return steps / dt
    base = bench(CompetitionEnvShaped)
    geom = bench(CompetitionEnvGeomShaped)
    slow = 100.0 * (1 - geom / base)
    check("geom overhead < 25%", slow < 25.0,
          f"base {base:.0f} st/s, geom {geom:.0f} st/s ({slow:+.1f}% slower)")


if __name__ == "__main__":
    test_nearest_dist_vs_shapely()
    test_body_frame_rotation_invariance()
    test_sa_shape_finite_bounds()
    test_inside_flag_vs_bluesky()
    test_route_boundary()
    test_ma_shape()
    test_throughput()
    print("\n" + ("ALL PASS" if not FAILS else f"FAILURES: {FAILS}"))
    sys.exit(1 if FAILS else 0)
