"""
Offline validation for the geodesic potential (``GEODESIC_SHAPING.md`` §5).

Runs without BlueSky: the scenario stream is reproduced directly from
``core.scenario.ScenarioGenerator`` seeded exactly as ``CompetitionEnv.reset`` seeds it
(``gymnasium.utils.seeding.np_random(seed)``, then one ``generate`` call per episode),
so episode *k* here is episode *k* of the dev-2024 evaluation stream. The env-side
identity of that reproduction is checked separately by ``--check stream`` in
``scripts/check_geodesic_stream.py``, which does need the simulator.

Checks (each is a ``--check`` value; ``all`` runs the offline set):

``sweep``       §5.5 -- build the graph for every dev scenario and report build-time,
                node/edge counts, goal-inside-inflated-hull and start-inside counts,
                and the unreachable-goal count.
``grid``        §5.3 -- the no-local-minimum property. On a ~1 NM grid over the feasible
                region, greedy descent on Phi from every feasible cell must reach the
                goal. Moves are restricted to feasible neighbours (an 8-neighbour hop
                across a 1.2 NM-inflated corner would otherwise cut through a hull and
                read as a spurious failure), and two failure classes are reported
                separately: a *sealed* cell, whose visible nodes all have infinite cost
                (a real consequence of 2.4 NM inflation closing a narrow corridor,
                which §3.1 intends), and a *stuck* cell, which has a finite potential
                and no strictly-lower feasible neighbour -- that one is a graph bug.
``continuity``  §5.4 -- max single-step |dPhi| along dense straight transects at 0.1 NM
                spacing; visibility handoffs should be smooth.

Grid descent is necessary, not sufficient: the aircraft moves under a ~1.75 deg/s
turn-rate limit, not 8-neighbour hops.
"""
import argparse
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
from gymnasium.utils import seeding
from shapely.geometry import Polygon

from bluesky_gym.envs.common import functions as fn
from core.geodesic import (build_graph, geodesic_distance, outside_feasible,
                           INFLATE_NM, INTERIOR_EPS_NM, FALLBACK_MODE, _strictly_inside)
from core.safety_filter import SafetyFilter, _convex_halfplanes
from core.scenario import ScenarioGenerator

# CompetitionEnvShield's auto-formula at the deployed configuration
# (ac_spd=150 m/s, action_frequency=10): max(1.0, 1.5 * 150 * 10 / 1852).
MARGIN_NM = max(1.0, 1.5 * 150.0 * 10 / 1852.0)
CENTER = (52.0, 4.0)


def scenario_stream(seed, n, n_obstacles=5, n_intruders=10, ac_spd=150.0, center=CENTER):
    """The env's own scenario sequence, reproduced without the simulator."""
    rng, _ = seeding.np_random(seed)
    gen = ScenarioGenerator(n_obstacles=n_obstacles, n_intruders=n_intruders,
                            agent_speed=ac_spd, center=center)
    for _ in range(n):
        yield gen.generate(rng)


def filter_for(scenario, margin_nm=MARGIN_NM):
    sf = SafetyFilter(margin_nm=margin_nm)
    sf.reset(scenario)
    return sf


def graph_for(scenario, per_obstacle=True, v3=False):
    """The episode's graph. With ``v3`` the sealed-interior table is attached, which is
    the only difference between the two geodesic tags."""
    sf = filter_for(scenario)
    goal_nm = fn.latlong_to_nm(np.array(scenario.center),
                               np.array(scenario.agents[0].goal))
    g = build_graph(sf, goal_nm, per_obstacle=per_obstacle)
    if v3:
        from core.geodesic import build_sealed_table
        g["sealed"] = build_sealed_table(g)
    return sf, g


def _start_nm(scenario):
    return fn.latlong_to_nm(np.array(scenario.center),
                            np.array(scenario.agents[0].start))


# ------------------------------------------------------------------------ sweep
def run_sweep(args):
    rows = []
    for i, sc in enumerate(scenario_stream(args.eval_seed, args.episodes)):
        sf, g = graph_for(sc, per_obstacle=not args.cluster_hulls, v3=args.v3)
        start = _start_nm(sc)
        goal = g["nodes"][0]
        inside_start = sum(int(_strictly_inside(start, h)[0]) for h in g["hulls"])
        d_start, fb_start, un_start, dp_start, _sl = geodesic_distance(start[None, :], g)
        rows.append(dict(
            episode=i, n_nodes=g["n_nodes"], n_nodes_raw=g["n_nodes_raw"],
            n_edges=g["n_edges"], n_unreachable_nodes=g["n_unreachable"],
            build_ms=1e3 * g["build_time_s"],
            goal_in_hull=len(g["goal_hulls"]), start_in_hull=inside_start,
            sector_degenerate=int(g["sector_degenerate"]),
            start_fallback=int(fb_start[0]), start_unreachable=int(un_start[0]),
            geo_start_nm=float(d_start[0]),
            euclid_start_nm=float(np.linalg.norm(start - goal)),
        ))
        if args.progress and (i + 1) % args.progress == 0:
            print(f"  ... {i+1}/{args.episodes}", flush=True)

    def col(k):
        return np.array([r[k] for r in rows], dtype=np.float64)

    detour = col("geo_start_nm") / np.maximum(col("euclid_start_nm"), 1e-9)
    summary = dict(
        episodes=len(rows),
        nodes_mean=float(col("n_nodes").mean()), nodes_min=int(col("n_nodes").min()),
        nodes_max=int(col("n_nodes").max()),
        nodes_pruned_mean=float((col("n_nodes_raw") - col("n_nodes")).mean()),
        edges_mean=float(col("n_edges").mean()), edges_max=int(col("n_edges").max()),
        build_ms_mean=float(col("build_ms").mean()),
        build_ms_p50=float(np.percentile(col("build_ms"), 50)),
        build_ms_p95=float(np.percentile(col("build_ms"), 95)),
        build_ms_max=float(col("build_ms").max()),
        goal_in_hull_episodes=int((col("goal_in_hull") > 0).sum()),
        start_in_hull_episodes=int((col("start_in_hull") > 0).sum()),
        start_fallback_episodes=int(col("start_fallback").sum()),
        start_unreachable_episodes=int(col("start_unreachable").sum()),
        unreachable_node_episodes=int((col("n_unreachable_nodes") > 0).sum()),
        unreachable_nodes_total=int(col("n_unreachable_nodes").sum()),
        sector_degenerate_episodes=int(col("sector_degenerate").sum()),
        detour_ratio_mean=float(detour.mean()), detour_ratio_max=float(detour.max()),
        detour_over_1pct_episodes=int((detour > 1.01).sum()),
    )
    print(json.dumps(summary, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(dict(summary=summary, rows=rows), fh)
        print(f"[sweep] wrote {args.out}")
    return summary


# ------------------------------------------------------------------------- grid
def _feasible_grid(sc, g, spacing_nm):
    """Grid points inside the eroded sector and outside every inflated hull."""
    eroded = g["sector_eroded"]
    minx, miny, maxx, maxy = eroded.bounds
    xs = np.arange(minx, maxx + spacing_nm, spacing_nm)
    ys = np.arange(miny, maxy + spacing_nm, spacing_nm)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
    sector_hp = _convex_halfplanes(np.asarray(eroded.exterior.coords[:-1],
                                              dtype=np.float64))
    ok = _strictly_inside(pts, sector_hp, eps=0.0)
    for h in g["hulls"]:
        ok &= ~_strictly_inside(pts, h)
    return xs, ys, gx.shape, ok.reshape(gx.shape), pts.reshape(gx.shape + (2,))


def _fine_descent_available(p, g, sector_hp, radii=(0.05, 0.2, 0.5), n_dirs=72,
                            mode=FALLBACK_MODE, feasible=None):
    """Is there a *feasible* direction of strict descent within a small radius of p?

    The 1 NM grid descent of §5.3 cannot follow a corridor thinner than its own
    spacing: between two hulls whose inflated boundaries leave a ~0.5 NM gap, every
    8-neighbour step off a feasible cell lands inside a hull and the cell reads as a
    local minimum however fine the grid, because the grid is axis-aligned and the
    corridor is not. This probe answers the question the grid is a proxy for --
    "is p a strict local minimum of Phi over the feasible set" -- without any grid.
    A cell where this finds descent is a grid artefact; a cell where it does not is a
    real local minimum, which is the graph bug §5.3 exists to catch.
    """
    d0, _, _, _, _ = geodesic_distance(np.asarray(p, dtype=np.float64)[None, :], g,
                                       fallback_mode=mode)
    ang = np.linspace(0.0, 2 * np.pi, n_dirs, endpoint=False)
    circle = np.stack([np.cos(ang), np.sin(ang)], axis=1)
    for r in radii:
        q = np.asarray(p, dtype=np.float64)[None, :] + r * circle
        # `sector_hp` is the TRUE sector here (corrected domain); hull exclusion is by
        # the caller's own flyability test, passed in as `feasible`.
        ok = _strictly_inside(q, sector_hp, eps=0.0)
        if feasible is not None:
            ok &= feasible(q)
        if not ok.any():
            continue
        d, _, _, _, _ = geodesic_distance(q[ok], g, fallback_mode=mode)
        if (d < d0[0] - 1e-9).any():
            return True
    return False


def _mask_halfplanes(sf, per_obstacle=True):
    """Half-plane form of the **mask** hulls -- the hazard set the deployed policy is
    actually constrained by, un-inflated. The flyable region is their complement inside
    the true sector."""
    from core.geodesic import mask_hull_polys
    from shapely.geometry import Polygon as _Poly
    return [_convex_halfplanes(
        np.asarray(_Poly(poly).convex_hull.exterior.coords[:-1], dtype=np.float64))
        for poly in mask_hull_polys(sf, per_obstacle)]


def _flyable_grid(sc, sf, g, spacing_nm, per_obstacle=True):
    """The **mask-flyable** region: inside the TRUE sector, outside the MASK hulls only.

    This is the domain correction of 2026-08-25. The v1 grid sampled the graph's own
    feasible set -- outside the *inflated* hulls, inside the *eroded* sector -- which
    excluded exactly the two places the aircraft legally flies and the v1 potential
    misbehaved: the ~1.2 NM ring between each mask hull and its inflated hull, and the
    strip between the eroded and true sector boundaries. Sampling here puts both back in.

    Returns the grid plus per-cell class masks (``ring``, ``strip``, ``core``).
    """
    sector = sf._sector
    minx, miny, maxx, maxy = sector.bounds
    xs = np.arange(minx, maxx + spacing_nm, spacing_nm)
    ys = np.arange(miny, maxy + spacing_nm, spacing_nm)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)

    sector_hp = _convex_halfplanes(np.asarray(sector.exterior.coords[:-1],
                                              dtype=np.float64))
    flyable = _strictly_inside(pts, sector_hp, eps=0.0)
    for hp in _mask_halfplanes(sf, per_obstacle):
        flyable &= ~_strictly_inside(pts, hp)

    ring = np.zeros(len(pts), dtype=bool)
    for hull in g["hulls"]:
        ring |= _strictly_inside(pts, hull)
    strip = ~_strictly_inside(pts, g["sector_hp"], eps=0.0)
    shape = gx.shape
    return (xs, ys, shape, flyable.reshape(shape), pts.reshape(shape + (2,)),
            (ring & flyable).reshape(shape), (strip & flyable).reshape(shape))


def run_grid(args):
    """§5.3, domain corrected 2026-08-25: greedy descent over the **mask-flyable**
    region -- inside the true sector, outside the mask hulls only, 0.75 NM grid.

    That domain includes the inflated-hull rings and the sector boundary strip, which
    the v1 grid excluded and which is where the v1 potential's cliffs lived. Descent
    moves are restricted to flyable neighbours. The field is computed once per scenario
    (8 shifted comparisons) rather than per starting cell, and the walk that follows the
    resulting pointers is the same greedy descent a naive per-cell loop would do.

    Terminal cells are classified by where they sit -- ``ring`` (inside an inflated
    hull), ``strip`` (outside the eroded sector), or ``core`` -- which is what makes the
    v1 negative control legible: all of its terminals should be ring cells.
    """
    total_cells = stuck = sealed = cycles = 0
    per_scenario = []
    for i, sc in _selected(args):
        sf, g = graph_for(sc, per_obstacle=not args.cluster_hulls, v3=args.v3)
        xs, ys, shape, feas, pts, ring, strip = _flyable_grid(
            sc, sf, g, args.spacing, per_obstacle=not args.cluster_hulls)
        flat = pts.reshape(-1, 2)
        phi = np.full(len(flat), -np.inf)
        fb = np.zeros(len(flat), dtype=bool)
        un = np.zeros(len(flat), dtype=bool)
        idx = np.where(feas.ravel())[0]
        for lo in range(0, len(idx), 4096):
            sl = idx[lo:lo + 4096]
            d, f, u, _dp, _sl = geodesic_distance(flat[sl], g, fallback_mode=args.fallback_mode)
            phi[sl] = -d
            fb[sl] = f
            un[sl] = u
        phi = phi.reshape(shape)
        unl = un.reshape(shape)
        n_i, n_j = shape

        # Terminal set: cells within goal_tol grid steps of the goal.
        goal = g["nodes"][0]
        dist_goal = np.linalg.norm(flat - goal[None, :], axis=1).reshape(shape)
        arrived = feas & (dist_goal <= args.goal_tol * args.spacing)
        if not arrived.any():                     # goal outside the feasible grid
            arrived = feas & (dist_goal <= dist_goal[feas].min() + 1e-9)

        # Steepest feasible ascent on Phi (= descent on distance).
        best_val = np.full(shape, -np.inf)
        best_di = np.zeros(shape, dtype=np.int8)
        best_dj = np.zeros(shape, dtype=np.int8)
        padded = np.where(feas, phi, -np.inf)
        for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1),
                       (-1, -1), (-1, 1), (1, -1), (1, 1)]:
            shifted = np.full(shape, -np.inf)
            si = slice(max(0, -di), n_i - max(0, di))
            sj = slice(max(0, -dj), n_j - max(0, dj))
            ti = slice(max(0, di), n_i - max(0, -di))
            tj = slice(max(0, dj), n_j - max(0, -dj))
            shifted[si, sj] = padded[ti, tj]
            take = shifted > best_val
            best_val = np.where(take, shifted, best_val)
            best_di = np.where(take, np.int8(di), best_di)
            best_dj = np.where(take, np.int8(dj), best_dj)
        descends = feas & (best_val > phi + 1e-9)

        # Classify every feasible cell by walking the pointer field, memoised.
        UNKNOWN, GOAL, STUCK, SEALED, CYCLE = 0, 1, 2, 3, 4
        label = np.zeros(shape, dtype=np.int8)
        label[arrived] = GOAL
        terminal_stuck = feas & ~arrived & ~descends
        label[terminal_stuck & unl] = SEALED
        label[terminal_stuck & ~unl] = STUCK
        for (ci, cj) in np.argwhere(feas & (label == UNKNOWN)):
            path = []
            cur = (int(ci), int(cj))
            guard = 4 * (n_i + n_j)
            while label[cur] == UNKNOWN and guard > 0:
                path.append(cur)
                label[cur] = -1                    # in-progress marker
                cur = (cur[0] + int(best_di[cur]), cur[1] + int(best_dj[cur]))
                guard -= 1
            res = CYCLE if label[cur] in (-1, UNKNOWN) else label[cur]
            for cell in path:
                label[cell] = res

        # Every *terminal* stuck cell re-checked without the grid (see the helper), and
        # classified by where it sits.
        sector_hp = _convex_halfplanes(
            np.asarray(sf._sector.exterior.coords[:-1], dtype=np.float64))
        mask_hps = _mask_halfplanes(sf, per_obstacle=not args.cluster_hulls)

        def _flyable(q, _hps=mask_hps):
            ok = np.ones(len(q), dtype=bool)
            for hp in _hps:
                ok &= ~_strictly_inside(q, hp)
            return ok
        artefact = real_min = 0
        real_cells = []
        term_ring = term_strip = term_core = 0
        for (ci, cj) in np.argwhere(terminal_stuck & ~unl):
            if ring[ci, cj]:
                term_ring += 1
            elif strip[ci, cj]:
                term_strip += 1
            else:
                term_core += 1
            if _fine_descent_available(pts[ci, cj], g, sector_hp,
                                       mode=args.fallback_mode, feasible=_flyable):
                artefact += 1
            else:
                real_min += 1
                real_cells.append([float(pts[ci, cj][0]), float(pts[ci, cj][1])])

        s_goal = int((label == GOAL).sum())
        s_stuck = int((label == STUCK).sum())
        s_sealed = int((label == SEALED).sum())
        s_cycle = int((label == CYCLE).sum())
        total_cells += int(feas.sum())
        stuck += s_stuck
        sealed += s_sealed
        cycles += s_cycle
        per_scenario.append(dict(episode=i, cells=int(feas.sum()), reached=s_goal,
                                 stuck=s_stuck, sealed=s_sealed, cycle=s_cycle,
                                 trapped=s_stuck + s_sealed + s_cycle,
                                 ring_cells=int(ring.sum()), strip_cells=int(strip.sum()),
                                 terminal_stuck=int((terminal_stuck & ~unl).sum()),
                                 terminal_ring=term_ring, terminal_strip=term_strip,
                                 terminal_core=term_core,
                                 terminal_artefact=artefact, terminal_real_min=real_min,
                                 real_min_cells=real_cells,
                                 fallback_cells=int(fb.sum()),
                                 unreachable_cells=int(un.sum()),
                                 goal_in_hull=len(g["goal_hulls"])))
        if args.verbose or real_min or s_cycle:
            print(f"  ep {i}: cells={int(feas.sum())} reached={s_goal} "
                  f"trapped={s_stuck + s_sealed + s_cycle} "
                  f"({100.0 * (s_stuck + s_sealed + s_cycle) / max(int(feas.sum()), 1):.1f}%) "
                  f"terminals={int((terminal_stuck & ~unl).sum())} "
                  f"[ring {term_ring}, strip {term_strip}, core {term_core}] "
                  f"(artefact {artefact}, real {real_min}) "
                  f"fallback_cells={int(fb.sum())}", flush=True)
    trapped = stuck + sealed + cycles
    summary = dict(fallback_mode=args.fallback_mode, spacing_nm=args.spacing,
                   scenarios=len(per_scenario), flyable_cells=total_cells,
                   reached=total_cells - trapped,
                   trapped=trapped, trapped_frac=trapped / max(total_cells, 1),
                   stuck_basin_cells=stuck, sealed=sealed, cycle=cycles,
                   ring_cells=sum(r["ring_cells"] for r in per_scenario),
                   strip_cells=sum(r["strip_cells"] for r in per_scenario),
                   terminal_stuck=sum(r["terminal_stuck"] for r in per_scenario),
                   terminal_ring=sum(r["terminal_ring"] for r in per_scenario),
                   terminal_strip=sum(r["terminal_strip"] for r in per_scenario),
                   terminal_core=sum(r["terminal_core"] for r in per_scenario),
                   terminal_artefact=sum(r["terminal_artefact"] for r in per_scenario),
                   terminal_real_min=sum(r["terminal_real_min"] for r in per_scenario),
                   scenarios_with_stuck=sum(1 for r in per_scenario if r["stuck"]),
                   scenarios_with_real_min=sum(1 for r in per_scenario
                                               if r["terminal_real_min"]),
                   scenarios_with_sealed=sum(1 for r in per_scenario if r["sealed"]),
                   scenarios_with_cycle=sum(1 for r in per_scenario if r["cycle"]))
    print(json.dumps(summary, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(dict(summary=summary, rows=per_scenario), fh)
        print(f"[grid] wrote {args.out}")
    return summary


# ------------------------------------------------------------------- continuity
def run_continuity(args):
    """§5.4, domain corrected 2026-08-25: transects that deliberately CROSS the
    inflated-hull rings and the sector boundary strip.

    Two transect families per scenario. **Radial**: through each inflated hull, along the
    outward normal at sampled boundary points, so every one of them crosses a ring edge
    in both directions -- the place the v1 potential fell off a cliff. **Chordal**:
    random long chords of the sector, which cross the boundary strip at both ends and
    whatever geometry lies between. Samples are kept where the aircraft may legally fly
    (inside the true sector, outside the mask hulls), which is the corrected domain.
    """
    worst = []
    for i, sc in _selected(args):
        sf, g = graph_for(sc, per_obstacle=not args.cluster_hulls, v3=args.v3)
        sector = sf._sector
        sector_hp = _convex_halfplanes(np.asarray(sector.exterior.coords[:-1],
                                                  dtype=np.float64))
        mask_hps = _mask_halfplanes(sf, per_obstacle=not args.cluster_hulls)
        minx, miny, maxx, maxy = sector.bounds
        rng = np.random.default_rng(1234 + i)   # transect placement only, never env.np_random

        transects = []
        for poly in g["hull_polys"]:
            ring_line = poly.exterior
            for t in np.linspace(0.0, ring_line.length, args.ring_samples, endpoint=False):
                b = np.array([ring_line.interpolate(t).x, ring_line.interpolate(t).y])
                c = np.array(poly.centroid.coords[0])
                out = b - c
                nrm = np.linalg.norm(out)
                if nrm < 1e-9:
                    continue
                out = out / nrm
                transects.append((b - args.ring_span * out, b + args.ring_span * out))
        for _ in range(args.transects):
            a = np.array([rng.uniform(minx, maxx), rng.uniform(miny, maxy)])
            b = np.array([rng.uniform(minx, maxx), rng.uniform(miny, maxy)])
            if np.linalg.norm(b - a) >= 1.0:
                transects.append((a, b))

        ep_worst, ep_worst_ring, n_ring_cross = 0.0, 0.0, 0
        for a, b in transects:
            L = np.linalg.norm(b - a)
            if L < 0.2:
                continue
            ts = np.linspace(0.0, 1.0, int(L / args.step) + 1)
            pts = a[None, :] + ts[:, None] * (b - a)[None, :]
            keep = _strictly_inside(pts, sector_hp, eps=0.0)
            for hp in mask_hps:
                keep &= ~_strictly_inside(pts, hp)
            if keep.sum() < 2:
                continue
            d, _, _, _, _ = geodesic_distance(pts, g, fallback_mode=args.fallback_mode)
            phi = -d
            in_ring = outside_feasible(pts, g)
            ok = keep[:-1] & keep[1:]
            step = np.abs(np.diff(phi))
            if ok.any():
                ep_worst = max(ep_worst, float(step[ok].max()))
            # steps that cross a ring/strip edge, isolated
            crossing = ok & (in_ring[:-1] != in_ring[1:])
            n_ring_cross += int(crossing.sum())
            if crossing.any():
                ep_worst_ring = max(ep_worst_ring, float(step[crossing].max()))
        worst.append(dict(episode=i, max_dphi=ep_worst, max_dphi_ring_edge=ep_worst_ring,
                          ring_edge_crossings=n_ring_cross))
        if args.verbose:
            print(f"  ep {i}: max |dPhi| = {ep_worst:.4f} NM "
                  f"(at a ring/strip edge: {ep_worst_ring:.4f} over "
                  f"{n_ring_cross} crossings)", flush=True)
    mx = max(r["max_dphi"] for r in worst)
    mxr = max(r["max_dphi_ring_edge"] for r in worst)
    summary = dict(fallback_mode=args.fallback_mode, scenarios=len(worst),
                   step_nm=args.step, budget_nm=args.budget,
                   max_dphi_nm=mx, max_dphi_at_ring_edge_nm=mxr,
                   ring_edge_crossings=sum(r["ring_edge_crossings"] for r in worst),
                   over_budget=[r for r in worst if r["max_dphi"] > args.budget])
    print(json.dumps(summary, indent=2))
    return summary


# ----------------------------------------------------------------------- oracle
def run_oracle(args):
    """Independent check of the visibility graph against a fine grid Dijkstra.

    The graph is a *reduced* visibility graph -- it keeps only raw hull vertices, and
    the argument that this loses nothing (taut paths bend only at convex vertices) is a
    proof, not a measurement. This measures it: an 8-connected grid Dijkstra over the
    same free space is an independent shortest-path oracle. Grid distances are upper
    bounds carrying the usual 8-neighbour metrication error (up to ~8 % long on a
    diagonal), so the graph must come in **at or below** the grid everywhere, and not far
    below. A graph distance materially *above* the grid means a missing edge.

    This one keeps the graph's own feasible set as its domain -- it validates the graph,
    not the fallback, and the fallback is not defined on a set the graph can route in.
    """
    import heapq
    stats = []
    for i, sc in _selected(args):
        sf, g = graph_for(sc, per_obstacle=not args.cluster_hulls, v3=args.v3)
        xs, ys, shape, feas, pts = _feasible_grid(sc, g, args.spacing)
        flat = pts.reshape(-1, 2)
        n_i, n_j = shape
        goal = g["nodes"][0]
        dist_goal = np.linalg.norm(flat - goal[None, :], axis=1).reshape(shape)
        src = np.unravel_index(np.argmin(np.where(feas, dist_goal, np.inf)), shape)

        gd = np.full(shape, np.inf)
        gd[src] = float(dist_goal[src])
        heap = [(gd[src], src)]
        nbr = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
               (-1, -1, 2 ** 0.5), (-1, 1, 2 ** 0.5), (1, -1, 2 ** 0.5), (1, 1, 2 ** 0.5)]
        while heap:
            d, cur = heapq.heappop(heap)
            if d > gd[cur]:
                continue
            for di, dj, w in nbr:
                ni, nj = cur[0] + di, cur[1] + dj
                if not (0 <= ni < n_i and 0 <= nj < n_j) or not feas[ni, nj]:
                    continue
                nd = d + w * args.spacing
                if nd < gd[ni, nj]:
                    gd[ni, nj] = nd
                    heapq.heappush(heap, (nd, (ni, nj)))

        idx = np.where(feas.ravel() & np.isfinite(gd.ravel()))[0]
        phi = np.full(len(flat), np.nan)
        unr = np.zeros(len(flat), dtype=bool)
        for lo in range(0, len(idx), 2048):
            sl = idx[lo:lo + 2048]
            d, f, u, _dp, _sl = geodesic_distance(flat[sl], g, fallback_mode=args.fallback_mode)
            phi[sl] = d
            unr[sl] = u
        ok = np.zeros(len(flat), dtype=bool)
        ok[idx] = True
        ok &= ~unr
        ratio = phi[ok] / np.maximum(gd.ravel()[ok], 1e-9)
        start = _start_nm(sc)
        start_cell = np.unravel_index(
            np.argmin(np.where(feas, np.linalg.norm(flat - start[None, :], axis=1)
                               .reshape(shape), np.inf)), shape)
        row = dict(episode=i, cells=int(ok.sum()),
                   ratio_mean=float(ratio.mean()), ratio_max=float(ratio.max()),
                   ratio_min=float(ratio.min()),
                   over_1p001=int((ratio > 1.001).sum()),
                   grid_start_reachable=bool(np.isfinite(gd[start_cell])),
                   graph_start_unreachable=bool(
                       geodesic_distance(start[None, :], g)[2][0]))
        stats.append(row)
        print(f"  ep {i}: cells={row['cells']} ratio mean={row['ratio_mean']:.4f} "
              f"max={row['ratio_max']:.4f} over1={row['over_1p001']} "
              f"grid_start_reachable={row['grid_start_reachable']} "
              f"graph_start_unreachable={row['graph_start_unreachable']}", flush=True)
    print(json.dumps(dict(scenarios=len(stats),
                          worst_ratio=max(r["ratio_max"] for r in stats),
                          total_over=sum(r["over_1p001"] for r in stats)), indent=2))
    return stats


# -------------------------------------------------------------------- shell
def run_shell(args):
    """Size of the potential's step across an inflated-hull boundary -- the ring edge.

    This is the measurement that diagnosed the v1 failure and the one v2 has to erase.
    Points are sampled on each inflated hull's boundary and Phi is evaluated ``eps``
    outside and ``eps`` inside along the outward normal. Under the v1 fallback the inside
    value was a visibility-free minimum that saw straight through the hull, so the step
    was large and pointed into the hull face; under the revised projection fallback the
    inside value is ``||p - proj|| + query(proj)`` with ``proj`` a hair away, so the step
    should be ~``2 * eps``.
    """
    jumps, signed = [], []
    for i, sc in _selected(args):
        sf, g = graph_for(sc, per_obstacle=not args.cluster_hulls, v3=args.v3)
        for poly in g["hull_polys"]:
            ring = poly.exterior
            ts = np.linspace(0.0, ring.length, args.samples, endpoint=False)
            pts = np.array([[ring.interpolate(t).x, ring.interpolate(t).y] for t in ts])
            centroid = np.array(poly.centroid.coords[0])
            out = pts - centroid[None, :]
            out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
            d_out, fb_out, _, _, _ = geodesic_distance(pts + args.eps * out, g,
                                                       fallback_mode=args.fallback_mode)
            d_in, fb_in, _, _, _ = geodesic_distance(pts - args.eps * out, g,
                                                     fallback_mode=args.fallback_mode)
            ok = (~fb_out) & fb_in            # a genuine outside->fallback crossing
            if ok.any():
                jumps.append(np.abs(d_out - d_in)[ok])
                signed.append((d_out - d_in)[ok])
    j = np.concatenate(jumps) if jumps else np.zeros(0)
    sg = np.concatenate(signed) if signed else np.zeros(0)
    summary = dict(fallback_mode=args.fallback_mode, scenarios=len(args.episode_list),
                   crossings=int(j.size), eps_nm=args.eps,
                   mean_nm=float(j.mean()) if j.size else 0.0,
                   p50_nm=float(np.percentile(j, 50)) if j.size else 0.0,
                   p90_nm=float(np.percentile(j, 90)) if j.size else 0.0,
                   p99_nm=float(np.percentile(j, 99)) if j.size else 0.0,
                   max_nm=float(j.max()) if j.size else 0.0,
                   frac_over_1nm=float((j > 1.0).mean()) if j.size else 0.0,
                   frac_over_5nm=float((j > 5.0).mean()) if j.size else 0.0,
                   frac_inside_shorter=float((sg > 0).mean()) if sg.size else 0.0)
    print(json.dumps(summary, indent=2))
    return summary


# ------------------------------------------------------------------- sealed
def run_sealed(args):
    """§5.4 addition (ruling of record, 2026-08-25): the sealed-pocket gradient check.

    Where the goal is unreachable through the graph, the potential falls back to the
    euclidean distance (fallback B). That value is not commensurable with the geodesic
    values outside the pocket, so the boundary between the two can slope either way. If
    it slopes **inward** -- D shorter just inside the sealed region than just outside --
    the shaping term pays the aircraft to enter a pocket it cannot leave, which is a
    residual lure of the same family as the ring sinkhole, if far smaller.

    Measured on the mask-flyable grid: every 4-neighbour pair straddling the sealed
    boundary, comparing D on the sealed side against D on the reachable side. Report-only
    by ruling -- this does not gate the launch.
    """
    pairs_in = pairs_tot = 0
    mags = []
    per_scenario = []
    for i, sc in _selected(args):
        sf, g = graph_for(sc, per_obstacle=not args.cluster_hulls, v3=args.v3)
        xs, ys, shape, fly, pts, ring, strip = _flyable_grid(
            sc, sf, g, args.spacing, per_obstacle=not args.cluster_hulls)
        flat = pts.reshape(-1, 2)
        idx = np.where(fly.ravel())[0]
        D = np.full(len(flat), np.nan)
        un = np.zeros(len(flat), dtype=bool)
        for lo in range(0, len(idx), 4096):
            sl = idx[lo:lo + 4096]
            d, _f, u, _dp = geodesic_distance(flat[sl], g, fallback_mode=args.fallback_mode)
            D[sl] = d
            un[sl] = u
        D = D.reshape(shape)
        un = un.reshape(shape)
        n_i, n_j = shape
        s_in = s_tot = 0
        for di, dj in ((1, 0), (0, 1)):
            a = (slice(0, n_i - di), slice(0, n_j - dj))
            b = (slice(di, n_i), slice(dj, n_j))
            both = fly[a] & fly[b]
            straddle = both & (un[a] != un[b])
            if not straddle.any():
                continue
            d_a, d_b = D[a][straddle], D[b][straddle]
            sealed_is_a = un[a][straddle]
            d_sealed = np.where(sealed_is_a, d_a, d_b)
            d_open = np.where(sealed_is_a, d_b, d_a)
            s_in += int((d_sealed < d_open).sum())
            s_tot += int(straddle.sum())
            mags.append(np.abs(d_sealed - d_open))
        pairs_in += s_in
        pairs_tot += s_tot
        if s_tot:
            per_scenario.append(dict(episode=i, boundary_pairs=s_tot, inward=s_in,
                                     inward_frac=s_in / s_tot,
                                     sealed_cells=int((un & fly).sum())))
            if args.verbose:
                print(f"  ep {i}: sealed boundary pairs {s_tot}, inward {s_in} "
                      f"({100.0 * s_in / s_tot:.1f}%)", flush=True)
    m = np.concatenate(mags) if mags else np.zeros(0)
    summary = dict(fallback_mode=args.fallback_mode,
                   scenarios_with_sealed_boundary=len(per_scenario),
                   boundary_pairs=pairs_tot, inward_pairs=pairs_in,
                   inward_frac=pairs_in / max(pairs_tot, 1),
                   step_mean_nm=float(m.mean()) if m.size else 0.0,
                   step_p90_nm=float(np.percentile(m, 90)) if m.size else 0.0,
                   step_max_nm=float(m.max()) if m.size else 0.0)
    print(json.dumps(summary, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(dict(summary=summary, rows=per_scenario), fh)
        print(f"[sealed] wrote {args.out}")
    return summary


def _selected(args):
    """Yield (index, scenario) for the requested episode subset."""
    wanted = set(args.episode_list)
    n = max(wanted) + 1 if wanted else args.episodes
    for i, sc in enumerate(scenario_stream(args.eval_seed, n)):
        if i in wanted:
            yield i, sc


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check",
                   choices=["sweep", "grid", "continuity", "oracle", "shell", "sealed"],
                   required=True)
    p.add_argument("--eval-seed", type=int, default=2024)
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--episode-list", type=int, nargs="*", default=[],
                   help="explicit episode indices (grid/continuity)")
    p.add_argument("--spacing", type=float, default=0.75,
                   help="grid spacing in NM (§5.3's corrected domain samples at 0.75)")
    p.add_argument("--goal-tol", type=float, default=1.5,
                   help="descent counts as arrived within this many grid steps of the goal")
    p.add_argument("--transects", type=int, default=20,
                   help="random sector chords per scenario (continuity)")
    p.add_argument("--ring-samples", type=int, default=24,
                   help="radial transects per inflated hull, spaced around its boundary")
    p.add_argument("--ring-span", type=float, default=4.0,
                   help="half-length in NM of each radial transect, so it starts inside "
                        "the ring and ends well outside it")
    p.add_argument("--step", type=float, default=0.1, help="transect sample spacing, NM")
    p.add_argument("--budget", type=float, default=0.5, help="max |dPhi| per 0.1 NM step")
    p.add_argument("--v3", action="store_true",
                   help="attach GEODESIC_V3_SEALED.md's sealed-interior table, i.e. run "
                        "the check against the `arcmask_pohull_geo3` potential")
    p.add_argument("--fallback-mode", choices=["project", "v1"], default=FALLBACK_MODE,
                   help="`project` is the revised fallback A of record; `v1` is the "
                        "superseded visibility-free minimum, kept runnable so the "
                        "descent audit can be run as a negative control against the "
                        "geometry that produced it.")
    p.add_argument("--cluster-hulls", action="store_true",
                   help="use overlap-cluster hulls instead of per-obstacle hulls")
    p.add_argument("--progress", type=int, default=0)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--samples", type=int, default=200,
                   help="boundary samples per hull (shell check)")
    p.add_argument("--eps", type=float, default=0.05,
                   help="offset either side of the boundary in NM (shell check)")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    {"sweep": run_sweep, "grid": run_grid, "continuity": run_continuity,
     "oracle": run_oracle, "shell": run_shell,
     "sealed": run_sealed}[args.check](args)


if __name__ == "__main__":
    main()
