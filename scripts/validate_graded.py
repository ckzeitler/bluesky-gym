"""
Validation for the graded-cost grid potential (`GEODESIC_V4_GRADED.md` §5).

Runs without the simulator: the dev-2024 scenario stream is reproduced from
`core.scenario.ScenarioGenerator` exactly as `scripts/validate_geodesic.py` does, so
episode *k* here is episode *k* of the evaluation. No seed 42 anywhere.

Checks (`--check`):

``descent``    §5.1 -- greedy descent on Phi from every flyable cell reaches the goal cell.
               Much cheaper than the v2 equivalent: the field *is* the grid, so no per-cell
               potential evaluation is needed, and Dijkstra's own shortest-path property
               says every reachable cell has a strictly-lower neighbour. That makes this a
               genuine regression test of the build rather than a proof re-derivation.
``openspace``  §5.2 -- where the straight line to the goal keeps >= 1.2 NM clearance
               throughout, D/euclid must sit in the octile band [1.00, 1.09].
``mode2``      §5.3 -- the 8 previously-segmented scenarios: every flyable cell finite, and
               whether the descent crosses the narrow gap or routes around it.
``continuity`` §5.4 -- |dPhi| <= 0.5 NM at 0.1 NM spacing along dense transects.
``route``      §5.5 -- route bearing vs goal bearing in open space (p99 within 5 deg), and
               route bearing out of the pocket at spot-checked pocket interiors.

GEODESIC_V5_FLOOR.md §4 adds three, all run with the floor and the tie-break on:

``floor``      §2.4 + the goal-anchor guard -- D_v5 >= D_v4 at every cell flyable in both
               builds, the changed-cell fraction, which components the floor disconnects,
               and whether the floor ever moves the cell the field is anchored on.
``follow``     §4.1 -- the idealized route-follower: 0.75 NM steps along the *env's* route
               direction (snap branch included), from the scenario's own start position.
               This is the check that would have caught both v4 defects pre-launch.
``clearance``  §4.3 -- min clearance along the mandated route over all 1000 dev scenarios,
               measured both on the grid descent (assertion) and continuously along the
               follower's own path (the flyability claim that is not tautological).

GEODESIC_V6_BEARING.md §3-§4 adds two more, both run with `--never-empty` where relevant:

``neverempty`` §4.2 -- replay the v5 walker's degenerate and open-space-reversal states
               through the v6 estimator: it must return a non-degenerate candidate at every
               one. Also runs the v6 walker so its own reversal count is measured.
``length``     §3.1 -- recompute every "time-infeasible" label on the geometric length of
               the D-optimal route instead of on D, which is a cost and not a distance.
``bearingdelta`` §4.3 -- |dbearing| along dense transects for both estimators, decomposed
               by class (open space / seam / domain edge / off-domain). This is where the
               states v6 actually rewrites -- in-domain seams -- are measured.
"""
import argparse
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np

from bluesky_gym.envs.common import functions as fn
from core.graded_grid import (build_graded_field, route_distance, route_bearing,
                              clearance_multiplier, exact_clearance, line_is_open,
                              route_path_length, CLEARANCE_NM, C_FLOOR_NM, TIE_EPS_NM)
from core.geodesic import nearest_on_boundary, mask_hull_polys, _strictly_inside
from core.safety_filter import _convex_halfplanes
from scripts.validate_geodesic import scenario_stream, filter_for

# The 26 named dev failures of `wsa_pohull`, and the 8 scenarios the v2 sweep flagged as
# goal-unreachable (mode 2). Frozen sets, quoted not re-derived.
NAMED_26 = [47, 55, 88, 118, 134, 154, 250, 318, 325, 364, 441, 471, 517, 554, 560, 576,
            618, 647, 649, 658, 814, 826, 866, 875, 898, 951]
SEGMENTED_8 = [46, 287, 298, 338, 350, 517, 670, 877]


def field_for(sc, c_floor=0.0):
    sf = filter_for(sc)
    goal = fn.latlong_to_nm(np.array(sc.center), np.array(sc.agents[0].goal))
    return sf, build_graded_field(sf, goal, c_floor=c_floor)


def _selected(args, extra=()):
    """Episodes to run: ``--episode-list`` if given, else the first ``--episodes``, and in
    both cases the check's own mandatory set (`extra`) on top. The union matters for v5
    §4.1, which asks for a named failure set *and* 100 random scenarios in one run."""
    want = set(args.episode_list) | set(extra)
    if not args.episode_list:
        want |= set(range(args.episodes))
    want = sorted(want)
    hi = max(want) + 1
    for i, sc in enumerate(scenario_stream(args.eval_seed, hi)):
        if i in want:
            yield i, sc


def _goal_cell(f):
    ox, oy = f["origin"]
    h = f["pitch"]
    ij = np.argwhere(f["flyable"])
    cell = np.stack([ox + ij[:, 0] * h, oy + ij[:, 1] * h], axis=1)
    k = int(np.argmin(np.linalg.norm(cell - f["goal"][None, :], axis=1)))
    return (int(ij[k, 0]), int(ij[k, 1]))


# ----------------------------------------------------------------------- descent
def run_descent(args):
    rows = []
    for i, sc in _selected(args, extra=NAMED_26 + SEGMENTED_8):
        sf, f = field_for(sc, args.c_floor)
        D, fly = f["D"], f["flyable"]
        n_i, n_j = f["shape"]
        goal_cell = _goal_cell(f)
        best = np.full(f["shape"], np.inf)
        bi = np.zeros(f["shape"], dtype=np.int8)
        bj = np.zeros(f["shape"], dtype=np.int8)
        padded = np.where(fly, D, np.inf)
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1),
                       (-1, -1), (-1, 1), (1, -1), (1, 1)):
            sh = np.full(f["shape"], np.inf)
            si = slice(max(0, -di), n_i - max(0, di))
            sj = slice(max(0, -dj), n_j - max(0, dj))
            ti = slice(max(0, di), n_i - max(0, -di))
            tj = slice(max(0, dj), n_j - max(0, -dj))
            sh[si, sj] = padded[ti, tj]
            take = sh < best
            best = np.where(take, sh, best)
            bi = np.where(take, np.int8(di), bi)
            bj = np.where(take, np.int8(dj), bj)
        reachable = fly & np.isfinite(D)
        descends = reachable & (best < D - 1e-9)

        UNKNOWN, GOAL, STUCK, UNREACH, CYCLE = 0, 1, 2, 3, 4
        label = np.zeros(f["shape"], dtype=np.int8)
        label[goal_cell] = GOAL
        label[fly & ~np.isfinite(D)] = UNREACH
        label[reachable & ~descends & (label == UNKNOWN)] = STUCK
        for (ci, cj) in np.argwhere(fly & (label == UNKNOWN)):
            path, cur, guard = [], (int(ci), int(cj)), 4 * (n_i + n_j)
            while label[cur] == UNKNOWN and guard > 0:
                path.append(cur)
                label[cur] = -1
                cur = (cur[0] + int(bi[cur]), cur[1] + int(bj[cur]))
                guard -= 1
            res = CYCLE if label[cur] in (-1, UNKNOWN) else label[cur]
            for cell in path:
                label[cell] = res
        row = dict(episode=i, flyable=int(fly.sum()),
                   reached=int((label == GOAL).sum()),
                   stuck=int((label == STUCK).sum()),
                   unreachable=int((label == UNREACH).sum()),
                   cycle=int((label == CYCLE).sum()),
                   build_ms=1e3 * f["build_time_s"])
        rows.append(row)
        if args.verbose or row["stuck"] or row["cycle"]:
            print(f"  ep {i}: flyable={row['flyable']} reached={row['reached']} "
                  f"stuck={row['stuck']} unreachable={row['unreachable']} "
                  f"cycle={row['cycle']}", flush=True)
    tot = lambda k: sum(r[k] for r in rows)
    summary = dict(scenarios=len(rows), flyable_cells=tot("flyable"),
                   reached=tot("reached"), stuck=tot("stuck"),
                   unreachable=tot("unreachable"), cycle=tot("cycle"),
                   scenarios_with_stuck=sum(1 for r in rows if r["stuck"]),
                   scenarios_with_cycle=sum(1 for r in rows if r["cycle"]),
                   build_ms_mean=float(np.mean([r["build_ms"] for r in rows])),
                   build_ms_p95=float(np.percentile([r["build_ms"] for r in rows], 95)),
                   build_ms_max=float(np.max([r["build_ms"] for r in rows])))
    print(json.dumps(summary, indent=2))
    _write(args, summary, rows)
    return summary


# --------------------------------------------------------------------- openspace
def _clearance_at(pts, sf, per_obstacle=True):
    """Signed-ish clearance: distance to the nearest mask-hull or sector boundary, but
    **zero wherever the point is not flyable**.

    `nearest_on_boundary` measures distance to a boundary from either side, so without the
    inside test a straight line driven through the middle of an obstacle reports a large
    clearance and is misclassified as open space. The field builder never hits this because
    it only evaluates flyable cells; the checks here evaluate arbitrary line samples, so
    they must exclude the interiors explicitly."""
    pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    sector_verts = np.asarray(sf._sector.exterior.coords[:-1], dtype=np.float64)
    _, c = nearest_on_boundary(pts, sector_verts)
    inside_sector = _strictly_inside(pts, _convex_halfplanes(sector_verts), eps=0.0)
    bad = ~inside_sector
    for poly in mask_hull_polys(sf, per_obstacle):
        verts = np.asarray(poly.convex_hull.exterior.coords[:-1], dtype=np.float64)
        _, d = nearest_on_boundary(pts, verts)
        c = np.minimum(c, d)
        bad |= _strictly_inside(pts, _convex_halfplanes(verts))
    return np.where(bad, 0.0, c)


def run_openspace(args):
    ratios, eu_keep, checked, scen = [], [], 0, 0
    for i, sc in _selected(args):
        sf, f = field_for(sc, args.c_floor)
        scen += 1
        ox, oy = f["origin"]
        h = f["pitch"]
        ij = np.argwhere(f["flyable"] & np.isfinite(f["D"]))[::args.stride]
        pts = np.stack([ox + ij[:, 0] * h, oy + ij[:, 1] * h], axis=1)
        goal = f["goal"]
        eu = np.linalg.norm(pts - goal[None, :], axis=1)
        keep = eu > 5.0
        pts, ij, eu = pts[keep], ij[keep], eu[keep]
        # "straight line clears 1.2 NM throughout": sample the segment densely.
        ok = np.ones(len(pts), dtype=bool)
        ts = np.linspace(0.0, 1.0, args.line_samples)
        for t in ts:
            q = pts + t * (goal[None, :] - pts)
            ok &= _clearance_at(q, sf) >= CLEARANCE_NM
        if not ok.any():
            continue
        d = f["D"][ij[ok, 0], ij[ok, 1]]
        ratios.append(d / eu[ok])
        eu_keep.append(eu[ok])
        checked += int(ok.sum())
    r = np.concatenate(ratios) if ratios else np.zeros(0)
    eus = np.concatenate(eu_keep) if eu_keep else np.zeros(0)
    # Stratified by distance, because the band is an octile-metric claim and the start cell
    # is quantised to the 0.75 NM grid: that quantisation is up to 0.53 NM, which is ~10 %
    # of a 5 NM baseline and ~1 % of a 40 NM one. The far-field stratum is the one that
    # tests §5.2's claim; the near field measures the pitch.
    strata = {}
    for lo in (5, 20, 40):
        m = eus > lo
        if m.sum() > 50:
            rr = r[m]
            strata[f"euclid_gt_{lo}nm"] = dict(
                n=int(rr.size), p50=float(np.percentile(rr, 50)),
                p99=float(np.percentile(rr, 99)), max=float(rr.max()),
                min=float(rr.min()),
                frac_above_1_09=float((rr > 1.09).mean()),
                frac_below_1_00=float((rr < 1.0 - 1e-9).mean()))
    summary = dict(scenarios=scen, open_space_cells=checked, strata=strata,
                   ratio_min=float(r.min()) if r.size else None,
                   ratio_p50=float(np.percentile(r, 50)) if r.size else None,
                   ratio_p99=float(np.percentile(r, 99)) if r.size else None,
                   ratio_max=float(r.max()) if r.size else None,
                   below_1_00=int((r < 1.0 - 1e-9).sum()) if r.size else 0,
                   above_1_09=int((r > 1.09).sum()) if r.size else 0)
    print(json.dumps(summary, indent=2))
    return summary


# ------------------------------------------------------------------------- mode2
def run_mode2(args):
    rows = []
    for i, sc in _selected(args, extra=SEGMENTED_8):
        if i not in SEGMENTED_8:
            continue
        sf, f = field_for(sc, args.c_floor)
        fly, D = f["flyable"], f["D"]
        start = fn.latlong_to_nm(np.array(sc.center), np.array(sc.agents[0].start))
        d_start = float(route_distance(start[None, :], f)[0])
        eu = float(np.linalg.norm(start - f["goal"]))
        # Does the route pass through a narrow place? Walk the descent path from the start
        # cell and record the minimum clearance along it.
        ox, oy = f["origin"]
        h = f["pitch"]
        cur = (int(round((start[0] - ox) / h)), int(round((start[1] - oy) / h)))
        cur = (min(max(cur[0], 0), f["shape"][0] - 1), min(max(cur[1], 0), f["shape"][1] - 1))
        goal_cell = _goal_cell(f)
        path_clear, steps = [], 0
        seen = set()
        while cur != goal_cell and steps < 10000 and cur not in seen:
            seen.add(cur)
            path_clear.append(f["clearance"][cur])
            nxt, best = None, D[cur]
            for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1),
                           (-1, -1), (-1, 1), (1, -1), (1, 1)):
                a, b = cur[0] + di, cur[1] + dj
                if 0 <= a < f["shape"][0] and 0 <= b < f["shape"][1] and fly[a, b] \
                        and D[a, b] < best - 1e-12:
                    nxt, best = (a, b), D[a, b]
            if nxt is None:
                break
            cur = nxt
            steps += 1
        min_clear = float(np.min(path_clear)) if path_clear else float("nan")
        rows.append(dict(episode=i, flyable=int(fly.sum()),
                         unreachable_cells=int((fly & ~np.isfinite(D)).sum()),
                         d_start_nm=d_start, euclid_nm=eu, ratio=d_start / max(eu, 1e-9),
                         reached_goal_cell=bool(cur == goal_cell), path_steps=steps,
                         min_clearance_on_route_nm=min_clear,
                         route_type=("through a narrow gap" if min_clear < CLEARANCE_NM
                                     else "around, in open space")))
        print(f"  ep {i}: unreachable_cells={rows[-1]['unreachable_cells']} "
              f"D(start)={d_start:.1f} (euclid {eu:.1f}, ratio {rows[-1]['ratio']:.2f}) "
              f"descent reaches goal={rows[-1]['reached_goal_cell']} "
              f"min clearance on route={min_clear:.2f} NM -> {rows[-1]['route_type']}",
              flush=True)
    summary = dict(scenarios=len(rows),
                   all_reach_goal=all(r["reached_goal_cell"] for r in rows),
                   total_unreachable_cells=sum(r["unreachable_cells"] for r in rows),
                   through_gap=sum(1 for r in rows if r["min_clearance_on_route_nm"] < CLEARANCE_NM),
                   around=sum(1 for r in rows if r["min_clearance_on_route_nm"] >= CLEARANCE_NM))
    print(json.dumps(summary, indent=2))
    _write(args, summary, rows)
    return summary


# -------------------------------------------------------------------- continuity
def run_continuity(args):
    worst, rows, pinch_steps = 0.0, [], []
    for i, sc in _selected(args):
        sf, f = field_for(sc, args.c_floor)
        sector_hp = _convex_halfplanes(np.asarray(sf._sector.exterior.coords[:-1],
                                                  dtype=np.float64))
        hull_hp = [_convex_halfplanes(np.asarray(p.convex_hull.exterior.coords[:-1],
                                                 dtype=np.float64))
                   for p in mask_hull_polys(sf, True)]
        minx, miny, maxx, maxy = sf._sector.bounds
        rng = np.random.default_rng(4321 + i)   # transect placement only; never env RNG
        ep_worst, n_steps, over = 0.0, 0, 0
        for _ in range(args.transects):
            a = np.array([rng.uniform(minx, maxx), rng.uniform(miny, maxy)])
            b = np.array([rng.uniform(minx, maxx), rng.uniform(miny, maxy)])
            L = np.linalg.norm(b - a)
            if L < 1.0:
                continue
            ts = np.linspace(0.0, 1.0, int(L / args.step) + 1)
            pts = a[None, :] + ts[:, None] * (b - a)[None, :]
            keep = _strictly_inside(pts, sector_hp, eps=0.0)
            for hp in hull_hp:
                keep &= ~_strictly_inside(pts, hp)
            if keep.sum() < 2:
                continue
            d = route_distance(pts, f)
            ok = keep[:-1] & keep[1:] & np.isfinite(d[:-1]) & np.isfinite(d[1:])
            if not ok.any():
                continue
            st = np.abs(np.diff(d))[ok]
            n_steps += int(ok.sum())
            over += int((st > args.budget).sum())
            ep_worst = max(ep_worst, float(st.max()))
            # Classify the over-budget steps. §5.4 exempts sub-pitch pinches only, so an
            # exemption has to be shown, not assumed: a step qualifies if either endpoint's
            # own grid cell is disconnected from the goal (D infinite), which is exactly
            # the case where `route_distance` falls back to the nearest flyable cell and
            # the value can legitimately leap.
            big = np.where(st > args.budget)[0]
            if big.size:
                oi = np.where(ok)[0][big]
                ox_, oy_ = f["origin"]
                hh = f["pitch"]
                for k in oi:
                    exempt, why = False, None
                    for q in (pts[k], pts[k + 1]):
                        ci = int(round((q[0] - ox_) / hh))
                        cj = int(round((q[1] - oy_) / hh))
                        if not (0 <= ci < f["shape"][0] and 0 <= cj < f["shape"][1]):
                            exempt, why = True, "off_grid"
                        elif not f["flyable"][ci, cj]:
                            # v5 splits this class: a cell can be off-domain because it is
                            # inside a hull or outside the sector (true in v4 too), or
                            # because the floor removed it -- a *new* discontinuity
                            # candidate, and the one the order asks to be counted.
                            cl = f["clearance"][ci, cj]
                            exempt = True
                            why = ("floor_band" if (np.isfinite(cl) and 0.0 < cl
                                                    < f["c_floor"]) else "hull_or_sector")
                        elif not np.isfinite(f["D"][ci, cj]):
                            exempt, why = True, "disconnected"
                    pinch_steps.append(dict(episode=i, step=float(st[big[list(oi).index(k)]]),
                                            exempt=bool(exempt), why=why))
        rows.append(dict(episode=i, max_dphi=ep_worst, steps=n_steps, over_budget=over))
        worst = max(worst, ep_worst)
        if args.verbose or ep_worst > args.budget:
            print(f"  ep {i}: max |dPhi| {ep_worst:.4f} NM over {n_steps} steps, "
                  f"{over} above {args.budget}", flush=True)
    exempt_n = sum(1 for x in pinch_steps if x["exempt"])
    unexplained = [x for x in pinch_steps if not x["exempt"]]
    by_class = {}
    for x in pinch_steps:
        k = x["why"] or "unexplained"
        d = by_class.setdefault(k, dict(n=0, max_nm=0.0))
        d["n"] += 1
        d["max_nm"] = max(d["max_nm"], x["step"])
    summary = dict(scenarios=len(rows), step_nm=args.step, budget_nm=args.budget,
                   c_floor_nm=args.c_floor, over_budget_by_class=by_class,
                   max_dphi_nm=worst,
                   total_steps=sum(r["steps"] for r in rows),
                   total_over_budget=sum(r["over_budget"] for r in rows),
                   scenarios_over=sum(1 for r in rows if r["max_dphi"] > args.budget),
                   over_budget_at_sub_pitch_pinch=exempt_n,
                   over_budget_unexplained=len(unexplained),
                   unexplained_max_nm=(max(x["step"] for x in unexplained)
                                       if unexplained else 0.0))
    print(json.dumps(summary, indent=2))
    return summary


# ------------------------------------------------------------------------- route
def run_route(args):
    """§5.5 as amended (2026-08-26): snap case + estimator case.

    * **snap states** -- the straight line to the goal is mask-clear with >= 1.2 NM
      throughout, so the multiplier is 1 along it, the straight path is provably D-optimal,
      and the route bearing *is* the goal bearing. Equality is asserted at env level
      (`scripts/test_geodesic.py`), where both keys come from the same `kwikqdrdist` call;
      here we report how often the snap governs.
    * **estimator states** -- everything else. Its accuracy is measured where the truth is
      known, i.e. on snap-eligible cells with the estimator run anyway as a control:
      p99 <= 15 deg.
    * **the switch** -- |estimator bearing - goal bearing| at *marginal* cells, whose line
      clearance only just clears 1.2 NM. That is the discontinuity a policy would see when
      the snap hands over, and it is expected to be small because at marginal clearance the
      cheapest route hugs the direct line.
    """
    from core.graded_grid import line_is_open, exact_clearance
    snap_n = tot_n = 0
    err_ctrl, err_marginal, pocket = [], [], []
    for i, sc in _selected(args, extra=NAMED_26[:5]):
        sf, f = field_for(sc, args.c_floor)
        ox, oy = f["origin"]
        h = f["pitch"]
        ij = np.argwhere(f["flyable"] & np.isfinite(f["D"]))[::args.stride]
        pts = np.stack([ox + ij[:, 0] * h, oy + ij[:, 1] * h], axis=1)
        goal = f["goal"]
        eu = np.linalg.norm(pts - goal[None, :], axis=1)
        pts, eu = pts[eu > 5.0], eu[eu > 5.0]
        if not len(pts):
            continue
        # Minimum clearance along each cell's direct line to the goal.
        mc = np.full(len(pts), np.inf)
        for t in np.linspace(0.0, 1.0, args.line_samples):
            mc = np.minimum(mc, exact_clearance(pts + t * (goal[None, :] - pts), f))
        snap = mc >= CLEARANCE_NM
        snap_n += int(snap.sum())
        tot_n += int(snap.size)

        g, ok = route_bearing(pts, f)
        rb = np.degrees(np.arctan2(g[:, 1], g[:, 0]))
        gb = np.degrees(np.arctan2(goal[1] - pts[:, 1], goal[0] - pts[:, 0]))
        err = np.abs((rb - gb + 180) % 360 - 180)
        ctrl = snap & ok
        if ctrl.any():
            err_ctrl.append(err[ctrl])
        marg = ok & (mc >= CLEARANCE_NM) & (mc < CLEARANCE_NM + 0.3)
        if marg.any():
            err_marginal.append(err[marg])
        if i in NAMED_26[:5]:
            blocked = (~snap) & ok
            if blocked.any():
                pocket.append(dict(episode=i, cells=int(blocked.sum()),
                                   median_route_vs_goal_deg=float(np.median(err[blocked])),
                                   p90_deg=float(np.percentile(err[blocked], 90)),
                                   max_deg=float(err[blocked].max())))
    e = np.concatenate(err_ctrl) if err_ctrl else np.zeros(0)
    m = np.concatenate(err_marginal) if err_marginal else np.zeros(0)
    summary = dict(
        cells=tot_n, snap_cells=snap_n,
        snap_fraction=snap_n / max(tot_n, 1),
        estimator_control=dict(
            n=int(e.size),
            p50=float(np.percentile(e, 50)) if e.size else None,
            p90=float(np.percentile(e, 90)) if e.size else None,
            p99=float(np.percentile(e, 99)) if e.size else None,
            max=float(e.max()) if e.size else None,
            bar_deg=15.0,
            passes=bool(e.size and np.percentile(e, 99) <= 15.0)),
        switch_discontinuity=dict(
            n=int(m.size), note="|estimator - goal| at marginal line clearance [1.2, 1.5) NM",
            p50=float(np.percentile(m, 50)) if m.size else None,
            p90=float(np.percentile(m, 90)) if m.size else None,
            max=float(m.max()) if m.size else None),
        pocket_spotchecks=pocket)
    print(json.dumps(summary, indent=2))
    return summary


# ------------------------------------------------------------------ v5: the floor
def run_floor(args):
    """v5 §2.4 monotonicity, the goal-anchor guard, and what the floor disconnects.

    Two fields are built per scenario -- the v4 one (`c_floor = 0`) and the v5 one -- and
    compared cell by cell. Three things are checked, in the order in which a failure of one
    would explain a failure of the next:

    1. **The anchor.** `build_graded_field` anchors D on the flyable cell nearest the goal.
       If the floor removes that cell, the anchor silently jumps and every D in the episode
       is measured to the wrong point -- which would show up as a monotonicity failure but
       is not an edge-weight bug. `goal_cell_offset_nm` is reported for both builds.
    2. **Monotonicity.** Closing cells can only lengthen routes, so D_v5 >= D_v4 at every
       cell flyable in *both* builds. Cells the floor removed are excluded (their D is
       infinite by construction, and `inf >= x` is trivially true), and the count of cells
       finite in both is reported alongside, so the guard cannot look stronger than it is.
    3. **Disconnection.** Cells that had finite D under v4 and lost it under v5, and
       whether the scenario's own start position is among them -- the segmented verdict.
    """
    rows = []
    worst_viol = 0.0
    cap_nm = 5.0 / 1.852                      # the 5 km capture radius, in NM
    for i, sc in _selected(args, extra=args.extra_episodes):
        sf, f0 = field_for(sc, 0.0)
        _, f5 = field_for(sc, args.c_floor)
        start = fn.latlong_to_nm(np.array(sc.center), np.array(sc.agents[0].start))
        both = f0["flyable"] & f5["flyable"]
        fin0 = both & np.isfinite(f0["D"])
        fin5 = both & np.isfinite(f5["D"])
        fin_both = fin0 & fin5
        d0, d5 = f0["D"][fin_both], f5["D"][fin_both]
        viol = float(np.max(d0 - d5)) if d5.size else 0.0      # >0 means D_v5 < D_v4
        delta = d5 - d0
        changed = float(np.mean(delta > 1e-9)) if d5.size else 0.0
        # "changed" counts any increase at all, and closing the 0.5 NM band along the sector
        # boundary lengthens boundary-hugging paths by fractions of a NM, so the count alone
        # would overstate the disturbance. The magnitude distribution is what says whether a
        # route was re-planned or merely nudged.
        big = delta[delta > 1e-9]
        d_p50 = float(np.percentile(big, 50)) if big.size else 0.0
        d_p99 = float(np.percentile(big, 99)) if big.size else 0.0
        d_max = float(big.max()) if big.size else 0.0
        frac_over_1nm = float(np.mean(delta > 1.0)) if d5.size else 0.0
        lost = int((fin0 & ~fin5).sum())
        s0 = float(route_distance(start[None, :], f0)[0])
        s5 = float(route_distance(start[None, :], f5)[0])
        # "start-disconnected" is a property of the start *cell*, not of the interpolated
        # value: `route_distance` falls back to the nearest flyable cell, so it stays finite.
        ox, oy = f5["origin"]
        h = f5["pitch"]
        ci = int(np.clip(round((start[0] - ox) / h), 0, f5["shape"][0] - 1))
        cj = int(np.clip(round((start[1] - oy) / h), 0, f5["shape"][1] - 1))
        start_conn = bool(f5["flyable"][ci, cj] and np.isfinite(f5["D"][ci, cj]))
        anchor_moved = float(np.linalg.norm(
            np.array([ox + (f5["src_cell"] // f5["shape"][1]) * h,
                      oy + (f5["src_cell"] % f5["shape"][1]) * h])
            - np.array([f0["origin"][0] + (f0["src_cell"] // f0["shape"][1]) * h,
                        f0["origin"][1] + (f0["src_cell"] % f0["shape"][1]) * h])))
        rows.append(dict(
            episode=i, n_flyable_v4=f0["n_flyable"], n_flyable_v5=f5["n_flyable"],
            floor_removed=f5["n_floor_removed"],
            floor_removed_frac=f5["n_floor_removed"] / max(f0["n_flyable"], 1),
            finite_in_both=int(fin_both.sum()), changed_frac=changed,
            max_decrease_nm=viol, cells_lost_finite_D=lost,
            delta_p50_nm=d_p50, delta_p99_nm=d_p99, delta_max_nm=d_max,
            frac_lengthened_over_1nm=frac_over_1nm,
            goal_offset_v4_nm=f0["goal_cell_offset_nm"],
            goal_offset_v5_nm=f5["goal_cell_offset_nm"],
            anchor_moved_nm=anchor_moved,
            goal_anchor_outside_capture=bool(f5["goal_cell_offset_nm"] > cap_nm),
            d_start_v4_nm=s0, d_start_v5_nm=s5, start_connected_v5=start_conn))
        worst_viol = max(worst_viol, viol)
        if args.verbose or viol > 1e-9 or not start_conn or anchor_moved > 1e-9:
            print(f"  ep {i}: floor removed {f5['n_floor_removed']} "
                  f"({100*rows[-1]['floor_removed_frac']:.1f}% of flyable), "
                  f"changed {100*changed:.1f}%, max D decrease {viol:.2e} NM, "
                  f"lost-finite {lost}, anchor moved {anchor_moved:.3f} NM "
                  f"(offset {f0['goal_cell_offset_nm']:.2f}->{f5['goal_cell_offset_nm']:.2f}), "
                  f"D(start) {s0:.1f}->{s5:.1f}, start connected={start_conn}", flush=True)
    summary = dict(
        scenarios=len(rows), c_floor_nm=args.c_floor,
        monotonicity_holds=bool(worst_viol <= 1e-9),
        max_D_decrease_nm=worst_viol,
        mean_changed_frac=float(np.mean([r["changed_frac"] for r in rows])),
        median_changed_frac=float(np.median([r["changed_frac"] for r in rows])),
        scenarios_with_no_change=sum(1 for r in rows if r["changed_frac"] == 0.0),
        mean_floor_removed_frac=float(np.mean([r["floor_removed_frac"] for r in rows])),
        median_delta_over_changed_cells_nm=float(np.median([r["delta_p50_nm"] for r in rows])),
        median_frac_lengthened_over_1nm=float(np.median(
            [r["frac_lengthened_over_1nm"] for r in rows])),
        max_delta_nm=max(r["delta_max_nm"] for r in rows),
        total_finite_in_both=sum(r["finite_in_both"] for r in rows),
        anchor_moved_scenarios=sum(1 for r in rows if r["anchor_moved_nm"] > 1e-9),
        max_anchor_move_nm=max(r["anchor_moved_nm"] for r in rows),
        max_goal_offset_v5_nm=max(r["goal_offset_v5_nm"] for r in rows),
        goal_anchor_outside_capture=[r["episode"] for r in rows
                                     if r["goal_anchor_outside_capture"]],
        start_disconnected=[r["episode"] for r in rows if not r["start_connected_v5"]])
    print(json.dumps(summary, indent=2))
    _write(args, summary, rows)
    return summary


# -------------------------------------------------------------- v5: followability
CAPTURE_NM = 5.0 / 1.852


def env_route_dir(p, f, heading, tiebreak=True, never_empty=False, detail=False):
    """The direction the env's `_route_features` would report at ``p``, as a unit vector.

    Mirrors `CompetitionEnvArcMaskGeo4._route_features` branch for branch, because that is
    what the check is about: the snap case governs a large majority of states and it is
    where the follower terminates, so a walker that only called `route_bearing` would not
    be testing what the policy sees. The one difference is deliberate -- the snap bearing is
    taken in the NM frame here rather than from `kwikqdrdist`, since there is no simulator
    -- and it costs at most the ~1.2 deg meridian convergence CLAUDE.md documents.

    Returns ``(unit vector, mode)`` with mode in {snap, route, degenerate}, and with
    ``detail`` also the `route_bearing` diagnostics (``None`` outside the estimator case).
    """
    goal = f["goal"]
    v = goal - p
    n = float(np.linalg.norm(v))
    out = None
    if n < 1e-9:
        out = (np.array([1.0, 0.0]), "snap", None)
    elif line_is_open(p, f):
        out = (v / n, "snap", None)
    else:
        # The detail dict is only populated when a heading is supplied, so the sizing
        # evidence is collected with the tie-break on and is simply absent in the v4
        # control -- which is correct: there is no window to size there.
        g, ok, det = route_bearing(p[None, :], f, return_detail=True,
                                   never_empty=never_empty,
                                   heading=(heading if tiebreak else None))
        out = ((g[0], "route", det) if bool(ok[0]) else (v / n, "degenerate", None))
    return out if detail else out[:2]


def follow_route(f, start, heading0, step_nm=0.75, max_steps=2000, tiebreak=True,
                 never_empty=False, orbit_revisits=6):
    """The idealized follower of v5 §4.1: step ``step_nm`` along the route direction.

    No policy, no dynamics, no traffic -- so a failure here is a property of the guidance
    field alone, which is exactly why the six residual geo4 failures were diagnosed as
    field defects rather than policy defects.

    Termination is on the goal *point* at the 5 km capture radius, not on the goal cell.
    Orbiting is detected rather than left to the step cap: a cell revisited
    ``orbit_revisits`` times is the ep-670 signature, and a step cap alone would report it
    as "ran long" and lose the diagnosis.
    """
    p = np.asarray(start, dtype=np.float64).copy()
    hdg = float(heading0)
    h = f["pitch"]
    ox, oy = f["origin"]
    seen = {}
    min_clear = np.inf
    modes = {"snap": 0, "route": 0, "degenerate": 0}
    rev = []                      # per-step bearing reversal, deg
    tied, gaps = [], []           # tie-window sizing evidence, per step
    # Per-step state, so a later pass can replay a different estimator at exactly the
    # states this walk visited -- v6 §4.2's "re-locate the v5 steps" is that replay.
    states = []
    clears = []
    path_len = 0.0
    outcome = "max_steps"
    for step in range(max_steps):
        if float(np.linalg.norm(f["goal"] - p)) <= CAPTURE_NM:
            # "Reached" only counts if the path stayed in legal airspace. The walker has no
            # geometry of its own: in the degenerate branch it flies the euclidean bearing,
            # which goes straight through hulls, so an ungated success rate would credit the
            # field for paths the field never sanctioned -- and would flatter whichever arm
            # falls back more often, which is exactly the arm under test.
            outcome = ("reached" if all(c > 0.0 for c in clears) else "reached_infeasible")
            break
        states.append(dict(p=(float(p[0]), float(p[1])), hdg=float(hdg)))
        d, mode, det = env_route_dir(p, f, hdg, tiebreak=tiebreak,
                                     never_empty=never_empty, detail=True)
        modes[mode] += 1
        states[-1]["mode"] = mode
        if det is not None:
            tied.append(int(det["n_tied"][0]))
            # How much worse the best *non-reversing* direction is than the global best.
            # A tie-break can only buy commitment when this is inside its window.
            gaps.append(float(det["d_best_forward"][0] - det["d_min"][0]))
        else:
            tied.append(0)
            gaps.append(0.0)
        new_hdg = float(np.degrees(np.arctan2(d[1], d[0])))
        if step:
            rev.append(abs((new_hdg - hdg + 180.0) % 360.0 - 180.0))
        hdg = new_hdg
        q = p + step_nm * d
        # Continuous clearance along the segment, not just at the cell centres: the path
        # cuts corners between them and can dip below the cell-centre floor.
        seg = np.linspace(0.0, 1.0, 4)[:, None] * (q - p)[None, :] + p[None, :]
        cs = exact_clearance(seg, f)
        clears.append(float(cs.min()))
        min_clear = min(min_clear, float(cs.min()))
        p = q
        path_len += step_nm
        cell = (int(round((p[0] - ox) / h)), int(round((p[1] - oy) / h)))
        seen[cell] = seen.get(cell, 0) + 1
        if seen[cell] >= orbit_revisits:
            outcome = "orbit"
            break
    return dict(outcome=outcome, steps=step, path_len_nm=path_len,
                min_clearance_nm=(None if not clears else min_clear),
                end_dist_nm=float(np.linalg.norm(f["goal"] - p)),
                snap_steps=modes["snap"], route_steps=modes["route"],
                degenerate_steps=modes["degenerate"],
                max_reversal_deg=(max(rev) if rev else 0.0),
                infeasible_steps=int(sum(1 for c in clears if c <= 0.0)),
                clears=clears, reversals=rev, n_tied=tied, fwd_gaps=gaps,
                states=states)


def _gap_summary(rows, tiebreak=True):
    """v5 §3's window is 0.75 NM wide. This is how wide it would have to be.

    Per flicker step, the gap between the cheapest direction and the cheapest one that does
    not reverse. Reported over steps, not episodes, and split by whether a forward ray
    exists at all -- the two populations are different failures and their union has no
    meaningful median."""
    if not tiebreak:
        # `route_bearing` only computes the forward-aligned cost when a heading is given,
        # so in the v4 control every gap reads infinite for want of a heading, not for want
        # of a forward ray. Reporting that would be an artifact of the control's own
        # definition; the sizing question only exists in the arm that has a window.
        return dict(note="not defined without a heading (v4 control)")
    g = np.array([x for r in rows for x in r["flicker_gaps"]], dtype=float)
    n_inf = sum(r["flicker_no_forward_ray"] for r in rows)
    eps_ep = [r["episode"] for r in rows
              if r["flicker_fwd_gap_median_nm"] is not None
              and r["flicker_fwd_gap_median_nm"] <= TIE_EPS_NM]
    return dict(
        tie_window_nm=TIE_EPS_NM,
        flicker_steps=int(g.size) + int(n_inf),
        steps_with_no_forward_ray=int(n_inf),
        finite_gap=dict(
            n=int(g.size),
            min=float(g.min()) if g.size else None,
            p25=float(np.percentile(g, 25)) if g.size else None,
            p50=float(np.percentile(g, 50)) if g.size else None,
            p75=float(np.percentile(g, 75)) if g.size else None,
            max=float(g.max()) if g.size else None,
            frac_within_tie_window=float((g <= TIE_EPS_NM).mean()) if g.size else None),
        episodes_with_median_gap_within_window=eps_ep)


def run_follow(args):
    """v5 §4.1 + §4.4: does the idealized follower reach the goal, and does it flicker?"""
    rows = []
    for i, sc in _selected(args, extra=args.extra_episodes):
        sf, f = field_for(sc, args.c_floor)
        start = fn.latlong_to_nm(np.array(sc.center), np.array(sc.agents[0].start))
        h0 = float(sc.agents[0].heading)
        ox, oy = f["origin"]
        h = f["pitch"]
        ci = int(np.clip(round((start[0] - ox) / h), 0, f["shape"][0] - 1))
        cj = int(np.clip(round((start[1] - oy) / h), 0, f["shape"][1] - 1))
        start_conn = bool(f["flyable"][ci, cj] and np.isfinite(f["D"][ci, cj]))
        d_start = float(route_distance(start[None, :], f)[0])
        r = follow_route(f, start, h0, step_nm=args.step_nm, tiebreak=not args.no_tiebreak,
                         never_empty=args.never_empty)
        # §4.4: a >90 deg reversal between consecutive steps, both in open space
        # (clearance > 2.4 NM). Flicker in a tight gap is geometry, not the defect.
        flick, flick_gaps, flick_tied, flick_inf = 0, [], [], 0
        for k, rv in enumerate(r["reversals"]):
            if rv > 90.0 and r["clears"][k] > 2.4 and r["clears"][k + 1] > 2.4:
                flick += 1
                # k indexes the reversal *between* step k and step k+1, so the decision
                # that reversed is step k+1's.
                if k + 1 < len(r["fwd_gaps"]):
                    gap = r["fwd_gaps"][k + 1]
                    # Two different events, never pooled: a finite gap means the field
                    # genuinely prefers reversing and "the window would have to be this
                    # wide" is a meaningful sentence; an infinite one means no forward ray
                    # is clear at all, which no window of any width can select.
                    if np.isfinite(gap):
                        flick_gaps.append(gap)
                    else:
                        flick_inf += 1
                    flick_tied.append(r["n_tied"][k + 1])
        rows.append(dict(episode=i, outcome=r["outcome"], steps=r["steps"],
                         path_len_nm=r["path_len_nm"], d_start_nm=d_start,
                         start_connected=start_conn,
                         min_clearance_nm=r["min_clearance_nm"],
                         end_dist_nm=r["end_dist_nm"], snap_steps=r["snap_steps"],
                         route_steps=r["route_steps"],
                         degenerate_steps=r["degenerate_steps"],
                         max_reversal_deg=r["max_reversal_deg"],
                         open_space_reversals_over_90=flick,
                         infeasible_steps=r["infeasible_steps"],
                         flicker_fwd_gap_median_nm=(float(np.median(flick_gaps))
                                                    if flick_gaps else None),
                         flicker_gaps=flick_gaps, flicker_no_forward_ray=flick_inf,
                         flicker_n_tied_median=(float(np.median(flick_tied))
                                                if flick_tied else None),
                         time_feasible=bool(d_start <= 240.0)))
        if args.verbose or r["outcome"] != "reached" or flick:
            print(f"  ep {i}: {r['outcome']} in {r['steps']} steps "
                  f"(D(start)={d_start:.1f} NM, start_connected={start_conn}, "
                  f"path {r['path_len_nm']:.0f} NM, min clear "
                  f"{r['min_clearance_nm'] if r['min_clearance_nm'] is None else round(r['min_clearance_nm'], 2)} NM, "
                  f"end {r['end_dist_nm']:.1f} NM, snap/route/degen "
                  f"{r['snap_steps']}/{r['route_steps']}/{r['degenerate_steps']}, "
                  f"max reversal {r['max_reversal_deg']:.0f} deg, "
                  f"open-space flicker {flick})", flush=True)
    reached = [r for r in rows if r["outcome"] == "reached"]
    elig = [r for r in rows if r["start_connected"] and r["time_feasible"]]
    summary = dict(
        scenarios=len(rows), c_floor_nm=args.c_floor,
        tiebreak=not args.no_tiebreak, never_empty=args.never_empty,
        step_nm=args.step_nm,
        reached=len(reached), reached_frac=len(reached) / max(len(rows), 1),
        eligible=len(elig),
        eligible_reached=sum(1 for r in elig if r["outcome"] == "reached"),
        eligible_failures=[r["episode"] for r in elig if r["outcome"] != "reached"],
        start_disconnected=[r["episode"] for r in rows if not r["start_connected"]],
        time_infeasible=[r["episode"] for r in rows if not r["time_feasible"]],
        outcomes={k: sum(1 for r in rows if r["outcome"] == k)
                  for k in ("reached", "reached_infeasible", "orbit", "max_steps")},
        open_space_flicker_episodes=[r["episode"] for r in rows
                                     if r["open_space_reversals_over_90"]],
        open_space_flicker_steps=sum(r["open_space_reversals_over_90"] for r in rows),
        reached_through_infeasible_space=[
            dict(episode=r["episode"], infeasible_steps=r["infeasible_steps"],
                 snap=r["snap_steps"], route=r["route_steps"],
                 degenerate=r["degenerate_steps"], start_connected=r["start_connected"])
            for r in rows if r["outcome"] == "reached_infeasible"],
        # v5 §3's window is 0.75 NM. If the reversals the walker makes are not ties at
        # all -- if the cheapest non-reversing direction is many NM worse -- then no
        # tie-break of any defensible width reaches them, and the flicker has a
        # different mechanism than the order's §1 diagnosis assigns it.
        flicker_forward_gap_nm=_gap_summary(rows, tiebreak=not args.no_tiebreak),
        min_clearance_p01=float(np.percentile(
            [r["min_clearance_nm"] for r in rows if r["min_clearance_nm"] is not None], 1)),
        min_clearance_min=float(np.min(
            [r["min_clearance_nm"] for r in rows if r["min_clearance_nm"] is not None])))
    print(json.dumps(summary, indent=2))
    _write(args, summary, rows)
    return summary


# ------------------------------------------------------------ v5: route clearance
def run_clearance(args):
    """v5 §4.3: min clearance along the mandated route, two ways.

    The grid version -- min `clearance` over the cells of the greedy descent from the start
    cell -- is >= C_FLOOR *by construction* once floor cells leave the domain, so it is
    asserted as a regression guard and nothing more. The claim that carries the flyability
    argument is the continuous one: `exact_clearance` sampled along the follower's own
    path, which cuts corners between cell centres and can dip below the cell-centre floor.
    Both distributions are reported.
    """
    rows = []
    for i, sc in _selected(args, extra=args.extra_episodes):
        sf, f = field_for(sc, args.c_floor)
        fly, D = f["flyable"], f["D"]
        start = fn.latlong_to_nm(np.array(sc.center), np.array(sc.agents[0].start))
        ox, oy = f["origin"]
        h = f["pitch"]
        cur = (int(np.clip(round((start[0] - ox) / h), 0, f["shape"][0] - 1)),
               int(np.clip(round((start[1] - oy) / h), 0, f["shape"][1] - 1)))
        goal_cell = _goal_cell(f)
        grid_min, steps, seen = np.inf, 0, set()
        connected = bool(fly[cur] and np.isfinite(D[cur]))
        while connected and cur != goal_cell and steps < 20000 and cur not in seen:
            seen.add(cur)
            grid_min = min(grid_min, float(f["clearance"][cur]))
            nxt, best = None, D[cur]
            for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1),
                           (-1, -1), (-1, 1), (1, -1), (1, 1)):
                a, b = cur[0] + di, cur[1] + dj
                if 0 <= a < f["shape"][0] and 0 <= b < f["shape"][1] and fly[a, b] \
                        and D[a, b] < best - 1e-12:
                    nxt, best = (a, b), D[a, b]
            if nxt is None:
                break
            cur = nxt
            steps += 1
        r = follow_route(f, start, float(sc.agents[0].heading), step_nm=args.step_nm,
                         tiebreak=not args.no_tiebreak, never_empty=args.never_empty)
        rows.append(dict(episode=i, start_connected=connected,
                         grid_min_clearance_nm=(None if not np.isfinite(grid_min)
                                                else float(grid_min)),
                         descent_reached_goal_cell=bool(cur == goal_cell),
                         path_min_clearance_nm=r["min_clearance_nm"],
                         follower_outcome=r["outcome"]))
        if args.verbose:
            print(f"  ep {i}: grid {rows[-1]['grid_min_clearance_nm']}, "
                  f"path {rows[-1]['path_min_clearance_nm']}", flush=True)
    g = np.array([r["grid_min_clearance_nm"] for r in rows
                  if r["grid_min_clearance_nm"] is not None])
    c = np.array([r["path_min_clearance_nm"] for r in rows
                  if r["path_min_clearance_nm"] is not None])
    summary = dict(
        scenarios=len(rows), c_floor_nm=args.c_floor,
        grid=dict(n=int(g.size), min=float(g.min()) if g.size else None,
                  p01=float(np.percentile(g, 1)) if g.size else None,
                  p50=float(np.percentile(g, 50)) if g.size else None,
                  below_floor=[r["episode"] for r in rows
                               if r["grid_min_clearance_nm"] is not None
                               and r["grid_min_clearance_nm"] < args.c_floor - 1e-9],
                  assertion_holds=bool(g.size and g.min() >= args.c_floor - 1e-9)),
        path=dict(n=int(c.size), min=float(c.min()) if c.size else None,
                  p01=float(np.percentile(c, 1)) if c.size else None,
                  p05=float(np.percentile(c, 5)) if c.size else None,
                  p50=float(np.percentile(c, 50)) if c.size else None,
                  below_floor_n=int((c < args.c_floor - 1e-9).sum()) if c.size else 0,
                  below_zero_n=int((c <= 0.0).sum()) if c.size else 0),
        start_disconnected=[r["episode"] for r in rows if not r["start_connected"]])
    print(json.dumps(summary, indent=2))
    _write(args, summary, rows)
    return summary


# ------------------------------------------------------ v6: bearing-field continuity
def _class_of(q, f):
    """Which continuity class the point ``q`` belongs to, for the |dbearing| decomposition.

    The classes are the ones the change actually distinguishes: open space (nothing about
    v6 can move it), a seam (in-domain, but some ray leaves the domain within the
    lookahead), the domain edge, and off-domain. Clearance is the exact geometric one, not
    the rasterised field, so a class label is not a grid artifact.
    """
    ox, oy = f["origin"]
    h = f["pitch"]
    ci = int(np.clip(round((q[0] - ox) / h), 0, f["shape"][0] - 1))
    cj = int(np.clip(round((q[1] - oy) / h), 0, f["shape"][1] - 1))
    if not (f["flyable"][ci, cj] and np.isfinite(f["D"][ci, cj])):
        return "offdomain"
    return "indomain"


def run_bearingdelta(args):
    """v6 §4.3: |dbearing| along dense transects, for both estimators, by class.

    The bit-equality test in `scripts/test_geodesic.py` covers the states where every ray
    is clear, and the branch test covers off-domain states. The states this measures are
    the ones in between and the only ones the fix actually rewrites: in-domain seams, where
    furthest-clear-point scoring replaces the binary admission gate. Reported as a
    distribution per class, v5 beside v6, on the same transects.
    """
    rows, per_class = [], {}
    for i, sc in _selected(args, extra=args.extra_episodes):
        sf, f = field_for(sc, args.c_floor)
        minx, miny, maxx, maxy = sf._sector.bounds
        rng = np.random.default_rng(4321 + i)   # transect placement only; never env RNG
        for _ in range(args.transects):
            a = np.array([rng.uniform(minx, maxx), rng.uniform(miny, maxy)])
            b = np.array([rng.uniform(minx, maxx), rng.uniform(miny, maxy)])
            L = float(np.linalg.norm(b - a))
            if L < 1.0:
                continue
            ts = np.linspace(0.0, 1.0, int(L / args.step) + 1)
            pts = a[None, :] + ts[:, None] * (b - a)[None, :]
            if len(pts) < 2:
                continue
            # A fixed heading along the transect, the same for both arms: the tie-break is
            # heading-dependent, so comparing arms under different headings would confound
            # the estimator change with the tie-break.
            hdg = float(np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0])))
            g5, ok5 = route_bearing(pts, f, heading=hdg, never_empty=False)
            g6, ok6 = route_bearing(pts, f, heading=hdg, never_empty=True)
            th5 = np.degrees(np.arctan2(g5[:, 1], g5[:, 0]))
            th6 = np.degrees(np.arctan2(g6[:, 1], g6[:, 0]))
            d5 = np.abs((np.diff(th5) + 180.0) % 360.0 - 180.0)
            d6 = np.abs((np.diff(th6) + 180.0) % 360.0 - 180.0)
            # The *effective* field -- what the observation actually carries. Where the
            # estimator returns nothing the env substitutes the goal bearing, so comparing
            # only the steps where both arms produced an estimate would silently exclude
            # every state the change exists for. `route_cos/route_sin` are computed from
            # this quantity, not from `th5`/`th6`.
            gv = f["goal"][None, :] - pts
            th_goal = np.degrees(np.arctan2(gv[:, 1], gv[:, 0]))
            e5 = np.where(ok5, th5, th_goal)
            e6 = np.where(ok6, th6, th_goal)
            de5 = np.abs((np.diff(e5) + 180.0) % 360.0 - 180.0)
            de6 = np.abs((np.diff(e6) + 180.0) % 360.0 - 180.0)
            cls = [_class_of(q, f) for q in pts]
            cl = np.array(exact_clearance(pts, f))
            for k in range(len(pts) - 1):
                c0, c1 = cls[k], cls[k + 1]
                if c0 == "offdomain" and c1 == "offdomain":
                    lab = "offdomain"
                elif c0 != c1:
                    lab = "domain_edge"
                elif min(cl[k], cl[k + 1]) > 2.4:
                    lab = "open_space"
                else:
                    lab = "seam"
                rec = per_class.setdefault(lab, dict(n=0, v5=[], v6=[], e5=[], e6=[],
                                                     v5_ok=0, v6_ok=0))
                rec["n"] += 1
                rec["v5_ok"] += int(bool(ok5[k] and ok5[k + 1]))
                rec["v6_ok"] += int(bool(ok6[k] and ok6[k + 1]))
                rec["e5"].append(float(de5[k]))
                rec["e6"].append(float(de6[k]))
                # A step is only a *bearing* step where both ends produced a bearing; where
                # v5 produced none the env substituted the goal bearing, which is a
                # different quantity and is reported through `v5_ok` instead.
                if ok5[k] and ok5[k + 1]:
                    rec["v5"].append(float(d5[k]))
                if ok6[k] and ok6[k + 1]:
                    rec["v6"].append(float(d6[k]))
        rows.append(dict(episode=i))
        if args.verbose:
            print(f"  ep {i} done", flush=True)

    def stat(v):
        if not v:
            return None
        v = np.asarray(v)
        return dict(n=int(v.size), p50=float(np.percentile(v, 50)),
                    p90=float(np.percentile(v, 90)), p99=float(np.percentile(v, 99)),
                    max=float(v.max()),
                    frac_over_45=float((v > 45.0).mean()),
                    frac_over_90=float((v > 90.0).mean()))
    summary = dict(scenarios=len(rows), step_nm=args.step, c_floor_nm=args.c_floor,
                   transects=args.transects,
                   by_class={k: dict(steps=v["n"],
                                     v5_both_ok=v["v5_ok"], v6_both_ok=v["v6_ok"],
                                     v5=stat(v["v5"]), v6=stat(v["v6"]),
                                     v5_effective=stat(v["e5"]),
                                     v6_effective=stat(v["e6"]))
                             for k, v in sorted(per_class.items())})
    print(json.dumps(summary, indent=2))
    _write(args, summary, rows)
    return summary


# ------------------------------------------------- v6: cost-vs-length label correction
TIME_BUDGET_NM = 243.0        # 3000 s at 150 m/s, the budget every label was compared to


def run_length(args):
    """v6 §3.1: recompute every "time-infeasible" label on route *length*, not route cost.

    ``D`` is octile length times the clearance multiplier, so a route that hugs narrow
    space carries up to 1.34x its own length in ``D`` under the v5 floor. Every label of
    the form "D(start) > 243 NM, therefore the episode cannot be flown in the time budget"
    is a cost compared against a distance. This walks the Dijkstra predecessor tree and
    sums cell-centre distances to get the length of the *same* route, and reports both
    verdicts side by side. Because every multiplier is >= 1, length <= D always, so a label
    can only move from infeasible to feasible.
    """
    rows = []
    for i, sc in _selected(args, extra=args.extra_episodes):
        sf = filter_for(sc)
        goal = fn.latlong_to_nm(np.array(sc.center), np.array(sc.agents[0].goal))
        f = build_graded_field(sf, goal, c_floor=args.c_floor, with_predecessors=True)
        start = fn.latlong_to_nm(np.array(sc.center), np.array(sc.agents[0].start))
        ox, oy = f["origin"]
        h = f["pitch"]
        ci = int(np.clip(round((start[0] - ox) / h), 0, f["shape"][0] - 1))
        cj = int(np.clip(round((start[1] - oy) / h), 0, f["shape"][1] - 1))
        connected = bool(f["flyable"][ci, cj] and np.isfinite(f["D"][ci, cj]))
        d_cost = float(route_distance(start[None, :], f)[0])
        d_cell = float(f["D"][ci, cj]) if connected else float(np.inf)
        length = route_path_length(f, (ci, cj)) if connected else float(np.inf)
        euclid = float(np.linalg.norm(f["goal"] - start))
        rows.append(dict(episode=i, start_connected=connected,
                         D_query_nm=d_cost, D_cell_nm=d_cell,
                         path_length_nm=length, euclid_nm=euclid,
                         cost_over_length=(d_cell / length if length > 0
                                           and np.isfinite(length) else None),
                         infeasible_by_cost=bool(d_cell > TIME_BUDGET_NM),
                         infeasible_by_length=bool(length > TIME_BUDGET_NM)))
        if args.verbose or rows[-1]["infeasible_by_cost"]:
            print(f"  ep {i}: D_cell={d_cell:.1f} NM, length={length:.1f} NM, "
                  f"euclid={euclid:.1f} NM, connected={connected}, "
                  f"cost-label={rows[-1]['infeasible_by_cost']}, "
                  f"length-label={rows[-1]['infeasible_by_length']}", flush=True)
    conn = [r for r in rows if r["start_connected"]]
    ratios = [r["cost_over_length"] for r in conn if r["cost_over_length"]]
    summary = dict(
        scenarios=len(rows), connected=len(conn), c_floor_nm=args.c_floor,
        time_budget_nm=TIME_BUDGET_NM,
        infeasible_by_cost=[r["episode"] for r in rows if r["infeasible_by_cost"]],
        infeasible_by_length=[r["episode"] for r in rows if r["infeasible_by_length"]],
        relabelled_feasible=[r["episode"] for r in rows
                             if r["infeasible_by_cost"] and not r["infeasible_by_length"]],
        cost_over_length=dict(
            n=len(ratios),
            p50=float(np.percentile(ratios, 50)) if ratios else None,
            p95=float(np.percentile(ratios, 95)) if ratios else None,
            max=float(np.max(ratios)) if ratios else None),
        length_over_euclid=dict(
            p50=float(np.percentile([r["path_length_nm"] / r["euclid_nm"] for r in conn
                                     if r["euclid_nm"] > 1e-9], 50)) if conn else None))
    print(json.dumps(summary, indent=2))
    _write(args, summary, rows)
    return summary


# --------------------------------------------------- v6: the never-empty assertion
def _flicker_indices(r):
    """Indices of the walk's open-space >90 deg reversal *decisions*.

    ``r["reversals"][k]`` is the turn between step ``k`` and step ``k+1``, so the decision
    that reversed is ``k+1``; both ends must be in open space (clearance > 2.4 NM) or the
    turn is geometry rather than estimator churn. Same rule ``run_follow`` applies, factored
    out so the v6 replay lands on exactly the steps the v5 report counted.
    """
    out = []
    for k, rv in enumerate(r["reversals"]):
        if rv > 90.0 and r["clears"][k] > 2.4 and r["clears"][k + 1] > 2.4:
            if k + 1 < len(r["states"]):
                out.append(k + 1)
    return out


def run_neverempty(args):
    """v6 §4.2: the new estimator returns a candidate at every state the old one did not.

    Runs the **v5** walker (all-probes-clear gate, tie-break on), which is what produced
    `eval_wsa/v5/follow_v5.json`, and records every state it visits. Three populations are
    then replayed through the v6 estimator:

    * ``degenerate`` -- steps where v5's candidate set was genuinely empty, so the env would
      have fallen back to the goal bearing;
    * ``reversal`` -- open-space >90 deg reversal decisions (the 382 of the v5 write-up);
    * ``no_forward_ray`` -- the subset of those with no forward-clear ray at all (the 121).

    v6 must return a non-degenerate candidate at every state in all three, and a finite
    forward-aligned cost at every reversal step. The v6 walker is then run on the same
    episodes so its own reversal count can be reported rather than inferred.
    """
    rows = []
    tot = dict(steps=0, degenerate=0, reversal=0, no_forward=0,
               v6_ok=0, v6_forward_finite=0, v6_reversals=0, v6_degenerate=0,
               v6_steps=0)
    branches, lasts, fracs, offdists = [], [], [], []
    for i, sc in _selected(args, extra=args.extra_episodes):
        sf, f = field_for(sc, args.c_floor)
        start = fn.latlong_to_nm(np.array(sc.center), np.array(sc.agents[0].start))
        h0 = float(sc.agents[0].heading)
        r5 = follow_route(f, start, h0, step_nm=args.step_nm, tiebreak=True,
                          never_empty=False)
        flick = set(_flicker_indices(r5))
        no_fwd = {k for k in flick
                  if k < len(r5["fwd_gaps"]) and not np.isfinite(r5["fwd_gaps"][k])}
        degen = {k for k, st in enumerate(r5["states"]) if st["mode"] == "degenerate"}
        want = sorted(flick | degen)
        n_ok = n_fwd_finite = 0
        for k in want:
            st = r5["states"][k]
            pk = np.array(st["p"], dtype=np.float64)
            _, ok6, det6 = route_bearing(pk[None, :], f, heading=st["hdg"],
                                         never_empty=True, return_detail=True)
            n_ok += int(bool(ok6[0]))
            n_fwd_finite += int(np.isfinite(det6["d_best_forward"][0]))
            branches.append(int(det6["branch"][0]))
            if int(det6["branch"][0]):
                offdists.append(float(det6["offdomain_nm"][0]))
            lasts.append(int(det6["last_probe_index"][0]))
            fracs.append(float(det6["frac_blocked_immediately"][0]))
        # The v6 walker on the same scenario: its own reversal and degenerate counts are
        # the "approximately zero" the order asks to be counted rather than assumed.
        r6 = follow_route(f, start, h0, step_nm=args.step_nm, tiebreak=True,
                          never_empty=True)
        f6 = _flicker_indices(r6)
        row = dict(episode=i, v5_outcome=r5["outcome"], v5_steps=r5["steps"],
                   v5_degenerate_steps=len(degen), v5_reversal_steps=len(flick),
                   v5_no_forward_ray_steps=len(no_fwd),
                   replayed=len(want), v6_ok=n_ok, v6_forward_finite=n_fwd_finite,
                   v6_outcome=r6["outcome"], v6_steps=r6["steps"],
                   v6_degenerate_steps=r6["degenerate_steps"],
                   v6_reversal_steps=len(f6),
                   v6_snap_steps=r6["snap_steps"], v6_route_steps=r6["route_steps"],
                   v6_min_clearance_nm=r6["min_clearance_nm"],
                   v6_infeasible_steps=r6["infeasible_steps"])
        rows.append(row)
        tot["steps"] += r5["steps"]
        tot["degenerate"] += len(degen)
        tot["reversal"] += len(flick)
        tot["no_forward"] += len(no_fwd)
        tot["v6_ok"] += n_ok
        tot["v6_forward_finite"] += n_fwd_finite
        tot["v6_reversals"] += len(f6)
        tot["v6_degenerate"] += r6["degenerate_steps"]
        tot["v6_steps"] += r6["steps"]
        if args.verbose or degen or flick or f6 or r6["degenerate_steps"]:
            print(f"  ep {i}: v5 {r5['outcome']} ({r5['steps']} steps, "
                  f"{len(degen)} degenerate, {len(flick)} reversals, "
                  f"{len(no_fwd)} no-forward-ray) -> v6 {r6['outcome']} "
                  f"({r6['steps']} steps, {r6['degenerate_steps']} degenerate, "
                  f"{len(f6)} reversals); replayed {len(want)}, ok {n_ok}", flush=True)
    replayed = sum(r["replayed"] for r in rows)
    summary = dict(
        scenarios=len(rows), c_floor_nm=args.c_floor, step_nm=args.step_nm,
        v5=dict(steps=tot["steps"], degenerate_steps=tot["degenerate"],
                reversal_steps=tot["reversal"],
                no_forward_ray_steps=tot["no_forward"]),
        replay=dict(states=replayed, v6_non_degenerate=tot["v6_ok"],
                    v6_forward_cost_finite=tot["v6_forward_finite"],
                    assertion_holds=bool(tot["v6_ok"] == replayed),
                    branch_counts={b: int(sum(1 for x in branches if x == b))
                                   for b in (0, 1, 2)},
                    last_probe_index=dict(
                        n=len(lasts),
                        zero_frac=(float(np.mean([x == 0 for x in lasts]))
                                   if lasts else None),
                        p50=(float(np.percentile(lasts, 50)) if lasts else None),
                        p90=(float(np.percentile(lasts, 90)) if lasts else None)),
                    frac_blocked_immediately=dict(
                        p50=(float(np.percentile(fracs, 50)) if fracs else None),
                        p90=(float(np.percentile(fracs, 90)) if fracs else None),
                        max=(float(np.max(fracs)) if fracs else None)),
                    # The evidence for the branch-1 Deviation: how far off-domain the
                    # states actually are, and how many would have taken the "evaluate
                    # from the projection" branch at a half-diagonal threshold instead of
                    # the pinned half-pitch one.
                    offdomain_distance_nm=dict(
                        n=len(offdists),
                        min=(float(np.min(offdists)) if offdists else None),
                        p50=(float(np.percentile(offdists, 50)) if offdists else None),
                        p90=(float(np.percentile(offdists, 90)) if offdists else None),
                        max=(float(np.max(offdists)) if offdists else None),
                        frac_within_half_pitch_0p375=(
                            float(np.mean([d <= 0.375 for d in offdists]))
                            if offdists else None),
                        frac_within_half_diagonal_0p53=(
                            float(np.mean([d <= 0.5303300858899107 for d in offdists]))
                            if offdists else None))),
        v6_walker=dict(steps=tot["v6_steps"], degenerate_steps=tot["v6_degenerate"],
                       open_space_reversals_over_90=tot["v6_reversals"],
                       reversal_episodes=[r["episode"] for r in rows
                                          if r["v6_reversal_steps"]],
                       outcomes={k: sum(1 for r in rows if r["v6_outcome"] == k)
                                 for k in ("reached", "reached_infeasible", "orbit",
                                           "max_steps")}))
    print(json.dumps(summary, indent=2))
    _write(args, summary, rows)
    return summary


def _write(args, summary, rows):
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(dict(summary=summary, rows=rows), fh)
        print(f"[validate_graded] wrote {args.out}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", required=True,
                   choices=["descent", "openspace", "mode2", "continuity", "route",
                            "floor", "follow", "clearance", "neverempty",
                            "length", "bearingdelta"])
    p.add_argument("--eval-seed", type=int, default=2024)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--episode-list", type=int, nargs="*", default=[])
    p.add_argument("--stride", type=int, default=11, help="cell subsampling stride")
    p.add_argument("--line-samples", type=int, default=200,
                   help="samples along the straight line when testing whether it is open")
    p.add_argument("--transects", type=int, default=20)
    p.add_argument("--step", type=float, default=0.1)
    p.add_argument("--budget", type=float, default=0.5)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--out", default=None)
    p.add_argument("--c-floor", type=float, default=C_FLOOR_NM,
                   help="v5 flyability floor in NM; 0 reproduces the v4 field exactly")
    p.add_argument("--step-nm", type=float, default=0.75,
                   help="follower step length (v5 §4.1 pins 0.75 NM)")
    p.add_argument("--no-tiebreak", action="store_true",
                   help="follow the raw argmin bearing (the v4 estimator) instead of the "
                        "v5 heading tie-break -- the negative control for §4.1")
    p.add_argument("--never-empty", action="store_true",
                   help="v6 §2: furthest-clear-point scoring and off-domain projection in "
                        "`route_bearing` instead of v5's all-probes-clear admission gate")
    p.add_argument("--extra-episodes", type=int, nargs="*", default=[],
                   help="episodes always included on top of --episodes/--episode-list")
    args = p.parse_args()
    {"descent": run_descent, "openspace": run_openspace, "mode2": run_mode2,
     "continuity": run_continuity, "route": run_route, "floor": run_floor,
     "follow": run_follow, "clearance": run_clearance,
     "neverempty": run_neverempty, "length": run_length,
     "bearingdelta": run_bearingdelta}[args.check](args)


if __name__ == "__main__":
    main()
