"""
Geodesic progress potential (``docs/competition/GEODESIC_SHAPING.md`` §3).

The shaping potential of record is ``Phi(p) = -(euclidean distance to goal)``, which
has a local minimum in every concave pocket of the feasible set. The measured
consequence is the last standing failure class of ``wsa_pohull``: 26/26 dev-2024
failures are full-3000 s timeouts in which the aircraft orbits a pocket formed by the
sector boundary and a hull. This module replaces the euclidean distance with the
**geodesic distance through configuration-space geometry**, so the potential agrees
with the mask about which space is real.

Construction (built once per ``reset()``, no RNG anywhere):

1. Take the SAME hull set the deployed mask uses -- per-obstacle convex hulls of the
   ``margin_nm``-buffered obstacle polygons under ``per_obstacle=True``, overlap-cluster
   hulls otherwise -- and **inflate** each by ``inflate_nm`` (1.2 NM), simplifying the
   buffer's dense arc vertices to ``simplify_nm`` (0.1 NM). Total clearance is then
   ~2.4 NM beyond the raw polygon, ``CORRIDOR_ANALYSIS.md``'s measured minimum usable
   corridor width, so sub-2.4 NM corridors close by construction (intended).
2. **Erode** the sector by the same 1.2 NM. The sector is convex by construction
   (``core/scenario.py::_generate_sector`` samples points on a circle and sorts them
   angularly), so the erosion is convex too.
3. **Nodes** are the inflated hulls' vertices, pruned when strictly inside another
   inflated hull or outside the eroded sector, plus the goal at cost 0.
4. **Edges** join two nodes when the segment misses every inflated hull's interior,
   tested per hull with the same Cyrus-Beck slab clip the arc-mask uses. There is no
   sector edge test: the eroded sector is convex and every node is inside it, so an
   edge between two nodes cannot leave it.
5. **Dijkstra from the goal** gives ``cost(v)`` per node, and the per-step potential is
   ``Phi(p) = -min over nodes v visible from p of (||p-v|| + cost(v))``.

Because the obstacle set is convex-per-member, taut paths bend only at hull vertices,
so this reduced visibility graph is exact for the inflated configuration space.

**Interiors, not closures.** Every containment and blocking test is against the hull
shrunk by ``INTERIOR_EPS_NM``. Nodes lie exactly *on* their own hull's boundary, so a
closed-set test would report every edge leaving a node as blocked by the node's own
hull, and taut paths that run along a hull edge would vanish. The epsilon is 1e-6 NM
(~2 mm) against coordinates of order 100 NM -- eight orders above double-precision
round-off on the plane equations, far below any geometric feature.

All coordinates are in the flat NM frame used by ``SafetyFilter`` and the arc-mask
(``fn.latlong_to_nm`` about ``scenario.center``), never lat/lon.
"""
import time

import numpy as np
from shapely.geometry import Polygon

from core.safety_filter import _convex_halfplanes, _points_in_polygon

# GEODESIC_SHAPING.md §3, pinned.
INFLATE_NM = 1.2
SIMPLIFY_NM = 0.1
# Interior epsilon -- see the module docstring.
INTERIOR_EPS_NM = 1e-6
# GEODESIC_SHAPING.md §3's revised fallback A (correction of record, 2026-08-25).
# "project": project an infeasible point to the nearest feasible point and requery
# there. "v1": the original visibility-free minimum over all nodes, retained ONLY as
# the negative control for the descent audit -- it is the defect, not an option.
FALLBACK_MODE = "project"
PROJECTION_MAX_ROUNDS = 5


def mask_hull_polys(safety_filter, per_obstacle=True):
    """The hull set the deployed mask uses, as shapely polygons.

    Mirrors ``core.safety_filter.build_mask_geometry``'s source selection exactly, so
    the geodesic geometry is grown from the same hulls the arc-mask tests against
    rather than a parallel construction that could drift from it.
    """
    if per_obstacle:
        return [poly.convex_hull for poly in safety_filter._polys]
    return [cluster["hull"] for cluster in safety_filter._clusters]


def inflate_hulls(polys, inflate_nm=INFLATE_NM, simplify_nm=SIMPLIFY_NM):
    """Outward offset + vertex-count reduction, convexity enforced.

    ``buffer`` rounds convex corners into 8-segment arcs per quadrant; ``simplify``
    (Douglas-Peucker) keeps a subset of those vertices, so the result is contained in
    the true offset -- a chord cuts inside its arc by at most ``simplify_nm``. The
    inflation is therefore >= ``inflate_nm - simplify_nm`` everywhere and never more
    than ``inflate_nm``: erring inward, which is the conservative direction for a
    potential (it never closes a corridor the mask would let through).

    ``convex_hull`` at the end is a no-op on the exact offset of a convex polygon and
    cheap insurance that the half-plane representation below stays valid.
    """
    out = []
    for poly in polys:
        infl = poly.buffer(inflate_nm)
        if simplify_nm > 0:
            infl = infl.simplify(simplify_nm)
        out.append(infl.convex_hull)
    return out


def halfplanes(polys):
    """``(normals, offsets)`` per convex polygon -- the slab-clip representation."""
    return [_convex_halfplanes(np.asarray(p.exterior.coords[:-1], dtype=np.float64))
            for p in polys]


def _strictly_inside(points, hull, eps=INTERIOR_EPS_NM):
    """Boolean per point: strictly inside this convex hull's interior."""
    normals, offsets = hull
    pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
    return np.all(pts @ normals.T <= (offsets - eps)[None, :], axis=1)


def segments_blocked(origins, targets, hulls, skip=None, eps=INTERIOR_EPS_NM):
    """Does segment ``origin -> target`` touch any hull's interior?

    Cyrus-Beck clip against each convex hull, vectorised over segments with a
    per-segment origin (``core.safety_filter._clip_ray_convex`` shares one origin
    across its ray fan, which the all-pairs edge test cannot use). The parameter runs
    over ``[0, 1]`` rather than a distance because the direction vectors are the
    unnormalised ``target - origin``.

    ``skip`` is an optional boolean array of shape ``(n_hulls, n_segments)`` marking
    (hull, segment) pairs to exempt from the test -- see ``build_graph``'s handling of
    a goal that lands inside inflated geometry.
    """
    origins = np.atleast_2d(np.asarray(origins, dtype=np.float64))
    targets = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    if origins.shape[0] == 1 and targets.shape[0] > 1:
        origins = np.broadcast_to(origins, targets.shape)
    dirs = targets - origins
    blocked = np.zeros(len(dirs), dtype=bool)
    for k, (normals, offsets) in enumerate(hulls):
        denom = dirs @ normals.T                                   # (P, M)
        num = (offsets - eps)[None, :] - origins @ normals.T       # (P, M)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = num / denom
        t_exit = np.where(denom > 0.0, t, np.inf).min(axis=1)
        t_enter = np.where(denom < 0.0, t, -np.inf).max(axis=1)
        parallel_outside = ((denom == 0.0) & (num < 0.0)).any(axis=1)
        hit = (~parallel_outside) & (t_enter <= t_exit) & (t_exit >= 0.0) & (t_enter <= 1.0)
        if skip is not None:
            hit &= ~skip[k]
        blocked |= hit
    return blocked


def _dijkstra(weights):
    """Dense Dijkstra from node 0. ``weights`` is a symmetric (n, n) matrix with
    ``inf`` for absent edges. Returns the cost vector (``inf`` where unreachable)."""
    n = len(weights)
    cost = np.full(n, np.inf)
    cost[0] = 0.0
    done = np.zeros(n, dtype=bool)
    for _ in range(n):
        masked = np.where(done, np.inf, cost)
        u = int(np.argmin(masked))
        if not np.isfinite(masked[u]):
            break
        done[u] = True
        cand = cost[u] + weights[u]
        better = cand < cost
        cost[better] = cand[better]
    return cost


def mask_halfplanes(safety_filter, per_obstacle=True):
    """Half-plane form of the **mask** hulls -- the hazard set the deployed policy is
    constrained by, un-inflated. Their complement inside the true sector is the
    mask-flyable region, which is the domain the sealed-region detection runs over."""
    return [_convex_halfplanes(np.asarray(poly.convex_hull.exterior.coords[:-1],
                                          dtype=np.float64))
            for poly in mask_hull_polys(safety_filter, per_obstacle)]


def build_graph(safety_filter, goal_nm, per_obstacle=True, inflate_nm=INFLATE_NM,
                simplify_nm=SIMPLIFY_NM, chunk=64):
    """Build the per-episode geodesic graph. Pure geometry -- draws no random numbers.

    ``goal_nm`` is the goal in the same flat NM frame as ``safety_filter._center``.
    """
    t0 = time.perf_counter()
    goal = np.asarray(goal_nm, dtype=np.float64).reshape(2)

    hull_polys = inflate_hulls(mask_hull_polys(safety_filter, per_obstacle),
                               inflate_nm, simplify_nm)
    hulls = halfplanes(hull_polys)

    # Eroded sector. Convex by construction; a degenerate erosion (an unusually thin
    # sector) falls back to the raw sector rather than emptying the node set.
    sector = safety_filter._sector
    eroded = sector.buffer(-inflate_nm)
    sector_degenerate = False
    if eroded.is_empty or not isinstance(eroded, Polygon) or eroded.area <= 0.0:
        sector_degenerate = True
        eroded = sector
    eroded = eroded.convex_hull
    sector_hp = _convex_halfplanes(np.asarray(eroded.exterior.coords[:-1], dtype=np.float64))

    # Nodes: raw vertices of the inflated hulls, pruned against the other hulls and
    # the eroded sector. The goal is node 0.
    verts, owner = [], []
    for i, poly in enumerate(hull_polys):
        v = np.asarray(poly.exterior.coords[:-1], dtype=np.float64)
        verts.append(v)
        owner.append(np.full(len(v), i, dtype=int))
    if verts:
        verts = np.concatenate(verts, axis=0)
        owner = np.concatenate(owner, axis=0)
    else:
        verts = np.zeros((0, 2), dtype=np.float64)
        owner = np.zeros(0, dtype=int)

    n_raw = len(verts)
    if n_raw:
        keep = _strictly_inside(verts, sector_hp, eps=0.0)
        for k, hull in enumerate(hulls):
            inside_k = _strictly_inside(verts, hull)
            keep &= ~(inside_k & (owner != k))
        verts, owner = verts[keep], owner[keep]

    nodes = np.vstack([goal[None, :], verts])
    n = len(nodes)

    # A goal inside inflated geometry would have every incident edge blocked, leaving
    # the whole graph unreachable and the potential silently euclidean in exactly the
    # tight-geometry scenarios this change exists for. The hulls containing the goal
    # are therefore exempted from tests on **goal-incident segments only** -- the
    # graph is unchanged everywhere else. Measured frequency is reported by
    # scripts/validate_geodesic.py; see GEODESIC_RESULTS.md's Deviations.
    goal_hulls = [k for k, hull in enumerate(hulls) if _strictly_inside(goal, hull)[0]]

    # Edges. Chunked over source nodes: the all-pairs test is O(n^2 * planes) and the
    # chunk bounds peak memory rather than changing the result.
    weights = np.full((n, n), np.inf)
    for lo in range(0, n, chunk):
        hi = min(lo + chunk, n)
        idx = np.arange(lo, hi)
        src = np.repeat(nodes[lo:hi], n, axis=0)
        dst = np.tile(nodes, (hi - lo, 1))
        skip = None
        if goal_hulls:
            incident = np.zeros((hi - lo, n), dtype=bool)
            incident[:, 0] = True                       # target is the goal
            if lo == 0:
                incident[0, :] = True                   # source is the goal
            incident = incident.reshape(-1)
            skip = np.zeros((len(hulls), len(src)), dtype=bool)
            for k in goal_hulls:
                skip[k] = incident
        blk = segments_blocked(src, dst, hulls, skip=skip).reshape(hi - lo, n)
        d = np.linalg.norm(nodes[None, :, :] - nodes[lo:hi, None, :], axis=2)
        w = np.where(blk, np.inf, d)
        w[np.arange(hi - lo), idx] = np.inf              # no self-loops
        weights[lo:hi] = w
    # Symmetrise: the clip is symmetric in exact arithmetic, and taking the minimum
    # makes it symmetric in floating point too.
    weights = np.minimum(weights, weights.T)

    cost = _dijkstra(weights)

    return {
        "nodes": nodes,
        "cost": cost,
        "hulls": hulls,
        "hull_polys": hull_polys,
        # Vertex arrays for the projection in `geodesic_distance`'s fallback A. Kept
        # alongside the half-plane form because the two answer different questions:
        # half-planes decide containment and blocking, vertices give the nearest
        # boundary point.
        "hull_verts": [np.asarray(pp.exterior.coords[:-1], dtype=np.float64)
                       for pp in hull_polys],
        "sector_verts": np.asarray(eroded.exterior.coords[:-1], dtype=np.float64),
        "sector_hp": sector_hp,
        # The TRUE sector and the MASK hulls: the mask-flyable region is where the
        # aircraft may legally be, and sealed-region detection is defined over it (the
        # graph's own feasible set excludes the rings, which is the v1 domain error).
        "sector_true_hp": _convex_halfplanes(
            np.asarray(safety_filter._sector.exterior.coords[:-1], dtype=np.float64)),
        "sector_true_bounds": tuple(float(v) for v in safety_filter._sector.bounds),
        "mask_hp": mask_halfplanes(safety_filter, per_obstacle),
        # Populated by build_sealed_table for the v3 tag only; None means "no sealed
        # table", which is what keeps v2 bit-identical.
        "sealed": None,
        "goal_hulls": goal_hulls,
        "sector_eroded": eroded,
        "sector_degenerate": sector_degenerate,
        "n_nodes": int(n),
        "n_nodes_raw": int(n_raw + 1),
        "n_edges": int(np.isfinite(weights).sum() // 2),
        "n_unreachable": int((~np.isfinite(cost)).sum()),
        "build_time_s": time.perf_counter() - t0,
    }



# ---------------------------------------------------------------- sealed regions
# GEODESIC_V3_SEALED.md §3. Sealed regions are mask-flyable pockets the routing geometry
# declares goal-unreachable at 2.4 NM clearance: every visible node carries infinite cost,
# fallback B serves plain euclidean, and euclidean points *deeper in*. Measured at the v2
# validation, 128 of 146 sealed boundary pairs read shorter on the sealed side (mean step
# 36 NM), so the reward paid the agent to enter a region it had already declared
# escapeless. v3 replaces the interior values with mouth-value-plus-escape-distance, so the
# gradient inside a pocket points out through its cheapest mouth by construction.
SEALED_COARSE_NM = 0.75      # §3.1 detection pitch -- the validated §5.3 grid
SEALED_FINE_NM = 0.5         # §3.2 refinement pitch
SEALED_MARGIN_NM = 3.0       # bbox padding when refining, so a pocket cannot be clipped


def _flyable_mask(pts, graph):
    """Inside the TRUE sector and outside every MASK hull -- where the policy may fly."""
    ok = _strictly_inside(pts, graph["sector_true_hp"], eps=0.0)
    for hp in graph["mask_hp"]:
        ok &= ~_strictly_inside(pts, hp)
    return ok


def _grid(bounds, pitch):
    minx, miny, maxx, maxy = bounds
    xs = np.arange(minx, maxx + pitch, pitch)
    ys = np.arange(miny, maxy + pitch, pitch)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    return xs, ys, np.stack([gx.ravel(), gy.ravel()], axis=1), gx.shape


def _query_grid(pts, keep, graph, chunk=4096):
    """v2 distance and its unreachable flag at the kept cells; NaN/False elsewhere."""
    d = np.full(len(pts), np.nan)
    un = np.zeros(len(pts), dtype=bool)
    idx = np.where(keep)[0]
    for lo in range(0, len(idx), chunk):
        sl = idx[lo:lo + chunk]
        dd, _fb, uu, _dp, _sl = geodesic_distance(pts[sl], graph)
        d[sl] = dd
        un[sl] = uu
    return d, un


def _components(mask2d):
    """8-connected labelling of a boolean grid. Iterative flood fill (no scipy)."""
    lab = np.zeros(mask2d.shape, dtype=np.int32)
    n_i, n_j = mask2d.shape
    nxt = 0
    nbr = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    for si in range(n_i):
        for sj in range(n_j):
            if not mask2d[si, sj] or lab[si, sj]:
                continue
            nxt += 1
            stack = [(si, sj)]
            lab[si, sj] = nxt
            while stack:
                i, j = stack.pop()
                for di, dj in nbr:
                    a, b = i + di, j + dj
                    if 0 <= a < n_i and 0 <= b < n_j and mask2d[a, b] and not lab[a, b]:
                        lab[a, b] = nxt
                        stack.append((a, b))
    return lab, nxt


def _sealed_components(graph):
    """Sealed regions as polygons, from the routing free space -- no grid, no queries.

    The routing free space is ``eroded_sector \\ union(inflated hulls)``. Its connected
    components are separated by hull interiors, so a sightline from inside one component
    to a node on another is necessarily blocked: **every node visible from inside a
    component lies on that component's own boundary.** The component holding the goal is
    the reachable one; every other component is sealed, and every point inside it has only
    infinite-cost nodes in view -- which is exactly the v2 ``unreachable`` condition,
    established here by construction rather than by evaluating the potential at ~80,000
    grid cells (measured 6-11 s per reset, against a ~1.2 s episode).

    Returns ``(sealed_polys, goal_poly)``; an empty list means nothing is sealed.
    """
    from shapely.geometry import Point
    from shapely.ops import unary_union
    hulls = unary_union(graph["hull_polys"]) if graph["hull_polys"] else None
    free = graph["sector_eroded"]
    if hulls is not None:
        free = free.difference(hulls)
    parts = list(getattr(free, "geoms", [free]))
    parts = [g for g in parts if not g.is_empty and g.area > 0.0]
    if len(parts) <= 1:
        return [], (parts[0] if parts else None)
    goal_pt = Point(graph["nodes"][0])
    holder = [g for g in parts if g.covers(goal_pt)]
    goal_poly = holder[0] if holder else min(parts, key=lambda g: g.distance(goal_pt))
    return [g for g in parts if g is not goal_poly], goal_poly


def build_sealed_table(graph, fine_nm=SEALED_FINE_NM, margin_nm=SEALED_MARGIN_NM,
                       ring_nm=None):
    """Per-episode table of interior values for sealed regions, or ``None`` if there are
    none. Pure geometry; draws no random numbers.

    Three stages, each cheap for a different reason:

    1. **Detect by polygon component** (see ``_sealed_components``) rather than by
       evaluating the potential over the whole flyable grid.
    2. **Rasterise at 0.5 NM.** Cells inside a sealed component are sealed by the argument
       above, with no query needed. Only the ring around it -- flyable cells within
       ``ring_nm`` of the component, where v2's projection could land on either side -- is
       resolved with the real query, and that band is a few thousand cells rather than
       tens of thousands.
    3. **Mouth seeding and multi-source Dijkstra**, per §3.3/§3.4.

    The early-out stands: ``n_unreachable == 0`` implies no sealed component, since a
    sealed component's bounding hull vertices are nodes it cannot escape.
    """
    if graph["n_unreachable"] == 0:
        return None
    sealed_polys, _goal_poly = _sealed_components(graph)
    if not sealed_polys:
        return None
    if ring_nm is None:
        ring_nm = INFLATE_NM + 0.2      # a projection moves at most one inflation width

    from shapely.ops import unary_union
    sealed_union = unary_union(sealed_polys)
    grown = sealed_union.buffer(ring_nm)
    minx, miny, maxx, maxy = grown.bounds
    xs, ys, pts, shape = _grid((minx - margin_nm, miny - margin_nm,
                                maxx + margin_nm, maxy + margin_nm), fine_nm)
    fly = _flyable_mask(pts, graph)

    core = _points_in_polygon_any(pts, sealed_polys) & fly
    band = _points_in_polygon_any(pts, [grown]) & fly & ~core

    d = np.full(len(pts), np.nan)
    un = np.zeros(len(pts), dtype=bool)
    if band.any():
        d_band, un_band = _query_grid(pts, band, graph)
        d[band] = d_band[band]
        un[band] = un_band[band]
    # Values for the mouth seeds come from the non-sealed side of the band; the core needs
    # no value of its own (Dijkstra fills it).
    sealed = (core | (band & un)).reshape(shape)
    if not sealed.any():
        return None
    fly2 = fly.reshape(shape)
    d2 = d.reshape(shape)

    lab, n_comp = _components(sealed)

    import heapq
    D = np.full(shape, np.inf)
    n_i, n_j = shape
    nbr = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
           (-1, -1, 2 ** 0.5), (-1, 1, 2 ** 0.5), (1, -1, 2 ** 0.5), (1, 1, 2 ** 0.5)]
    heap = []
    mouths = np.zeros(n_comp + 1, dtype=int)
    for i, j in np.argwhere(sealed):
        best = np.inf
        for di, dj, w in nbr:
            a, b = i + di, j + dj
            if not (0 <= a < n_i and 0 <= b < n_j):
                continue
            if sealed[a, b] or not fly2[a, b] or not np.isfinite(d2[a, b]):
                continue
            best = min(best, d2[a, b] + w * fine_nm)
        if np.isfinite(best):
            D[i, j] = best
            mouths[lab[i, j]] += 1
            heapq.heappush(heap, (best, (int(i), int(j))))
    missing = [c for c in range(1, n_comp + 1) if mouths[c] == 0]
    mouthless_cells = 0
    if missing:
        # §3.6 pins a raise here, on the reasoning that a flyable sealed component with no
        # mouth would be fully enclosed by mask hulls, which the mask forbids. That is not
        # quite the geometry: a component can be cut off at *mask* clearance too -- two
        # obstacles pinching a region against the sector boundary -- and then it genuinely
        # has no mouth. Raising would kill a 3.5 h training run at whichever episode first
        # drew such a scenario. Ruling: drop mouthless components from the table instead,
        # so their cells keep exactly the v2 behaviour they had before v3 existed, and
        # count them. Quarantine is preserved either way; see the Deviations section.
        drop = np.isin(lab, missing)
        mouthless_cells = int(drop.sum())
        sealed = sealed & ~drop
        D[drop] = np.inf
        if not sealed.any():
            return None

    while heap:
        val, (i, j) = heapq.heappop(heap)
        if val > D[i, j]:
            continue
        for di, dj, w in nbr:
            a, b = i + di, j + dj
            if not (0 <= a < n_i and 0 <= b < n_j) or not sealed[a, b]:
                continue
            nd = val + w * fine_nm
            if nd < D[a, b]:
                D[a, b] = nd
                heapq.heappush(heap, (nd, (a, b)))

    return {"origin": (float(xs[0]), float(ys[0])), "pitch": float(fine_nm),
            "shape": shape, "D": D, "sealed": sealed,
            "n_components": int(n_comp), "n_cells": int(sealed.sum()),
            "band_cells": int(band.sum()), "core_cells": int(core.sum()),
            "mouthless_components": len(missing), "mouthless_cells": mouthless_cells}


def _points_in_polygon_any(pts, polys):
    """Vectorised even-odd test against several polygons' exteriors (holes are not
    expected here: a routing free-space component with a hole would mean a hull entirely
    surrounded by free space, which is still correctly handled because the hull's own
    cells are excluded by the flyable mask)."""
    out = np.zeros(len(pts), dtype=bool)
    for g in polys:
        verts = np.asarray(g.exterior.coords[:-1], dtype=np.float64)
        if len(verts) < 3:
            continue
        inside = _points_in_polygon(pts, verts)
        for ring in g.interiors:
            hv = np.asarray(ring.coords[:-1], dtype=np.float64)
            if len(hv) >= 3:
                inside &= ~_points_in_polygon(pts, hv)
        out |= inside
    return out


def graph_without_sealed(graph):
    """The same graph with the sealed table detached -- a shallow copy, so the arrays are
    shared and nothing is rebuilt. Used to evaluate the non-sealed members of a mixed
    batch down the untouched v2 path."""
    g = dict(graph)
    g["sealed"] = None
    return g


def sealed_lookup(pts, table):
    """``(value, is_sealed)`` per point from the sealed table.

    Bilinear over the four surrounding cells, falling back to the nearest sealed cell
    when a bilinear neighbour is not sealed (§3.5) -- interpolating against a non-sealed
    neighbour would mix two different value systems at the mouth.
    """
    pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    ox, oy = table["origin"]
    h = table["pitch"]
    n_i, n_j = table["shape"]
    fx = (pts[:, 0] - ox) / h
    fy = (pts[:, 1] - oy) / h
    i0 = np.floor(fx).astype(int)
    j0 = np.floor(fy).astype(int)
    inb = (i0 >= 0) & (j0 >= 0) & (i0 < n_i - 1) & (j0 < n_j - 1)
    val = np.full(len(pts), np.nan)
    is_sealed = np.zeros(len(pts), dtype=bool)
    if not inb.any():
        return val, is_sealed
    ii, jj = i0[inb], j0[inb]
    tx = (fx[inb] - ii)[:, None]
    ty = (fy[inb] - jj)[:, None]
    corners = np.stack([table["D"][ii, jj], table["D"][ii + 1, jj],
                        table["D"][ii, jj + 1], table["D"][ii + 1, jj + 1]], axis=1)
    csealed = np.stack([table["sealed"][ii, jj], table["sealed"][ii + 1, jj],
                        table["sealed"][ii, jj + 1], table["sealed"][ii + 1, jj + 1]],
                       axis=1)
    w = np.concatenate([(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty],
                       axis=1)
    # Which corner is nearest, for the fallback.
    near = (np.round(fx[inb] - ii).astype(int) + 2 * np.round(fy[inb] - jj).astype(int))
    all_sealed = csealed.all(axis=1)
    bil = (w * np.where(csealed, corners, 0.0)).sum(axis=1)
    nearest = corners[np.arange(len(near)), near]
    nearest_ok = csealed[np.arange(len(near)), near]
    v = np.where(all_sealed, bil, np.where(nearest_ok, nearest, np.nan))
    val[inb] = v
    is_sealed[inb] = np.isfinite(v)
    return val, is_sealed


def _visibility(points, graph):
    """(P, n) boolean: is node j visible from point i?"""
    nodes = graph["nodes"]
    n = len(nodes)
    pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
    src = np.repeat(pts, n, axis=0)
    dst = np.tile(nodes, (len(pts), 1))
    skip = None
    if graph["goal_hulls"]:
        incident = np.zeros((len(pts), n), dtype=bool)
        incident[:, 0] = True
        incident = incident.reshape(-1)
        skip = np.zeros((len(graph["hulls"]), len(src)), dtype=bool)
        for k in graph["goal_hulls"]:
            skip[k] = incident
    return ~segments_blocked(src, dst, graph["hulls"], skip=skip).reshape(len(pts), n)


def nearest_on_boundary(pts, verts):
    """Nearest point on a polygon's boundary, vectorised over points and edges.

    Exact for any simple polygon: the nearest boundary point is the nearest point of
    some edge segment, and the per-segment nearest point is the clamped projection.
    Used for the fallback projection, where the caller needs the point itself and not
    only the distance (which is why the half-plane form above cannot serve).
    """
    pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    v1 = np.asarray(verts, dtype=np.float64)
    v2 = np.roll(v1, -1, axis=0)
    e = v2 - v1                                                    # (M, 2)
    ee = np.einsum("ij,ij->i", e, e)
    ee = np.where(ee < 1e-24, 1.0, ee)
    w = pts[:, None, :] - v1[None, :, :]                           # (P, M, 2)
    t = np.clip(np.einsum("pmj,mj->pm", w, e) / ee[None, :], 0.0, 1.0)
    proj = v1[None, :, :] + t[:, :, None] * e[None, :, :]          # (P, M, 2)
    d = np.linalg.norm(proj - pts[:, None, :], axis=2)
    k = np.argmin(d, axis=1)
    return proj[np.arange(len(pts)), k], d[np.arange(len(pts)), k]


def outside_feasible(pts, graph):
    """Boolean per point: inside some inflated hull, or outside the eroded sector.

    The complement of the set the graph is built on. Points here get fallback A --
    which under the revised pin means project-and-requery, not a visibility-free
    minimum (GEODESIC_SHAPING.md §3, correction of record 2026-08-25).
    """
    pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    bad = ~_strictly_inside(pts, graph["sector_hp"], eps=0.0)
    for hull in graph["hulls"]:
        bad |= _strictly_inside(pts, hull)
    return bad


def project_to_feasible(pts, graph, max_rounds=PROJECTION_MAX_ROUNDS):
    """Nearest point of the feasible set: outside every inflated hull AND inside the
    eroded sector.

    The two constraints are projected alternately -- pushing a point out of a hull can
    put it outside the sector and vice versa -- and the loop runs to convergence with a
    hard cap, per the pinned "iterate the two projections to convergence, cap 5 rounds".
    Landing exactly *on* a boundary is deliberate and needs no outward nudge: every
    containment and blocking test in this module works on the hull shrunk by
    ``INTERIOR_EPS_NM``, so a boundary point is outside all of them.

    Returns ``(proj, converged)``.
    """
    proj = np.atleast_2d(np.asarray(pts, dtype=np.float64)).copy()
    for _ in range(max_rounds):
        moved = np.zeros(len(proj), dtype=bool)
        for k, hull in enumerate(graph["hulls"]):
            inside = _strictly_inside(proj, hull)
            if inside.any():
                proj[inside], _ = nearest_on_boundary(proj[inside], graph["hull_verts"][k])
                moved |= inside
        outside = ~_strictly_inside(proj, graph["sector_hp"], eps=0.0)
        if outside.any():
            proj[outside], _ = nearest_on_boundary(proj[outside], graph["sector_verts"])
            moved |= outside
        if not moved.any():
            return proj, np.ones(len(proj), dtype=bool)
    return proj, ~outside_feasible(proj, graph)


def _visible_min(pts, graph, skip_containing=False):
    """``(value, sees_a_node)`` per point.

    ``value`` is ``min_v visible (||p - v|| + cost(v))``, ``inf`` when no visible node
    has finite cost. ``sees_a_node`` says whether any node was visible at all -- the two
    differ exactly when the visible nodes are all at infinite Dijkstra cost, which is
    fallback B's condition and not fallback A's, so they must not be conflated.
    """
    pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    nodes, cost = graph["nodes"], graph["cost"]
    if skip_containing:
        vis = _visibility_exempt_containing(pts, graph)
    else:
        vis = _visibility(pts, graph)
    d = np.linalg.norm(nodes[None, :, :] - pts[:, None, :], axis=2)
    total = d + cost[None, :]
    cand = vis & np.isfinite(cost)[None, :]
    return np.where(cand, total, np.inf).min(axis=1), vis.any(axis=1)


def _visibility_exempt_containing(pts, graph):
    """Visibility with the hulls that contain each point exempted for that point.

    Only the deep-fallback branch uses this: "nodes NOT blocked by any hull not
    containing proj". After a successful projection no hull contains ``proj``, so this
    is reached only when the projection itself failed to converge.
    """
    nodes = graph["nodes"]
    n = len(nodes)
    pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    hulls = graph["hulls"]
    src = np.repeat(pts, n, axis=0)
    dst = np.tile(nodes, (len(pts), 1))
    skip = np.zeros((len(hulls), len(src)), dtype=bool)
    for k, hull in enumerate(hulls):
        skip[k] = np.repeat(_strictly_inside(pts, hull), n)
    for k in graph["goal_hulls"]:
        inc = np.zeros((len(pts), n), dtype=bool)
        inc[:, 0] = True
        skip[k] |= inc.reshape(-1)
    return ~segments_blocked(src, dst, hulls, skip=skip).reshape(len(pts), n)


def geodesic_distance(points, graph, fallback_mode=FALLBACK_MODE):
    """Geodesic distance to the goal, in NM, with the pinned fallbacks.

    Returns ``(dist, fallback, unreachable, deep, sealed)``, each an array of length
    ``P``. ``sealed`` is all-False unless the graph carries a v3 sealed table, and the
    arity is fixed either way -- a return shape that varied with the graph would make
    every caller's unpacking a silent bug when the tag changes.

    * **normal:** ``min_v visible (||p - v|| + cost(v))``. The goal is node 0 at cost 0,
      so a clear direct line gives the euclidean distance exactly.
    * **fallback A** (``fallback=True``) -- fires when ``p`` is inside an inflated hull,
      outside the eroded sector, or sees no node at all. Under the revised pin
      (``GEODESIC_SHAPING.md`` §3, correction of record 2026-08-25) it is
      **project-and-requery**: project ``p`` to the nearest feasible point ``proj`` and
      return ``||p - proj|| + (visible-node query at proj)``.

      The original pin -- "min over ALL nodes without the visibility test" -- is what
      this replaces, and the reason is measured, not stylistic. That minimum sees
      *through* hulls, and the branch fires not rarely but throughout the ~1.2 NM ring
      between each mask hull (which the policy may legally fly along) and its inflated
      hull, so the potential fell off a cliff at every ring edge and the gradient inside
      the ring pointed **into** the hull face. Every stuck cell in the v1 descent audit
      was such a ring cell. The projection lands on the hull's own side, so no
      through-wall value can arise, ``D`` is continuous across the ring edge, and its
      gradient inside the ring points out and around. ``fallback_mode="v1"`` restores the
      old behaviour and exists only to run that audit as a negative control.
    * **deep fallback** (``deep=True``, expected ~0): the requery at ``proj`` still sees
      no node, which can only happen if the projection did not converge. Nodes blocked
      by hulls *other than* those containing ``proj`` are ruled out; the rest compete on
      ``||proj - v|| + cost(v)``.
    * **fallback B** (``unreachable=True``): nothing finite is reachable, so the
      euclidean distance to the goal is used for that step -- in this same flat NM frame,
      since mixing metrics between steps would inject a spurious potential jump.
    """
    pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
    nodes, cost = graph["nodes"], graph["cost"]
    goal = nodes[0]

    # GEODESIC_V3_SEALED.md §3.5 -- the only runtime change v3 makes. A point whose grid
    # cell is sealed reads mouth-value-plus-escape-distance from the precomputed table;
    # every other point falls through to the v2 path untouched, which is what makes the
    # change provably quarantined (§4.1's bit-identity check).
    table = graph.get("sealed")
    sealed_val = sealed_hit = None
    if table is not None:
        sealed_val, sealed_hit = sealed_lookup(pts, table)
        if sealed_hit.all():
            z = np.zeros(len(pts), dtype=bool)
            return sealed_val, z.copy(), z.copy(), z.copy(), sealed_hit
        if sealed_hit.any():
            pts_all, hit = pts, sealed_hit
            sub = geodesic_distance(pts[~hit], graph_without_sealed(graph),
                                    fallback_mode=fallback_mode)
            out = np.empty(len(pts_all))
            fb = np.zeros(len(pts_all), dtype=bool)
            un = np.zeros(len(pts_all), dtype=bool)
            dp = np.zeros(len(pts_all), dtype=bool)
            out[hit] = sealed_val[hit]
            out[~hit], fb[~hit], un[~hit], dp[~hit] = sub[0], sub[1], sub[2], sub[3]
            return out, fb, un, dp, hit

    out, sees = _visible_min(pts, graph)
    deep = np.zeros(len(pts), dtype=bool)

    if fallback_mode == "v1":
        # The defect, kept runnable for the negative control only.
        fallback = ~sees
        if fallback.any():
            d = np.linalg.norm(nodes[None, :, :] - pts[:, None, :], axis=2)
            relaxed = np.where(np.isfinite(cost)[None, :], d + cost[None, :],
                               np.inf).min(axis=1)
            take = fallback & ~np.isfinite(out) & np.isfinite(relaxed)
            out = np.where(take, relaxed, out)
    else:
        # Exactly §3's trigger: inside an inflated hull, outside the eroded sector, or
        # no visible node. NOT "no finite-cost visible node" -- that is fallback B's
        # condition, and routing it through the projection would both mislabel the
        # counter and hide a sealed goal behind a finite-looking number.
        fallback = outside_feasible(pts, graph) | ~sees
        if fallback.any():
            idx = np.where(fallback)[0]
            proj, _converged = project_to_feasible(pts[idx], graph)
            reach = np.linalg.norm(pts[idx] - proj, axis=1)
            at_proj, sees_proj = _visible_min(proj, graph)
            miss = ~sees_proj
            if miss.any():
                # Deep fallback: only reachable when the projection failed to converge,
                # since a converged projection is outside every hull and sees the graph.
                deep_val, _ = _visible_min(proj[miss], graph, skip_containing=True)
                at_proj[miss] = deep_val
                deep[idx[miss]] = True
            out[idx] = reach + at_proj

    unreachable = ~np.isfinite(out)
    if unreachable.any():
        euclid = np.linalg.norm(pts - goal[None, :], axis=1)
        out = np.where(unreachable, euclid, out)
    return out, fallback, unreachable, deep, np.zeros(len(pts), dtype=bool)
