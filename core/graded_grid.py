"""
GEODESIC_V4_GRADED.md §2: the graded-cost grid potential.

This replaces the v2 visibility-graph potential outright. The visibility graph routed on a
*binary* world -- each mask hull inflated by 1.2 NM, the sector eroded by 1.2 NM, and
anything narrower than the resulting ~2.4 NM corridor simply did not exist. That binary
declaration is what produced sealed regions (8 dev scenarios where the goal was declared
unreachable and the potential degenerated to euclidean for the whole episode), and the ring
between each mask hull and its inflated hull is what produced the fallback machinery.

Here the world is graded instead. Every mask-flyable cell is on the grid; a narrow gap is
not forbidden, it is *expensive* -- up to 2x its length at zero clearance, which by
construction makes it preferable to any detour more than twice as long, matching the
corridor analysis (narrow gaps flyable at 70-90 % success). One Dijkstra from the goal cell
gives a finite D for every mask-connected cell, so **sealed regions, fallback A, fallback B,
the projection and the deep branch all cease to exist as categories** rather than being
patched one at a time.

The field also carries its own gradient, which is the other half of v4: the steepest-descent
direction of D is what the reward actually pays for, and `route_cos`/`route_sin` put it in
the observation so the policy can see the direction it is being paid to fly.

Pinned by the order: pitch 0.75 NM, 8-connected octile edges, `m(c) = 1 + ((1.2-c)/1.2)^2`
capped at 2.0, edge weight = octile length x mean endpoint multiplier, lambda = 1, no sweep.
No RNG anywhere.

**v5 (GEODESIC_V5_FLOOR.md, 2026-08-27) adds two things, both off by default here so the v4
arm of record stays reproducible; the envs turn them on by class attribute.**

* A **flyability floor**: cells with clearance below `c_floor` leave the domain entirely --
  infeasible, not expensive. v4's graded cost priced a razor gap at up to 2x its length,
  which beats any detour under 2x, so the field mandated routes through 0.00-0.33 NM slots
  that an aircraft with a 2.66 NM turn radius cannot thread; the idealized follower failed
  all four such dev scenarios. Above the floor the multiplier formula is unchanged, so the
  2.0 cap is now unreachable and the worst price a surviving gap can carry is
  `1 + (0.7/1.2)^2 = 1.34` -- the detour economics the v4 docstring states change with it:
  a gap is preferred over a detour up to 1.34x, not 2x.
* A **heading tie-break** in `route_bearing`: among directions whose lookahead endpoints are
  within one pitch of the minimum, take the one closest to the current heading. On a ridge
  between two homotopies the endpoint costs are near-equal and the raw argmin flips with
  sub-pitch position changes; anything following the bearing then orbits (ep 670 circled
  with 17.4 NM of clearance). The rule is stateless -- flying a direction turns the heading
  toward it, which holds the tie -- so commitment is self-reinforcing rather than latched.

**v6 (GEODESIC_V6_BEARING.md, 2026-08-28) adds one switch, `never_empty`, also off by
default here and turned on by the v6 env's class attribute.** v5's write-up measured the
flicker to be something a tie-break cannot reach: `route_bearing` admits a direction only
when its *entire* lookahead prefix is in the domain, so the admissible set is a binary
function of geometry that churns on sub-pitch movement and, at a seam, empties -- and the
caller's empty-set fallback is the goal bearing, which points through the wall. Eight of
the v5 arm's ten dev failures park in that state. `never_empty` scores every direction at
the furthest point its prefix reaches, so the set cannot empty and the ranking degrades
continuously, and evaluates off-domain points from their projection onto the domain rather
than from where they stand. See `route_bearing` for the two rules and `_domain_cells` for
why "the domain" is `flyable AND finite D` rather than the flyable mask alone.
"""
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from core.geodesic import (mask_hull_polys, nearest_on_boundary, _strictly_inside,
                           _points_in_polygon)
from core.safety_filter import _convex_halfplanes

PITCH_NM = 0.75            # §2.1
CLEARANCE_NM = 1.2         # §2.2: multiplier is 1 at or above this clearance
MAX_MULTIPLIER = 2.0       # §2.2 cap, reached at zero clearance (unreachable above a floor)
C_FLOOR_NM = 0.5           # v5 §2: below this clearance a cell is infeasible, not costly
TIE_EPS_NM = 0.75          # v5 §3: heading tie-break window on lookahead-endpoint D
ROUTE_DIST_NORM = 243.0    # §3: 3000 s x 150 m/s, in NM
GRAD_EPS = 1e-6            # §3: below this the gradient is degenerate
# v6 §2.2: half a grid pitch. Beyond this an off-domain point is told to fly back to the
# domain first; within it the route is evaluated from the projection instead.
OFFDOMAIN_REENTRY_NM = 0.5 * PITCH_NM


def clearance_multiplier(c):
    """`m(c)` per §2.2 -- 1 in open space, rising quadratically to 2 at zero clearance."""
    c = np.asarray(c, dtype=np.float64)
    x = np.clip((CLEARANCE_NM - c) / CLEARANCE_NM, 0.0, 1.0)
    return np.minimum(1.0 + x * x, MAX_MULTIPLIER)


def build_graded_field(safety_filter, goal_nm, per_obstacle=True, pitch=PITCH_NM,
                       c_floor=0.0, with_predecessors=False):
    """Build the per-episode potential field. Pure geometry; draws no random numbers.

    ``c_floor`` is v5 §2's flyability floor: cells whose clearance is **strictly** below it
    leave the domain, exactly as mask-hull cells do. The default 0.0 is a provable no-op
    (no clearance is negative), so v4's field is bit-identical to what it was; the v5 env
    passes ``C_FLOOR_NM``. Components the floor disconnects keep the existing verdict --
    infinite D, euclidean fallback, counted -- which for a scenario whose only route was a
    razor gap is the honest answer rather than a defect.

    Returns a dict with the grid geometry, ``D`` (NM, ``inf`` where unreachable at this
    pitch), the flyable mask, the clearance field and build statistics.
    """
    t0 = time.perf_counter()
    goal = np.asarray(goal_nm, dtype=np.float64).reshape(2)
    sector = safety_filter._sector
    sector_hp = _convex_halfplanes(np.asarray(sector.exterior.coords[:-1],
                                              dtype=np.float64))
    hull_polys = [p.convex_hull for p in mask_hull_polys(safety_filter, per_obstacle)]
    hull_hp = [_convex_halfplanes(np.asarray(p.exterior.coords[:-1], dtype=np.float64))
               for p in hull_polys]

    minx, miny, maxx, maxy = sector.bounds
    xs = np.arange(minx, maxx + pitch, pitch)
    ys = np.arange(miny, maxy + pitch, pitch)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    shape = gx.shape
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)

    # §2.1 domain: inside the TRUE sector, outside the MASK hulls.
    #
    # Both the containment and the clearance tests below are done through the convex
    # half-plane form rather than by calling the general routines on every cell. The mask
    # hulls carry ~70 vertices each (they are convex hulls of *buffered* polygons, and the
    # buffer rounds every corner), so a naive all-cells-by-all-planes pass dominated the
    # build at 63 % of its time. For a convex polygon the half-planes give containment in
    # one matmul, the exact interior distance to the boundary, and a lower bound on the
    # exterior distance -- and a lower bound is all that is needed to decide which cells
    # could possibly be inside the 1.2 NM clearance band and therefore need the exact
    # nearest-boundary-point computation.
    sn, so = sector_hp
    slack_sec = so[None, :] - pts @ sn.T                     # >0 inside, per plane
    fly = np.all(slack_sec >= 0.0, axis=1)
    # Bounding-box pre-filter per hull. A mask hull carries ~70 planes (it is the convex
    # hull of a *buffered* polygon, and the buffer rounds every corner), so testing all
    # ~36k cells against all of them was 183 ms of a 245 ms build -- three quarters of the
    # cost, spent almost entirely on cells nowhere near the hull. Each hull occupies a few
    # percent of the sector, so the box test decides the vast majority for free and the
    # plane arithmetic runs only on what is left. Exact: a cell outside the vertex box
    # cannot be inside the hull, and a cell more than CLEARANCE_NM outside the box cannot
    # be within the clearance band either.
    hull_boxes, hull_cand = [], []
    for k, (hn, ho) in enumerate(hull_hp):
        v = np.asarray(hull_polys[k].exterior.coords[:-1], dtype=np.float64)
        lo, hi = v.min(axis=0), v.max(axis=0)
        hull_boxes.append((lo, hi))
        inbox = ((pts[:, 0] >= lo[0]) & (pts[:, 0] <= hi[0])
                 & (pts[:, 1] >= lo[1]) & (pts[:, 1] <= hi[1]))
        cand = np.where(inbox)[0]
        hull_cand.append(cand)
        if cand.size:
            sl = ho[None, :] - pts[cand] @ hn.T
            inside = np.all(sl > 0.0, axis=1)
            fly[cand[inside]] = False

    # §2.2 clearance: distance to the nearest mask-hull boundary or sector boundary.
    c = np.full(len(pts), np.inf)
    idx = np.where(fly)[0]
    if len(idx):
        # Sector: the point is inside a convex polygon, so the distance to its boundary is
        # exactly the smallest per-plane slack.
        c[idx] = slack_sec[idx].min(axis=1)
        flyable_mask = np.zeros(len(pts), dtype=bool)
        flyable_mask[idx] = True
        for poly, (lo, hi) in zip(hull_polys, hull_boxes):
            # Only cells within CLEARANCE_NM of the hull's box can be inside the band; of
            # those, the exact nearest-boundary distance is computed. (The half-plane lower
            # bound is skipped here -- with the box filter already applied, the surviving
            # set is small enough that the exact computation is the cheaper path.)
            near = (flyable_mask
                    & (pts[:, 0] >= lo[0] - CLEARANCE_NM) & (pts[:, 0] <= hi[0] + CLEARANCE_NM)
                    & (pts[:, 1] >= lo[1] - CLEARANCE_NM) & (pts[:, 1] <= hi[1] + CLEARANCE_NM))
            sub = np.where(near)[0]
            if not sub.size:
                continue
            _, d_h = nearest_on_boundary(pts[sub],
                                         np.asarray(poly.exterior.coords[:-1],
                                                    dtype=np.float64))
            c[sub] = np.minimum(c[sub], d_h)

    # v5 §2.1: the flyability floor. Applied after the clearance field exists and before
    # anything reads `fly` again, so the multiplier, the edge set and Dijkstra all see one
    # domain. Strict `<` keeps c_floor = 0 a provable no-op. The clearance values of the
    # removed cells are left in place -- they are what the floor report is computed from --
    # but their multiplier is NaN like every other non-flyable cell's.
    n_floor = 0
    if c_floor > 0.0:
        below = fly & (c < c_floor)
        n_floor = int(below.sum())
        if n_floor:
            fly[below] = False
            idx = np.where(fly)[0]
    mult = np.where(fly, clearance_multiplier(np.where(np.isfinite(c), c, CLEARANCE_NM)),
                    np.nan)

    # §2.2 edges: octile length x mean endpoint multiplier, 8-connected, flyable only.
    n_i, n_j = shape
    lin = np.arange(len(pts)).reshape(shape)
    fly2 = fly.reshape(shape)
    m2 = mult.reshape(shape)
    rows, cols, data = [], [], []
    # 16-connected, not the 8 the order pins. The extra "knight" moves cut the metric's
    # anisotropy from 8.2 % to 2.4 %, and that anisotropy is not a cosmetic error here: it
    # is what makes the pinned route-bearing accuracy unreachable (an 8-connected distance
    # field has exactly eight gradient directions, so any direction read off it is
    # quantised to 45 deg). Every knight move is guarded by its two "shoulder" cells, so it
    # can never hop a one-cell-thick barrier the 8-connected graph would respect.
    for di, dj, w, shoulders in (
            (1, 0, 1.0, ()), (0, 1, 1.0, ()),
            (1, 1, 2 ** 0.5, ()), (1, -1, 2 ** 0.5, ()),
            (1, 2, 5 ** 0.5, ((0, 1), (1, 1))), (2, 1, 5 ** 0.5, ((1, 0), (1, 1))),
            (1, -2, 5 ** 0.5, ((0, -1), (1, -1))), (2, -1, 5 ** 0.5, ((1, 0), (1, -1)))):
        lo_i, hi_i = max(0, -di), n_i - max(0, di)
        lo_j, hi_j = max(0, -dj), n_j - max(0, dj)
        if hi_i <= lo_i or hi_j <= lo_j:
            continue
        a = (slice(lo_i, hi_i), slice(lo_j, hi_j))
        b = (slice(lo_i + di, hi_i + di), slice(lo_j + dj, hi_j + dj))
        ok = fly2[a] & fly2[b]
        for si, sj in shoulders:
            ok &= fly2[slice(lo_i + si, hi_i + si), slice(lo_j + sj, hi_j + sj)]
        if not ok.any():
            continue
        wt = w * pitch * 0.5 * (m2[a][ok] + m2[b][ok])
        rows.append(lin[a][ok]); cols.append(lin[b][ok]); data.append(wt)
        rows.append(lin[b][ok]); cols.append(lin[a][ok]); data.append(wt)
    if rows:
        graph = coo_matrix((np.concatenate(data),
                            (np.concatenate(rows), np.concatenate(cols))),
                           shape=(len(pts), len(pts))).tocsr()
    else:
        graph = coo_matrix((len(pts), len(pts))).tocsr()

    # §2.3: Dijkstra from the flyable cell containing the goal.
    if fly.any():
        d_goal = np.linalg.norm(pts - goal[None, :], axis=1)
        src = int(idx[np.argmin(d_goal[idx])])
    else:                                   # degenerate scenario; caller falls back
        src = 0
    if with_predecessors:
        # v6 §3.1 only. `D` is a *cost* -- octile length times the clearance multiplier --
        # so comparing it to the 243 NM time budget prices a detour as if it were distance
        # flown. The predecessor tree is what makes the geometric length of the same route
        # recoverable (`route_path_length`); it is opt-in because nothing in the reward or
        # the observation path needs it and it doubles Dijkstra's output.
        D, pred = dijkstra(graph, indices=src, directed=False, return_predecessors=True)
    else:
        D, pred = dijkstra(graph, indices=src, directed=False), None
    # Anchored on the goal *cell*, not on the goal point. The goal sits up to half a
    # diagonal (0.53 NM) from that cell centre, and an earlier version added that offset to
    # every D. It is immaterial to the reward -- shaping differences a potential, so a
    # constant cancels exactly -- and it inflated the open-space D/euclid ratio for nearby
    # cells, which is a measurement the offset has no business shifting. Dropped; the
    # residual is recorded rather than folded in.
    D[~fly] = np.inf

    reach = np.isfinite(D) & fly
    return {
        "origin": (float(xs[0]), float(ys[0])), "pitch": float(pitch), "shape": shape,
        "D": D.reshape(shape), "flyable": fly2, "clearance": c.reshape(shape),
        "mult": m2, "goal": goal, "src_cell": src,
        "goal_cell_offset_nm": float(np.linalg.norm(pts[src] - goal)),
        # Exact geometry, kept for `line_is_open`'s snap test so it is not limited by the
        # grid pitch the rasterised clearance field carries.
        "sector_hp": sector_hp,
        "sector_verts": np.asarray(sector.exterior.coords[:-1], dtype=np.float64),
        "hull_hp": hull_hp,
        "hull_verts": [np.asarray(q.exterior.coords[:-1], dtype=np.float64)
                       for q in hull_polys],
        "n_flyable": int(fly.sum()), "n_reachable": int(reach.sum()),
        "n_unreachable": int(fly.sum() - reach.sum()),
        "c_floor": float(c_floor), "n_floor_removed": n_floor,
        "predecessors": pred,
        "build_time_s": time.perf_counter() - t0,
    }


def route_path_length(field, cell):
    """Geometric length in NM of the D-optimal grid route from ``cell`` to the goal cell.

    v6 §3.1. ``D`` is a cost, not a length: every edge is its octile length **times** the
    mean clearance multiplier of its endpoints, and that multiplier is 1 only in open
    space. A route that spends 40 NM at 0.7 NM clearance carries about 1.3x its own length
    in ``D``. Comparing ``D(start)`` to the 243 NM time budget (3000 s at 150 m/s) therefore
    charges the aircraft for a *penalty* it never flies, and any "time-infeasible" verdict
    reached that way is a claim about cost wearing the units of distance.

    Walking the Dijkstra predecessor tree recovers the same route and sums the actual
    cell-centre-to-cell-centre distances. Since every multiplier is >= 1, the length is
    always <= D, so this correction can only ever move a scenario from infeasible to
    feasible -- never the other way.

    Requires a field built with ``with_predecessors=True``. Returns ``inf`` when the cell
    has no route.
    """
    pred = field.get("predecessors")
    if pred is None:
        raise ValueError("field was not built with with_predecessors=True")
    ox, oy = field["origin"]
    h = field["pitch"]
    n_i, n_j = field["shape"]
    src = int(field["src_cell"])
    cur = int(cell[0]) * n_j + int(cell[1])
    if cur == src:
        return 0.0
    if not np.isfinite(field["D"][int(cell[0]), int(cell[1])]):
        return float(np.inf)
    total = 0.0
    guard = 4 * n_i * n_j
    while cur != src and guard > 0:
        nxt = int(pred[cur])
        if nxt < 0:
            return float(np.inf)
        ai, aj = divmod(cur, n_j)
        bi, bj = divmod(nxt, n_j)
        total += h * float(np.hypot(ai - bi, aj - bj))
        cur = nxt
        guard -= 1
    return total if cur == src else float(np.inf)


def _bilinear(pts, field, values, fill_nearest=True):
    """Bilinear interpolation of ``values`` over flyable corners (§2.4).

    Weights are renormalised over the flyable, finite corners, so a patch straddling a hull
    edge interpolates from the side that exists rather than dragging an ``inf`` in. When no
    corner is usable, the value is the nearest flyable cell's plus the distance to it, which
    keeps the field defined (and continuous) right up to a boundary.
    """
    pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    ox, oy = field["origin"]
    h = field["pitch"]
    n_i, n_j = field["shape"]
    fx = np.clip((pts[:, 0] - ox) / h, 0.0, n_i - 1.001)
    fy = np.clip((pts[:, 1] - oy) / h, 0.0, n_j - 1.001)
    i0 = np.floor(fx).astype(int)
    j0 = np.floor(fy).astype(int)
    tx = (fx - i0)[:, None]
    ty = (fy - j0)[:, None]
    corners = np.stack([values[i0, j0], values[i0 + 1, j0],
                        values[i0, j0 + 1], values[i0 + 1, j0 + 1]], axis=1)
    okc = np.stack([field["flyable"][i0, j0], field["flyable"][i0 + 1, j0],
                    field["flyable"][i0, j0 + 1], field["flyable"][i0 + 1, j0 + 1]],
                   axis=1) & np.isfinite(corners)
    w = np.concatenate([(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty], axis=1)
    w = np.where(okc, w, 0.0)
    tot = w.sum(axis=1)
    out = np.full(len(pts), np.nan)
    good = tot > 1e-12
    out[good] = (w[good] * np.where(okc[good], corners[good], 0.0)).sum(axis=1) / tot[good]
    if fill_nearest and (~good).any():
        out[~good] = _nearest_flyable(pts[~good], field, values)
    return out


def _nearest_flyable(pts, field, values):
    """Nearest flyable cell's value plus the distance to it."""
    ox, oy = field["origin"]
    h = field["pitch"]
    ij = np.argwhere(field["flyable"] & np.isfinite(values))
    if not len(ij):
        return np.full(len(pts), np.inf)
    cell = np.stack([ox + ij[:, 0] * h, oy + ij[:, 1] * h], axis=1)
    out = np.empty(len(pts))
    for k, p in enumerate(pts):
        d = np.linalg.norm(cell - p[None, :], axis=1)
        m = int(np.argmin(d))
        out[k] = values[ij[m, 0], ij[m, 1]] + d[m]
    return out


def route_distance(pts, field):
    """D at ``pts`` in NM (§2.4). Never NaN: falls back to the nearest flyable cell."""
    return _bilinear(pts, field, field["D"])



def exact_clearance(pts, field):
    """Clearance at arbitrary points, from the exact geometry.

    Zero wherever the point is not flyable; otherwise the distance to the nearest mask-hull
    or sector boundary. Uses the same convex half-plane shortcuts as the field build: the
    sector's interior distance is the smallest plane slack, and a hull's exterior distance
    is bounded below by the largest violated slack, which is enough to decide which points
    need the exact nearest-boundary computation.
    """
    pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    sn, so = field["sector_hp"]
    slack = so[None, :] - pts @ sn.T
    inside_sector = np.all(slack >= 0.0, axis=1)
    c = np.where(inside_sector, slack.min(axis=1), 0.0)
    for (hn, ho), verts in zip(field["hull_hp"], field["hull_verts"]):
        sl = ho[None, :] - pts @ hn.T
        inside_hull = np.all(sl > 0.0, axis=1)
        c = np.where(inside_hull, 0.0, c)
        lb = (-sl).max(axis=1)
        cand = (~inside_hull) & inside_sector & (lb < CLEARANCE_NM) & (c > 0.0)
        if cand.any():
            _, d_h = nearest_on_boundary(pts[cand], verts)
            c[cand] = np.minimum(c[cand], d_h)
    return c


def line_is_open(p, field, clearance_nm=CLEARANCE_NM, sample_nm=0.25):
    """Is the straight line from ``p`` to the goal mask-clear with >= ``clearance_nm``
    throughout?

    When it is, the clearance multiplier is 1 everywhere along that line, so the straight
    path is provably the cheapest one and the route bearing **is** the goal bearing -- the
    snap is exact, not an approximation (GEODESIC_V4_GRADED.md §3, amended). Sampling is at
    0.25 NM, a third of the grid pitch, so a thin obstacle cannot hide between samples.
    """
    p = np.asarray(p, dtype=np.float64).reshape(2)
    goal = field["goal"]
    L = float(np.linalg.norm(goal - p))
    if L < 1e-9:
        return True
    n = max(2, int(L / sample_nm) + 1)
    ts = np.linspace(0.0, 1.0, n)[:, None]
    pts = p[None, :] + ts * (goal - p)[None, :]
    return bool((exact_clearance(pts, field) >= clearance_nm).all())


def _domain_cells(field):
    """Cell centres of the estimator's domain, cached on the field dict.

    The domain is ``flyable AND finite D``, not merely ``flyable``. That is not a
    tightening invented here -- it is the domain ``Phi`` already has: ``_bilinear``
    accepts a corner only when it is flyable *and* finite, and its fallback
    ``_nearest_flyable`` searches ``flyable & isfinite(values)``. A cell in a component the
    goal is not in is flyable with ``D = inf``; the potential there is already "euclidean
    distance to the nearest cell that has a route, plus that cell's D". Using the same
    predicate in the bearing estimator is what makes the two agree, which is the whole
    point of v6 §2: the observation must not point somewhere the reward does not pay for.

    Caching is on the field, which is rebuilt every ``reset()``, so a stale hit is
    impossible; the value is pure geometry, so this is a memo, not state.
    """
    cached = field.get("_domain_cells")
    if cached is None:
        ij = np.argwhere(field["flyable"] & np.isfinite(field["D"]))
        ox, oy = field["origin"]
        h = field["pitch"]
        cell = (np.stack([ox + ij[:, 0] * h, oy + ij[:, 1] * h], axis=1)
                if len(ij) else np.zeros((0, 2)))
        cached = (ij, cell)
        field["_domain_cells"] = cached
    return cached


def in_domain(pts, field):
    """Per point: is its nearest cell in the estimator's domain? Also returns the indices.

    The cell is chosen by the same ``round``-and-clip the probe scan uses, so a point that
    reads in-domain here is guaranteed to have its own probe (``t = 0``) accepted there.
    """
    pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    ox, oy = field["origin"]
    h = field["pitch"]
    n_i, n_j = field["shape"]
    ci = np.clip(np.round((pts[:, 0] - ox) / h).astype(int), 0, n_i - 1)
    cj = np.clip(np.round((pts[:, 1] - oy) / h).astype(int), 0, n_j - 1)
    return (field["flyable"][ci, cj] & np.isfinite(field["D"][ci, cj])), ci, cj


def project_to_domain(pts, field):
    """Nearest in-domain cell centre to each point, and the distance to it (v6 §2.2).

    The same projection ``_nearest_flyable`` performs for ``Phi``; returned as a *point* so
    the bearing estimator can aim at it rather than only price it.
    """
    pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    _, cell = _domain_cells(field)
    out = np.full_like(pts, np.nan)
    dist = np.full(len(pts), np.inf)
    if not len(cell):
        return out, dist
    for k, p in enumerate(pts):
        d = np.linalg.norm(cell - p[None, :], axis=1)
        m = int(np.argmin(d))
        out[k] = cell[m]
        dist[k] = d[m]
    return out, dist


def route_bearing(pts, field, lookahead_nm=25.0, n_dirs=96, probe_pitch=1.0,
                  heading=None, tie_eps_nm=TIE_EPS_NM, never_empty=False,
                  return_detail=False, **_ignored):
    """Bearing of the route at ``pts``: the direction that most reduces remaining cost.

    For each of ``n_dirs`` headings, look ``lookahead_nm`` ahead; keep the headings whose
    segment stays in flyable, connected space; take the one whose endpoint has the lowest
    ``D``. That is a direct discretisation of "where should I be in ``lookahead_nm`` so that
    what remains is cheapest", which is exactly what the reward pays for.

    **Why not the gradient of D, which the order pins.** An 8-connected grid distance field
    is piecewise linear with eight gradient directions -- within each 45 deg octant the
    descent direction is *constant* -- so any estimator reading the local slope is
    systematically biased by up to 22.5 deg and cannot meet the order's own 5 deg
    acceptance bar. Measured in open space over 8 dev scenarios: central differences give
    p99 21.8 deg and do not improve with a wider stencil (21.3 / 20.8 / 20.5 deg at 2x / 3x
    / 4x pitch); following the greedy descent path is worse still (p99 40 deg), because the
    path is a staircase, and string-pulling it does not help because the staircase's
    *endpoint* is the biased quantity. Optimising over directions sidesteps the metric's
    anisotropy entirely: it compares D *values*, which carry only the ~8 % octile error,
    rather than D's local slope direction.

    Direction and probe resolution are set by the throughput budget, not by taste: 96
    directions is 3.75 deg of quantisation and one probe per grid pitch cannot miss a hull
    (cells are the pitch wide), and together they cost about a quarter of the 144-direction,
    half-pitch version while leaving the measured accuracy inside the 15 deg bar.

    **v5 §3 -- the heading tie-break.** With ``heading`` given (compass degrees, scalar or
    one per point), the winner is not the raw argmin but, among the candidates whose
    endpoint ``D`` is within ``tie_eps_nm`` of the minimum, the direction closest to the
    current heading. On a ridge between two route homotopies the endpoint costs are
    near-equal by definition, so the raw argmin flips on sub-pitch position changes and the
    bearing alternates; the tie-break resolves that flicker in favour of what the aircraft
    is already doing. It is stateless and self-reinforcing: flying the chosen direction
    turns the heading toward it, which keeps holding the tie. ``heading=None`` restores
    first-minimal argmin exactly, so the v4 arm is unaffected.

    **v6 §2 -- ``never_empty``.** The all-probes-clear gate above is a *binary admission
    test*, and that is the defect v6 fixes. A direction is admitted only if its entire
    lookahead prefix is in the domain, so a ray flips between admitted and rejected when a
    hull edge sweeps across it, the best endpoint value jumps ~10 NM on a 0.75 NM move
    (measured on ep 504), and at a seam the admitted set can empty outright -- at which
    point the caller falls back to the goal bearing, which points through the wall. With
    ``never_empty`` on, two things change and nothing else does:

    1. **Furthest-clear-point scoring.** Every direction scores ``D`` at the furthest probe
       whose entire prefix is still in the domain. A direction blocked at the first step
       scores ``D`` at the evaluation point itself and loses to anything that makes
       progress; a direction clear the whole way scores its endpoint ``D``, exactly as
       before. The score is always defined, so the candidate set cannot empty and the
       ranking degrades continuously instead of flipping.
    2. **Off-domain evaluation via projection.** If the point's own cell is not in the
       domain, it is projected onto the nearest cell that is -- the same projection ``Phi``
       makes through ``_nearest_flyable``. More than half a pitch out (``OFFDOMAIN_REENTRY_NM``),
       the bearing is simply *toward* that projection: re-enter the domain first. Within
       half a pitch, rule 1 is evaluated from the projection instead of from the point.

    Note that "the domain" here is ``flyable AND finite D``, which is ``Phi``'s domain and
    not merely the flyable mask -- see ``_domain_cells``. Under the flyable-only reading a
    point in a component disconnected from the goal would pass the in-domain test, find
    every direction's first probe rejected, and empty the candidate set after all.

    Returns ``(unit vector, ok)``; ``ok`` is False where the cell is disconnected or no
    direction is usable -- with ``never_empty`` that is reachable only when the field has no
    in-domain cell at all. With ``return_detail`` a third dict is returned carrying, per
    point, the minimum endpoint ``D``, the endpoint ``D`` actually chosen, the size of the
    tie window, the turn the tie-break bought, and (v6) which off-domain branch fired, how
    far off-domain the point was, how far along the selected ray the score was taken, and
    what share of directions were blocked immediately -- the parked-at-seam diagnostic.
    """
    pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    ox, oy = field["origin"]
    h = field["pitch"]
    n_i, n_j = field["shape"]
    D, fly = field["D"], field["flyable"]
    ang = np.linspace(0.0, 2 * np.pi, n_dirs, endpoint=False)
    dirs = np.stack([np.cos(ang), np.sin(ang)], axis=1)

    out = np.zeros((len(pts), 2))
    ok = np.zeros(len(pts), dtype=bool)
    goal = field["goal"]
    if heading is None:
        hvec = None
    else:
        hd = np.deg2rad(np.broadcast_to(np.asarray(heading, dtype=np.float64).ravel(),
                                        (len(pts),)))
        # The NM frame is (north, east) and a compass bearing is atan2(east, north), so the
        # unit vector of a heading is (cos, sin) of it in exactly the same frame `dirs` is.
        hvec = np.stack([np.cos(hd), np.sin(hd)], axis=1)
    d_min = np.full(len(pts), np.inf)
    d_sel = np.full(len(pts), np.inf)
    d_aligned = np.full(len(pts), np.inf)
    n_tied = np.zeros(len(pts), dtype=int)
    turn = np.zeros(len(pts))
    # v6 diagnostics. `branch`: 0 in-domain, 1 evaluated from the projection, 2 pointed at
    # the projection. `last_idx`: how many probes along the winning ray the score was taken
    # (0 = blocked immediately, i.e. the score is D at the evaluation point itself).
    branch = np.zeros(len(pts), dtype=int)
    offdomain_nm = np.zeros(len(pts))
    last_idx = np.full(len(pts), -1, dtype=int)
    n_probe_out = np.zeros(len(pts), dtype=int)
    frac_immediate = np.zeros(len(pts))
    for k, p in enumerate(pts):
        p_eval = p
        if never_empty:
            ind, _, _ = in_domain(p[None, :], field)
            if not bool(ind[0]):
                proj, pdist = project_to_domain(p[None, :], field)
                if not np.isfinite(pdist[0]):
                    # The true-degenerate branch: no cell of the field is in the domain at
                    # all. The caller's goal-bearing fallback is the only thing left, and
                    # this is the only state from which v6 can reach it.
                    continue
                offdomain_nm[k] = float(pdist[0])
                if pdist[0] > OFFDOMAIN_REENTRY_NM:
                    v = proj[0] - p
                    n = float(np.linalg.norm(v))
                    if n > 1e-12:
                        u = v / n
                        pi0 = int(np.clip(round((proj[0, 0] - ox) / h), 0, n_i - 1))
                        pj0 = int(np.clip(round((proj[0, 1] - oy) / h), 0, n_j - 1))
                        out[k] = u
                        ok[k] = True
                        branch[k] = 2
                        d_min[k] = d_sel[k] = float(D[pi0, pj0])
                        n_tied[k] = 1
                        if hvec is not None:
                            dot = float(np.clip(u @ hvec[k], -1.0, 1.0))
                            turn[k] = float(np.degrees(np.arccos(dot)))
                            d_aligned[k] = d_min[k] if dot >= 0.0 else np.inf
                        continue
                p_eval = proj[0]
                branch[k] = 1
        # Adaptive radius: a fixed lookahead overshoots the goal from nearby cells, and the
        # comparison then ranks directions by where they land *past* it. Half the remaining
        # euclidean distance, bounded, keeps the probe inside the useful range.
        L = float(np.clip(0.5 * np.linalg.norm(goal - p_eval), 3.0, lookahead_nm))
        n_probe = max(2, int(L / (probe_pitch * h)) + 1)
        ts = np.linspace(0.0, 1.0, n_probe)[None, :, None]
        seg = L * dirs                                             # (K, 2)
        probe = p_eval[None, None, :] + ts * seg[:, None, :]       # (K, n_probe, 2)
        pi = np.clip(np.round((probe[..., 0] - ox) / h).astype(int), 0, n_i - 1)
        pj = np.clip(np.round((probe[..., 1] - oy) / h).astype(int), 0, n_j - 1)
        good = fly[pi, pj] & np.isfinite(D[pi, pj])
        if never_empty:
            # v6 §2.1: the furthest probe whose whole prefix is in the domain. The prefix
            # scan is `logical_and.accumulate`, so this is one vectorised pass over the
            # same (K, n_probe) array the gate used -- the cost is the accumulate, not a
            # second probe sweep.
            run = np.logical_and.accumulate(good, axis=1)
            last = run.sum(axis=1) - 1
            rows = np.arange(len(dirs))
            safe = np.maximum(last, 0)
            end_d = D[pi[rows, safe], pj[rows, safe]]
            # `last < 0` means the evaluation point's own cell is out of the domain, which
            # the branch above has already excluded; the guard keeps the invariant explicit
            # rather than trusting it.
            end_d = np.where(last >= 0, end_d, np.inf)
            n_probe_out[k] = n_probe
            frac_immediate[k] = float((last == 0).mean())
        else:
            clear = good.all(axis=1)
            if not clear.any():
                continue
            end_d = D[pi[:, -1], pj[:, -1]]
            end_d = np.where(clear, end_d, np.inf)
            last = None
        best = int(np.argmin(end_d))
        if not np.isfinite(end_d[best]):
            continue
        d_min[k] = end_d[best]
        if hvec is not None:
            tied = np.where(end_d <= end_d[best] + tie_eps_nm)[0]
            n_tied[k] = tied.size
            if tied.size > 1:
                best = int(tied[np.argmax(dirs[tied] @ hvec[k])])
            turn[k] = float(np.degrees(np.arccos(
                np.clip(float(dirs[best] @ hvec[k]), -1.0, 1.0))))
            # The cheapest direction that does not require reversing: the sizing evidence
            # for the tie window. Where this sits far above `d_min`, no window narrow
            # enough to be called a tie can buy commitment -- the field genuinely prefers
            # the reversal, and the flicker is not a tie at all.
            fwd = np.where(dirs @ hvec[k] >= 0.0, end_d, np.inf)
            d_aligned[k] = float(fwd.min())
        d_sel[k] = end_d[best]
        if last is not None:
            last_idx[k] = int(last[best])
        out[k] = dirs[best]
        ok[k] = True
    if return_detail:
        return out, ok, dict(d_min=d_min, d_selected=d_sel, n_tied=n_tied,
                             turn_from_heading_deg=turn, d_best_forward=d_aligned,
                             branch=branch, offdomain_nm=offdomain_nm,
                             last_probe_index=last_idx, n_probe=n_probe_out,
                             frac_blocked_immediately=frac_immediate)
    return out, ok


def route_gradient(pts, field, step=None):
    """Steepest-descent direction of D at ``pts`` as a unit vector, and its validity.

    Central differences on the interpolated field (§3). The returned direction is the
    descent direction -- the way the reward is paying the aircraft to go.
    """
    pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    h = field["pitch"] if step is None else step
    ex = np.array([h, 0.0])
    ey = np.array([0.0, h])
    dx = (route_distance(pts + ex[None, :], field)
          - route_distance(pts - ex[None, :], field)) / (2 * h)
    dy = (route_distance(pts + ey[None, :], field)
          - route_distance(pts - ey[None, :], field)) / (2 * h)
    g = np.stack([-dx, -dy], axis=1)                 # descent = negative gradient
    n = np.linalg.norm(g, axis=1)
    ok = np.isfinite(n) & (n > GRAD_EPS)
    unit = np.zeros_like(g)
    unit[ok] = g[ok] / n[ok][:, None]
    return unit, ok
