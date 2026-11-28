"""Report figures for the geodesic shaping work.

Renders six figures from real dev-2024 scenarios, using the same visual language as
the episode gifs (`core/rendering.py`): sky-blue field, bright-green sector outline,
slate-grey filled restricted areas, amber mask hulls, white goal with capture ring,
black aircraft/track.

    python -m scripts.plot_geodesic_figures --out docs/competition/figures

Figures
    1  cost_field          the clearance cost multiplier over one scenario
    2  cost_to_route       cost field -> distance field -> descent route
    3  euclid_vs_geodesic  the pocket trap, under each potential, same start points
    4  flyability_floor    razor-gap routing with and without the clearance floor
    5  through_wall        where a point inside a mask hull looks up its distance to goal
    6  seam_bearing        the route-bearing feature at a hull seam, before and after

The reactive walker used in figures 3 and 4 is the same construction as the
followability check: from a point, score every candidate heading whose short probe
stays flyable by the potential at the probe endpoint, step, repeat. It has no turn
inertia and no traffic, so it is an illustration of the *potential's* shape, not a
simulation of the policy.
"""
import argparse
import math
import os
import sys
import types

import numpy as np

# ---------------------------------------------------------------- offline import guard
# `core.graded_grid` imports two pure-geometry helpers from `core.safety_filter`, which
# pulls in BlueSky and SB3. When those are unavailable (figure generation on a machine
# without the simulator), substitute the two functions verbatim so the field code is
# exercised unchanged.
try:  # pragma: no cover - environment dependent
    from core.safety_filter import _convex_halfplanes  # noqa: F401
except Exception:  # pragma: no cover
    _stub = types.ModuleType("core.safety_filter")

    def _convex_halfplanes(verts):
        verts = np.asarray(verts, dtype=np.float64)
        nxt = np.roll(verts, -1, axis=0)
        if np.sum(verts[:, 0] * nxt[:, 1] - nxt[:, 0] * verts[:, 1]) < 0:
            verts = verts[::-1].copy()
            nxt = np.roll(verts, -1, axis=0)
        edge = nxt - verts
        normals = np.stack([edge[:, 1], -edge[:, 0]], axis=1)
        norm = np.linalg.norm(normals, axis=1, keepdims=True)
        norm[norm < 1e-12] = 1.0
        normals = normals / norm
        return normals, np.einsum("ij,ij->i", normals, verts)

    def _points_in_polygon(pts, verts):
        pts = np.asarray(pts, dtype=np.float64)
        v1 = np.asarray(verts, dtype=np.float64)
        v2 = np.roll(v1, -1, axis=0)
        x, y = pts[:, 0][:, None], pts[:, 1][:, None]
        x1, y1 = v1[None, :, 0], v1[None, :, 1]
        x2, y2 = v2[None, :, 0], v2[None, :, 1]
        straddles = (y1 > y) != (y2 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            x_cross = (x2 - x1) * (y - y1) / (y2 - y1) + x1
        return ((straddles & (x < x_cross)).sum(axis=1) % 2) == 1

    _stub._convex_halfplanes = _convex_halfplanes
    _stub._points_in_polygon = _points_in_polygon
    import core  # noqa: F401
    sys.modules["core.safety_filter"] = _stub

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Polygon as MplPolygon
from shapely.geometry import Polygon

from core.scenario import ScenarioGenerator
from core import graded_grid as GG
from core.graded_grid import exact_clearance, clearance_multiplier, route_distance

# --------------------------------------------------------------- gif palette (0-1 RGB)
SKY_BLUE = (135 / 255, 206 / 255, 235 / 255)
BRIGHT_GREEN = (3 / 255, 252 / 255, 11 / 255)
SLATE_GRAY = (119 / 255, 136 / 255, 153 / 255)
LIGHT_GRAY = (155 / 255, 155 / 255, 155 / 255)
HULL_AMBER = (255 / 255, 191 / 255, 0 / 255)
CRIMSON = (220 / 255, 20 / 255, 60 / 255)
WHITE = (1.0, 1.0, 1.0)
BLACK = (0.0, 0.0, 0.0)

MASK_BUFFER_NM = 1.215
CAPTURE_NM = 5.0 / 1.852
CENTER = (52.0, 4.0)


def to_nm(lat, lon):
    return np.array([(lat - CENTER[0]) * 60.0,
                     (lon - CENTER[1]) * 60.0 * math.cos(math.radians(CENTER[0]))])


def _verts(x):
    return x if isinstance(x, (list, tuple, np.ndarray)) else x.vertices


def scenarios(indices, seed=2024):
    """Regenerate the dev scenario stream and return the requested episode indices."""
    gen = ScenarioGenerator(n_obstacles=5, n_intruders=10, agent_speed=150.0, center=CENTER)
    rng = np.random.default_rng(seed)
    want, out = set(indices), {}
    for ep in range(max(indices) + 1):
        sc = gen.generate(rng)
        if ep in want:
            out[ep] = sc
    return out


def geometry(sc):
    raw = [Polygon([to_nm(*v) for v in _verts(o)]) for o in sc.obstacles]
    mask_hulls = [p.buffer(MASK_BUFFER_NM, resolution=6).convex_hull for p in raw]
    sector = Polygon([to_nm(*v) for v in _verts(sc.sector)])
    sf = types.SimpleNamespace(_polys=[p.buffer(MASK_BUFFER_NM, resolution=6) for p in raw],
                               _sector=sector)
    start = to_nm(*sc.agents[0].start)
    goal = to_nm(*sc.agents[0].goal)
    return raw, mask_hulls, sector, sf, start, goal


# ------------------------------------------------------------------------ base drawing
def base_axes(ax, raw, hulls, sector, start, goal, *, hulls_on=True, title=None):
    ax.set_facecolor(SKY_BLUE)
    sx, sy = sector.exterior.xy
    ax.add_patch(MplPolygon(np.column_stack([sx, sy]), closed=True, fill=False,
                            edgecolor=BRIGHT_GREEN, linewidth=2.0, zorder=3))
    if hulls_on:
        for h in hulls:
            hx, hy = h.exterior.xy
            ax.add_patch(MplPolygon(np.column_stack([hx, hy]), closed=True, fill=False,
                                    edgecolor=HULL_AMBER, linewidth=1.1,
                                    linestyle="--", zorder=4))
    for p in raw:
        px, py = p.exterior.xy
        ax.add_patch(MplPolygon(np.column_stack([px, py]), closed=True,
                                facecolor=SLATE_GRAY, edgecolor=SLATE_GRAY, zorder=5))
    ax.add_patch(Circle(goal, CAPTURE_NM, fill=False, edgecolor=WHITE,
                        linewidth=2.0, zorder=6))
    ax.plot([goal[0]], [goal[1]], marker="o", ms=5, color=WHITE, zorder=7)
    ax.plot([start[0]], [start[1]], marker="s", ms=6, color=BLACK, zorder=7)
    minx, miny, maxx, maxy = sector.bounds
    pad = 4.0
    ax.set_xlim(minx - pad, maxx + pad)
    ax.set_ylim(miny - pad, maxy + pad)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=11, pad=6)


def field_grids(field, sector, n=420):
    minx, miny, maxx, maxy = sector.bounds
    xs = np.linspace(minx, maxx, n)
    ys = np.linspace(miny, maxy, n)
    X, Y = np.meshgrid(xs, ys)
    pts = np.column_stack([X.ravel(), Y.ravel()])
    return X, Y, pts, (minx, maxx, miny, maxy)


def flyable_mask(pts, raw, sector):
    from shapely import contains_xy
    ok = contains_xy(sector, pts[:, 0], pts[:, 1])
    for p in raw:
        ok &= ~contains_xy(p.buffer(MASK_BUFFER_NM, resolution=6).convex_hull,
                           pts[:, 0], pts[:, 1])
    return ok


def field_route(start, field):
    """The route the field itself prescribes: walk the Dijkstra predecessor tree.

    This is the grid-optimal path, not a reactive approximation of it, so it is the
    right object to draw when the question is what the *potential* recommends.
    """
    pred = field["predecessors"]
    ox, oy = field["origin"]
    h = field["pitch"]
    n_i, n_j = field["shape"]
    src = int(field["src_cell"])
    ci = int(round((start[0] - ox) / h))
    cj = int(round((start[1] - oy) / h))
    ci = int(np.clip(ci, 0, n_i - 1))
    cj = int(np.clip(cj, 0, n_j - 1))
    if not np.isfinite(field["D"][ci, cj]):
        return np.array([start]), False
    cur, pts, guard = ci * n_j + cj, [], 4 * n_i * n_j
    while cur != src and guard > 0:
        a, b = divmod(cur, n_j)
        pts.append([ox + a * h, oy + b * h])
        nxt = int(pred[cur])
        if nxt < 0:
            return np.array(pts), False
        cur = nxt
        guard -= 1
    a, b = divmod(src, n_j)
    pts.append([ox + a * h, oy + b * h])
    return np.array(pts), True


# ---------------------------------------------------------------------- reactive walk
def walk(p0, field, raw, sector, potential, *, probe_nm=2.4, step_nm=0.75,
         n_dirs=72, max_steps=700, goal=None, turn_limit_deg=45.0):
    """Greedy reactive descent under `potential`, restricted to mask-clear headings.

    Headings are limited to +-`turn_limit_deg` of the current one, matching the
    environment's per-decision heading authority. Without that limit the walker can
    reverse between consecutive steps and settle into a two-step cycle, which is an
    artefact of the illustration rather than a property of the potential.
    """
    from shapely import contains_xy
    hulls = [p.buffer(MASK_BUFFER_NM, resolution=6).convex_hull for p in raw]

    def clear(a, b, k=6):
        ts = np.linspace(0, 1, k)[:, None]
        q = a[None, :] + ts * (b - a)[None, :]
        if not contains_xy(sector, q[:, 0], q[:, 1]).all():
            return False
        for h in hulls:
            if contains_xy(h, q[:, 0], q[:, 1]).any():
                return False
        return True

    ang = np.linspace(0, 2 * np.pi, n_dirs, endpoint=False)
    dirs = np.stack([np.cos(ang), np.sin(ang)], axis=1)
    p = np.asarray(p0, dtype=float).copy()
    hdg = math.atan2(*(goal - p)[::-1]) if goal is not None else 0.0
    trace = [p.copy()]
    for _ in range(max_steps):
        if goal is not None and np.linalg.norm(p - goal) < CAPTURE_NM:
            return np.array(trace), True
        turn = np.abs((ang - hdg + np.pi) % (2 * np.pi) - np.pi)
        for lim in (math.radians(turn_limit_deg), np.pi):
            within = turn <= lim + 1e-9
            for probe in (probe_nm, 0.5 * probe_nm, 0.25 * probe_nm):
                ends = p[None, :] + probe * dirs
                ok = within & np.array([clear(p, e) if w else False
                                        for e, w in zip(ends, within)])
                if ok.any():
                    break
            if ok.any():
                break
        if not ok.any():
            break
        vals = np.full(len(dirs), np.inf)
        vals[ok] = potential(ends[ok])
        j = int(np.argmin(vals))
        if not np.isfinite(vals[j]):
            break
        hdg = ang[j]
        p = p + step_nm * dirs[j]
        trace.append(p.copy())
    return np.array(trace), False


# --------------------------------------------------------------------------- figure 1
def fig_cost_field(sc, path):
    """Full sector plus a zoom on the tightest passage.

    At sector scale the elevated-cost band is a hairline, which is itself the point:
    the cost field is 1.0 almost everywhere and only bites at pinch points. The inset
    is where it does anything.
    """
    raw, hulls, sector, sf, start, goal = geometry(sc)
    field = GG.build_graded_field(sf, goal, c_floor=0.0, with_predecessors=True)
    X, Y, pts, ext = field_grids(field, sector, n=520)
    c = exact_clearance(pts, field)
    m = clearance_multiplier(c)
    ok = flyable_mask(pts, raw, sector)
    M = np.where(ok, m, np.nan).reshape(X.shape)

    # Centre the inset on the tightest point of the route the field actually prescribes,
    # so the zoom shows a passage the aircraft would fly rather than an arbitrary corner.
    route, _ = field_route(start, field)
    if len(route) > 2:
        tight = route[int(np.argmin(exact_clearance(route, field)))]
    else:
        inner = ok & (c > 0.02)
        tight = pts[inner][np.argmax(m[inner])]
    half = 7.0

    cmap = LinearSegmentedColormap.from_list(
        "cost", [(0.86, 0.93, 0.98), (0.99, 0.85, 0.55), (0.85, 0.30, 0.20)])
    fig, axes = plt.subplots(1, 3, figsize=(17.4, 5.9), dpi=170)

    base_axes(axes[0], raw, hulls, sector, start, goal, title="whole sector")
    im = axes[0].imshow(M, origin="lower", extent=ext, cmap=cmap, vmin=1.0, vmax=2.0,
                        alpha=0.95, zorder=2, interpolation="bilinear")
    axes[0].add_patch(plt.Rectangle((tight[0] - half, tight[1] - half), 2 * half, 2 * half,
                                    fill=False, edgecolor=CRIMSON, linewidth=1.6, zorder=9))

    base_axes(axes[1], raw, hulls, sector, start, goal, title="tightest passage on the route")
    axes[1].imshow(M, origin="lower", extent=ext, cmap=cmap, vmin=1.0, vmax=2.0,
                   alpha=0.95, zorder=2, interpolation="bilinear")
    cs = axes[1].contour(X, Y, M, levels=[1.05, 1.2, 1.4, 1.7], colors="white",
                         linewidths=0.8, zorder=6)
    axes[1].clabel(cs, fmt="%.2f", fontsize=8)
    if len(route) > 2:
        axes[1].plot(route[:, 0], route[:, 1], color=BLACK, linewidth=2.0, zorder=8)
    axes[1].set_xlim(tight[0] - half, tight[0] + half)
    axes[1].set_ylim(tight[1] - half, tight[1] + half)
    for s in axes[1].spines.values():
        s.set_visible(True)
        s.set_edgecolor(CRIMSON)
        s.set_linewidth(1.6)

    # Third panel: the same zoom as the *solver* samples it. The cost function is
    # continuous, but Dijkstra only ever evaluates it at cell centres and integrates each
    # edge as the mean of its two endpoints. With a 1.2 NM cost band and a 0.75 NM pitch
    # that is about two samples across the whole feature.
    base_axes(axes[2], raw, hulls, sector, start, goal,
              title="as the solver samples it")
    ox, oy = field["origin"]
    h = field["pitch"]
    n_i, n_j = field["shape"]
    ii = np.arange(n_i)
    jj = np.arange(n_j)
    cx = ox + ii * h
    cy = oy + jj * h
    sel_i = (cx > tight[0] - half - h) & (cx < tight[0] + half + h)
    sel_j = (cy > tight[1] - half - h) & (cy < tight[1] + half + h)
    cell_pts = np.array([[a, b] for a in cx[sel_i] for b in cy[sel_j]])
    cell_m = clearance_multiplier(exact_clearance(cell_pts, field))
    cell_fly = field["flyable"][np.ix_(sel_i, sel_j)].ravel()
    for (a, b), mv, fl in zip(cell_pts, cell_m, cell_fly):
        if not fl:
            continue
        axes[2].add_patch(plt.Rectangle((a - h / 2, b - h / 2), h, h,
                                        facecolor=cmap((mv - 1.0) / 1.0),
                                        edgecolor="white", linewidth=0.4, zorder=2))
    if len(route) > 2:
        axes[2].plot(route[:, 0], route[:, 1], color=BLACK, linewidth=2.0, zorder=8)
    axes[2].set_xlim(tight[0] - half, tight[0] + half)
    axes[2].set_ylim(tight[1] - half, tight[1] + half)
    axes[2].set_xlabel(f"{h:.2f} NM cells across a 1.2 NM cost band", fontsize=10)
    for s in axes[2].spines.values():
        s.set_visible(True)
        s.set_edgecolor(CRIMSON)
        s.set_linewidth(1.6)

    cb = fig.colorbar(im, ax=axes, fraction=0.022, pad=0.02)
    cb.set_label("cost per nautical mile flown", fontsize=10)
    cb.set_ticks([1.0, 1.25, 1.5, 1.75, 2.0])
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- figure 2
def fig_cost_to_route(sc, path):
    raw, hulls, sector, sf, start, goal = geometry(sc)
    field = GG.build_graded_field(sf, goal, c_floor=0.5, with_predecessors=True)
    X, Y, pts, ext = field_grids(field, sector, n=360)
    ok = flyable_mask(pts, raw, sector)
    cost = np.where(ok, clearance_multiplier(exact_clearance(pts, field)),
                    np.nan).reshape(X.shape)
    D = np.where(ok, route_distance(pts, field), np.nan).reshape(X.shape)

    cmap_cost = LinearSegmentedColormap.from_list(
        "cost", [(0.86, 0.93, 0.98), (0.99, 0.85, 0.55), (0.85, 0.30, 0.20)])
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.4), dpi=170)

    base_axes(axes[0], raw, hulls, sector, start, goal, title="cost per mile")
    axes[0].imshow(cost, origin="lower", extent=ext, cmap=cmap_cost, vmin=1.0, vmax=2.0,
                   alpha=0.92, zorder=2, interpolation="bilinear")

    base_axes(axes[1], raw, hulls, sector, start, goal,
              title="distance to goal through feasible space")
    axes[1].imshow(D, origin="lower", extent=ext, cmap="viridis", alpha=0.85, zorder=2,
                   interpolation="bilinear")
    lv = np.nanpercentile(D, np.linspace(2, 98, 16))
    axes[1].contour(X, Y, D, levels=np.unique(lv), colors="white", linewidths=0.6,
                    alpha=0.75, zorder=3)

    base_axes(axes[2], raw, hulls, sector, start, goal,
              title="route the reward pays for")
    axes[2].contour(X, Y, D, levels=np.unique(lv), colors="white", linewidths=0.6,
                    alpha=0.55, zorder=2)
    tr, _ = field_route(start, field)
    axes[2].plot(tr[:, 0], tr[:, 1], color=BLACK, linewidth=2.2, zorder=8)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- figure 3
def fig_euclid_vs_geodesic(sc, path, n_starts=5):
    raw, hulls, sector, sf, start, goal = geometry(sc)
    field = GG.build_graded_field(sf, goal, c_floor=0.5)
    X, Y, pts, ext = field_grids(field, sector, n=360)
    ok = flyable_mask(pts, raw, sector)
    E = np.where(ok, np.linalg.norm(pts - goal[None, :], axis=1), np.nan).reshape(X.shape)
    D = np.where(ok, route_distance(pts, field), np.nan).reshape(X.shape)

    rng = np.random.default_rng(7)
    cand = pts[ok]
    far = cand[np.linalg.norm(cand - goal[None, :], axis=1) > 30.0]
    starts = [start] + list(far[rng.choice(len(far), n_starts - 1, replace=False)])

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.6), dpi=170)
    for ax, F, name, pot in (
            (axes[0], E, "euclidean potential", lambda q: np.linalg.norm(q - goal[None, :], axis=1)),
            (axes[1], D, "geodesic potential", lambda q: route_distance(q, field))):
        base_axes(ax, raw, hulls, sector, start, goal, title=name)
        lv = np.unique(np.nanpercentile(F, np.linspace(2, 98, 18)))
        ax.contourf(X, Y, F, levels=lv, cmap="viridis", alpha=0.55, zorder=2)
        ax.contour(X, Y, F, levels=lv, colors="white", linewidths=0.5, alpha=0.6, zorder=3)
        n_ok = 0
        for s in starts:
            tr, reached = walk(s, field, raw, sector, pot, goal=goal)
            n_ok += int(reached)
            ax.plot(tr[:, 0], tr[:, 1], color=BLACK if reached else CRIMSON,
                    linewidth=1.8, zorder=8, alpha=0.95)
            ax.plot([tr[0, 0]], [tr[0, 1]], marker="s", ms=4, color=BLACK, zorder=9)
        ax.set_xlabel(f"{n_ok}/{len(starts)} descents reach the goal", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- figure 4
def fig_flyability_floor(sc, path):
    """The route the field prescribes, with and without the floor.

    Routes come from the Dijkstra predecessor tree, so this shows what the potential
    recommends rather than what a particular follower does with it.
    """
    raw, hulls, sector, sf, start, goal = geometry(sc)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.9), dpi=170)
    for ax, floor, name in ((axes[0], 0.0, "no clearance floor"),
                            (axes[1], 0.5, "with clearance floor")):
        field = GG.build_graded_field(sf, goal, c_floor=floor, with_predecessors=True)
        X, Y, pts, ext = field_grids(field, sector, n=340)
        ok = flyable_mask(pts, raw, sector)
        D = np.where(ok, route_distance(pts, field), np.nan).reshape(X.shape)
        base_axes(ax, raw, hulls, sector, start, goal, title=name)
        lv = np.unique(np.nanpercentile(D, np.linspace(2, 98, 16)))
        ax.contour(X, Y, D, levels=lv, colors="white", linewidths=0.55, alpha=0.55, zorder=2)
        tr, ok_route = field_route(start, field)
        if len(tr) > 1:
            ax.plot(tr[:, 0], tr[:, 1], color=BLACK if ok_route else CRIMSON,
                    linewidth=2.2, zorder=8)
            clr = exact_clearance(tr, field)
            j = int(np.argmin(clr))
            ax.plot([tr[j, 0]], [tr[j, 1]], marker="o", ms=9, mfc="none",
                    mec=CRIMSON, mew=2.0, zorder=9)
            length = float(np.sum(np.linalg.norm(np.diff(tr, axis=0), axis=1)))
            ax.set_xlabel(f"route {length:.0f} NM   ·   tightest point {clr.min():.2f} NM",
                          fontsize=10)
        else:
            ax.set_xlabel("start disconnected from goal at this clearance", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- figure 5
def _through_wall_D(q, field, stride=3):
    """The broken query, in grid form: nearest admissible cell by (distance + its D),
    with no check that the straight line to it is unobstructed.

    This is what the original visibility-graph fallback computed when no node was visible
    from the query point: a minimum over *all* nodes, so the distance is measured straight
    through obstacles. Reproduced here because the defect is a property of the rule, not of
    the data structure it was first written in.
    """
    ij = np.argwhere(field["flyable"] & np.isfinite(field["D"]))[::stride]
    ox, oy = field["origin"]
    h = field["pitch"]
    cell = np.stack([ox + ij[:, 0] * h, oy + ij[:, 1] * h], axis=1)
    val = field["D"][ij[:, 0], ij[:, 1]]
    out = np.empty(len(q))
    for lo in range(0, len(q), 400):
        hi = min(lo + 400, len(q))
        d = np.linalg.norm(cell[None, :, :] - q[lo:hi, None, :], axis=2)
        out[lo:hi] = (d + val[None, :]).min(axis=1)
    return out


def _band_and_frame(raw, hulls, sector, pad=3.0):
    """The off-domain band: inside a mask hull, outside the solid obstacle, in sector.

    This is the only part of a hull's interior an aircraft can legally occupy, so it is
    the only part where the fallback rule has to return something usable.
    """
    hull = max(hulls, key=lambda p: p.area)
    minx, miny, maxx, maxy = hull.bounds
    cx, cy = 0.5 * (minx + maxx), 0.5 * (miny + maxy)
    half = 0.5 * max(maxx - minx, maxy - miny) + pad
    return hull, (cx, cy), half


def _classify(q, raw, hulls, sector):
    from shapely import contains_xy
    solid = np.zeros(len(q), dtype=bool)
    for p in raw:
        solid |= contains_xy(p, q[:, 0], q[:, 1])
    inhull = np.zeros(len(q), dtype=bool)
    for hp in hulls:
        inhull |= contains_xy(hp, q[:, 0], q[:, 1])
    insec = contains_xy(sector, q[:, 0], q[:, 1])
    band = inhull & ~solid & insec          # legally flyable, outside the routing domain
    domain = ~inhull & insec                # legally flyable, inside the routing domain
    return solid, band, domain


def _witness(q, field, mode, stride=1):
    """Which flyable cell the query resolves to, under each rule.

    ``mode="wall"``  argmin over cells of (euclidean distance + that cell's D) with no
                    obstruction test — the original fallback. Going straight through an
                    obstacle is short, so the winning cell is often on the far side.
    ``mode="near"``  argmin over cells of euclidean distance alone, then take its D — the
                    deployed rule: project to the nearest flyable point, then query there.
    """
    ij = np.argwhere(field["flyable"] & np.isfinite(field["D"]))[::stride]
    ox, oy = field["origin"]
    h = field["pitch"]
    cell = np.stack([ox + ij[:, 0] * h, oy + ij[:, 1] * h], axis=1)
    val = field["D"][ij[:, 0], ij[:, 1]]
    win = np.empty((len(q), 2))
    out = np.empty(len(q))
    for lo in range(0, len(q), 400):
        hi = min(lo + 400, len(q))
        d = np.linalg.norm(cell[None, :, :] - q[lo:hi, None, :], axis=2)
        score = d + val[None, :] if mode == "wall" else d
        k = score.argmin(axis=1)
        win[lo:hi] = cell[k]
        out[lo:hi] = val[k] + d[np.arange(hi - lo), k]
    return win, out


def _crosses_solid(a, b, raw, n=40):
    from shapely import contains_xy
    t = np.linspace(0.02, 0.98, n)[None, :, None]
    seg = a[:, None, :] + t * (b - a)[:, None, :]
    flat = seg.reshape(-1, 2)
    hit = np.zeros(len(flat), dtype=bool)
    for p in raw:
        hit |= contains_xy(p, flat[:, 0], flat[:, 1])
    return hit.reshape(len(a), n).any(axis=1)


def fig_through_wall(sc, path):
    """What a query point inside the band resolves to, under the two fallback rules."""
    raw, hulls, sector, sf, start, goal = geometry(sc)
    field = GG.build_graded_field(sf, goal, c_floor=0.5)
    hull, (cx, cy), half = _band_and_frame(raw, hulls, sector)

    n = 300
    xs = np.linspace(cx - half, cx + half, n)
    ys = np.linspace(cy - half, cy + half, n)
    X, Y = np.meshgrid(xs, ys)
    grid = np.column_stack([X.ravel(), Y.ravel()])
    solid, band, domain = _classify(grid, raw, hulls, sector)
    show = (band | domain).reshape(X.shape)

    base = np.asarray(route_distance(grid, field), dtype=float).reshape(X.shape)

    # Sparse band sample for the witness rays.
    m = 46
    bx = np.linspace(cx - half, cx + half, m)
    by = np.linspace(cy - half, cy + half, m)
    BX, BY = np.meshgrid(bx, by)
    cand = np.column_stack([BX.ravel(), BY.ravel()])
    _, cb, _ = _classify(cand, raw, hulls, sector)
    q = cand[cb]

    rules = (("through-wall fallback", "wall"), ("project, then query", "near"))
    vals = {}
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 6.2), dpi=170)
    for ax, (name, mode) in zip(axes, rules):
        base_axes(ax, raw, hulls, sector, start, goal, title=name)
        M = np.where(show, base, np.nan)
        lv = np.unique(np.nanpercentile(M, np.linspace(1, 99, 22)))
        ax.contourf(X, Y, M, levels=lv, cmap="viridis", alpha=0.55, zorder=2)
        win, val = _witness(q, field, mode)
        bad = _crosses_solid(q, win, raw)
        for pt, w, isbad in zip(q, win, bad):
            ax.plot([pt[0], w[0]], [pt[1], w[1]],
                    color=CRIMSON if isbad else BLACK,
                    linewidth=1.3 if isbad else 0.8,
                    alpha=0.95 if isbad else 0.6, zorder=9 if isbad else 8)
        ax.plot(q[:, 0], q[:, 1], linestyle="none", marker="o", ms=1.8,
                color=BLACK, zorder=10)
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy - half, cy + half)
        ax.set_xlabel(f"{int(bad.sum())} of {len(q)} band points resolve through solid "
                      f"geometry", fontsize=10)
        vals[mode] = val
    err = float(np.median(np.abs(vals["wall"] - vals["near"])))
    fig.tight_layout()
    fig.subplots_adjust(top=0.90, bottom=0.075)
    fig.suptitle(f"median disagreement in the reported distance to goal: {err:.1f} NM",
                 fontsize=10, y=0.965)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- figure 6
def fig_seam_bearing(sc, path):
    """The route-bearing feature near a hull, before and after the never-empty fix.

    Both panels call the deployed estimator; the only difference is its ``never_empty``
    switch, which is the whole of the change. Points where the straight line to the goal is
    already clear are dropped, because there the environment snaps to the goal bearing and
    never runs the estimator at all.

    Crimson marks a degenerate return: no candidate direction survived the admission test,
    the estimator reported failure, and the environment substituted the goal bearing --
    which is exactly the direction the obstacle is blocking.
    """
    raw, hulls, sector, sf, start, goal = geometry(sc)
    field = GG.build_graded_field(sf, goal, c_floor=0.5)
    hull, (cx, cy), half = _band_and_frame(raw, hulls, sector)

    n = 34
    xs = np.linspace(cx - half, cx + half, n)
    ys = np.linspace(cy - half, cy + half, n)
    X, Y = np.meshgrid(xs, ys)
    qq = np.column_stack([X.ravel(), Y.ravel()])
    solid, band, domain = _classify(qq, raw, hulls, sector)
    q = qq[band | domain]
    snap = np.array([GG.line_is_open(pt, field) for pt in q])
    q = q[~snap]

    gdir = field["goal"][None, :] - q
    gdir = gdir / np.linalg.norm(gdir, axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 6.2), dpi=170)
    for ax, flag, name in ((axes[0], False, "all-or-nothing admission"),
                           (axes[1], True, "furthest-clear-point scoring")):
        base_axes(ax, raw, hulls, sector, start, goal, title=name)
        d, ok = GG.route_bearing(q, field, never_empty=flag)
        d = np.asarray(d, dtype=float).reshape(-1, 2)
        ok = np.asarray(ok, dtype=bool)
        shown = np.where(ok[:, None], d, gdir)   # what the observation actually carried
        ax.quiver(q[ok, 0], q[ok, 1], shown[ok, 0], shown[ok, 1], color=BLACK,
                  scale=32, width=0.0045, alpha=0.85, zorder=8)
        if (~ok).any():
            ax.quiver(q[~ok, 0], q[~ok, 1], shown[~ok, 0], shown[~ok, 1], color=CRIMSON,
                      scale=24, width=0.009, zorder=9)
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy - half, cy + half)
        ax.set_xlabel(f"{int((~ok).sum())} of {len(q)} points fall back to the goal "
                      f"bearing", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/competition/figures")
    ap.add_argument("--scenario", type=int, default=0)
    ap.add_argument("--pocket", type=int, default=88)
    ap.add_argument("--razor", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    eps = sorted({args.scenario, args.pocket, args.razor})
    sc = scenarios(eps)

    fig_cost_field(sc[args.scenario], os.path.join(args.out, "fig1_cost_field.png"))
    print("fig1 written")
    fig_cost_to_route(sc[args.scenario], os.path.join(args.out, "fig2_cost_to_route.png"))
    print("fig2 written")
    fig_euclid_vs_geodesic(sc[args.pocket], os.path.join(args.out, "fig3_euclid_vs_geodesic.png"))
    print("fig3 written")
    fig_flyability_floor(sc[args.razor], os.path.join(args.out, "fig4_flyability_floor.png"))
    print("fig4 written")
    fig_through_wall(sc[args.pocket], os.path.join(args.out, "fig5_through_wall.png"))
    print("fig5 written")
    fig_seam_bearing(sc[args.pocket], os.path.join(args.out, "fig6_seam_bearing.png"))
    print("fig6 written")


if __name__ == "__main__":
    main()
