"""
W3 (``IMPROVEMENT_PLAN.md``): a thin safety shield on static geometry.

``SafetyFilter`` projects a commanded heading away from obstacles/the sector
boundary when the straight-line path over the next ``tau_s`` seconds would
enter one. It never touches speed, never reacts to traffic, and never
overrides a clear heading -- a thin geometric projection, not a policy.
Obstacle/sector polygons are static for the whole episode (``CLAUDE.md``'s
throughput note), so they are buffered once per ``reset()``, not every step.

**Overlap clusters, and the hull is the hazard.** Obstacles that overlap
(common once buffered by ``margin_nm``) are grouped into connected components
once per ``reset()``, each with its exact union (via ``shapely.ops.unary_union``
-- a real polygon-boolean union, not worth hand-rolling: GEOS underneath
already handles the edge/intersection-vertex bookkeeping and the degenerate
cases -- shared edges, collinear points -- correctly) and that union's convex
hull, precomputed and cached rather than recomputed per step.

Every safety-critical check below (containment, path-blocking, the escape
heading's nearest-point target) tests against each cluster's **convex hull**,
not the raw individual polygons or even the exact concave union. Earlier
versions used the hull only to pick a *direction* while still testing true
containment against the raw polygons -- which left the concave notch between
a cluster's hull and its actual (concave) boundary as fair game: genuinely
clear airspace, so the shield had no reason to avoid it, and a policy cutting
through a narrow notch could still clip the true polygon at its tip, right
where the geometry is least forgiving. Visually this showed up as the
aircraft crossing straight through the dashed hull outline. Treating the
whole hull as the hazard costs some flight efficiency in wide concave
notches (real clear airspace now off-limits) but makes entry into the true
polygon structurally impossible short of a turn-rate overshoot inside one
decision step, which ``margin_nm`` already sizes for.

Four cases, tried in order:

1. **Hold.** A previous escape call committed to a heading for
   ``escape_persist_steps`` further decision steps (see below); if still in
   force and still ``_path_clear``, keep flying it and ignore the candidate
   entirely.
2. **Escape.** Own position is already inside one or more cluster hulls. The
   whole-path-clear test below is structurally guaranteed to fail from an
   interior start point -- a line segment rooted inside a polygon intersects
   it regardless of direction, so every candidate heading would read
   "blocked" and the filter would silently pass the raw heading through
   unfiltered exactly when protection matters most (Task 6's buffer-trap
   diagnosis: 100% of shield restricted-area entries traced to this). Steer
   toward the nearest point on the containing cluster's hull boundary
   instead of running the normal test, blended with a goal-biased tangential
   ("wall-following") component from that same hull. A pure radial escape
   has no memory of which way it was already drifting: repeated
   escape/re-approach cycles can lock into near-zero net lateral progress
   (confirmed via episode-66's angular-drift trace -- monotonicity ratio
   ~0.09, almost pure oscillation, over a 261-step window -- against ~0.66
   for a trajectory that walked around to a clear edge). The tangential
   component gives each escape call a consistent lateral direction to drift.
   Once triggered, the resulting heading is held for ``escape_persist_steps``
   further steps rather than handed back the instant the aircraft clears the
   hull -- traced evidence (episode 70) showed the policy isn't fighting the
   shield step-by-step, it flies cleanly for a further ~7-8 steps (~70-80s)
   after an escape and then wanders back into the same obstacle on its own,
   well within the shield's single-step "just barely outside the buffer"
   clearance.
3. **Goal-biased tangent routing.** The candidate heading is blocked by one
   or more obstacles. Rather than a blind alternating +-probe_step_deg probe,
   compute the two tangent headings around each *distinct blocking cluster's*
   hull (not each individual polygon -- a blocked candidate can be blocked by
   two overlapping obstacles at once, and a tangent computed around only one
   of them can clip straight into the other) and take whichever side gives
   the shorter own -> tangent -> goal path.
4. **Fallback probe.** If tangent routing doesn't clear (e.g. a third,
   non-overlapping obstacle blocks the tangent line), fall back to the
   original alternating +-probe_step_deg search, then finally pass the
   candidate through unchanged if nothing in range is clear.
"""
import numpy as np
from shapely.geometry import Polygon, LineString, Point
from shapely.ops import nearest_points, unary_union

from bluesky_gym.envs.common import functions as fn

NM2M = 1852.0


def _bound_angle(angle_deg):
    return ((angle_deg + 180) % 360) - 180


def _bearing_deg(from_nm, to_nm):
    d = to_nm - from_nm
    return np.degrees(np.arctan2(d[1], d[0]))


def _blend_headings(hdg_a_deg, hdg_b_deg, weight_b):
    """Circular blend of two headings (unit-vector weighted sum, not a linear
    average of the angles, which breaks across the +-180 wrap)."""
    va = np.array([np.cos(np.deg2rad(hdg_a_deg)), np.sin(np.deg2rad(hdg_a_deg))])
    vb = np.array([np.cos(np.deg2rad(hdg_b_deg)), np.sin(np.deg2rad(hdg_b_deg))])
    v = (1.0 - weight_b) * va + weight_b * vb
    if np.linalg.norm(v) < 1e-9:
        return hdg_a_deg  # exactly opposite headings -- degenerate, fall back to a
    return float(np.degrees(np.arctan2(v[1], v[0])))


def _compute_clusters(polys):
    """Group polygons into connected components by pairwise overlap. Returns
    a list of dicts (``members`` -- indices into ``polys``, ``union``,
    ``hull``) and a parallel ``poly_to_cluster`` index list. If two polygons
    both contain the same point they must overlap at that point, so any set
    of currently-containing polygons is always a subset of exactly one
    cluster -- callers don't need to re-derive membership per call."""
    n = len(polys)
    adj = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if polys[i].intersects(polys[j]):
                adj[i].append(j)
                adj[j].append(i)

    visited = [False] * n
    clusters = []
    poly_to_cluster = [None] * n
    for i in range(n):
        if visited[i]:
            continue
        stack, members = [i], []
        visited[i] = True
        while stack:
            u = stack.pop()
            members.append(u)
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    stack.append(v)
        member_polys = [polys[m] for m in members]
        union = unary_union(member_polys) if len(member_polys) > 1 else member_polys[0]
        cluster_id = len(clusters)
        clusters.append(dict(members=members, union=union, hull=union.convex_hull))
        for m in members:
            poly_to_cluster[m] = cluster_id
    return clusters, poly_to_cluster


class SafetyFilter:
    """Projects a candidate heading away from static hazards within a lookahead window.

    Parameters
    ----------
    tau_s : float
        Lookahead horizon in seconds -- the straight-line distance checked
        ahead is ``speed * tau_s``.
    margin_nm : float
        Extra clearance buffered onto every obstacle polygon. Size this to at
        least the worst-case per-decision travel distance (``speed *
        action_frequency``, converted to NM) -- a margin thinner than one
        decision step lets the aircraft cross from "outside, filter reacting
        normally" to "already past the buffer" in a single unobserved step.
        ``CompetitionEnvShield`` auto-sizes this from the env's own
        ``ac_spd``/``action_frequency`` unless overridden.
    probe_step_deg, max_probe_deg : float
        Fallback alternating-probe range, used only if tangent routing fails
        to find a clear heading (case 4 above).
    tangent_epsilon_deg : float
        Extra outward nudge applied to a tangent heading so it clears the
        buffered boundary with margin rather than grazing exactly along it.
    wall_follow_weight : float
        How much of the escape heading (case 2) comes from the goal-biased
        tangential direction vs. the pure radial nearest-point direction --
        0.0 is the old purely-radial escape, 1.0 is pure tangent (no
        guaranteed net clearance). 0.5 is a first-pass, untuned midpoint;
        see the module docstring for why the radial-only escape needed this.
    escape_persist_steps : int
        Once the escape branch fires, keep committing to that same escape
        heading for this many additional decision steps -- ignoring the
        policy's candidate entirely -- instead of handing control back the
        moment the aircraft clears the hull. 0 disables (the old
        immediate-handback behavior). Broken early if the held heading stops
        being ``_path_clear`` (e.g. it would fly into a different hazard).
    """

    def __init__(self, tau_s=30.0, margin_nm=1.0, probe_step_deg=5.0, max_probe_deg=90.0,
                 tangent_epsilon_deg=2.0, wall_follow_weight=0.5, escape_persist_steps=0):
        self.tau_s = tau_s
        self.margin_nm = margin_nm
        self.probe_step_deg = probe_step_deg
        self.max_probe_deg = max_probe_deg
        self.tangent_epsilon_deg = tangent_epsilon_deg
        self.wall_follow_weight = wall_follow_weight
        self.escape_persist_steps = escape_persist_steps
        self._polys = []
        self._clusters = []
        self._poly_to_cluster = []
        self._sector = None
        self._center = None
        self._goal_nm = None
        self._hold_hdg = None
        self._hold_remaining = 0
        # Which of the four cases the last filter_heading call took. Diagnostic
        # only -- nothing in the filter reads it -- but the distinction matters
        # downstream: on a "hold" step the returned heading was computed at an
        # earlier step from an earlier position, so it is not a function of the
        # current state. Anything learning from the executed action (the WS-B
        # replay-buffer relabel) needs to be able to count those separately.
        self.last_branch = "none"

    def reset(self, scenario):
        center = np.array(scenario.center)
        self._center = center
        self._polys = [
            Polygon([fn.latlong_to_nm(center, np.array(v)) for v in obs.vertices])
            .buffer(self.margin_nm)
            for obs in scenario.obstacles
        ]
        self._clusters, self._poly_to_cluster = _compute_clusters(self._polys)
        self._sector = Polygon([fn.latlong_to_nm(center, np.array(v)) for v in scenario.sector])
        self._goal_nm = fn.latlong_to_nm(center, np.array(scenario.agents[0].goal))
        self._hold_hdg = None
        self._hold_remaining = 0
        self.last_branch = "none"

    def _far_point(self, own_nm, hdg_deg, dist_nm):
        return own_nm + dist_nm * np.array(
            [np.cos(np.deg2rad(hdg_deg)), np.sin(np.deg2rad(hdg_deg))])

    def _path_clear(self, own_nm, hdg_deg, dist_nm):
        """A candidate path is clear only if it stays inside the sector and
        never touches any cluster's convex hull -- the hull, not the raw
        polygons (see module docstring: the concave notch between a hull and
        its true boundary is genuinely clear airspace, but leaving it fair
        game let the aircraft clip the true polygon at the notch's tip)."""
        p1 = self._far_point(own_nm, hdg_deg, dist_nm)
        if not self._sector.contains(Point(p1)):
            return False
        seg = LineString([tuple(own_nm), tuple(p1)])
        return not any(seg.intersects(cluster["hull"]) for cluster in self._clusters)

    def _escape_heading(self, own_nm, cluster):
        """Heading through the nearest point on the cluster's hull boundary
        -- the shortest path out, not away from it (which can point deeper
        into the shape toward the far side when off-center) -- blended with
        a goal-biased tangential direction from that same hull so repeated
        calls drift laterally instead of bouncing in place (see module
        docstring).

        The blend is validated before being returned: a first pass at full
        ``wall_follow_weight`` (no validation) measured a 8x increase in
        scored restricted-area time on a no-retrain re-eval -- the blended
        heading can point back through part of the hazard that the
        pure-radial direction would have cleared, since nothing checked it.
        Here a short probe ahead is required to actually clear every current
        cluster hull before a blended heading is accepted; if it doesn't,
        the tangential weight is ground down step by step until it does,
        with the pure-radial heading (weight 0) as the guaranteed-safe floor
        -- pure radial always clears by construction, since the probe
        distance is sized from the same nearest-boundary-point measurement
        the radial heading targets."""
        hull = cluster["hull"]
        nearest_on_hull, _ = nearest_points(hull.boundary, Point(own_nm))
        out = np.array([nearest_on_hull.x, nearest_on_hull.y]) - own_nm
        out_dist = np.linalg.norm(out)
        if out_dist < 1e-9:
            out = np.array([1.0, 0.0])  # degenerate: own position exactly on the boundary
            out_dist = 1.0
        radial_hdg = float(np.degrees(np.arctan2(out[1], out[0])))

        tangent_hdg = self._goal_biased_tangent_heading(own_nm, hull)
        if tangent_hdg is None or self.wall_follow_weight <= 0.0:
            return radial_hdg

        probe_dist = out_dist * 1.2 + 0.1  # overshoot past the boundary, not graze it
        for weight in np.linspace(self.wall_follow_weight, 0.0, num=6):
            hdg = _blend_headings(radial_hdg, tangent_hdg, weight) if weight > 0 else radial_hdg
            probe_pt = Point(self._far_point(own_nm, hdg, probe_dist))
            if not any(c["hull"].contains(probe_pt) for c in self._clusters):
                return hdg
        return radial_hdg  # unreachable in practice -- weight=0 always clears

    def _goal_biased_tangent_heading(self, own_nm, hull):
        """The tangent heading (of the two, one per side) around ``hull`` (a
        precomputed convex hull -- see module docstring for why the tangent
        algorithm requires convexity to be valid at all) whose
        own -> tangent -> goal path is shorter, nudged an extra
        ``tangent_epsilon_deg`` outward so it clears the buffer rather than
        grazing it."""
        coords = np.array(hull.exterior.coords[:-1])  # drop the repeated closing vertex
        centroid = np.array(hull.centroid.coords[0])
        centroid_brg = _bearing_deg(own_nm, centroid)
        rel_bearings = np.array([_bound_angle(_bearing_deg(own_nm, c) - centroid_brg)
                                  for c in coords])
        tangent_points = [coords[np.argmin(rel_bearings)], coords[np.argmax(rel_bearings)]]

        best_hdg, best_len = None, np.inf
        for t, side in zip(tangent_points, (-1.0, 1.0)):
            total = np.linalg.norm(t - own_nm) + np.linalg.norm(self._goal_nm - t)
            if total < best_len:
                best_len = total
                best_hdg = _bound_angle(_bearing_deg(own_nm, t) + side * self.tangent_epsilon_deg)
        return best_hdg

    def filter_heading(self, own_lat, own_lon, speed_ms, cand_hdg_deg):
        own_nm = fn.latlong_to_nm(self._center, np.array([own_lat, own_lon]))
        dist_nm = max(speed_ms, 1.0) * self.tau_s / NM2M
        own_pt = Point(own_nm)

        if self._hold_remaining > 0 and self._path_clear(own_nm, self._hold_hdg, dist_nm):
            self._hold_remaining -= 1
            self.last_branch = "hold"
            return self._hold_hdg
        self._hold_remaining = 0  # hold expired, or the held heading stopped being safe

        containing_cluster = next(
            (cluster for cluster in self._clusters if cluster["hull"].contains(own_pt)), None)
        if containing_cluster is not None:
            hdg = self._escape_heading(own_nm, containing_cluster)
            self._hold_hdg = hdg
            self._hold_remaining = self.escape_persist_steps
            self.last_branch = "escape"
            return hdg

        if self._path_clear(own_nm, cand_hdg_deg, dist_nm):
            self.last_branch = "clear"
            return cand_hdg_deg

        cand_far = self._far_point(own_nm, cand_hdg_deg, dist_nm)
        cand_seg = LineString([tuple(own_nm), tuple(cand_far)])
        blocking_clusters = [c for c in self._clusters if cand_seg.intersects(c["hull"])]
        for cluster in blocking_clusters:
            hdg = self._goal_biased_tangent_heading(own_nm, cluster["hull"])
            if hdg is not None and self._path_clear(own_nm, hdg, dist_nm):
                self.last_branch = "tangent"
                return hdg

        delta = self.probe_step_deg
        while delta <= self.max_probe_deg + 1e-9:
            for sign in (1, -1):
                probe = _bound_angle(cand_hdg_deg + sign * delta)
                if self._path_clear(own_nm, probe, dist_nm):
                    self.last_branch = "probe"
                    return probe
            delta += self.probe_step_deg
        # No clear heading found nearby -- pass through unchanged. Distinct from
        # "clear": the candidate is known blocked and the shield gave up.
        self.last_branch = "unresolved"
        return cand_hdg_deg


# ---------------------------------------------------------------------------
# WS-A arc-mask interval machinery (`docs/competition/WSA_SPEC.md` §2).
#
# Purely additive: nothing above this line is modified, so ``shield_shaped``
# and the WS-A control arm keep byte-identical behaviour.
#
# Why numpy and not shapely: the arc-mask evaluates 91 probe headings per
# decision step against every cluster hull plus the sector, where
# ``filter_heading`` evaluates at most ~36. Looping shapely per probe would
# dominate the BlueSky step (CLAUDE.md's throughput note). Obstacles and the
# sector are static for a whole episode, so the hulls are flattened once per
# ``reset()`` into half-plane arrays and every query is a vectorised
# Cyrus-Beck clip.
#
# **Mask/fan sector asymmetry -- intended, do not "fix".** ``clear_mask``
# reproduces ``_path_clear`` verbatim, and ``_path_clear`` tests only whether
# the segment's *endpoint* lies inside the sector. ``first_hazard_distance``
# (the observation's clearance fan) instead reports the *first* crossing of
# the sector boundary. For a non-convex sector a probe can exit and re-enter
# with its endpoint inside: the mask calls that clear, the fan reads it short.
# The mask must match the control arm's geometry exactly or the comparison
# stops isolating mask-vs-override, so the asymmetry stays; the fan is
# informational and a conservative reading there costs nothing.
#
# Coordinate convention, load-bearing: ``fn.latlong_to_nm`` returns
# ``[north, east]``, so axis 0 is north, axis 1 is east, and
# ``atan2(east, north)`` is a true compass bearing directly stackable as HDG.
# ``_far_point`` above already puts ``cos(hdg)`` on axis 0. Do not "correct"
# any of this to the mathematical convention.
# ---------------------------------------------------------------------------

MIN_INTERVAL_DEG = 3.0      # runs narrower than this are below discretisation trust
FALLBACK_STEP_DEG = 5.0     # beyond-window probe spacing, mirrors probe_step_deg
FALLBACK_MAX_DEG = 180.0

# WSA_SPEC §2c, pinned. The prediction horizon is deliberately twice the static
# mask's tau_s=30: a conflict develops over minutes, an obstacle over seconds.
# D_BLOCK is the scored 5 NM ring plus a 0.5 NM prediction margin -- note that the
# in-LOS exclusion of §2c.3 therefore uses 5.5, not the scoring layer's 5.0, so a
# 0.5 NM band of aircraft counts as "already in LOS" for masking purposes while the
# metric has not yet charged anything. That is what the spec says; it is recorded
# here rather than quietly reconciled.
TRAFFIC_HORIZON_S = 60.0
D_BLOCK_NM = 5.5
# WSA_SPEC §2c.6's traffic-fan divisor. 10 NM, not D_BLOCK: the fan is gradation for
# choosing *within* clear intervals, so it must keep resolving separations well above
# the ring rather than saturating the moment a heading is merely safe.
TRAFFIC_FAN_NORM_NM = 10.0


def _unit_vectors(hdg_deg):
    """Unit direction vectors in the (north, east) frame for an array of headings."""
    rad = np.deg2rad(np.asarray(hdg_deg, dtype=np.float64))
    return np.stack([np.cos(rad), np.sin(rad)], axis=-1)


def _convex_halfplanes(verts):
    """Outward half-planes ``n . p <= d`` for a convex polygon's vertices.

    Orientation is normalised to counter-clockwise first (shapely's
    ``convex_hull`` is CCW in practice, but relying on that would make a
    silent sign flip possible), after which edge ``v_i -> v_i+1`` with
    direction ``e`` has outward normal ``(e_y, -e_x)``.
    """
    verts = np.asarray(verts, dtype=np.float64)
    # Shoelace: positive is counter-clockwise.
    nxt = np.roll(verts, -1, axis=0)
    area2 = np.sum(verts[:, 0] * nxt[:, 1] - nxt[:, 0] * verts[:, 1])
    if area2 < 0:
        verts = verts[::-1].copy()
        nxt = np.roll(verts, -1, axis=0)
    edge = nxt - verts
    normals = np.stack([edge[:, 1], -edge[:, 0]], axis=1)
    norm = np.linalg.norm(normals, axis=1, keepdims=True)
    norm[norm < 1e-12] = 1.0          # degenerate (repeated) vertex
    normals = normals / norm
    offsets = np.einsum("ij,ij->i", normals, verts)
    return normals, offsets


def _clip_ray_convex(own_nm, dirs, normals, offsets):
    """Cyrus-Beck clip of rays ``own + t*dir`` against one convex polygon.

    Returns ``(t_enter, t_exit, valid)`` with ``t_enter <= t_exit`` on the
    entries where ``valid`` is True, both in the same distance units as
    ``own_nm``. ``t_enter`` is negative when the origin is inside.
    """
    denom = dirs @ normals.T                                   # (K, M)
    num = offsets[None, :] - (normals @ np.asarray(own_nm, dtype=np.float64))[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = num / denom
    t_exit = np.where(denom > 0.0, t, np.inf).min(axis=1)
    t_enter = np.where(denom < 0.0, t, -np.inf).max(axis=1)
    # Parallel to an edge and on its outside: no intersection at any t.
    parallel_outside = ((denom == 0.0) & (num < 0.0)).any(axis=1)
    valid = (~parallel_outside) & (t_enter <= t_exit)
    return t_enter, t_exit, valid


def _segments_hit_convex(own_nm, dirs, length, normals, offsets):
    """Boolean per direction: does the segment ``[0, length]`` touch the polygon."""
    t_enter, t_exit, valid = _clip_ray_convex(own_nm, dirs, normals, offsets)
    return valid & (t_exit >= 0.0) & (t_enter <= length)


def _points_in_polygon(pts, verts):
    """Vectorised even-odd crossing test. The sector is not assumed convex."""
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


def _ray_polygon_first_crossing(own_nm, dirs, verts, max_dist=None):
    """Smallest ``t >= 0`` at which each ray crosses a polygon's boundary.

    Used for the sector only (the fan's hazard distance); hull queries go
    through the cheaper convex clip. With ``max_dist`` set, rays that never
    cross return ``max_dist``. With ``max_dist=None`` they return ``inf``,
    which is the form §2b's ranking-domain pin requires: a ray that never
    enters the sector is *infeasible*, not merely far, and clamping it to a
    finite range would let never-returning headings into a ranking.
    """
    own = np.asarray(own_nm, dtype=np.float64)
    v1 = np.asarray(verts, dtype=np.float64)
    edge = np.roll(v1, -1, axis=0) - v1
    w = v1[None, :, :] - own[None, None, :]                    # (1, M, 2)
    # P + t*u = v1 + s*e  =>  t = (w x e)/(u x e),  s = (w x u)/(u x e)
    denom = dirs[:, None, 0] * edge[None, :, 1] - dirs[:, None, 1] * edge[None, :, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (w[..., 0] * edge[None, :, 1] - w[..., 1] * edge[None, :, 0]) / denom
        s = (w[..., 0] * dirs[:, None, 1] - w[..., 1] * dirs[:, None, 0]) / denom
    ok = (denom != 0.0) & np.isfinite(t) & (t >= 0.0) & (s >= 0.0) & (s <= 1.0)
    first = np.where(ok, t, np.inf).min(axis=1)
    return first if max_dist is None else first.clip(max=max_dist)


def build_mask_geometry(safety_filter, per_obstacle=False):
    """Flatten a reset ``SafetyFilter``'s hulls and sector into numpy arrays.

    Called once per ``reset()``. With ``per_obstacle=False`` (the default, and the
    only behaviour before 2026-08-23) it reuses the filter's existing
    buffered-polygon and overlap-cluster construction verbatim -- the arc-mask
    sees exactly the hulls ``filter_heading`` would, which is what makes the WS-A
    comparison a one-variable one.

    ``per_obstacle=True`` is ``GEOM_POHULL.md``'s change: **skip the cluster-union
    step**. The hazard set becomes the convex hull of each individually buffered
    obstacle (same 1.215 NM buffer, hull taken per obstacle), so 5 polygons stand
    where ~2-3 clusters did. Hulls may overlap and are **not** merged -- which is
    why the inside-mode queries below gain a containing-*set* form. Every
    convexity invariant the mask rests on (slab-clip exactness, unique exit ray,
    inside-mode ``d_exit``) holds per member unchanged; what is dropped is the
    union step that let one cluster's hull swallow the concave void between two
    obstacles, which is where the 28 goal-in-hull scenarios and 7.8 % of narrow
    corridors came from.

    ``geometry["per_obstacle"]`` records which construction was used; the cluster
    path is untouched for reproducibility (``GEOM_POHULL.md`` §Change).
    """
    hulls = []
    if per_obstacle:
        sources = [poly.convex_hull for poly in safety_filter._polys]
    else:
        sources = [cluster["hull"] for cluster in safety_filter._clusters]
    for hull_poly in sources:
        verts = np.asarray(hull_poly.exterior.coords[:-1], dtype=np.float64)
        normals, offsets = _convex_halfplanes(verts)
        hulls.append((normals, offsets))
    sector = np.asarray(safety_filter._sector.exterior.coords[:-1], dtype=np.float64)
    span = float(np.linalg.norm(sector.max(axis=0) - sector.min(axis=0)))
    return {"hulls": hulls, "sector": sector, "tau_s": float(safety_filter.tau_s),
            "max_span": span, "per_obstacle": bool(per_obstacle)}


def containing_hull_index(own_nm, geometry):
    """Index of the first cluster hull containing ``own_nm``, or None.

    Mirrors ``filter_heading``'s ``next(... hull.contains(own_pt) ...)``: any
    set of containing polygons is a subset of exactly one cluster (see
    ``_compute_clusters``), so "first" is not lossy.
    """
    own = np.asarray(own_nm, dtype=np.float64)[None, :]
    for i, (normals, offsets) in enumerate(geometry["hulls"]):
        if bool(np.all(own @ normals.T <= offsets[None, :])):
            return i
    return None


def _hull_contains(own_nm, hull):
    """Is ``own_nm`` inside this convex hull (half-plane test)?"""
    normals, offsets = hull
    return bool(np.all(np.asarray(own_nm, dtype=np.float64) @ normals.T <= offsets))


def containing_hull_indices(own_nm, geometry):
    """**All** hull indices containing ``own_nm``, deepest first (GEOM_POHULL.md).

    The per-obstacle form of ``containing_hull_index``. Cluster hulls are built
    so that any set of containing raw polygons lies in exactly one cluster, and
    the cluster path keeps its cheap first-match query untouched; per-obstacle
    hulls are explicitly allowed to overlap, so the containing *set* is the
    primitive there and every inside-mode rule is written over it.

    Ordering is by containment depth -- distance from the point to the hull's
    nearest boundary plane, largest first -- so ``[0]`` is GEOM_POHULL's
    "containing hull": the one whose boundary is farthest. Nothing in the mask,
    fan or escape reads only ``[0]`` (all three are set rules), but the pin
    defines the designation and the diagnostics report it.
    """
    own = np.asarray(own_nm, dtype=np.float64)
    depths = []
    for i, (normals, offsets) in enumerate(geometry["hulls"]):
        slack = offsets - own @ normals.T
        if bool(np.all(slack >= 0.0)):
            depths.append((float(slack.min()), i))
    depths.sort(key=lambda t: (-t[0], t[1]))
    return tuple(i for _, i in depths)


def inside_hull_query(own_nm, geometry):
    """The inside-mode argument every geometry query below takes.

    Cluster geometry -> ``None`` or a single index, exactly as before (the
    cluster code path is untouched, GEOM_POHULL.md §Change). Per-obstacle
    geometry -> the full containing tuple, possibly empty.
    """
    if geometry.get("per_obstacle"):
        return containing_hull_indices(own_nm, geometry)
    return containing_hull_index(own_nm, geometry)


def _inside_set(inside_hull):
    """Normalise the ``inside_hull`` argument to a tuple of hull indices.

    Accepts the historical ``None | int`` form and the per-obstacle sequence
    form. A one-element tuple takes the identical code path the ``int`` form
    always did, which is what keeps the cluster arms bit-identical.
    """
    if inside_hull is None:
        return ()
    if isinstance(inside_hull, (int, np.integer)):
        return (int(inside_hull),)
    return tuple(int(i) for i in inside_hull)


def probe_length_nm(speed_ms, geometry):
    """The lookahead distance ``_path_clear`` checks, in NM."""
    return max(float(speed_ms), 1.0) * geometry["tau_s"] / NM2M


def clear_mask(own_nm, hdg_deg, speed_ms, window_deg, step_deg, geometry, inside_hull):
    """Boolean clearance over probe headings ``hdg_deg + k*step_deg``.

    ``k*step_deg`` spans ``[-window_deg, +window_deg]`` inclusive, so the
    defaults (45, 1.0) give 91 probes.

    ``inside_hull`` is the containing hull's index, or None. Outside, the test
    is ``_path_clear`` **verbatim**: the endpoint must lie inside the sector
    and the segment must intersect no cluster hull (WSA_SPEC §2's ruling of
    record -- sector containment is part of the predicate and therefore part
    of the mask). Inside, ``_path_clear`` is structurally guaranteed to fail
    for every heading (Task 6's buffer-trap diagnosis), so the test becomes:
    the segment must exit the containing hull within the probe length and
    must not enter a different hull. That replaces the Task 5 escape branch.
    """
    n_half = int(round(window_deg / step_deg))
    offsets_deg = np.arange(-n_half, n_half + 1, dtype=np.float64) * step_deg
    dirs = _unit_vectors(float(hdg_deg) + offsets_deg)
    own = np.asarray(own_nm, dtype=np.float64)
    length = probe_length_nm(speed_ms, geometry)

    hulls = geometry["hulls"]
    inside = _inside_set(inside_hull)
    if not inside:
        endpoints = own[None, :] + length * dirs
        mask = _points_in_polygon(endpoints, geometry["sector"])
        for normals, hull_offsets in hulls:
            mask &= ~_segments_hit_convex(own, dirs, length, normals, hull_offsets)
        return mask

    # GEOM_POHULL.md's inside-mode pin: clear iff the probe exits **every**
    # containing hull within the probe length and enters no non-containing hull.
    # With one containing hull this is the pre-existing single-hull rule term for
    # term, which is what keeps the cluster arms bit-identical.
    mask = np.ones(len(dirs), dtype=bool)
    for idx in inside:
        normals, hull_offsets = hulls[idx]
        _, t_exit, valid = _clip_ray_convex(own, dirs, normals, hull_offsets)
        mask &= valid & (t_exit <= length)
    for i, (n_other, o_other) in enumerate(hulls):
        if i in inside:
            continue
        mask &= ~_segments_hit_convex(own, dirs, length, n_other, o_other)
    return mask


def intervals_from_mask(mask, step_deg):
    """Maximal runs of clear probes as ``(lo, hi)`` signed degrees from current heading.

    Runs narrower than ``MIN_INTERVAL_DEG`` are discarded as below
    discretisation trust. Wraparound is impossible by construction: the window
    spans 90 degrees.
    """
    mask = np.asarray(mask, dtype=bool)
    n_half = (len(mask) - 1) // 2
    angles = (np.arange(len(mask), dtype=np.float64) - n_half) * step_deg
    intervals = []
    start = None
    for j, is_clear in enumerate(mask):
        if is_clear and start is None:
            start = j
        elif not is_clear and start is not None:
            intervals.append((angles[start], angles[j - 1]))
            start = None
    if start is not None:
        intervals.append((angles[start], angles[-1]))
    return [(lo, hi) for lo, hi in intervals if (hi - lo) >= MIN_INTERVAL_DEG]


def traffic_blocked_mask(hdg_deg, own_speed_ms, rel_pos_nm, int_hdg_deg, int_speed_ms,
                         window_deg, step_deg, horizon_s=TRAFFIC_HORIZON_S,
                         d_block_nm=D_BLOCK_NM, wedge_offsets_deg=None,
                         drop_mask=None):
    """WSA_SPEC §2c: headings blocked by a predicted loss of separation.

    Boolean array over the same probe headings ``clear_mask`` uses, ``True``
    where flying that heading at the current own speed brings some intruder
    inside ``d_block_nm`` within ``horizon_s`` under **constant velocity from
    current state**. Complement of ``clear_mask``'s convention on purpose: this
    is a *blocked* set, unioned into the static one by the caller (§2c.5).

    **Legality (§2c.1).** Everything here is a function of current position,
    heading and speed -- the same information the shipped ``tcpa``/``dcpa``
    observation features already use. ``scenario.intruder_routes`` is never
    read, here or anywhere on this path; the Tier 0 route-boundary assertion
    covers it. The designed-for consequence is that roughly half the routes
    carry a mid-course turn, so this predictor is wrong in *both* directions --
    false blocks (an intruder that will turn away) and false clears (one that
    will turn in). The false clears are counted as ``traffic_mask_miss``.

    **In-LOS exclusion (§2c.3).** Intruders already within ``d_block_nm`` are
    dropped from the blocked set entirely. Keeping them would block the whole
    window at exactly the moment steering authority matters most -- an aircraft
    inside the ring is, under constant velocity, inside it at t=0 for every
    candidate heading. Exiting an existing LOS is the policy's job.

    Pure numpy, no BlueSky import: the caller reads ``bs.traf`` and passes
    arrays. Geometry is **relative**: ``rel_pos_nm[j]`` is intruder j's position
    minus own, in NM, in the ``(north, east)`` frame the rest of this module
    uses. Passing relative position rather than two absolute ones lets the
    caller build it from ``core.tools.kwikqdrdist`` -- the same bearing/distance
    function ``_update_metrics`` scores intrusions with -- so the mask's notion
    of 5 NM agrees with the scoring layer's rather than with the module's flat
    equirectangular projection.

    Closed-form CPA, vectorised over (probe, intruder): for relative velocity
    ``v`` and relative position ``r``, minimum separation over ``[0, H]`` is
    attained at ``t* = clip(-(r.v)/|v|^2, 0, H)``. Parallel tracks (``|v|~0``)
    have constant separation, so ``t*=0`` is correct there rather than merely
    safe.
    """
    dirs = _unit_vectors(float(hdg_deg)
                         + _probe_offsets(window_deg, step_deg))          # (K, 2)
    rel, int_hdg, int_spd = _traffic_arrays(rel_pos_nm, int_hdg_deg, int_speed_ms)
    if rel.shape[0]:
        keep = np.linalg.norm(rel, axis=1) >= d_block_nm                  # §2c.3
        if drop_mask is not None:                                         # arm C
            keep = keep & ~np.asarray(drop_mask, dtype=bool).reshape(-1)
        rel, int_hdg, int_spd = rel[keep], int_hdg[keep], int_spd[keep]
    if rel.shape[0] == 0:
        return np.zeros(len(dirs), dtype=bool)

    if wedge_offsets_deg is not None:                                     # arm B
        # One synthetic intruder per (intruder, offset): the CPA arithmetic and the
        # `any` reduction below are unchanged, so the wedge cannot alter the
        # predicate -- only the set it is evaluated over. Rows stay grouped by
        # intruder (`repeat`, not `tile`) so the two axes cannot silently swap.
        offs = np.asarray(wedge_offsets_deg, dtype=np.float64).reshape(-1)
        rel = np.repeat(rel, offs.size, axis=0)
        int_hdg = (int_hdg[:, None] + offs[None, :]).reshape(-1)
        int_spd = np.repeat(int_spd, offs.size)

    sep = _cpa_separations(dirs, own_speed_ms, rel, int_hdg, int_spd, horizon_s)
    return np.any(sep < d_block_nm, axis=1)


# MA_MASK_RECIP_ORDER.md §1, arm B -- the manoeuvre wedge. Five intruder headings
# per CPA test: current and +-8.75 / +-17.5 degrees. 17.5 is not a tuning knob. It is
# an A320's heading authority in one 10 s decision window at BlueSky's fixed 25 degree
# nominal bank (omega = g tan(phi)/V ~ 1.747 deg/s at 150 m/s -- CLAUDE.md's verified
# turn-rate section), so the wedge covers exactly what a co-player can have done by the
# time the next decision arrives. Speed is not wedged: heading is the manoeuvre channel
# this task's action space actually has authority over.
WEDGE_OFFSETS_DEG = (-17.5, -8.75, 0.0, 8.75, 17.5)

# MA_MASK_RECIP_ORDER.md §1, arm C -- the simplified-ICAO right-of-way bands, pinned by
# the order and not tunable. Relative bearing of the other aircraft from own nose:
# within +-ROW_HEADON_DEG and closing is head-on (both keep their cones); out to
# +ROW_OVERTAKE_DEG on the starboard side own gives way; the mirror-image port band
# stands on; beyond ROW_OVERTAKE_DEG the other aircraft is in own's stern quarter, so
# *it* is the overtaker, it gives way, and own stands on.
ROW_HEADON_DEG = 15.0
ROW_OVERTAKE_DEG = 112.5


def _row_standon(beta_deg, closing):
    """Stand-on decision from one aircraft's own relative bearings, literal bands.

    ``beta_deg`` is the other aircraft's bearing relative to own nose, signed, wrapped
    to (-180, 180]; ``closing`` is the range-rate test. Non-closing pairs are not
    "conflicting pairs" in the order's sense and are left alone -- which means keeping
    the full cone, i.e. control behaviour, the conservative direction.
    """
    beta = np.asarray(beta_deg, dtype=np.float64)
    port = (beta < -ROW_HEADON_DEG) & (beta >= -ROW_OVERTAKE_DEG)
    overtaken = np.abs(beta) > ROW_OVERTAKE_DEG
    return np.asarray(closing, dtype=bool) & (port | overtaken)


def right_of_way_standon(hdg_deg, own_speed_ms, rel_pos_nm, int_hdg_deg, int_speed_ms,
                         repair=True, return_pair=False):
    """MA_MASK_RECIP_ORDER.md §1 arm C: which intruders own aircraft stands on for.

    Returns a boolean array over intruders, ``True`` where own aircraft has right of
    way and therefore drops that intruder from its **hard** mask (it stays in
    ``traffic_fan``, so the policy still sees it). The convention's mechanism is
    predictability, not avoidance: a stand-on aircraft holding course is the constant
    velocity the give-way aircraft's cone assumes.

    **Pair consistency and the one deviation.** The order pins the bands above *and*
    the property that outside the head-on band exactly one of a pair yields. The bands
    alone do not deliver the property: a counterexample is own heading 000 with the
    other at relative bearing +160 on the same heading -- own reads the stern-quarter
    band and stands on, the other reads -20, the port band, and stands on too, and
    neither is in the head-on band. The property is the requirement and the bands are
    the mechanism, so the bands are repaired where they contradict it: when both
    aircraft of a pair would stand on, the one that sees the other **more forward**
    (smaller ``|beta|``) gives way -- on the counterexample that is the aircraft
    catching up from behind, which is the overtaker the order already says gives way.
    An exact tie makes both give way: symmetric, deterministic, and costless, since
    giving way is control behaviour for that pair. ``repair=False`` returns the literal
    bands, which is how the violation rate is measured rather than assumed.

    Both aircraft of a pair compute the same two relative bearings from the same
    geometry (``kwikqdrdist`` reciprocal bearings differ by exactly 180 in the
    equirectangular projection the caller uses), so the decision is consistent without
    either aircraft observing the other's mask.

    Reads current position, heading and speed only -- the same information
    ``traffic_blocked_mask`` uses. No goal, no route, no intent.
    """
    rel, int_hdg, int_spd = _traffic_arrays(rel_pos_nm, int_hdg_deg, int_speed_ms)
    if rel.shape[0] == 0:
        empty = np.zeros(0, dtype=bool)
        return (empty, empty, empty) if return_pair else empty

    brg = np.degrees(np.arctan2(rel[:, 1], rel[:, 0]))          # (north, east) frame
    beta_own = _bound_angle(brg - float(hdg_deg))
    beta_int = _bound_angle(brg + 180.0 - int_hdg)

    own_v = _unit_vectors(float(hdg_deg)) * (float(own_speed_ms) / NM2M)     # (2,)
    int_v = _unit_vectors(int_hdg) * (int_spd / NM2M)[:, None]               # (J,2)
    v_rel = int_v - own_v[None, :]
    # Range rate: r . v_rel < 0 is closing. Symmetric under (r, v) -> (-r, -v), so
    # both aircraft of a pair agree on it exactly.
    closing = np.einsum("ji,ji->j", rel, v_rel) < 0.0

    so_own = _row_standon(beta_own, closing)
    so_int = _row_standon(beta_int, closing)
    standon = so_own.copy()
    if repair:
        both = so_own & so_int
        standon &= ~(both & (np.abs(beta_own) <= np.abs(beta_int)))
    if return_pair:
        return standon, so_own, so_int
    return standon


# THREEARM_HULL_YIELD.md, Arm B. The tier ladder replacing all-or-nothing yield.
# Pinned; not tunable. Full release (the pre-existing behaviour) is the terminal
# tier and is represented by ``None`` rather than a numeric entry.
GRADED_YIELD_TIERS = (5.5, 5.0, 4.5, 4.0, 3.5, 3.0, 2.5, 2.0, 1.5, 1.0)


def graded_yield_intervals(static_mask, hdg_deg, own_speed_ms, rel_pos_nm, int_hdg_deg,
                           int_speed_ms, window_deg, step_deg,
                           horizon_s=TRAFFIC_HORIZON_S, tiers=GRADED_YIELD_TIERS):
    """THREEARM_HULL_YIELD.md Arm B: graded yield in place of wholesale release.

    Returns ``(intervals, chosen_tier)``. ``chosen_tier`` is the first ``D_t`` in
    ``tiers`` whose joint (static AND traffic) mask has an interval; ``None`` means
    the ladder ran out and the terminal tier -- **full release**, the current
    all-or-nothing behaviour -- governs, so the returned intervals are the
    static-only ones.

    Three properties, all pinned:

    * **One parameter per tier.** Each rung is one call to ``traffic_blocked_mask``
      with ``d_block_nm=D_t``, so §2c.3's in-LOS exclusion threshold shrinks with
      the tier *by design*: "block what is predicted below ``D_t``, ignore what is
      already below ``D_t``" is self-consistent, and holding the exclusion at 5.5
      while tiering the block threshold is explicitly forbidden (Arm B.2).
    * **Satisfiability is not monotone in the tier.** A smaller ``D_t`` blocks less
      per intruder but re-admits intruders the previous rung's exclusion had
      dropped, so the joint mask can empty again further down the ladder. That is
      why this is a first-nonempty scan with a guaranteed-nonempty terminal tier
      and no other termination logic (Arm B.3).
    * **Bit-identity at the top.** If the 5.5 joint mask is nonempty the loop
      returns on the first rung, and its intervals are by construction the same
      object the all-or-nothing env would have computed from ``static_mask &
      ~traffic_blocked_mask(..., 5.5)``. The caller only reaches this function
      when that mask was empty, so the first rung is a no-op there -- kept anyway
      because the ladder is pinned as written, and because it makes the property
      testable standalone.

    Pure numpy; the caller supplies the same intruder arrays the §2c mask uses, and
    ``scenario.intruder_routes`` is not read here or anywhere on this path.
    """
    for d_block in tiers:
        blocked = traffic_blocked_mask(hdg_deg, own_speed_ms, rel_pos_nm, int_hdg_deg,
                                       int_speed_ms, window_deg=window_deg,
                                       step_deg=step_deg, horizon_s=horizon_s,
                                       d_block_nm=float(d_block))
        intervals = intervals_from_mask(np.asarray(static_mask, dtype=bool) & ~blocked,
                                        step_deg)
        if intervals:
            return intervals, float(d_block)
    return intervals_from_mask(np.asarray(static_mask, dtype=bool), step_deg), None


def traffic_fan_separation(hdgs_deg, own_speed_ms, rel_pos_nm, int_hdg_deg, int_speed_ms,
                           horizon_s=TRAFFIC_HORIZON_S):
    """WSA_SPEC §2c.6: minimum predicted separation along each fan heading, in NM.

    Same predictor as ``traffic_blocked_mask`` -- constant velocity from current
    state, closest approach over ``[0, horizon_s]`` -- reduced over intruders with
    ``min`` instead of thresholded with ``any``. The caller divides by
    ``TRAFFIC_FAN_NORM_NM`` and clips to get the observation.

    **In-LOS intruders are included here, and excluded from the mask.** That
    asymmetry is the design, not an oversight (§2c.3 vs §2c.6): the hard mask must
    release an intruder inside the ring or it would block the entire window exactly
    when steering authority matters most, which leaves the fan as the *only* channel
    carrying that intruder at all. Exiting an existing LOS is the policy's job and
    this is what it has to do it with -- so a bin here can legitimately read 0.0
    while every heading in the window is mask-clear.

    With no intruders in the sim at all, every bin returns ``TRAFFIC_FAN_NORM_NM``
    so the normalised fan reads a flat 1.0 -- "nothing out there" -- rather than an
    infinity or a NaN reaching the network.
    """
    dirs = _unit_vectors(hdgs_deg)
    rel, int_hdg, int_spd = _traffic_arrays(rel_pos_nm, int_hdg_deg, int_speed_ms)
    if rel.shape[0] == 0:
        return np.full(len(dirs), TRAFFIC_FAN_NORM_NM, dtype=np.float64)
    return _cpa_separations(dirs, own_speed_ms, rel, int_hdg, int_spd, horizon_s).min(axis=1)


def _probe_offsets(window_deg, step_deg):
    n_half = int(round(window_deg / step_deg))
    return np.arange(-n_half, n_half + 1, dtype=np.float64) * step_deg


def _traffic_arrays(rel_pos_nm, int_hdg_deg, int_speed_ms):
    return (np.asarray(rel_pos_nm, dtype=np.float64).reshape(-1, 2),
            np.asarray(int_hdg_deg, dtype=np.float64).reshape(-1),
            np.asarray(int_speed_ms, dtype=np.float64).reshape(-1))


def _cpa_separations(dirs, own_speed_ms, rel, int_hdg, int_spd, horizon_s):
    """Minimum separation over ``[0, horizon_s]`` for every (heading, intruder) pair.

    The closed form both §2c consumers share: for relative velocity ``v`` and
    relative position ``r``, the minimum is attained at
    ``t* = clip(-(r.v)/|v|^2, 0, H)``. Parallel tracks (``|v| ~ 0``) hold constant
    separation, so ``t* = 0`` is exactly right there rather than merely safe --
    the guard substitutes a denominator instead of suppressing a warning, so a
    genuine divide-by-zero could never be hidden by it.

    Returns ``(K, J)`` in NM. Vectorised over both axes; no per-step loops.
    """
    own_v = np.asarray(dirs, dtype=np.float64) * (float(own_speed_ms) / NM2M)   # (K,2) NM/s
    int_v = _unit_vectors(int_hdg) * (int_spd / NM2M)[:, None]                  # (J,2) NM/s
    v = int_v[None, :, :] - own_v[:, None, :]                                   # (K,J,2)
    r = rel[None, :, :]                                                         # (1,J,2)

    vv = np.einsum("kji,kji->kj", v, v)
    rv = np.einsum("kji,kji->kj", np.broadcast_to(r, v.shape), v)
    safe_vv = np.where(vv > 1e-18, vv, 1.0)          # substituted, not suppressed
    t = np.clip(np.where(vv > 1e-18, -rv / safe_vv, 0.0), 0.0, float(horizon_s))
    return np.linalg.norm(r + v * t[:, :, None], axis=2)


def fallback_heading_search(own_nm, hdg_deg, speed_ms, window_deg, geometry, inside_hull):
    """WSA_SPEC §2's empty-interval-list fallback.

    Extends the probe search beyond the window in ``FALLBACK_STEP_DEG`` steps,
    alternating sides out to +-180 -- the same alternating pattern
    ``filter_heading``'s ``max_probe_deg`` loop uses. The step's interval is
    the degenerate interval at the window edge nearer the first clear heading
    found; if nothing clears anywhere in 360 degrees the interval is ``(0, 0)``
    -- hold heading.

    Returns ``((lo, hi), reason)`` with ``reason`` in ``{"fallback", "no_clear"}``.
    """
    delta = window_deg + FALLBACK_STEP_DEG
    while delta <= FALLBACK_MAX_DEG + 1e-9:
        for sign in (1.0, -1.0):
            probe = _bound_angle(float(hdg_deg) + sign * delta)
            single = clear_mask(own_nm, probe, speed_ms, 0.0, 1.0, geometry, inside_hull)
            if bool(single[0]):
                edge = sign * window_deg
                return (edge, edge), "fallback"
        delta += FALLBACK_STEP_DEG
    return (0.0, 0.0), "no_clear"


ESCAPE_SWEEP_DEG = 1.0


def escape_interval(own_nm, hdg_deg, speed_ms, window_deg, geometry, inside_hull):
    """Recovery when nothing is clear anywhere and own position is inside a hull.

    ``fallback_heading_search`` returns ``(0, 0)`` -- hold heading -- in this case,
    which is the one action guaranteed to continue penetrating the obstacle: measured
    over a traced episode, depth then grew monotonically from 3.10 NM to beyond
    14 NM while the aircraft sat inside a true obstacle polygon for 72 of 100 steps
    (``WSA_ARCMASK.md`` §4.2).

    The reason the collapse happens at all is that §2's inside-hull probe only asks
    whether a heading exits the containing hull **within** ``max(speed,1)*tau_s``
    (~2.4 NM at 150 m/s), and cluster hulls are much larger than that. Deeper than
    the probe reach, every heading reads blocked and the interval list is empty --
    even though a shortest way out exists and is perfectly well defined.

    So compute it: sweep the full circle, take the heading of **minimum exit
    distance** from the containing hull, and return the degenerate interval at that
    heading clamped into the reachable window (turn as far toward it as the window
    allows, recomputed every step as the aircraft swings round). For a convex hull
    and an interior point the minimum-exit direction is the direction of the nearest
    boundary point, so this is exactly ``SafetyFilter._escape_heading``'s pure-radial
    branch -- the "guaranteed-safe floor" its own docstring names -- restored inside
    the mask's framework. Deliberately **not** the goal-biased wall-following blend:
    an unvalidated blend previously raised scored restricted-area time 8.4x
    (``TASK5_SHIELD_FIX.md`` §5).

    Priority: this runs only after ``fallback_heading_search`` has already failed to
    find any clear heading in 360 degrees. A validated-clear heading beyond the
    window always wins over a radial escape.
    """
    if not _inside_set(inside_hull):
        # Boxed in without being inside anything -- there is no hull to escape from
        # and no defined shortest way out. Hold heading, as before.
        return (0.0, 0.0), "no_clear"
    sweep = np.arange(0.0, 360.0, ESCAPE_SWEEP_DEG)
    exit_dist = first_hazard_distance(own_nm, sweep, geometry["max_span"],
                                      geometry, inside_hull)
    rel = _bound_angle(float(sweep[int(np.argmin(exit_dist))]) - float(hdg_deg))
    rel = float(np.clip(rel, -window_deg, window_deg))
    return (rel, rel), "escape"


def is_outside_sector(own_nm, geometry):
    """True iff own position lies outside the sector polygon."""
    return not bool(_points_in_polygon(np.asarray(own_nm, dtype=np.float64)[None, :],
                                       geometry["sector"])[0])


def nearest_sector_point(own_nm, geometry):
    """Projection of ``own_nm`` onto the sector boundary, and its distance.

    Per-edge point-segment projection, exact and vectorised. No convexity is
    assumed: §2b pins the sector as convex *in fact* but requires that nothing
    here rely on it.
    """
    p = np.asarray(own_nm, dtype=np.float64)
    v1 = np.asarray(geometry["sector"], dtype=np.float64)
    v2 = np.roll(v1, -1, axis=0)
    edge = v2 - v1
    denom = np.einsum("ij,ij->i", edge, edge)
    denom[denom < 1e-18] = 1.0                       # degenerate (repeated) vertex
    t = np.clip(np.einsum("ij,ij->i", p[None, :] - v1, edge) / denom, 0.0, 1.0)
    feet = v1 + t[:, None] * edge
    d = np.linalg.norm(feet - p[None, :], axis=1)
    k = int(np.argmin(d))
    return feet[k], float(d[k])


def sector_entry_distance(own_nm, hdgs_deg, geometry):
    """Distance along each heading at which the ray first enters the sector.

    ``inf`` for headings that never enter. **The infinities are the point** --
    §2b's ranking-domain pin. Outside a convex region only the tangent cone of
    headings ever enters, whereas inside a hull *every* heading exits; that is
    the whole asymmetry between the two recoveries, and it lives here.
    """
    return _ray_polygon_first_crossing(np.asarray(own_nm, dtype=np.float64),
                                       _unit_vectors(hdgs_deg), geometry["sector"],
                                       max_dist=None)


def sector_return_interval(own_nm, hdg_deg, window_deg, geometry):
    """WSA_SPEC §2b: recovery when outside the sector with no clear interval anywhere.

    The mirror of ``escape_interval``: a degenerate interval at the heading of
    the **nearest sector-boundary point**, clamped into the reachable window and
    recomputed every step. Feasibility is structural rather than searched for --
    the segment from an exterior point to its projection on a closed set cannot
    cross the boundary before its endpoint, so the projection heading always
    enters.

    Deliberately *not* a ray ranking. Ranking sweep rays by entry distance is
    the naive mirror of the hull escape and invites the trap §2b pins: rays that
    never enter must be excluded as infeasible, not clamped to max range. The
    projection sidesteps the question and is exact rather than discretised.

    Hull-blind by design (§2b.5): obstacles live inside the sector and the
    branch only needs to reach probe range, where ordinary intervals reappear
    and the normal predicate steers the final approach.

    Returns ``((lo, hi), reason)``. ``reason`` is ``"sector_return_impossible"``
    only if the projection degenerates, which is a bug rather than a geometry
    case -- from any exterior point of a nonempty region the entry cone is
    nonempty. §2b.4 forbids silently reusing the ``(0, 0)`` hold-heading path
    that §4.3 removed for hulls, so the caller must count it, and the
    diagnostic asserts it never happens.
    """
    foot, dist = nearest_sector_point(own_nm, geometry)
    if not np.isfinite(dist) or dist < 1e-12:
        return (0.0, 0.0), "sector_return_impossible"
    d = foot - np.asarray(own_nm, dtype=np.float64)
    rel = _bound_angle(float(np.degrees(np.arctan2(d[1], d[0]))) - float(hdg_deg))
    return (float(np.clip(rel, -window_deg, window_deg)),) * 2, "sector_return"


def first_hazard_distance(own_nm, hdgs_deg, max_dist_nm, geometry, inside_hull,
                          outside_sector=False):
    """Distance to the first hazard along each heading, clipped at ``max_dist_nm``.

    Outside any hull: the nearer of the first cluster-hull entry and the first
    sector-boundary crossing (one merged hazard channel -- WSA_SPEC §5
    explicitly forbids a type bit separating them).

    Inside a hull: the distance to the **containing hull's exit only**, per
    §5's inside-hull ruling. Other hulls and the sector are ignored there --
    what lies beyond the exit is the mask's business, not the fan's. The
    valence inverts (small now means "nearest way out", not "nearest threat"),
    which is why the observation carries a separate ``inside_hull`` mode flag.
    """
    own = np.asarray(own_nm, dtype=np.float64)
    dirs = _unit_vectors(hdgs_deg)
    hulls = geometry["hulls"]

    inside = _inside_set(inside_hull)
    if inside:
        # §2b.7 precedence: inside-hull governs the fan whenever both modes apply.
        # GEOM_POHULL.md: with several containing hulls the fan reports the exit of
        # their **union**. Every containing hull's ray interval brackets t=0, so
        # along any ray the union is connected and its exit is simply the largest
        # per-hull exit -- no interval merging needed.
        d_exit = np.zeros(len(dirs), dtype=np.float64)
        for idx in inside:
            normals, offsets = hulls[idx]
            _, t_exit, valid = _clip_ray_convex(own, dirs, normals, offsets)
            d_exit = np.maximum(d_exit, np.where(valid, t_exit, max_dist_nm))
        return d_exit.clip(0.0, max_dist_nm)

    if outside_sector:
        # §2b.6: distance at which each ray enters the sector. Rays that never
        # enter saturate at 1.0 **by design** -- documented as "never returns",
        # unlike the inside-hull fan where every bin is finite.
        entry = _ray_polygon_first_crossing(own, dirs, geometry["sector"], max_dist=None)
        return np.nan_to_num(entry, posinf=max_dist_nm).clip(0.0, max_dist_nm)

    dist = _ray_polygon_first_crossing(own, dirs, geometry["sector"], max_dist_nm)
    for normals, offsets in hulls:
        t_enter, t_exit, valid = _clip_ray_convex(own, dirs, normals, offsets)
        hit = valid & (t_exit >= 0.0)
        dist = np.minimum(dist, np.where(hit, np.maximum(t_enter, 0.0), max_dist_nm))
    return dist.clip(0.0, max_dist_nm)


def remap_action(a, lo, hi):
    """Affine remap of a heading action in [-1, 1] onto a clear interval.

    ``a = -1`` maps to ``lo``, ``a = +1`` to ``hi``, linearly; a degenerate
    interval executes its single heading for every ``a``.

    The property the whole design rests on: this map has a fixed point
    ``a* = (lo + hi) / (90 - (hi - lo))`` satisfying ``remap_action(a*, lo, hi)
    == 45 * a*``, i.e. the executed heading equals the intended one and the
    correction penalty is zero. ``|a*| <= 1`` reduces to ``hi <= 45`` and
    ``lo >= -45``, which every interval satisfies because intervals live inside
    the reachable window. So "the policy can drive the penalty to zero" is
    structurally true, not merely hoped for -- ``scripts/test_arcmask.py``
    asserts it, because a sign or scaling slip would remove the fixed point and
    turn the penalty into an unavoidable tax that only surfaces as an
    unexplained regression hours into training.
    """
    return lo + 0.5 * (float(a) + 1.0) * (hi - lo)
