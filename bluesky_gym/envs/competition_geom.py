"""
Build-order Step 4: polygon-aware static-geometry observation.

The base ``ObstacleObservation`` collapses each obstacle polygon to a centroid
plus its *enclosing* radius (``core/observations.py``). The scenario generator
(``core/scenario.py::_generate_obstacles``) stretches obstacles by
``x_scale in [1.0, 2.5]`` with per-vertex radius jitter, so the enclosing circle
is a severe over-approximation — its area is routinely 2-4x the true polygon's,
and the single centroid distance tells the policy nothing about where the *near
edge* is or how the cell is oriented. That information is destroyed before the
MLP sees it, so — unlike the intruder features, which are redundant with the
base obs's full relative pos+vel — no amount of network capacity recovers it.

This module adds features computed against the actual polygon boundary, all in
the receiver's **body frame** (x = nose, y = starboard), matching
``IntruderObservation``:

  * signed distance to the nearest boundary point   (negative when inside)
  * cos/sin bearing to that nearest boundary point
  * the two tangent bearings — the headings that just graze the cell's angular
    extent (nearly an action prior for "go left / go right of it")
  * an ``inside`` flag  (closes the "no violation state" hole for obstacles)

Everything here is a pure function of the precomputed polygon vertices and the
ownship pose, so Tier 0 tests exercise it directly and it is reused unchanged by
both the single-agent and multi-agent envs. Polygons are static for the whole
episode: precompute the NM vertex arrays once at ``reset`` and this observe path
is a handful of vectorised numpy ops per obstacle.
"""

import numpy as np
import bluesky as bs
from gymnasium import spaces

import bluesky_gym.envs.common.functions as fn

NM2KM = 1.852

# per-obstacle feature keys, in a stable order
GEOM_KEYS = (
    "obstacle_signed_dist",     # signed nearest-boundary distance (km) / distance_norm
    "obstacle_near_cos_bearing",
    "obstacle_near_sin_bearing",
    "obstacle_tanl_cos",        # left  tangent bearing (max angular extent)
    "obstacle_tanl_sin",
    "obstacle_tanr_cos",        # right tangent bearing (min angular extent)
    "obstacle_tanr_sin",
    "obstacle_inside",          # 1.0 when ownship is inside this obstacle
)

# value written to trailing (padding) slots when fewer obstacles exist than n.
# signed_dist -> far away; everything else neutral.
_PAD = {
    "obstacle_signed_dist": 1.0,
    "obstacle_near_cos_bearing": 0.0,
    "obstacle_near_sin_bearing": 0.0,
    "obstacle_tanl_cos": 0.0,
    "obstacle_tanl_sin": 0.0,
    "obstacle_tanr_cos": 0.0,
    "obstacle_tanr_sin": 0.0,
    "obstacle_inside": 0.0,
}


def polygons_from_scenario(scenario):
    """Precompute each obstacle's boundary ring in a local NM frame
    (x = north, y = east) centred at ``scenario.center``.

    Returns ``(center_arr, polys)`` where ``polys`` is a list of ``(V_i, 2)``
    float arrays (unclosed rings). Call once per episode at ``reset``.
    """
    center_arr = np.array(scenario.center, dtype=np.float64)
    polys = []
    for obs in scenario.obstacles:
        verts_nm = np.array(
            [fn.latlong_to_nm(center_arr, np.array(v, dtype=np.float64)) for v in obs.vertices],
            dtype=np.float64,
        )
        polys.append(verts_nm)
    return center_arr, polys


def geom_space(n):
    """Observation-space fragment for ``n`` obstacle slots. Bounds are finite:
    signed_dist is a normalised distance (roughly [-1, few]); the rest are
    cos/sin in [-1, 1] or a 0/1 flag."""
    box = lambda lo, hi: spaces.Box(lo, hi, shape=(n,), dtype=np.float64)
    return {
        "obstacle_signed_dist":      box(-np.inf, np.inf),
        "obstacle_near_cos_bearing": box(-1.0, 1.0),
        "obstacle_near_sin_bearing": box(-1.0, 1.0),
        "obstacle_tanl_cos":         box(-1.0, 1.0),
        "obstacle_tanl_sin":         box(-1.0, 1.0),
        "obstacle_tanr_cos":         box(-1.0, 1.0),
        "obstacle_tanr_sin":         box(-1.0, 1.0),
        "obstacle_inside":           box(0.0, 1.0),
    }


def _point_in_poly(p, verts):
    """Even-odd ray-cast point-in-polygon test in the NM (north, east) plane.
    ``p`` is (2,), ``verts`` is (V, 2) unclosed ring. Returns a Python bool."""
    px, py = float(p[0]), float(p[1])
    vx = verts[:, 0]
    vy = verts[:, 1]
    vxj = np.roll(vx, 1)
    vyj = np.roll(vy, 1)
    straddle = (vy > py) != (vyj > py)
    with np.errstate(divide="ignore", invalid="ignore"):
        x_cross = (vxj - vx) * (py - vy) / (vyj - vy) + vx
    crosses = straddle & (px < x_cross)
    return bool(np.count_nonzero(crosses) % 2 == 1)


def _nearest_boundary_vec(p, verts):
    """Vector from ``p`` to the nearest point on the polygon boundary, and the
    scalar distance, in the NM (north, east) plane. Vectorised over edges."""
    a = verts
    b = np.roll(verts, -1, axis=0)          # edge a -> b (closes the ring)
    ab = b - a
    ap = p[None, :] - a
    denom = np.einsum("ij,ij->i", ab, ab)
    denom = np.where(denom > 0.0, denom, 1.0)
    t = np.clip(np.einsum("ij,ij->i", ap, ab) / denom, 0.0, 1.0)
    closest = a + t[:, None] * ab
    diff = closest - p[None, :]             # p -> boundary
    d2 = np.einsum("ij,ij->i", diff, diff)
    k = int(np.argmin(d2))
    return diff[k], float(np.sqrt(d2[k]))


def _tangent_vecs(p, verts):
    """The two vertex-direction vectors (from ``p``) at the extreme angular
    positions of the polygon — the tangent bearings. Uses the signed angular
    offset from the mean direction so the pair straddles the cell even across
    the +/-180 wrap. Returns (left_vec, right_vec) in NM (north, east)."""
    vrel = verts - p[None, :]               # (V, 2)
    ang = np.arctan2(vrel[:, 1], vrel[:, 0])  # bearing-like angle (qdr) per vertex
    # reference direction = mean vertex direction (circular mean)
    ref = np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())
    delta = (ang - ref + np.pi) % (2.0 * np.pi) - np.pi   # signed offset in (-pi, pi]
    left = int(np.argmax(delta))            # most counter-clockwise
    right = int(np.argmin(delta))           # most clockwise
    return vrel[left], vrel[right]


def _to_body(vec_ne, hdg_deg):
    """Rotate an NM (north, east) vector into the body frame (x = nose,
    y = starboard) and return unit (cos, sin) plus the vector's length.
    Matches ``IntruderObservation`` body-frame convention."""
    hdg = np.deg2rad(hdg_deg)
    n, e = float(vec_ne[0]), float(vec_ne[1])
    x_body = n * np.cos(hdg) + e * np.sin(hdg)
    y_body = -n * np.sin(hdg) + e * np.cos(hdg)
    r = float(np.hypot(x_body, y_body))
    if r < 1e-9:
        return 0.0, 0.0, 0.0
    return x_body / r, y_body / r, r


def geom_features(own_nm, own_hdg_deg, polys, n, distance_norm=170.0):
    """Body-frame polygon features for every obstacle, sorted nearest-first and
    padded to ``n`` slots.

    Parameters
    ----------
    own_nm : (2,) array
        Ownship position in the same local NM frame as ``polys`` (north, east).
    own_hdg_deg : float
        Ownship heading in degrees (aviation, clockwise from north).
    polys : list of (V_i, 2) arrays
        Precomputed obstacle rings from :func:`polygons_from_scenario`.
    n : int
        Number of obstacle slots (fixed observation width).
    distance_norm : float
        Divisor for the signed distance, in km (matches base ObstacleObservation).

    Returns
    -------
    dict of str -> (n,) float64 arrays, keyed by ``GEOM_KEYS``.
    """
    p = np.asarray(own_nm, dtype=np.float64)
    rows = []
    for verts in polys:
        near_vec, dist_nm = _nearest_boundary_vec(p, verts)
        inside = _point_in_poly(p, verts)
        signed_km = (-dist_nm if inside else dist_nm) * NM2KM
        n_cos, n_sin, _ = _to_body(near_vec, own_hdg_deg)
        if inside:
            # tangents are ill-defined from inside; fall back to the near bearing.
            l_cos, l_sin, r_cos, r_sin = n_cos, n_sin, n_cos, n_sin
        else:
            l_vec, r_vec = _tangent_vecs(p, verts)
            l_cos, l_sin, _ = _to_body(l_vec, own_hdg_deg)
            r_cos, r_sin, _ = _to_body(r_vec, own_hdg_deg)
        rows.append((abs(dist_nm), {
            "obstacle_signed_dist": signed_km / distance_norm,
            "obstacle_near_cos_bearing": n_cos,
            "obstacle_near_sin_bearing": n_sin,
            "obstacle_tanl_cos": l_cos,
            "obstacle_tanl_sin": l_sin,
            "obstacle_tanr_cos": r_cos,
            "obstacle_tanr_sin": r_sin,
            "obstacle_inside": 1.0 if inside else 0.0,
        }))

    rows.sort(key=lambda r: r[0])           # nearest boundary first
    out = {k: np.full(n, _PAD[k], dtype=np.float64) for k in GEOM_KEYS}
    for slot, (_, feat) in enumerate(rows[:n]):
        for k in GEOM_KEYS:
            out[k][slot] = feat[k]
    return out


class PolygonGeomMixin:
    """Adds the polygon-aware obstacle features to any Competition env (single-
    or multi-agent). The host env must provide ``self.n_obstacles``,
    ``self.scenario`` (set during ``reset``), and BlueSky-registered aircraft.

    Usage in a subclass:
      * ``__init__``  — after ``super().__init__()``, extend the observation
        space with :meth:`_geom_extend_space`.
      * ``_get_obs``  — merge :meth:`_geom_obs(ac_id)` into the base dict.

    Polygons are precomputed lazily on the first ``_geom_obs`` after each
    ``reset`` (detected by identity of ``self.scenario``), so no override of the
    inherited ``reset`` — whose internals already call ``_get_obs`` — is needed.
    """

    def _geom_extend_space(self, base_space):
        return spaces.Dict({**base_space.spaces, **geom_space(self.n_obstacles)})

    def _geom_ensure(self):
        if getattr(self, "_geom_scenario_ref", None) is not self.scenario:
            self._geom_center, self._geom_polys = polygons_from_scenario(self.scenario)
            self._geom_scenario_ref = self.scenario

    def _geom_obs(self, ac_id):
        self._geom_ensure()
        idx = bs.traf.id2idx(ac_id)
        own_nm = fn.latlong_to_nm(
            self._geom_center,
            np.array([bs.traf.lat[idx], bs.traf.lon[idx]], dtype=np.float64))
        return geom_features(own_nm, bs.traf.hdg[idx], self._geom_polys, self.n_obstacles)
