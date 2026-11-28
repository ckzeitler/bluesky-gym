"""``SA_TURN_ATTRIBUTION_ORDER.md`` §3-§4 -- how much of the candidate's single-agent
intrusion cost is accrued in events an intruder's turn caused.

Reads the 1 Hz state log ``scripts/diag_turn_attribution.py`` writes and reports the
order's four readings, its five acceptance checks, and the sensitivities §5 asks for.
Nothing here re-runs the simulator; every number is derived from the log, the routes file
(turn-detection cross-check only) and ``eval_wsa/geo6_seed0.csv`` (the counter of record).

The two conditions that define a turn-caused onset, both required (§0):

1. the responsible intruder **completed** a turn within ``W`` seconds before the onset;
2. the constant-velocity projection taken **just before that turn began** predicted the
   pair clearing 5 NM -- i.e. the straight-flight assumption was making a promise the turn
   then broke. (1) alone is an intruder that was coming anyway and adjusted heading en route.

Definitions pinned here rather than left to the reader:

* **turn** -- a maximal run of consecutive logged seconds with ``|bound(dhdg)| > 0.5`` deg/s.
  ``t_turn_start`` is the last second *before* the run (the heading was still steady there),
  ``t_turn_end`` the last second *in* it. Seconds where the intruder is absent from the sim
  break a run rather than joining across the gap.
* **onset / event / cost** -- from the scoring layer's own per-second LOS set: an onset is a
  rising edge for intruder ``j``, the event runs until ``j`` leaves the set, and its cost is
  the number of seconds in that run **with ``t >= 1``**. The ``t = 0`` sample is charged
  ``dt = 0`` by ``_update_metrics`` (it is an event but zero seconds), so counting it would
  overshoot exactly the spawn-LOS intruders.
* **condition (2)** -- constant-velocity closest point of approach from the logged ego and
  intruder state at ``t_turn_start - 1``, minimised over **unbounded** ``t >= 0``, clear at
  ``>= 5 NM``. Unbounded and 5 NM because the condition is a claim about the straight-flight
  *assumption*, not about the mask's 60 s / 5.5 NM certification -- that is Reading 3's job.
  The 60 s-horizon and 5.5 NM variants are reported as sensitivities, and ``t*`` is reported
  beside the distance, since "clear" at ``t* = 0`` on a diverging pair is a different claim
  from "clear" at ``t* = 200 s``.

Run (from repo root):
    python -m scripts.analyze_turn_attribution --states-dir eval_wsa/turn_attr \\
        --ref eval_wsa/geo6_seed0.csv --out-dir eval_wsa/turn_attr \\
        --plot docs/competition/sa_turn_attribution.html
"""
import argparse
import csv
import glob
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import pandas as pd

from core.tools import kwikqdrdist

NM2M = 1852.0
LOS_NM = 5.0
TURN_RATE_DEG_S = 0.5
W_GRID = (10, 20, 30, 45, 60, 90, 120, 180)
CLOSE_NM = (6.0, 8.0, 10.0)
BASE_CLOSE_NM = 8.0
MASK_HORIZON_S = 60.0          # the traffic mask's own lookahead, for the sensitivity
D_BLOCK_NM = 5.5               # the traffic mask's own block distance, likewise
N_SHUFFLE = 20


def _bound(a):
    """Signed difference in (-180, 180]. The 360->0 wrap silently splits turns otherwise."""
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def unit_ne(hdg_deg):
    """North/east unit vector for a heading, matching ``_intruder_state``'s frame."""
    r = np.deg2rad(hdg_deg)
    return np.array([np.cos(r), np.sin(r)])


def rel_ne(lat_a, lon_a, lat_b, lon_b):
    """b relative to a, in NM north/east, through the scoring layer's own ruler."""
    brg, d = kwikqdrdist(lat_a, lon_a, lat_b, lon_b)
    r = np.deg2rad(brg)
    return np.array([d * np.cos(r), d * np.sin(r)]), float(d)


def cv_cpa(ego, itr, horizon=None):
    """Constant-velocity CPA between two logged states.

    ``ego``/``itr`` are ``(lat, lon, hdg, tas)``. Returns ``(d_min_nm, t_star_s, d_now_nm)``
    with ``t_star`` clipped to ``[0, horizon]`` when a horizon is given and to ``t >= 0``
    otherwise. Speeds are TAS in m/s converted to NM/s, the same conversion the mask uses.
    """
    r, d_now = rel_ne(ego[0], ego[1], itr[0], itr[1])
    v = unit_ne(itr[2]) * (itr[3] / NM2M) - unit_ne(ego[2]) * (ego[3] / NM2M)
    vv = float(v @ v)
    if vv <= 1e-18:
        return d_now, 0.0, d_now
    t = -float(r @ v) / vv
    t = max(t, 0.0)
    if horizon is not None:
        t = min(t, float(horizon))
    return float(np.linalg.norm(r + v * t)), t, d_now


def detect_turns(t, hdg, present):
    """Maximal runs of |dhdg| > 0.5 deg/s, as ``(t_start, t_end, net_deg, abs_deg)``."""
    turns = []
    d = _bound(np.diff(hdg))
    ok = present[1:] & present[:-1] & np.isfinite(d)
    turning = ok & (np.abs(d) > TURN_RATE_DEG_S)
    k = 0
    n = len(turning)
    while k < n:
        if not turning[k]:
            k += 1
            continue
        j = k
        while j + 1 < n and turning[j + 1]:
            j += 1
        seg = d[k:j + 1]
        turns.append((int(t[k]), int(t[j + 1]), float(seg.sum()), float(np.abs(seg).sum())))
        k = j + 1
    return turns


def runs_of(mask):
    """Maximal runs of True as (start_index, end_index_inclusive)."""
    out, k, n = [], 0, len(mask)
    while k < n:
        if not mask[k]:
            k += 1
            continue
        j = k
        while j + 1 < n and mask[j + 1]:
            j += 1
        out.append((k, j))
        k = j + 1
    return out


def load_shards(states_dir):
    """Yield one episode at a time, in stream order, from the npz shards."""
    paths = sorted(glob.glob(os.path.join(states_dir, "states_geo6_*.npz")))
    if not paths:
        raise SystemExit(f"no shards in {states_dir}")
    for path in paths:
        z = np.load(path)
        ep = z["ep"]
        for e in np.unique(ep):
            m = ep == e
            yield int(e), {k: z[k][m] for k in
                           ("t", "dec", "exec_clear", "traffic_yield", "ego",
                            "int_lat", "int_lon", "int_hdg", "int_tas", "int_los")}


def analyse(states_dir, routes_path):
    """One streaming pass: counters, turns, onsets, close approaches, kept pair series."""
    routes = json.load(open(routes_path)) if os.path.exists(routes_path) else {}
    per_ep = []            # derived counters, for §4.1
    onsets = []            # one record per onset
    approaches = []        # one record per (episode, intruder) close-approach candidate
    turns_by_track = {}    # (ep, slot) -> list of turns
    series = {}            # (ep, slot) -> arrays kept for the shuffle control / Reading 3
    los_check = dict(los_ge5=0, nolos_lt5=0, cells=0)
    route_check = []

    for ep, d in load_shards(states_dir):
        t = d["t"].astype(np.int64)
        order = np.argsort(t, kind="stable")
        t = t[order]
        if not np.array_equal(t, np.arange(len(t))):
            raise SystemExit(f"episode {ep}: log seconds are not 0..T contiguous")
        ego = d["ego"][order]
        lat, lon = d["int_lat"][order], d["int_lon"][order]
        hdg, tas = d["int_hdg"][order], d["int_tas"][order]
        los = d["int_los"][order].astype(bool)
        dec, clear = d["dec"][order], d["exec_clear"][order]
        present = np.isfinite(lat)

        # scored counters, re-derived from the log (§4.1)
        prev = np.zeros(los.shape[1], dtype=bool)
        ev = 0
        for k in range(len(t)):
            ev += int((los[k] & ~prev).sum())
            prev = los[k]
        per_ep.append(dict(episode_index=ep, intrusion_events=ev,
                           intrusion_time=float(los[1:].sum()), flight_time=float(t[-1])))

        # distance to every intruder, every second, on the scoring layer's ruler
        dist = np.full(lat.shape, np.nan)
        for s in range(lat.shape[1]):
            m = present[:, s]
            if not m.any():
                continue
            _, dd = kwikqdrdist(ego[m, 0], ego[m, 1], lat[m, s], lon[m, s])
            dist[m, s] = dd
        # geometry self-check: the LOS set is exactly the sub-5 NM set
        fin = np.isfinite(dist)
        los_check["cells"] += int(fin.sum())
        los_check["los_ge5"] += int((los & fin & (dist >= LOS_NM)).sum())
        los_check["nolos_lt5"] += int((~los & fin & (dist < LOS_NM)).sum())

        for s in range(lat.shape[1]):
            m = present[:, s]
            if not m.any():
                continue
            trk = detect_turns(t, hdg[:, s], m)
            turns_by_track[(ep, s)] = trk

            # §3.1 route cross-check
            r = routes.get(str(ep), routes.get(ep, []))
            if s < len(r):
                wp = np.asarray(r[s]["waypoints"], dtype=np.float64)
                b1, leg1 = kwikqdrdist(wp[0, 0], wp[0, 1], wp[1, 0], wp[1, 1])
                # The route's own geometric turn at waypoint 1 -- the thing the detector
                # is supposed to find, and the yardstick for both its magnitude agreement
                # and the sub-degree turns it cannot see.
                if len(wp) >= 3:
                    b2, _ = kwikqdrdist(wp[1, 0], wp[1, 1], wp[2, 0], wp[2, 1])
                    route_turn = float(_bound(b2 - b1))
                else:
                    route_turn = np.nan
                spd_route = float(r[s]["speed"])
                tas_med = float(np.nanmedian(tas[m, s]))
                # time to reach waypoint 1 from the log itself: the second at which the
                # intruder is closest to it. Independent of both speed conventions.
                _, dwp = kwikqdrdist(lat[m, s], lon[m, s], wp[1, 0], wp[1, 1])
                t_wp1 = int(t[m][int(np.argmin(dwp))])
                # A 3-waypoint track that never gets near waypoint 1 -- deleted from the
                # sim, or the episode ended first -- has no turn to detect, which is a
                # different thing from the detector missing one.
                min_wp1 = float(np.min(dwp))
                route_check.append(dict(
                    episode_index=ep, slot=s, n_waypoints=len(wp), n_turns=len(trk),
                    leg1_nm=float(leg1), route_speed_ms=spd_route, tas_median_ms=tas_med,
                    t_pred_route=float(leg1) * NM2M / spd_route,
                    t_pred_tas=float(leg1) * NM2M / tas_med,
                    t_wp1_log=t_wp1, min_dist_wp1_nm=min_wp1, route_turn_deg=route_turn,
                    present_s=int(m.sum()), last_present_t=int(t[m][-1]),
                    episode_len=int(t[-1]),
                    t_turn_mid=(0.5 * (trk[0][0] + trk[0][1]) if len(trk) == 1 else np.nan),
                    turn_deg=(trk[0][2] if len(trk) == 1 else np.nan)))

            # close approaches (Reading 2's denominator)
            dm = dist[:, s]
            if np.isfinite(dm).any():
                kmin = int(np.nanargmin(dm))
                approaches.append(dict(episode_index=ep, slot=s, d_min_nm=float(dm[kmin]),
                                       t_cpa=int(t[kmin])))

            # onsets and events
            ev_runs = runs_of(los[:, s])
            for k0, k1 in ev_runs:
                t_on = int(t[k0])
                cost = int(sum(1 for k in range(k0, k1 + 1) if t[k] >= 1))
                prior = [x for x in trk if x[1] < t_on]
                rec = dict(episode_index=ep, slot=s, t_on=t_on, t_end=int(t[k1]),
                           cost_s=cost, d_at_onset=float(dist[k0, s]),
                           exec_clear=int(clear[k0]), dec=int(dec[k0]),
                           n_turns_before=len(prior))
                # Fixed-lookback projections, for every onset. §4.4 asks whether onsets
                # that are not turn-preceded were ordinary *predicted* conflicts; asking
                # that one second before the onset is close to vacuous (the pair is a
                # second from 5 NM and closing), so the same question is asked 30 s and
                # 60 s out, where a constant-velocity projection is a real claim.
                for lb in (30, 60):
                    kb = max(t_on - lb, 0)
                    if np.isfinite(lat[kb, s]):
                        dmb, tsb, dnb = cv_cpa(ego[kb], (lat[kb, s], lon[kb, s],
                                                         hdg[kb, s], tas[kb, s]))
                    else:
                        dmb = tsb = dnb = np.nan
                    rec[f"cpa_lb{lb}_nm"] = dmb
                    rec[f"range_lb{lb}_nm"] = dnb
                    rec[f"lookback{lb}_available"] = int(t_on >= lb)
                if prior:
                    ts, te, net, tot = prior[-1]
                    k_eval = max(ts - 1, 0)
                    dmin, tstar, dnow = cv_cpa(ego[k_eval], (lat[k_eval, s], lon[k_eval, s],
                                                             hdg[k_eval, s], tas[k_eval, s]))
                    dmin_h, tstar_h, _ = cv_cpa(ego[k_eval], (lat[k_eval, s], lon[k_eval, s],
                                                              hdg[k_eval, s], tas[k_eval, s]),
                                                horizon=MASK_HORIZON_S)
                    rec.update(t_turn_start=ts, t_turn_end=te, turn_net_deg=net,
                               turn_abs_deg=tot, lag_s=t_on - te, t_eval=int(k_eval),
                               cpa_nm=dmin, cpa_tstar=tstar, range_at_eval_nm=dnow,
                               cpa60_nm=dmin_h, cpa60_tstar=tstar_h)
                else:
                    # No completed turn: condition (2)'s evaluation point does not exist.
                    # §4.4 is run on this subset against a fixed reference instead -- the
                    # last logged second before the onset.
                    k_eval = max(t_on - 1, 0)
                    dmin, tstar, dnow = cv_cpa(ego[k_eval], (lat[k_eval, s], lon[k_eval, s],
                                                             hdg[k_eval, s], tas[k_eval, s]))
                    rec.update(t_turn_start=np.nan, t_turn_end=np.nan, turn_net_deg=np.nan,
                               turn_abs_deg=np.nan, lag_s=np.nan, t_eval=int(k_eval),
                               cpa_nm=np.nan, cpa_tstar=np.nan, range_at_eval_nm=dnow,
                               cpa60_nm=np.nan, cpa60_tstar=np.nan,
                               cpa_ref_nm=dmin, cpa_ref_tstar=tstar)
                onsets.append(rec)
                # Copies, not views: a view keeps the whole episode's (T, 10) arrays
                # alive for every episode that has an onset.
                series[(ep, s)] = dict(ego=ego, lat=lat[:, s].copy(),
                                       lon=lon[:, s].copy(), hdg=hdg[:, s].copy(),
                                       tas=tas[:, s].copy(), t=t)

    return (pd.DataFrame(per_ep), pd.DataFrame(onsets), pd.DataFrame(approaches),
            turns_by_track, series, los_check, pd.DataFrame(route_check))


# ------------------------------------------------------------------- readings
def reading1(onsets, w_grid=W_GRID, cpa_col="cpa_nm", clear_nm=LOS_NM):
    """Share of intrusion cost from onsets satisfying (1) and (1)&(2), per window."""
    total_cost = float(onsets.cost_s.sum())
    avoidable = float(onsets.loc[onsets.t_on > 0, "cost_s"].sum())
    n_tot = len(onsets)
    # Spawn-LOS onsets (t_on = 0) cannot satisfy condition (1) -- no turn can have
    # completed before the first logged second -- so they are structural zeros in the
    # numerator. Reading 2's denominator has no such exclusion, which makes the
    # avoidable-basis share the unit-consistent one to divide by a base rate.
    n_avoid = int((onsets.t_on > 0).sum())
    rows = []
    for w in w_grid:
        c1 = onsets.lag_s.notna() & (onsets.lag_s <= w)
        c2 = onsets[cpa_col] >= clear_nm
        both = c1 & c2
        rows.append(dict(
            W=w,
            n_c1=int(c1.sum()), cost_c1=float(onsets.cost_s[c1].sum()),
            share_cost_c1=float(onsets.cost_s[c1].sum()) / total_cost,
            share_onsets_c1=float(c1.sum()) / n_tot,
            n_both=int(both.sum()), cost_both=float(onsets.cost_s[both].sum()),
            share_cost_both=float(onsets.cost_s[both].sum()) / total_cost,
            share_onsets_both=float(both.sum()) / n_tot,
            share_onsets_c1_avoidable=float((c1 & (onsets.t_on > 0)).sum()) / n_avoid,
            share_onsets_both_avoidable=float((both & (onsets.t_on > 0)).sum()) / n_avoid,
            share_avoidable_cost_both=(float(onsets.cost_s[both & (onsets.t_on > 0)].sum())
                                       / avoidable if avoidable else np.nan)))
    return pd.DataFrame(rows)


def reading2(approaches, turns_by_track, w_grid=W_GRID, close_nm=BASE_CLOSE_NM):
    """Share of close approaches whose intruder completed a turn within W before t_cpa."""
    sub = approaches[approaches.d_min_nm < close_nm]
    lags = []
    for r in sub.itertuples():
        trk = turns_by_track.get((r.episode_index, r.slot), [])
        prior = [x for x in trk if x[1] < r.t_cpa]
        lags.append(r.t_cpa - prior[-1][1] if prior else np.inf)
    lags = np.asarray(lags, dtype=np.float64)
    return pd.DataFrame([dict(W=w, n_close=len(sub),
                              n_turn=int((lags <= w).sum()),
                              share=float((lags <= w).mean()) if len(sub) else np.nan)
                         for w in w_grid])


def shuffle_control(onsets, turns_by_track, series, w=60, n_perm=N_SHUFFLE, seed=20260904):
    """§4.5: permute turn times across intruder tracks and recompute Reading 1 at one W.

    A dedicated ``Generator`` -- never ``env.np_random`` -- and a distribution over
    permutations rather than a single draw, since one draw over 293 onsets is noise.
    Condition (2) is re-evaluated at the *donor's* turn start in the onset's own logged
    trajectory; a donor turn start beyond that episode's length has no evaluation point
    and is counted as not satisfying (2), reported alongside.
    """
    rng = np.random.default_rng(seed)
    tracks = sorted(turns_by_track)
    # Donors are *all* tracks, not only the ones carrying a turn. Roughly half the
    # population (the two-waypoint routes) never turns, and a donor pool restricted to
    # turners would be the null "every intruder turns, at a random time" -- which roughly
    # doubles the null's condition-(1) rate and is not the null this control is for.
    donors = list(tracks)
    total_cost = float(onsets.cost_s.sum())
    out = []
    for _ in range(n_perm):
        perm = rng.permutation(len(donors))
        mapping = {tracks[i]: donors[perm[i % len(donors)]] for i in range(len(tracks))}
        cost1 = cost_both = 0.0
        n1 = nboth = n_undef = 0
        for r in onsets.itertuples():
            key = (r.episode_index, r.slot)
            trk = turns_by_track.get(mapping.get(key, key), [])
            prior = [x for x in trk if x[1] < r.t_on]
            if not prior:
                continue
            ts, te = prior[-1][0], prior[-1][1]
            if r.t_on - te > w:
                continue
            n1 += 1
            cost1 += r.cost_s
            ser = series[key]
            k_eval = max(ts - 1, 0)
            if k_eval >= len(ser["t"]) or not np.isfinite(ser["lat"][k_eval]):
                n_undef += 1
                continue
            dmin, _, _ = cv_cpa(ser["ego"][k_eval], (ser["lat"][k_eval], ser["lon"][k_eval],
                                                     ser["hdg"][k_eval], ser["tas"][k_eval]))
            if dmin >= LOS_NM:
                nboth += 1
                cost_both += r.cost_s
        out.append(dict(n_c1=n1, share_cost_c1=cost1 / total_cost, n_both=nboth,
                        share_cost_both=cost_both / total_cost, n_undefined=n_undef))
    return pd.DataFrame(out)


# --------------------------------------------------------------------- output
def svg_plot(r1, r2_by_thresh, path, title):
    """Hand-rolled SVG, no external dependencies -- the constraint every chart here has."""
    W, H, PAD = 900, 430, 70
    pw, ph = W - 2 * PAD, H - 2 * PAD - 40
    xs = [row.W for row in r1.itertuples()]
    xmax = max(xs)
    ymax = max([r1.share_cost_c1.max(), r1.share_cost_both.max(),
                r1.share_onsets_c1_avoidable.max()]
               + [d.share.max() for d in r2_by_thresh.values()]) * 1.15 + 1e-9
    sx = lambda v: PAD + pw * v / xmax
    sy = lambda v: PAD + 30 + ph - ph * v / ymax
    body = [f"<title>{title}</title>",
            f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" '
            f'style="background:#fff;font-family:sans-serif">',
            f'<text x="{PAD}" y="26" font-size="15" font-weight="600">{title}</text>',
            f'<rect x="{PAD}" y="{PAD + 30}" width="{pw}" height="{ph}" fill="none" '
            f'stroke="#ddd"/>']
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        v = ymax * frac
        body.append(f'<line x1="{PAD}" y1="{sy(v):.1f}" x2="{PAD + pw}" y2="{sy(v):.1f}" '
                    f'stroke="#eee"/>'
                    f'<text x="{PAD - 8}" y="{sy(v) + 4:.1f}" font-size="10" fill="#666" '
                    f'text-anchor="end">{100 * v:.1f}%</text>')
    for x in xs:
        body.append(f'<text x="{sx(x):.1f}" y="{PAD + 30 + ph + 16}" font-size="10" '
                    f'fill="#666" text-anchor="middle">{x}</text>')
    body.append(f'<text x="{PAD + pw / 2}" y="{H - 12}" font-size="11" fill="#444" '
                f'text-anchor="middle">W (seconds before onset / CPA)</text>')

    def line(ys, colour, dash=""):
        pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(xs, ys))
        return (f'<polyline points="{pts}" fill="none" stroke="{colour}" stroke-width="2" '
                f'{dash}/>' + "".join(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="2.5" '
                                      f'fill="{colour}"/>' for x, y in zip(xs, ys)))

    legend = [("cost share, condition (1) only", "#1f77b4", "", r1.share_cost_c1.values),
              ("cost share, (1) and (2)", "#d62728", "", r1.share_cost_both.values),
              ("onset share, (1), avoidable onsets", "#2ca02c", "",
               r1.share_onsets_c1_avoidable.values)]
    for i, (thr, d) in enumerate(sorted(r2_by_thresh.items())):
        legend.append((f"base rate, close approach < {thr:g} NM", "#7f7f7f",
                       f'stroke-dasharray="{4 + 3 * i},{3 + 2 * i}"', d.share.values))
    for lbl, col, dash, ys in legend:
        body.append(line(ys, col, dash))
    for i, (lbl, col, _dash, _ys) in enumerate(legend):
        y = PAD + 34 + 16 * i
        body.append(f'<rect x="{PAD + pw - 250}" y="{y - 9}" width="10" height="10" '
                    f'fill="{col}"/><text x="{PAD + pw - 235}" y="{y}" font-size="11">'
                    f'{lbl}</text>')
    body.append("</svg>")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    open(path, "w").write("\n".join(body))
    return path


def md_table(df, cols=None, fmt=None):
    cols = cols or list(df.columns)
    fmt = fmt or {}
    head = "| " + " | ".join(cols) + " |"
    rule = "|" + "|".join("---" for _ in cols) + "|"
    rows = []
    for r in df.itertuples():
        cells = []
        for c in cols:
            v = getattr(r, c)
            f = fmt.get(c)
            cells.append(f(v) if f else (f"{v:g}" if isinstance(v, (int, float, np.floating))
                                         else str(v)))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([head, rule] + rows)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--states-dir", default="eval_wsa/turn_attr")
    p.add_argument("--ref", default="eval_wsa/geo6_seed0.csv")
    p.add_argument("--out-dir", default="eval_wsa/turn_attr")
    p.add_argument("--plot", default="docs/competition/sa_turn_attribution.html")
    p.add_argument("--expect-onsets", type=int, default=293)
    args = p.parse_args()

    per_ep, onsets, approaches, turns, series, los_check, route_check = analyse(
        args.states_dir, os.path.join(args.states_dir, "routes.json"))
    ref = pd.read_csv(args.ref)
    run = pd.read_csv(os.path.join(args.states_dir, "episodes.csv"))

    report = {}

    # --- §4.1 exact counter reproduction ------------------------------------
    j = per_ep.merge(ref[["episode_index", "intrusion_events", "intrusion_time",
                          "flight_time"]], on="episode_index", suffixes=("_log", "_ref"))
    mism_ev = int((j.intrusion_events_log != j.intrusion_events_ref).sum())
    mism_tm = int((j.intrusion_time_log != j.intrusion_time_ref).sum())
    mism_ft = int((j.flight_time_log != j.flight_time_ref).sum())
    rerun_cols = ["waypoint_reached", "flight_time", "intrusion_events", "intrusion_time",
                  "restricted_area_events", "time_in_restricted_area",
                  "sector_exit_events", "time_outside_sector", "decision_steps",
                  "traffic_mask_miss"]
    # Aligned on episode_index rather than positionally, so a short smoke run compares
    # its own episodes against the record instead of failing on shape.
    ref_a = ref.set_index("episode_index").loc[run.episode_index, rerun_cols]
    rerun_mismatch = int((run[rerun_cols].values != ref_a.values).sum())
    report["check1_counter_reproduction"] = dict(
        episodes=len(j), event_mismatches=mism_ev, time_mismatches=mism_tm,
        flight_time_mismatches=mism_ft, cells=2 * len(j),
        rerun_vs_record_cells=int(run[rerun_cols].size), rerun_mismatches=rerun_mismatch,
        derived_events=int(per_ep.intrusion_events.sum()),
        derived_time=float(per_ep.intrusion_time.sum()),
        record_events=int(ref.intrusion_events.sum()),
        record_time=float(ref.intrusion_time.sum()))
    report["los_set_geometry_check"] = los_check

    # --- §4.2 turn-detection negative control -------------------------------
    rc = route_check
    two, three = rc[rc.n_waypoints == 2], rc[rc.n_waypoints == 3]
    other = rc[~rc.n_waypoints.isin((2, 3))]
    err_route = (three.t_turn_mid - three.t_pred_route)
    err_tas = (three.t_turn_mid - three.t_pred_tas)
    err_wp = (three.t_turn_mid - three.t_wp1_log)
    report["check2_turn_detection"] = dict(
        n_tracks=len(rc), n_2wp=len(two), n_3wp=len(three), n_other_wp=len(other),
        two_wp_with_a_turn=int((two.n_turns > 0).sum()),
        three_wp_with_exactly_one_turn=int((three.n_turns == 1).sum()),
        three_wp_with_zero_turns=int((three.n_turns == 0).sum()),
        three_wp_with_multiple_turns=int((three.n_turns > 1).sum()),
        route_speed_err_median=float(err_route.median()),
        route_speed_within_5s=int((err_route.abs() <= 5).sum()),
        tas_err_median=float(err_tas.median()),
        tas_within_5s=int((err_tas.abs() <= 5).sum()),
        wp1_err_median=float(err_wp.median()),
        wp1_within_5s=int((err_wp.abs() <= 5).sum()),
        n_3wp_one_turn_scored=int(three.t_turn_mid.notna().sum()),
        # The zero-turn three-waypoint tracks, partitioned: never reached the waypoint /
        # reached it in the last 5 s of the log / route turn too small to see.
        zero_turn_never_reached=int((three[three.n_turns == 0].min_dist_wp1_nm
                                     >= 1.0).sum()),
        zero_turn_reached_at_log_end=int(((three.n_turns == 0)
                                          & (three.min_dist_wp1_nm < 1.0)
                                          & (three.episode_len - three.t_wp1_log <= 5)
                                          ).sum()),
        zero_turn_reached_small_route_turn=int(((three.n_turns == 0)
                                                & (three.min_dist_wp1_nm < 1.0)
                                                & (three.episode_len - three.t_wp1_log > 5)
                                                & (three.route_turn_deg.abs() <= 2.0)).sum()),
        zero_turn_unexplained=int(((three.n_turns == 0)
                                   & (three.min_dist_wp1_nm < 1.0)
                                   & (three.episode_len - three.t_wp1_log > 5)
                                   & (three.route_turn_deg.abs() > 2.0)).sum()),
        zero_turn_reached_route_turn_median=float(
            three.loc[(three.n_turns == 0) & (three.min_dist_wp1_nm < 1.0),
                      "route_turn_deg"].abs().median()),
        detected_minus_route_turn_median=float(
            (three.loc[three.n_turns == 1, "turn_deg"]
             - three.loc[three.n_turns == 1, "route_turn_deg"]).median()),
        detected_minus_route_turn_p05=float(
            (three.loc[three.n_turns == 1, "turn_deg"]
             - three.loc[three.n_turns == 1, "route_turn_deg"]).quantile(0.05)),
        detected_minus_route_turn_p95=float(
            (three.loc[three.n_turns == 1, "turn_deg"]
             - three.loc[three.n_turns == 1, "route_turn_deg"]).quantile(0.95)),
        detected_minus_route_turn_over_2deg=int(
            ((three.loc[three.n_turns == 1, "turn_deg"]
              - three.loc[three.n_turns == 1, "route_turn_deg"]).abs() > 2.0).sum()),
        tas_over_route_speed_median=float((rc.tas_median_ms / rc.route_speed_ms).median()),
        tas_over_route_speed_median_3wp=float((three.tas_median_ms
                                               / three.route_speed_ms).median()),
        turn_deg_median=float(three.turn_deg.abs().median()),
        turn_deg_p90=float(three.turn_deg.abs().quantile(0.9)))

    # --- §4.3 onset count ---------------------------------------------------
    report["check3_onsets"] = dict(n_onsets=len(onsets), expected=args.expect_onsets,
                                  total_cost_s=float(onsets.cost_s.sum()),
                                  spawn_los_onsets=int((onsets.t_on == 0).sum()),
                                  onsets_with_prior_turn=int(onsets.lag_s.notna().sum()))

    # --- Readings 1, 2 ------------------------------------------------------
    r1 = reading1(onsets)
    r1_60 = reading1(onsets, cpa_col="cpa60_nm")
    r1_55 = reading1(onsets, clear_nm=D_BLOCK_NM)
    r2 = {thr: reading2(approaches, turns, close_nm=thr) for thr in CLOSE_NM}
    base = r2[BASE_CLOSE_NM].share.replace(0, np.nan)
    lift = pd.DataFrame(dict(
        W=r1.W, share_onsets_c1=r1.share_onsets_c1,
        share_onsets_c1_avoidable=r1.share_onsets_c1_avoidable, base=base,
        lift_c1_avoidable=r1.share_onsets_c1_avoidable / base,
        lift_c1_all=r1.share_onsets_c1 / base,
        lift_cost_both=r1.share_cost_both / base))

    # --- Reading 3: the mask's own view at W = 60 ---------------------------
    c1_60 = onsets.lag_s.notna() & (onsets.lag_s <= 60)
    both_60 = c1_60 & (onsets.cpa_nm >= LOS_NM)
    report["reading3_mask_view_W60"] = dict(
        n_turn_caused=int(both_60.sum()),
        mask_declared_clear=int((onsets.exec_clear[both_60] == 1).sum()),
        mask_blocked_or_undefined=int((onsets.exec_clear[both_60] != 1).sum()),
        all_onsets_mask_clear=int((onsets.exec_clear == 1).sum()),
        record_traffic_mask_miss=int(ref.traffic_mask_miss.sum()),
        decision_windows_with_a_clear_onset=int(
            onsets[onsets.exec_clear == 1].groupby(
                ["episode_index", "dec"]).ngroups))

    # --- Reading 4: where the cost sits --------------------------------------
    spawn = onsets.t_on == 0
    report["reading4_cost_split"] = dict(
        total_cost=float(onsets.cost_s.sum()),
        spawn_los_cost=float(onsets.cost_s[spawn].sum()),
        avoidable_cost=float(onsets.cost_s[~spawn].sum()),
        turn_caused_cost_W60=float(onsets.cost_s[both_60].sum()),
        turn_caused_cost_W60_share_total=float(onsets.cost_s[both_60].sum()
                                               / onsets.cost_s.sum()),
        turn_caused_cost_W60_share_avoidable=float(
            onsets.cost_s[both_60 & ~spawn].sum() / onsets.cost_s[~spawn].sum()))

    # --- §4.4 condition-(2) sanity ------------------------------------------
    far = onsets.lag_s.notna() & (onsets.lag_s > max(W_GRID))
    noturn = onsets.lag_s.isna()
    report["check4_condition2_sanity"] = dict(
        n_with_turn_beyond_max_W=int(far.sum()),
        of_those_projected_clear=int((onsets.cpa_nm[far] >= LOS_NM).sum()),
        of_those_projected_conflicting=int((onsets.cpa_nm[far] < LOS_NM).sum()),
        median_cpa_nm=float(onsets.cpa_nm[far].median()) if far.any() else np.nan,
        n_no_completed_turn=int(noturn.sum()),
        no_turn_ref_projected_clear=int((onsets.cpa_ref_nm[noturn] >= LOS_NM).sum()),
        no_turn_ref_median_cpa_nm=float(onsets.cpa_ref_nm[noturn].median())
        if noturn.any() else np.nan,
        no_turn_30s_out_clear=int((onsets.cpa_lb30_nm[noturn] >= LOS_NM).sum()),
        no_turn_30s_out_median_cpa_nm=float(onsets.cpa_lb30_nm[noturn].median()),
        no_turn_60s_out_clear=int((onsets.cpa_lb60_nm[noturn] >= LOS_NM).sum()),
        no_turn_60s_out_median_cpa_nm=float(onsets.cpa_lb60_nm[noturn].median()),
        no_turn_60s_out_n_with_full_lookback=int(onsets.lookback60_available[noturn].sum()),
        far_turn_60s_out_clear=int((onsets.cpa_lb60_nm[far] >= LOS_NM).sum()),
        far_turn_60s_out_median_cpa_nm=float(onsets.cpa_lb60_nm[far].median())
        if far.any() else np.nan,
        far_turn_median_lag_s=float(onsets.lag_s[far].median()) if far.any() else np.nan)

    # --- §4.5 shuffle control -----------------------------------------------
    sh = shuffle_control(onsets, turns, series)
    report["check5_shuffle_control_W60"] = dict(
        n_permutations=len(sh),
        observed_share_cost_both=float(r1.loc[r1.W == 60, "share_cost_both"].iloc[0]),
        observed_share_onsets_c1=float(r1.loc[r1.W == 60, "share_onsets_c1"].iloc[0]),
        shuffled_share_cost_both_mean=float(sh.share_cost_both.mean()),
        shuffled_share_cost_both_sd=float(sh.share_cost_both.std(ddof=1)),
        shuffled_share_cost_c1_mean=float(sh.share_cost_c1.mean()),
        shuffled_n_c1_mean=float(sh.n_c1.mean()),
        shuffled_n_both_mean=float(sh.n_both.mean()),
        shuffled_undefined_mean=float(sh.n_undefined.mean()),
        base_rate_W60=float(r2[BASE_CLOSE_NM].loc[r2[BASE_CLOSE_NM].W == 60,
                                                  "share"].iloc[0]))

    os.makedirs(args.out_dir, exist_ok=True)
    onsets.to_csv(os.path.join(args.out_dir, "onsets.csv"), index=False)
    r1.to_csv(os.path.join(args.out_dir, "reading1.csv"), index=False)
    r1_60.to_csv(os.path.join(args.out_dir, "reading1_horizon60.csv"), index=False)
    r1_55.to_csv(os.path.join(args.out_dir, "reading1_clear55.csv"), index=False)
    for thr, d in r2.items():
        d.to_csv(os.path.join(args.out_dir, f"reading2_{thr:g}nm.csv"), index=False)
    lift.to_csv(os.path.join(args.out_dir, "lift.csv"), index=False)
    sh.to_csv(os.path.join(args.out_dir, "shuffle.csv"), index=False)
    route_check.to_csv(os.path.join(args.out_dir, "route_check.csv"), index=False)
    with open(os.path.join(args.out_dir, "report.json"), "w") as fh:
        json.dump(report, fh, indent=2, default=float)

    if args.plot:
        svg_plot(r1, r2, args.plot,
                 "turn-caused share of single-agent intrusion cost, against base rate")

    print(json.dumps(report, indent=2, default=float))
    print("\nReading 1\n" + md_table(r1))
    print(f"\nReading 2 (< {BASE_CLOSE_NM:g} NM)\n" + md_table(r2[BASE_CLOSE_NM]))
    print("\nLift\n" + md_table(lift))
    print("\nSensitivity: 60 s horizon\n" + md_table(r1_60))
    print("\nSensitivity: 5.5 NM clear threshold\n" + md_table(r1_55))


if __name__ == "__main__":
    main()
