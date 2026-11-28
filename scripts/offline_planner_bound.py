"""
D4 (IMPROVEMENT_PLAN.md Sec.4): privileged offline planner for the achievable-floor bound.

For BOUNDING ONLY. Never wired into _get_obs, never a candidate submission
policy -- it reads env.scenario.intruder_routes and real obstacle polygons
directly, both explicitly off-limits for _get_obs per CLAUDE.md's information-
boundary section. The question this answers: of the ~221.6-unit safety cost
documented in IMPROVEMENT_PLAN.md Sec.1.1 (seed-42, official eval), how much is
actually reducible? If a privileged greedy controller lands near the reported
navigation ceiling (~150), most of the cost is irreducible given the scenario
distribution and RL is not leaving much on the table. If it lands much lower
(~30), the RL is leaving most of it on the table and effort should go there
instead of anywhere else in this plan.

Method: a receding-horizon greedy controller. At every real decision step (same
cadence as any trained policy -- action_frequency seconds), it scores a small
grid of (heading, speed) actions by a straight-line, constant-velocity lookahead
against the REAL polygon geometry and ALL intruders' real current kinematic
state (position/heading/speed read from bs.traf, which is exact -- these are
real BlueSky aircraft on fixed non-reactive routes, not a modeled forecast),
and picks the lowest-cost candidate. This is NOT a global trajectory optimizer:
it is greedy and its lookahead uses a simplified constant-velocity/constant-
heading model for the ego (real dynamics -- turn-rate limits etc. -- still
apply when the chosen action is actually executed via the standard
HeadingAction/SpeedAction through env.step()). It therefore UNDERSTATES the
true achievable floor (a real optimizer could do at least this well, likely
better) -- if anything this script's numbers are conservative in the direction
of "less headroom than actually exists," which is the safe direction for a
one-sided bound.

Run (from repo root):
    python -m scripts.offline_planner_bound --eval-seed 42 --episodes 100 \
        --out eval_planner/floor_bound_seed42.csv
"""
import argparse
import csv
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import bluesky as bs
from shapely.geometry import Polygon, LineString, Point

from bluesky_gym.envs.competition_env import CompetitionEnv
from bluesky_gym.envs.common import functions as fn
from core.tools import kwikqdrdist

METRIC_KEYS = [
    "waypoint_reached", "flight_time",
    "intrusion_events", "intrusion_time",
    "restricted_area_events", "time_in_restricted_area",
    "sector_exit_events", "time_outside_sector",
    "total_reward",
]

INTRUSION_NM = 5.0
NM2M = 1852.0
# measured realized ΔCAS/unit action on unsaturated steps (DIAGNOSTICS.md D3);
# used only to score candidates, not to command the sim (env.step() applies
# the real SpeedAction, real dynamics apply regardless of this estimate).
DCAS_PER_UNIT = 3.43


class PrivilegedPlanner:
    """Greedy receding-horizon controller with full scenario information.

    Precomputes obstacle/sector polygons (NM frame, static for the episode)
    at reset; scores a (heading, speed) action grid each decision step.
    """

    def __init__(self, d_heading=45.0, horizon_s=60.0,
                 n_hdg=9, spd_choices=(-1.0, 0.0, 1.0)):
        self.d_heading = d_heading
        self.horizon_s = horizon_s
        self.hdg_grid = np.linspace(-1.0, 1.0, n_hdg)
        self.spd_choices = spd_choices
        self._center = None
        self._obstacle_polys = []
        self._sector_poly = None

    def reset(self, env):
        center = np.array(env.scenario.center)
        self._center = center
        self._obstacle_polys = []
        for obs in env.scenario.obstacles:
            verts_nm = [fn.latlong_to_nm(center, np.array(v)) for v in obs.vertices]
            self._obstacle_polys.append(Polygon(verts_nm))
        self._sector_poly = Polygon(
            [fn.latlong_to_nm(center, np.array(v)) for v in env.scenario.sector])

    def _path_hazard_cost(self, p0_nm, p1_nm):
        """Penalize a straight-line move (NM frame) that enters an obstacle or
        leaves the sector; larger penalty the earlier along the segment."""
        seg = LineString([tuple(p0_nm), tuple(p1_nm)])
        cost = 0.0
        for poly in self._obstacle_polys:
            if seg.intersects(poly):
                inter = seg.intersection(poly)
                # fraction of the segment length before first contact
                first_pt = np.array(inter.coords[0]) if hasattr(inter, "coords") and len(inter.coords) \
                    else np.array(seg.coords[0])
                frac = np.linalg.norm(first_pt - p0_nm) / max(seg.length, 1e-6)
                cost += 100.0 * (1.0 - frac)
        if not self._sector_poly.contains(Point(p1_nm)):
            cost += 50.0
        return cost

    def _intruder_cost(self, ac_idx, cand_hdg, cand_spd):
        own_lat, own_lon = bs.traf.lat[ac_idx], bs.traf.lon[ac_idx]
        vx_own = np.cos(np.deg2rad(cand_hdg)) * cand_spd
        vy_own = np.sin(np.deg2rad(cand_hdg)) * cand_spd
        cost = 0.0
        for i in range(len(bs.traf.id)):
            if i == ac_idx:
                continue
            qdr, dist_nm = kwikqdrdist(own_lat, own_lon, bs.traf.lat[i], bs.traf.lon[i])
            dist_m = dist_nm * NM2M
            dx = dist_m * np.cos(np.deg2rad(qdr))
            dy = dist_m * np.sin(np.deg2rad(qdr))
            vx_i = np.cos(np.deg2rad(bs.traf.hdg[i])) * bs.traf.tas[i]
            vy_i = np.sin(np.deg2rad(bs.traf.hdg[i])) * bs.traf.tas[i]
            dvx, dvy = vx_i - vx_own, vy_i - vy_own
            dv2 = dvx ** 2 + dvy ** 2
            if dv2 < 1e-6:
                tcpa, dcpa = np.inf, dist_m
            else:
                tcpa = -(dx * dvx + dy * dvy) / dv2
                if tcpa < 0:
                    tcpa, dcpa = np.inf, dist_m
                else:
                    dcpa = np.sqrt((dx + tcpa * dvx) ** 2 + (dy + tcpa * dvy) ** 2)
            if tcpa <= self.horizon_s and dcpa < INTRUSION_NM * NM2M:
                severity = (INTRUSION_NM * NM2M - dcpa) / (INTRUSION_NM * NM2M)
                urgency = 1.0 - tcpa / self.horizon_s
                cost += 200.0 * severity * (0.5 + 0.5 * urgency)
        return cost

    def act(self, env):
        ac_idx = bs.traf.id2idx(env.agent)
        lat, lon, hdg, cas = (bs.traf.lat[ac_idx], bs.traf.lon[ac_idx],
                              bs.traf.hdg[ac_idx], bs.traf.cas[ac_idx])
        own_nm = fn.latlong_to_nm(self._center, np.array([lat, lon]))
        goal_nm = fn.latlong_to_nm(self._center, np.array([env.goal_lat, env.goal_lon]))

        best_cost, best = np.inf, (0.0, 0.0)
        for a_hdg in self.hdg_grid:
            cand_hdg = (hdg + a_hdg * self.d_heading) % 360.0
            for a_spd in self.spd_choices:
                cand_spd_ms = np.clip(cas + a_spd * DCAS_PER_UNIT, 60.0, 170.0)
                # NM frame is (x=north, y=east) per core/scenario.py; heading is
                # clockwise from north, so north-component=cos, east-component=sin.
                p1_nm = own_nm + np.array([
                    cand_spd_ms * self.horizon_s / NM2M * np.cos(np.deg2rad(cand_hdg)),
                    cand_spd_ms * self.horizon_s / NM2M * np.sin(np.deg2rad(cand_hdg)),
                ])
                cost = self._path_hazard_cost(own_nm, p1_nm)
                cost += self._intruder_cost(ac_idx, cand_hdg, cand_spd_ms)
                cost += 0.01 * np.linalg.norm(p1_nm - goal_nm)  # small progress tie-break
                if cost < best_cost:
                    best_cost, best = cost, (a_hdg, a_spd)
        return np.array(best, dtype=np.float64)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval-seed", type=int, default=42)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--horizon-s", type=float, default=60.0)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    env = CompetitionEnv()
    planner = PrivilegedPlanner(d_heading=env.d_heading, horizon_s=args.horizon_s)

    rows = []
    for ep in range(args.episodes):
        obs, info = env.reset(seed=args.eval_seed if ep == 0 else None)
        planner.reset(env)
        term = trunc = False
        while not (term or trunc):
            action = planner.act(env)
            obs, _, term, trunc, info = env.step(action)
        rows.append({"episode_index": ep, "config": "privileged_planner",
                     **{k: info[k] for k in METRIC_KEYS}})
        print(f"[planner] ep {ep}: goal={info['waypoint_reached']} "
              f"intrusion={info['intrusion_time']:.1f} "
              f"restricted={info['time_in_restricted_area']:.1f} "
              f"sector_out={info['time_outside_sector']:.1f} "
              f"flight={info['flight_time']:.1f}")
    env.close()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["episode_index", "config"] + METRIC_KEYS)
        w.writeheader()
        w.writerows(rows)

    n = len(rows)
    goal_rate = sum(r["waypoint_reached"] for r in rows) / n
    succ = [r for r in rows if r["waypoint_reached"]]

    def mean(key, pool):
        return sum(r[key] for r in pool) / max(len(pool), 1)

    print(f"\n[planner] {n} episodes, goal_rate={goal_rate*100:.1f}%")
    print(f"[planner] success-conditioned (n={len(succ)}):")
    for key in ["intrusion_time", "time_in_restricted_area", "time_outside_sector", "flight_time"]:
        print(f"  {key}: {mean(key, succ):.2f}")
    total_safety = (mean("intrusion_time", succ) + mean("time_in_restricted_area", succ)
                    + mean("time_outside_sector", succ))
    print(f"  TOTAL safety cost (intrusion+restricted+sector): {total_safety:.2f}")
    print(f"  wrote {args.out}")


if __name__ == "__main__":
    main()
