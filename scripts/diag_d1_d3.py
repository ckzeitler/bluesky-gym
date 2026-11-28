"""
One-off analysis for the D1 (stochastic vs deterministic) and D3 (action-marginal /
saturation) diagnostics in docs/competition/IMPROVEMENT_PLAN.md §4. Reads the CSVs produced
by `scripts.eval_competition_model --stochastic --log-actions` for the 5 `base_shaped` seeds
and prints the paired per-seed deltas plus the D3 action-usage statistics. Not a general
tool — the file globs are hardcoded to this one diagnostic's output layout.
"""
import csv
import glob
import numpy as np

METRICS = ["waypoint_reached", "intrusion_time", "time_in_restricted_area",
           "time_outside_sector", "flight_time"]


def load_metrics(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {m: np.array([float(r[m]) for r in rows]) for m in METRICS}


def load_actions(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {
        "action_hdg": np.array([float(r["action_hdg"]) for r in rows]),
        "action_spd": np.array([float(r["action_spd"]) for r in rows]),
        "cas": np.array([float(r["cas"]) for r in rows]),
        "cas_after": np.array([float(r["cas_after"]) for r in rows]),
        "selspd": np.array([float(r["selspd"]) for r in rows]),
    }


def d1():
    print("=" * 70)
    print("D1 — stochastic vs deterministic, paired per seed (base_shaped, seed 2024, 200 eps)")
    print("=" * 70)
    seeds = range(5)
    per_seed = {m: [] for m in METRICS}
    for s in seeds:
        det = load_metrics(f"eval_stoch/base_shaped_seed{s}_det.csv")
        stoch = load_metrics(f"eval_stoch/base_shaped_seed{s}_stoch.csv")
        print(f"\nseed {s}:")
        for m in METRICS:
            dmean, smean = det[m].mean(), stoch[m].mean()
            delta = smean - dmean
            per_seed[m].append(delta)
            print(f"  {m:24s} det={dmean:8.2f}  stoch={smean:8.2f}  delta={delta:+8.2f}")

    print("\n--- across-seed summary (mean of the 5 per-seed deltas) ---")
    for m in METRICS:
        d = np.array(per_seed[m])
        det_means = np.array([load_metrics(f"eval_stoch/base_shaped_seed{s}_det.csv")[m].mean()
                               for s in seeds])
        pct = 100 * d.mean() / det_means.mean() if det_means.mean() != 0 else float("nan")
        sign_consistent = np.sum(d > 0) if d.mean() > 0 else np.sum(d < 0)
        print(f"  {m:24s} mean_delta={d.mean():+8.2f}  std={d.std():6.2f}  "
              f"pct_of_det_mean={pct:+6.1f}%  sign_consistent={sign_consistent}/5  "
              f"per_seed={np.array2string(d, precision=2)}")


def d3():
    print("\n" + "=" * 70)
    print("D3 — action[1] (speed) marginal, realized dCAS, saturation, clip mass")
    print("=" * 70)
    for mode in ["det", "stoch"]:
        print(f"\n--- mode={mode} (pooled over 5 seeds) ---")
        hdg_all, spd_all, cas_all, cas_after_all, selspd_all = [], [], [], [], []
        for s in range(5):
            a = load_actions(f"eval_stoch/base_shaped_seed{s}_{mode}_actions.csv")
            hdg_all.append(a["action_hdg"]); spd_all.append(a["action_spd"])
            cas_all.append(a["cas"]); cas_after_all.append(a["cas_after"])
            selspd_all.append(a["selspd"])
        hdg = np.concatenate(hdg_all); spd = np.concatenate(spd_all)
        cas = np.concatenate(cas_all); cas_after = np.concatenate(cas_after_all)
        selspd = np.concatenate(selspd_all)
        n = len(spd)

        q1, q3 = np.percentile(spd, [25, 75])
        print(f"  n_steps={n}")
        print(f"  action_spd:  mean={spd.mean():+.3f} std={spd.std():.3f} "
              f"IQR=[{q1:+.3f},{q3:+.3f}] (width {q3-q1:.3f})")
        print(f"  action_hdg:  mean={hdg.mean():+.3f} std={hdg.std():.3f}")

        # clip mass: fraction of actions at the Box(-1,1) boundary (within 1e-3)
        clip_hdg = np.mean(np.abs(np.abs(hdg) - 1.0) < 1e-3)
        clip_spd = np.mean(np.abs(np.abs(spd) - 1.0) < 1e-3)
        print(f"  clip mass at |a|=1:  action_hdg={100*clip_hdg:.1f}%  action_spd={100*clip_spd:.1f}%")

        # saturation, split by bound (ceiling vs floor are very different in practice —
        # floor turns out to be almost entirely one training seed, see DIAGNOSTICS.md)
        lo, hi = cas.min(), cas.max()
        near_ceiling = cas > (hi - 1.0)
        near_floor = cas < (lo + 1.0)
        print(f"  cas observed range: [{lo:.1f}, {hi:.1f}] m/s")
        print(f"  near ceiling (within 1 m/s of {hi:.1f}): {100*near_ceiling.mean():.1f}%   "
              f"near floor (within 1 m/s of {lo:.1f}): {100*near_floor.mean():.1f}%")

        # realized dCAS per unit action_spd: pooled slope is confounded by saturation
        # (dcas -> 0 once cas is pinned at a bound regardless of the command) — report
        # both the naive pooled slope and the slope restricted to unsaturated steps.
        dcas = cas_after - cas
        A_all = np.vstack([spd, np.ones_like(spd)]).T
        slope_all, _ = np.linalg.lstsq(A_all, dcas, rcond=None)[0]
        unsat = ~near_ceiling & ~near_floor
        A_unsat = np.vstack([spd[unsat], np.ones(unsat.sum())]).T
        slope_unsat, intercept_unsat = np.linalg.lstsq(A_unsat, dcas[unsat], rcond=None)[0]
        print(f"  realized dCAS/unit action_spd: pooled (confounded by saturation)={slope_all:.3f} m/s;"
              f"  unsaturated-only (n={unsat.sum()}, {100*unsat.mean():.1f}% of steps)="
              f"{slope_unsat:.3f} m/s (intercept={intercept_unsat:.3f})  "
              f"[commanded reference ~3.43 m/s/unit per CLAUDE.md]")

        over_ceiling = selspd > hi
        print(f"  selspd commanding above observed ceiling ({hi:.1f}): {100*over_ceiling.mean():.1f}% of steps")


if __name__ == "__main__":
    d1()
    d3()
