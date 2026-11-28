"""
Paired two-arm analysis for the entity-attention feature extractor
(`NET_ATTN_SPEC.md` §6, write-up in `NET_ATTN_RESULTS.md`).

The two arms share an environment, an observation space, a reward and an action mask;
the only difference is the policy's first layer -- SB3's flatten-concat
`CombinedExtractor` against `EntityAttentionExtractor`. The comparison is therefore
extractor-only by construction, and there is no env-tag question to check.

Pairing is on `episode_index`: scenario generation draws only from the env's
`np_random` at reset, so episode k is the same scenario in both arms, and pairing
removes the scenario difficulty that dominates every safety metric's variance.
`boot_ci` and `paired_table` are reused verbatim from `analyze_threearm.py` so the CI
convention is identical to the three-arm tables this comparison sits next to.

**Pre-registered readings**, fixed before the run:

* total `intrusion_time`, paired;
* the same restricted to the **multi-intruder class** -- episodes where at least one
  decision saw >=2 intruders inside 15 NM. Attention should matter most where slots
  actually compete, and this is the population the Tier 0 slot-swap measurement was
  computed over (`SLOTSWAP_MEASUREMENT.md`). The class is **frozen on the flat arm**
  and applied identically to both: re-deriving it per arm would make it a different
  set per arm and destroy the pairing.

  Measured on the flat arm, that class turns out to cover **826 of 1000 episodes**
  (82.6 %) -- "two intruders inside 15 NM at some point in 3000 seconds" is close to
  the whole population, so conditioning on it barely narrows anything and its diff
  will track the all-episodes diff. It is reported as pre-registered, and a
  **stratification by peak simultaneous traffic** (0-1 / 2 / 3 / 4+) is reported
  beside it as the reading that actually separates dense scenes from sparse ones.
  The stratification is an addition, labelled as such;
* goal rate and flight time, expected approximately unchanged.

**One seed per arm.** The bootstrap resamples episodes, so its intervals bound
scenario noise only, never seed-to-seed variance. Screening grade.

Run (from repo root), after `scripts.diag_slotswap --no-swaps` has produced the
class file on the flat arm:
    python -m scripts.analyze_attn --flat eval_wsa/pohull_seed0.csv \\
        --attn eval_wsa/attn_seed0.csv --steps eval_wsa/pohull_class_steps.csv
"""
import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import pandas as pd

from scripts.analyze_threearm import boot_ci, load, paired_table, METRICS

NEAR_NM = 15.0


def multi_intruder_class(steps_csv, min_near=2):
    """Episode indices where some decision saw >= min_near intruders inside 15 NM.

    Read off the flat arm's own rollout, which is also the rollout the slot-swap
    measurement used, so 'the population attention should help' means the same thing
    in both documents.
    """
    st = pd.read_csv(steps_csv, usecols=["episode", "n_near15"])
    peak = st.groupby("episode")["n_near15"].max()
    return peak[peak >= min_near].index.to_numpy(), peak


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--flat", default="eval_wsa/pohull_seed0.csv",
                   help="flat-extractor arm (wsa_pohull seed 0)")
    p.add_argument("--attn", default="eval_wsa/attn_seed0.csv")
    p.add_argument("--steps", default="eval_wsa/pohull_class_steps.csv",
                   help="per-decision log from the FLAT arm, for the frozen class")
    p.add_argument("--min-near", type=int, default=2)
    args = p.parse_args()

    flat, attn = load(args.flat), load(args.attn)
    common = flat.index.intersection(attn.index)
    assert len(common) == len(flat) == len(attn), (
        f"arms do not cover the same episodes: flat {len(flat)}, attn {len(attn)}, "
        f"common {len(common)}")
    print(f"paired on {len(common)} scenarios, dev seed 2024\n")

    print("=" * 78)
    print("1. Population means, both arms")
    print("=" * 78)
    hdr = f"  {'metric':<26}{'flat':>12}{'attention':>12}{'diff':>12}"
    print(hdr + "\n  " + "-" * (len(hdr) - 2))
    for m in ["total_cost"] + METRICS:
        print(f"  {m:<26}{flat[m].mean():>12.3f}{attn[m].mean():>12.3f}"
              f"{attn[m].mean() - flat[m].mean():>+12.3f}")

    print("\n" + "=" * 78)
    print("2. Paired difference, all episodes  (pre-registered: intrusion_time)")
    print("=" * 78)
    paired_table(flat, attn, "attention")

    if os.path.exists(args.steps):
        idx, peak = multi_intruder_class(args.steps, args.min_near)
        print("\n" + "=" * 78)
        print(f"3. Multi-intruder class: >= {args.min_near} intruders inside "
              f"{NEAR_NM:.0f} NM at some decision")
        print("=" * 78)
        print(f"  class frozen on the flat arm: {len(idx)} of {len(peak)} episodes "
              f"({100*len(idx)/len(peak):.1f} %)")
        print("  peak simultaneous intruders inside 15 NM, distribution over episodes:")
        vc = peak.value_counts().sort_index()
        print("    " + "  ".join(f"{int(k)}:{int(v)}" for k, v in vc.items()))
        paired_table(flat, attn, "attention", index=idx)
        rest = np.setdiff1d(peak.index.to_numpy(), idx)
        if len(rest):
            print(f"\n  complement ({len(rest)} episodes), for contrast")
            paired_table(flat, attn, "attention", index=rest)

        print("\n" + "=" * 78)
        print("3b. Stratified by peak simultaneous intruders inside 15 NM "
              "(ADDITION, not pre-registered)")
        print("=" * 78)
        print("  The pre-registered class above covers most of the population, so it "
              "does not\n  separate dense scenes from sparse ones. These strata do. "
              "Same freezing rule:\n  the strata come from the flat arm's "
              "trajectories and are applied to both.\n")
        strata = [(0, 1, "0-1"), (2, 2, "2"), (3, 3, "3"), (4, 99, "4+")]
        print(f"  {'stratum':<10}{'episodes':>10}{'flat intr':>12}{'attn intr':>12}"
              f"{'diff':>12}{'95% CI':>24}")
        print("  " + "-" * 78)
        for lo, hi, name in strata:
            sel = peak[(peak >= lo) & (peak <= hi)].index.to_numpy()
            if not len(sel):
                continue
            d = (attn.loc[sel, "intrusion_time"]
                 - flat.loc[sel, "intrusion_time"]).to_numpy(float)
            clo, chi = boot_ci(d)
            print(f"  {name:<10}{len(sel):>10}"
                  f"{flat.loc[sel, 'intrusion_time'].mean():>12.3f}"
                  f"{attn.loc[sel, 'intrusion_time'].mean():>12.3f}"
                  f"{d.mean():>+12.3f}"
                  f"{'[{:+.3f}, {:+.3f}]'.format(clo, chi):>24}")
        print("\n  Same strata, total safety cost:")
        print(f"  {'stratum':<10}{'episodes':>10}{'flat cost':>12}{'attn cost':>12}"
              f"{'diff':>12}{'95% CI':>24}")
        print("  " + "-" * 78)
        for lo, hi, name in strata:
            sel = peak[(peak >= lo) & (peak <= hi)].index.to_numpy()
            if not len(sel):
                continue
            d = (attn.loc[sel, "total_cost"]
                 - flat.loc[sel, "total_cost"]).to_numpy(float)
            clo, chi = boot_ci(d)
            print(f"  {name:<10}{len(sel):>10}"
                  f"{flat.loc[sel, 'total_cost'].mean():>12.3f}"
                  f"{attn.loc[sel, 'total_cost'].mean():>12.3f}"
                  f"{d.mean():>+12.3f}"
                  f"{'[{:+.3f}, {:+.3f}]'.format(clo, chi):>24}")
    else:
        print(f"\n[skip] {args.steps} not found -- run "
              f"`python -m scripts.diag_slotswap --no-swaps --episodes 1000` "
              f"on the flat arm first")

    print("\n" + "=" * 78)
    print("4. Zero-cost fractions (episodes with no cost of that kind at all)")
    print("=" * 78)
    print(f"  {'metric':<26}{'flat':>12}{'attention':>12}")
    for m in ["intrusion_time", "time_in_restricted_area", "time_outside_sector",
              "total_cost"]:
        print(f"  {m:<26}{(flat[m] == 0).mean():>12.3f}{(attn[m] == 0).mean():>12.3f}")

    print("\n  Success-conditioned flight time (raw mean rewards giving up slowly):")
    for name, df in (("flat", flat), ("attention", attn)):
        ok = df[df["waypoint_reached"] == 1]
        print(f"    {name:<10} n={len(ok):<6} mean {ok['flight_time'].mean():.1f} s")
    both = flat.index[(flat["waypoint_reached"] == 1) & (attn["waypoint_reached"] == 1)]
    d = (attn.loc[both, "flight_time"] - flat.loc[both, "flight_time"]).to_numpy(float)
    lo, hi = boot_ci(d)
    print(f"    paired on the {len(both)} scenarios both reached: "
          f"{d.mean():+.2f} s [{lo:+.2f}, {hi:+.2f}]")


if __name__ == "__main__":
    main()
