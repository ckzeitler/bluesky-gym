"""
Analysis and plots for the Tier 0 slot-swap measurement (NET_ATTN_SPEC.md §1b).

Reads ``diag_slotswap.py``'s per-decision CSV and reports the three specified
distributions against the step-to-step reference, plus the far-pair control and the
rank-swap/intrusion association. Writes ECDFs as standalone SVG, matching the
``plot_training_curves.py`` house style (no external plotting deps).

    python -m scripts.analyze_slotswap
"""
import argparse
import csv
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np

_PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#4a3aa7", "#e34948"]


def col(rows, key):
    return np.array([float(r[key]) for r in rows if r[key] != ""])


def summarize(name, v):
    return (f"| {name} | {len(v)} | {np.median(v):.3f} | {np.percentile(v, 90):.3f} | "
            f"{v.mean():.3f} | {v.max():.3f} |")


def ecdf_html(series, title, out_path, x_label, x_clip=None):
    W, H, PL, PR, PT, PB = 820, 360, 54, 40, 34, 34
    pw, ph = W - PL - PR, H - PT - PB
    x_hi = x_clip or max(float(np.percentile(v, 99.5)) for _, v in series)
    def X(v): return PL + min(v / x_hi, 1.0) * pw
    def Y(v): return PT + (1 - v) * ph
    parts, labels = [], []
    for i, (label, v) in enumerate(series):
        color = _PALETTE[i % len(_PALETTE)]
        s = np.sort(v)
        q = np.linspace(0, 1, len(s))
        keep = np.unique(np.linspace(0, len(s) - 1, min(len(s), 400)).astype(int))
        poly = " ".join(f"{X(s[j]):.1f},{Y(q[j]):.1f}" for j in keep)
        parts.append(f'<polyline points="{poly}" fill="none" stroke="{color}" '
                     f'stroke-width="1.8" opacity="0.85"/>')
        labels.append(f'<text x="{PL + i*160}" y="14" fill="{color}" '
                      f'font-size="12">{label}</text>')
    axes = [f'<line x1="{PL}" y1="{H-PB}" x2="{W-PR}" y2="{H-PB}" stroke="#ccc"/>',
            f'<line x1="{PL}" y1="{PT}" x2="{PL}" y2="{H-PB}" stroke="#ccc"/>']
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        axes.append(f'<line x1="{PL}" y1="{Y(frac):.1f}" x2="{W-PR}" y2="{Y(frac):.1f}" '
                    f'stroke="#eee"/>'
                    f'<text x="{PL-8}" y="{Y(frac)+4:.1f}" font-size="10" fill="#666" '
                    f'text-anchor="end">{frac:.2f}</text>')
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        axes.append(f'<text x="{PL + frac*pw:.1f}" y="{H-PB+14}" font-size="10" '
                    f'fill="#666" text-anchor="middle">{frac*x_hi:.2f}</text>')
    axes.append(f'<text x="{PL + pw/2}" y="{H-4}" font-size="11" fill="#333" '
                f'text-anchor="middle">{x_label}</text>')
    axes.append(f'<text x="{PL}" y="{PT-6}" font-size="11" fill="#333">'
                f'cumulative fraction of qualifying decisions</text>')
    svg = (f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" '
           f'style="background:#fff;font-family:sans-serif">'
           + "".join(labels) + "".join(axes) + "".join(parts) + "</svg>")
    with open(out_path, "w") as f:
        f.write(f"<title>{title}</title>{svg}")
    print(f"[slotswap] wrote {out_path}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--steps", default="eval_wsa/slotswap_steps.csv")
    p.add_argument("--episodes", default="eval_wsa/slotswap_episodes.csv")
    p.add_argument("--baseline", default="eval_wsa/pohull_seed0.csv",
                   help="CSV whose leading episodes this rollout must reproduce")
    p.add_argument("--plot-dir", default="docs/competition")
    args = p.parse_args()

    rows = list(csv.DictReader(open(args.steps)))
    eps = list(csv.DictReader(open(args.episodes)))
    q = [r for r in rows if r["qualifies"] == "1"]

    # ---- harness cross-check -------------------------------------------------
    base = list(csv.DictReader(open(args.baseline)))[:len(eps)]
    mkeys = ["waypoint_reached", "flight_time", "intrusion_events", "intrusion_time",
             "restricted_area_events", "time_in_restricted_area",
             "sector_exit_events", "time_outside_sector"]
    mism = sum(1 for a, b in zip(eps, base) for k in mkeys if float(a[k]) != float(b[k]))
    print(f"cross-check vs {args.baseline}: {len(eps)}x{len(mkeys)} cells, "
          f"{mism} mismatches")
    print(f"decisions={len(rows)}  qualifying={len(q)} "
          f"({100*len(q)/len(rows):.1f}%)  episodes={len(eps)}")
    print(f"steps with any unoccupied intruder slot: "
          f"{sum(int(e['unoccupied_steps']) for e in eps)}")
    print(f"identity draws among the random permutations: "
          f"{sum(int(r['perm_is_identity']) for r in q)}")

    # ---- distributions -------------------------------------------------------
    hdr = "| distribution | n | median | p90 | mean | max |\n|---|---:|---:|---:|---:|---:|"
    print("\n### pre-mask action change, full 2-vector L2 norm\n" + hdr)
    for k, nm in (("d_near", "nearest-pair swap"), ("d_perm", "full random permutation"),
                  ("d_far", "farthest-pair swap (control)")):
        print(summarize(nm, col(q, k)))
    print(summarize("step-to-step (qualifying steps)", col(q, "d_step")))
    print(summarize("step-to-step (all steps)", col(rows, "d_step")))

    print("\n### heading axis only, degrees of commanded heading change\n" + hdr)
    for k, nm in (("d_near_hdg_deg", "nearest-pair swap"),
                  ("d_perm_hdg_deg", "full random permutation"),
                  ("d_far_hdg_deg", "farthest-pair swap (control)")):
        print(summarize(nm, col(q, k)))
    print(summarize("step-to-step (qualifying steps)", col(q, "d_step_hdg_deg")))
    print(summarize("step-to-step (all steps)", col(rows, "d_step_hdg_deg")))

    print("\n### speed axis only, action units\n" + hdr)
    for k, nm in (("d_near_spd", "nearest-pair swap"),
                  ("d_perm_spd", "full random permutation"),
                  ("d_far_spd", "farthest-pair swap (control)")):
        print(summarize(nm, col(q, k)))
    print(summarize("step-to-step (qualifying steps)", col(q, "d_step_spd")))
    a_spd = col(rows, "a_spd")
    print(f"\nspeed-axis saturation check: |a_spd|>0.999 on "
          f"{100*np.mean(np.abs(a_spd) > 0.999):.2f}% of decisions "
          f"(min {a_spd.min():.3f}, max {a_spd.max():.3f}, mean {a_spd.mean():.3f})")

    # ---- crossings vs non-crossings -----------------------------------------
    # A pooled nearest-pair swap mixes two different objects: steps where the two
    # nearest are close in range (the swapped observation is what a real rank change
    # produces) and steps where they are far apart (an observation the sorted encoding
    # can never emit). The `top2_swap` subset is the empirically observed crossing.
    cross = [r for r in q if r["top2_swap"] == "1"]
    noncross = [r for r in q if r["top2_swap"] == "0"]
    print(f"\n### nearest-pair swap, conditioned on an observed crossing\n")
    print(f"qualifying steps where the two nearest actually exchanged rank between "
          f"this decision and the previous one: {len(cross)} of {len(q)}")
    print("\n| subset | n | median | p90 | mean | max |\n|---|---:|---:|---:|---:|---:|")
    for nm, sub in (("observed crossing", cross), ("no crossing", noncross)):
        if sub:
            print(summarize(f"{nm}, ||delta a||", col(sub, "d_near")))
    for nm, sub in (("observed crossing", cross), ("no crossing", noncross)):
        if sub:
            print(summarize(f"{nm}, heading deg", col(sub, "d_near_hdg_deg")))
    for nm, sub in (("observed crossing", cross), ("no crossing", noncross)):
        if sub:
            print(summarize(f"{nm}, step-to-step ref", col(sub, "d_step")))
    if cross:
        g = np.abs(col(cross, "d0_nm") - col(cross, "d1_nm"))
        print(f"\nrange gap |d0-d1| on crossing steps: median {np.median(g):.3f} NM, "
              f"p90 {np.percentile(g,90):.3f} NM; on non-crossing steps: "
              f"median {np.median(np.abs(col(noncross,'d0_nm')-col(noncross,'d1_nm'))):.3f} NM")

    print("\n### nearest-pair swap by the gap between the two swapped slots\n")
    print("| |d0-d1| (NM) | steps | median ||delta a|| | p90 | median heading deg |"
          "\n|---|---:|---:|---:|---:|")
    gap_n = np.abs(col(q, "d0_nm") - col(q, "d1_nm"))
    dn, dnh = col(q, "d_near"), col(q, "d_near_hdg_deg")
    for lo, hi, nm in [(0, 0.5, "< 0.5"), (0.5, 2, "0.5-2"), (2, 5, "2-5"),
                       (5, 1e9, "> 5")]:
        m = (gap_n >= lo) & (gap_n < hi)
        if m.sum():
            print(f"| {nm} | {m.sum()} | {np.median(dn[m]):.3f} | "
                  f"{np.percentile(dn[m],90):.3f} | {np.median(dnh[m]):.2f} |")

    print("\n### action change per unit of input displacement\n")
    print("The far pair sits at a larger range gap than the near pair, so swapping it "
          "displaces the 70-dim intruder block further; ||delta a|| alone is not "
          "comparable between the two variants.\n")
    print("| variant | median ||delta obs|| | median ||delta a||/||delta obs|| | p90 of the ratio |"
          "\n|---|---:|---:|---:|")
    for k, nm in (("near", "nearest-pair swap"), ("far", "farthest-pair swap"),
                  ("perm", "full random permutation")):
        do, da = col(q, f"dobs_{k}"), col(q, f"d_{k}")
        r = da / np.maximum(do, 1e-12)
        print(f"| {nm} | {np.median(do):.4f} | {np.median(r):.3f} | "
              f"{np.percentile(r,90):.3f} |")
    gap_f = np.abs(col(q, "d_far0_nm") - col(q, "d_far1_nm"))
    print(f"\nrange gap: near pair median {np.median(gap_n):.3f} NM, "
          f"far pair median {np.median(gap_f):.3f} NM")
    print("\nmatched-gap comparison, both variants bucketed by their own |delta d|:\n")
    print("| gap (NM) | near-pair steps | near median ||delta a|| | far-pair steps | "
          "far median ||delta a|| |\n|---|---:|---:|---:|---:|")
    df = col(q, "d_far")
    for lo, hi, nm in [(0, 0.5, "< 0.5"), (0.5, 2, "0.5-2"), (2, 5, "2-5"),
                       (5, 15, "5-15"), (15, 1e9, "> 15")]:
        mn, mf = (gap_n >= lo) & (gap_n < hi), (gap_f >= lo) & (gap_f < hi)
        print(f"| {nm} | {mn.sum()} | "
              f"{np.median(dn[mn]) if mn.sum() else float('nan'):.3f} | {mf.sum()} | "
              f"{np.median(df[mf]) if mf.sum() else float('nan'):.3f} |")

    print("\n### post-mask executed heading, degrees (secondary)\n" + hdr)
    for k, nm in (("d_near_exec_deg", "nearest-pair swap"),
                  ("d_perm_exec_deg", "full random permutation"),
                  ("d_far_exec_deg", "farthest-pair swap (control)")):
        print(summarize(nm, col(q, k)))

    # ---- rank swaps vs intrusion events -------------------------------------
    rr = [r for r in rows if r["rank_swap"] != ""]
    sw = np.array([int(r["rank_swap"]) for r in rr])
    t2 = np.array([int(r["top2_swap"]) for r in rr])
    ev = np.array([int(r["new_intrusion_event"]) for r in rr])
    qq = np.array([int(r["qualifies"]) for r in rr]).astype(bool)
    nn = np.array([float(r["n_near15"]) for r in rr])
    tot_ev = sum(int(r["new_intrusion_event"]) for r in rows)
    print(f"\n### rank swaps in the real trajectory\n")
    print(f"steps with a predecessor: {len(rr)}; observed rank swap on "
          f"{sw.sum()} ({100*sw.mean():.2f}%), top-2 swap on {t2.sum()} "
          f"({100*t2.mean():.2f}%); intruder-identity set changed on "
          f"{sum(int(r['id_set_changed']) for r in rr)} steps")
    print(f"new intrusion events: {tot_ev} total over the run, {ev.sum()} of them on a "
          f"step with a predecessor (the remainder land on an episode's first decision)")
    print("\n| condition | steps | new-event steps | P(new event) |\n|---|---:|---:|---:|")
    for name, m in (("rank swap", sw.astype(bool)), ("no rank swap", ~sw.astype(bool)),
                    ("top-2 swap", t2.astype(bool)), ("no top-2 swap", ~t2.astype(bool))):
        print(f"| {name} | {m.sum()} | {ev[m].sum()} | {ev[m].mean():.5f} |")
    print("\nqualifying steps only:\n")
    print("| condition | steps | new-event steps | P(new event) |\n|---|---:|---:|---:|")
    for name, m in (("rank swap", sw.astype(bool) & qq),
                    ("no rank swap", ~sw.astype(bool) & qq),
                    ("top-2 swap", t2.astype(bool) & qq),
                    ("no top-2 swap", ~t2.astype(bool) & qq)):
        print(f"| {name} | {m.sum()} | {ev[m].sum()} | "
              f"{ev[m].mean() if m.sum() else float('nan'):.5f} |")
    print(f"\npoint-biserial r(rank swap, new event) = {np.corrcoef(sw, ev)[0,1]:+.4f}; "
          f"r(top-2 swap, new event) = {np.corrcoef(t2, ev)[0,1]:+.4f}")
    print("\nconfound, both quantities rise with traffic density:\n")
    print("| intruders within 15 NM | steps | rank-swap rate | new-event rate |"
          "\n|---|---:|---:|---:|")
    for lo, hi, nm in [(0, 0, "0"), (1, 1, "1"), (2, 2, "2"), (3, 3, "3"), (4, 99, "4+")]:
        m = (nn >= lo) & (nn <= hi)
        if m.sum():
            print(f"| {nm} | {m.sum()} | {sw[m].mean():.4f} | {ev[m].mean():.5f} |")

    first = [r for r in rows if r["step"] == "0"]
    fe = sum(int(r["new_intrusion_event"]) for r in first)
    fl = sum(1 for r in first if r["d0_nm"] != "" and float(r["d0_nm"]) < 5.0)
    print(f"\nfirst-decision events: {fe} over {len(first)} episodes; episodes whose "
          f"first observation already has an intruder inside 5 NM: {fl}")

    # ---- plots ---------------------------------------------------------------
    os.makedirs(args.plot_dir, exist_ok=True)
    ecdf_html([("nearest-pair swap", col(q, "d_near")),
               ("full random permutation", col(q, "d_perm")),
               ("farthest-pair swap (control)", col(q, "d_far")),
               ("step-to-step, qualifying", col(q, "d_step")),
               ("step-to-step, all steps", col(rows, "d_step"))],
              "slot-swap vs ordinary action change (pre-mask, L2 over both axes)",
              os.path.join(args.plot_dir, "slotswap_ecdf_action.html"),
              "||delta a|| (action units, both axes)")
    ecdf_html([("nearest-pair swap", col(q, "d_near_hdg_deg")),
               ("full random permutation", col(q, "d_perm_hdg_deg")),
               ("farthest-pair swap (control)", col(q, "d_far_hdg_deg")),
               ("step-to-step, qualifying", col(q, "d_step_hdg_deg")),
               ("step-to-step, all steps", col(rows, "d_step_hdg_deg"))],
              "slot-swap vs ordinary heading-command change (pre-mask, degrees)",
              os.path.join(args.plot_dir, "slotswap_ecdf_heading.html"),
              "|delta heading command| (degrees)", x_clip=90.0)
    ecdf_html([("nearest-pair swap", col(q, "d_near_exec_deg")),
               ("full random permutation", col(q, "d_perm_exec_deg")),
               ("farthest-pair swap (control)", col(q, "d_far_exec_deg"))],
              "slot-swap effect after the arc mask (executed heading, degrees)",
              os.path.join(args.plot_dir, "slotswap_ecdf_executed.html"),
              "|delta executed heading| (degrees)", x_clip=90.0)
    if cross and noncross:
        ecdf_html([("nearest-pair swap, observed crossing", col(cross, "d_near")),
                   ("nearest-pair swap, no crossing", col(noncross, "d_near")),
                   ("step-to-step, crossing steps", col(cross, "d_step")),
                   ("step-to-step, qualifying", col(q, "d_step"))],
                  "nearest-pair swap split by whether the pair actually crossed",
                  os.path.join(args.plot_dir, "slotswap_ecdf_crossing.html"),
                  "||delta a|| (action units, both axes)")


if __name__ == "__main__":
    main()
