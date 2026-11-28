"""
``MA_MASK_RECIP_ORDER.md`` §3.1: the control-arm regression anchor, checked at full scale.

Arm A is the mask as ported, so its 1000-episode evaluation must reproduce
``eval_transfer/geo6_sa_in_ma_dev2024.csv`` -- same tag, same code path, same seed stream
-- cell for cell. The reference file predates two later additions to the harness (the
two-class columns, then this order's mechanism panel), so the comparison is over the
**columns the two files share**: a column present in one and absent in the other is a
schema difference, a differing value in a shared column is the halt.

Two invariants are checked on the same file while it is open, both free:

* ``traffic_miss == traffic_miss_ctrl`` on every row. The control cone is computed by a
  second, independent call on every arm; on the control arm it must agree with the arm's
  own cone exactly, which is what proves the second path is wired to the same geometry
  rather than merely returning something plausible.
* ``traffic_blocked_frac == traffic_blocked_frac_ctrl`` on every row, the same argument
  one level up from the counter.

    python -m scripts.check_recip_anchor --new eval_ma_geo6/recip/A_control.csv
"""
import argparse
import csv
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

REFERENCE = os.path.join(REPO_ROOT, "eval_transfer", "geo6_sa_in_ma_dev2024.csv")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--new", required=True)
    p.add_argument("--ref", default=REFERENCE)
    args = p.parse_args()

    ref = list(csv.DictReader(open(args.ref)))
    new = list(csv.DictReader(open(args.new)))
    shared = [k for k in ref[0] if k in new[0]]
    ref_only = [k for k in ref[0] if k not in new[0]]
    new_only = [k for k in new[0] if k not in ref[0]]

    print(f"reference {os.path.relpath(args.ref, REPO_ROOT)}: {len(ref)} rows, "
          f"{len(ref[0])} columns")
    print(f"new       {os.path.relpath(args.new, REPO_ROOT)}: {len(new)} rows, "
          f"{len(new[0])} columns")
    print(f"shared columns: {len(shared)}; reference-only {ref_only}; "
          f"new-only {len(new_only)} ({new_only})")

    ok = True
    if len(ref) != len(new):
        print(f"HALT: row count differs, {len(ref)} vs {len(new)}")
        ok = False
    diffs = []
    for a, b in zip(ref, new):
        for k in shared:
            if a[k] != b[k]:
                diffs.append((a["episode_index"], a["agent"], k, a[k], b[k]))
    for d in diffs[:20]:
        print("DIFF", *d)
    print(f"cell differences over shared columns: {len(diffs)} of "
          f"{len(shared) * min(len(ref), len(new))}")
    ok = ok and not diffs

    def all_equal(col_a, col_b):
        bad = [r for r in new if col_a in r and col_b in r
               and float(r[col_a]) != float(r[col_b])]
        return len(bad)

    for pair in (("traffic_miss", "traffic_miss_ctrl"),
                 ("traffic_blocked_frac", "traffic_blocked_frac_ctrl")):
        n_bad = all_equal(*pair)
        print(f"{pair[0]} == {pair[1]} on every row: "
              f"{'yes' if n_bad == 0 else f'NO, {n_bad} rows differ'}")
        ok = ok and n_bad == 0

    print("\nANCHOR REPRODUCES" if ok else "\nANCHOR FAILED -- halt condition")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
