"""Tier 0 regression tests for the BlueSky command-string boundary (`core/actions.py`).

Exists because of a bug that survived months and one incorrect root-cause diagnosis: BlueSky's
``txt2hdg`` validates its numeric branch with ``txt.replace(...).isdigit()``, which rejects
scientific notation, and Python renders any ``|hdg| < 1e-4`` that way. The resulting
``ArgumentError`` is caught and logged *inside* BlueSky, so the command was silently dropped and
the aircraft held its previous heading. Nothing in a training curve shows this. See
``core.actions.fmt_hdg``.

The end-to-end test is the load-bearing one: a pure string test would still pass if someone
changed BlueSky's parser or the command syntax. This drives the real stack and checks the
autopilot's commanded track actually moved.

Run (from repo root):
    python -m scripts.test_actions
"""
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np

from core.actions import fmt_hdg


# Values whose plain repr is scientific notation, i.e. exactly what used to be dropped.
SCIENTIFIC = [1.2246467991473532e-16, -3.4e-05, 9e-05, 1e-300, -1e-12]
ORDINARY = [0.0, -0.0, 123.456789, -179.9999, 180.0, 45.0, -90.0]


def _parses_as_float_for_bluesky(text):
    """Replicate txt2hdg's numeric-branch predicate."""
    return (text.upper().replace("T", "").replace("M", "")
                .replace(".", "").replace("-", "").isdigit())


def test_format_predicate():
    """fmt_hdg output always satisfies txt2hdg's numeric branch; plain repr does not."""
    for v in SCIENTIFIC:
        assert not _parses_as_float_for_bluesky(f"{v}"), (
            f"expected plain repr of {v!r} to be rejected by txt2hdg's predicate")
        assert _parses_as_float_for_bluesky(fmt_hdg(v)), (
            f"fmt_hdg({v!r}) = {fmt_hdg(v)!r} is not parseable by txt2hdg")
    for v in ORDINARY:
        assert _parses_as_float_for_bluesky(fmt_hdg(v)), (
            f"fmt_hdg({v!r}) = {fmt_hdg(v)!r} is not parseable by txt2hdg")
    print(f"  format predicate: {len(SCIENTIFIC)} scientific + {len(ORDINARY)} ordinary — ok")


def test_rounding_is_negligible():
    """.6f must not cost anything physically meaningful (turn rate is ~1.75 deg/s)."""
    rng = np.random.default_rng(0)
    h = rng.uniform(-180.0, 180.0, 200_000)
    err = np.abs(np.array([float(fmt_hdg(x)) for x in h]) - h)
    assert err.max() < 1e-6, f"rounding error {err.max():.2e} deg is larger than expected"
    print(f"  rounding: max {err.max():.2e} deg over [-180, 180) — ok")


def test_command_actually_lands():
    """End-to-end: BlueSky's autopilot must pick up a near-north heading.

    Regression target. Before the fix this silently did nothing, which is
    indistinguishable from a policy that simply chose not to turn.
    """
    import bluesky as bs
    from bluesky_gym.envs.competition_env import CompetitionEnv

    env = CompetitionEnv()
    env.reset(seed=2024)
    ac = env.agent
    idx = bs.traf.id2idx(ac)

    def issue(text):
        bs.stack.stack(f"HDG {ac} 90.0")     # known-good baseline
        bs.sim.step()
        before = float(bs.traf.ap.trk[idx])
        bs.stack.stack(f"HDG {ac} {text}")
        bs.sim.step()
        return before, float(bs.traf.ap.trk[idx])

    tiny = 1.2246467991473532e-16
    before, after = issue(f"{tiny}")
    assert abs(after - before) < 1e-9, (
        "plain repr of a near-north heading was accepted -- BlueSky's parser may have "
        "changed, in which case fmt_hdg is no longer load-bearing and this test needs revisiting")

    before, after = issue(fmt_hdg(tiny))
    assert abs(after - 0.0) < 1e-3, f"fmt_hdg near-north heading not applied: selhdg {after}"

    before, after = issue(fmt_hdg(123.456789))
    assert abs(after - 123.456789) < 1e-2, f"ordinary heading regressed: selhdg {after}"
    print("  end-to-end: plain repr dropped, fmt_hdg applied, ordinary heading unaffected — ok")
    env.close()


def main():
    print("Tier 0 — core/actions command-string boundary")
    test_format_predicate()
    test_rounding_is_negligible()
    test_command_actually_lands()
    print("all passed")


if __name__ == "__main__":
    main()
