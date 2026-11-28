"""
Tier 0 unit tests for the entity-attention feature extractor
(``NET_ATTN_SPEC.md`` §5). All six checks must pass before any training launch.

Pure torch plus one real environment for the observation space and the round-trip;
no training, no rollout budget. The permutation test is the one that matters most --
it is what turns "permutation-invariant by construction" into a checked claim rather
than an asserted one.

Sector tokens are deliberately NOT permutation-tested: the twelve perimeter points
are in a meaningful fixed order and attention discards that order. That is an
accepted, documented loss, not a bug.

Note on location: every other test file in this repository lives at
``scripts/test_*.py``; the specification pins this one to ``tests/``, so it is here.

Run (from repo root):
    python -m tests.test_attn_extractor
"""
import os
import subprocess
import sys
import tempfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch as th

from scripts.attn_extractor import (EntityAttentionExtractor, TypeAttention,
                                    EGO_KEYS, INTRUDER_KEYS, OBSTACLE_KEYS,
                                    SECTOR_KEYS, D_MODEL, D0_NM, FEATURES_DIM,
                                    INTRUDER_DIST_NM)

ATOL = 1e-5          # float32, the tolerance the specification names


def _space():
    from scripts.eval_competition_model import build_env
    env = build_env("arcmask_pohull")
    space = env.observation_space
    env.close()
    return space


def _random_obs(space, batch=8, rng=None):
    """A legal random observation batch: every key sampled inside its declared box,
    with the unbounded keys given ranges the environment actually produces."""
    rng = rng or np.random.default_rng(7)
    ranges = {"waypoint_distance": (0.0, 1.2), "airspeed": (-2.0, 2.0),
              "x_r": (-3.0, 3.0), "y_r": (-3.0, 3.0),
              "vx_r": (-2.0, 2.0), "vy_r": (-2.0, 2.0),
              "intruder_distance": (0.004, 1.0),
              "obstacle_distance": (0.0, 1.0), "obstacle_radius": (0.0, 1.0),
              "sector_point_distance": (0.0, 1.0)}
    obs = {}
    for k, sp in space.spaces.items():
        lo, hi = ranges.get(k, (float(sp.low.min()), float(sp.high.max())))
        if k in ("inside_sector", "inside_hull", "outside_sector", "arc_latched",
                 "mask_prev_flag"):
            v = rng.integers(0, 2, size=(batch, *sp.shape))
        else:
            v = rng.uniform(lo, hi, size=(batch, *sp.shape))
        obs[k] = th.as_tensor(np.asarray(v, dtype=np.float32))
    # cos/sin pairs kept on the unit circle so the tokens are physically legal
    for c, s in (("cos_drift", "sin_drift"), ("cos_track", "sin_track"),
                 ("obstacle_cos_bearing", "obstacle_sin_bearing"),
                 ("sector_point_cos_bearing", "sector_point_sin_bearing")):
        th_ = th.as_tensor(rng.uniform(-np.pi, np.pi, size=obs[c].shape),
                           dtype=th.float32)
        obs[c], obs[s] = th.cos(th_), th.sin(th_)
    return obs


def _permute(obs, keys, perm):
    out = dict(obs)
    for k in keys:
        out[k] = obs[k][:, perm]
    return out


# --------------------------------------------------------------------- §5.1
def test_permutation_invariance_intruders(space):
    ex = EntityAttentionExtractor(space).eval()
    rng = np.random.default_rng(11)
    worst = 0.0
    for trial in range(8):
        obs = _random_obs(space, batch=8, rng=rng)
        with th.no_grad():
            base = ex(obs)
            perm = th.as_tensor(rng.permutation(10).copy())
            got = ex(_permute(obs, INTRUDER_KEYS, perm))
        worst = max(worst, float((base - got).abs().max()))
    assert worst < ATOL, f"intruder permutation moved the output by {worst:.3e}"
    print(f"  intruder slots: max |delta| over 8 permutations = {worst:.3e} < {ATOL}")


def test_permutation_invariance_obstacles(space):
    ex = EntityAttentionExtractor(space).eval()
    rng = np.random.default_rng(12)
    worst = 0.0
    for trial in range(8):
        obs = _random_obs(space, batch=8, rng=rng)
        with th.no_grad():
            base = ex(obs)
            perm = th.as_tensor(rng.permutation(5).copy())
            got = ex(_permute(obs, OBSTACLE_KEYS, perm))
        worst = max(worst, float((base - got).abs().max()))
    assert worst < ATOL, f"obstacle permutation moved the output by {worst:.3e}"
    print(f"  obstacle slots: max |delta| over 8 permutations = {worst:.3e} < {ATOL}")


def test_sector_order_is_discarded(space):
    """The complement of the two tests above: sector tokens are permutation-*variant*
    in the input but the extractor is invariant to them too (attention discards
    order). Asserted so the documented loss is a measured fact, not an assumption."""
    ex = EntityAttentionExtractor(space).eval()
    rng = np.random.default_rng(13)
    obs = _random_obs(space, batch=8, rng=rng)
    with th.no_grad():
        base = ex(obs)
        got = ex(_permute(obs, SECTOR_KEYS, th.as_tensor(rng.permutation(12).copy())))
    d = float((base - got).abs().max())
    assert d < ATOL, f"sector permutation moved the output by {d:.3e}"
    print(f"  sector perimeter order is discarded, as documented (|delta| = {d:.3e})")


# --------------------------------------------------------------------- §5.2
def test_mask_equals_removal():
    """A zeroed, masked token row must give exactly what physically removing that
    aircraft gives. Checked on the type module directly, since the extractor's own
    observation is fixed-shape and cannot represent a shorter token set."""
    th.manual_seed(0)
    mod = TypeAttention(len(INTRUDER_KEYS), max_pool=True).eval()
    rng = np.random.default_rng(3)
    worst_a = worst_m = 0.0
    for trial in range(20):
        n = 6
        tok = th.as_tensor(rng.uniform(-1, 1, size=(4, n, 7)), dtype=th.float32)
        d = th.as_tensor(rng.uniform(1, 120, size=(4, n)), dtype=th.float32)
        h = th.as_tensor(rng.normal(size=(4, D_MODEL)), dtype=th.float32)
        drop = int(rng.integers(0, n))
        padded_tok, padded_d = tok.clone(), d.clone()
        padded_tok[:, drop] = 0.0
        keep = [i for i in range(n) if i != drop]
        with th.no_grad():
            a_pad, m_pad = mod(padded_tok, padded_d, h)
            a_short, m_short = mod(tok[:, keep], d[:, keep], h)
        worst_a = max(worst_a, float((a_pad - a_short).abs().max()))
        worst_m = max(worst_m, float((m_pad - m_short).abs().max()))
    assert worst_a < ATOL and worst_m < ATOL, (worst_a, worst_m)
    print(f"  masked row == removed row: attention {worst_a:.3e}, "
          f"max-pool {worst_m:.3e}")


def test_all_masked_is_finite_and_zero():
    """The degenerate case a softmax cannot represent. Cannot arise in the
    single-agent environment (no slot is ever unoccupied) but the mask exists for
    the multi-agent port, where it can."""
    th.manual_seed(0)
    mod = TypeAttention(4, max_pool=True).eval()
    tok = th.zeros(3, 5, 4)
    d = th.full((3, 5), 40.0)
    h = th.randn(3, D_MODEL)
    with th.no_grad():
        a, m = mod(tok, d, h)
    assert th.isfinite(a).all() and th.isfinite(m).all(), "NaN on an all-masked set"
    assert float(a.abs().max()) == 0.0 and float(m.abs().max()) == 0.0
    print("  all-masked token set gives finite zeros, no NaN")


# --------------------------------------------------------------------- §5.3
def _consistent_intruder_tokens(rng, n, d_nm):
    """A physically coherent intruder token block.

    The position pair and the range channel must describe the *same* aircraft, or
    the content logit is reading a token no environment can emit and the test
    measures the test. ``x_r``/``y_r`` are metres/1e5 (the deployed ``pos_norm``),
    ``intruder_distance`` is NM/250, and ``cos_track``/``sin_track`` are the unit
    vector of (``vx_r``, ``vy_r``) exactly as ``IntruderObservation`` builds them.
    """
    brg = rng.uniform(-np.pi, np.pi, size=n)
    d_m = d_nm * 1852.0
    v = rng.uniform(-1.5, 1.5, size=(n, 2))
    track = np.arctan2(v[:, 1], v[:, 0])
    tok = np.stack([d_m / 1e5 * np.cos(brg), d_m / 1e5 * np.sin(brg),
                    v[:, 0], v[:, 1], np.cos(track), np.sin(track),
                    d_nm / INTRUDER_DIST_NM], axis=-1)
    return th.as_tensor(tok[None], dtype=th.float32)


def test_gate_term_monotonicity():
    """The gate term itself, and its wiring.

    Content held exactly fixed -- the same token block at every step -- and only the
    range driving the gate increased. Then the only thing that can move the weight
    is ``-(d/D0)^2``, so the weight must be non-increasing, exactly and always. This
    is what checks the gate is wired to the right channel with the right normaliser;
    a gate reading a mis-scaled range would still be monotone in its own argument but
    would fail here against the ladder's spacing.
    """
    th.manual_seed(0)
    mod = TypeAttention(len(INTRUDER_KEYS), max_pool=True).eval()
    rng = np.random.default_rng(5)
    scales = np.array([1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0])
    violations, checked = 0, 0
    for trial in range(500):
        n = 10
        d_nm = rng.uniform(2.0, 20.0, size=n)
        tok = _consistent_intruder_tokens(rng, n, d_nm)
        h = th.as_tensor(rng.normal(size=(1, D_MODEL)), dtype=th.float32)
        prev = None
        for s in scales:
            d = d_nm.copy()
            d[0] *= float(s)
            d_t = th.as_tensor(d[None], dtype=th.float32)
            with th.no_grad():
                w = float(mod.attention_weights(tok, d_t, h)[0, 0])
            if prev is not None:
                checked += 1
                violations += int(w > prev + 1e-9)
            prev = w
    assert violations == 0, f"{violations}/{checked} gate-only range increases raised " \
                            f"the attention weight"
    print(f"  gate term alone (content fixed): 0/{checked} range increases raise the "
          f"weight")


def test_gate_end_to_end_monotonicity():
    """The far-field property, on the full logit.

    Pointwise monotonicity is deliberately not asserted: near the ownship the
    quadratic gate is nearly flat by design, and weighting there is meant to be
    content-driven -- a converging intruder at 6 NM should out-weight a receding one
    at 5. What is pinned is that a twentyfold increase in range never leaves an
    intruder more attended than it was. The pointwise residual is measured and
    printed rather than asserted, so a regression in it is still visible.
    """
    th.manual_seed(0)
    mod = TypeAttention(len(INTRUDER_KEYS), max_pool=True).eval()
    rng = np.random.default_rng(5)
    scales = np.array([1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0])
    end_violations, scenes = 0, 0
    pointwise, checked, worst = 0, 0, 0.0
    near_start, far_start = float("inf"), 0.0
    for trial in range(2000):
        n = 10
        d_nm = rng.uniform(2.0, 20.0, size=n)
        h = th.as_tensor(rng.normal(size=(1, D_MODEL)), dtype=th.float32)
        prev = first = prev_d = None
        for s in scales:
            d = d_nm.copy()
            d[0] *= float(s)
            # rebuilt at each range so every range-dependent feature moves together
            # and the geometry stays legal -- see _consistent_intruder_tokens
            tok = _consistent_intruder_tokens(np.random.default_rng(1000 + trial), n, d)
            d_t = tok[:, :, 6] * INTRUDER_DIST_NM      # as the extractor derives it
            with th.no_grad():
                w = float(mod.attention_weights(tok, d_t, h)[0, 0])
            if first is None:
                first = w
            if prev is not None:
                checked += 1
                if w > prev + 1e-9:
                    pointwise += 1
                    worst = max(worst, w - prev)
                    near_start = min(near_start, prev_d)
                    far_start = max(far_start, prev_d)
            prev, prev_d = w, d[0]
        scenes += 1
        if prev > first + 1e-9:
            end_violations += 1
    assert end_violations == 0, (f"{end_violations}/{scenes} scenes are more attended "
                                 f"at 20x range than at 1x")
    print(f"  end to end, 1x -> 20x range: 0/{scenes} scenes more attended")
    print(f"  pointwise residual (measured, not asserted): {pointwise}/{checked} "
          f"({100*pointwise/checked:.2f}%) increments, worst +{worst:.1e} against a "
          f"typical weight of ~0.10, every one of them moving an intruder that was "
          f"{near_start:.1f}-{far_start:.1f} NM out")


# --------------------------------------------------------------------- §5.4
def test_finite_on_extreme_obs(space):
    ex = EntityAttentionExtractor(space).eval()
    obs = _random_obs(space, batch=4)
    # every legal extreme the environment can actually emit at once
    obs["clearance_fan"] = th.zeros_like(obs["clearance_fan"])
    obs["traffic_fan"] = th.zeros_like(obs["traffic_fan"])
    obs["arc_lo"] = th.full_like(obs["arc_lo"], -2.0)
    obs["arc_hi"] = th.full_like(obs["arc_hi"], 2.0)
    obs["inside_hull"] = th.ones_like(obs["inside_hull"])
    obs["outside_sector"] = th.ones_like(obs["outside_sector"])
    obs["inside_sector"] = th.zeros_like(obs["inside_sector"])
    obs["intruder_distance"] = th.full_like(obs["intruder_distance"], 1.0)
    obs["waypoint_distance"] = th.full_like(obs["waypoint_distance"], 1.2)
    with th.no_grad():
        out = ex(obs)
    assert out.shape == (4, FEATURES_DIM), out.shape
    assert th.isfinite(out).all()
    # and the opposite extreme: everything on top of us
    obs["intruder_distance"] = th.full_like(obs["intruder_distance"], 0.0001)
    obs["obstacle_distance"] = th.zeros_like(obs["obstacle_distance"])
    obs["sector_point_distance"] = th.zeros_like(obs["sector_point_distance"])
    with th.no_grad():
        out2 = ex(obs)
    assert th.isfinite(out2).all()
    print(f"  output {tuple(out.shape)}, finite at both range extremes")


def test_gradients_reach_every_parameter(space):
    ex = EntityAttentionExtractor(space)
    obs = _random_obs(space, batch=4)
    ex(obs).sum().backward()
    dead = [n for n, p in ex.named_parameters()
            if p.grad is None or float(p.grad.abs().sum()) == 0.0]
    assert not dead, f"no gradient reached: {dead}"
    n_par = sum(p.numel() for p in ex.parameters())
    print(f"  gradients reach all {len(list(ex.named_parameters()))} tensors "
          f"({n_par} parameters), no dead branch")


# --------------------------------------------------------------------- §5.5
_ROUNDTRIP_CHILD = '''
import sys, numpy as np, torch as th
sys.path.insert(0, {root!r})
from scripts.policy_loader import load_policy      # must register the class
model = load_policy({path!r}, algo="sac")
d = np.load({obs!r})
obs = {{k: d[k] for k in d.files if k != "__actions__"}}
acts = np.stack([model.predict({{k: v[i] for k, v in obs.items()}},
                               deterministic=True)[0] for i in range(100)])
ref = d["__actions__"]
assert acts.shape == ref.shape, (acts.shape, ref.shape)
print("MAXDIFF", float(np.abs(acts - ref).max()))
'''


def test_save_load_roundtrip(space):
    """Save, then load in a **fresh interpreter** through the eval harness's own
    loader and reproduce 100 deterministic actions. Built with the launch
    configuration, ``share_features_extractor=False`` included, so this is a
    round-trip of the model that will actually be trained. This is what proves SB3's
    by-reference pickling of the extractor class actually resolves at eval time --
    a same-process reload would not, because the class is already imported."""
    from stable_baselines3 import SAC
    from scripts.eval_competition_model import build_env
    env = build_env("arcmask_pohull")
    model = SAC("MultiInputPolicy", env, device="cpu", seed=0, verbose=0,
                buffer_size=1000, learning_starts=10,
                policy_kwargs=dict(net_arch=[256],
                                   features_extractor_class=EntityAttentionExtractor,
                                   features_extractor_kwargs={},
                                   share_features_extractor=False))
    obs_batch = _random_obs(env.observation_space, batch=100,
                            rng=np.random.default_rng(99))
    np_obs = {k: v.numpy().astype(np.float32) for k, v in obs_batch.items()}
    acts = np.stack([model.predict({k: v[i] for k, v in np_obs.items()},
                                   deterministic=True)[0] for i in range(100)])
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "attn_roundtrip")
        model.save(path)
        obs_path = os.path.join(tmp, "obs.npz")
        np.savez(obs_path, __actions__=acts, **np_obs)
        src = _ROUNDTRIP_CHILD.format(root=REPO_ROOT, path=path, obs=obs_path)
        r = subprocess.run([sys.executable, "-c", src], capture_output=True,
                           text=True, cwd=REPO_ROOT)
        assert r.returncode == 0, r.stdout + r.stderr
        line = [l for l in r.stdout.splitlines() if l.startswith("MAXDIFF")][-1]
        diff = float(line.split()[1])
    env.close()
    assert diff == 0.0, f"fresh-process reload changed actions by {diff:.3e}"
    print(f"  fresh-process save->load->predict over 100 observations: "
          f"max |delta action| = {diff:.1e}")


def main():
    space = _space()
    print("\nNET_ATTN_SPEC.md §5 validation\n")
    groups = [
        ("5.1 permutation invariance",
         [("intruder slots", test_permutation_invariance_intruders),
          ("obstacle slots", test_permutation_invariance_obstacles),
          ("sector order discarded", test_sector_order_is_discarded)]),
        ("5.2 mask correctness",
         [("masked == removed", test_mask_equals_removal),
          ("all-masked is finite", test_all_masked_is_finite_and_zero)]),
        ("5.3 gate monotonicity",
         [("gate term, content fixed", test_gate_term_monotonicity),
          ("end to end 1x->20x", test_gate_end_to_end_monotonicity)]),
        ("5.4 finite / shape / gradients",
         [("finite at extremes", test_finite_on_extreme_obs),
          ("no dead branch", test_gradients_reach_every_parameter)]),
        ("5.5 harness round-trip", [("fresh-process reload", test_save_load_roundtrip)]),
    ]
    failed = []
    for header, tests in groups:
        print(header)
        for name, fn in tests:
            try:
                fn(space) if fn.__code__.co_argcount else fn()
            except AssertionError as exc:
                failed.append((header, name, str(exc).splitlines()[0]))
    print()
    if failed:
        print(f"{len(failed)} check(s) did not pass:")
        for header, name, msg in failed:
            print(f"  - {header} / {name}: {msg}")
        sys.exit(1)
    print("all passed")


if __name__ == "__main__":
    main()
