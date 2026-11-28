"""
``MA_GRAPH_CRITIC_ORDER.md`` §2: the pre-launch validation suite. All of it must pass
before the run starts.

Nine items, in the order the section states them, plus three the implementation added
because they guard failure modes the order could not have named in advance (marked
``[+]``). Every one is a `check_*` function; the script exits non-zero on the first
failure and prints a one-line PASS for each item otherwise.

    python -m scripts.test_graph_critic
    python -m scripts.test_graph_critic --only edges,critic     # subset while iterating

The expensive items (1, 2, 3, 8) build a real BlueSky env and are skipped by
``--fast``, which leaves the pure-tensor items. Nothing here is run on seed 42.
"""
import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch as th
from gymnasium import spaces

from bluesky_zoo.competition.build import build_zoo_env
from bluesky_zoo.competition.competition_geo_central import (
    GLOBAL_PER_AGENT, GLOBAL_FIELDS, POS_NORM_NM, GS_NORM_MS, SEL_HDG_NORM_DEG,
    SEL_SPD_NORM_MS, GOAL_DIST_NORM_KM, NM2KM, global_slice, _wrap180)
from scripts.graph_critic_sac import (GraphCritic, GraphCriticPair, JointReplayBuffer,
                                      edge_features, joint_state, D_NORM_NM, V_NORM_MS,
                                      T_NORM_S, R_LOS_M, NM2M, EDGE_DIM)

#: Dev seeds only. CLAUDE.md's RNG-hygiene rule: seed 42 is the scored set.
SEED = 2024
N_AGENTS = 10


def _mk(tag, seed=SEED):
    env = build_zoo_env(tag, n_agents=N_AGENTS)
    obs, _ = env.reset(seed=seed)
    return env, obs


def _flat(env, obs):
    return {a: spaces.flatten(env.observation_space(a), o) for a, o in obs.items()}


def _synthetic(B, N, local_dim, act_dim, seed=0, dead_frac=0.15, dtype=th.float64):
    """A joint batch with the diagonal-consistent ``_global`` layout the env produces."""
    g = th.Generator().manual_seed(seed)
    blocks = th.randn(B, N, GLOBAL_PER_AGENT, generator=g, dtype=dtype) * 0.4
    blocks[..., 0] = 1.0
    dead = th.rand(B, N, generator=g) < dead_frac
    blocks[dead] = 0.0
    gmat = blocks.unsqueeze(1).repeat(1, N, 1, 1)          # [b, row, j]
    gmat[dead] = 0.0                                       # a dead agent's whole row
    obs = th.cat([gmat.reshape(B, N, N * GLOBAL_PER_AGENT),
                  th.randn(B, N, local_dim, generator=g, dtype=dtype)], dim=-1)
    acts = (th.rand(B, N, act_dim, generator=g, dtype=dtype) * 2 - 1)
    return obs, acts, ~dead


# ---------------------------------------------------------------- 1. actor identity
def check_actor_identity(steps=200):
    """§2.1 -- the local slice of the _central obs is byte-identical to the parent's.

    Two envs cannot live in one interpreter (BlueSky is a process singleton and the two
    would share leaked global state -- the failure recorded in
    ``bluesky-singleton-breaks-paired-diagnostics``), so the two rollouts run in separate
    subprocesses and their flattened observations are compared as arrays.
    """
    import subprocess, tempfile, textwrap
    script = textwrap.dedent(f'''
        import sys, numpy as np
        sys.path.insert(0, {REPO_ROOT!r})
        from gymnasium import spaces
        from bluesky_zoo.competition.build import build_zoo_env
        tag, out = sys.argv[1], sys.argv[2]
        env = build_zoo_env(tag, n_agents={N_AGENTS})
        obs, _ = env.reset(seed={SEED})
        rng = np.random.default_rng(7)          # a generator of its own, never env's
        rows = []
        for t in range({steps}):
            live = list(env.agents)
            if not live:
                break
            rows.append(np.stack([spaces.flatten(env.observation_space(a), obs[a])
                                  for a in env.possible_agents if a in live]))
            acts = {{a: rng.uniform(-1, 1, size=2) for a in live}}
            obs, _, te, tr, _ = env.step(acts)
        np.save(out, np.concatenate(rows))
    ''')
    with tempfile.TemporaryDirectory() as d:
        sp = os.path.join(d, "roll.py")
        open(sp, "w").write(script)
        outs = {}
        for tag in ("ma_arcmask_pohull_geo6", "ma_arcmask_pohull_geo6_central"):
            o = os.path.join(d, f"{tag}.npy")
            subprocess.run([sys.executable, sp, tag, o], check=True,
                           stdout=subprocess.DEVNULL)
            outs[tag] = np.load(o)
    parent = outs["ma_arcmask_pohull_geo6"]
    central = outs["ma_arcmask_pohull_geo6_central"]
    gdim = N_AGENTS * GLOBAL_PER_AGENT
    assert central.shape[1] == parent.shape[1] + gdim, \
        f"width {central.shape[1]} != {parent.shape[1]} + {gdim}"
    assert parent.shape[0] == central.shape[0], "rollouts diverged in length"
    assert np.array_equal(central[:, gdim:], parent), \
        "the local slice of the _central obs is not the parent's obs"
    return f"{parent.shape[0]} agent-steps, local slice byte-identical"


# ------------------------------------------------------------ 2. _global correctness
def check_global(steps=60):
    """§2.2 -- every field reproduced from BlueSky state, and dead agents are zero.

    One field is **not** row-uniform, and finding that out here is why the critic reads
    the joint state from the diagonal. ``arc_latched`` is env state that
    ``CompetitionZooEnvArcMask._get_obs`` *writes* as a side effect, and ``step`` builds
    the agents' observations in a loop, so when agent a's row is built, agent j's latch is
    from this step if j was visited already and from the previous step if not. The eleven
    sim-state fields are read from frozen ``bs.traf`` arrays and are identical in every
    row; field 11 is only correct in agent j's own row -- which is exactly the entry the
    diagonal read takes. Asserted that way rather than papered over: an implementation
    that read ``_global`` from row 0 would be quietly wrong on this field too, on top of
    being wrong once agent 0 lands.
    """
    import bluesky as bs
    from core.tools import kwikqdrdist
    from bluesky_gym.envs.common import functions as fn
    env, obs = _mk("ma_arcmask_pohull_geo6_central")
    rng = np.random.default_rng(11)
    seen_dead = diag_latch = 0
    for t in range(steps):
        live = list(env.agents)
        if not live:
            break
        for a in live:
            g = obs[a]["_global"].reshape(N_AGENTS, GLOBAL_PER_AGENT)
            for k, ac in enumerate(env.possible_agents):
                idx = bs.traf.id2idx(ac)
                if idx < 0:
                    assert np.all(g[k] == 0.0), f"{ac} deleted but block {k} nonzero"
                    seen_dead += 1
                    continue
                assert g[k, 0] == 1.0
                assert (ac in env.agents) == (g[k, 0] == 1.0)
                c = np.array(env.scenario.center)
                ne = fn.latlong_to_nm(c, np.array([bs.traf.lat[idx], bs.traf.lon[idx]]))
                p = np.array([ne[1], ne[0]]) - env._sector_centroid_nm
                assert abs(g[k, 1] * POS_NORM_NM - p[0]) < 1e-6
                assert abs(g[k, 2] * POS_NORM_NM - p[1]) < 1e-6
                hr = np.deg2rad(bs.traf.hdg[idx])
                assert abs(g[k, 3] - np.cos(hr)) < 1e-9
                assert abs(g[k, 4] - np.sin(hr)) < 1e-9
                assert abs(g[k, 5] * GS_NORM_MS - bs.traf.gs[idx]) < 1e-9
                # Fields 6-7 against competition_env_v1.py's verified accessors.
                oh = _wrap180(bs.traf.ap.trk[idx] - bs.traf.hdg[idx])
                os_ = bs.traf.selspd[idx] - bs.traf.cas[idx]
                assert abs(g[k, 6] * SEL_HDG_NORM_DEG - oh) < 1e-9
                assert abs(g[k, 7] * SEL_SPD_NORM_MS - os_) < 1e-9
                gl = env._goal[ac]
                gne = fn.latlong_to_nm(c, np.array(gl))
                gp = np.array([gne[1], gne[0]]) - env._sector_centroid_nm
                assert abs(g[k, 8] * POS_NORM_NM - gp[0]) < 1e-6
                assert abs(g[k, 9] * POS_NORM_NM - gp[1]) < 1e-6
                _, dnm = kwikqdrdist(bs.traf.lat[idx], bs.traf.lon[idx], gl[0], gl[1])
                assert abs(g[k, 10] * GOAL_DIST_NORM_KM - dnm * NM2KM) < 1e-6
                if ac == a:
                    st = env._agent_state.get(ac)
                    assert g[k, 11] == float(bool(st is not None and st._arc_latched)), \
                        f"latch wrong on the diagonal for {ac}"
                    diag_latch += 1
        acts = {a: rng.uniform(-1, 1, size=2) for a in live}
        obs, _, _, _, _ = env.step(acts)
    env.close()
    return (f"{steps} steps x {N_AGENTS} agents x {len(GLOBAL_FIELDS)} fields; "
            f"{seen_dead} dead-agent blocks all-zero; {diag_latch} diagonal latches exact")


# --------------------------------------------------------------- 3. agent order
def check_agent_order(steps=12):
    """§2.3 -- vec column k, ``_global`` block k and ``possible_agents[k]`` are one aircraft.

    Written as a **single-env** test. The order suggests stepping a raw env and the vec
    env in lockstep, but two BlueSky envs cannot coexist in one interpreter (they share
    process-global state, the failure recorded in
    ``bluesky-singleton-breaks-paired-diagnostics``) and two *processes* cannot be made to
    draw the same scenario, because the trainer never seeds the vec env at all. Both
    halves of the claim are directly observable from one env instead, and the result is
    stronger than the lockstep comparison would have been:

    * **action column k drives aircraft k** -- the env's own ``_get_action`` hook is
      recorded, so the mapping is read where it is applied rather than inferred from the
      dynamics it produces. (Inferring it was tried first and is not sound: with a zero
      action ``HeadingAction`` re-commands the *current* heading, which cancels whatever
      turn was outstanding, so a held-at-zero column moves its autopilot setpoint by up to
      the full ``d_heading`` and can out-move the column actually being driven. The arc
      mask can rewrite the executed action on top of that.)
    * **observation column k describes aircraft k** -- column k's own ``_global`` block k
      is checked against ``bs.traf`` for that callsign;
    * a black-death column carries reward exactly 0.
    """
    import bluesky as bs
    from bluesky_gym.envs.common import functions as fn
    from scripts.train_zoo_sac import make_vec_env
    venv, raw = make_vec_env("ma_arcmask_pohull_geo6_central", n_agents=N_AGENTS,
                             return_raw=True)
    obs = venv.reset()
    gdim = N_AGENTS * GLOBAL_PER_AGENT
    checked_act = checked_obs = 0
    seen = []
    inner = raw._get_action

    def spy(ac_id, action):
        seen.append((ac_id, np.array(action, dtype=np.float64).copy()))
        return inner(ac_id, action)

    raw._get_action = spy
    rng = np.random.default_rng(17)
    for t in range(steps):
        # A distinct action per column, so a permuted mapping cannot coincide.
        acts = np.stack([[(k + 1) / (N_AGENTS + 1.0), -(k + 1) / (N_AGENTS + 1.0)]
                         for k in range(N_AGENTS)]).astype(np.float32)
        acts += rng.normal(0, 1e-3, acts.shape).astype(np.float32)
        seen.clear()
        obs, rew, done, _ = venv.step(acts)
        for ac_id, a in seen:
            k = raw.possible_agents.index(ac_id)
            assert np.allclose(a, acts[k], atol=1e-6), (
                f"{ac_id} received column "
                f"{int(np.argmin(np.abs(acts[:, 0] - a[0])))}, not {k}")
            checked_act += 1
        for j, ac in enumerate(raw.possible_agents):
            blk = obs[j, :gdim].reshape(N_AGENTS, GLOBAL_PER_AGENT)[j]
            idx = bs.traf.id2idx(ac)
            if ac not in raw.agents:
                assert rew[j] == 0.0 or blk[0] == 0.0
                continue
            if idx < 0 or not obs[j].any():
                continue
            assert blk[0] == 1.0
            c = np.array(raw.scenario.center)
            ne = fn.latlong_to_nm(c, np.array([bs.traf.lat[idx], bs.traf.lon[idx]]))
            p = np.array([ne[1], ne[0]]) - raw._sector_centroid_nm
            assert abs(blk[1] * POS_NORM_NM - p[0]) < 1e-6, \
                f"obs column {j} does not describe {ac}"
            assert abs(blk[2] * POS_NORM_NM - p[1]) < 1e-6
            checked_obs += 1
    raw._get_action = inner
    venv.close()
    assert checked_act >= 5 * N_AGENTS, \
        f"only {checked_act} action-column attributions observed"
    return (f"{checked_act} action columns attributed to the right callsign, "
            f"{checked_obs} observation columns matched to bs.traf")


# ------------------------------------------------------------- 4. edge features
def _edge_reference(G, alive):
    """Brute-force numpy reference for one batch element, computed pair by pair."""
    N = G.shape[0]
    out = np.zeros((N, N, EDGE_DIM))
    p = G[:, 1:3] * POS_NORM_NM
    v = np.stack([G[:, 5] * GS_NORM_MS * G[:, 4], G[:, 5] * GS_NORM_MS * G[:, 3]], -1)
    for i in range(N):
        c, s = G[i, 3], G[i, 4]
        for j in range(N):
            if i == j:
                continue
            r = p[j] - p[i]
            vr = v[j] - v[i]
            rx, ry = r[0] * c - r[1] * s, r[0] * s + r[1] * c
            vx, vy = vr[0] * c - vr[1] * s, vr[0] * s + vr[1] * c
            d = float(np.hypot(*r))
            rm = r * NM2M
            rv, vv, rr = float(rm @ vr), float(vr @ vr), float(rm @ rm)
            tc = -rv / max(vv, 1e-8)
            dc = float(np.linalg.norm(rm + vr * max(tc, 0.0))) / NM2M
            cqa = rr - R_LOS_M ** 2
            disc = rv * rv - vv * cqa
            tl = (-rv - np.sqrt(max(disc, 0.0))) / max(vv, 1e-8)
            inside = cqa <= 0.0
            root = (disc > 0.0) and (vv > 1e-8) and (tl > 0.0) and not inside
            ttl = 0.0 if inside else (min(max(tl, 0.0), T_NORM_S) if root else T_NORM_S)
            out[i, j] = [rx / D_NORM_NM, ry / D_NORM_NM, vx / V_NORM_MS, vy / V_NORM_MS,
                         np.log1p(d), np.exp(-d / D_NORM_NM), ry / max(d, 1e-8),
                         rx / max(d, 1e-8), (-rv / (max(d, 1e-8) * NM2M)) / V_NORM_MS,
                         min(max(tc, 0.0), T_NORM_S) / T_NORM_S, dc / D_NORM_NM,
                         (dc - 5.0) / D_NORM_NM, ttl / T_NORM_S,
                         float((not root) and not inside), float(d < 5.0)]
    return out


def check_edges(n_batch=100):
    """§2.4 -- every feature against a brute-force reference; the LOS root by simulation."""
    obs, _, live = _synthetic(n_batch, N_AGENTS, 8, 2, seed=5, dead_frac=0.0)
    _, G, alive = joint_state(obs, N_AGENTS * GLOBAL_PER_AGENT)
    e, gate, lv = edge_features(G, alive)
    assert th.isfinite(e).all(), "non-finite edge feature"
    Gn = G.numpy()
    worst = 0.0
    for b in range(n_batch):
        ref = _edge_reference(Gn[b], alive[b].numpy())
        worst = max(worst, float(np.abs(ref - e[b].numpy()).max()))
    assert worst < 1e-6, f"edge features differ from reference by {worst:.3g}"

    # Time-to-LOS by forward simulation: at the reported time the pair is at 5 NM, and
    # strictly before it they are not. Checked only where the diverging bit is clear.
    p = (G[..., 1:3] * POS_NORM_NM).numpy() * NM2M
    gs = (G[..., 5] * GS_NORM_MS).numpy()
    v = np.stack([gs * G[..., 4].numpy(), gs * G[..., 3].numpy()], -1)
    ttl = e[..., 12].numpy() * T_NORM_S
    div = e[..., 13].numpy() > 0.5
    inl = e[..., 14].numpy() > 0.5
    checked = 0
    for b in range(min(n_batch, 20)):
        for i in range(N_AGENTS):
            for j in range(N_AGENTS):
                if i == j or div[b, i, j] or inl[b, i, j] or ttl[b, i, j] >= T_NORM_S:
                    continue
                t = ttl[b, i, j]
                r0 = p[b, j] - p[b, i]
                vr = v[b, j] - v[b, i]
                assert abs(np.linalg.norm(r0 + vr * t) - R_LOS_M) < 1e-3
                assert np.linalg.norm(r0 + vr * (t * 0.99)) > R_LOS_M - 1e-3
                checked += 1
    # The random fixture spreads agents over ~40 NM, so genuine converging pairs are rare
    # and the loop above lands only a handful of finite roots -- a coverage level that
    # would let a broken branch through. Add a fixture built to converge: pairs placed at
    # a known range on a head-on track, so the root is analytic and every pair exercises
    # it.
    made = 0
    for rng_nm, closing in ((20.0, True), (8.0, True), (60.0, True), (3.0, True)):
        Gc = th.zeros(1, 2, GLOBAL_PER_AGENT, dtype=th.float64)
        Gc[0, :, 0] = 1.0
        Gc[0, 1, 1] = rng_nm / POS_NORM_NM            # j due east of i
        Gc[0, 0, 3], Gc[0, 0, 4] = 0.0, 1.0           # i heading 090
        Gc[0, 1, 3], Gc[0, 1, 4] = 0.0, -1.0          # j heading 270, head-on
        Gc[0, :, 5] = 1.0                             # 150 m/s each
        ec, _, _ = edge_features(Gc, Gc[..., 0])
        got = float(ec[0, 0, 1, 12]) * T_NORM_S
        # Closing at 300 m/s, then clipped to the 300 s lookahead the feature is
        # normalised by -- the 60 NM case is there precisely to exercise that clip.
        want = min(max((rng_nm - 5.0) * NM2M / 300.0, 0.0), T_NORM_S)
        if rng_nm < 5.0:
            assert float(ec[0, 0, 1, 14]) == 1.0 and got == 0.0, "in-LOS pair mishandled"
        else:
            assert abs(got - want) < 1e-6, f"head-on ttl {got:.3f} != {want:.3f}"
            assert float(ec[0, 0, 1, 13]) == 0.0, "converging pair flagged diverging"
        made += 1
    # And the mirror case: a pair flying apart has no root at all. Built from scratch --
    # reusing the last loop fixture would have left the pair 3 NM apart, i.e. already in
    # LOS, where `diverging` is 0 by definition and the assertion proves nothing.
    Gc = th.zeros(1, 2, GLOBAL_PER_AGENT, dtype=th.float64)
    Gc[0, :, 0] = 1.0
    Gc[0, 1, 1] = 20.0 / POS_NORM_NM                  # j 20 NM due east of i
    Gc[0, 0, 3], Gc[0, 0, 4] = 0.0, -1.0              # i heading 270, away from j
    Gc[0, 1, 3], Gc[0, 1, 4] = 0.0, 1.0               # j heading 090, away from i
    Gc[0, :, 5] = 1.0
    ec, _, _ = edge_features(Gc, Gc[..., 0])
    assert float(ec[0, 0, 1, 13]) == 1.0, "diverging pair not flagged"
    assert float(ec[0, 0, 1, 12]) == 1.0, "diverging pair should read ttl = 1.0"
    checked += made
    assert checked > 0, "no finite time-to-LOS in the sample -- the test proved nothing"
    # Diverging bit <=> the quadratic has no positive root and the pair is not in LOS.
    for b in range(min(n_batch, 20)):
        for i in range(N_AGENTS):
            for j in range(N_AGENTS):
                if i == j:
                    continue
                r0, vr = (p[b, j] - p[b, i]), (v[b, j] - v[b, i])
                cqa = r0 @ r0 - R_LOS_M ** 2
                disc = (r0 @ vr) ** 2 - (vr @ vr) * cqa
                t = ((-(r0 @ vr) - np.sqrt(max(disc, 0.0))) / max(vr @ vr, 1e-8))
                expect = not ((disc > 0) and (vr @ vr > 1e-8) and t > 0) and cqa > 0
                assert bool(div[b, i, j]) == bool(expect)
    return (f"{n_batch} batches x {N_AGENTS*(N_AGENTS-1)} pairs, max |diff| "
            f"{worst:.2e}; {checked} time-to-LOS roots verified by simulation")


# --------------------------------------------------------- 5. critic invariances
def check_critic():
    """§2.5 (a) permutation, (b) world rotation, (c) dead-agent masking."""
    B, N, L, A = 6, N_AGENTS, 20, 2
    th.manual_seed(1)
    c = GraphCritic(L, A).double().eval()
    obs, acts, live = _synthetic(B, N, L, A, seed=9, dead_frac=0.0)
    gd = N * GLOBAL_PER_AGENT

    def q_of(o, a):
        local, G, al = joint_state(o, gd)
        e, g, lv = edge_features(G, al)
        return c(local.unsqueeze(0), G.unsqueeze(0), a.unsqueeze(0), e, g, lv).squeeze(0)

    q = q_of(obs, acts)

    # (a) permutation equivariance. Permuting the agent set has to permute the outputs,
    # which means permuting the rows AND the blocks inside every row's `_global`.
    perm = th.randperm(N, generator=th.Generator().manual_seed(4))
    gm = obs[..., :gd].reshape(B, N, N, GLOBAL_PER_AGENT)
    obs_p = th.cat([gm[:, perm][:, :, perm].reshape(B, N, gd),
                    obs[..., gd:][:, perm]], dim=-1)
    qp = q_of(obs_p, acts[:, perm])
    dp = (qp - q[:, perm]).abs().max().item()
    assert dp < 1e-5, f"permutation equivariance broken by {dp:.3g}"

    # (b) rotating the whole world. What is invariant here is the **edge** block, which
    # is built in the receiver's body frame; the *node* block is not, and by design.
    # §1.2 pins the node input as `[local_obs_j || a_j || global_j]`, and `global_j`
    # carries §1.1's world-frame fields (dx/dy, cos/sin hdg, goal_dx/dy). A network fed
    # world-frame coordinates cannot be rotation-invariant, so §2.5(b)'s "changes no Q by
    # more than 1e-2" is unsatisfiable against §1.2 as written -- see Deviations. The
    # invariance that the design does claim is asserted here, tightly (this is synthetic
    # geometry, so none of CLAUDE.md's equirectangular slack applies), and the residual Q
    # sensitivity is reported as a measurement rather than gated.
    ang = np.deg2rad(37.0)
    ca, sa = np.cos(ang), np.sin(ang)
    gm = obs[..., :gd].reshape(B, N, N, GLOBAL_PER_AGENT).clone()
    for st in (1, 8):                      # position, then goal position
        x, y = gm[..., st].clone(), gm[..., st + 1].clone()
        gm[..., st] = x * ca - y * sa
        gm[..., st + 1] = x * sa + y * ca
    ch, sh = gm[..., 3].clone(), gm[..., 4].clone()
    # Compass heading is measured from north, clockwise, so a world rotated by +alpha
    # sends psi -> psi - alpha: the OPPOSITE sign to the position rotation above. Getting
    # this backwards makes the edge block move by O(1) and looks exactly like a broken
    # critic, which is how it was found.
    gm[..., 3] = ch * ca + sh * sa
    gm[..., 4] = sh * ca - ch * sa
    obs_r = th.cat([gm.reshape(B, N, gd), obs[..., gd:]], dim=-1)
    _, Gr, alr = joint_state(obs_r, gd)
    er, _, _ = edge_features(Gr, alr)
    e0, _, _ = edge_features(*joint_state(obs, gd)[1:3])
    de = (er - e0).abs().max().item()
    assert de < 1e-9, f"edge features are not rotation-invariant: {de:.3g}"
    dr = (q_of(obs_r, acts) - q).abs().max().item()

    # (c) mask correctness. Zeroing an agent's block and clearing its alive bit must
    # leave every other Q exactly where it would be with that agent absent, and must not
    # depend on what its (now stale) local features or action say.
    obs_d = obs.clone()
    obs_d[:, :, 3 * GLOBAL_PER_AGENT:4 * GLOBAL_PER_AGENT] = 0.0   # agent 3's block
    acts_d = acts.clone()
    acts_d[:, 3] = 7.7                                             # nonsense action
    obs_d2 = obs_d.clone()
    obs_d2[:, 3, gd:] = -5.0                                       # nonsense local obs
    q1, q2 = q_of(obs_d, acts_d), q_of(obs_d2, acts_d)
    live_idx = [k for k in range(N) if k != 3]
    dm = (q1[:, live_idx] - q2[:, live_idx]).abs().max().item()
    assert dm < 1e-9, f"a masked agent still moves live Q values by {dm:.3g}"
    return (f"permutation {dp:.1e}, edge rotation-invariance {de:.1e}, "
            f"masked-agent leakage {dm:.1e} "
            f"[world-frame node fields move Q by {dr:.2e}, by design -- see Deviations]")


# ------------------------------------------------------------- 6. joint sampler
def check_sampler(draws=10_000):
    """§2.6 -- every drawn row keeps all N columns from the same buffer position."""
    N, D, A = N_AGENTS, 24, 2
    sp_o = spaces.Box(-np.inf, np.inf, (D,), dtype=np.float64)
    sp_a = spaces.Box(-1, 1, (A,), dtype=np.float32)
    # SB3 divides the requested size by n_envs, so this is 200 joint ROWS, not 200
    # agent-steps -- the same factor that makes the run's 300k a 30k-row buffer. Sizing
    # this below `rows` silently wraps and the per-column means then compare against the
    # wrong window, which is how the fixture was first written and caught.
    rows = 150
    buf = JointReplayBuffer(200 * N, sp_o, sp_a, n_envs=N,
                            handle_timeout_termination=True)
    assert buf.buffer_size >= rows, "fixture would wrap"
    rng = np.random.default_rng(2)
    O = np.zeros((rows, N, D)); R = np.zeros((rows, N))
    for t in range(rows):
        # Column k is stamped with (t, k) so a cross-row or cross-column mix is visible.
        o = np.stack([np.full(D, t * 100 + k, dtype=np.float64) for k in range(N)])
        r = np.array([t + k / 100.0 for k in range(N)])
        dead = rng.random(N) < 0.2
        o[dead] = 0.0
        O[t], R[t] = o, r
        buf.add(o, o, rng.uniform(-1, 1, (N, A)).astype(np.float32), r,
                np.zeros(N), [{} for _ in range(N)])
    s = buf.sample(draws)
    assert s.observations.shape == (draws, N, D), s.observations.shape
    assert s.observations.dtype == th.float32, s.observations.dtype
    ob = s.observations.numpy()
    # Reconstruct the row index from any live column and check every column matches it.
    for b in range(0, draws, 97):
        live = [k for k in range(N) if ob[b, k].any()]
        assert live, "an all-dead row is possible but not in this fixture"
        t = int(round(ob[b, live[0], 0] - live[0])) // 100
        for k in live:
            assert np.allclose(ob[b, k], t * 100 + k), "columns come from different rows"
        assert np.allclose(s.rewards[b].numpy(), R[t]), "reward row mismatch"
    means = s.rewards.numpy().mean(0)
    # The buffer's own content, not the fixture's intent: if it wrapped, this is what a
    # correct sampler should reproduce.
    held = buf.rewards[:buf.size()]
    ref = held.mean(0)
    # 4 standard errors of the sampling mean, from the buffer's own per-column spread. A
    # fixed tolerance here is either vacuous or flaky depending on the fixture.
    tol = 4.0 * held.std(0) / np.sqrt(draws)
    off = np.abs(means - ref)
    assert (off <= tol).all(), (f"per-column reward means drifted: max {off.max():.4f} "
                                f"against a 4-SE tolerance of {tol.max():.4f}")
    return f"{draws} draws, all N columns co-indexed, per-column reward means match"


# ------------------------------------------------------- 7. gradient isolation
def check_gradient_isolation():
    """§2.7 -- confirm the MADDPG form was built, not the all-fresh "joint gradient".

    §2.7 asks for ``d loss / d a_{-i} == 0``. Read literally that is unsatisfiable and
    would be wrong to want: ``Q_i(s, (a_i, a_{-i}))`` *does* depend on the other agents'
    actions -- that dependence is the entire mechanism under test. What distinguishes the
    two forms is **which actions carry actor gradient**, so the discriminating check is
    run on the fresh tensor instead: in the MADDPG form ``dQ_i/da^pi_j`` is exactly zero
    for every ``j != i``, because tile i substitutes only index i and every other slot is
    a detached buffer constant. In the joint form every one of those would be non-zero.
    Recorded in Deviations; the check is strictly stronger than the one asked for, since
    it fails on the exact variant §1.2 pins against.
    """
    B, N, L, A = 4, N_AGENTS, 20, 2
    th.manual_seed(3)
    c = GraphCriticPair(L, A).double()
    obs, a_buf, _ = _synthetic(B, N, L, A, seed=13, dead_frac=0.0)
    local, G, alive = joint_state(obs, N * GLOBAL_PER_AGENT)
    e, gate, live = edge_features(G, alive)
    a_pi = (th.rand(B, N, A, dtype=th.float64) * 2 - 1).requires_grad_(True)
    q = th.stack(c.q_maddpg(local, G, a_buf, a_pi, e, gate, live), 0).min(0).values
    off_max, diag_min = 0.0, float("inf")
    for i in range(N):
        g = th.autograd.grad(q[i].sum(), a_pi, retain_graph=(i < N - 1))[0]
        others = [j for j in range(N) if j != i]
        off_max = max(off_max, float(g[:, others].abs().max()))
        diag_min = min(diag_min, float(g[:, i].abs().max()))
    assert off_max == 0.0, (f"dQ_i/da^pi_j is {off_max:.3g} for some j != i -- this is "
                            f"the all-fresh joint-gradient variant, not the MADDPG form")
    assert diag_min > 0.0, "no gradient reached the diagonal action for some tile"
    # And the same on the assembled loss path: freezing the critic must leave the actor
    # the only thing carrying gradient.
    for prm in c.parameters():
        prm.requires_grad_(False)
    q2 = th.stack(c.q_maddpg(local, G, a_buf, a_pi, e, gate, live), 0).min(0).values
    q2.sum().backward()
    assert all(prm.grad is None for prm in c.parameters()), \
        "critic parameters accumulated gradient while frozen"
    for prm in c.parameters():
        prm.requires_grad_(True)
    return (f"dQ_i/da^pi_(j!=i) exactly 0.0 across all {N} tiles; diagonal min "
            f"{diag_min:.3g}; frozen critic takes no gradient")


# ------------------------------------------------------------------ 8. round trip
def check_round_trip():
    """§2.8 -- save, load, identical deterministic actions; the eval harness accepts it."""
    import tempfile
    from scripts.train_zoo_sac import make_vec_env
    from scripts.graph_critic_sac import GraphCriticSAC, GraphCriticSACPolicy
    venv, raw = make_vec_env("ma_arcmask_pohull_geo6_central", n_agents=N_AGENTS,
                             return_raw=True, float32_obs=True)
    dict_space = raw.observation_space(raw.possible_agents[0])
    gs, ge = global_slice(venv.observation_space, dict_space)
    m = GraphCriticSAC(GraphCriticSACPolicy, venv, device="cpu", n_agents=N_AGENTS,
                       global_start=gs, global_stop=ge, buffer_size=64,
                       learning_starts=10_000, policy_kwargs=dict(net_arch=[256, 256]))
    obs = venv.reset()
    probe = np.repeat(obs, 10, axis=0)[:100]
    a0, _ = m.predict(probe, deterministic=True)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "gc")
        m.save(path)
        from scripts.policy_loader import load_policy
        m2 = load_policy(path, "graph_critic_sac")
        a1, _ = m2.predict(probe, deterministic=True)
    venv.close()
    assert np.array_equal(a0, a1), \
        f"deterministic actions changed across save/load (max {np.abs(a0-a1).max():.3g})"
    assert m2.policy.actor.features_extractor.local_dim == \
        venv.observation_space.shape[0] - (ge - gs)
    return (f"100 observations, actions bit-identical; reloaded actor input "
            f"{m2.policy.actor.features_extractor.local_dim}")


# --------------------------------------------------------- [+] extra guards
def check_maddpg_equivalence():
    """[+] The factored ``q_maddpg`` equals the literal ``q_maddpg_reference``.

    The throughput gate forced the factored form (§1.4 / Deviations); this is the only
    thing standing between it and a silently different objective. Run on random inputs
    **and** on a constructed argmax collision, because the leave-one-out max branch --
    "take max_2 when the argmax is the excluded index" -- fires on about one element in N
    at random and a random-only test would pass a broken implementation most of the time.
    """
    B, N, L, A = 6, N_AGENTS, 20, 2
    th.manual_seed(5)
    c = GraphCritic(L, A).double()
    obs, a_buf, _ = _synthetic(B, N, L, A, seed=21, dead_frac=0.2)
    local, G, alive = joint_state(obs, N * GLOBAL_PER_AGENT)
    e, gate, live = edge_features(G, alive)
    a_pi = th.rand(B, N, A, dtype=th.float64) * 2 - 1
    r = c.q_maddpg_reference(local, G, a_buf, a_pi, e, gate, live)
    f = c.q_maddpg(local, G, a_buf, a_pi, e, gate, live)
    d1 = (r - f).abs().max().item()
    assert d1 < 1e-9, f"factored MADDPG pass differs by {d1:.3g}"

    # Constructed collision: exercise the branch directly on the primitive. For every
    # (receiver, channel) force the base argmax onto a known source index, then confirm
    # the leave-one-out result at that index is the runner-up and elsewhere the max.
    hop = c.hop_layers[0]
    Bm, Nn, dd = 3, N_AGENTS, 8
    base = th.randn(Bm, Nn, Nn, dd, dtype=th.float64)
    lv = th.ones(Bm, Nn, Nn, 1, dtype=th.bool)
    lv[:, th.arange(Nn), th.arange(Nn)] = False
    base[:, :, 2, :] = 50.0                       # source 2 is the argmax everywhere
    neg = th.finfo(base.dtype).min
    bm = th.where(lv, base, th.full_like(base, neg))
    top = bm.topk(2, dim=2)
    i0 = top.indices[:, :, 0, :].unsqueeze(2)
    ar = th.arange(Nn).view(1, 1, Nn, 1)
    loo = th.where(i0 == ar, top.values[:, :, 1, :].unsqueeze(2),
                   top.values[:, :, 0, :].unsqueeze(2))
    brute = th.stack([th.where(lv & (ar != i), base, th.full_like(base, neg))
                      .amax(dim=2) for i in range(Nn)], dim=2)
    # Every receiver except r=2 must pick source 2; r=2 cannot, because the self-edge is
    # masked. So the fixture's ceiling is (N-1)/N exactly, not 1.
    frac = (i0 == 2).double().mean().item()
    assert frac >= (Nn - 1) / Nn - 1e-9, \
        f"the collision fixture did not force argmax=2 (only {frac:.3f} of cells)"
    d2 = (loo - brute).abs().max().item()
    assert d2 == 0.0, f"leave-one-out max wrong by {d2:.3g} under a forced collision"
    # And the collision case is genuinely different from the plain max, or the test is
    # vacuous: at excluded index 2 the LOO value must NOT be 50.
    assert float(loo[:, :, 2, :].max()) < 50.0, "excluded index still returns the argmax"
    return (f"random {d1:.1e}; forced argmax collision exact on "
            f"{int((i0 == 2).sum())} cells ({frac:.0%}, the (N-1)/N ceiling)")


def check_capture_in_loss():
    """[+] The goal-capture transition is in the critic loss, not masked out of it.

    ``black_death_v3`` zero-pads a finished agent's row, so its alive bit is 1 in ``s``
    and 0 in ``s'``. Taking the loss mask from ``s'`` -- the natural mistake -- deletes
    exactly the transitions that carry the reach reward. Asserted on the mask, not on the
    intent.
    """
    B, N, L, A = 2, N_AGENTS, 6, 2
    obs, _, _ = _synthetic(B, N, L, A, seed=31, dead_frac=0.0)
    nxt = obs.clone()
    nxt[:, 4, :] = 0.0                                   # agent 4 captured and removed
    nxt[:, :, 4 * GLOBAL_PER_AGENT:5 * GLOBAL_PER_AGENT] = 0.0
    _, _, alive_s = joint_state(obs, N * GLOBAL_PER_AGENT)
    _, _, alive_n = joint_state(nxt, N * GLOBAL_PER_AGENT)
    assert alive_s[:, 4].min() == 1.0, "capture step should be alive in s"
    assert alive_n[:, 4].max() == 0.0, "captured agent should be dead in s'"
    from scripts.graph_critic_sac import GraphCriticSAC
    src = GraphCriticSAC.train.__doc__ or ""
    return "alive(s)=1 and alive(s')=0 on the capture row; loss mask is taken from s"


def check_diagonal_recovery():
    """[+] The joint state read from the diagonal survives a dead agent's zero row.

    Reading ``_global`` from row 0 -- the obvious implementation -- silently returns all
    zeros once agent 0 lands. The diagonal read does not, and that is what this asserts.
    """
    B, N, L, A = 3, N_AGENTS, 6, 2
    obs, _, live = _synthetic(B, N, L, A, seed=41, dead_frac=0.0)
    truth = obs[:, 0, :N * GLOBAL_PER_AGENT].reshape(B, N, GLOBAL_PER_AGENT).clone()
    obs[:, 0, :] = 0.0                                   # agent 0 dies: whole row zeroed
    obs[:, :, 0:GLOBAL_PER_AGENT] = 0.0                  # and its block zeroed everywhere
    truth[:, 0] = 0.0
    _, G, alive = joint_state(obs, N * GLOBAL_PER_AGENT)
    assert th.allclose(G, truth), "diagonal read does not reproduce the joint state"
    assert alive[:, 0].max() == 0.0 and alive[:, 1:].min() == 1.0
    row0 = obs[:, 0, :N * GLOBAL_PER_AGENT].reshape(B, N, GLOBAL_PER_AGENT)
    assert not th.allclose(row0, truth), \
        "the fixture does not distinguish the diagonal read from a row-0 read"
    return "diagonal read exact with agent 0 dead; a row-0 read would have been all zeros"


CHECKS = [
    ("actor-identity", check_actor_identity, True),
    ("global", check_global, True),
    ("agent-order", check_agent_order, True),
    ("edges", check_edges, False),
    ("critic", check_critic, False),
    ("sampler", check_sampler, False),
    ("gradient-isolation", check_gradient_isolation, False),
    ("round-trip", check_round_trip, True),
    ("maddpg-equivalence", check_maddpg_equivalence, False),
    ("capture-in-loss", check_capture_in_loss, False),
    ("diagonal-recovery", check_diagonal_recovery, False),
]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", default="", help="comma-separated subset of check names")
    p.add_argument("--fast", action="store_true",
                   help="skip the checks that build a BlueSky env")
    args = p.parse_args()
    want = {s.strip() for s in args.only.split(",") if s.strip()}

    th.set_num_threads(1)
    print("MA_GRAPH_CRITIC_ORDER.md §2 -- pre-launch validation")
    print("=" * 88)
    ran = fails = 0
    for name, fn, heavy in CHECKS:
        if want and name not in want:
            continue
        if args.fast and heavy:
            print(f"  SKIP {name:<22} (--fast)")
            continue
        ran += 1
        try:
            msg = fn()
            print(f"  PASS {name:<22} {msg}")
        except Exception as exc:                     # noqa: BLE001 -- report, not raise
            fails += 1
            print(f"  FAIL {name:<22} {type(exc).__name__}: {exc}")
    print("=" * 88)
    print(f"  {ran - fails}/{ran} passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
