"""
``MA_GRAPH_CRITIC_ORDER.md`` §1.2: SAC with a centralised **graph** critic and an
unchanged local MLP actor.

Four classes, and SB3's ``SAC`` is subclassed rather than modified, so every inherited
default this order does not name stays at the E2 value:

* ``JointReplayBuffer``   -- samples whole joint rows instead of one random agent column.
* ``GraphCritic``         -- the 2-hop attention/max-pool graph Q-network; all N Q-values
                             from one pass.
* ``GraphCriticSACPolicy``-- E2's ``MlpPolicy`` actor on the local slice, graph critics.
* ``GraphCriticSAC``      -- overrides ``train()`` only, MADDPG-form actor loss.

**What is being tested** is credit assignment, not the actor. The actor is E2's: same
``net_arch=[256, 256]``, same flat local observation, ``_global`` removed by a
``SliceExtractor`` whose offsets come from the flattened space and are asserted at
construction (``competition_geo_central.global_slice``).

Three implementation facts, each a place a plausible implementation would be silently
wrong:

1. **The joint state is read from the diagonal.** Every live agent's row carries the same
   ``_global`` vector, but ``black_death_v3`` zero-pads a *dead* agent's whole row, so
   "read ``_global`` from row 0" is wrong the moment agent 0 lands. Agent j's own block
   inside agent j's own row, however, is right in both cases -- j's true state while j is
   alive, and zero when j is dead, which is exactly what the layout specifies for a dead
   agent. So ``G[b, j] = obs[b, j].global.reshape(N, 12)[j]`` reconstructs the joint state
   exactly, with no need to know which rows are live first.

2. **Two different masks.** ``alive`` from ``observations`` decides which agent-steps
   enter a loss; ``alive`` from ``next_observations`` gates the graph in the *target*
   pass. Conflating them deletes every goal-capture transition -- the one carrying the
   reach reward -- from the critic loss, because the captured agent is alive in ``s`` and
   zero-padded in ``s'``.

3. **The message MLP is evaluated in factored form.** ``Linear([h_i, h_j, e])`` is
   identically ``W1 h_i + W2 h_j + W3 e + b``; that form never materialises the
   ``(B, N, N, 143)`` concatenation, and since ``e`` depends only on ``_global`` and on no
   action, ``W3 e`` is computed **once** and broadcast across the N tiles of the MADDPG
   pass. Same arithmetic, several times less of it. The tiled pass also reads only the
   diagonal node's Q, so the last hop computes messages into that one receiver per tile
   instead of all N (``recv_idx``). Both are exact, not approximations, and
   ``scripts/test_graph_critic.py`` checks the factored and restricted paths against the
   concatenated full-readout one.
"""
import time

import numpy as np
import torch as th
from torch import nn
import torch.nn.functional as F

from stable_baselines3 import SAC
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.type_aliases import ReplayBufferSamples
from stable_baselines3.common.utils import polyak_update
from stable_baselines3.sac.policies import SACPolicy

from bluesky_zoo.competition.competition_geo_central import (
    GLOBAL_PER_AGENT, POS_NORM_NM, GS_NORM_MS)

NM2M = 1852.0
#: Separation minimum, the world rule. Metres.
R_LOS_M = 5.0 * NM2M
#: Edge normalisers (§1.2). 50 NM is `CLAUDE.md`'s relevance horizon, 300 s the lookahead
#: it is derived from.
D_NORM_NM = 50.0
V_NORM_MS = 150.0
T_NORM_S = 300.0
EDGE_DIM = 15
EPS = 1e-8


# ---------------------------------------------------------------------- geometry
def joint_state(obs, global_dim):
    """Split a joint observation batch into ``(local, G, alive)``.

    ``obs`` is ``(B, N, D)``: the N agents' full flat observations for one env step, each
    with the ``_global`` block leading. ``G`` is taken from the diagonal (module docstring,
    fact 1).
    """
    B, N, _ = obs.shape
    gpa = GLOBAL_PER_AGENT
    assert global_dim == N * gpa, f"global block {global_dim} != {N} x {gpa}"
    gmat = obs[..., :global_dim].reshape(B, N, N, gpa)
    idx = th.arange(N, device=obs.device)
    G = gmat[:, idx, idx, :]
    return obs[..., global_dim:], G, G[..., 0]


def edge_features(G, alive):
    """Directed edge features ``e_{j->i}`` in receiver ``i``'s body frame.

    Returns ``(e, gate, live)``, all indexed ``[b, i, j]`` with the receiver first:
    ``e`` is ``(B, N, N, 15)``, ``gate`` the soft relevance weight
    ``exp(-(d/50 NM)^2) * alive_j`` zeroed on the diagonal, and ``live`` the boolean
    ``alive_j and j != i`` used to mask attention and max-pool.

    Parameter-free, so it is computed once per batch and shared by both twin critics and
    by every tile of the actor pass.
    """
    B, N, _ = G.shape
    p = G[..., 1:3] * POS_NORM_NM                    # (B, N, 2) east/north, NM
    cos_h, sin_h = G[..., 3], G[..., 4]
    gs = G[..., 5] * GS_NORM_MS                      # m/s
    v = th.stack([gs * sin_h, gs * cos_h], dim=-1)   # (B, N, 2) east/north, m/s

    r = p.unsqueeze(1) - p.unsqueeze(2)              # [b,i,j] = p_j - p_i, NM
    vr = v.unsqueeze(1) - v.unsqueeze(2)             # [b,i,j] = v_j - v_i, m/s

    # Into i's body frame: x right of the nose, y along it. hdg is compass, so
    # (east, north) -> (e cos - n sin, e sin + n cos) puts north on +y at hdg 0.
    c = cos_h.view(B, N, 1, 1)
    s = sin_h.view(B, N, 1, 1)
    r_x = r[..., 0:1] * c - r[..., 1:2] * s
    r_y = r[..., 0:1] * s + r[..., 1:2] * c
    v_x = vr[..., 0:1] * c - vr[..., 1:2] * s
    v_y = vr[..., 0:1] * s + vr[..., 1:2] * c

    d_nm = th.linalg.norm(r, dim=-1, keepdim=True)   # (B, N, N, 1)
    d_safe = d_nm.clamp_min(EPS)
    r_m = r * NM2M
    rv = (r_m * vr).sum(-1, keepdim=True)            # m^2/s
    vv = (vr * vr).sum(-1, keepdim=True)             # m^2/s^2
    rr = (r_m * r_m).sum(-1, keepdim=True)           # m^2

    closure = -rv / (d_safe * NM2M)                  # m/s, positive = closing
    tcpa_raw = -rv / vv.clamp_min(EPS)               # s
    dcpa_m = th.linalg.norm(r_m + vr * tcpa_raw.clamp_min(0.0), dim=-1, keepdim=True)
    dcpa_nm = dcpa_m / NM2M

    # Time to first loss of separation: smallest positive root of |r + v t| = 5 NM.
    cq = rr - R_LOS_M ** 2
    disc = rv * rv - vv * cq
    t_los = (-rv - th.sqrt(disc.clamp_min(0.0))) / vv.clamp_min(EPS)
    inside = cq <= 0.0
    has_root = (disc > 0.0) & (vv > EPS) & (t_los > 0.0) & (~inside)
    diverging = (~has_root) & (~inside)
    # No root -> the pair never loses separation on the current vectors. `_cpa`'s inf
    # sentinel is never formed, let alone passed on (CLAUDE.md Features note).
    ttl = th.where(inside, th.zeros_like(t_los),
                   th.where(has_root, t_los.clamp(0.0, T_NORM_S),
                            th.full_like(t_los, T_NORM_S)))

    e = th.cat([
        r_x / D_NORM_NM, r_y / D_NORM_NM,
        v_x / V_NORM_MS, v_y / V_NORM_MS,
        th.log1p(d_nm),
        th.exp(-d_nm / D_NORM_NM),
        r_y / d_safe, r_x / d_safe,                  # cos/sin bearing of j from i
        closure / V_NORM_MS,
        tcpa_raw.clamp(0.0, T_NORM_S) / T_NORM_S,
        dcpa_nm / D_NORM_NM,
        (dcpa_nm - 5.0) / D_NORM_NM,
        ttl / T_NORM_S,
        diverging.to(G.dtype),
        (d_nm < 5.0).to(G.dtype),
    ], dim=-1)

    off = (1.0 - th.eye(N, device=G.device, dtype=G.dtype)).view(1, N, N, 1)
    e = e * off
    gate = th.exp(-(d_nm / D_NORM_NM) ** 2) * alive.view(B, 1, N, 1) * off
    live = (alive.view(B, 1, N, 1) > 0) & (off > 0)
    return e, gate, live


# ------------------------------------------------------------------------ critic
class _Hop(nn.Module):
    """One message-passing hop. Hops do not share weights."""

    def __init__(self, d=64, edge_dim=EDGE_DIM):
        super().__init__()
        # Linear([h_i, h_j, e]) factored into three matrices; the bias rides on w_self.
        self.w_self = nn.Linear(d, d)
        self.w_src = nn.Linear(d, d, bias=False)
        self.w_edge = nn.Linear(edge_dim, d, bias=False)
        self.msg2 = nn.Linear(d, d)
        # Attention logits w^T tanh(W [h_i, m]), likewise factored.
        self.att_self = nn.Linear(d, d)
        self.att_msg = nn.Linear(d, d, bias=False)
        self.att_out = nn.Linear(d, 1, bias=False)
        self.update = nn.Linear(3 * d, d)
        self.norm = nn.LayerNorm(d)

    def edge_term(self, e):
        """``W3 e``: action-independent, so the caller computes it once per batch."""
        return self.w_edge(e)

    # The three primitives, factored out so that `forward` and `GraphCritic.q_maddpg`
    # provably share weights and semantics rather than agreeing by inspection.
    def message(self, self_term, src_term, edge_term, gate):
        return self.msg2(F.relu(self_term + src_term + edge_term)) * gate

    def logit(self, att_self_term, m):
        return self.att_out(th.tanh(att_self_term + self.att_msg(m)))

    def combine(self, h_r, attn, mx):
        return self.norm(h_r + self.update(th.cat([h_r, attn, mx], dim=-1)))

    def forward(self, h, edge_term, gate, live, recv_idx=None):
        """``h`` is ``(T, B, N, d)``; ``edge_term``/``gate``/``live`` are ``(B, N, N, .)``
        and broadcast across the T tiles.

        ``recv_idx`` (``(T,)`` long) restricts the receivers to one node per tile -- the
        last hop of the MADDPG pass reads only the diagonal node. Returns ``(T, B, R, d)``
        with ``R = N`` normally and ``R = 1`` under ``recv_idx``.
        """
        T = h.shape[0]
        if recv_idx is None:
            h_i = h.unsqueeze(-2)                                 # (T,B,N,1,d)
            et = edge_term.unsqueeze(0)                           # (1,B,N,N,d)
            gt = gate.unsqueeze(0)
            lv = live.unsqueeze(0)
        else:
            ti = th.arange(T, device=h.device)
            h_i = h[ti, :, recv_idx].unsqueeze(-2).unsqueeze(-2)  # (T,B,1,1,d)
            # index_select on the receiver axis, then move the tile axis to the front.
            et = edge_term.index_select(1, recv_idx).transpose(0, 1).unsqueeze(2)
            gt = gate.index_select(1, recv_idx).transpose(0, 1).unsqueeze(2)
            lv = live.index_select(1, recv_idx).transpose(0, 1).unsqueeze(2)

        h_j = h.unsqueeze(-3)                                     # (T,B,1,N,d)
        m = self.message(self.w_self(h_i), self.w_src(h_j), et, gt)

        logits = self.logit(self.att_self(h_i), m)
        neg = th.finfo(logits.dtype).min
        logits = th.where(lv, logits, th.full_like(logits, neg))
        w = th.softmax(logits, dim=-2)
        # A receiver with no live neighbour gets a uniform softmax over an all-masked
        # row; zero it rather than aggregate meaningless weights.
        any_live = lv.any(dim=-2).to(m.dtype)                     # (T,B,R,1)
        attn = (w * m).sum(dim=-2) * any_live
        mx = th.where(lv, m, th.full_like(m, neg)).max(dim=-2).values * any_live

        return self.combine(h_i.squeeze(-2), attn, mx)


class GraphCritic(nn.Module):
    """One Q-network over the joint graph. All N Q-values from a single pass."""

    def __init__(self, local_dim, act_dim, d=64, hidden=128, hops=2):
        super().__init__()
        self.local_dim = int(local_dim)
        self.act_dim = int(act_dim)
        self.node_in = self.local_dim + self.act_dim + GLOBAL_PER_AGENT
        self.encoder = nn.Sequential(
            nn.Linear(self.node_in, hidden), nn.ReLU(),
            nn.Linear(hidden, d), nn.LayerNorm(d))
        self.hop_layers = nn.ModuleList([_Hop(d) for _ in range(hops)])
        self.readout = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(),
                                     nn.Linear(hidden, 1))

    def forward(self, local, G, actions, e, gate, live, recv_idx=None):
        """``local``/``G``/``actions`` are ``(T, B, N, .)``; ``e``/``gate``/``live`` the
        shared ``(B, N, N, .)`` geometry. Returns ``(T, B)`` under ``recv_idx``, else
        ``(T, B, N)``.
        """
        h = self.encoder(th.cat([local, actions, G], dim=-1))
        n_hops = len(self.hop_layers)
        for k, hop in enumerate(self.hop_layers):
            last = k == n_hops - 1
            h = hop(h, hop.edge_term(e), gate, live,
                    recv_idx=recv_idx if last else None)
        q = self.readout(h).squeeze(-1)
        return q.squeeze(-1) if recv_idx is not None else q

    # ------------------------------------------------------- MADDPG actor pass
    def q_maddpg_reference(self, local, G, a_buf, a_pi, e, gate, live):
        """``Q_i(s, (a_i^pi, a_{-i}^buf))_i`` for every i, by literal tiling. ``(N, B)``.

        The definition of the quantity, written the obvious way. Kept permanently, not as
        scaffolding: it is the only thing ``q_maddpg`` can be checked against, and
        ``scripts/test_graph_critic.py`` re-checks the two at eval time as well as before
        launch.
        """
        B, N, _ = G.shape
        ti = th.arange(N, device=G.device)
        tiled = a_buf.unsqueeze(0).repeat(N, 1, 1, 1)
        tiled[ti, :, ti, :] = a_pi.transpose(0, 1)
        return self.forward(local.unsqueeze(0).expand(N, -1, -1, -1),
                            G.unsqueeze(0).expand(N, -1, -1, -1),
                            tiled, e, gate, live, recv_idx=ti)

    def q_maddpg(self, local, G, a_buf, a_pi, e, gate, live):
        """The same quantity, without materialising the ``(N, B, N, N, d)`` first hop.

        **Why this exists.** The literal form is what failed the §1.4 throughput gate: its
        first hop builds an ``(N, B, N, N, 64)`` message tensor -- 164 M elements at
        ``B=256, N=10`` -- once per critic per gradient step, and the run projected to
        33.7 h against a 24 h budget.

        **Why it is exact.** Tile i differs from the all-buffer graph in exactly one node
        encoding, ``h_i``. So at the first hop only two families of messages move: those
        *out of* i (``newB``, one per receiver) and those *into* i (``newC``, the whole
        receiver-i row). The other ``(N-1)(N-2)`` are the all-buffer messages verbatim.
        Three ``(B, N, N, d)`` tensors replace ten, and the aggregation is reassembled
        algebraically rather than recomputed:

        * **attention** -- a softmax whose numerator and denominator are sums, so
          swapping one term is ``S - e_i m_i + e'_i m'_i`` over ``Z - e_i + e'_i``. The
          shift is per receiver (the max over that receiver's live base *and* fresh
          logits), which is what lets one ``S``/``Z`` serve every tile. A conservative
          shift cannot overflow; it could in principle underflow a tile whose own maximum
          sits >87 nats below the receiver's, which is a spread only a diverged critic
          reaches and which §3's tripwire already halts on.
        * **max-pool** -- not invertible under removal, so the leave-one-out maximum comes
          from a top-2 over the live base messages: ``max_2`` when the argmax *is* the
          excluded index, ``max_1`` otherwise. That branch is the single most
          bug-prone line here and is tested on a constructed argmax collision, not on
          random inputs, where it would fire on ~1 element in N.

        The second hop reads only node i of tile i, so it needs no factoring -- ``forward``
        already restricts it with ``recv_idx``.
        """
        assert len(self.hop_layers) == 2, "q_maddpg is written for the pinned 2 hops"
        B, N, _ = G.shape
        hop1, hop2 = self.hop_layers
        dev = G.device
        h0 = self.encoder(th.cat([local, a_buf, G], dim=-1))         # (B,N,d) buffer
        z = self.encoder(th.cat([local, a_pi, G], dim=-1))           # (B,N,d) fresh
        E1 = hop1.edge_term(e)                                       # (B,R,S,d)
        neg = th.finfo(h0.dtype).min

        S_self = hop1.w_self(h0).unsqueeze(2)                        # (B,R,1,d)
        S_src = hop1.w_src(h0).unsqueeze(1)                          # (B,1,S,d)
        Z_self = hop1.w_self(z).unsqueeze(2)                         # (B,I,1,d)
        Z_src = hop1.w_src(z).unsqueeze(1)                           # (B,1,I,d)

        base_m = hop1.message(S_self, S_src, E1, gate)               # (B,R,S,d)
        newB = hop1.message(S_self, Z_src, E1, gate)                 # (B,R,I,d) i is src
        newC = hop1.message(Z_self, S_src, E1, gate)                 # (B,I,S,d) i is recv

        A_self = hop1.att_self(h0).unsqueeze(2)
        A_selfZ = hop1.att_self(z).unsqueeze(2)
        L = hop1.logit(A_self, base_m)                               # (B,R,S,1)
        LB = hop1.logit(A_self, newB)                                # (B,R,I,1)
        LC = hop1.logit(A_selfZ, newC)                               # (B,I,S,1)

        any_live = live.any(dim=2, keepdim=True).to(h0.dtype)        # (B,R,1,1)
        zero = th.zeros((), dtype=h0.dtype, device=dev)

        # ---- off-diagonal receivers (r != i): one substituted term in the aggregate
        Lm = th.where(live, L, th.full_like(L, neg))
        LBm = th.where(live, LB, th.full_like(LB, neg))
        # `.detach()`: the shift is a numerical stabiliser and cancels exactly between
        # numerator and denominator, so it carries no mathematical gradient -- but it is a
        # max over the *tile* axis, so leaving it attached threads a spurious
        # dQ_i/da^pi_j (j != i) path that survives at rounding scale (~1e-21) and would
        # make `check_gradient_isolation` fail on a correct implementation.
        shift = th.maximum(Lm.amax(dim=2, keepdim=True),
                           LBm.amax(dim=2, keepdim=True)).detach()   # (B,R,1,1)
        shift = th.where(any_live > 0, shift, zero.expand_as(shift))
        ex = th.where(live, th.exp(L - shift), zero.expand_as(L))    # (B,R,S,1)
        exB = th.where(live, th.exp(LB - shift), zero.expand_as(LB))
        Zb = ex.sum(dim=2, keepdim=True)                             # (B,R,1,1)
        Sb = (ex * base_m).sum(dim=2, keepdim=True)                  # (B,R,1,d)
        # The S axis doubles as the tile axis I here: element i is the term to swap out.
        Zi = Zb - ex + exB                                           # (B,R,I,1)
        Si = Sb - ex * base_m + exB * newB                           # (B,R,I,d)
        attn_off = Si / Zi.clamp_min(EPS) * any_live

        bm = th.where(live, base_m, th.full_like(base_m, neg))
        top = bm.topk(2, dim=2)
        i0 = top.indices[:, :, 0, :].unsqueeze(2)                    # (B,R,1,d)
        ar = th.arange(N, device=dev).view(1, 1, N, 1)
        loo = th.where(i0 == ar, top.values[:, :, 1, :].unsqueeze(2),
                       top.values[:, :, 0, :].unsqueeze(2))          # (B,R,I,d)
        cand = th.where(live, newB, th.full_like(newB, neg))
        mx_off = th.maximum(loo, cand) * any_live
        h_off = hop1.combine(h0.unsqueeze(2).expand(-1, -1, N, -1), attn_off, mx_off)

        # ---- the diagonal receiver (r == i): the whole row is fresh, so no algebra
        LCm = th.where(live, LC, th.full_like(LC, neg))
        shiftC = LCm.amax(dim=2, keepdim=True).detach()
        shiftC = th.where(any_live > 0, shiftC, zero.expand_as(shiftC))
        exC = th.where(live, th.exp(LC - shiftC), zero.expand_as(LC))
        attn_d = (exC * newC).sum(dim=2, keepdim=True) \
            / exC.sum(dim=2, keepdim=True).clamp_min(EPS) * any_live
        mx_d = th.where(live, newC, th.full_like(newC, neg)).amax(dim=2, keepdim=True) \
            * any_live
        h_d = hop1.combine(z.unsqueeze(2), attn_d, mx_d).squeeze(2)  # (B,I,d)

        eye = th.eye(N, device=dev, dtype=h0.dtype).view(N, 1, N, 1)
        H1 = h_off.permute(2, 0, 1, 3) * (1.0 - eye) \
            + h_d.transpose(0, 1).unsqueeze(2) * eye                 # (I,B,R,d)

        ti = th.arange(N, device=dev)
        h2 = hop2(H1, hop2.edge_term(e), gate, live, recv_idx=ti)    # (I,B,1,d)
        return self.readout(h2).squeeze(-1).squeeze(-1)              # (I,B)


class GraphCriticPair(nn.Module):
    """The twin critics, independent weights, behind SB3's ``critic`` attribute."""

    def __init__(self, local_dim, act_dim, n_critics=2, **kw):
        super().__init__()
        self.n_critics = int(n_critics)
        self.q_networks = nn.ModuleList(
            [GraphCritic(local_dim, act_dim, **kw) for _ in range(self.n_critics)])

    def set_training_mode(self, mode):
        """SB3 calls this on the critic and on the frozen target; ``nn.Module.train``
        is the whole of it, since there is no batch norm or dropout here."""
        self.train(mode)

    def forward(self, local, G, actions, e, gate, live, recv_idx=None):
        return tuple(q(local, G, actions, e, gate, live, recv_idx)
                     for q in self.q_networks)

    def q_maddpg(self, local, G, a_buf, a_pi, e, gate, live, reference=False):
        f = "q_maddpg_reference" if reference else "q_maddpg"
        return tuple(getattr(q, f)(local, G, a_buf, a_pi, e, gate, live)
                     for q in self.q_networks)


# ------------------------------------------------------------------------ buffer
class JointReplayBuffer(ReplayBuffer):
    """SB3's buffer, sampled by whole rows.

    A row already *is* a joint step -- under the SuperSuit stack ``n_envs == n_agents``
    and all N columns are written by the same ``env.step`` -- so storage is untouched.
    Only ``_get_samples`` differs: keep every column instead of drawing one at random,
    giving ``(B, N, .)`` tensors.
    """

    def _get_samples(self, batch_inds, env=None):
        assert not self.optimize_memory_usage, \
            "JointReplayBuffer needs the separate next_observations array"
        # float32, because the env's Dict is float64 and `spaces.flatten_space` carries
        # that into the buffer's storage dtype. SB3's own path casts at the same point --
        # `preprocess_obs` calls `.float()` inside every features extractor -- so the
        # flat-critic arm saw float32 too and this is not a numerical change from E2. It
        # is not optional here: the graph critic reads the tensors directly rather than
        # through `preprocess_obs`, and MPS has no float64 at all.
        data = (self._cast(self._normalize_obs(self.observations[batch_inds], env)),
                self.actions[batch_inds],
                self._cast(self._normalize_obs(self.next_observations[batch_inds], env)),
                self.dones[batch_inds] * (1 - self.timeouts[batch_inds]),
                self._normalize_reward(self.rewards[batch_inds], env))
        return ReplayBufferSamples(*tuple(map(self.to_torch, data)))

    @staticmethod
    def _cast(x):
        return x.astype(np.float32, copy=False)


# ------------------------------------------------------------------------ policy
class SliceExtractor(BaseFeaturesExtractor):
    """Hand the actor the local slice of the flat observation and nothing else.

    ``global_start``/``global_stop`` come from the flattened space (never from assumed
    key order) and are asserted against the observation space's own width.
    """

    def __init__(self, observation_space, global_start, global_stop):
        self.global_start = int(global_start)
        self.global_stop = int(global_stop)
        total = int(observation_space.shape[0])
        assert 0 <= self.global_start < self.global_stop <= total, \
            f"global slice [{global_start}, {global_stop}) outside a width-{total} obs"
        self.local_dim = total - (self.global_stop - self.global_start)
        super().__init__(observation_space, features_dim=self.local_dim)

    def forward(self, obs):
        if self.global_start == 0:
            return obs[..., self.global_stop:]
        return th.cat([obs[..., :self.global_start], obs[..., self.global_stop:]],
                      dim=-1)


class GraphCriticSACPolicy(SACPolicy):
    """E2's actor on the local slice; twin graph critics on the joint state."""

    def __init__(self, *args, global_start=0, global_stop=0, n_agents=10,
                 critic_dim=64, critic_hidden=128, critic_hops=2, **kwargs):
        self.global_start = int(global_start)
        self.global_stop = int(global_stop)
        self.n_agents = int(n_agents)
        self.graph_kwargs = dict(d=int(critic_dim), hidden=int(critic_hidden),
                                 hops=int(critic_hops))
        kwargs["features_extractor_class"] = SliceExtractor
        kwargs["features_extractor_kwargs"] = dict(global_start=self.global_start,
                                                   global_stop=self.global_stop)
        # SB3's off-policy default. Actor and critic share no parameters here -- they do
        # not even share an input space (2026-09-01 ruling).
        kwargs["share_features_extractor"] = False
        super().__init__(*args, **kwargs)

    @property
    def local_dim(self):
        return int(self.observation_space.shape[0]) - (self.global_stop - self.global_start)

    def make_critic(self, features_extractor=None):
        return GraphCriticPair(self.local_dim, int(np.prod(self.action_space.shape)),
                               n_critics=self.critic_kwargs["n_critics"],
                               **self.graph_kwargs)

    def _get_constructor_parameters(self):
        data = super()._get_constructor_parameters()
        data.update(global_start=self.global_start, global_stop=self.global_stop,
                    n_agents=self.n_agents, critic_dim=self.graph_kwargs["d"],
                    critic_hidden=self.graph_kwargs["hidden"],
                    critic_hops=self.graph_kwargs["hops"])
        return data


# --------------------------------------------------------------------- algorithm
class GraphCriticSAC(SAC):
    """SAC with a joint-graph centralised critic. ``train()`` is the only override."""

    def __init__(self, policy, env, n_agents=10, global_start=0, global_stop=0,
                 sens_log_every=1000, **kwargs):
        self.n_agents = int(n_agents)
        self.global_start = int(global_start)
        self.global_stop = int(global_stop)
        self.sens_log_every = int(sens_log_every)
        self._last_sens = float("nan")
        # §4.3: the update's share of wall clock. The graph critic is the first thing on
        # this project to make that share material (CLAUDE.md's MLP finding was 0.9 %), so
        # it is recorded from launch rather than reconstructed afterwards.
        self._update_seconds = 0.0
        pk = dict(kwargs.pop("policy_kwargs", None) or {})
        pk.update(global_start=self.global_start, global_stop=self.global_stop,
                  n_agents=self.n_agents)
        kwargs.setdefault("replay_buffer_class", JointReplayBuffer)
        super().__init__(policy, env, policy_kwargs=pk, **kwargs)

    @property
    def global_dim(self):
        return self.global_stop - self.global_start

    # ------------------------------------------------------------------ helpers
    def _geometry(self, obs):
        local, G, alive = joint_state(obs, self.global_dim)
        e, gate, live = edge_features(G, alive)
        return local, G, alive, e, gate, live

    def _actor_on(self, obs):
        """Actor over a ``(B, N, D)`` batch of *full* observations, folded back to
        ``(B, N, A)``. The full obs, not the local slice: the actor owns a
        ``SliceExtractor`` and would otherwise slice a second time."""
        B, N, D = obs.shape
        a, logp = self.actor.action_log_prob(obs.reshape(B * N, D))
        return a.reshape(B, N, -1), logp.reshape(B, N)

    # --------------------------------------------------------------------- train
    def train(self, gradient_steps, batch_size=64):
        t_start = time.perf_counter()
        self.policy.set_training_mode(True)
        optimizers = [self.actor.optimizer, self.critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers += [self.ent_coef_optimizer]
        self._update_learning_rate(optimizers)

        ent_coef_losses, ent_coefs = [], []
        actor_losses, critic_losses, td_means, td_p90s = [], [], [], []
        N = self.n_agents

        for gradient_step in range(gradient_steps):
            data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            obs, next_obs = data.observations, data.next_observations
            acts, rew, done = data.actions, data.rewards, data.dones

            # Mask 1: which agent-steps enter a loss. From `s`, never `s'` -- a goal
            # capture is alive in `s` and zero-padded in `s'`, so taking it from `s'`
            # would drop exactly the transitions that carry the reach reward.
            local, G, alive, e, gate, live = self._geometry(obs)
            n_live = alive.sum().clamp_min(1.0)
            # Mask 2: the target pass's graph gating, from `s'`.
            nlocal, nG, nalive, ne, ngate, nlive = self._geometry(next_obs)

            a_pi, logp = self._actor_on(obs)
            logp_live = (logp * alive).sum() / n_live

            ent_coef_loss = None
            if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                ent_coef = th.exp(self.log_ent_coef.detach())
                # One shared alpha; the entropy target is per agent (-dim(A) = -2) and
                # the loss is averaged over live agent-steps, the per-agent analogue of
                # SB3's inherited rule.
                ent_coef_loss = -(self.log_ent_coef
                                  * (logp_live + self.target_entropy).detach()).mean()
                ent_coef_losses.append(float(ent_coef_loss.item()))
            else:
                ent_coef = self.ent_coef_tensor
            ent_coefs.append(float(ent_coef.item()))
            if ent_coef_loss is not None and self.ent_coef_optimizer is not None:
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()

            with th.no_grad():
                na, nlogp = self._actor_on(next_obs)
                nq = th.stack(self.critic_target(nlocal.unsqueeze(0), nG.unsqueeze(0),
                                                 na.unsqueeze(0), ne, ngate, nlive),
                              dim=0).min(dim=0).values.squeeze(0)      # (B, N)
                target_q = rew + (1.0 - done) * self.gamma * (nq - ent_coef * nlogp)

            cur_q = self.critic(local.unsqueeze(0), G.unsqueeze(0), acts.unsqueeze(0),
                                e, gate, live)
            critic_loss = 0.0
            for q in cur_q:
                critic_loss = critic_loss + 0.5 * (
                    ((q.squeeze(0) - target_q) ** 2) * alive).sum() / n_live
            critic_losses.append(float(critic_loss.item()))
            with th.no_grad():
                ad = (cur_q[0].squeeze(0) - target_q).abs()[alive > 0]
                if ad.numel():
                    td_means.append(float(ad.mean().item()))
                    td_p90s.append(float(th.quantile(ad, 0.9).item()))

            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()

            # ---- actor, MADDPG form: fresh a_i at the diagonal, buffer a_{-i} detached.
            # `acts.detach()` is what makes it the MADDPG form rather than the team-sum
            # "joint gradient" variant §1.2 pins against: no gradient reaches a_{-i}.
            q_diag = th.stack(self.critic.q_maddpg(local, G, acts.detach(), a_pi,
                                                   e, gate, live),
                              dim=0).min(dim=0).values               # (N, B)
            actor_loss = ((ent_coef * logp - q_diag.transpose(0, 1)) * alive).sum() / n_live
            actor_losses.append(float(actor_loss.item()))

            self.actor.optimizer.zero_grad()
            # The actor step reads only actor gradients, and the critic's are zeroed
            # again before its next step, so computing them is pure waste -- a third of
            # the backward through the widest tensors in the run. Freezing is exactly
            # numerically neutral, not an approximation.
            for prm in self.critic.parameters():
                prm.requires_grad_(False)
            actor_loss.backward()
            for prm in self.critic.parameters():
                prm.requires_grad_(True)
            self.actor.optimizer.step()

            if gradient_step % self.target_update_interval == 0:
                polyak_update(self.critic.parameters(),
                              self.critic_target.parameters(), self.tau)
                polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)

            self._n_updates += 1
            if self.sens_log_every and self._n_updates % self.sens_log_every == 0:
                self._last_sens = self.cross_sensitivity(obs, acts)

        self._update_seconds += time.perf_counter() - t_start
        # SB3 already logs `time/time_elapsed`, so the share is a division in analysis
        # rather than a second clock here that could disagree with it.
        self.logger.record("time/update_seconds_total", self._update_seconds)
        self.logger.record("time/update_seconds_per_1k_updates",
                           1000.0 * self._update_seconds / max(self._n_updates, 1))
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/ent_coef", np.mean(ent_coefs))
        self.logger.record("train/actor_loss", np.mean(actor_losses))
        self.logger.record("train/critic_loss", np.mean(critic_losses))
        if td_means:
            self.logger.record("critic/td_abs_mean", float(np.mean(td_means)))
            self.logger.record("critic/td_abs_p90", float(np.mean(td_p90s)))
        self.logger.record("critic/cross_action_sensitivity", self._last_sens)
        if ent_coef_losses:
            self.logger.record("train/ent_coef_loss", np.mean(ent_coef_losses))

    # ------------------------------------------------------------- diagnostics
    def cross_sensitivity(self, obs, acts):
        """Mean ``||dQ_i/da_j||`` over live ``j != i``, over mean ``||dQ_i/da_i||``.

        §4.1's instrument, and the thing reading 4 turns on: a critic that never learned
        that another agent's action moves its value reads ~0 here whatever the arm's
        scored outcome, which separates "the mechanism never engaged" from "the mechanism
        engaged and credit noise is refuted". One backward pass per agent index, so it is
        logged every ``sens_log_every`` updates rather than every update.
        """
        local, G, alive, e, gate, live = self._geometry(obs)
        a = acts.detach().clone().requires_grad_(True)
        q = self.critic.q_networks[0](local.unsqueeze(0), G.unsqueeze(0), a.unsqueeze(0),
                                      e, gate, live).squeeze(0)         # (B, N)
        N = self.n_agents
        own, cross = [], []
        for i in range(N):
            gi = th.autograd.grad((q[:, i] * alive[:, i]).sum(), a,
                                  retain_graph=(i < N - 1))[0]          # (B, N, A)
            nrm = th.linalg.norm(gi, dim=-1)                            # (B, N)
            m_i = alive[:, i] > 0
            if not bool(m_i.any()):
                continue
            own.append(nrm[m_i, i])
            others = [j for j in range(N) if j != i]
            oj = nrm[m_i][:, others]                                    # (b, N-1)
            am = alive[m_i][:, others] > 0
            if bool(am.any()):
                cross.append(oj[am])
        if not own or not cross:
            return float("nan")
        d = th.cat(own).mean().clamp_min(EPS)
        return float((th.cat(cross).mean() / d).item())
