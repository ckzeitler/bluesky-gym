"""
Entity-attention feature extractor for the competition observation
(``NET_ATTN_SPEC.md`` §2).

The deployed policy flattens and concatenates every observation key, so the ten
intruder slots enter the network as ten anonymous coordinate blocks whose meaning
depends on the nearest-first sort order. This module replaces that with an
ego-query attention pass over per-type token sets: the intruder block, the obstacle
block and the sector-perimeter block each become a token set, each is summarised by
attention against a single query built from the ego trunk, and the intruder and
obstacle sets additionally contribute a gated max-pool channel. The result is
permutation-invariant over intruder and obstacle slots by construction, so the sort
discontinuity is removed rather than smoothed.

Self-contained: torch and SB3 imports only, no env import. Every dimension and
constant is pinned by the specification; nothing here is tuned.

``D_MODEL`` is 48 rather than 64 for a reason that is not about this file: the
extractor must be **unshared** between actor and critic (SB3 assigns a shared
extractor to the actor optimizer alone and detaches it from the critic loss, which
starved the first attempt -- spec §3, ``NET_ATTN_RESULTS.md`` §6), and unsharing means
two independent copies. 48 keeps the pair inside the parameter budget.

Three points worth knowing before reading the code:

* **Per-type attention, not one token soup.** A single softmax over mixed types makes
  threat classes compete for attention mass; separate passes plus separate max-pools
  keep the nearest-wall and nearest-aircraft channels independent.
* **Soft distance gating, not a k-nearest or radius cutoff.** Each token's attention
  logit carries an additive ``-(d/D0)^2`` term, so entities fade in continuously with
  range instead of popping the value function as they cross a threshold.
* **Never mean-pool.** Mean dilutes a single critical threat as traffic count grows,
  which is backwards for a metric that counts intrusions.

The token key mask is derived from all-zero token rows. In the single-agent
environment all ten intruders and all five obstacles are always present, so it is a
measured no-op today (``diag_slotswap.py`` logged zero unoccupied slots over 12,218
decisions); it exists so the multi-agent port, where agents are deleted on goal
capture, needs no change here.
"""
import math

import torch as th
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

D_MODEL = 48        # token/embedding width (v2, 2026-08-24; v1 was 64 -- see spec §3)
N_HEADS = 4         # d_head = 12
D0_NM = 50.0        # soft-gate horizon: 150 m/s closure x 300 s lookahead
FEATURES_DIM = 256

D_HEAD = D_MODEL // N_HEADS

# Ego trunk input, concatenated in exactly this order (46 dims).
EGO_KEYS = ("cos_drift", "sin_drift", "waypoint_distance", "airspeed", "inside_sector",
            "arc_lo", "arc_hi", "arc_latched", "mask_prev_flag", "mask_prev_delta",
            "prev_action_exec", "inside_hull", "outside_sector",
            "clearance_fan", "traffic_fan")
EGO_DIM = 46

# Token sets. The first tuple entry of each *_KEYS below whose name ends in
# "distance" is the range channel the soft gate is recovered from.
INTRUDER_KEYS = ("x_r", "y_r", "vx_r", "vy_r", "cos_track", "sin_track",
                 "intruder_distance")
OBSTACLE_KEYS = ("obstacle_distance", "obstacle_cos_bearing", "obstacle_sin_bearing",
                 "obstacle_radius")
SECTOR_KEYS = ("sector_point_distance", "sector_point_cos_bearing",
               "sector_point_sin_bearing")

# Inverse of the observation's normalisation, so the gate is in nautical miles.
INTRUDER_DIST_NM = 250.0            # intruder_distance = range_nm / 250
STATIC_DIST_NM = 170.0 / 1.852      # obstacle/sector distance = range_km / 170


class TypeAttention(nn.Module):
    """One token type: encoder, learned type embedding, single-query attention,
    and (optionally) a gated max-pool channel.

    The query is one vector per sample, so scaled-dot-product attention is written
    out explicitly rather than routed through ``nn.MultiheadAttention``: it avoids
    the attn_mask shape traps and makes the permutation and mask tests read directly
    off the arithmetic.
    """

    def __init__(self, in_dim, max_pool):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(in_dim, D_MODEL), nn.ReLU(),
                                     nn.LayerNorm(D_MODEL))
        # The type embedding. A learned additive bias in the shared d-dim space is
        # all that is needed to tell the query which kind of entity a token is,
        # because the encoders themselves are already per-type.
        self.type_embedding = nn.Parameter(th.zeros(D_MODEL))
        self.w_q = nn.Linear(D_MODEL, D_MODEL)
        self.w_k = nn.Linear(D_MODEL, D_MODEL)
        self.w_v = nn.Linear(D_MODEL, D_MODEL)
        self.out_proj = nn.Linear(D_MODEL, D_MODEL)
        self.max_pool = bool(max_pool)

    def embed(self, tokens):
        return self.encoder(tokens) + self.type_embedding

    def forward(self, tokens, d_nm, h_ego):
        """tokens (B, n, in_dim); d_nm (B, n) in nautical miles; h_ego (B, D_MODEL).

        Returns ``(attn, pooled)``; ``pooled`` is None when this type has no
        max-pool channel.
        """
        b, n, _ = tokens.shape
        # §2.5: a token row that is exactly zero is a padded slot.
        pad = tokens.abs().sum(-1) == 0                       # (B, n) True = masked
        all_pad = pad.all(dim=-1)                             # (B,)
        # Never mask every key of a row: softmax over an all -inf row is NaN. Rows
        # that are entirely padding are zeroed at the end instead, which is the same
        # answer without the NaN. Cannot occur in the single-agent env (no slot is
        # ever unoccupied) and is unit-tested regardless.
        pad_safe = pad & ~all_pad.unsqueeze(-1)

        emb = self.embed(tokens)                              # (B, n, D_MODEL)
        # Soft gate, shared by the attention logits and the max-pool channel.
        gate_log = -(d_nm / D0_NM) ** 2                       # (B, n)

        q = self.w_q(h_ego).view(b, N_HEADS, 1, D_HEAD)
        k = self.w_k(emb).view(b, n, N_HEADS, D_HEAD).transpose(1, 2)
        v = self.w_v(emb).view(b, n, N_HEADS, D_HEAD).transpose(1, 2)

        logits = (q * k).sum(-1) / math.sqrt(D_HEAD)          # (B, H, n)
        logits = logits + gate_log.unsqueeze(1)               # broadcast over heads
        logits = logits.masked_fill(pad_safe.unsqueeze(1), float("-inf"))
        weights = th.softmax(logits, dim=-1)
        ctx = (weights.unsqueeze(-1) * v).sum(dim=2)          # (B, H, D_HEAD)
        attn = self.out_proj(ctx.reshape(b, D_MODEL))
        attn = attn * (~all_pad).to(attn.dtype).unsqueeze(-1)

        pooled = None
        if self.max_pool:
            # §2.3.4: max over tokens of the gated §2.2 embedding -- pre-projection,
            # so this channel is not filtered through the attention value weights,
            # and gated so a distant token cannot win the max on range alone.
            gated = emb * th.exp(gate_log).unsqueeze(-1)
            gated = gated.masked_fill(pad_safe.unsqueeze(-1), float("-inf"))
            pooled = gated.max(dim=1).values
            pooled = th.where(all_pad.unsqueeze(-1), th.zeros_like(pooled), pooled)
        return attn, pooled

    def attention_weights(self, tokens, d_nm, h_ego):
        """Head-averaged attention weights, for the gate-monotonicity test."""
        b, n, _ = tokens.shape
        pad = tokens.abs().sum(-1) == 0
        pad_safe = pad & ~pad.all(dim=-1, keepdim=True)
        emb = self.embed(tokens)
        q = self.w_q(h_ego).view(b, N_HEADS, 1, D_HEAD)
        k = self.w_k(emb).view(b, n, N_HEADS, D_HEAD).transpose(1, 2)
        logits = (q * k).sum(-1) / math.sqrt(D_HEAD) - (d_nm / D0_NM).unsqueeze(1) ** 2
        logits = logits.masked_fill(pad_safe.unsqueeze(1), float("-inf"))
        return th.softmax(logits, dim=-1).mean(dim=1)         # (B, n)


class EntityAttentionExtractor(BaseFeaturesExtractor):
    """``NET_ATTN_SPEC.md`` §2. Dict observation in, 256-dim feature vector out."""

    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=FEATURES_DIM)
        spaces = observation_space.spaces
        required = (*EGO_KEYS, *INTRUDER_KEYS, *OBSTACLE_KEYS, *SECTOR_KEYS)
        missing = [k for k in required if k not in spaces]
        if missing:
            raise ValueError(
                f"EntityAttentionExtractor requires observation keys {missing}, which "
                f"this space does not have. The specification pins the regrouping to "
                f"the stage-2 arc-mask observation; `traffic_fan` in particular is "
                f"absent from pre-stage-2 tags.")
        ego_dim = sum(int(spaces[k].shape[0]) for k in EGO_KEYS)
        if ego_dim != EGO_DIM:
            raise ValueError(f"ego trunk expects {EGO_DIM} dims, this space gives "
                             f"{ego_dim}")

        self.ego_trunk = nn.Sequential(
            nn.Linear(EGO_DIM, 128), nn.ReLU(),
            nn.Linear(128, D_MODEL), nn.LayerNorm(D_MODEL))
        self.intruder = TypeAttention(len(INTRUDER_KEYS), max_pool=True)
        self.obstacle = TypeAttention(len(OBSTACLE_KEYS), max_pool=True)
        self.sector = TypeAttention(len(SECTOR_KEYS), max_pool=False)
        # h_ego + a_intr + m_intr + a_obst + m_obst + a_sect
        self.readout = nn.Sequential(nn.Linear(6 * D_MODEL, FEATURES_DIM), nn.ReLU())

    @staticmethod
    def _tokens(obs, keys):
        return th.stack([obs[k] for k in keys], dim=-1)

    def forward(self, obs):
        ego = th.cat([obs[k] for k in EGO_KEYS], dim=1)
        h_ego = self.ego_trunk(ego)

        intr = self._tokens(obs, INTRUDER_KEYS)
        obst = self._tokens(obs, OBSTACLE_KEYS)
        sect = self._tokens(obs, SECTOR_KEYS)

        a_i, m_i = self.intruder(intr, obs["intruder_distance"] * INTRUDER_DIST_NM,
                                 h_ego)
        a_o, m_o = self.obstacle(obst, obs["obstacle_distance"] * STATIC_DIST_NM,
                                 h_ego)
        a_s, _ = self.sector(sect, obs["sector_point_distance"] * STATIC_DIST_NM,
                             h_ego)
        return self.readout(th.cat([h_ego, a_i, m_i, a_o, m_o, a_s], dim=1))
