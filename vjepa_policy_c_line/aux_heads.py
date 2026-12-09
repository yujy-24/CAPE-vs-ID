"""C-line auxiliary heads: ID (arXiv:2606.07687) and CAPE (arXiv:2606.07304)
on the V-JEPA Policy predictor trunk. Design pre-registered in
id_vs_cape/docs/C线_VJEPA接入设计.md (2026-12-09).

Lattice geometry (VERIFIED against serving masks at runtime, 2026-12-09):
  10 frames at offsets {-4,0,4,...,32}, tubelet=2 -> depth slices
  T0=(-4,0) ctx; T1=(4,8); T2=(12,16); T3=(20,24); T4=(28,32) predicted.
  224px canonical grid, 2 views x 14x14 patches = 392 tokens/slice;
  n_ctx=392, n_tgt=1568 (m_enc/m_pred from the checkpoint's own serving).
  Action window a_0..a_31 aligned so frame f shows state after a_0..a_{f-1}.

ID pairs (42号 inverse dynamics on world-model latents):
  (z_T1,z_T2)->a_8..a_11, (z_T2,z_T3)->a_16..a_19, (z_T3,z_T4)->a_24..a_27
  (4-step blocks, 28-d, L2; action-shuffled control available).

CAPE branches (goal-convergent, paper Eq.3 + Appendix A zero-horizon third
branch): branch k in {1,2,3} = (context tokens through slice k, remaining
actions a_{8k}..a_31) -> predicted T4 latent -> g_phi -> u_k; positives =
u_k1, u_k2 and g_phi(true T4 latent); negatives = other-batch u/u_T keys,
own temporal-neighbor key (true T3), swapped-action prediction. tau=0.07
(v2.3-verified value).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

TAU = 0.07
SLICE_TOKENS = 392          # 2 views x 196 patches per depth slice
Z_T_TARGET_SLICE = 4        # T4 = final slice
TEMPORAL_NEIGHBOR_SLICE = 3  # T3


def slice_mean(prediction, d):
    """[B, 2048, 1024] tgt tokens -> [B, 1024] mean of depth slice d (1..4)."""
    lo, hi = (d - 1) * SLICE_TOKENS, d * SLICE_TOKENS
    return prediction[:, lo:hi].mean(dim=1)


def full_slice_mean(target_latents, d):
    """[B, 5*392, 1024] full lattice -> depth slice d (T0..T4)."""
    lo, hi = d * SLICE_TOKENS, (d + 1) * SLICE_TOKENS
    return target_latents[:, lo:hi].mean(dim=1)


class IDHead(nn.Module):
    """g_phi(z_t, z_{t+1}) -> 4-step action block (28-d), 42号 L2 recipe."""

    def __init__(self, dim=1024, act_dim=28, hidden=1536):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, act_dim),
        )

    def forward(self, z_t, z_t1):
        return self.net(torch.cat([z_t, z_t1], dim=-1))


def id_loss(id_head, prediction, action, action_pad=None):
    """L2 inverse-dynamics loss over the three consecutive-slice pairs.

    prediction [B,2048,1024]; action [B,32,7] normalized; action_pad [B,32].
    Blocks: (T1,T2)->a[8:12], (T2,T3)->a[16:20], (T3,T4)->a[24:28].
    """
    losses = []
    for (d, s) in ((1, 8), (2, 16), (3, 24)):
        pred_a = id_head(slice_mean(prediction, d), slice_mean(prediction, d + 1))
        target = action[:, s:s + 4].reshape(action.shape[0], -1)
        if action_pad is not None:
            valid = (~action_pad[:, s:s + 4]).float()
            valid = valid.repeat_interleave(action.shape[-1], dim=-1)
        else:
            valid = torch.ones_like(target)
        per = (pred_a - target) ** 2
        losses.append((per * valid).sum() / valid.sum().clamp_min(1.0))
    return torch.stack(losses).mean()


class ActionQueryDecoder(nn.Module):
    """CAPE parallel decoder: action queries cross-attend to branch context."""

    def __init__(self, dim=1024, layers=1, heads=8, ff=1024, d_act=7, max_len=32):
        super().__init__()
        self.act_embed = nn.Linear(d_act, dim)
        self.pos = nn.Parameter(torch.randn(max_len, dim) * 0.02)
        self.blocks = nn.ModuleList()
        for _ in range(layers):
            self.blocks.append(nn.ModuleList([
                nn.LayerNorm(dim), nn.MultiheadAttention(dim, heads, batch_first=True),
                nn.LayerNorm(dim), nn.Linear(dim, ff), nn.GELU(), nn.Linear(ff, dim),
            ]))
        self.norm_out = nn.LayerNorm(dim)

    def forward(self, ctx, actions):
        """ctx [B,Nc,1024] (may need grad); actions [B,L,7] normalized -> [B,dim]."""
        q = self.act_embed(actions) + self.pos[: actions.shape[1]].unsqueeze(0)
        for ln1, attn, ln2, fc1, act, fc2 in self.blocks:
            q = q + attn(ln1(q), ctx, ctx, need_weights=False)[0]
            q = q + fc2(act(fc1(ln2(q))))
        q = self.norm_out(q)
        return q[:, -1]  # final action step's query = terminal prediction


class ProjHead(nn.Module):
    """g_phi: MLP projection + L2 normalize (CAPE paper)."""

    def __init__(self, dim=1024, d_proj=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, d_proj))

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


class CAPEHead(nn.Module):
    def __init__(self, dim=1024, dec_layers=1, d_proj=256):
        super().__init__()
        self.decoder = ActionQueryDecoder(dim=dim, layers=dec_layers)
        self.proj = ProjHead(dim, d_proj)

    def branch(self, context_latents, prediction, k, actions):
        """Branch k: ctx tokens T0 + predicted slices 1..k, actions a_{8k}..a_31."""
        n_ctx = context_latents.shape[1]
        pred_part = prediction[:, : k * SLICE_TOKENS]
        ctx = torch.cat([context_latents, pred_part], dim=1)
        rem = actions[:, 8 * k:]
        return self.proj(self.decoder(ctx, rem))


def _info_nce(anchor, pos, negs, tau=TAU):
    """Single-direction InfoNCE (CAPE Eq.3); pos is one tensor."""
    pos_sim = torch.exp(F.cosine_similarity(anchor, pos, dim=-1) / tau)
    neg_sim = torch.stack(
        [torch.exp(F.cosine_similarity(anchor, n, dim=-1) / tau) for n in negs], dim=-1
    ).sum(dim=-1)
    return -torch.log(pos_sim / (pos_sim + neg_sim + 1e-8) + 1e-8).mean()


def cape_loss(cape_head, context_latents, prediction, target_latents, action,
              k1, k2, swap_action=None):
    """Goal-convergent loss with zero-horizon third branch (pairwise InfoNCE
    over the triple {u1, u2, u_t}; negatives = other-batch rows of the two
    non-anchor members + own temporal neighbor + swapped-action branch).

    target_latents [B,1960,1024] (T0..T4; layer-normed, no-grad);
    k1 != k2 in {1,2,3}; swap_action [B,32,7] from another row (or None).
    """
    u1 = cape_head.branch(context_latents, prediction, k1, action)
    u2 = cape_head.branch(context_latents, prediction, k2, action)
    u_t = cape_head.proj(full_slice_mean(target_latents, Z_T_TARGET_SLICE))
    u_tn = cape_head.proj(full_slice_mean(target_latents, TEMPORAL_NEIGHBOR_SLICE))

    def rolled(x):
        return x[torch.roll(torch.arange(len(x), device=x.device), 1)]

    triple = (u1, u2, u_t)
    loss = 0.0
    for i in range(3):
        for j in range(i + 1, 3):
            negs = [rolled(triple[k]) for k in range(3) if k not in (i, j)]
            negs.append(u_tn)
            if swap_action is not None:
                negs.append(cape_head.branch(context_latents, prediction, k1, swap_action))
            loss = loss + _info_nce(triple[i], triple[j], negs)
            loss = loss + _info_nce(triple[j], triple[i], negs)
    return loss / 6.0
