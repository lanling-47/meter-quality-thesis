from typing import Tuple
"""Architecture from outputs/deep_review_20261213/model_deep.py. Groups supplied by v7 contract."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class NumericalEmbeddingGLU(nn.Module):
    """Deep numerical feature tokenizer with SwiGLU projection per process group."""
    def __init__(self, in_dim, out_dim=32, hidden_mult=2, dropout=0.10):
        super().__init__()
        hid = in_dim * hidden_mult
        self.fc1 = nn.Linear(in_dim, hid * 2)
        self.norm = nn.Identity()
        self.fc2 = nn.Linear(hid, out_dim)
        self.drop = nn.Dropout(dropout)
        self.out_norm = nn.LayerNorm(out_dim)

    def forward(self, x):
        h = self.norm(x)
        a, b = self.fc1(h).chunk(2, dim=-1)
        glu = a * F.silu(b)
        return self.out_norm(self.drop(self.fc2(glu)))


class DeepProcessGroupTokenizer(nn.Module):
    def __init__(self, group_dict, token_dim=32, dropout=0.10):
        super().__init__()
        self.group_names = list(group_dict.keys())
        self.num_groups = len(self.group_names)
        self.token_dim = token_dim
        for i, name in enumerate(self.group_names):
            self.register_buffer(f"idx_{i}", torch.tensor(group_dict[name], dtype=torch.long))
        self.projectors = nn.ModuleList([
            NumericalEmbeddingGLU(len(group_dict[name]), token_dim, dropout=dropout)
            for name in self.group_names
        ])
        self.pos_emb = nn.Parameter(torch.randn(1, self.num_groups, token_dim) * 0.02)

    def forward(self, x_mfg):
        tokens = []
        for i, proj in enumerate(self.projectors):
            idx = getattr(self, f"idx_{i}")
            tokens.append(proj(x_mfg.index_select(-1, idx)))
        tokens = torch.stack(tokens, dim=1) + self.pos_emb
        return tokens  # [B, 6, 32]


class DeepSymptomGuidedTransformerNet(nn.Module):
    """Deep-Trans-EDL, dynamically grouped inputs:
       1. Numerical GLU Tokenizer
       2. 2-layer Cross-Process Transformer Encoder (Self-Attention among 6 groups)
       3. Multi-Head Cross-Attention (Symptom query -> 6 process groups)
       4. Deep Obs Encoder + Bilateral Dirichlet Evidence Heads
    """
    def __init__(self, group_dict, token_dim=32, n_heads=4, n_encoder_layers=2, obs_dim=12, obs_emb_dim=32, num_causes=8, num_joint=8, dropout=0.10):
        super().__init__()
        self.tokenizer = DeepProcessGroupTokenizer(group_dict, token_dim=token_dim, dropout=dropout)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=token_dim, nhead=n_heads, dim_feedforward=token_dim * 3,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.process_encoder = nn.TransformerEncoder(enc_layer, num_layers=n_encoder_layers, enable_nested_tensor=False)
        self.pre_query = nn.Parameter(torch.randn(1, 1, token_dim) * 0.05)
        self.risk_head = nn.Linear(token_dim, num_joint)

        # Obs encoder (deep 3-layer residual MLP)
        self.obs_fc1 = nn.Linear(obs_dim, 64)
        self.obs_norm1 = nn.LayerNorm(64)
        self.obs_fc2 = nn.Linear(64, 64)
        self.obs_norm2 = nn.LayerNorm(64)
        self.obs_fc3 = nn.Linear(64, obs_emb_dim)
        self.obs_drop = nn.Dropout(dropout)

        # Cross attention: Symptom (1 query) -> Process Tokens (6 keys/values)
        self.cross_attn = nn.MultiheadAttention(embed_dim=token_dim, kdim=token_dim, vdim=token_dim, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.cross_norm = nn.LayerNorm(token_dim)

        # Evidence heads (Dirichlet parameters via softplus)
        self.obs_head = nn.Sequential(
            nn.Linear(obs_emb_dim, 48), nn.GELU(), nn.Dropout(dropout), nn.Linear(48, num_causes)
        )
        self.mfg_head = nn.Sequential(
            nn.Linear(token_dim, 48), nn.GELU(), nn.Dropout(dropout), nn.Linear(48, num_causes)
        )
        nn.init.constant_(self.mfg_head[-1].bias, -2.0)

    def encode_obs(self, o):
        h = F.gelu(self.obs_norm1(self.obs_fc1(o)))
        h = h + F.gelu(self.obs_norm2(self.obs_fc2(self.obs_drop(h))))
        return F.gelu(self.obs_fc3(h))

    def _to_alpha(self, scores):
        ev = F.softplus(scores).clamp(max=30.0)
        alpha = ev + 1.0
        u = 8.0 / alpha.sum(-1)
        return alpha, u

    def forward(self, x_mfg, x_obs=None):
        B = x_mfg.size(0)
        tokens = self.tokenizer(x_mfg)                  # [B, 6, 32]
        tokens_inter = self.process_encoder(tokens)     # [B, 6, 32]

        # Pre-inspection risk branch
        q_pre = self.pre_query.expand(B, -1, -1)
        attn_pre = F.softmax(torch.bmm(q_pre, tokens_inter.transpose(1, 2)) / math.sqrt(32), dim=-1)
        g_pre = torch.bmm(attn_pre, tokens_inter).squeeze(1)
        risk_logits = self.risk_head(g_pre)

        if x_obs is None:
            return dict(risk_logits=risk_logits, tokens=tokens_inter, g_pre=g_pre)

        obs_emb = self.encode_obs(x_obs)                # [B, 32]
        q_obs = obs_emb.unsqueeze(1)                   # [B, 1, 32]
        cond_out, attn_w = self.cross_attn(q_obs, tokens_inter, tokens_inter)
        g_cond = self.cross_norm(cond_out.squeeze(1))

        alpha_obs, u_obs = self._to_alpha(self.obs_head(obs_emb))
        alpha_mfg, u_mfg = self._to_alpha(self.mfg_head(g_cond))


        alpha_fused, u_fused, kappa, probs_fused = ds_combine_opinions(alpha_obs, alpha_mfg)
        probs_obs = alpha_obs / alpha_obs.sum(-1, keepdim=True)
        probs_mfg = alpha_mfg / alpha_mfg.sum(-1, keepdim=True)

        return dict(
            risk_logits=risk_logits,
            alpha_obs=alpha_obs,
            alpha_mfg=alpha_mfg,
            alpha_fused=alpha_fused,
            u_obs=u_obs,
            u_mfg=u_mfg,
            u_fused=u_fused,
            kappa=kappa,
            probs_fused=probs_fused,
            probs_obs=probs_obs,
            probs_mfg=probs_mfg,
            post_attn=attn_w.squeeze(1),
        )


def ds_combine_opinions(
    alpha_1: torch.Tensor, alpha_2: torch.Tensor, eps: float = 1e-6
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Dempster-Shafer 双视角狄利克雷观点合成 (O(C) 精确实现)
    输入:
        alpha_1, alpha_2: [B, C] (>= 1.0)
    返回:
        alpha_fused: [B, C] 融合后狄利克雷参数
        u_fused:     [B]    融合后认知不确定度 (Vacuity)
        kappa:       [B]    两视角证据冲突度
        probs_fused: [B, C] 融合后期望概率 alpha_fused / S_fused
    """
    num_classes = alpha_1.size(-1)
    S1 = alpha_1.sum(dim=-1, keepdim=True)                      # [B, 1]
    S2 = alpha_2.sum(dim=-1, keepdim=True)                      # [B, 1]
    b1 = (alpha_1 - 1.0) / S1                                   # [B, C]
    b2 = (alpha_2 - 1.0) / S2                                   # [B, C]
    u1 = num_classes / S1                                       # [B, 1]
    u2 = num_classes / S2                                       # [B, 1]

    # 冲突度 kappa = sum_{i != j} b1_i * b2_j = (1-u1)(1-u2) - sum_c b1_c * b2_c
    agreement = (b1 * b2).sum(dim=-1, keepdim=True)
    kappa = ((1.0 - u1) * (1.0 - u2) - agreement).clamp(min=0.0, max=1.0 - eps)
    norm = (1.0 - kappa).clamp_min(eps)

    b_fused = (b1 * b2 + b1 * u2 + b2 * u1) / norm              # [B, C]
    u_fused = ((u1 * u2) / norm).clamp(min=eps, max=1.0)        # [B, 1]

    S_fused = num_classes / u_fused
    e_fused = b_fused * S_fused
    alpha_fused = e_fused + 1.0
    probs_fused = alpha_fused / alpha_fused.sum(dim=-1, keepdim=True)
    return alpha_fused, u_fused.squeeze(-1), kappa.squeeze(-1), probs_fused
