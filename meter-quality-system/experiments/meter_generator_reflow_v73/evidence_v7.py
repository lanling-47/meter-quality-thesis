"""Reused SG-EDL-DualNet and losses from outputs/sg_edl_20261201/model.py; require explicit grouping."""
import math
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. 工艺组 Tokenizer 与 症状引导跨模态注意力
# =============================================================================

# 前 34 列沿用 meter_dual_gpu_20261124/schema.json，末两列为互感器误差近似幅值的最大值与均值。
class ProcessGroupTokenizer(nn.Module):
    """将制造快照按工序/粒度切分为 K 个语义 Token"""
    def __init__(
        self,
        group_indices: Dict[str, List[int]] = None,
        token_dim: int = 24,
        dropout: float = 0.12,
    ):
        super().__init__()
        if group_indices is None:
            raise ValueError("Supply the v7 field grouping.")
        self.group_names = list(group_indices.keys())
        self.num_groups = len(self.group_names)
        self.token_dim = token_dim

        # 注册各组特征索引，保证迁移至 GPU 时自动跟随
        for i, name in enumerate(self.group_names):
            idx = torch.tensor(group_indices[name], dtype=torch.long)
            self.register_buffer(f"idx_{i}", idx)

        self.projectors = nn.ModuleList([
            nn.Sequential(
                nn.Linear(len(group_indices[name]), token_dim),
                nn.LayerNorm(token_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            for name in self.group_names
        ])
        # 可学习工艺组身份编码
        self.group_pos_emb = nn.Parameter(torch.randn(1, self.num_groups, token_dim) * 0.02)

    def forward(self, x_mfg: torch.Tensor) -> torch.Tensor:
        tokens = []
        for i, proj in enumerate(self.projectors):
            idx = getattr(self, f"idx_{i}")
            tokens.append(proj(x_mfg.index_select(dim=-1, index=idx)))
        tokens = torch.stack(tokens, dim=1)  # [B, K, d]
        return tokens + self.group_pos_emb


class SymptomGuidedProcessAttention(nn.Module):
    """
    双时点工艺组注意力：
      - 检前时点：使用可学习静态查询 q_pre 汇聚工艺组（零首检信息，严守时点边界）
      - 检后时点：使用首检症状表征 e(O) 作为 Query 动态检索相关工艺组，输出可解释权重 beta
    """
    def __init__(self, token_dim: int = 24, obs_emb_dim: int = 32, dropout: float = 0.12):
        super().__init__()
        self.scale = math.sqrt(token_dim)
        self.pre_query = nn.Parameter(torch.randn(1, 1, token_dim) * 0.05)

        self.q_obs_proj = nn.Linear(obs_emb_dim, token_dim, bias=False)
        self.k_proj = nn.Linear(token_dim, token_dim, bias=False)
        self.v_proj = nn.Linear(token_dim, token_dim, bias=False)
        self.out_norm = nn.LayerNorm(token_dim)
        self.dropout = nn.Dropout(dropout)

    def pool_pre_inspection(self, tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B = tokens.size(0)
        q = self.pre_query.expand(B, -1, -1)                    # [B, 1, d]
        k = self.k_proj(tokens)                                 # [B, K, d]
        v = self.v_proj(tokens)                                 # [B, K, d]
        attn = F.softmax(torch.bmm(q, k.transpose(1, 2)) / self.scale, dim=-1)  # [B, 1, K]
        g_pre = self.out_norm(torch.bmm(self.dropout(attn), v).squeeze(1))      # [B, d]
        return g_pre, attn.squeeze(1)

    def attend_with_symptom(
        self, tokens: torch.Tensor, obs_emb: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # 截断向首检编码器的注意力反向梯度（可选），保持首检主干语义纯净
        q = self.q_obs_proj(obs_emb.detach()).unsqueeze(1)      # [B, 1, d]
        k = self.k_proj(tokens)                                 # [B, K, d]
        v = self.v_proj(tokens)                                 # [B, K, d]
        attn = F.softmax(torch.bmm(q, k.transpose(1, 2)) / self.scale, dim=-1)  # [B, 1, K]
        g_cond = self.out_norm(torch.bmm(self.dropout(attn), v).squeeze(1))     # [B, d]
        return g_cond, attn.squeeze(1)


# =============================================================================
# 2. 双边证据深度学习与 Dempster-Shafer 冲突感知融合网络
# =============================================================================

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


class SymptomGuidedEvidentialDualTaskNet(nn.Module):
    """
    SG-EDL-DualNet: 症状引导工艺组注意力 + 双边证据 D-S 融合双任务网络
    """
    def __init__(
        self,
        group_indices: Optional[Dict[str, List[int]]] = None,
        obs_dim: int = 12,
        token_dim: int = 24,
        obs_hidden_dim: int = 64,
        obs_emb_dim: int = 32,
        num_causes: int = 8,
        num_joint_outcomes: int = 8,
        dropout: float = 0.12,
        max_evidence: float = 30.0,
    ):
        super().__init__()
        self.num_causes = num_causes
        self.max_evidence = max_evidence

        # 1. 制造快照工艺组编码与双时点注意力
        self.tokenizer = ProcessGroupTokenizer(
            group_indices=group_indices, token_dim=token_dim, dropout=dropout
        )
        self.process_attn = SymptomGuidedProcessAttention(
            token_dim=token_dim, obs_emb_dim=obs_emb_dim, dropout=dropout
        )
        self.risk_head = nn.Linear(token_dim, num_joint_outcomes)

        # 2. 首检观测主干编码器
        self.obs_encoder = nn.Sequential(
            nn.Linear(obs_dim, obs_hidden_dim),
            nn.LayerNorm(obs_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(obs_hidden_dim, obs_emb_dim),
            nn.GELU(),
        )

        # 3. 双边证据输出头（非负证据向量 -> 狄利克雷分布）
        self.obs_evidence_head = nn.Linear(obs_emb_dim, num_causes)
        self.mfg_evidence_head = nn.Sequential(
            nn.Linear(token_dim, token_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim, num_causes),
        )
        # 制造证据头偏置初始化为负值，训练初期表现为高认知不确定度 u^(X)，平稳从首检主干起步
        nn.init.constant_(self.mfg_evidence_head[-1].bias, -2.0)

    def _to_alpha(self, raw_scores: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        evidence = F.softplus(raw_scores).clamp(max=self.max_evidence)
        alpha = evidence + 1.0
        u = self.num_causes / alpha.sum(dim=-1)
        return alpha, u

    def forward(self, x_mfg: torch.Tensor, x_obs: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        tokens = self.tokenizer(x_mfg)                                      # [B, K, d]
        g_pre, pre_attn = self.process_attn.pool_pre_inspection(tokens)     # [B, d], [B, K]
        risk_logits = self.risk_head(g_pre)

        if x_obs is None:
            return {
                "risk_logits": risk_logits,
                "pre_attn": pre_attn,
                "g_pre": g_pre,
            }

        obs_emb = self.obs_encoder(x_obs)                                   # [B, d_O]
        g_cond, post_attn = self.process_attn.attend_with_symptom(tokens, obs_emb)

        alpha_obs, u_obs = self._to_alpha(self.obs_evidence_head(obs_emb))
        alpha_mfg, u_mfg = self._to_alpha(self.mfg_evidence_head(g_cond))

        alpha_fused, u_fused, kappa, probs_fused = ds_combine_opinions(alpha_obs, alpha_mfg)
        probs_obs = alpha_obs / alpha_obs.sum(dim=-1, keepdim=True)
        probs_mfg = alpha_mfg / alpha_mfg.sum(dim=-1, keepdim=True)

        return {
            "risk_logits": risk_logits,
            "pre_attn": pre_attn,
            "post_attn": post_attn,        # [B, K] 可直接绘制“异常域 × 工艺组”热力图
            "alpha_obs": alpha_obs,
            "alpha_mfg": alpha_mfg,
            "alpha_fused": alpha_fused,
            "u_obs": u_obs,                # [B] 首检认知不确定度
            "u_mfg": u_mfg,                # [B] 症状条件制造分支的证据不确定度
            "u_fused": u_fused,            # [B] 融合后认知不确定度
            "kappa": kappa,                # [B] 两视角证据冲突度
            "probs_obs": probs_obs,
            "probs_mfg": probs_mfg,
            "probs_fused": probs_fused,
        }


# =============================================================================
# 3. 证据损失函数（Digamma 期望交叉熵 + 退火狄利克雷 KL 正则）
# =============================================================================

def dirichlet_kl_to_uniform(alpha_tilde: torch.Tensor) -> torch.Tensor:
    """KL( Dir(alpha_tilde) || Dir(1) )，逐样本返回 [B]"""
    K = alpha_tilde.size(-1)
    S = alpha_tilde.sum(dim=-1, keepdim=True)
    log_B_term = (
        torch.lgamma(S.squeeze(-1))
        - math.lgamma(K)
        - torch.lgamma(alpha_tilde).sum(dim=-1)
    )
    digamma_term = ((alpha_tilde - 1.0) * (torch.digamma(alpha_tilde) - torch.digamma(S))).sum(dim=-1)
    return (log_B_term + digamma_term).clamp_min(0.0)


def single_view_evidential_loss(
    alpha: torch.Tensor,
    y_true: torch.Tensor,
    class_weights: Optional[torch.Tensor] = None,
    kl_weight: float = 0.2,
) -> torch.Tensor:
    """
    单视角证据损失 = 类别加权 Digamma 期望交叉熵 + kl_weight * 非目标证据 KL 散度
    """
    num_classes = alpha.size(-1)
    y_onehot = F.one_hot(y_true, num_classes=num_classes).float()
    S = alpha.sum(dim=-1, keepdim=True)

    # 1. 狄利克雷期望交叉熵 (Type-II ML)
    ace = (y_onehot * (torch.digamma(S) - torch.digamma(alpha))).sum(dim=-1)

    # 2. 屏蔽正确类后的 KL 散度（仅惩罚错误类上的虚假证据）
    alpha_tilde = y_onehot + (1.0 - y_onehot) * alpha
    kl = dirichlet_kl_to_uniform(alpha_tilde)

    per_sample = ace + kl_weight * kl
    if class_weights is not None:
        w = class_weights.to(alpha.device)[y_true]
        return (per_sample * w).sum() / w.sum().clamp_min(1e-8)
    return per_sample.mean()


def compute_sg_edl_total_loss(
    out: Dict[str, torch.Tensor],
    y_joint: torch.Tensor,
    risk_weight: torch.Tensor,
    y_cause: torch.Tensor,
    cause_class_weights: torch.Tensor,
    epoch: int,
    anneal_epochs: int = 20,
    kl_max_fused: float = 0.15,
    kl_max_mfg: float = 0.35,   # 对制造视角施加更强 KL 约束，迫使其在无信号域保持高 u^(X)
    gamma_obs: float = 0.5,
    gamma_mfg: float = 0.5,
) -> Dict[str, torch.Tensor]:
    # 1. 检前风险分支损失（全部样本）
    per_risk = F.cross_entropy(out["risk_logits"], y_joint, reduction="none")
    loss_risk = (per_risk * risk_weight).sum() / risk_weight.sum().clamp_min(1e-8)

    # 2. 检后多视图证据损失（单因确认样本）
    exact_mask = (y_cause >= 0)
    if exact_mask.any():
        anneal = min(1.0, float(epoch + 1) / float(max(1, anneal_epochs)))
        y_ex = y_cause[exact_mask]
        loss_fused = single_view_evidential_loss(
            out["alpha_fused"][exact_mask], y_ex, cause_class_weights, kl_weight=kl_max_fused * anneal
        )
        loss_obs = single_view_evidential_loss(
            out["alpha_obs"][exact_mask], y_ex, cause_class_weights, kl_weight=kl_max_fused * anneal
        )
        loss_mfg = single_view_evidential_loss(
            out["alpha_mfg"][exact_mask], y_ex, cause_class_weights, kl_weight=kl_max_mfg * anneal
        )
        loss_diag = loss_fused + gamma_obs * loss_obs + gamma_mfg * loss_mfg
    else:
        loss_fused = loss_obs = loss_mfg = loss_diag = out["risk_logits"].new_tensor(0.0)

    total = loss_risk + loss_diag
    return {
        "total": total,
        "risk": loss_risk,
        "fused": loss_fused,
        "obs": loss_obs,
        "mfg": loss_mfg,
    }
