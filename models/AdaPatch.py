# -*- coding: utf-8 -*-
"""
AdaPatch：面向工业过程的不规则多元时间序列预测模型（定稿版独立实现）
====================================================================
本文件是论文**定稿模型 AdaPatch** 的独立、无消融开关的实现，等价于
`models/AdaPatchAblation.py` 在定稿配置下的计算图：

    定稿配置
      apn_gnn_enable            = 1     （变量交互模块开启）
      apn_gcn_enable            = 0     （★ 多阶图卷积关闭：定稿不含图分支）
      apn_gatv2_enable          = 0     （GATv2 关闭）
      apn_hypergraph_enable     = 0     （超图关闭）
      apn_attn_enhance_enable   = 1     （★ 变量级多头自注意力）
      apn_skip_type             = fixed （★ 固定 0.5/0.5 跳连）
      apn_density_center_enable = 1     （★ 密度自适应块中心）
      tapa_gap_te_enable        = 1     （★ 间隙增强时间编码）
      apn_npatch                = 150   （Sensor）

    定稿参数量（Sensor 配置 N=9, P=150, d_model=64, te_dim=32, heads=8）：
      **73,248**（0.0732 M；= 实际参与计算的参数）
      注：消融实现 AdaPatchAblation.py 在关闭图卷积（gcn=0）后仍会分配
      2·N·apn_node_dim = 288 个图节点嵌入参数，它们不参与前向、不产生梯度，
      但其 `sum(p.numel())` 口径为 73,536。论文统一采用
      本文件的有效参数量口径 73,248；含图臂为 106,496，仅注意力+门控臂为 81,504。

────────────────────────────────────────────────────────────────
模型结构（论文第 4 章）
────────────────────────────────────────────────────────────────
输入：不规则多元时序 x ∈ R^{B×L×N}、时间戳 x_mark、观测掩码 x_mask、预测时域 y_mark

1) 间隙增强时间编码（gapTE）
     对每个 (batch, variable) 序列计算相邻有效观测的前向/后向间隙 δ_prev, δ_next：
       TE(t, δ_prev, δ_next) = [ γ·t ⊕ sin(W_p t)
                                 ⊕ γ_g·log1p(δ_prev) ⊕ sin(W_g log1p(δ_prev))
                                 ⊕ γ_g·log1p(δ_next) ⊕ sin(W_g log1p(δ_next)) ]
     即 models/AdaPatchAblation.py:LearnableTE（tapa_gap_te_dim=2 → 每方向 2 维，
     总时间嵌入维度 = apn_te_dim + 2×(1 + max(gap_te_dim−1, 1))）。

2) 密度自适应块聚合（DAPA）
     · 密度自适应块中心（等质量分箱）：对每个 (batch, variable) 的有效观测时间取
       P 分位数，c_p = Quantile_p({t_i | m_i = 1})，使各块"质量"（观测数）均衡；
       有效观测数 ≤ 1 时退化为均匀分块。
     · 可学习软窗：t_left = c_p − S/2 + Δ_p,  t_right = t_left + exp(w_p)
       w_raw,ij = σ((t_right − t_i)/τ) · σ((t_i − t_left)/τ) · m_i
     · 对称确定性密度修正（IPW 原理）：
       w_ij ← w_ij · (1 + softplus(α)·log1p(δ_prev,i + δ_next,i))
     · 加权聚合 + 线性投影 + FFN + LayerNorm → h_patch ∈ R^{P×D}

3) 查询聚合：H_c^n = Σ_p β_p^n h_{pe,p}^n,  β^n = Softmax(q^n h_{pe}^{n,T} / √D)

4) 变量级多头自注意力（变量为基本单元，不依赖观测同步性）
     x_attn = MHA(x, x, x)
     x_out  = LayerNorm(x + (0.5·x_attn + 0.5·x))        # 固定权重跳连
   共 apn_nlayer 层。

5) 状态演化 MLP 解码器（确定性预测时域）
     Δ = tanh(MLP(H_c)),  H(q_k) = H_c + s·Δ·h_k,   h_k = clamp(t_k − frac_h, 0)/frac_p
     ŷ = Decoder([H(q_k) ⊕ TE(t_k)])

────────────────────────────────────────────────────────────────
配置项（沿用项目 main.py 的命令行参数）
────────────────────────────────────────────────────────────────
  --d_model            隐层维度 D
  --dropout            通用 dropout
  --enc_in / --c_out   变量数 N
  --apn_npatch         块中心数 P
  --apn_te_dim         基础时间嵌入维度（≥ 2）
  --apn_nlayer         变量级自注意力层数（定稿 = 2）
  --apn_attn_heads     注意力头数（定稿 = 8；USHCN = 6）
  --apn_attn_dropout   注意力 dropout（默认 0.1）
  --apn_attn_residual  1 = 层归一化残差（定稿 = 1）
  --tapa_gap_te_dim    每个方向的间隙编码维度（默认 2）

注意：本文件**不含**任何图学习/图卷积分支，也不含消融开关——消融实验请使用
`models/AdaPatchAblation.py`。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.ExpConfigs import ExpConfigs


class PositionalEncoding(nn.Module):
    """标准正弦位置编码（作用于块序列，max_len = 块中心数 P）。"""

    def __init__(self, d_model: int, max_len: int = 512):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1), :]


class DensityAdaptivePatchAggregation(nn.Module):
    """DAPA：密度自适应块中心（等质量分箱）+ 可学习软窗 + IPW 密度修正聚合。

    数学定义见文件头第 2 节；与 models/AdaPatchAblation.py 中
    AttentionPatchAggregation 在 density_center_enable=1、gap 可用时的路径逐式一致。
    """

    def __init__(self, N: int, P: int, S: float, te_dim: int, hid_dim: int, history: float,
                 dropout_rate: float = 0.1):
        super().__init__()
        self.N = N                                    # 变量数
        self.P = P                                    # 块中心数
        self.S = max(history / P, 1e-6) if S is None else S   # 均匀块基准宽度
        self.history = history                        # 历史窗口归一化长度（= 1.0）
        self.hid_dim = hid_dim
        self.te_dim = te_dim
        self.feature_dim = 1 + te_dim                 # 观测值 + 时间嵌入

        # 块边界可学习偏移与宽度（per-variable, per-patch）
        self.delta_left_params = nn.Parameter(torch.zeros(N, P))
        self.raw_log_width_params = nn.Parameter(torch.full((N, P), math.log(self.S)))
        # 软窗温度（per-variable）
        self.tau_params = nn.Parameter(torch.zeros(N))

        self.projection_layer = nn.Linear(self.feature_dim, self.hid_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hid_dim, hid_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hid_dim * 2, hid_dim)
        )
        self.norm = nn.LayerNorm(hid_dim)
        # IPW 密度修正强度（小初始化 → 训练早期近似退化为无修正基线）
        self.gap_weight_alpha = nn.Parameter(torch.tensor(-2.0))

    def _compute_density_adaptive_centers(self, t_stacked: torch.Tensor,
                                          mask_stacked: torch.Tensor) -> torch.Tensor:
        """等质量分箱：对每个 (batch, variable) 的有效观测时间取 P 分位数。

        参数
        ----
        t_stacked    : (B*N, L_obs, 1) 时间戳
        mask_stacked : (B*N, L_obs, 1) 观测掩码（1 = 有效）

        返回
        ----
        centers : (B*N, P) 块中心（按时间递增）
        """
        B_N, L_obs, _ = t_stacked.shape
        device = t_stacked.device

        t_flat = t_stacked.squeeze(-1)
        mask_flat = mask_stacked.squeeze(-1)
        valid_counts = mask_flat.sum(dim=-1)                      # (B*N,)

        # 无效观测置为 +inf 后排序 → 前 valid_counts 个即有效观测的有序时间
        t_masked = t_flat.masked_fill(mask_flat < 0.5, float('inf'))
        t_sorted, _ = torch.sort(t_masked, dim=-1)                # (B*N, L_obs)

        q = torch.linspace(0.0, 1.0, self.P, device=device)       # (P,) 等质量分位点
        max_idx = (valid_counts.float() - 1.0).clamp(min=0.0)     # (B*N,)
        idx_f = q.unsqueeze(0) * max_idx.unsqueeze(-1)            # (B*N, P) 浮点索引

        idx_lo = torch.floor(idx_f).long().clamp(0, L_obs - 1)
        idx_hi = torch.ceil(idx_f).long().clamp(0, L_obs - 1)
        frac = idx_f - idx_lo.float()
        frac = frac.masked_fill(idx_lo == idx_hi, 0.0)

        v_lo = torch.gather(t_sorted, dim=1, index=idx_lo)
        v_hi = torch.gather(t_sorted, dim=1, index=idx_hi)
        centers = v_lo * (1.0 - frac) + v_hi * frac               # (B*N, P)

        # 退化情形（有效观测 ≤ 1）：退回均匀分块，避免分位数无定义
        degenerate = (valid_counts <= 1).unsqueeze(-1)
        uniform = torch.linspace(0.0, float(self.history), self.P, device=device).unsqueeze(0)
        centers = torch.where(degenerate, uniform.expand(B_N, -1), centers)
        return centers

    def forward(self, t_stacked: torch.Tensor, x_with_te: torch.Tensor,
                mask_stacked: torch.Tensor, gap_prev_stacked: torch.Tensor,
                gap_next_stacked: torch.Tensor) -> torch.Tensor:
        """
        t_stacked        : (B*N, L_obs, 1)  时间戳
        x_with_te        : (B*N, L_obs, 1 + te_dim)  观测值 ⊕ 时间嵌入
        mask_stacked     : (B*N, L_obs, 1)  观测掩码
        gap_prev/_next   : (B*N, L_obs, 1)  前向/后向观测间隙
        返回 h_patches   : (B*N, P, hid_dim)
        """
        B_N, L_obs_pad, _ = t_stacked.shape
        B = B_N // self.N

        # --- 块边界：密度自适应中心 ± 半宽 + 可学习偏移/宽度 ---
        patch_centers_bn = self._compute_density_adaptive_centers(t_stacked, mask_stacked)
        base_left_boundaries = patch_centers_bn - self.S / 2                     # (B*N, P)
        delta_left_expanded = self.delta_left_params.unsqueeze(0).expand(B, -1, -1).reshape(B_N, self.P)
        t_left_n_p = base_left_boundaries + delta_left_expanded                  # (B*N, P)
        width_learned_n_p = torch.exp(self.raw_log_width_params) + 1e-6          # (N, P)
        width_expanded = width_learned_n_p.unsqueeze(0).expand(B, -1, -1).reshape(B_N, self.P)
        t_right_n_p = t_left_n_p + width_expanded                                # (B*N, P)

        # --- 软窗权重（sigmoid × sigmoid），温度 per-variable ---
        current_variable_taus = F.softplus(self.tau_params).unsqueeze(-1) + 1e-6
        t_left_b_n = t_left_n_p.unsqueeze(-1)                                    # (B*N, P, 1)
        t_right_b_n = t_right_n_p.unsqueeze(-1)
        taus_b_n = current_variable_taus.unsqueeze(0).expand(B, -1, -1).reshape(B_N, 1).unsqueeze(-1)
        t_raw_b_n = t_stacked.transpose(-1, -2)                                  # (B*N, 1, L_obs)
        weights_raw = torch.sigmoid((t_right_b_n - t_raw_b_n) / taus_b_n) * \
                      torch.sigmoid((t_raw_b_n - t_left_b_n) / taus_b_n)
        mask_b_n = mask_stacked.transpose(-1, -2)
        temporal_weights = weights_raw * mask_b_n                                # (B*N, P, L_obs)

        # --- 对称确定性密度修正（IPW）：局部跨度越大 → 观测越孤立 → 越具代表性 ---
        gap_prev_b_n = gap_prev_stacked.transpose(-1, -2)
        gap_next_b_n = gap_next_stacked.transpose(-1, -2)
        local_span = gap_prev_b_n + gap_next_b_n
        density_factor = 1.0 + F.softplus(self.gap_weight_alpha) * torch.log1p(local_span)
        temporal_weights = temporal_weights * density_factor

        sum_weights = temporal_weights.sum(dim=-1, keepdim=True) + 1e-9
        weighted_features_sum = torch.bmm(temporal_weights, x_with_te)
        h_patches_avg = weighted_features_sum / sum_weights
        h_patches_proj = self.projection_layer(h_patches_avg)
        h_patches = self.norm(h_patches_proj + self.ffn(h_patches_proj))
        return h_patches


class VariableAttentionBlock(nn.Module):
    """变量级多头自注意力 + 固定权重跳连（定稿的变量交互模块，无图结构）。

    逐层计算（与 AdaPatchAblation 在 gcn_enable=0、skip_type='fixed' 时一致）：
        x_attn    = MHA(x, x, x)
        x_comb    = 0.5 · x_attn + 0.5 · x
        x         = LayerNorm(x + x_comb)        # apn_attn_residual = 1
    """

    def __init__(self, hid_dim: int, n_heads: int, n_layers: int,
                 attn_dropout: float = 0.1, residual: bool = True):
        super().__init__()
        assert hid_dim % n_heads == 0, f"d_model({hid_dim}) 必须能被 apn_attn_heads({n_heads}) 整除"
        self.hid_dim = hid_dim
        self.n_layers = n_layers
        self.residual = bool(residual)
        self.attn_layers = nn.ModuleList([
            nn.MultiheadAttention(embed_dim=hid_dim, num_heads=n_heads,
                                  dropout=attn_dropout, batch_first=True)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(hid_dim)
        # 供可解释性分析读取最近一次前向的注意力权重 (B, N, N, H)，不参与梯度
        self.last_attn = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, N, D) → (B, N, D)"""
        x_current = x
        for layer_idx in range(self.n_layers):
            x_attn, attn_weights = self.attn_layers[layer_idx](x_current, x_current, x_current)
            self.last_attn = attn_weights.detach()
            # 固定权重跳连（定稿）：注意力输出与输入各取 0.5
            x_combined = 0.5 * x_attn + 0.5 * x_current
            if self.residual:
                x_current = self.norm(x_current + x_combined)
            else:
                x_current = self.norm(x_combined)
        return x_current


class AdaPatchSubModel(nn.Module):
    """时间骨干（DAPA + gapTE）+ 变量级注意力 + 状态演化解码器。"""

    def __init__(self, configs: ExpConfigs):
        super(AdaPatchSubModel, self).__init__()
        self.configs = configs
        self.hid_dim = configs.d_model

        self.te_dim = configs.apn_te_dim
        self.N = configs.enc_in
        self.P = configs.apn_npatch
        self.n_layer = configs.apn_nlayer
        self.attn_heads = configs.apn_attn_heads
        self.dropout_rate = configs.dropout
        self.batch_size = None

        # 间隙增强时间编码：每方向 (1 + max(gap_te_dim − 1, 1)) 维
        self.gap_te_dim = getattr(configs, 'tapa_gap_te_dim', 2)
        self._gap_dim_per_dir = 1 + max(self.gap_te_dim - 1, 1)
        self.total_te_dim = self.te_dim + 2 * self._gap_dim_per_dir

        # --- 时间嵌入：基础项 + 双向间隙项 ---
        self.te_scale = nn.Linear(1, 1)
        self.te_periodic = nn.Linear(1, self.te_dim - 1)
        self.te_gap_prev_scale = nn.Linear(1, 1)
        self.te_gap_prev_periodic = nn.Linear(1, max(self.gap_te_dim - 1, 1))
        self.te_gap_next_scale = nn.Linear(1, 1)
        self.te_gap_next_periodic = nn.Linear(1, max(self.gap_te_dim - 1, 1))
        for module in [self.te_gap_prev_scale, self.te_gap_next_scale,
                       self.te_gap_prev_periodic, self.te_gap_next_periodic]:
            nn.init.constant_(module.weight, 1.0)
            nn.init.zeros_(module.bias)

        # --- 密度自适应块聚合 ---
        self.patching = DensityAdaptivePatchAggregation(
            N=self.N, P=self.P, S=None, te_dim=self.total_te_dim,
            hid_dim=self.hid_dim, history=1.0, dropout_rate=self.dropout_rate
        )
        self.patch_pos_enc = PositionalEncoding(self.hid_dim, max_len=self.P)

        # --- 查询聚合（变量 → 块） ---
        self.var_queries = nn.Parameter(torch.randn(1, self.N, 1, self.hid_dim))
        self.aggregation_norm = nn.LayerNorm(self.hid_dim)

        # --- 变量级多头自注意力（定稿的变量交互机制） ---
        self.var_attention = VariableAttentionBlock(
            hid_dim=self.hid_dim,
            n_heads=self.attn_heads,
            n_layers=self.n_layer,
            attn_dropout=getattr(configs, 'apn_attn_dropout', 0.1),
            residual=bool(getattr(configs, 'apn_attn_residual', 1)),
        )

        # --- 状态演化 + 解码器 ---
        self.state_evolution = nn.Sequential(
            nn.Linear(self.hid_dim, self.hid_dim),
            nn.Tanh()
        )
        self.decoder = nn.Sequential(
            nn.Linear(self.hid_dim + self.total_te_dim, self.hid_dim * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.hid_dim * 2, 1)
        )
        self.gap_evolution_scale = nn.Parameter(torch.tensor(0.1))

    def LearnableTE(self, tt: torch.Tensor, gap_prev: torch.Tensor = None,
                    gap_next: torch.Tensor = None) -> torch.Tensor:
        """可学习时间嵌入；gap 未提供时（预测时域）间隙部分填零。"""
        out1 = self.te_scale(tt)
        out2 = torch.sin(self.te_periodic(tt))
        te_base = torch.cat([out1, out2], -1)

        if gap_prev is not None and gap_next is not None:
            gap_prev = torch.log1p(gap_prev)
            gap_next = torch.log1p(gap_next)
            gap_prev_out1 = self.te_gap_prev_scale(gap_prev)
            gap_prev_out2 = torch.sin(self.te_gap_prev_periodic(gap_prev))
            te_gap_prev = torch.cat([gap_prev_out1, gap_prev_out2], -1)
            gap_next_out1 = self.te_gap_next_scale(gap_next)
            gap_next_out2 = torch.sin(self.te_gap_next_periodic(gap_next))
            te_gap_next = torch.cat([gap_next_out1, gap_next_out2], -1)
            return torch.cat([te_base, te_gap_prev, te_gap_next], -1)
        else:
            gap_shape = tt.shape[:-1] + (2 * self._gap_dim_per_dir,)
            zeros_gap = torch.zeros(gap_shape, device=tt.device, dtype=tt.dtype)
            return torch.cat([te_base, zeros_gap], -1)

    @staticmethod
    def _compute_gaps(t_flat: torch.Tensor, mask_flat: torch.Tensor):
        """逐 (batch, variable) 计算每个有效观测到前/后一个有效观测的时间间隙。

        参数：t_flat (B*N, L_obs)、mask_flat (B*N, L_obs)
        返回：gap_prev (B*N, L_obs, 1)、gap_next (B*N, L_obs, 1)（无效位置为 0）
        """
        # 前向间隙：t_i − max(t_j, j < i 且有效)
        t_for_prev = t_flat.masked_fill(mask_flat < 0.5, float('-inf'))
        cummax_prev, _ = torch.cummax(t_for_prev, dim=-1)
        cummax_shifted = torch.cat([t_flat[:, :1], cummax_prev[:, :-1]], dim=-1)
        gap_prev_raw = t_flat - cummax_shifted

        # 后向间隙：min(t_j, j > i 且有效) − t_i
        t_for_next = t_flat.masked_fill(mask_flat < 0.5, float('inf'))
        cummin_rev, _ = torch.cummin(torch.flip(t_for_next, dims=[-1]), dim=-1)
        cummin_next = torch.flip(cummin_rev, dims=[-1])
        cummin_shifted = torch.cat([cummin_next[:, 1:], t_flat[:, -1:]], dim=-1)
        gap_next_raw = cummin_shifted - t_flat

        valid_mask = mask_flat > 0.5
        prev_exists = cummax_shifted > float('-inf')
        next_exists = cummin_shifted < float('inf')
        gap_prev = torch.where(valid_mask & prev_exists, gap_prev_raw, torch.zeros_like(gap_prev_raw))
        gap_next = torch.where(valid_mask & next_exists, gap_next_raw, torch.zeros_like(gap_next_raw))
        return gap_prev.unsqueeze(-1), gap_next.unsqueeze(-1)

    def IMTS_Model_Logic(self, x_with_te: torch.Tensor, mask_stacked: torch.Tensor,
                         time_features_stacked: torch.Tensor,
                         gap_prev_stacked: torch.Tensor, gap_next_stacked: torch.Tensor) -> torch.Tensor:
        """块聚合 → 位置编码 → 查询聚合 → 变量级注意力。"""
        B = self.batch_size
        N_vars = self.N
        h_patches_stacked = self.patching(time_features_stacked, x_with_te, mask_stacked,
                                          gap_prev_stacked=gap_prev_stacked,
                                          gap_next_stacked=gap_next_stacked)
        h_patches_stacked_pe = self.patch_pos_enc(h_patches_stacked)
        h_patches_updated = h_patches_stacked_pe.view(B, N_vars, self.P, self.hid_dim)
        attn_scores = torch.matmul(self.var_queries, h_patches_updated.transpose(-1, -2)) * (self.hid_dim ** -0.5)
        attn_weights = F.softmax(attn_scores, dim=-1)
        h_final = torch.matmul(attn_weights, h_patches_updated)
        h_final = h_final.squeeze(-2)
        h_final = self.aggregation_norm(h_final)
        h_final = self.var_attention(h_final)
        return h_final

    def forward(self, x: torch.Tensor, x_mark: torch.Tensor, x_mask: torch.Tensor,
                y_mark: torch.Tensor) -> torch.Tensor:
        """返回预测 (B, pred_len, N)。"""
        B, L_obs, N_vars_from_X = x.shape
        self.batch_size = B

        # (B, L, N) → (B*N, L, 1)
        time_features = x_mark[:, :, [0]]
        X_stacked = x.permute(0, 2, 1).reshape(B * N_vars_from_X, L_obs, 1)
        mask_stacked = x_mask.permute(0, 2, 1).reshape(B * N_vars_from_X, L_obs, 1)
        time_features_stacked = time_features.repeat(1, 1, N_vars_from_X).permute(0, 2, 1).reshape(B * N_vars_from_X, L_obs, 1)

        gap_prev, gap_next = self._compute_gaps(time_features_stacked.squeeze(-1),
                                                mask_stacked.squeeze(-1))
        te_his = self.LearnableTE(time_features_stacked, gap_prev, gap_next)
        X_with_te = torch.cat([X_stacked, te_his], dim=-1)

        h_final = self.IMTS_Model_Logic(X_with_te, mask_stacked, time_features_stacked,
                                        gap_prev_stacked=gap_prev, gap_next_stacked=gap_next)

        # 确定性预测时域的状态演化（一阶 Euler 式）
        time_steps_to_predict = y_mark[:, :, [0]]
        L_pred = time_steps_to_predict.shape[1]
        seq_len = float(self.configs.seq_len)
        pred_len = float(self.configs.pred_len)
        history_frac = seq_len / (seq_len + pred_len)
        pred_frac = pred_len / (seq_len + pred_len)
        horizon = (time_steps_to_predict - history_frac).clamp(min=0.0)
        horizon_norm = horizon / max(pred_frac, 1e-8)

        state_delta = self.state_evolution(h_final)
        h_expanded = h_final.unsqueeze(-2)
        horizon_exp = self.gap_evolution_scale * horizon_norm.unsqueeze(1)
        state_delta_exp = state_delta.unsqueeze(-2)
        h_evolved = h_expanded + state_delta_exp * horizon_exp      # (B, N, L_pred, D)

        time_steps_to_predict_exp = time_steps_to_predict.view(B, 1, L_pred, 1).repeat(1, N_vars_from_X, 1, 1)
        te_pred = self.LearnableTE(time_steps_to_predict_exp)
        decoder_input = torch.cat([h_evolved, te_pred], dim=-1)
        outputs_raw = self.decoder(decoder_input)
        outputs = outputs_raw.squeeze(-1).permute(0, 2, 1)
        return outputs


class Model(nn.Module):
    """AdaPatch 定稿模型（框架入口类，供 exp/exp_main.py 通过 models.AdaPatch 动态导入）。"""

    def __init__(self, configs: ExpConfigs):
        super(Model, self).__init__()
        self.configs = configs
        self.task_name = configs.task_name
        self.model = AdaPatchSubModel(configs)

    def forward(self, x: torch.Tensor, x_mark: torch.Tensor, x_mask: torch.Tensor, **kwargs) -> dict:
        y_mark = kwargs['y_mark']
        predictions = self.model(x, x_mark, x_mask, y_mark)

        y = kwargs.get('y')
        y_mask = kwargs.get('y_mask')
        f_dim = -1 if self.configs.features == 'MS' else 0
        pred = predictions[:, :, f_dim:]
        true = y[:, :, f_dim:] if y is not None else None
        mask = y_mask[:, :, f_dim:] if y_mask is not None else None
        out = {"pred": pred, "true": true, "mask": mask}

        # 掩码 MSE（与 loss_fns/MSE.py 一致），供 --loss ModelProvidedLoss 使用
        if true is not None:
            m = mask if mask is not None else torch.ones_like(true, device=true.device)
            residual = (pred - true) * m
            num_eval = m.sum()
            out["loss"] = (residual ** 2).sum() / (num_eval if num_eval > 0 else 1)
        return out
