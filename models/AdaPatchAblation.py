# -*- coding: utf-8 -*-
"""
Switch-enabled AdaPatch implementation for ablation experiments.

This is the historical 0824 research implementation.  The released final model
is the clean, switch-free rewrite in ``models/AdaPatch.py``; under the final
configuration below both implementations produce the same forward pass.

Final configuration used in the paper (Sensor):
    apn_gnn_enable=1, apn_gcn_enable=0, apn_gatv2_enable=0,
    apn_hypergraph_enable=0, apn_attn_enhance_enable=1,
    apn_skip_type=fixed, apn_density_center_enable=1,
    tapa_gap_te_enable=1, tapa_gap_density_enable=1,
    tapa_state_evolution_enable=1

The additional switches implement the ablation variants reported in the paper:
component removal, graph/attention controls, skip-connection variants and
experimental graph/hypergraph components.  The graph, GATv2, fusion and
hypergraph options are not part of the final AdaPatch model.

Use this module only for ablation studies; use AdaPatch.py for the final model.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.globals import logger
from utils.ExpConfigs import ExpConfigs


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return x


class AttentionPatchAggregation(nn.Module):
    """TAPA-v6：密度自适应块中心 + 间隙门控密度感知聚合（时间骨干，与 v6 完全一致）。"""
    def __init__(self, N, P, S, te_dim, hid_dim, history, dropout_rate=0.1,
                 density_center_enable=True, gap_density_enable=True):
        super().__init__()
        self.N = N
        self.P = P
        self.S = max(history / P, 1e-6) if S is None else S
        self.history = history
        self.hid_dim = hid_dim
        self.te_dim = te_dim
        self.feature_dim = 1 + te_dim
        # 消融开关：置 0 时退化为均匀块中心（用于"去掉密度自适应中心"消融，等价 TAPA-v5）
        self.density_center_enable = bool(density_center_enable)
        # 消融开关：置 0 时跳过式(4.10)的间隙密度修正（IPW 乘性权重），
        # 仅保留双 Sigmoid 软窗权重。参数 gap_weight_alpha 仍保留但不参与前向。
        self.gap_density_enable = bool(gap_density_enable)
        self.delta_left_params = nn.Parameter(torch.zeros(N, P))
        self.raw_log_width_params = nn.Parameter(torch.full((N, P), math.log(self.S)))
        self.tau_params = nn.Parameter(torch.zeros(N))
        self.projection_layer = nn.Linear(self.feature_dim, self.hid_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hid_dim, hid_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hid_dim * 2, hid_dim)
        )
        self.norm = nn.LayerNorm(hid_dim)
        # 间隙门控加权：学习 IPW 密度修正强度（小初始化，训练早期近似退化为基线）
        self.gap_weight_alpha = nn.Parameter(torch.tensor(-2.0))

    def _compute_density_adaptive_centers(self, t_stacked, mask_stacked):
        """基于有效观测时间的分位数计算 per-(batch,variable) patch 中心（等质量分箱）。"""
        B_N, L_obs, _ = t_stacked.shape
        device = t_stacked.device
        if not getattr(self, 'density_center_enable', True):
            uniform = torch.linspace(0.0, float(self.history), self.P, device=device).unsqueeze(0)
            return uniform.expand(B_N, -1)

        t_flat = t_stacked.squeeze(-1)
        mask_flat = mask_stacked.squeeze(-1)
        valid_counts = mask_flat.sum(dim=-1)  # (B*N,)

        t_masked = t_flat.masked_fill(mask_flat < 0.5, float('inf'))
        t_sorted, _ = torch.sort(t_masked, dim=-1)  # (B*N, L_obs)

        q = torch.linspace(0.0, 1.0, self.P, device=device)  # (P,)
        max_idx = (valid_counts.float() - 1.0).clamp(min=0.0)  # (B*N,)
        idx_f = q.unsqueeze(0) * max_idx.unsqueeze(-1)  # (B*N, P)

        idx_lo = torch.floor(idx_f).long().clamp(0, L_obs - 1)
        idx_hi = torch.ceil(idx_f).long().clamp(0, L_obs - 1)
        frac = idx_f - idx_lo.float()
        frac = frac.masked_fill(idx_lo == idx_hi, 0.0)

        v_lo = torch.gather(t_sorted, dim=1, index=idx_lo)
        v_hi = torch.gather(t_sorted, dim=1, index=idx_hi)
        centers = v_lo * (1.0 - frac) + v_hi * frac  # (B*N, P)

        degenerate = (valid_counts <= 1).unsqueeze(-1)
        uniform = torch.linspace(0.0, float(self.history), self.P, device=device).unsqueeze(0)
        centers = torch.where(degenerate, uniform.expand(B_N, -1), centers)
        return centers

    def forward(self, t_stacked, x_with_te, mask_stacked, gap_prev_stacked=None, gap_next_stacked=None):
        current_device = t_stacked.device
        B_N, L_obs_pad, _ = t_stacked.shape
        B = B_N // self.N

        patch_centers_bn = self._compute_density_adaptive_centers(t_stacked, mask_stacked)  # (B*N, P)
        base_left_boundaries = patch_centers_bn - self.S / 2  # (B*N, P)
        delta_left_expanded = self.delta_left_params.unsqueeze(0).expand(B, -1, -1).reshape(B_N, self.P)
        t_left_n_p = base_left_boundaries + delta_left_expanded  # (B*N, P)
        width_learned_n_p = torch.exp(self.raw_log_width_params) + 1e-6  # (N, P)
        width_expanded = width_learned_n_p.unsqueeze(0).expand(B, -1, -1).reshape(B_N, self.P)
        t_right_n_p = t_left_n_p + width_expanded  # (B*N, P)

        current_variable_taus = F.softplus(self.tau_params).unsqueeze(-1) + 1e-6
        t_left_b_n = t_left_n_p.unsqueeze(-1)  # (B*N, P, 1)
        t_right_b_n = t_right_n_p.unsqueeze(-1)  # (B*N, P, 1)
        taus_b_n = current_variable_taus.unsqueeze(0).expand(B, -1, -1).reshape(B_N, 1).unsqueeze(-1)
        t_raw_b_n = t_stacked.transpose(-1, -2)
        weights_raw = torch.sigmoid((t_right_b_n - t_raw_b_n) / taus_b_n) * \
                      torch.sigmoid((t_raw_b_n - t_left_b_n) / taus_b_n)
        mask_b_n = mask_stacked.transpose(-1, -2)
        temporal_weights = weights_raw * mask_b_n

        # 对称确定性密度修正（IPW 原理）：局部跨度越大 → 观测越孤立 → 越具代表性
        if self.gap_density_enable and gap_prev_stacked is not None and gap_next_stacked is not None:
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


# ============================================================
# GNN 基础组件（扩散卷积）
# ============================================================
class nconv(nn.Module):
    def __init__(self):
        super(nconv, self).__init__()

    def forward(self, x, A):
        if x.dim() == 3:
            x = torch.einsum('bfn,bnv->bfv', (x, A))
        else:
            x = torch.einsum('bfnm,bmnv->bfvm', (x, A))
        return x.contiguous()


class linear(nn.Module):
    def __init__(self, c_in, c_out):
        super(linear, self).__init__()
        self.mlp = nn.Linear(c_in, c_out)

    def forward(self, x):
        if x.dim() == 3:
            return self.mlp(x.permute(0, 2, 1)).permute(0, 2, 1)
        else:
            return self.mlp(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class gcn(nn.Module):
    """多阶扩散图卷积：拼接 0..M 阶传播结果后线性归约。"""
    def __init__(self, c_in, c_out, dropout, support_len=1, order=2):
        super(gcn, self).__init__()
        self.nconv = nconv()
        c_in = (order * support_len + 1) * c_in
        self.mlp = linear(c_in, c_out)
        self.dropout = dropout
        self.order = order

    def forward(self, x, support):
        out = [x]
        for a in support:
            x1 = self.nconv(x, a)
            out.append(x1)
            for k in range(2, self.order + 1):
                x2 = self.nconv(x1, a)
                out.append(x2)
                x1 = x2
        h = torch.cat(out, dim=1)
        h = self.mlp(h)
        h = F.dropout(h, self.dropout, training=self.training)
        return F.relu(h)


class GATv2GraphLayer(nn.Module):
    """
    GATv2 动态注意力 + 图耦合偏置。
    e_ijh = a_h^T · LeakyReLU(Wq h_i + Wk h_j)   （先做非线性再点乘 a → 动态注意力）
    图耦合（graph_bias_type）：
      'linear'（定稿）  e += λ·A       弱耦合：0/小边只加 0/小偏置，动态项仍可主导
      'log'             e += λ·log(A)  强耦合：小边被压到 ≈-20.7，锁死注意力
      'none'            e               无耦合：纯动态，图只走 GCN 分支
    """
    def __init__(self, d_model, n_heads, dropout, graph_bias_type='linear'):
        super().__init__()
        assert d_model % n_heads == 0, f"d_model {d_model} 必须能被 n_heads {n_heads} 整除"
        assert graph_bias_type in ('log', 'linear', 'none'), f"未知 graph_bias_type: {graph_bias_type}"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.attn_a = nn.Parameter(torch.empty(n_heads, 2 * self.head_dim))
        nn.init.xavier_uniform_(self.attn_a)
        self.leaky = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)
        self.w_out = nn.Linear(d_model, d_model)
        self.graph_bias_type = graph_bias_type
        if graph_bias_type in ('log', 'linear'):
            self.graph_bias_scale = nn.Parameter(torch.tensor(1.0))
        # 供可解释性分析读取最近一次前向的注意力权重 (B, N, N, H)
        self.last_attn = None

    def forward(self, x, A):
        B, N, D = x.shape
        H, hd = self.n_heads, self.head_dim
        q = self.w_q(x).view(B, N, H, hd)
        k = self.w_k(x).view(B, N, H, hd)
        v = self.w_v(x).view(B, N, H, hd)

        q_i = q.unsqueeze(2).expand(B, N, N, H, hd)
        k_j = k.unsqueeze(1).expand(B, N, N, H, hd)
        e = torch.einsum('bijhd,hd->bijh', torch.cat([q_i, k_j], dim=-1), self.attn_a)
        e = self.leaky(e)

        if self.graph_bias_type == 'linear':
            e = e + self.graph_bias_scale * A.unsqueeze(-1)  # (B,N,N,1)，弱耦合
        elif self.graph_bias_type == 'log':
            logA = torch.log(A.clamp(min=1e-9)).unsqueeze(-1)
            e = e + self.graph_bias_scale * logA
        # 'none'：不加图偏置

        attn = F.softmax(e, dim=2)  # (B,N,N,H)
        self.last_attn = attn.detach()
        attn = self.dropout(attn)
        out = torch.einsum('bijh,bjhd->bihd', attn, v)  # (B,N,H,hd)
        out = out.reshape(B, N, D)
        return self.w_out(out)


class GNNEnhanceModule(nn.Module):
    """
    GNN 增强模块（0824 定稿）：自适应图学习 + 多阶图卷积 + GATv2 动态注意力 + 门控融合。
    输入 x: (B, N, D)；输出同形状。图 A 为全局静态自适应图（双节点嵌入）。
    """
    def __init__(self, configs):
        super().__init__()
        self.configs = configs
        self.hid_dim = configs.d_model
        self.N = configs.enc_in

        self.gnn_enable = getattr(configs, 'apn_gnn_enable', True)
        self.gnn_layers = getattr(configs, 'apn_gnn_layers', 2)
        self.gnn_hops = getattr(configs, 'apn_gnn_hops', 2)
        self.node_dim = getattr(configs, 'apn_node_dim', 16)
        self.gnn_dropout = getattr(configs, 'apn_gnn_dropout', 0.1)

        self.gatv2_enable = getattr(configs, 'apn_gatv2_enable', 0)  # 默认 MHA（定稿）
        self.gatv2_graph_bias_type = getattr(configs, 'apn_gatv2_graph_bias_type', 'linear')
        self.attn_enhance_enable = getattr(configs, 'apn_attn_enhance_enable', 1)
        self.attn_heads = getattr(configs, 'apn_attn_heads', 8)
        self.attn_fusion_type = getattr(configs, 'apn_attn_fusion_type', 'gate')
        self.attn_dropout = getattr(configs, 'apn_attn_dropout', 0.1)
        self.attn_residual = getattr(configs, 'apn_attn_residual', 1)

        # 无先验超图（可学习关联矩阵 H + 熵正则）
        self.hypergraph_enable = getattr(configs, 'apn_hypergraph_enable', 0)
        self.hypergraph_M = getattr(configs, 'apn_hypergraph_M', 2)
        self.hypergraph_tau = getattr(configs, 'apn_hypergraph_tau', 1.0)
        self.hypergraph_entropy_lambda = getattr(configs, 'apn_hypergraph_entropy_lambda', 0.0001)
        self.hypergraph_init = getattr(configs, 'apn_hypergraph_init', 'random')  # random|physical|fixed

        # 供可解释性分析读取
        self.last_adjacency = None
        self.last_H = None
        self.reg_loss = None

        if not self.gnn_enable:
            return

        # 图结构类型（对照实验用）：
        #   adaptive（默认）：双节点嵌入的可学习自适应图（本文定稿）
        #   random          ：固定随机图（不可学习），检验"任意固定混合"是否足够
        #   identity        ：恒等图（无跨变量混合），参数量匹配的非图对照
        self.graph_type = str(getattr(configs, 'apn_graph_type', 'adaptive')).lower()
        if self.graph_type == 'random':
            self.register_buffer('A_fixed', self._make_random_adjacency())
        elif self.graph_type == 'identity':
            self.register_buffer('A_fixed', torch.eye(self.N, dtype=torch.float32))
        else:
            self.graph_type = 'adaptive'
            # 自适应图学习（双节点嵌入，非对称有向图）
            self.nodevec1 = nn.Parameter(torch.randn(self.N, self.node_dim))
            self.nodevec2 = nn.Parameter(torch.randn(self.node_dim, self.N))

        # 图卷积分支开关（对照实验用）：置 0 时跳过 GCN，仅保留注意力分支与跳连，
        # 用于回答"增益是否来自注意力而非图卷积"。默认 1（与定稿行为一致）。
        self.gcn_enable = bool(getattr(configs, 'apn_gcn_enable', 1))

        # 多阶图卷积层
        if self.gcn_enable:
            self.gconv = nn.ModuleList()
            for _ in range(self.gnn_layers):
                self.gconv.append(gcn(self.hid_dim, self.hid_dim, self.gnn_dropout,
                                      support_len=1, order=self.gnn_hops))

        # 注意力层（GATv2 或标准多头自注意力）
        self.attn_layers = nn.ModuleList()
        self.has_attn = bool(self.gatv2_enable) or bool(self.attn_enhance_enable)
        for _ in range(self.gnn_layers):
            if self.gatv2_enable:
                self.attn_layers.append(GATv2GraphLayer(
                    self.hid_dim, self.attn_heads, self.attn_dropout,
                    graph_bias_type=self.gatv2_graph_bias_type))
            elif self.attn_enhance_enable:
                self.attn_layers.append(nn.MultiheadAttention(
                    embed_dim=self.hid_dim, num_heads=self.attn_heads,
                    dropout=self.attn_dropout, batch_first=True))

        # 跳连方式：fixed = 固定 0.5/0.5（★定稿，2026-09-15 起）；
        #          gate = 输入相关门控（消融对照，旧定稿）；none = 无插值跳连（消融对照）
        self.skip_type = str(getattr(configs, 'apn_skip_type', 'fixed')).lower()
        if self.skip_type not in ('gate', 'fixed', 'none'):
            self.skip_type = 'fixed'

        # 门控融合（仅 gate 模式分配参数，避免消融对照中混入无用参数）
        if self.has_attn:
            if self.attn_fusion_type == 'gate' and self.skip_type == 'gate':
                self.gate = nn.Sequential(
                    nn.Linear(2 * self.hid_dim, self.hid_dim),
                    nn.Sigmoid()
                )
            elif self.attn_fusion_type == 'concat':
                self.fusion_linear = nn.Linear(2 * self.hid_dim, self.hid_dim)

        # 无先验超图分支
        if self.hypergraph_enable:
            if self.hypergraph_init == 'fixed':
                # 固定物理先验（不学习）
                self.register_buffer('hyper_raw', self._physical_prior_logits())
            else:
                # 可学习关联矩阵（random 或 physical 初始化）
                self.hyper_raw = nn.Parameter(self._physical_prior_logits() if
                                              self.hypergraph_init == 'physical'
                                              else torch.randn(self.N, self.hypergraph_M) * 0.1)
            self.hyperedge_weight = nn.Parameter(torch.ones(self.hypergraph_M))
            self.hyper_proj = nn.Linear(self.hid_dim, self.hid_dim)

        self.norm = nn.LayerNorm(self.hid_dim)

    def _physical_prior_logits(self):
        """物理先验 logits（仅从传感器类型推导，无实验数据）。仅 Sensor(N=9) 定义。"""
        L = torch.full((self.N, self.hypergraph_M), -4.0)
        if self.N == 9:
            # 超边0 热力学闭环 = {气压6, 湿度7, 温度8}
            # 超边1 大气扩散链 = {气体I2, 气体II3, 风速4, 风向5}
            groups = [[6, 7, 8], [2, 3, 4, 5]]
            for m in range(min(self.hypergraph_M, len(groups))):
                for i in groups[m]:
                    L[i, m] = 4.0
            return L
        return torch.randn(self.N, self.hypergraph_M) * 0.1  # 其它数据集回退随机

    def _build_hypergraph(self, B):
        H = F.softmax(self.hyper_raw / self.hypergraph_tau, dim=-1)  # (N, M)
        return H.unsqueeze(0).expand(B, -1, -1)  # (B, N, M)

    def _hypergraph_conv(self, x, H):
        """对称归一化超图卷积 X' = Dv^{-1/2} H W De^{-1} H^T Dv^{-1/2} X。"""
        B, N, D = x.shape
        M = H.shape[-1]
        eps = 1e-8
        Dv_inv_sqrt = (H.sum(-1) + eps).pow(-0.5)  # (B, N)
        De_inv = 1.0 / (H.sum(-2) + eps)  # (B, M)
        x_norm = x * Dv_inv_sqrt.unsqueeze(-1)  # (B, N, D)
        E = torch.einsum('bnm,bnd->bmd', H, x_norm)  # (B, M, D)  node→hyperedge
        E = E * (self.hyperedge_weight.view(1, M, 1) * De_inv.unsqueeze(-1))  # W De^{-1}
        X = torch.einsum('bnm,bmd->bnd', H, E)  # (B, N, D)  hyperedge→node
        X = X * Dv_inv_sqrt.unsqueeze(-1)  # Dv^{-1/2}
        return X

    def _hypergraph_entropy(self, H):
        """行熵正则：鼓励每行稀疏（每个节点只属于少数超边），防塌缩。"""
        eps = 1e-8
        ent = -(H * torch.log(H + eps)).sum(-1).mean()  # 标量
        return self.hypergraph_entropy_lambda * ent

    def get_reg_loss(self):
        """返回熵正则项（无超图时返回 None）。"""
        return self.reg_loss

    def _make_random_adjacency(self):
        """生成固定的行随机邻接矩阵（apn_graph_type=random）。

        apn_graph_random_k > 0 时每行仅随机保留 k 条出边（不含自环），
        使随机图的稀疏度与学习得到的图可比；k = 0 时生成稠密随机图。
        该矩阵在训练全程冻结，仅用于对照实验。
        """
        seed = int(getattr(self.configs, 'apn_graph_random_seed', 2025))
        k = int(getattr(self.configs, 'apn_graph_random_k', 0))
        g = torch.Generator().manual_seed(seed)
        logits = torch.randn(self.N, self.N, generator=g)
        if k > 0:
            keep = torch.zeros(self.N, self.N, dtype=torch.bool)
            for i in range(self.N):
                cand = torch.tensor([j for j in range(self.N) if j != i], dtype=torch.long)
                perm = torch.randperm(cand.numel(), generator=g)[:min(k, cand.numel())]
                keep[i, cand[perm]] = True
            logits = logits.masked_fill(~keep, float('-inf'))
        return F.softmax(logits, dim=-1)

    def _build_adjacency(self, B):
        if self.graph_type in ('random', 'identity'):
            return self.A_fixed.unsqueeze(0).expand(B, -1, -1).contiguous()
        nv1 = self.nodevec1.unsqueeze(0).expand(B, -1, -1)
        nv2 = self.nodevec2.unsqueeze(0).expand(B, -1, -1)
        A = torch.matmul(nv1, nv2)
        A = F.softmax(F.relu(A), dim=-1)
        return A

    def _fuse(self, x_attn, x_gcn):
        if self.attn_fusion_type == 'gate':
            g = self.gate(torch.cat([x_attn, x_gcn], dim=-1))
            return g * x_attn + (1 - g) * x_gcn
        elif self.attn_fusion_type == 'add':
            return x_attn + x_gcn
        elif self.attn_fusion_type == 'concat':
            return self.fusion_linear(torch.cat([x_attn, x_gcn], dim=-1))
        else:
            return x_attn + x_gcn

    def forward(self, x):
        if not self.gnn_enable:
            return x

        B, N, D = x.shape
        A = self._build_adjacency(B)  # (B, N, N)
        self.last_adjacency = A.detach()

        # 超图关联矩阵（可学习 H）+ 熵正则
        H = None
        self.reg_loss = None
        if self.hypergraph_enable:
            H = self._build_hypergraph(B)  # (B, N, M)
            self.last_H = H.detach()
            self.reg_loss = self._hypergraph_entropy(H)

        x_current = x
        for layer_idx in range(self.gnn_layers):
            if self.gcn_enable:
                x_gcn = self.gconv[layer_idx](x_current.permute(0, 2, 1), [A]).permute(0, 2, 1)
            else:
                x_gcn = x_current  # 关闭图卷积：仅保留跳连（供"仅注意力"对照使用）

            # 超图分支（与两两图卷积并行，相加得到图分支总输出）
            if self.hypergraph_enable:
                x_hg = self._hypergraph_conv(x_current, H)  # (B, N, D)
                x_hg = self.hyper_proj(x_hg)
                x_graph = x_gcn + x_hg
            else:
                x_graph = x_gcn

            if self.has_attn and layer_idx < len(self.attn_layers):
                if self.gatv2_enable:
                    x_attn = self.attn_layers[layer_idx](x_current, A)
                else:
                    x_attn, _ = self.attn_layers[layer_idx](x_current, x_current, x_current)
                # 跳连消融：关闭图卷积时，x_graph 即恒等跳连源 x_current
                if (not self.gcn_enable) and self.skip_type != 'gate':
                    if self.skip_type == 'fixed':
                        x_combined = 0.5 * x_attn + 0.5 * x_current
                    else:  # none：不做插值，仅保留层归一化残差
                        x_combined = x_attn
                else:
                    x_combined = self._fuse(x_attn, x_graph)
            else:
                x_combined = x_graph

            if self.attn_residual:
                x_current = self.norm(x_current + x_combined)
            else:
                x_current = self.norm(x_combined)

        return x_current


class IMTS_SubModel_GNN(nn.Module):
    """TAPA-v6 时间骨干 + GNN 增强模块。"""
    def __init__(self, configs):
        super(IMTS_SubModel_GNN, self).__init__()
        self.configs = configs
        self.hid_dim = configs.d_model

        self.te_dim = configs.apn_te_dim
        self.N = configs.enc_in
        self.P = configs.apn_npatch
        self.n_layer = configs.apn_nlayer
        self.attn_heads = configs.apn_attn_heads

        self.dropout_rate = configs.dropout
        self.batch_size = None

        # gap 嵌入维度（tapa_gap_te_enable=0 时整体关闭 gap 编码，用于"去掉 gap TE"消融）
        self.gap_te_enable = bool(getattr(configs, 'tapa_gap_te_enable', 1))
        self.gap_te_dim = getattr(configs, 'tapa_gap_te_dim', 2)
        self._gap_dim_per_dir = (1 + max(self.gap_te_dim - 1, 1)) if self.gap_te_enable else 0
        self.total_te_dim = self.te_dim + 2 * self._gap_dim_per_dir

        # ---- 补充消融开关（默认 1，定稿计算图不变）----
        # 间隙密度修正（式 4.10，IPW）：置 0 时块内权重不做乘性修正。
        self.gap_density_enable = bool(getattr(configs, 'tapa_gap_density_enable', 1))
        # 状态演化解码（式 4.24）：置 0 时解码器直接使用 H_c，不做 Euler 演化。
        self.state_evolution_enable = bool(getattr(configs, 'tapa_state_evolution_enable', 1))

        # 时间嵌入（原始部分 + gap 部分）
        self.te_scale = nn.Linear(1, 1)
        self.te_periodic = nn.Linear(1, self.te_dim - 1)
        if self.gap_te_enable:
            self.te_gap_prev_scale = nn.Linear(1, 1)
            self.te_gap_prev_periodic = nn.Linear(1, max(self.gap_te_dim - 1, 1))
            self.te_gap_next_scale = nn.Linear(1, 1)
            self.te_gap_next_periodic = nn.Linear(1, max(self.gap_te_dim - 1, 1))
            for module in [self.te_gap_prev_scale, self.te_gap_next_scale,
                           self.te_gap_prev_periodic, self.te_gap_next_periodic]:
                nn.init.constant_(module.weight, 1.0)
                nn.init.zeros_(module.bias)

        self.patching = AttentionPatchAggregation(
            N=self.N, P=self.P, S=None, te_dim=self.total_te_dim,
            hid_dim=self.hid_dim, history=1.0, dropout_rate=self.dropout_rate,
            density_center_enable=getattr(self.configs, 'apn_density_center_enable', 1),
            gap_density_enable=self.gap_density_enable
        )
        self.patch_pos_enc = PositionalEncoding(self.hid_dim, max_len=self.P)
        self.var_queries = nn.Parameter(torch.randn(1, self.N, 1, self.hid_dim))
        self.aggregation_norm = nn.LayerNorm(self.hid_dim)

        self.gnn_layer = GNNEnhanceModule(configs)

        # 间隙感知解码器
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

    def LearnableTE(self, tt, gap_prev=None, gap_next=None):
        out1 = self.te_scale(tt)
        out2 = torch.sin(self.te_periodic(tt))
        te_base = torch.cat([out1, out2], -1)

        if self.gap_te_enable and gap_prev is not None and gap_next is not None:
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

    def _compute_gaps(self, t_flat, mask_flat):
        B_N, L_obs = t_flat.shape
        t_for_prev = t_flat.masked_fill(mask_flat < 0.5, float('-inf'))
        cummax_prev, _ = torch.cummax(t_for_prev, dim=-1)
        cummax_shifted = torch.cat([t_flat[:, :1], cummax_prev[:, :-1]], dim=-1)
        gap_prev_raw = t_flat - cummax_shifted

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

    def IMTS_Model_Logic(self, x_with_te, mask_stacked, time_features_stacked,
                         gap_prev_stacked=None, gap_next_stacked=None):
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
        h_final = self.gnn_layer(h_final)
        return h_final

    def forward(self, x: torch.Tensor, x_mark: torch.Tensor, x_mask: torch.Tensor,
                y_mark: torch.Tensor) -> torch.Tensor:
        B, L_obs, N_vars_from_X = x.shape
        self.batch_size = B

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

        # 间隙感知解码器（确定性预测时域）
        time_steps_to_predict = y_mark[:, :, [0]]
        L_pred = time_steps_to_predict.shape[1]
        seq_len = float(self.configs.seq_len)
        pred_len = float(self.configs.pred_len)
        history_frac = seq_len / (seq_len + pred_len)
        pred_frac = pred_len / (seq_len + pred_len)
        horizon = (time_steps_to_predict - history_frac).clamp(min=0.0)
        horizon_norm = horizon / max(pred_frac, 1e-8)

        if self.state_evolution_enable:
            state_delta = self.state_evolution(h_final)
            horizon_exp = self.gap_evolution_scale * horizon_norm.unsqueeze(1)
            state_delta_exp = state_delta.unsqueeze(-2)
            h_evolved = h_final.unsqueeze(-2) + state_delta_exp * horizon_exp  # (B, N, L_pred, hid_dim)
        else:
            # 消融：跳过 Euler 演化，把历史末端状态直接广播到各预测时刻。
            # state_evolution / gap_evolution_scale 仍保留（不参与前向），故参数量不变。
            h_evolved = h_final.unsqueeze(-2).expand(-1, -1, L_pred, -1)

        time_steps_to_predict_exp = time_steps_to_predict.view(B, 1, L_pred, 1).repeat(1, N_vars_from_X, 1, 1)
        te_pred = self.LearnableTE(time_steps_to_predict_exp)
        decoder_input = torch.cat([h_evolved, te_pred], dim=-1)
        outputs_raw = self.decoder(decoder_input)
        outputs = outputs_raw.squeeze(-1).permute(0, 2, 1)
        return outputs


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.configs = configs
        self.task_name = configs.task_name
        self.model = IMTS_SubModel_GNN(configs)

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

        # 计算损失（供 --loss ModelProvidedLoss 使用）：
        # loss = 掩码 MSE（与 loss_fns/MSE.py 一致）+ 超图熵正则（若启用）
        if true is not None:
            m = mask if mask is not None else torch.ones_like(true, device=true.device)
            residual = (pred - true) * m
            num_eval = m.sum()
            mse = (residual ** 2).sum() / (num_eval if num_eval > 0 else 1)
            reg = self.model.gnn_layer.get_reg_loss()
            out["loss"] = mse + reg if reg is not None else mse
        return out
