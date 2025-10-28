import math
from typing import Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from torch_geometric.nn import GCNConv, GATConv, TransformerConv, GINConv
from torch_geometric.nn import global_mean_pool, global_add_pool, global_max_pool
from torch_geometric.nn.dense.linear import Linear

from util import lorentz_expmap0, lorentz_logmap0, lorentz_recompute_time



# =========================
# Learnable curvature (globally shared)
# =========================
def _inverse_softplus(x: float) -> float:
    # softplus^{-1}(x) = log(exp(x) - 1)
    return math.log(math.expm1(x))

class CurvatureParam(nn.Module):
    """
    Learnable curvature c: c = clamp(softplus(raw_c), min_c, max_c)
    Pass this object instance to backbone and LoRA to share the same curvature.
    """
    def __init__(self, init_c: float = 1.0, min_c: float = 1e-4, max_c: float = 10.0, learnable: bool = True):
        super().__init__()
        raw_init = _inverse_softplus(init_c)
        self.raw_c = nn.Parameter(torch.tensor(raw_init, dtype=torch.float32), requires_grad=learnable)
        self.min_c = float(min_c)
        self.max_c = float(max_c)

    def get(self) -> Tensor:
        c = F.softplus(self.raw_c)
        c = torch.clamp(c, min=self.min_c, max=self.max_c)
        return c


# =========================
#  Hyperbolic LoRA (Lorentz)
# =========================
class HyperbolicLoRA(nn.Module):
    """
    Implement LoRA in Lorentz model:
      x (tangent space) --expmap0--> p -> A(spatial component) -> recompute time -> B -> recompute time --logmap0--> v
    Return increment in tangent space; upper layer decides how to fuse/reproject to H^d.
    """
    def __init__(self, in_features: int, out_features: int, r: int,
                 lora_alpha: float = 16.0, curv: Optional[CurvatureParam] = None):
        super().__init__()
        self.r = int(r)
        self.alpha = float(lora_alpha)
        self.curv = curv

        self.A = Linear(in_features, self.r, bias=False, weight_initializer='glorot')
        self.B = Linear(self.r, out_features, bias=False, weight_initializer='glorot')
        # Standard LoRA initialization: A ~ Kaiming, B ~ 0
        torch.nn.init.kaiming_normal_(self.A.weight)
        torch.nn.init.zeros_(self.B.weight)

    def forward(self, x: Tensor) -> Tensor:
        c = self.curv.get()
        p = lorentz_expmap0(x, c)         # [N, 1+d]
        s1 = self.A(p[:, 1:])
        p1 = lorentz_recompute_time(s1, c)
        s2 = self.B(p1[:, 1:])
        p2 = lorentz_recompute_time(s2, c)
        v  = lorentz_logmap0(p2, c)       # 切空间
        return (self.alpha / self.r) * v


# ===========================================
#  GATConv（线性投影里可注入 LoRA）
# ===========================================
class GATConv_lora(GATConv):
    """
    Inject LoRA into GAT's source/target linear projections:
      - hyperbolic=False: Euclidean Sequential LoRA (A; B)
      - hyperbolic=True: Use HyperbolicLoRA (returns tangent space increment)
    Other processes reuse parent class GATConv implementation.
    """
    def __init__(self, in_channels: int | Tuple[int, int], out_channels: int,
                 heads: int = 1, concat: bool = True, negative_slope: float = 0.2,
                 dropout: float = 0.0, add_self_loops: bool = True, edge_dim: int | None = None,
                 fill_value: float | Tensor | str = 'mean', bias: bool = True,
                 r: int = 32, hyperbolic: bool = False, lora_alpha: float = 16.0,
                 curv: Optional[CurvatureParam] = None, **kwargs):
        super().__init__(in_channels, out_channels, heads, concat, negative_slope, dropout,
                         add_self_loops, edge_dim, fill_value, bias, **kwargs)
        self.r = int(r)

        if isinstance(in_channels, int):
            if hyperbolic:
                self.lin_src = HyperbolicLoRA(in_channels, heads * out_channels, r, lora_alpha, curv)
                self.lin_dst = self.lin_src
            else:
                lin_a = Linear(in_channels, self.r, bias=False, weight_initializer='glorot')
                lin_b = Linear(self.r, heads * out_channels, bias=False, weight_initializer='glorot')
                torch.nn.init.kaiming_normal_(lin_a.weight)
                torch.nn.init.zeros_(lin_b.weight)
                self.lin_src = nn.Sequential(lin_a, lin_b)
                self.lin_dst = self.lin_src
        else:
            if hyperbolic:
                self.lin_src = HyperbolicLoRA(in_channels[0], heads * out_channels, r, lora_alpha, curv)
                self.lin_dst = HyperbolicLoRA(in_channels[1], heads * out_channels, r, lora_alpha, curv)
            else:
                lin_src_a = Linear(in_channels[0], self.r, bias=False, weight_initializer='glorot')
                lin_src_b = Linear(self.r, heads * out_channels, bias=False, weight_initializer='glorot')
                lin_dst_a = Linear(in_channels[1], self.r, bias=False, weight_initializer='glorot')
                lin_dst_b = Linear(self.r, heads * out_channels, bias=False, weight_initializer='glorot')
                for m in [lin_src_a, lin_dst_a]:
                    torch.nn.init.kaiming_normal_(m.weight)
                for m in [lin_src_b, lin_dst_b]:
                    torch.nn.init.zeros_(m.weight)
                self.lin_src = nn.Sequential(lin_src_a, lin_src_b)
                self.lin_dst = nn.Sequential(lin_dst_a, lin_dst_b)


# ======================================
#  任意 PyG 层的双曲包装：切空间→层→回 H^d
# ======================================
class HyperbolicWrapper(nn.Module):
    """
    Enable Euclidean PyG convolution/attention to work on H^d_c:
      p_l --logmap0--> v  --conv--> v' --act/drop--> expmap0 --> p_{l+1}
    """
    def __init__(self, conv_module: nn.Module, curv: CurvatureParam,
                 activation: str | None = 'relu', dropout: float = 0.0):
        super().__init__()
        self.conv = conv_module
        self.curv = curv
        self.act = getattr(F, activation) if isinstance(activation, str) and activation not in (None, 'none', 'identity') else None
        self.drop = nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()

    def forward(self, p: Tensor, edge_index: Tensor) -> Tensor:
        c = self.curv.get()
        v = lorentz_logmap0(p, c)
        v = self.conv(v, edge_index)
        if self.act is not None:
            v = self.act(v)
        v = self.drop(v)
        return lorentz_expmap0(v, c)


# =================
#  主干 (GNN)
# =================
def _act_name(a):
    return None if a in (None, 'none', 'identity') else a

class GNN(nn.Module):
    """
    - hyperbolic=False: Pure Euclidean backbone
    - hyperbolic=True: Tangent space computation per layer, then map back to H^d
    """
    def __init__(self, input_dim: int, out_dim: int, activation: str,
                 gnn_type: str = 'GAT', gnn_layer_num: int = 2,
                 hyperbolic: bool = False, curv: Optional[CurvatureParam] = None,
                 heads: int = 1, dropout: float = 0.0):
        super().__init__()
        self.hyperbolic = bool(hyperbolic)
        self.curv = curv
        self.L = int(gnn_layer_num)
        self.gnn_type = gnn_type
        self.heads = int(heads)
        act_name = _act_name(activation)

        self.conv = nn.ModuleList()
        dims = [input_dim] + [out_dim] * self.L

        for i in range(self.L):
            in_c, out_c = dims[i], dims[i+1]
            if gnn_type == 'GCN':
                base = GCNConv(in_c, out_c, add_self_loops=True, normalize=True)
            elif gnn_type == 'Transformer':
                base = TransformerConv(in_c, out_c, heads=self.heads, dropout=dropout)
            elif gnn_type == 'GIN':
                mlp = nn.Sequential(Linear(in_c, out_c), nn.ReLU(), Linear(out_c, out_c))
                base = GINConv(mlp, train_eps=True)
            else:
                base = GATConv(in_c, out_c, heads=self.heads, concat=False, dropout=dropout)

            if self.hyperbolic:
                self.conv.append(HyperbolicWrapper(base, curv=self.curv, activation=act_name, dropout=dropout))
            else:
                self.conv.append(base)

        self._eu_act = getattr(F, act_name) if (not self.hyperbolic and isinstance(act_name, str)) else None

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        if not self.hyperbolic:
            h = x
            for i in range(self.L - 1):
                h = self.conv[i](h, edge_index)
                if self._eu_act is not None:
                    h = self._eu_act(h)
            h = self.conv[-1](h, edge_index)
            return h  # 欧氏 (N, d)
        else:
            c = self.curv.get()
            p = lorentz_expmap0(x, c)
            for i in range(self.L):
                p = self.conv[i](p, edge_index)
            return p      # 超曲 (N, 1+d)

    def forward_graph(self, x: Tensor, edge_index: Tensor, batch: Tensor, pooling: str = 'mean') -> Tensor:
        """
        图级别前向传播: 节点嵌入 -> 池化 -> 图嵌入
        Args:
            x: 节点特征 (N, d)
            edge_index: 边索引 (2, E)
            batch: 节点到图的映射 (N,)
            pooling: 池化方式 'mean'/'sum'/'max'
        Returns:
            graph_emb: 欧氏 (num_graphs, out_dim) 或 双曲 (num_graphs, 1+out_dim)
        """
        if not self.hyperbolic:
            h = x
            for i in range(self.L - 1):
                h = self.conv[i](h, edge_index)
                if self._eu_act is not None:
                    h = self._eu_act(h)
            h = self.conv[-1](h, edge_index)
            if pooling == 'mean':
                return global_mean_pool(h, batch)
            elif pooling == 'sum':
                return global_add_pool(h, batch)
            else:
                return global_max_pool(h, batch)
        else:
            c = self.curv.get()
            p = lorentz_expmap0(x, c)
            for i in range(self.L):
                p = self.conv[i](p, edge_index)
            return self._hyperbolic_pool(p, batch, c, pooling)

    def _hyperbolic_pool(self, p: Tensor, batch: Tensor, c: Tensor, pooling: str) -> Tensor:
        """
        双曲池化: 切空间平均后映回流形
        Args:
            p: 双曲点 (N, 1+d)
            batch: 节点到图映射 (N,)
            c: 曲率
            pooling: 'mean'/'sum'/'max'
        Returns:
            (num_graphs, 1+d) 流形上的点
        """
        from torch_scatter import scatter
        v = lorentz_logmap0(p, c)
        if pooling == 'mean':
            v_pool = scatter(v, batch, dim=0, reduce='mean')
        elif pooling == 'sum':
            v_pool = scatter(v, batch, dim=0, reduce='sum')
        else:
            v_pool = scatter(v, batch, dim=0, reduce='max')
        return lorentz_expmap0(v_pool, c)


# =================
#  并联 LoRA
# =================
class GNNLoRA(nn.Module):
    """
    Parallel LoRA: Freeze backbone gnn (Euclidean or hyperbolic).
    If hyperbolic=True:
      - LoRA branches also work in H^d (tangent space computation within layers/back to H^d between layers)
      - Fusion in H^d: add spatial components + recompute time
      - Output defaults to tangent space (convenient for downstream loss)
    """
    def __init__(self, input_dim: int, out_dim: int, activation: str, gnn: GNN,
                 gnn_type: str = 'GAT', gnn_layer_num: int = 2,
                 r: int = 32, hyperbolic: bool = False, lora_alpha: float = 16.0,
                 curv: Optional[CurvatureParam] = None,
                 heads: int = 1, dropout: float = 0.0):
        super().__init__()
        self.gnn = gnn
        self.curv = curv
        self.hyperbolic = bool(hyperbolic)
        self.L = int(gnn_layer_num)
        self.gnn_type = gnn_type
        self.heads = int(heads)
        act_name = _act_name(activation)

        # LoRA 分支
        self.conv = nn.ModuleList()
        dims = [input_dim] + [out_dim] * self.L
        for i in range(self.L):
            in_c, out_c = dims[i], dims[i+1]
            if gnn_type == 'GCN':
                base = GCNConv(in_c, out_c, add_self_loops=True, normalize=True)
            elif gnn_type == 'Transformer':
                base = TransformerConv(in_c, out_c, heads=self.heads, dropout=dropout)
            elif gnn_type == 'GIN':
                mlp = nn.Sequential(Linear(in_c, out_c), nn.ReLU(), Linear(out_c, out_c))
                base = GINConv(mlp, train_eps=True)
            else:
                # Inject LoRA into GAT projections (Euclidean/hyperbolic wrapping handled by HyperbolicWrapper)
                base = GATConv_lora(in_c, out_c, heads=self.heads, concat=False, dropout=dropout,
                                    r=r, hyperbolic=False,  # Projection itself is Euclidean sequence; geometry outsourced to Wrapper
                                    lora_alpha=lora_alpha, curv=self.curv)
            if self.hyperbolic:
                self.conv.append(HyperbolicWrapper(base, curv=self.curv, activation=act_name, dropout=dropout))
            else:
                self.conv.append(base)

    def forward(self, x: Tensor, edge_index: Tensor, return_euclid: bool = True):
        # Backbone output
        main_out = self.gnn(x, edge_index)

        if not self.hyperbolic:
            # Euclidean parallel (consistent with your original implementation)
            h = x
            for i in range(self.L - 1):
                h = self.conv[i](h, edge_index)
            lora_out = self.conv[-1](h, edge_index)
            fused = main_out + lora_out
            return fused, main_out, lora_out

        # Hyperbolic parallel
        c = self.curv.get()
        p_lora = lorentz_expmap0(x, c)
        for i in range(self.L):
            p_lora = self.conv[i](p_lora, edge_index)

        p_main = main_out                 # (N, 1+d)
        s_fused = p_main[:, 1:] + p_lora[:, 1:]
        p_fused = lorentz_recompute_time(s_fused, c)

        if return_euclid:
            v_fused = lorentz_logmap0(p_fused, c)
            v_main  = lorentz_logmap0(p_main,  c)
            v_lora  = lorentz_logmap0(p_lora,  c)
            return v_fused, v_main, v_lora
        else:
            return p_fused, p_main, p_lora
