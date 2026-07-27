"""
----------------------------------------------------
@file: IonoDGNN.py
@author: Mert-chan
@date: 2026-02-12
@brief:Dynamic Graph Neural Network that models moving Ionospheric Piercing Points
----------------------------------------------------
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Tuple, List


class SpatialGraphAttention(nn.Module):
    """Multi-head attention with edge features."""

    def __init__(self, hidden_dim: int, edge_dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        assert hidden_dim % num_heads == 0

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)

        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        N = x.size(0)
        H = self.num_heads
        E = edge_index.shape[1] if edge_index.dim() > 1 else 0

        if E == 0:
            return x

        Q = self.q_proj(x).view(N, H, self.head_dim)
        K = self.k_proj(x).view(N, H, self.head_dim)
        V = self.v_proj(x).view(N, H, self.head_dim)

        edge_emb = self.edge_encoder(edge_attr).view(E, H, self.head_dim)
        src, dst = edge_index[0], edge_index[1]

        scores = (Q[dst] * K[src]).sum(dim=-1) * self.scale
        scores = scores + (Q[dst] * edge_emb).sum(dim=-1) * self.scale

        score_max = torch.full((N, H), float("-inf"), device=x.device, dtype=scores.dtype)
        dst_exp = dst.unsqueeze(1).expand(E, H)
        score_max.scatter_reduce_(0, dst_exp, scores, reduce="amax", include_self=False)
        score_max = score_max.masked_fill(score_max == float("-inf"), 0.0)
        scores = scores - score_max[dst]

        attn = torch.exp(scores)
        attn_sum = torch.zeros(N, H, device=x.device, dtype=attn.dtype)
        attn_sum.scatter_add_(0, dst_exp, attn)
        attn = self.dropout(attn / attn_sum[dst].clamp_min(1e-8))

        messages = (attn.unsqueeze(-1) * V[src]).view(E, H * self.head_dim)
        dst_flat = dst.unsqueeze(1).expand(E, H * self.head_dim)

        agg = torch.zeros(N, H * self.head_dim, device=x.device, dtype=x.dtype)
        agg.scatter_add_(0, dst_flat, messages)

        return self.norm(x + self.out_proj(agg))


class TemporalAttention(nn.Module):
    """Bidirectional self-attention over temporal dimension with sinusoidal positional encoding."""

    def __init__(self, hidden_dim: int, num_heads: int = 4, dropout: float = 0.1, max_len: int = 128):
        super().__init__()
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        
        # Sinusoidal positional encoding
        pe = torch.zeros(max_len, hidden_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, hidden_dim, 2, dtype=torch.float) * (-np.log(10000.0) / hidden_dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))  # [1, max_len, D]

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: [B, T, N, D]
            mask: [B, T, N] - True where valid
        """
        B, T, N, D = x.shape
        x = x.transpose(1, 2).reshape(B * N, T, D)
        
        x = x + self.pe[:, :T, :]

        if mask is not None:
            attn_mask = mask.transpose(1, 2).reshape(B * N, T)
            valid_nodes = attn_mask.any(dim=1)
            attn_mask = ~attn_mask
        else:
            valid_nodes = torch.ones(B * N, dtype=torch.bool, device=x.device)
            attn_mask = None

        out = torch.zeros_like(x)
        
        if valid_nodes.any():
            x_valid = x[valid_nodes]
            mask_valid = attn_mask[valid_nodes] if attn_mask is not None else None
            out_valid, _ = self.attn(x_valid, x_valid, x_valid, key_padding_mask=mask_valid)
            out[valid_nodes] = out_valid.to(out.dtype)
        
        out = out.reshape(B, N, T, D).transpose(1, 2)
        x_reshaped = x.reshape(B, N, T, D).transpose(1, 2)
        
        return self.norm(x_reshaped + self.dropout(out))


class IonoDGNN(nn.Module):
    def __init__(
        self,
        dims: Tuple[int, int, int],            # (node dim, edge dim, knownfeature dim)
        output: Tuple[int, int] = (24,2),      # (Output length, num of classes)   i.e (24 future steps, 2 classes [0,1]) 
        # Hyperparameters
        hidden: int = 64,
        dropout: float = 0.1,
        gnn_layers: Tuple[int, int] = (2 ,2),  # (history GNN layers, prediction GNN layers)
        num_heads: int = 4,                    # Num of attention heads, SpatialGraphAttention 
        temporal_heads: int = 8,               # Num of heads for tempora lattention
        
        # Experiment toggles
        history_module: Tuple[bool, bool, bool] = (True, True, True),  # (Encoder, GNN, TemporalAttn)
        prediction_module: Tuple[bool, bool, bool] = (True, True, True),   # (Encoder, GNN, TemporalAttn)

        # Hyperparameters

    ):
        super().__init__()
        # Hyperparameters
        node_dim, edge_dim, spacetime_dim = dims
        self.hidden = hidden
        self.output_length, self.numclass = output
        self.gnn_layers = gnn_layers
        
        # Experiment flags
        self.history_module = history_module
        self.prediction_module = prediction_module

        
        # Use history node encoder
        if self.history_module[0]:                      
            self.hist_encoder = nn.Sequential(
                nn.Linear(node_dim, hidden),
                nn.LayerNorm(hidden),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
        
        # Use history GNN
        if self.history_module[1]:                      
            self.hist_gnn = nn.ModuleList([
                SpatialGraphAttention(hidden, edge_dim, num_heads, dropout)
                for _ in range(gnn_layers[0])
            ])

        # Use history temporal attention
        if self.history_module[2]:                     
            self.hist_temp_attn = TemporalAttention(hidden, temporal_heads, dropout)
            
        # Use prediction node encoder
        if self.prediction_module[0]:                      
            self.pred_encoder = nn.Sequential(
                nn.Linear(spacetime_dim, hidden),
                nn.LayerNorm(hidden),
                nn.ReLU(),
                nn.Dropout(dropout)
            )

        # Use a fusion layer for fusing history info into prediction steps
        self.pred_fuse = nn.Sequential(              
            nn.Linear(hidden * 2, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU()
        )
        
        # Use prediction temporal attention
        if self.prediction_module[2]:
            self.pred_temp_attn = TemporalAttention(hidden, temporal_heads, dropout)

        # Use prediction GNN
        if self.prediction_module[1]:                
            self.pred_gnn = nn.ModuleList([
                SpatialGraphAttention(hidden, edge_dim, num_heads, dropout)
                for _ in range(gnn_layers[1])
            ])
            
        # Classification head
        self.classhead = nn.Sequential(         
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, self.numclass)             
        )
        
    def forward(
        self,
        V_hist: torch.Tensor,                 # [B, T_in,  N_max, V_f]
        E_hist: torch.Tensor,                 # T_in  × (edge_index, edge_attr)
        M_hist: torch.Tensor,                 # [B, T_in, N_max]
        V_pred: torch.Tensor,                  # [B, T_out, N_max, F_eph]
        E_pred: torch.Tensor,                 # T_out × (edge_index, edge_attr)
        M_pred: torch.Tensor,                 # [B, T_out, N_max]
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        B, T_in, N, D = V_hist.shape
        T_out = M_pred.size(1)
        
        # History Module
        # ==========================================================
        if any(self.history_module):
            if self.history_module[0]:      # History encoding
                x_flat = V_hist.reshape(-1, D)
                mask_flat = M_hist.reshape(-1)
                h_flat = torch.zeros(x_flat.size(0), self.hidden, device=V_hist.device, dtype=V_hist.dtype)
                h_flat[mask_flat] = self.hist_encoder(x_flat[mask_flat])
                h_hist = h_flat.view(B, T_in, N, self.hidden)
            else:
                h_hist = V_hist.new_zeros(B, T_in, N, self.hidden)
                
            if self.history_module[1]:             # History GNN 
                for t in range(T_in):
                    edge_index_t, edge_attr_t = E_hist[t]
                    h_t = h_hist[:, t].reshape(B * N, self.hidden)
                    for layer in self.hist_gnn:
                        h_t = layer(h_t, edge_index_t, edge_attr_t)
                    h_hist[:, t] = h_t.view(B, N, self.hidden)
            
            if self.history_module[2]:            # History temporal attention
                h_hist = self.hist_temp_attn(h_hist, M_hist)
                
            if any(self.prediction_module):
                h_hist = h_hist[:,-1]  # Last step only, [B, N, hidden]
                pass
            # else: history-only or pool disabled ; keep [B, T_in, N, hidden]
                
        else: # No history processing
            h_hist = V_hist.new_zeros(B, N, self.hidden)
        # ======================================================================
        
        
        # Prediction Module
        # ======================================================================
        
        if any(self.prediction_module):        # Prediction processing
            D_pred = V_pred.size(-1)
            h_pred_list = []
            for t in range(T_out):
                mask_t = M_pred[:, t].reshape(B * N)

                # Prediction encoding (same pattern as history encoding)
                if self.prediction_module[0]:
                    st_flat = V_pred[:, t].reshape(B * N, D_pred)
                    st_emb = torch.zeros(B * N, self.hidden, device=V_hist.device, dtype=V_hist.dtype)
                    if mask_t.any():
                        st_emb[mask_t] = self.pred_encoder(st_flat[mask_t])
                else:
                    st_emb = torch.zeros(B * N, self.hidden, device=V_hist.device, dtype=V_hist.dtype)
                
                # Fuse history + prediction
                h_t = torch.zeros(B * N, self.hidden, device=V_hist.device, dtype=V_hist.dtype)
                if mask_t.any():
                    h_hist_flat = h_hist.reshape(B * N, self.hidden)
                    h_t[mask_t] = self.pred_fuse(
                        torch.cat([h_hist_flat[mask_t], st_emb[mask_t]], dim=-1)
                    )
                
                # Prediction GNN
                if self.prediction_module[1]:
                    edge_index_t, edge_attr_t = E_pred[t]
                    for layer in self.pred_gnn:
                        h_t = layer(h_t, edge_index_t, edge_attr_t)
                
                h_pred_list.append(h_t.view(B, 1, N, self.hidden))
            
            h_pred = torch.cat(h_pred_list, dim=1)              # [B, T_out, N, hidden]

            # Prediction temporal attention
            if self.prediction_module[2]:
                h_pred = self.pred_temp_attn(h_pred, M_pred)
            
            logits = self.classhead(h_pred)                       # [B, T_out, N, numclass]
            probs = torch.softmax(logits, dim=-1)
                
        else: # No prediction module: classify directly from history
            if h_hist.dim() == 4:                                   # [B, T_in, N, hidden]
                assert h_hist.size(1) == T_out, (
                    f"History-only mode without pooling requires T_in == T_out, "
                    f"got T_in={h_hist.size(1)}, T_out={T_out}"
                )
                logits = self.classhead(h_hist)                     # [B, T_in==T_out, N, numclass]
            else:                                                   # [B, N, hidden], pooled
                h_out = h_hist.unsqueeze(1).expand(B, T_out, N, self.hidden)
                logits = self.classhead(h_out)                      # [B, T_out, N, numclass]
            probs = torch.softmax(logits, dim=-1)
        
        return logits, probs