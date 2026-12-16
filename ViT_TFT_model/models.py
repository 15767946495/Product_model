import os
os.environ.setdefault("HF_HOME", "/data/raid0/hqx/.cache/huggingface")

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint
from copy import deepcopy
import math
from typing import Any, Dict, List, Tuple, Optional


AG_DATE_PAIRS = [
    (4, 1), (5, 1), (6, 1), (7, 1), (8, 1), (9, 1),
]
RS_VARIABLE_NAME = "remote_sensing"

def _broadcast_rs_forward(
    rs_encoded: torch.Tensor,
    month_ids: torch.Tensor,
    day_ids: torch.Tensor,
    ag_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Forward-fill the latest available RS observation onto the weather dates."""
    B, G, N_rs, H = rs_encoded.shape
    if ag_mask.shape != (B, N_rs):
        raise ValueError(f"ag_mask shape {ag_mask.shape} != {(B, N_rs)}")
    if N_rs != len(AG_DATE_PAIRS):
        raise ValueError(f"expected {len(AG_DATE_PAIRS)} RS dates, got {N_rs}")
    T = month_ids.shape[1]
    rs_days = torch.tensor(
        [month * 32 + day for month, day in AG_DATE_PAIRS],
        device=rs_encoded.device,
        dtype=torch.long,
    )
    weather_days = month_ids.to(rs_encoded.device).long() * 32 + day_ids.to(
        rs_encoded.device
    ).long()
    eligible = (
        ag_mask.to(device=rs_encoded.device, dtype=torch.bool)[:, None, :]
        & (rs_days[None, None, :] <= weather_days[:, :, None])
    )
    rs_indices = torch.arange(N_rs, device=rs_encoded.device).view(1, 1, N_rs)
    latest = torch.where(eligible, rs_indices, torch.zeros_like(rs_indices))
    latest = latest.max(dim=-1).values
    has_value = eligible.any(dim=-1)
    gathered = torch.gather(
        rs_encoded,
        dim=2,
        index=latest[:, None, :, None].expand(B, G, T, H),
    )
    rs_by_time = gathered * has_value[:, None, :, None].to(rs_encoded.dtype)
    rs_mask = has_value[:, :, None].expand(B, T, G)
    return rs_by_time, rs_mask


def _build_interleaved_layout(
    month_ids: torch.Tensor,
    day_ids: torch.Tensor,
    seq_lens: torch.Tensor,
    grid_mask: torch.Tensor,
    ag_mask: Optional[torch.Tensor],
    ag_dates: List[Tuple[int, int]],
) -> Dict[str, torch.Tensor]:
    """构造按日期分组的天气/遥感 token 布局，并在 batch 维度补齐。"""
    B, T = month_ids.shape
    G = grid_mask.shape[1]
    device = month_ids.device
    seq_lens = seq_lens.to(device=device, dtype=torch.long).clamp(0, T)
    grid_mask = grid_mask.to(device=device, dtype=torch.bool)
    if ag_mask is None:
        ag_mask = torch.ones(B, len(ag_dates), device=device, dtype=torch.bool)
    else:
        ag_mask = ag_mask.to(device=device, dtype=torch.bool)

    rows = []
    max_tokens = 0
    for b in range(B):
        row = []
        valid_t = int(seq_lens[b].item())
        valid_grids = torch.nonzero(grid_mask[b], as_tuple=False).flatten().tolist()
        available_rs = {
            date: i for i, date in enumerate(ag_dates)
            if i < ag_mask.shape[1] and bool(ag_mask[b, i])
        }
        for t in range(valid_t):
            date = (int(month_ids[b, t].item()), int(day_ids[b, t].item()))
            rs_i = available_rs.get(date)
            for g in valid_grids:
                row.append((t, g, -1))
                if rs_i is not None:
                    row.append((t, g, rs_i))
        rows.append(row)
        max_tokens = max(max_tokens, len(row))

    weather_positions = torch.full((B, T, G), -1, device=device, dtype=torch.long)
    pad_mask = torch.zeros(B, max_tokens, device=device, dtype=torch.bool)
    block_boundaries = torch.zeros(B, max_tokens, device=device, dtype=torch.bool)
    token_time_indices = torch.zeros(B, max_tokens, device=device, dtype=torch.long)
    weather_time_indices = torch.full((B, max_tokens), -1, device=device, dtype=torch.long)
    rs_grid_indices = torch.full((B, max_tokens), -1, device=device, dtype=torch.long)
    rs_date_indices = torch.full((B, max_tokens), -1, device=device, dtype=torch.long)

    for b, row in enumerate(rows):
        previous_date = None
        for pos, (t, grid, rs_i) in enumerate(row):
            date = (int(month_ids[b, t].item()), int(day_ids[b, t].item()))
            pad_mask[b, pos] = True
            block_boundaries[b, pos] = date != previous_date
            previous_date = date
            token_time_indices[b, pos] = t
            rs_grid_indices[b, pos] = grid
            rs_date_indices[b, pos] = rs_i
            if rs_i < 0:
                weather_positions[b, t, grid] = pos
                weather_time_indices[b, pos] = t

    return {
        "pad_mask": pad_mask,
        "block_boundaries": block_boundaries,
        "weather_positions": weather_positions,
        "token_time_indices": token_time_indices,
        "weather_time_indices": weather_time_indices,
        "rs_grid_indices": rs_grid_indices,
        "rs_date_indices": rs_date_indices,
    }


class GatedLinearUnit(nn.Module):
    """门控线性单元"""
    def __init__(self, input_size: int, hidden_size: int = None, dropout: float = 0.3):
        super().__init__()
        self.dropout = nn.Dropout(dropout) if dropout is not None else None
        self.hidden_size = hidden_size or input_size
        self.fc = nn.Linear(input_size, self.hidden_size * 2)
        self.init_weights()

    def init_weights(self):
        for n, p in self.named_parameters():
            if "bias" in n:
                torch.nn.init.zeros_(p)
            elif "fc" in n:
                torch.nn.init.xavier_uniform_(p)

    def forward(self, x):
        if self.dropout is not None:
            x = self.dropout(x)
        x = self.fc(x)
        x = F.glu(x, dim=-1)
        return x


class GateAddNorm(nn.Module):
    """主路 x 先经 GLU，再与 skip 残差相加后 LayerNorm（非单纯 x+skip）。"""
    def __init__(
        self,
        input_size: int,
        skip_size: int = None,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.input_size = input_size
        self.skip_size = skip_size or input_size

        if self.input_size != self.skip_size:
            self.resample = nn.Linear(self.skip_size, self.input_size)
        self.glu = GatedLinearUnit(
            input_size=self.input_size,
            hidden_size=self.input_size,
            dropout=dropout,
        )
        self.norm = nn.LayerNorm(self.input_size)

    def forward(self, x: torch.Tensor, skip: torch.Tensor):
        gated = self.glu(x)
        if self.input_size != self.skip_size:
            skip = self.resample(skip)
        return self.norm(gated + skip)


class GatedResidualNetwork(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        dropout: float = 0.1,
        context_size: int = None,
        residual: bool = True,
    ):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.context_size = context_size
        self.hidden_size = hidden_size
        self.dropout = dropout
        self.residual = residual

        # 主路径
        self.fc1 = nn.Linear(self.input_size, self.hidden_size)
        self.elu = nn.ELU()
        if self.context_size is not None:
            self.context = nn.Linear(self.context_size, self.hidden_size, bias=False)
        self.fc2 = nn.Linear(self.hidden_size, self.output_size)

        self.glu = GatedLinearUnit(
            input_size=self.output_size,
            hidden_size=self.output_size,
            dropout=dropout
        )
        # 层归一化前置，稳定梯度
        self.norm = nn.LayerNorm(self.output_size)
        # 维度适配
        if self.input_size != self.output_size:
            self.skip_proj = nn.Linear(input_size, output_size)
        else:
            self.skip_proj = nn.Identity()

        self.init_weights()

    def init_weights(self):
        for n, p in self.named_parameters():
            if "bias" in n:
                nn.init.zeros_(p)
            elif "fc" in n or "context" in n:
                nn.init.xavier_uniform_(p, gain=1.0)

    def forward(self, x, context=None, skip=None):
        # 残差分支
        skip = self.skip_proj(x if skip is None else skip)
        # 主路径
        x = self.fc1(x)
        if context is not None:
            x = x + self.context(context)
        x = self.elu(x)
        x = self.fc2(x)
        x = self.glu(x)
        x = self.norm(x + skip if self.residual else x)
        return x


class VariableSelectionNetwork(nn.Module):
    def __init__(
        self,
        input_sizes: Dict[str, int],
        hidden_size: int,
        dropout: float = 0.1,
        context_size: int = None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.input_sizes = input_sizes
        self.dropout = dropout
        self.context_size = context_size
        self.num_inputs = len(input_sizes)
        self.var_names = list(input_sizes.keys())

        self.total_input_size = sum(input_sizes.values())
        self.flattened_grn = GatedResidualNetwork(
            self.total_input_size, self.hidden_size,
            self.num_inputs, self.dropout, self.context_size
        )

        self.softmax = nn.Softmax(dim=-1)

        self.single_var_grns = nn.ModuleDict()
        for name, size in input_sizes.items():
            self.single_var_grns[name] = GatedResidualNetwork(
                size, self.hidden_size, self.hidden_size, self.dropout
            )

    def forward(
        self,
        x: Dict[str, torch.Tensor],
        seq_lens: torch.Tensor,
        context: torch.Tensor = None,
    ):
        var_outputs = []
        weight_inputs = []
        for name in self.var_names:
            tensor = x[name]
            encoded = self.single_var_grns[name](tensor)
            var_outputs.append(encoded)
            weight_inputs.append(tensor)
        var_outputs = torch.stack(var_outputs, dim=-1)
        flat_embedding = torch.cat(weight_inputs, dim=-1)
        sparse_weights_logits = self.flattened_grn(flat_embedding, context)
        sparse_weights = self.softmax(sparse_weights_logits)
        max_seq_len = sparse_weights.size(1)
        positions = torch.arange(0, max_seq_len, device=sparse_weights.device).unsqueeze(0)
        time_step_mask = (positions < seq_lens.unsqueeze(1)).float()
        sparse_weights = sparse_weights * time_step_mask.unsqueeze(-1)
        sparse_weights = sparse_weights.unsqueeze(-2)
        outputs = (var_outputs * sparse_weights).sum(dim=-1)
        return outputs, sparse_weights


class CausalScaledDotProductAttention(nn.Module):
    """标准多头因果缩放点积注意力：每个头独立 Q/K/V，拼接各头上下文后经 W_o 输出。"""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 2,
        dropout: float = 0.1,
        mask_bias: float = -1e6,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        if self.hidden_size % self.num_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) 须能被 num_heads ({self.num_heads}) 整除"
            )
        self.head_dim = self.hidden_size // self.num_heads
        self.mask_bias = mask_bias
        self.W_q = nn.Linear(self.hidden_size, self.hidden_size)
        self.W_k = nn.Linear(self.hidden_size, self.hidden_size)
        self.W_v = nn.Linear(self.hidden_size, self.hidden_size)
        self.W_o = nn.Linear(self.hidden_size, self.hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.softmax = nn.Softmax(dim=-1)
        self._init_weights()

    def _init_weights(self):
        for m in (self.W_q, self.W_k, self.W_v, self.W_o):
            nn.init.xavier_uniform_(m.weight, gain=1.0)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def _causal_mask(self, t: int, device: torch.device) -> torch.Tensor:
        """(t, t) bool，True 表示该 (i,j) 应被屏蔽（不可 attend）。"""
        j_idx = torch.arange(t, device=device).unsqueeze(0)
        i_idx = torch.arange(t, device=device).unsqueeze(1)
        return j_idx > i_idx

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        # (B, T, hidden) -> (B, num_heads, T, head_dim)
        B, T, _ = x.shape
        return x.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        pad_mask: Optional[torch.Tensor] = None,
        block_boundaries: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        q = self._split_heads(self.W_q(x))
        k = self._split_heads(self.W_k(x))
        v = self._split_heads(self.W_v(x))

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(
            float(self.head_dim)
        )

        if block_boundaries is not None:
            # block-causal mask: 同组内全可见，前面的组可见
            # block_boundaries[i]=1 表示位置 i 是新 group 的开始
            group_id = torch.cumsum(block_boundaries, dim=1)  # (B, T)
            same_group = group_id.unsqueeze(-1) == group_id.unsqueeze(-2)  # (B, T, T)
            earlier_group = group_id.unsqueeze(-1) >= group_id.unsqueeze(-2)
            allowed = same_group | earlier_group
            attn_scores = attn_scores.masked_fill(
                ~allowed.view(B, 1, T, T), self.mask_bias
            )
        else:
            causal = self._causal_mask(T, attn_scores.device)
            attn_scores = attn_scores.masked_fill(
                causal.view(1, 1, T, T), self.mask_bias
            )

        if pad_mask is not None:
            valid = pad_mask.to(device=attn_scores.device, dtype=torch.bool)
            attn_scores = attn_scores.masked_fill(
                ~valid.view(B, 1, T, 1), self.mask_bias
            )
            attn_scores = attn_scores.masked_fill(
                ~valid.view(B, 1, 1, T), self.mask_bias
            )
            attn_weights = self.softmax(attn_scores)
            attn_weights = attn_weights * valid.view(B, 1, T, 1).float()
        elif mask is not None:
            positions = torch.arange(0, T, device=mask.device, dtype=torch.int32).unsqueeze(0)
            seq_mask = positions < mask.unsqueeze(1)
            attn_scores = attn_scores.masked_fill(
                ~seq_mask.view(B, 1, 1, T), self.mask_bias
            )
            attn_weights = self.softmax(attn_scores)
            attn_weights = attn_weights * seq_mask.view(B, 1, T, 1).float()
        else:
            attn_weights = self.softmax(attn_scores)

        attn_weights = self.dropout(attn_weights)
        # 标准多头因果注意力：每个头各自对 value 加权，再拼接所有头。
        ctx = torch.matmul(attn_weights, v)  # (B, H, T, head_dim)
        ctx = ctx.transpose(1, 2).contiguous().view(B, T, self.hidden_size)
        out = self.W_o(ctx)
        if pad_mask is not None:
            out = out * pad_mask.to(device=out.device, dtype=out.dtype).unsqueeze(-1)
        # 返回头维平均的注意力矩阵仅供诊断/可视化，不参与输出计算。
        attn_avg = attn_weights.mean(dim=1)
        return out, attn_avg


class SoilStaticEncoder(nn.Module):
    """县级连续土壤特征(7 维,不分桶)→ Linear 映射 → 四路 GRN 上下文(c_s,c_e,c_c,c_h)。

    土壤为静态特征,仅作为上下文注入时序 VSN / LSTM / 注意力,
    不参与网格注意力计算。
    """

    def __init__(
        self,
        soil_dim: int,
        hidden_size: int,
        dropout: float,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.soil_dim = int(soil_dim)
        if self.soil_dim == 0:
            # 模态消融（真移除）：不建立静态支路的任何参数，四个上下文恒为零向量。
            return
        self.variable_grns = nn.ModuleList([
            nn.Linear(1, hidden_size) for _ in range(self.soil_dim)
        ])
        self.selection_grn = GatedResidualNetwork(
            self.soil_dim * hidden_size,
            hidden_size,
            self.soil_dim,
            dropout,
        )
        self.softmax = nn.Softmax(dim=-1)
        self.grn_cs = GatedResidualNetwork(
            hidden_size, hidden_size, hidden_size, dropout
        )
        self.grn_ce = GatedResidualNetwork(
            hidden_size, hidden_size, hidden_size, dropout
        )
        self.grn_cc = GatedResidualNetwork(
            hidden_size, hidden_size, hidden_size, dropout
        )
        self.grn_ch = GatedResidualNetwork(
            hidden_size, hidden_size, hidden_size, dropout
        )

    def forward(
        self, soil_feats: torch.Tensor, return_weights: bool = False
    ) -> Tuple[torch.Tensor, ...]:
        # soil_feats: (B, soil_dim) 已 z-score 标准化
        if self.soil_dim == 0:
            z = soil_feats.new_zeros(soil_feats.shape[0], self.hidden_size)
            if return_weights:
                return z, z, z, z, soil_feats.new_zeros(soil_feats.shape[0], 0)
            return z, z, z, z
        if soil_feats.shape[-1] != self.soil_dim:
            raise ValueError(
                f"soil_feats must have last dimension {self.soil_dim}"
            )
        variables = [
            F.elu(layer(soil_feats[..., index:index + 1]))
            for index, layer in enumerate(self.variable_grns)
        ]
        encoded = torch.stack(variables, dim=-2)  # (B, soil_dim, H)
        weights = self.softmax(
            self.selection_grn(encoded.reshape(soil_feats.shape[0], -1))
        )
        h = (encoded * weights.unsqueeze(-1)).sum(dim=-2)
        c_s = self.grn_cs(h)
        c_e = self.grn_ce(h)
        c_c = self.grn_cc(h)
        c_h = self.grn_ch(h)
        if return_weights:
            return c_s, c_e, c_c, c_h, weights
        return c_s, c_e, c_c, c_h


class LSTMEncoder(nn.Module):
    """TFT的LSTM编码器（适配变长时序输入）"""
    def __init__(
        self,
        input_size: int,       # 动态时序特征维度（d_dynamic）
        hidden_size: int,      # LSTM隐藏层维度
        num_layers: int = 1,
        dropout: float = 0.3,
        bidirectional: bool = False,
        have_context: bool = True
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.have_context = have_context
        self.num_directions = 2 if bidirectional else 1

        # LSTM层（支持变长序列）
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
        )
        # LSTM 输出 + 原始输入：GateAddNorm 内已对主路做 GLU 再残差
        self.gate_add_norm = GateAddNorm(
            input_size=hidden_size * self.num_directions,
            skip_size=input_size,
            dropout=dropout,
        )

        self.output_dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        seq_lens: torch.Tensor,
        c_c: torch.Tensor = None,
        c_h: torch.Tensor = None,
        valid_mask: Optional[torch.Tensor] = None,
    ):
        """
        Args:
            x: (batch_size, max_seq_len, input_size) 动态时序特征（补零后的变长序列）
            seq_lens: (batch_size,) 每个样本的实际时序长度（必传）
        Returns:
            lstm_feat: (batch_size, max_seq_len, hidden_size * num_directions) LSTM编码特征
            last_hidden: (batch_size, hidden_size * num_directions) 最后时间步特征（经 GateAddNorm）
            enc_h_last: (batch_size, hidden_size) GateAddNorm 之前、末层 LSTM 输出在「有效序列最后一步」的 hidden（供解码器初态）
            enc_c_last: (batch_size, hidden_size) 同上时刻的 cell；逐步 c 未展开时 pack 路径用 c_n[-1] 反序（与末个有效步一致）
        """
        B = x.shape[0]
        h0 = c_h.unsqueeze(0).repeat(self.num_layers * self.num_directions, 1, 1)
        c0 = c_c.unsqueeze(0).repeat(self.num_layers * self.num_directions, 1, 1)

        if valid_mask is not None:
            valid_mask = valid_mask.to(device=x.device, dtype=torch.bool)
            if valid_mask.shape != x.shape[:2]:
                raise ValueError(f"valid_mask shape {valid_mask.shape} != {x.shape[:2]}")
            outputs = []
            h_state, c_state = h0, c0
            for time_index in range(x.shape[1]):
                step_out, (next_h, next_c) = self.lstm(
                    x[:, time_index:time_index + 1], (h_state, c_state)
                )
                step_valid = valid_mask[:, time_index].view(1, B, 1)
                h_state = torch.where(step_valid, next_h, h_state)
                c_state = torch.where(step_valid, next_c, c_state)
                outputs.append(step_out[:, 0] * step_valid.squeeze(0).to(step_out.dtype))
            lstm_out = torch.stack(outputs, dim=1)
            batch_idx = torch.arange(B, device=x.device)
            positions = torch.arange(x.shape[1], device=x.device).expand_as(valid_mask)
            last_idx = positions.masked_fill(~valid_mask, -1).max(dim=1).values
            sample_valid = last_idx >= 0
            last_idx = last_idx.clamp_min(0)
            enc_h_last = lstm_out[batch_idx, last_idx, :]
            enc_c_last = c_state[-1]
            x_orig = x
            lstm_feat = self.gate_add_norm(lstm_out, x_orig)
            lstm_feat = lstm_feat * valid_mask.unsqueeze(-1).to(lstm_feat.dtype)
            last_hidden = lstm_feat[batch_idx, last_idx, :]
            sample_valid_float = sample_valid.unsqueeze(-1).to(lstm_feat.dtype)
            last_hidden = last_hidden * sample_valid_float
            enc_h_last = enc_h_last * sample_valid_float
            enc_c_last = enc_c_last * sample_valid_float
            return lstm_feat, last_hidden, enc_h_last, enc_c_last

        seq_lens_cpu = seq_lens.cpu().tolist()
        seq_lens_sorted, idx = torch.sort(
            torch.tensor(seq_lens_cpu, device=x.device), descending=True
        )
        idx = idx.long()
        x_sorted = x[idx]
        h0 = h0[:, idx, :]
        c0 = c0[:, idx, :]

        x_packed = nn.utils.rnn.pack_padded_sequence(
            x_sorted,
            seq_lens_sorted.cpu().tolist(),
            batch_first=True,
            enforce_sorted=True,
        )
        lstm_out_packed, (h_n, c_n) = self.lstm(x_packed, (h0, c0))
        lstm_out, _ = nn.utils.rnn.pad_packed_sequence(
            lstm_out_packed, batch_first=True, total_length=x.size(1)
        )

        idx_rev = torch.argsort(idx)
        lstm_out_orig = lstm_out[idx_rev]
        dev_e = lstm_out_orig.device
        batch_idx_e = torch.arange(B, device=dev_e)
        last_idx_e = (seq_lens.to(device=dev_e) - 1).clamp(min=0).long()
        enc_h_last = lstm_out_orig[batch_idx_e, last_idx_e, :]
        enc_c_last = c_n[-1][idx_rev]

        x_orig = x_sorted[idx_rev]
        lstm_feat = self.gate_add_norm(lstm_out_orig, x_orig)
        Bsz, Tlen, _ = lstm_feat.shape
        t_ar = torch.arange(
            Tlen, device=lstm_feat.device, dtype=torch.long
        ).unsqueeze(0).expand(Bsz, Tlen)
        sl_orig = seq_lens.to(device=lstm_feat.device).unsqueeze(1)
        ok_t = t_ar < sl_orig
        lstm_feat = lstm_feat * ok_t.unsqueeze(-1).to(dtype=lstm_feat.dtype)

        batch_idx = torch.arange(B, device=lstm_feat.device)
        last_idx = (seq_lens.to(device=lstm_feat.device) - 1).clamp(min=0).long()
        last_hidden = lstm_feat[batch_idx, last_idx, :]

        return lstm_feat, last_hidden, enc_h_last, enc_c_last


class SpatialAttentionAggregator(nn.Module):
    """WeatherFormer pooling with a county CLS query and positional Q/K/V inputs."""

    def __init__(
        self,
        hidden_size: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        if hidden_size % 4 != 0:
            raise ValueError("WeatherFormer position encoding requires hidden_size divisible by 4")
        self.cls_token = nn.Parameter(torch.zeros(self.hidden_size))
        self.W_q = nn.Linear(self.hidden_size, self.hidden_size)
        self.W_k = nn.Linear(self.hidden_size, self.hidden_size)
        self.W_v = nn.Linear(self.hidden_size, self.hidden_size)
        self.norm = nn.LayerNorm(self.hidden_size)
        self.scale = math.sqrt(float(self.hidden_size))
        self.dropout = nn.Dropout(dropout)
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.cls_token, mean=0.0, std=0.02)
        for m in (self.W_q, self.W_k, self.W_v):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def _st_pe(self, coords: torch.Tensor, t_idx: torch.Tensor) -> torch.Tensor:
        """WeatherFormer four-slot encoding, shape (B,G,T,H)."""
        d = self.hidden_size
        nf = d // 4
        i = torch.arange(nf, device=coords.device, dtype=coords.dtype)
        freq = (10000.0 ** (-4.0 * i / d)).view(1, 1, 1, nf)
        t_idx = t_idx.to(device=coords.device, dtype=coords.dtype)
        if t_idx.ndim == 1:
            t = t_idx.view(1, 1, -1, 1)
        else:
            t = t_idx[:, None, :, None]
        # coords 已在 dataset_adapter 中按固定比例缩放（经度、纬度均除以 180），
        # 这里直接作为位置编码的相位输入，不再做角度到弧度的转换。
        lat = coords[..., 0:1][:, :, None, :]
        lon = coords[..., 1:2][:, :, None, :]
        pe = torch.zeros(
            coords.shape[0], coords.shape[1], t_idx.shape[-1], d,
            device=coords.device, dtype=coords.dtype,
        )
        pe[..., 0::4] = torch.sin(t * freq)
        pe[..., 1::4] = torch.cos(t * freq)
        pe[..., 2::4] = torch.sin(lat * freq)
        pe[..., 3::4] = torch.cos(lon * freq)
        return pe

    @staticmethod
    def _cls_coords(coords: torch.Tensor, grid_mask: torch.Tensor) -> torch.Tensor:
        """Return the masked mean grid center for each county, shape (B,2)."""
        valid = grid_mask.to(dtype=coords.dtype).unsqueeze(-1)
        denom = valid.sum(dim=1).clamp_min(1.0)
        return (coords * valid).sum(dim=1) / denom

    def forward(
        self,
        tokens: torch.Tensor,
        coords: torch.Tensor,
        grid_mask: torch.Tensor,
    ) -> torch.Tensor:
        out, _ = self.forward_weights(tokens, coords, grid_mask)
        return out

    def forward_weights(
        self,
        tokens: torch.Tensor,
        coords: torch.Tensor,
        grid_mask: torch.Tensor,
        token_mask: Optional[torch.Tensor] = None,
        time_indices: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pool flattened per-time weather/RS tokens with a county CLS query."""
        # tokens: (B, T, K, H), coords: (B, K, 2)
        B, T, K, H = tokens.shape
        if coords.shape != (B, K, 2):
            raise ValueError(f"coords shape {coords.shape} != {(B, K, 2)}")
        if token_mask is None:
            key_valid = grid_mask.unsqueeze(1).expand(B, T, -1)
            if key_valid.shape[-1] != K:
                raise ValueError(f"grid_mask must have {K} entries when token_mask is omitted")
            cls_coords_input = coords
            cls_grid_mask = grid_mask
        else:
            key_valid = token_mask.to(device=tokens.device, dtype=torch.bool)
            if key_valid.shape != (B, T, K):
                raise ValueError(f"token_mask shape {key_valid.shape} != {(B, T, K)}")
            if grid_mask.shape[1] == K:
                cls_coords_input = coords
                cls_grid_mask = grid_mask
            else:
                cls_coords_input = coords[:, :grid_mask.shape[1]]
                cls_grid_mask = grid_mask
        t_idx = torch.arange(T, device=tokens.device, dtype=torch.long)
        cls_coords = self._cls_coords(cls_coords_input, cls_grid_mask)
        if time_indices is None:
            time_indices = t_idx.unsqueeze(0).expand(B, -1)
        pe_grid = self._st_pe(coords, time_indices).transpose(1, 2)  # (B,T,K,H)
        pe_cls = self._st_pe(cls_coords.unsqueeze(1), time_indices).squeeze(1)  # (B,T,H)
        cls = self.cls_token.view(1, 1, H).expand(B, T, H)
        q = self.W_q(cls + pe_cls).unsqueeze(2)          # (B,T,1,H)
        x = tokens                                             # (B,T,K,H)
        x_with_pe = x + pe_grid
        k = self.W_k(x_with_pe)
        v = self.W_v(x_with_pe)
        scores = torch.matmul(q, k.transpose(-2, -1)).squeeze(2) / self.scale
        scores = scores.masked_fill(~key_valid, torch.finfo(scores.dtype).min)
        w = torch.softmax(scores, dim=-1)                         # (B,T,G)
        w = w * key_valid.to(w.dtype)
        w = w / w.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(w.dtype).eps)
        w = self.dropout(w)
        w = w * key_valid.to(w.dtype)
        cls_out = torch.matmul(w.unsqueeze(2), v).squeeze(2)
        cls_out = cls_out * key_valid.any(dim=-1, keepdim=True).to(cls_out.dtype)
        return self.norm(cls_out), w


class WeatherRemotePatchPretrain(nn.Module):
    """天气 token Query 对遥感 patch Key/Value 执行纯跨模态注意力。"""

    def __init__(self, hidden_size: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        if num_heads <= 0:
            raise ValueError("num_heads must be positive")
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.q = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v = nn.Linear(hidden_size, hidden_size, bias=False)
        self.projection = GatedResidualNetwork(
            input_size=hidden_size,
            hidden_size=hidden_size,
            output_size=hidden_size,
            dropout=dropout,
        )
        self.scale = math.sqrt(float(self.head_dim))

    def forward(
        self,
        weather_tokens: torch.Tensor,
        remote_patches: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if weather_tokens.ndim != 3:
            raise ValueError("weather_tokens must have shape (B,T,D)")
        if remote_patches.ndim != 3:
            raise ValueError("remote_patches must have shape (B,P,D)")
        B, Nw, H = weather_tokens.shape
        remote_batch, Np, remote_hidden = remote_patches.shape
        if remote_batch != B or H != self.hidden_size or remote_hidden != H:
            raise ValueError("weather_tokens and remote_patches must share (B,D)")
        q = self.q(weather_tokens).view(B, Nw, self.num_heads, self.head_dim).transpose(1, 2)
        remote_kv = remote_patches
        k = self.k(remote_kv).view(B, Np, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v(remote_kv).view(B, Np, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale
        weights = torch.softmax(scores, dim=-1)
        remote_context = torch.matmul(weights, v).transpose(1, 2).reshape(B, Nw, H)
        fused_tokens = self.projection(remote_context)
        return fused_tokens, weights.mean(dim=1)


# ============================================================
# ============================================================
# 遥感特征编码模块
# ============================================================

AG_DATES = [f"{month:02d}-{day:02d}" for month, day in AG_DATE_PAIRS]
AG_DAY_INDICES = [0, 30, 61, 91, 122, 153]


class PretrainedViTEncoder(nn.Module):
    """ViT 编码器：直接编码 Sentinel-2 RGB 影像，支持本地预训练权重加载。"""

    def __init__(
        self,
        out_dim: int = 32,
        freeze_backbone: bool = False,
        dropout: float = 0.1,
        pretrained: bool = False,
        pretrained_path=None,
        image_size: int = 224,
        patch_size: int = 16,
        embed_dim: int = 192,
        depth: int = 12,
        num_heads: int = 3,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        if __package__:
            from .vit import ViTEncoder
        else:
            from vit import ViTEncoder
        self.backbone = ViTEncoder(
            out_dim=out_dim,
            image_size=image_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            pretrained=pretrained,
            pretrained_path=pretrained_path,
        )
        self.embed_dim = out_dim
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class TFTEncoderForYieldPrediction(nn.Module):
    """TFT 编码器 + 产量预测头：无解码器，直接 LSTM → 注意力 → 预测头。"""
    def __init__(
        self,
        soil_dim: int,
        dynamic_feature_names: List[str],
        hidden_size: int,
        num_lstm_layers: int = 1,
        dropout: float = 0.3,
        output_size = 1,
        num_heads: int = 3,
        vit_freeze_backbone: bool = False,
        vit_pretrained: bool = True,
        pvt_pretrained_path=None,
        vit_image_size: int = 224,
        vit_patch_size: int = 16,
        vit_embed_dim: int = 192,
        vit_depth: int = 12,
        vit_num_heads: int = 3,
        vit_mlp_ratio: float = 4.0,
        rs_collapse: bool = False,
        collapse_proj_dim: int = 128,
        collapse_demand_weight: float = 1.0,
        collapse_supply_weight: float = 0.01,
        collapse_max_samples: int = 1024,
        collapse_gamma: float = 1.0,
        collapse_rho: float = 1e-2,
        remote_constant: bool = False,
        rs_as_variable: bool = False,
        rs_aux: bool = False,
        rs_feature_dim: int = 0,
        no_rs_branch: bool = False,
        spatial_pool: str = "attention",
        selection_level: str = "grid_day",
        seq_level: str = "month",
        input_mode: str = "grid",
    ):
        super().__init__()
        self.hidden_size = hidden_size
        if spatial_pool not in ("attention", "mean"):
            raise ValueError(f"unknown spatial_pool {spatial_pool!r}")
        if selection_level not in ("grid_day", "grid_month", "county_month"):
            raise ValueError(f"unknown selection_level {selection_level!r}")
        if seq_level not in ("month", "day"):
            raise ValueError(f"unknown seq_level {seq_level!r}")
        if input_mode not in ("grid", "county_mean"):
            raise ValueError(f"unknown input_mode {input_mode!r}")
        self.spatial_pool = spatial_pool
        self.selection_level = selection_level
        self.seq_level = seq_level
        self.input_mode = input_mode
        self.num_heads = num_heads
        self.dynamic_feature_names = list(dynamic_feature_names)
        if rs_as_variable and RS_VARIABLE_NAME in self.dynamic_feature_names:
            raise ValueError(f"dynamic feature name {RS_VARIABLE_NAME!r} is reserved")
        if rs_aux and remote_constant:
            raise ValueError("rs_aux requires the ViT branch; it cannot be combined with remote_constant")
        if rs_feature_dim and remote_constant:
            raise ValueError("rs_feature_dim and remote_constant are mutually exclusive")
        self.rs_feature_dim = int(rs_feature_dim)
        self.rs_as_variable = rs_as_variable
        # 模态消融（真移除）：整条遥感支路不建立任何参数，输入恒为零向量。
        # 与"把遥测特征置零"不同，这里连 10→H 的线性层也不存在。
        self.no_rs_branch = bool(no_rs_branch)
        if self.no_rs_branch and (self.rs_feature_dim or remote_constant or rs_aux):
            raise ValueError("no_rs_branch excludes rs_feature_dim / remote_constant / rs_aux")
        if self.input_mode == "county_mean":
            # 步骤 A/B/C 的县—日级单序列没有遥感条件上下文。
            if self.seq_level != "day":
                raise ValueError("input_mode='county_mean' requires seq_level='day'")
            if not self.no_rs_branch:
                raise ValueError("input_mode='county_mean' requires no_rs_branch=True")
        if self.selection_level == "grid_month" and self.input_mode != "grid":
            raise ValueError("selection_level='grid_month' requires input_mode='grid'")
        if self.selection_level == "grid_month" and self.seq_level != "month":
            raise ValueError("selection_level='grid_month' requires seq_level='month'")

        # 1. 静态：县级连续土壤(Linear 映射,不分桶)+ 上下文 GRN
        self.soil_static_encoder = SoilStaticEncoder(
            soil_dim=soil_dim,
            hidden_size=hidden_size,
            dropout=dropout,
        )

        # 2. 每列 1 维动态特征 -> hidden，供网格内 VSN 选择
        self.per_feature_linear = nn.ModuleDict(
            {name: nn.Linear(1, hidden_size) for name in self.dynamic_feature_names}
        )

        vsn_inputs = {name: hidden_size for name in self.dynamic_feature_names}
        if rs_as_variable:
            # 遥感 token 作为第 P+1 个 VSN 变量，提供内容通路而非只调制天气权重
            vsn_inputs[RS_VARIABLE_NAME] = hidden_size
        self.grid_vsn = VariableSelectionNetwork(
            input_sizes=vsn_inputs,
            hidden_size=hidden_size,
            dropout=dropout,
            context_size=hidden_size,
        )

        self.static_context_grn = GatedResidualNetwork(
            input_size=hidden_size,
            hidden_size=hidden_size,
            output_size=hidden_size,
            context_size=hidden_size,
            dropout=dropout,
        )

        self.lstm_encoder = LSTMEncoder(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_lstm_layers,
            dropout=dropout,
            bidirectional=False,
            have_context=True,
        )

        # LSTM 输出经 GRN 准备 → 因果注意力
        self.cat_attn_prep_grn = GatedResidualNetwork(
            input_size=hidden_size,
            hidden_size=hidden_size,
            output_size=hidden_size,
            context_size=hidden_size,
            dropout=dropout,
        )

        # 5. 多头纯因果自注意力
        self.attention = CausalScaledDotProductAttention(
            hidden_size=hidden_size,
            num_heads=num_heads,
            dropout=dropout,
        )

        # 组件消融：把县内空间注意力换成等权均值时，查询/键/值投影与位置编码
        # 一并去掉，只保留一个 LayerNorm 使尺度与主模型可比。
        if self.selection_level == "county_month" or self.input_mode == "county_mean":
            # 县—月级变量选择已经把网格聚合掉，县内空间注意力不再存在；
            # 县—日级单序列输入同样没有县内网格维度。
            self.spatial_agg = None
            self.mean_norm = None
        elif self.spatial_pool == "attention":
            self.spatial_agg = SpatialAttentionAggregator(hidden_size, dropout)
            self.mean_norm = None
        else:
            self.spatial_agg = None
            self.mean_norm = nn.LayerNorm(hidden_size)

        # 6. 产量预测头
        self.pred_grn = GatedResidualNetwork(
            input_size=hidden_size,
            hidden_size=hidden_size,
            output_size=hidden_size,
            context_size=None,
            dropout=dropout,
        )
        self.mean_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ELU(),
            nn.Linear(hidden_size, output_size),
        )

        # 遥感模块是当前模型的必需输入分支。ViT_TFT_model 默认用 ViT 编码器直接编码 RGB 影像；
        # 数值特征模式（rs_feature_dim>0）仅为兼容旧接口保留。
        # （与天气变量的 per_feature_linear 同构，无预训练骨干，也就没有骨干坍缩问题）。
        if self.no_rs_branch:
            # 移除式消融：遥感支路不存在，不建立任何参数。
            self.vit_encoder = None
            self.rs_feature_linear = None
        elif self.rs_feature_dim:
            self.vit_encoder = None
            self.rs_feature_linear = nn.Linear(self.rs_feature_dim, hidden_size)
        else:
            self.vit_encoder = PretrainedViTEncoder(
                out_dim=hidden_size, freeze_backbone=vit_freeze_backbone, dropout=dropout,
                pretrained=vit_pretrained, pretrained_path=pvt_pretrained_path,
                image_size=vit_image_size, patch_size=vit_patch_size,
                embed_dim=vit_embed_dim, depth=vit_depth, num_heads=vit_num_heads,
                mlp_ratio=vit_mlp_ratio,
            )
        self.rs_collapse = bool(rs_collapse) and not self.no_rs_branch and not bool(self.rs_feature_dim)
        if self.rs_collapse:
            if __package__:
                from .collapse_loss import SADLRepresentationRegularizer
            else:
                from collapse_loss import SADLRepresentationRegularizer
            self.rs_regularizer = SADLRepresentationRegularizer(
                input_dim=hidden_size,
                proj_dim=collapse_proj_dim,
                demand_weight=collapse_demand_weight,
                supply_weight=collapse_supply_weight,
                gamma=collapse_gamma,
                rho=collapse_rho,
                max_samples=collapse_max_samples,
                dropout=dropout,
            )
        else:
            self.rs_regularizer = None
        self.use_remote_constant = remote_constant
        if self.use_remote_constant:
            self.remote_constant = nn.Parameter(torch.zeros(hidden_size))
        # 辅助头：仅由县内有效遥感 token 的均值预测 log 单产，给 ViT 独立监督
        self.rs_aux_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ELU(),
            nn.Linear(hidden_size, 1),
        ) if rs_aux else None

    def forward(
        self,
        grid_feats: torch.Tensor,
        grid_coords: torch.Tensor,
        grid_mask: torch.Tensor,
        soil_feats: torch.Tensor,
        seq_lens: torch.Tensor,
        month_ids: Optional[torch.Tensor] = None,
        day_ids: Optional[torch.Tensor] = None,
        ag_images: Optional[torch.Tensor] = None,
        ag_mask: Optional[torch.Tensor] = None,
        ag_grid_mask: Optional[torch.Tensor] = None,
        diagnose_mode: Optional[Dict[str, bool]] = None,
        rs_features: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """
        Args:
            grid_feats: (B, G, T, F) 每县 G 个 9×9km 网格的标准化气象
            grid_coords: (B, G, 2) 每网格 [lat, lon]
            grid_mask: (B, G) bool 有效网格
            ...
            diagnose_mode: 可选诊断开关，支持:
            soil_feats: (B, soil_dim) 县级连续土壤静态特征(已标准化,不进网格注意力)
            seq_lens: (batch_size,) 有效时序长度
            ag_images: (B, 6, G, 3, 224, 224) 遥感图像
            ag_mask: (B, 6) 月份级遥感有效性
            ag_grid_mask: (B, 6, G) 月份-网格级遥感有效性
            rs_features: (B, 6, G, K) 已标准化的数值遥感特征；仅 rs_feature_dim>0 时使用，此时不读取 ag_images

        Returns:
            pred_all: (B, 1) 县级最终产量预测
            attn_weights_out: (B, T_new, T_new) 联合序列注意力权重
            aux_dict: 含 grad_tensors、pred_all
        """
        B, _, T, _ = grid_feats.shape
        device = grid_feats.device

        # 诊断模式开关
        diag = diagnose_mode or {}

        c_s, c_e, c_c, c_h = self.soil_static_encoder(soil_feats)
        G = grid_feats.shape[1]
        projected = {
            name: self.per_feature_linear[name](grid_feats[..., j:j + 1])
            for j, name in enumerate(self.dynamic_feature_names)
        }
        grid_inputs = {
            name: tensor.reshape(B * G, T, self.hidden_size)
            for name, tensor in projected.items()
        }

        if ag_mask is None:
            raise ValueError("当前模型必须传入 ag_mask")
        if self.no_rs_branch:
            rs_encoded = grid_feats.new_zeros(
                (B, G, len(AG_DATE_PAIRS), self.hidden_size)
            )
            rs_by_time, rs_mask = _broadcast_rs_forward(
                rs_encoded, month_ids, day_ids, ag_mask,
            )  # (B, G, T, H)
        elif self.rs_feature_dim:
            rs_encoded = self._encode_rs_features(rs_features, grid_mask, ag_grid_mask, device)
            rs_by_time, rs_mask = _broadcast_rs_forward(
                rs_encoded, month_ids, day_ids, ag_mask,
            )  # (B, G, T, H)
        elif self.use_remote_constant:
            rs_encoded = self.remote_constant.view(1, 1, 1, -1).expand(
                B, G, len(AG_DATE_PAIRS), -1,
            )
            rs_valid = grid_mask.to(device=device, dtype=torch.bool)[:, :, None]
            if ag_grid_mask is not None:
                if ag_grid_mask.shape != (B, len(AG_DATE_PAIRS), G):
                    raise ValueError(
                        f"ag_grid_mask shape {ag_grid_mask.shape} != "
                        f"{(B, len(AG_DATE_PAIRS), G)}"
                    )
                rs_valid = rs_valid & ag_grid_mask.to(
                    device=device, dtype=torch.bool
                ).transpose(1, 2)
            rs_encoded = rs_encoded * rs_valid[:, :, :, None].to(rs_encoded.dtype)
            rs_by_time, rs_mask = _broadcast_rs_forward(
                rs_encoded, month_ids, day_ids, ag_mask,
            )  # (B, G, T, H)
        else:
            if ag_images is None:
                raise ValueError("ViT 遥感支路需要 ag_images")
            rs_encoded = self._forward_remote_sensing(
                ag_images, grid_coords, grid_mask, device, ag_grid_mask,
            )  # (B, G, N_rs, H)
            rs_by_time, rs_mask = _broadcast_rs_forward(
                rs_encoded, month_ids, day_ids, ag_mask,
            )  # (B, G, T, H)

        # 遥感表征防坍塌辅助损失（SADL）：只在训练态、仅对有效网格-月份的 ViT 表示计算。
        collapse_out = None
        if self.rs_regularizer is not None and self.training:
            token_valid = grid_mask.to(device=device, dtype=torch.bool)[:, :, None].expand(
                B, G, len(AG_DATE_PAIRS)
            )
            if ag_grid_mask is not None:
                token_valid = token_valid & ag_grid_mask.to(
                    device=device, dtype=torch.bool
                ).permute(0, 2, 1)
            h_tokens = rs_encoded[token_valid]
            if h_tokens.shape[0] >= 2:
                collapse_out = self.rs_regularizer(h_tokens)

        c_s_expanded = c_s[:, None, None, :].expand(B, G, T, self.hidden_size)
        static_context = self.static_context_grn(
            rs_by_time, context=c_s_expanded,
        )
        static_context = static_context * grid_mask[:, :, None, None].to(static_context.dtype)

        if self.rs_as_variable:
            grid_inputs[RS_VARIABLE_NAME] = rs_by_time.reshape(B * G, T, self.hidden_size)

        Te = len(AG_DATE_PAIRS)
        if month_ids is None or day_ids is None:
            raise ValueError("必须传入 month_ids 和 day_ids")
        month_ids_dev = month_ids.to(device=device).long()
        weather_valid = torch.arange(T, device=device).unsqueeze(0) < seq_lens[:, None]
        month_valid = torch.zeros(B, Te, device=device, dtype=torch.bool)
        month_day_masks = []
        for m_idx in range(Te):
            is_month = (month_ids_dev == AG_DATE_PAIRS[m_idx][0]) & weather_valid
            month_day_masks.append(is_month)
            month_valid[:, m_idx] = is_month.any(dim=1)

        month_valid = month_valid & ag_mask.to(device=device, dtype=torch.bool)
        if ag_grid_mask is not None:
            month_remote_valid = ag_grid_mask.to(device=device, dtype=torch.bool).any(dim=2)
        else:
            month_remote_valid = ag_mask.to(device=device, dtype=torch.bool)
        month_valid = month_valid & month_remote_valid
        month_seq_lens = month_valid.sum(dim=1).clamp_max(Te)
        pad_mask = month_valid

        grid_vsn_weights = None
        spatial_weights = None
        if self.input_mode == "county_mean":
            # 步骤 A：县内网格先等权平均，得到县—日级单序列，没有县内空间建模。
            g_w = grid_mask[:, :, None].to(grid_feats.dtype)  # (B,G,1)
            g_denom = g_w.sum(dim=1).clamp_min(1.0)  # (B,1)
            county = (grid_feats * g_w[:, :, None, :]).sum(dim=1) / g_denom[:, :, None]
            county_inputs = {
                name: self.per_feature_linear[name](county[..., j:j + 1])
                for j, name in enumerate(self.dynamic_feature_names)
            }
            # 与网格路径无遥感时使用同一上下文函数形式（零遥感 + 土壤上下文），
            # 使 A 与 B 的差异只来自"聚合发生在变量选择之前还是之后"。
            county_context = self.static_context_grn(
                county.new_zeros(B, T, self.hidden_size),
                context=c_s[:, None, :].expand(B, T, self.hidden_size),
            )
            temporal_feat, grid_vsn_weights = self.grid_vsn(
                county_inputs, seq_lens, context=county_context,
            )
            valid_t = weather_valid
            seq_len_t = seq_lens
            pad_mask = valid_t
            n_tokens = T
        elif self.selection_level == "county_month":
            # 组件消融：先在网格与日两个维度上等权平均，再做县—月级变量选择；
            # 县内空间注意力与网格—日级选择都不再存在。
            valid_gt = grid_mask[:, :, None] & weather_valid[:, None, :]  # (B,G,T)
            county_month = torch.zeros(
                B, Te, grid_feats.shape[-1], device=device, dtype=grid_feats.dtype
            )
            rs_county_month = torch.zeros(B, Te, self.hidden_size, device=device, dtype=rs_by_time.dtype)
            for m_idx, is_month in enumerate(month_day_masks):
                valid_gt_month = valid_gt & is_month[:, None, :]  # (B,G,T)
                w = valid_gt_month.to(grid_feats.dtype)
                denom = w.sum(dim=(1, 2)).clamp_min(1.0)
                county_month[:, m_idx] = (grid_feats * w[..., None]).sum(dim=(1, 2)) / denom[:, None]
                if ag_grid_mask is not None:
                    # 与注意力路径的 token_mask 语义一致：缺少遥感的网格不参与该月均值。
                    valid_gt_month = valid_gt_month & ag_grid_mask.to(
                        device=device, dtype=torch.bool
                    )[:, m_idx, :, None]
                w_rs = valid_gt_month[..., None].to(rs_by_time.dtype)
                rs_county_month[:, m_idx] = (rs_by_time * w_rs).sum(dim=(1, 2)) / w_rs.sum(dim=(1, 2)).clamp_min(1.0)
            cm_inputs = {
                name: self.per_feature_linear[name](county_month[..., j:j + 1])
                for j, name in enumerate(self.dynamic_feature_names)
            }
            cm_context = self.static_context_grn(
                rs_county_month,
                context=c_s[:, None, :].expand(B, Te, self.hidden_size),
            )
            temporal_feat, grid_vsn_weights = self.grid_vsn(
                cm_inputs, month_seq_lens, context=cm_context,
            )
            temporal_feat = temporal_feat * month_valid[..., None].to(temporal_feat.dtype)
            valid_t, seq_len_t, n_tokens = month_valid, month_seq_lens, Te
        elif self.selection_level == "grid_month":
            # 单组件消融：保留网格维度、日→月聚合与县内空间注意力，
            # 只把变量选择从网格—日级移到网格—月级——先在每个网格内把日平均到月，
            # 再做一次变量选择，之后仍由空间注意力把网格汇总为县级序列。
            valid_gt = grid_mask[:, :, None] & weather_valid[:, None, :]  # (B,G,T)
            grid_month = torch.zeros(
                B, G, Te, grid_feats.shape[-1], device=device, dtype=grid_feats.dtype
            )
            rs_grid_month = torch.zeros(
                B, G, Te, self.hidden_size, device=device, dtype=rs_by_time.dtype
            )
            for m_idx, is_month in enumerate(month_day_masks):
                valid_gt_month = valid_gt & is_month[:, None, :]  # (B,G,T)
                w = valid_gt_month.to(grid_feats.dtype)
                denom = w.sum(dim=2).clamp_min(1.0)  # (B,G)
                grid_month[:, :, m_idx] = (grid_feats * w[..., None]).sum(dim=2) / denom[..., None]
                valid_rs_month = valid_gt_month
                if ag_grid_mask is not None:
                    # 与注意力路径的 token_mask 语义一致：缺少遥感的网格不参与该月均值。
                    valid_rs_month = valid_rs_month & ag_grid_mask.to(
                        device=device, dtype=torch.bool
                    )[:, m_idx, :, None]
                w_rs = valid_rs_month[..., None].to(rs_by_time.dtype)
                rs_grid_month[:, :, m_idx] = (
                    (rs_by_time * w_rs).sum(dim=2) / w_rs.sum(dim=2).clamp_min(1.0)
                )
            gm_inputs = {
                name: self.per_feature_linear[name](grid_month[..., j:j + 1]).reshape(
                    B * G, Te, self.hidden_size
                )
                for j, name in enumerate(self.dynamic_feature_names)
            }
            gm_context = self.static_context_grn(
                rs_grid_month.reshape(B * G, Te, self.hidden_size),
                context=c_s.repeat_interleave(G, dim=0)[:, None, :].expand(
                    B * G, Te, self.hidden_size
                ),
            )
            gm_tokens, grid_vsn_weights = self.grid_vsn(
                gm_inputs, month_seq_lens.repeat_interleave(G), context=gm_context,
            )
            gm_tokens = gm_tokens.reshape(B, G, Te, self.hidden_size)
            gm_tokens = gm_tokens * grid_mask[:, :, None, None].to(gm_tokens.dtype)

            time_indices = torch.arange(
                Te, device=device, dtype=torch.long
            ).expand(B, -1)
            spatial_grid_mask = (
                ag_grid_mask.to(device=device, dtype=torch.bool)
                if ag_grid_mask is not None
                else grid_mask[:, None, :].expand(B, Te, G)
            )
            spatial_token_mask = month_valid[:, :, None] & spatial_grid_mask
            if self.spatial_pool == "attention":
                temporal_feat, spatial_weights = self.spatial_agg.forward_weights(
                    gm_tokens.transpose(1, 2),
                    grid_coords,
                    grid_mask,
                    token_mask=spatial_token_mask,
                    time_indices=time_indices,
                )
            else:
                w = spatial_token_mask.transpose(1, 2).to(gm_tokens.dtype)[..., None]
                denom = w.sum(dim=1).clamp_min(1.0)
                pooled = (gm_tokens * w).sum(dim=1) / denom
                temporal_feat = self.mean_norm(pooled) * month_valid[..., None].to(pooled.dtype)
            valid_t, seq_len_t, n_tokens = month_valid, month_seq_lens, Te
        else:
            grid_seq_lens = seq_lens.repeat_interleave(G)
            grid_context = static_context.reshape(B * G, T, self.hidden_size)
            grid_token, grid_vsn_weights = self.grid_vsn(
                grid_inputs, grid_seq_lens, context=grid_context
            )
            grid_token = grid_token.reshape(B, G, T, self.hidden_size)
            grid_token = grid_token * grid_mask[:, :, None, None].to(grid_token.dtype)

            if self.seq_level == "day":
                # 步骤 B/C/D：不做日→月聚合，直接在日粒度上做县内聚合。
                token_mask = (
                    grid_mask[:, :, None] & weather_valid[:, None, :]
                ).transpose(1, 2)  # (B,T,G)
                if not self.no_rs_branch:
                    token_mask = token_mask & rs_mask.to(device=device, dtype=torch.bool)
                    rs_grid_day = None
                    if ag_grid_mask is not None:
                        # 与月路径 token_mask 语义一致：该月缺遥感的网格不参与该月各日的聚合。
                        ag_gm = ag_grid_mask.to(device=device, dtype=torch.bool)
                        md = torch.stack(month_day_masks, dim=1)
                        rs_grid_day = torch.einsum(
                            "bmt,bmg->btg", md.to(grid_feats.dtype), ag_gm.to(grid_feats.dtype)
                        ) > 0
                        token_mask = token_mask & rs_grid_day
                time_indices = torch.arange(
                    T, device=device, dtype=torch.long
                ).expand(B, -1)
                if self.spatial_pool == "attention":
                    temporal_feat, spatial_weights = self.spatial_agg.forward_weights(
                        grid_token.transpose(1, 2),
                        grid_coords,
                        grid_mask,
                        token_mask=token_mask,
                        time_indices=time_indices,
                    )
                else:
                    # 步骤 B：等权均值替代县内空间注意力。
                    w = token_mask.transpose(1, 2).to(grid_token.dtype)[..., None]
                    denom = w.sum(dim=1).clamp_min(1.0)
                    pooled = (grid_token * w).sum(dim=1) / denom
                    temporal_feat = self.mean_norm(pooled)
                if self.no_rs_branch:
                    valid_t = weather_valid
                else:
                    # 某日全部网格都没有可用遥感时，该日不进入时序。
                    day_rs_ok = rs_mask.to(device=device, dtype=torch.bool).any(dim=2)
                    if rs_grid_day is not None:
                        day_rs_ok = day_rs_ok & rs_grid_day.any(dim=2)
                    valid_t = weather_valid & day_rs_ok
                temporal_feat = temporal_feat * valid_t[..., None].to(temporal_feat.dtype)
                seq_len_t = valid_t.sum(dim=1).clamp_max(T)
                pad_mask = valid_t
                n_tokens = T
            else:
                monthly_feat = torch.zeros(B, G, Te, self.hidden_size, device=device)
                for m_idx, is_month in enumerate(month_day_masks):
                    month_mask = is_month.float()
                    month_count = month_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
                    month_sum = (grid_token * month_mask[:, None, :, None]).sum(dim=2)
                    monthly_feat[:, :, m_idx] = month_sum / month_count[:, :, None]

                time_indices = torch.arange(
                    Te, device=device, dtype=torch.long
                ).expand(B, -1)
                spatial_grid_mask = (
                    ag_grid_mask.to(device=device, dtype=torch.bool)
                    if ag_grid_mask is not None
                    else grid_mask[:, None, :].expand(B, Te, G)
                )
                spatial_token_mask = month_valid[:, :, None] & spatial_grid_mask
                if self.spatial_pool == "attention":
                    temporal_feat, spatial_weights = self.spatial_agg.forward_weights(
                        monthly_feat.transpose(1, 2),
                        grid_coords,
                        grid_mask,
                        token_mask=spatial_token_mask,
                        time_indices=time_indices,
                    )
                else:
                    # 组件消融：等权均值替代县内空间注意力（不再使用网格坐标）。
                    w = spatial_token_mask.transpose(1, 2).to(monthly_feat.dtype)[..., None]
                    denom = w.sum(dim=1).clamp_min(1.0)
                    pooled = (monthly_feat * w).sum(dim=1) / denom
                    temporal_feat = self.mean_norm(pooled) * month_valid[..., None].to(pooled.dtype)
                valid_t, seq_len_t, n_tokens = month_valid, month_seq_lens, Te

        lstm_feat_raw, _, _, _ = self.lstm_encoder(
            temporal_feat, seq_lens=seq_len_t, c_c=c_c, c_h=c_h,
            valid_mask=valid_t,
        )
        temporal_context = c_e[:, None, :].expand(B, n_tokens, self.hidden_size)
        temporal_feat = self.cat_attn_prep_grn(
            lstm_feat_raw, context=temporal_context
        )
        temporal_feat = temporal_feat * pad_mask.unsqueeze(-1).to(temporal_feat.dtype)
        attn_feat, attn_weights_out = self.attention(
            x=temporal_feat,
            pad_mask=pad_mask,
        )
        pred_features = self.pred_grn(attn_feat)
        pred_dist_all = self.mean_head(pred_features)
        pred_dist_all = pred_dist_all * valid_t.unsqueeze(-1).to(pred_dist_all.dtype)
        last_token_idx = (valid_t.long().cumsum(dim=1).argmax(dim=1))
        batch_idx = torch.arange(B, device=device)
        last_token = attn_feat[batch_idx, last_token_idx]

        pred_all = pred_dist_all[batch_idx, last_token_idx]
        sample_valid = valid_t.any(dim=1)
        pred_all = pred_all * sample_valid.unsqueeze(-1).to(pred_all.dtype)

        if self.seq_level == "day" or self.input_mode == "county_mean":
            remote_valid_t = (
                rs_mask.to(device=device, dtype=torch.bool).any(dim=2)
                if not self.no_rs_branch else valid_t
            )
            time_ids_out = day_ids.to(device=device).long()
        else:
            remote_valid_t = month_remote_valid
            time_ids_out = torch.arange(4, 10, device=device).expand(B, Te)

        grad_tensors = {
            "static_feat": c_s,
            "grid_vsn_weights": grid_vsn_weights,
            "county_vsn_weights": None,
            "temporal_feat": temporal_feat,
            "cat_feat": temporal_feat,
            "lstm_feat_raw": lstm_feat_raw,
            "last_token": last_token,
            "pred_features": pred_features,
            "pred_dist_all": pred_dist_all,
            "temporal_seq_lens": seq_len_t,
            "month_valid": valid_t,
            "monthly_month_ids": time_ids_out,
            "month_remote_valid": remote_valid_t,
            "sample_valid": sample_valid,
            "pred_all": pred_all,
        }
        grad_tensors["rs_encoded"] = rs_encoded
        rs_aux_pred = None
        if self.rs_aux_head is not None:
            token_valid = grid_mask.to(device=device, dtype=torch.bool)[:, :, None]
            if ag_grid_mask is not None:
                token_valid = token_valid & ag_grid_mask.to(
                    device=device, dtype=torch.bool
                ).transpose(1, 2)
            weights = token_valid.to(rs_encoded.dtype)[..., None]
            pooled = (rs_encoded * weights).sum(dim=(1, 2)) / weights.sum(dim=(1, 2)).clamp_min(1.0)
            rs_aux_pred = self.rs_aux_head(pooled)
        for tensor in grad_tensors.values():
            if isinstance(tensor, torch.Tensor) and tensor.requires_grad:
                tensor.retain_grad()

        aux_dict: Dict[str, Any] = {
            "grad_tensors": grad_tensors,
            "pred_all": pred_all,
            "pred_dist_all": pred_dist_all,
            "grid_vsn_weights": grid_vsn_weights,
            "county_vsn_weights": None,
            "spatial_weights": spatial_weights,
            "temporal_seq_lens": seq_len_t,
            "month_valid": valid_t,
            "monthly_month_ids": time_ids_out,
            "month_remote_valid": remote_valid_t,
            "sample_valid": sample_valid,
            "temporal_feat": temporal_feat,
            "rs_aux_pred": rs_aux_pred,
            "collapse_loss": None if collapse_out is None else collapse_out["loss"],
            "collapse_metrics": collapse_out,
        }

        return pred_all, attn_weights_out, aux_dict

    def _encode_rs_features(self, rs_features, grid_mask, ag_grid_mask, device) -> torch.Tensor:
        """(B,6,G,K) 数值特征 → (B,G,6,H)；无效网格-月份严格为零，与 PVT 路径的掩码语义一致。"""
        if rs_features is None:
            raise ValueError("rs_feature_dim>0 时必须传入 rs_features")
        B, N_rs, G, K = rs_features.shape
        if K != self.rs_feature_dim or N_rs != len(AG_DATE_PAIRS):
            raise ValueError(f"rs_features shape {tuple(rs_features.shape)} incompatible with K={self.rs_feature_dim}")
        valid = grid_mask.to(device=device, dtype=torch.bool)[:, :, None].expand(B, G, N_rs)
        if ag_grid_mask is not None:
            valid = valid & ag_grid_mask.to(device=device, dtype=torch.bool).permute(0, 2, 1)
        encoded = self.rs_feature_linear(rs_features.to(device).permute(0, 2, 1, 3))  # (B,G,6,H)
        return encoded * valid[..., None].to(encoded.dtype)

    def _forward_remote_sensing(
        self,
        ag_images: torch.Tensor,
        grid_coords: torch.Tensor,
        grid_mask: torch.Tensor,
        device: torch.device,
        ag_grid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """遥感编码: ViT CLS token → 网格级 RS token。

        返回 rs_encoded (B, G, N_rs, H)，每网格每时相一个 CLS token。"""
        B, N_rs, G, C, H_img, W_img = ag_images.shape
        H = self.hidden_size

        images = ag_images.permute(0, 2, 1, 3, 4, 5).reshape(B * G, N_rs, C, H_img, W_img)
        images = images.reshape(B * G * N_rs, C, H_img, W_img)
        if ag_grid_mask is None:
            valid_images = grid_mask.to(device=device, dtype=torch.bool)[:, :, None].expand(B, G, N_rs)
        else:
            if ag_grid_mask.shape != (B, N_rs, G):
                raise ValueError(
                    f"ag_grid_mask shape {ag_grid_mask.shape} != {(B, N_rs, G)}"
                )
            valid_images = ag_grid_mask.to(device=device, dtype=torch.bool).permute(0, 2, 1)
            valid_images = valid_images & grid_mask.to(device=device, dtype=torch.bool)[:, :, None]
        valid_images = valid_images.reshape(-1)
        images = images[valid_images]
        output = ag_images.new_zeros((B * G * N_rs, H))
        if images.shape[0] == 0:
            return output.reshape(B, G, N_rs, H)
        # PVT is fully trainable; process image tokens in chunks to avoid
        # holding all B*G*N_rs backbone activations at once.  逐块做梯度检查点：
        # 一个县最多 321 个网格 × 6 个月 = 1926 张图像，全量保存反向激活在
        # 单县大网格时会超过 128 GiB，因此前向只在需要时重算，不做全量缓存。
        chunk_size = int(os.environ.get("TFT_PVT_CHUNK", "64"))
        use_ckpt = torch.is_grad_enabled() and any(p.requires_grad for p in self.vit_encoder.parameters())
        encoded_chunks = []
        for start in range(0, images.shape[0], chunk_size):
            chunk = images[start:start + chunk_size]
            if use_ckpt:
                encoded_chunks.append(_grad_checkpoint(
                    self.vit_encoder, chunk, use_reentrant=False))
            else:
                encoded_chunks.append(self.vit_encoder(chunk))
        output[valid_images] = torch.cat(encoded_chunks, dim=0)
        return output.reshape(B, G, N_rs, H)
