"""训练期表征坍塌探针：在固定探针 batch 上记录 ViT、GRN 与 LayerNorm 前后的几何指标。

不参与损失与梯度，仅用于观测各层表示是否向共享方向/低秩坍塌。重点覆盖：

* ViT 每个 block 的残差输出、norm1/norm2 输出、最终 norm、head 输出；
* 下游 ``static_context_grn``：输入 rs_by_time、GRN 主路输出、LayerNorm 前/后；
* ``grid_vsn`` 的 flattened GRN 及 single-variable GRN、LayerNorm 前/后；
* 空间注意力、``cat_attn_prep_grn``、``pred_grn`` 的 LayerNorm 前/后。

指标（对 N x D 的有效 token 矩阵）：
- ``mean_share`` = ||mean(x)||^2 / mean(||x||^2)：共享均值分量占比，接近 1 表示坍塌；
- ``cosine_mean``：随机 token 对平均余弦相似度，接近 1 表示方向坍塌；
- ``eff_rank_ratio``：中心化协方差特征值熵的指数 / D，谱坍塌时下降；
- ``top1_frac`` / ``top5_frac``：前 1/5 个主方向能量占比，低秩时接近 1；
- ``participation_ratio``：协方差参与率 / D；
- ``f_exc``：SADL 未中心化激励度 F_exc，0 表示完全坍塌；
- ``norm_mean``、``feature_std_mean``：尺度参考。
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn

try:
    from .collapse_loss import excitation_capacity
    from .models import AG_DATE_PAIRS, _broadcast_rs_forward
except ImportError:  # direct script execution
    from collapse_loss import excitation_capacity
    from models import AG_DATE_PAIRS, _broadcast_rs_forward

_EPS = 1e-12


@torch.no_grad()
def representation_metrics(rows: torch.Tensor, max_rows: int = 4096) -> Dict[str, float]:
    """计算一个表示矩阵 (N, D) 的跨样本坍塌指标。"""
    if rows.ndim != 2:
        raise ValueError(f"expect 2D rows, got {tuple(rows.shape)}")
    rows = rows.float()
    if rows.shape[0] > max_rows:
        idx = torch.linspace(0, rows.shape[0] - 1, max_rows, device=rows.device).long()
        rows = rows.index_select(0, idx)
    n, d = rows.shape
    if n < 2:
        return {"n": float(n), "dim": float(d)}

    rows = rows - 0.0
    norms = rows.norm(dim=1)
    mean = rows.mean(dim=0, keepdim=True)
    # 按坐标平均的未中心化二阶矩之比 = ||mean(x)||² / E||x||²，避免 D 倍放大
    total_energy = rows.pow(2).mean().clamp_min(_EPS)
    mean_share = (mean.pow(2).mean() / total_energy).clamp(0.0, 1.0)

    # 平均余弦相似度：只取最多 256 行，避免 O(N^2) 过大
    k = min(n, 256)
    sel = torch.linspace(0, n - 1, k, device=rows.device).long()
    sample = rows.index_select(0, sel)
    sample_norm = sample.norm(dim=1, keepdim=True).clamp_min(1e-6)
    unit = sample / sample_norm
    sim = unit @ unit.transpose(0, 1)
    if k > 1:
        off_mask = ~torch.eye(k, dtype=torch.bool, device=rows.device)
        cosine_mean = sim[off_mask].mean().clamp(-1.0, 1.0)
    else:
        cosine_mean = rows.new_zeros(())

    centered = rows - mean
    # 直接用中心化矩阵的奇异值求协方差谱，避免 cov = X^T X 平方条件数后
    # eigvalsh 在近秩亏/重复特征值情形下无法收敛。
    try:
        singular = torch.linalg.svdvals(centered)
        eig = (singular.pow(2) / float(n)).clamp_min(0.0)
    except Exception:
        safe = torch.nan_to_num(centered.double(), nan=0.0, posinf=0.0, neginf=0.0)
        try:
            singular = torch.linalg.svdvals(safe)
        except Exception:
            singular = torch.zeros(1, dtype=safe.dtype, device=safe.device)
        eig = (singular.pow(2) / float(n)).clamp_min(0.0)
    # svdvals 按降序返回；后续 top1/top5 使用升序特征值（与 eigvalsh 一致）
    eig = torch.sort(eig).values
    trace = eig.sum().clamp_min(_EPS)
    p = eig / trace
    nz = p > 1e-12
    entropy = -(p[nz] * p[nz].log()).sum()
    eff_rank = entropy.exp()
    top1_frac = eig[-1] / trace
    top5_frac = eig[-min(5, d):].sum() / trace
    participation = (trace.pow(2) / eig.pow(2).sum().clamp_min(_EPS)) / float(d)

    try:
        f_exc = excitation_capacity(rows, 1.0)
    except Exception:
        f_exc = rows.new_tensor(float("nan"))

    return {
        "n": float(n),
        "dim": float(d),
        "norm_mean": float(norms.mean().item()),
        "feature_std_mean": float(rows.std(dim=0, unbiased=False).mean().item()),
        "mean_share": float(mean_share.item()),
        "cosine_mean": float(cosine_mean.item()),
        "eff_rank": float(eff_rank.item()),
        "eff_rank_ratio": float((eff_rank / float(d)).item()),
        "top1_frac": float(top1_frac.item()),
        "top5_frac": float(top5_frac.item()),
        "participation_ratio": float(participation.item()),
        "f_exc": float(f_exc.item()) if torch.isfinite(f_exc) else float("nan"),
    }


class CollapseProbe:
    """在固定探针 batch 上通过 forward hook 收集各层表示并汇总坍塌指标。"""

    def __init__(
        self,
        model: nn.Module,
        max_rows_total: int = 4096,
        max_rows_vit: int = 128,
        max_rows_downstream: int = 512,
    ):
        self.model = model
        self.max_rows_total = int(max_rows_total)
        self.max_rows_vit = int(max_rows_vit)
        self.max_rows_downstream = int(max_rows_downstream)
        self.enabled = False
        self._stores: Dict[str, list[torch.Tensor]] = {}
        self._context: Dict[str, torch.Tensor] = {}
        self._handles = []
        self._register_hooks()

    # ------------------------------------------------------------------
    # hook 注册
    # ------------------------------------------------------------------
    @staticmethod
    def _shape_mode(shape, context):
        if len(shape) == 3:
            b, t, _ = shape
            if "valid_t" in context and tuple(context["valid_t"].shape) == (b, t):
                return "valid_t"
            if "grid_weather" in context and tuple(context["grid_weather"].shape) == (b, t):
                return "grid_weather"
        if len(shape) == 4:
            b, g, t, _ = shape
            if "static_mask" in context and tuple(context["static_mask"].shape) == (b, g, t):
                return "static_mask"
        return None

    def _record(self, name: str, tensor: torch.Tensor, max_rows: int, mask_mode: Optional[str] = None):
        if not self.enabled or not isinstance(tensor, torch.Tensor) or tensor.ndim < 2:
            return
        if tensor.numel() == 0:
            return
        tensor = tensor.detach()
        d = tensor.shape[-1]
        rows = tensor.reshape(-1, d)
        mode = mask_mode or self._shape_mode(tuple(tensor.shape), self._context)
        if mode is not None:
            mask = self._context.get(mode)
            if mask is not None and mask.numel() == rows.shape[0]:
                rows = rows[mask.reshape(-1).to(device=rows.device, dtype=torch.bool)]
        if rows.shape[0] == 0:
            return
        bucket = self._stores.setdefault(name, [])
        used = sum(item.shape[0] for item in bucket)
        remaining = self.max_rows_total - used
        if remaining <= 0:
            return
        keep = min(int(max_rows), remaining, rows.shape[0])
        if rows.shape[0] > keep:
            idx = torch.linspace(0, rows.shape[0] - 1, keep, device=rows.device).long()
            rows = rows.index_select(0, idx)
        bucket.append(rows.float().cpu())

    def _record_vit(self, name: str, out: torch.Tensor):
        if not self.enabled or not isinstance(out, torch.Tensor) or out.ndim != 3:
            return
        # (N, 1+L, D): 单独记录 CLS 与全部 patch token，便于区分 CLS 与 token 集合
        self._record(f"{name}.cls", out[:, 0, :], self.max_rows_vit, mask_mode=None)
        self._record(f"{name}.tokens", out[:, 1:, :], self.max_rows_vit, mask_mode=None)

    def _register_hooks(self):
        model = self.model
        vit = getattr(getattr(model, "vit_encoder", None), "backbone", None)
        if vit is not None:
            if hasattr(vit, "blocks"):
                for i, block in enumerate(vit.blocks):
                    block.register_forward_hook(
                        lambda _m, _inp, out, name=f"vit.block{i}.out": self._record_vit(name, out)
                    )
                    for attr in ("norm1", "norm2"):
                        norm = getattr(block, attr, None)
                        if isinstance(norm, nn.LayerNorm):
                            norm.register_forward_hook(
                                lambda _m, _inp, out, name=f"vit.block{i}.{attr}": self._record_vit(name, out)
                            )
            if isinstance(getattr(vit, "norm", None), nn.LayerNorm):
                vit.norm.register_forward_hook(
                    lambda _m, _inp, out: self._record_vit("vit.final_norm", out)
                )
            head = getattr(vit, "head", None)
            if head is not None:
                head.register_forward_hook(
                    lambda _m, _inp, out: self._record("vit.head.out", out, self.max_rows_vit)
                )

        # 静态上下文 GRN：输入 rs_by_time、主路、LayerNorm 前/后
        static_grn = getattr(model, "static_context_grn", None)
        if static_grn is not None:
            static_grn.register_forward_pre_hook(
                lambda _m, args: self._record(
                    "static_grn.rs_by_time", args[0] if args else None, self.max_rows_downstream
                )
            )
            if isinstance(getattr(static_grn, "glu", None), nn.Module):
                static_grn.glu.register_forward_hook(
                    lambda _m, _inp, out: self._record(
                        "static_grn.glu.out", out, self.max_rows_downstream
                    )
                )
            if isinstance(getattr(static_grn, "norm", None), nn.LayerNorm):
                static_grn.norm.register_forward_pre_hook(
                    lambda _m, args: self._record(
                        "static_grn.norm.pre", args[0] if args else None, self.max_rows_downstream
                    )
                )
                static_grn.norm.register_forward_hook(
                    lambda _m, _inp, out: self._record(
                        "static_grn.norm.post", out, self.max_rows_downstream
                    )
                )

        grid_vsn = getattr(model, "grid_vsn", None)
        if grid_vsn is not None:
            flat = getattr(grid_vsn, "flattened_grn", None)
            if flat is not None:
                flat.register_forward_hook(
                    lambda _m, _inp, out: self._record(
                        "grid_vsn.flattened_grn.out", out, self.max_rows_downstream,
                        mask_mode="grid_weather",
                    )
                )
                if isinstance(getattr(flat, "norm", None), nn.LayerNorm):
                    flat.norm.register_forward_pre_hook(
                        lambda _m, args: self._record(
                            "grid_vsn.flattened_grn.norm.pre", args[0] if args else None,
                            self.max_rows_downstream, mask_mode="grid_weather",
                        )
                    )
                    flat.norm.register_forward_hook(
                        lambda _m, _inp, out: self._record(
                            "grid_vsn.flattened_grn.norm.post", out, self.max_rows_downstream,
                            mask_mode="grid_weather",
                        )
                    )
            grid_vsn.register_forward_hook(
                lambda _m, _inp, out: self._record(
                    "grid_vsn.out", out[0] if isinstance(out, tuple) else out,
                    self.max_rows_downstream, mask_mode="grid_weather",
                )
            )
            single = getattr(grid_vsn, "single_var_grns", None)
            if isinstance(single, nn.ModuleDict):
                for var_name, grn in single.items():
                    norm = getattr(grn, "norm", None)
                    if isinstance(norm, nn.LayerNorm):
                        norm.register_forward_hook(
                            lambda _m, _inp, out, name=f"grid_vsn.single.{var_name}.norm.post": self._record(
                                name, out, self.max_rows_vit, mask_mode="grid_weather"
                            )
                        )

        spatial = getattr(model, "spatial_agg", None)
        if spatial is not None:
            spatial.register_forward_hook(
                lambda _m, _inp, out: self._record(
                    "spatial_agg.out",
                    out[0] if isinstance(out, tuple) else out,
                    self.max_rows_downstream,
                )
            )
            if isinstance(getattr(spatial, "norm", None), nn.LayerNorm):
                spatial.norm.register_forward_pre_hook(
                    lambda _m, args: self._record(
                        "spatial_agg.norm.pre", args[0] if args else None, self.max_rows_downstream
                    )
                )
                spatial.norm.register_forward_hook(
                    lambda _m, _inp, out: self._record(
                        "spatial_agg.norm.post", out, self.max_rows_downstream
                    )
                )

        for grn_name in ("cat_attn_prep_grn", "pred_grn"):
            grn = getattr(model, grn_name, None)
            if grn is None:
                continue
            grn.register_forward_hook(
                lambda _m, _inp, out, name=f"{grn_name}.out": self._record(
                    name, out, self.max_rows_downstream
                )
            )
            norm = getattr(grn, "norm", None)
            if isinstance(norm, nn.LayerNorm):
                norm.register_forward_pre_hook(
                    lambda _m, args, name=f"{grn_name}.norm.pre": self._record(
                        name, args[0] if args else None, self.max_rows_downstream
                    )
                )
                norm.register_forward_hook(
                    lambda _m, _inp, out, name=f"{grn_name}.norm.post": self._record(
                        name, out, self.max_rows_downstream
                    )
                )

    # ------------------------------------------------------------------
    # 探针上下文与汇总
    # ------------------------------------------------------------------
    @torch.no_grad()
    def set_context(self, batch: dict, device: torch.device):
        """按与模型 forward 相同的掩码规则构造有效 token 掩码。"""
        month_ids = batch["month_ids"].to(device).long()
        day_ids = batch["day_ids"].to(device).long()
        seq_lens = batch["seq_lens"].to(device)
        grid_mask = batch["grid_mask"].to(device).bool()
        ag_mask = batch["ag_mask"].to(device).bool()
        ag_grid_mask = batch.get("ag_grid_mask")
        B, T = month_ids.shape
        G = grid_mask.shape[1]
        weather_valid = torch.arange(T, device=device).unsqueeze(0) < seq_lens[:, None]

        zeros = torch.zeros(B, G, len(AG_DATE_PAIRS), 1, device=device)
        _, rs_mask = _broadcast_rs_forward(zeros, month_ids, day_ids, ag_mask)
        rs_mask = rs_mask.to(device=device, dtype=torch.bool)  # (B,T,G)

        # static_context_grn 的输入是 rs_by_time (B,G,T,H)
        static_mask = (
            grid_mask[:, :, None]
            & weather_valid[:, None, :]
            & rs_mask.permute(0, 2, 1)
        )
        grid_weather = (grid_mask[:, :, None] & weather_valid[:, None, :]).reshape(B * G, T)

        month_day_masks = torch.stack(
            [(month_ids == month) & weather_valid for month, _ in AG_DATE_PAIRS], dim=1
        )  # (B,Te,T)
        if ag_grid_mask is not None:
            ag_gm = ag_grid_mask.to(device=device).bool()
            rs_grid_day = torch.einsum(
                "bmt,bmg->btg", month_day_masks.float(), ag_gm.float()
            ) > 0
            day_rs_ok = rs_mask.any(dim=2) & rs_grid_day.any(dim=2)
        else:
            day_rs_ok = rs_mask.any(dim=2)
        valid_t = weather_valid & day_rs_ok

        self._context = {
            "static_mask": static_mask.reshape(B * G, T),
            "grid_weather": grid_weather,
            "valid_t": valid_t,
        }
        # static_context_grn 的输入是 (B,G,T,H)，shape_mode 用 4D 分支，需单独保存
        self._context["static_mask_bgt"] = static_mask
        self._context["_shape_static_mask"] = static_mask  # 4D lookup
        # 使 _shape_mode 对 4D 使用 static_mask；对 3D B*G,T 使用 grid_weather
        self._context["static_mask_4d"] = static_mask

    def _shape_mode(self, shape, context):
        if len(shape) == 4:
            b, g, t, _ = shape
            mask = context.get("static_mask_bgt")
            if mask is not None and tuple(mask.shape) == (b, g, t):
                return "static_mask_bgt"
            return None
        if len(shape) == 3:
            b, t, _ = shape
            for key in ("valid_t", "grid_weather"):
                mask = context.get(key)
                if mask is not None and tuple(mask.shape) == (b, t):
                    return key
        return None

    def clear(self):
        self._stores = {}

    def begin(self):
        self.clear()
        self.enabled = True

    def end(self):
        self.enabled = False
        self._context = {}

    def record_aux(self, aux: dict):
        """记录 aux 中不在模块 hook 上的关键表示。"""
        if not self.enabled:
            return
        tensors = aux.get("grad_tensors") or {}
        for key, name in (("lstm_feat_raw", "lstm_feat_raw"), ("temporal_feat", "temporal_feat")):
            value = tensors.get(key)
            if isinstance(value, torch.Tensor) and value.ndim >= 2:
                self._record(name, value, self.max_rows_downstream, mask_mode="valid_t")

    def summarize(self) -> Dict[str, Dict[str, float]]:
        result: Dict[str, Dict[str, float]] = {}
        for name, chunks in sorted(self._stores.items()):
            if not chunks:
                continue
            rows = torch.cat(chunks, dim=0)
            if rows.shape[0] > self.max_rows_total:
                idx = torch.linspace(0, rows.shape[0] - 1, self.max_rows_total).long()
                rows = rows.index_select(0, idx)
            result[name] = representation_metrics(rows)
        self._stores = {}
        return result
