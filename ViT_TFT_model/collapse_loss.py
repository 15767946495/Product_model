"""遥感 ViT 表征坍塌的辅助损失：SADL（Supply-And-Demand Loss）。

参考孙俊涵等, "SADL: On the Demand-Supply Geometry of Representation Collapse",
arXiv:2611.21596 (2026)，官方实现 https://github.com/zju3dv/SADL 。

背景：端到端微调 ViT 时，编码器输出 H 很容易被所有输入共享的分量主导（表征坍塌）。
若把几何正则只作用在投影器输出 Z 上，而投影器带 BatchNorm（会减去 batch 均值），
则沿着共享方向的梯度为零，无法阻止编码器坍塌。

本模块按论文实现三部分：
1. 输出端需求正则 D(Z)：VIC-Reg 风格的方差 + 协方差矩正则（不含增广不变项）。
2. 需求容量 q = sqrt(q_reg * q_exc)：
   q_reg = clip(1 - D(Z)/D(0), 0, 1)；
   q_exc = F_exc(Z)，即去均值前能量归一化后的协方差激励度（log-det 形式）。
3. 供给容量 k = min(k_exc, k_tr)：
   k_exc = F_exc(H)；
   k_tr = F_tr(H, sg(Z))，正则化典型相关传递度；
   单侧供给正则 S = [log((q+eps)/(k+eps))]_+^2，只在 k < q 时惩罚编码器 H。

总辅助损失：L_aux = λ_D * D(Z) + λ_S * S(H, sg(Z))。
默认 λ_D=1.0、λ_S=0.01（论文默认 λ_S=0.01）。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

_EPS = 1e-6


def _cov_stats(U: torch.Tensor):
    """中心化协方差、未中心化逐坐标能量。U: (N, d) float32。"""
    N, d = U.shape
    mu = U.mean(dim=0, keepdim=True)
    Uc = U - mu
    sigma = (Uc.transpose(0, 1) @ Uc) / N
    energy = (U.pow(2).sum() / (N * d)).clamp_min(_EPS)
    return Uc, sigma, energy


def _logdet_psd(matrix: torch.Tensor) -> torch.Tensor:
    """SPD 矩阵 logdet；Cholesky 失败时逐步加抖动。保持可微。"""
    d = matrix.shape[-1]
    eye = torch.eye(d, device=matrix.device, dtype=matrix.dtype)
    jitter = 0.0
    for _ in range(6):
        candidate = matrix + jitter * eye if jitter > 0 else matrix
        try:
            chol = torch.linalg.cholesky(candidate)
            return 2.0 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(-1)
        except RuntimeError:
            jitter = 1e-5 if jitter == 0.0 else jitter * 10.0
    sign, logabsdet = torch.linalg.slogdet(matrix + 1e-2 * eye)
    if (sign <= 0).any():
        raise RuntimeError("SADL: covariance matrix is not positive definite")
    return logabsdet


def excitation_capacity(U: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
    """F_exc(U)：对共享均值分量与谱集中都敏感的尺度不变激励度，取值 [0,1]。"""
    N, d = U.shape
    m = min(d, N - 1)
    if m <= 0:
        return U.new_zeros(())
    _, sigma, energy = _cov_stats(U)
    eye = torch.eye(d, device=U.device, dtype=U.dtype)
    matrix = eye + (gamma / energy) * sigma
    logdet = _logdet_psd(matrix)
    denom = m * math.log1p(gamma * d / m)
    return (logdet / denom).clamp(0.0, 1.0)


def _matrix_sqrt_inv_apply(chol: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    """计算 A^{-1/2} X，其中 A = chol chol^T。"""
    return torch.linalg.solve_triangular(chol, X, upper=False)


def transmission_capacity(
    H: torch.Tensor,
    Z_detached: torch.Tensor,
    rho: float = 1e-2,
    gamma: float = 1.0,
) -> torch.Tensor:
    """F_tr(H, sg(Z))：正则化典型相关的 log-det 传递度，取值 [0,1]。"""
    if H.shape[0] != Z_detached.shape[0]:
        raise ValueError("SADL: H and Z must have the same number of samples")
    N, d_h = H.shape
    d_z = Z_detached.shape[1]
    m = min(d_h, d_z, N - 1)
    if m <= 0:
        return H.new_zeros(())
    Hc, sigma_h, _ = _cov_stats(H)
    Zc, sigma_z, _ = _cov_stats(Z_detached)
    cross = (Hc.transpose(0, 1) @ Zc) / N

    tau_h = (torch.diagonal(sigma_h).sum() / d_h).clamp_min(_EPS)
    tau_z = (torch.diagonal(sigma_z).sum() / d_z).clamp_min(_EPS)
    eye_h = torch.eye(d_h, device=H.device, dtype=H.dtype)
    eye_z = torch.eye(d_z, device=H.device, dtype=H.dtype)
    a_h = sigma_h + (rho * tau_h) * eye_h
    a_z = sigma_z + (rho * tau_z) * eye_z

    # Cholesky 加极小抖动，确保正定可微
    chol_h = torch.linalg.cholesky(a_h + _EPS * eye_h)
    chol_z = torch.linalg.cholesky(a_z + _EPS * eye_z)
    # K = A_H^{-1/2} Sigma_HZ A_Z^{-1/2}
    K = _matrix_sqrt_inv_apply(chol_h, cross)
    K = _matrix_sqrt_inv_apply(chol_z, K.transpose(0, 1)).transpose(0, 1)
    singular = torch.linalg.svdvals(K)[:m]
    value = torch.log1p(gamma * singular.pow(2)).sum() / (m * math.log1p(gamma))
    return value.clamp(0.0, 1.0)


def demand_regularizer(Z: torch.Tensor) -> torch.Tensor:
    """VIC-Reg 矩需求正则：方差项 + 去对角协方差项；零输入时 D(0)=1。"""
    N, d = Z.shape
    if N <= 1:
        return Z.new_ones(())
    Zc = Z - Z.mean(dim=0, keepdim=True)
    cov = (Zc.transpose(0, 1) @ Zc) / N
    var = torch.diagonal(cov)
    std = torch.sqrt(var + _EPS)
    var_loss = F.relu(1.0 - std).mean()
    off_diag = cov - torch.diag_embed(var)
    cov_loss = off_diag.pow(2).sum() / d
    return var_loss + cov_loss


class SADLRepresentationRegularizer(nn.Module):
    """轻量投影器 + SADL 辅助损失，作用于 ViT 编码器输出的遥感 token H (N,d)。"""

    def __init__(
        self,
        input_dim: int,
        proj_dim: int = 128,
        demand_weight: float = 1.0,
        supply_weight: float = 0.01,
        gamma: float = 1.0,
        rho: float = 1e-2,
        max_samples: int = 1024,
        dropout: float = 0.0,
    ):
        super().__init__()
        if proj_dim <= 1:
            raise ValueError("collapse proj_dim must be > 1")
        self.demand_weight = float(demand_weight)
        self.supply_weight = float(supply_weight)
        self.gamma = float(gamma)
        self.rho = float(rho)
        self.max_samples = int(max_samples)
        self.input_dim = int(input_dim)
        self.proj_dim = int(proj_dim)
        # 与 JEPA 一致：带 BatchNorm 的投影器把需求正则作用在 Z=P(H) 上，
        # 共享方向被 BN 减掉的问题由作用在 H 上的 SADL 供给项兜住。
        self.projector = nn.Sequential(
            nn.Linear(input_dim, proj_dim),
            nn.BatchNorm1d(proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(proj_dim, proj_dim),
        )

    def forward(self, H: torch.Tensor) -> dict:
        """H: (N, input_dim) 有效影像的 ViT 表示；返回 loss 与诊断标量。"""
        if H.ndim != 2 or H.shape[1] != self.input_dim:
            raise ValueError(
                f"SADL expects H of shape (N,{self.input_dim}), got {tuple(H.shape)}"
            )
        H = H.float()
        N = H.shape[0]
        if N < 2:
            zero = H.sum() * 0.0
            zero_value = zero.detach()
            return {
                "loss": zero,
                "demand": zero_value,
                "supply": zero_value,
                "q": zero_value,
                "k": zero_value,
                "q_reg": zero_value,
                "q_exc": zero_value,
                "k_exc": zero_value,
                "k_tr": zero_value,
            }
        if self.max_samples > 0 and N > self.max_samples:
            index = torch.randperm(N, device=H.device)[: self.max_samples]
            H = H.index_select(0, index)
            N = H.shape[0]

        Z = self.projector(H)
        demand = demand_regularizer(Z)
        demand_zero = Z.new_tensor(1.0)
        # 需求容量：stop-gradient，只用于给 H 定"供给侧"目标
        Z_detached = Z.detach()
        demand_value = demand.detach()
        q_reg = (1.0 - demand_value / demand_zero).clamp(0.0, 1.0)
        q_exc = excitation_capacity(Z_detached, self.gamma)
        q = torch.sqrt(q_reg.clamp_min(0.0) * q_exc.clamp_min(0.0))

        k_exc = excitation_capacity(H, self.gamma)
        k_tr = transmission_capacity(H, Z_detached, self.rho, self.gamma)
        k = torch.minimum(k_exc, k_tr)

        supply = F.relu(torch.log((q + _EPS) / (k + _EPS))).pow(2)
        loss = self.demand_weight * demand + self.supply_weight * supply
        return {
            "loss": loss,
            "demand": demand_value,
            "supply": supply.detach(),
            "q": q.detach(),
            "k": k.detach(),
            "q_reg": q_reg,
            "q_exc": q_exc.detach(),
            "k_exc": k_exc.detach(),
            "k_tr": k_tr.detach(),
        }
