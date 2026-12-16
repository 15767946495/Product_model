"""轻量 ViT 编码器：直接处理 Sentinel-2 RGB 影像并输出一个网格-月份表示。

与 TFT_model 的 PVT 编码器接口一致（输入 (N,3,H,W) in [0,1]，输出 (N,out_dim)），
但使用标准 ViT 的 patch 嵌入 + CLS token + Transformer 编码器结构。默认随机初始化
；默认加载本地 DeiT-Tiny 预训练权重（vit_tiny.pth），也可显式设置
``pretrained=False`` 使用随机初始化。
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path

import torch
import torch.nn as nn

DEFAULT_VIT_PRETRAINED_PATH = Path("/data/raid0/hqx/pretrained/vit_tiny.pth")


class ViTBlock(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
    ):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"ViT embed_dim ({embed_dim}) 必须能被 num_heads ({num_heads}) 整除"
            )
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.norm1 = nn.LayerNorm(embed_dim, eps=1e-6)
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.attn_drop = nn.Dropout(attention_dropout)
        self.proj_drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(embed_dim, eps=1e-6)
        hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(attn.softmax(dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = x + self.proj_drop(self.proj(out))
        x = x + self.mlp(self.norm2(x))
        return x


class ViTEncoder(nn.Module):
    """标准 ViT 编码器（patch embed → CLS + 位置编码 → Transformer → CLS → 线性投影）。"""

    def __init__(
        self,
        out_dim: int = 512,
        image_size: int = 224,
        patch_size: int = 16,
        embed_dim: int = 192,
        depth: int = 12,
        num_heads: int = 3,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        pretrained: bool = False,
        pretrained_path=None,
    ):
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError("ViT image_size 必须能被 patch_size 整除")
        self.image_size = int(image_size)
        self.patch_size = int(patch_size)
        self.embed_dim = int(embed_dim)
        self.out_dim = int(out_dim)
        self.grid_size = self.image_size // self.patch_size
        num_patches = self.grid_size * self.grid_size

        self.patch_embed = nn.Conv2d(3, embed_dim, patch_size, patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            ViTBlock(embed_dim, num_heads, mlp_ratio, dropout, dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.head = nn.Linear(embed_dim, out_dim) if embed_dim != out_dim else nn.Identity()

        # Sentinel-2 RGB 影像以 [0,1] 读入；统一按 ImageNet 通道统计量标准化，
        # 若加载外部预训练权重可直接复用同一输入分布。
        self.register_buffer("pixel_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("pixel_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        self.apply(self._init_weights)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        if pretrained:
            self._load_pretrained(pretrained_path or DEFAULT_VIT_PRETRAINED_PATH)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def _resize_pos_embed(self, H: int, W: int) -> torch.Tensor:
        grid_h, grid_w = H // self.patch_size, W // self.patch_size
        if grid_h == self.grid_size and grid_w == self.grid_size:
            return self.pos_embed
        cls_pos = self.pos_embed[:, :1]
        patch_pos = self.pos_embed[:, 1:]
        patch_pos = patch_pos.reshape(
            1, self.grid_size, self.grid_size, self.embed_dim
        ).permute(0, 3, 1, 2)
        patch_pos = nn.functional.interpolate(
            patch_pos, size=(grid_h, grid_w), mode="bicubic", align_corners=False
        ).permute(0, 2, 3, 1).reshape(1, grid_h * grid_w, self.embed_dim)
        return torch.cat([cls_pos, patch_pos], dim=1)

    @staticmethod
    def _translate_checkpoint_key(key: str) -> str:
        target = key
        for prefix in ("module.", "vit_encoder.backbone.", "backbone.", "vit."):
            if target.startswith(prefix):
                target = target[len(prefix):]
        if target.startswith("patch_embed.proj."):
            return "patch_embed." + target[len("patch_embed.proj."):]
        if target.startswith("blocks."):
            parts = target.split(".", 2)
            if len(parts) == 3:
                block_prefix = f"blocks.{parts[1]}."
                rest = parts[2]
                if rest.startswith("attn.qkv."):
                    return block_prefix + "qkv." + rest[len("attn.qkv."):]
                if rest.startswith("attn.proj."):
                    return block_prefix + "proj." + rest[len("attn.proj."):]
                if rest.startswith("mlp.fc1."):
                    return block_prefix + "mlp.0." + rest[len("mlp.fc1."):]
                if rest.startswith("mlp.fc2."):
                    return block_prefix + "mlp.3." + rest[len("mlp.fc2."):]
        return target

    def _load_pretrained(self, path):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"ViT pretrained checkpoint not found: {path}")
        state_dict = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(state_dict, Mapping) and isinstance(state_dict.get("state_dict"), Mapping):
            state_dict = state_dict["state_dict"]
        if not isinstance(state_dict, Mapping):
            raise RuntimeError(f"ViT checkpoint {path} must contain a state mapping")
        own = self.state_dict()
        mapped = {}
        skipped_blocks = []
        for key, value in state_dict.items():
            target = self._translate_checkpoint_key(key)
            if target in own and own[target].shape == value.shape:
                mapped[target] = value
            elif target.startswith("blocks."):
                skipped_blocks.append(key)
        if not mapped:
            raise ValueError(f"ViT checkpoint {path} has no mappable parameters")
        if skipped_blocks:
            raise ValueError(
                f"ViT pretrained checkpoint {path} has {len(skipped_blocks)} unmatched block "
                f"parameters (e.g. {skipped_blocks[:3]}); check --vit-depth={len(self.blocks)}"
            )
        missing = [
            key for key in own
            if key not in mapped and not key.startswith("head.")
            and key not in ("pixel_mean", "pixel_std")
        ]
        if missing:
            raise ValueError(
                f"ViT pretrained checkpoint {path} is missing {len(missing)} backbone "
                f"parameters (e.g. {missing[:3]}); check --vit-depth/--vit-embed-dim/"
                "--vit-num-heads/--vit-patch-size or use --no-vit-pretrained"
            )
        self.load_state_dict(mapped, strict=False)
        print(f"ViT pretrained: loaded {len(mapped)} params from {path}")

    def forward_tokens(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.pixel_mean) / self.pixel_std
        x = self.patch_embed(x)
        H, W = x.shape[-2] * self.patch_size, x.shape[-1] * self.patch_size
        x = x.flatten(2).transpose(1, 2)  # (N, L, embed_dim)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.pos_drop(x + self._resize_pos_embed(H, W))
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_tokens(x)[:, 0])
