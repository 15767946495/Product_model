# ViT-TFT

`ViT_TFT_model` 完全仿照 `TFT_model` 的训练/推理脚本与超参数（日粒度序列、隐藏维 512、
4 头注意力、lr 1e-5、weight_decay 0.05、10 轮 warmup + 余弦、最多 100 轮、batch size 4、
随机 10% 验证早停等），唯一区别在遥感支路：

- `TFT_model`：遥感输入是预先提取的逐网格-月份可见光植被指数（`rs_grid_features_31states.npz`，10 维数值特征 + 线性映射）。
- `ViT_TFT_model`：遥感输入改为 Sentinel-2 RGB 影像（`B, 6, G, 3, 224, 224`），由 `vit.py` 中的 ViT 编码器直接编码，
  每个网格-月份图像输出一个 CLS 表示，再按 `TFT_model` 原有的掩码/时间广播/空间注意力通路进入模型。

## 防遥感表征坍塌辅助损失（SADL）

端到端微调 ViT 时，编码器输出很容易被所有影像共享的分量主导而坍塌。`collapse_loss.py`
按 *SADL: On the Demand-Supply Geometry of Representation Collapse*（Junhan Sun et al.,
arXiv:2611.21596, 2026；代码 <https://github.com/zju3dv/SADL>）实现单侧供给正则：

- `Z = P(H)`：`H` 为有效网格-月份的 ViT 输出（`N×512`），`P` 为带 BatchNorm 的轻量投影器；
- 需求正则 `D(Z)`：VIC-Reg 风格的方差 + 去对角协方差矩正则；
- 需求容量 `q = sqrt(q_reg * q_exc)`，`q_reg = clip(1 - D(Z)/D(0), 0, 1)`，`q_exc = F_exc(sg(Z))`；
- 供给容量 `k = min(F_exc(H), F_tr(H, sg(Z)))`；
- 供给损失 `S = [log((q+ε)/(k+ε))]_+^2`，只在 `k < q` 时直接对 `H` 产生梯度，绕过投影器 BatchNorm 的零空间；
- 训练目标：`L = L_yield + λ_D D(Z) + λ_S S(H, sg(Z))`，默认 `λ_D=1.0`、`λ_S=0.01`。

训练日志 `train_metrics.jsonl` 每轮记录 `collapse_loss / collapse_demand / collapse_supply / collapse_q / collapse_k`，
用于观察供给是否跟上需求。可通过 `--collapse-supply-weight`（λ_S）、`--collapse-demand-weight`（λ_D）、
`--collapse-loss` 等参数开启或调节；默认关闭（`train.py` 默认 `collapse_loss=False`，需要时显式传入 `--collapse-loss`）。

## 运行

```bash
bash ViT_TFT_model/run_loyo.sh          # 2022 折、种子 0，主模型 + 删除遥感支路消融
DRY_RUN=1 bash ViT_TFT_model/run_loyo.sh
bash ViT_TFT_model/run_train.sh         # 单次训练 + 推理（20 epoch 默认，同 TFT_model/run_train.sh）
bash ViT_TFT_model/run_spatial.sh       # 空间五折交叉验证
```

默认加载预训练 DeiT-Tiny 权重（`/data/raid0/hqx/pretrained/vit_tiny.pth`，由
`timm.create_model("deit_tiny_patch16_224", pretrained=True)` 转换键名保存）；可用
`--no-vit-pretrained` 关闭随机初始化，或用 `--vit_pretrained_path` / 环境变量
`VIT_PRETRAINED_PATH=...` 指定其他同结构权重。
ViT 结构默认为 `embed_dim=192, depth=12, num_heads=3, patch_size=16, mlp_ratio=4`，
与 DeiT-Tiny 一致，可通过 `--vit-*` 参数调整。
输出默认写入 `/data/raid0/hqx/ViT_TFT_out/vit_tft/`。
