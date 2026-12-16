#!/usr/bin/env bash
# 空间五折交叉验证（ViT-TFT）：划分、超参数与 TFT_model/run_spatial.sh 一致，
# 遥感支路用 ViT 编码 RGB 影像并开启 SADL 防坍塌辅助损失。
#   bash ViT_TFT_model/run_spatial.sh
#   DRY_RUN=1 bash ViT_TFT_model/run_spatial.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-/root/miniconda3/envs/product/bin/python}"
OUT="${OUTPUT_ROOT:-/data/raid0/hqx/ViT_TFT_out}"
DATA_ROOT="${DATA_ROOT:-/data/raid0/hqx/DataSrc}"
FOLDS="${SPATIAL_FOLDS:-/data/raid0/hqx/train_dataset/spatial_folds}"
TAG="${TAG:-spatial}"
read -r -a GPUS <<< "${GPU_IDS:-0 1 2 3 4}"
K="${K:-5}"
SEED="${SEED:-0}"
EPOCHS="${EPOCHS:-100}"
LR="${LR:-1e-5}"
WD="${WD:-0.05}"
VALID_FRAC="${VALID_FRAC:-0.1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

COMMON=(--data-root "$DATA_ROOT" --output_root "$OUT" --device cuda:0 --epochs "$EPOCHS"
        --num_workers "${NUM_WORKERS:-4}" --batch_size 4 --hidden_size 512 --num_heads 4
        --num_lstm_layers 1 --dropout 0.1 --warmup_epochs 10
        --seq-level day --grad-clip 1.0 --lr "$LR" --weight_decay "$WD"
        --no-rs-within-norm --no-weather-within-norm --seed "$SEED" --all-years
        --valid-frac "$VALID_FRAC" --early-stop-patience 10 --checkpoint-policy best)
USE_CONSTRUCTED="${USE_CONSTRUCTED:-0}"
case "$USE_CONSTRUCTED" in
  1) COMMON+=(--use-constructed) ;;
  0) COMMON+=(--no-use-constructed) ;;
  none) COMMON+=(--no-constructed-weather) ;;
  *) echo "USE_CONSTRUCTED 只取 1/0/none" >&2; exit 2 ;;
esac

run_fold() {   # gpu fold
  local gpu=$1 fold=$2
  local id="${TAG}-main-f${fold}-allyears-s${SEED}"
  if [[ -f "$OUT/vit_tft/$id/test_metrics.json" ]]; then echo "skip $id (done)"; return 0; fi
  mkdir -p "$OUT/logs/$id"
  CUDA_VISIBLE_DEVICES=$gpu "$PY" "$ROOT/ViT_TFT_model/train.py" "${COMMON[@]}" \
    --dataset-jsonl "$FOLDS/fold$fold/train.jsonl" \
    --test-jsonl "$FOLDS/fold$fold/test.jsonl" \
    --spatial-fold "$fold" --run_id "$id" >>"$OUT/logs/$id/run.log" 2>&1 || echo "FAILED $id"
  if [[ -f "$OUT/vit_tft/$id/test_metrics.json" ]]; then rm -f "$OUT/vit_tft/$id/checkpoint-latest.pth"; fi
}

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  for ((fold = 0; fold < K; fold++)); do
    echo "fold $fold: ${COMMON[*]} --dataset-jsonl $FOLDS/fold$fold/train.jsonl --test-jsonl $FOLDS/fold$fold/test.jsonl --spatial-fold $fold"
  done
  exit 0
fi

for ((fold = 0; fold < K; fold++)); do
  run_fold "${GPUS[$((fold % ${#GPUS[@]}))]}" "$fold" &
done
wait
echo "all ViT-TFT spatial folds finished"
