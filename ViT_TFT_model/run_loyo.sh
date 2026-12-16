#!/usr/bin/env bash
# ViT-TFT 批量训练入口：与 TFT_model/run_loyo.sh 相同的配置、年份、种子与超参数，
# 唯一区别是遥感支路改用 ViT 编码器直接处理 RGB 影像，并默认开启 SADL 防坍塌辅助损失。
# 输出根目录默认 /data/raid0/hqx/ViT_TFT_out，run 子目录名为 ${TAG}-${配置}-y${年份}-s${种子}。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-/root/miniconda3/envs/product/bin/python}"
OUT="${OUTPUT_ROOT:-/data/raid0/hqx/ViT_TFT_out}"
DATA_ROOT="${DATA_ROOT:-/data/raid0/hqx/DataSrc}"
TAG="${TAG:-paper}"
read -r -a GPUS <<< "${GPU_IDS:-0 1 2 3 4 5 6 7}"
read -r -a CONFIGS <<< "${CONFIGS:-main nors}"
read -r -a YEARS <<< "${YEARS:-2022}"
read -r -a SEEDS <<< "${SEEDS:-0}"
VALID_YEAR="${VALID_YEAR:-}"                 # 非空时：只用 < VALID_YEAR 的年份训练，VALID_YEAR 早停选模
EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-10}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

COMMON=(--dataset-jsonl "$ROOT/train_dataset/dataset.jsonl" --data-root "$DATA_ROOT" --output_root "$OUT"
        --device cuda:0 --epochs 100 --num_workers "${NUM_WORKERS:-4}" --batch_size 4 --hidden_size 512 --num_heads 4
        --num_lstm_layers 1 --dropout 0.1 --warmup_epochs 10 --weight_decay 0.05 --no-use-constructed
        --valid-frac "${VALID_FRAC:-0.1}" --early-stop-patience 10 --checkpoint-policy best)
if [[ -n "$VALID_YEAR" ]]; then
  COMMON+=(--valid-year "$VALID_YEAR" --early-stop-patience "$EARLY_STOP_PATIENCE")
fi
# 配置名 -> 额外参数；与 TFT_model/run_loyo.sh 一致，只是不传 --rs-features。
declare -A CFG=(
  [main]="--seq-level day --grad-clip 1.0 --lr 1e-5 --no-rs-within-norm --no-weather-within-norm"
  [nors]="--seq-level day --no-rs-branch --grad-clip 1.0 --lr 1e-5 --no-rs-within-norm --no-weather-within-norm"
  [spatialmean]="--seq-level day --grad-clip 1.0 --lr 1e-5 --no-rs-within-norm --no-weather-within-norm --spatial-pool mean"
  [stepA]="--input-mode county_mean --seq-level day --no-rs-branch --grad-clip 1.0 --lr 1e-5 --no-rs-within-norm --no-weather-within-norm"
  [stepB]="--seq-level day --no-rs-branch --spatial-pool mean --grad-clip 1.0 --lr 1e-5 --no-rs-within-norm --no-weather-within-norm"
  [stepC]="--seq-level day --no-rs-branch --grad-clip 1.0 --lr 1e-5 --no-rs-within-norm --no-weather-within-norm"
  [stepD]="--seq-level day --grad-clip 1.0 --lr 1e-5 --no-rs-within-norm --no-weather-within-norm"
)

jobs=()
for cfg in "${CONFIGS[@]}"; do
  for year in "${YEARS[@]}"; do
    for seed in "${SEEDS[@]}"; do
      jobs+=("$cfg $year $seed")
    done
  done
done

run_job() {   # gpu cfg year seed
  local gpu=$1 cfg=$2 year=$3 seed=$4
  local id="${TAG}-${cfg}-y${year}-s${seed}"
  if [[ -f "$OUT/vit_tft/$id/test_metrics.json" ]]; then echo "skip $id (done)"; return 0; fi
  mkdir -p "$OUT/logs/$id"
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES=$gpu "$PY" "$ROOT/ViT_TFT_model/train.py" "${COMMON[@]}" --run_id "$id" --seed "$seed" \
    --test-year "$year" ${CFG[$cfg]} >>"$OUT/logs/$id/run.log" 2>&1 || echo "FAILED $id"
  if [[ -f "$OUT/vit_tft/$id/test_metrics.json" ]]; then rm -f "$OUT/vit_tft/$id/checkpoint-latest.pth"; fi
}

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  for job in "${jobs[@]}"; do read -r cfg year seed <<< "$job"; echo "$cfg test=$year seed=$seed: ${CFG[$cfg]}"; done
  exit 0
fi

worker() {
  local gpu=$1 index=$2
  for ((i = index; i < ${#jobs[@]}; i += ${#GPUS[@]})); do
    read -r cfg year seed <<< "${jobs[$i]}"
    run_job "$gpu" "$cfg" "$year" "$seed"
  done
}
for k in "${!GPUS[@]}"; do worker "${GPUS[$k]}" "$k" & done
wait
echo "all ViT-TFT LOYO jobs finished"
