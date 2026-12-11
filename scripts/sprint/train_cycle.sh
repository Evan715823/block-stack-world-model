#!/usr/bin/env bash
# 用法（在 tmux 里，从工作副本目录）：../tools/train_cycle.sh <pack 目录> <名字>
# 先训 FM policy（100,000 次更新），再从它蒸馏 RS-IMLE 学生（60,000 次）。崩溃后重跑会跳过已完成的阶段，
# 并从上一次保存处继续未完成的阶段。
set -uo pipefail
PACK="$1"; NAME="$2"; PY=../venv-torch/bin/python; OUT=../runs/train; FM="$OUT/$NAME-rgb-fm"; ST="$OUT/$NAME-rs-imle"
export PYTHONDONTWRITEBYTECODE=1; mkdir -p "$OUT"
fm=(--data "$PACK" --family encoderFM --out "$FM" --steps 100000 --batch 64 --accumulation-steps 4 --context 3
    --history-blocks 8 --vision-mode raw --auxiliary-loss-weight 0.1 --input-clip 5 --save-every 5000 --eval-batch 64)
st=(--init "$FM/policy.pt" --data "$PACK" --out "$ST" --steps 60000 --batch 256 --lr 1e-4 --warmup 500 --blocks 1
    --candidates 20 --epsilon auto --epsilon-quantile 0.1 --imle-weight 1 --distill-weight 1
    --zero-noise-fraction 0.25 --teacher-steps 10 --teacher-graph off)
for attempt in 1 2 3; do
  [ -f "$FM/step-100000.pt" ] && break
  if [ -f "$FM/training.pt" ]; then "$PY" -m assignment.training.training.train_distill "${fm[@]}" --resume "$FM/training.pt"
  else rm -f "$FM/run.json"; "$PY" -m assignment.training.training.train_distill "${fm[@]}"; fi
done
[ -f "$FM/step-100000.pt" ] || { echo "FM policy did not finish"; exit 1; }
find "$FM" -name 'step-*.pt' ! -name 'step-100000.pt' -delete      # 在学生训练器检查磁盘之前腾回约 3 GB
for attempt in 1 2 3; do
  [ -f "$ST/step-060000.pt" ] && break
  if [ -f "$ST/training.pt" ]; then "$PY" RS-IMLE/train.py "${st[@]}" --resume
  else rm -f "$ST/run.json"; "$PY" RS-IMLE/train.py "${st[@]}"; fi      # 没有 training.pt 时，上次崩溃留下的 run.json 会让重试报 "Run exists"
done
[ -f "$ST/step-060000.pt" ] && echo "cycle complete: $ST/policy.pt"
