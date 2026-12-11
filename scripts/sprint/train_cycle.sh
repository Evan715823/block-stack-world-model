#!/usr/bin/env bash
# Usage, from the repository root (inside tmux for a long run):  train_cycle.sh <pack dir> <name>
# Environment: PY (interpreter, default ../venv-torch/bin/python); TEACHER_GRAPH (on|off, default off: use off on 12 GB GPUs)
# FM policy (100,000 updates), then the RS-IMLE student distilled from it (60,000). Re-running after a crash
# skips finished stages and resumes unfinished ones from the last save.
set -uo pipefail
PACK="$1"; NAME="$2"; PY="${PY:-../venv-torch/bin/python}"; OUT=../runs/train; FM="$OUT/$NAME-rgb-fm"; ST="$OUT/$NAME-rs-imle"
export PYTHONDONTWRITEBYTECODE=1; mkdir -p "$OUT"
fm=(--data "$PACK" --family encoderFM --out "$FM" --steps 100000 --batch 64 --accumulation-steps 4 --context 3
    --history-blocks 8 --vision-mode raw --auxiliary-loss-weight 0.1 --input-clip 5 --save-every 5000 --eval-batch 64)
st=(--init "$FM/policy.pt" --data "$PACK" --out "$ST" --steps 60000 --batch 256 --lr 1e-4 --warmup 500 --blocks 1
    --candidates 20 --epsilon auto --epsilon-quantile 0.1 --imle-weight 1 --distill-weight 1
    --zero-noise-fraction 0.25 --teacher-steps 10 --teacher-graph "${TEACHER_GRAPH:-off}")
for attempt in 1 2 3; do
  [ -f "$FM/step-100000.pt" ] && break
  if [ -f "$FM/training.pt" ]; then "$PY" -m assignment.training.training.train_distill "${fm[@]}" --resume "$FM/training.pt"
  else rm -f "$FM/run.json"; "$PY" -m assignment.training.training.train_distill "${fm[@]}"; fi
done
[ -f "$FM/step-100000.pt" ] || { echo "FM policy did not finish"; exit 1; }
find "$FM" -name 'step-*.pt' ! -name 'step-100000.pt' -delete      # about 3 GB back before the student's disk check
for attempt in 1 2 3; do
  [ -f "$ST/step-060000.pt" ] && break
  if [ -f "$ST/training.pt" ]; then "$PY" RS-IMLE/train.py "${st[@]}" --resume
  else rm -f "$ST/run.json"; "$PY" RS-IMLE/train.py "${st[@]}"; fi      # a run.json left by a crash before the first save would block a fresh start
done
[ -f "$ST/step-060000.pt" ] && echo "cycle complete: $ST/policy.pt"
