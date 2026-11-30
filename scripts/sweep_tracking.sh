#!/bin/zsh
# Usage: scripts/sweep_tracking.sh <tag> <set: train|val> [--param NAME=VALUE ...]
# Runs eval_tracking per video, 4 at a time, and writes runs/sweep/<tag>.log with a weighted summary.
cd "$(dirname "$0")/.."
tag=$1; set=$2; shift 2
py="$HOME/Library/Application Support/Pitlane/runtime/bin/python"
if [[ $set == val ]]; then videos=(Y6uT5ziHRJY 2EDHhlj1vQk kwYU2RU7V14); else
  videos=($(ls data/match-labels/*/tracks.json | xargs -n1 dirname | xargs -n1 basename | grep -v -E '^(Y6uT5ziHRJY|2EDHhlj1vQk|kwYU2RU7V14)$')); fi
mkdir -p runs/sweep/$tag
for v in $videos; do
  while (( $(jobs -r | wc -l) >= 4 )); do sleep 2; done
  (PYTORCH_ENABLE_MPS_FALLBACK=1 "$py" -m scripts.eval_tracking --tracker locked --tag $tag "$@" $v 2>&1 | grep -v -E 'Ultra|^ALL' > runs/sweep/$tag/$v.log) &
done
wait
cat runs/sweep/$tag/*.log > runs/sweep/$tag.log
python3 scripts/sweep_summary.py runs/sweep/$tag.log
