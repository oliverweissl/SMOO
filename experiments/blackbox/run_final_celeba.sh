#!/usr/bin/env bash
# Final CelebA runs: eight attribute directions, one of them that of the tested attribute, 100 cases, 100 evaluations per case. Seeds differ from the pilots.
# The number is how many of the deepest down blocks are steered besides the bottleneck. 2 is the reported setting, 0, 1 and 3 are the depth test of the ablation.
# Usage: run_final_celeba.sh main (GPU 1, nothing else may run there, runtimes of depth 2 are reported) | depth (GPU 0, runtimes are not used)
cd "$(dirname "$0")/../.." || exit 1
export LD_LIBRARY_PATH=/usr/local/lib/ollama/cuda_v13:${LD_LIBRARY_PATH:-}
PY=~/miniconda3/envs/hynea/bin/python OUT=defaults/hynea/runs/blackbox_final_celeba BANK=defaults/hynea/runs/blackbox_tasks_pilot6/bank_1024.pt
run() {  # depth
  mkdir -p "$OUT/depth_$1"
  [ -f $BANK ] && cp -n $BANK "$OUT/depth_$1/"  # Predictions of the 1,024 bank faces, computed anew if missing.
  echo "START depth $1 $(date)" >> $OUT/status.log
  $PY experiments/blackbox/task_loop.py --task celeba --methods scan --cases $(seq 0 99) --seed_base 20000000 --budget 100 \
    --bank 1024 --gamma 2 --own --level "$1" --out "$OUT/depth_$1" > "$OUT/depth_$1.log" 2>&1 \
    && echo "OK depth $1 $(date)" >> $OUT/status.log || echo "FAILED depth $1 $(date)" >> $OUT/status.log
}
case "$1" in
  main) export CUDA_VISIBLE_DEVICES=1; run 2; run 3 ;;
  depth) export CUDA_VISIBLE_DEVICES=0; run 1; run 0 ;;
  *) sed -n 4p "$0"; exit 1 ;;
esac
echo "FINAL_DONE $1 $(date)" >> $OUT/status.log
