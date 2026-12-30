#!/usr/bin/env bash
# Repeats the ablation runs of run_final_v6.sh that ran out of GPU memory before their first case. Same settings, GPU 0, its runtimes are not used.
cd "$(dirname "$0")/../.." || exit 1
export LD_LIBRARY_PATH=/usr/local/lib/ollama/cuda_v13:${LD_LIBRARY_PATH:-} CUDA_VISIBLE_DEVICES=0
PY=~/miniconda3/envs/hynea/bin/python OUT=defaults/hynea/runs/blackbox_final_v6
until grep -q "FINAL_DONE ablation" $OUT/status.log; do sleep 20; done
for run in "blindscan default" "search default" "search eff"; do
  set -- $run
  until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 20000 ]; do sleep 20; done
  echo "START class $* retry $(date)" >> $OUT/status.log
  $PY experiments/blackbox/boundary_loop.py --goal any --space class --methods "$1" --sut "$2" --cases $(seq 0 99) --seed_base 20000000 --scan 100 --budget 100 \
    --out "$OUT/class" > "$OUT/class_$1_$2.log" 2>&1 && echo "OK class $* retry $(date)" >> $OUT/status.log || echo "FAILED class $* retry $(date)" >> $OUT/status.log
done
echo "FINAL_DONE retry $(date)" >> $OUT/status.log
