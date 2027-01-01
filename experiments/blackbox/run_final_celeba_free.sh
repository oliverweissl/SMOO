#!/usr/bin/env bash
# Final CelebA run without rescaling the changed features (--free), otherwise as run_final_celeba_selected.sh.
# Usage: GPU=1 run_final_celeba_free.sh. One process per GPU, because the runtime is reported.
cd "$(dirname "$0")/../.." || exit 1
export LD_LIBRARY_PATH=/usr/local/lib/ollama/cuda_v13:${LD_LIBRARY_PATH:-} CUDA_VISIBLE_DEVICES=${GPU:-0}
OUT=defaults/hynea/runs/blackbox_final_celeba_free; mkdir -p $OUT
~/miniconda3/envs/hynea/bin/python experiments/blackbox/task_loop.py --task celeba --methods scan --cases $(seq 0 99) --seed_base 20000000 --budget 100 --bank 1024 --gamma 2 --own --level 3 --groups 1 --free --out $OUT/final > "$OUT/final.log" 2>&1
echo "FREE exit $? $(date)" >> $OUT/status.log
