#!/usr/bin/env bash
# Final CelebA run with the blocks selected in the pilot (run_pilot_groups_celeba.sh): only the second-deepest down block (group 1) is steered.
# Usage: GPU=0 run_final_celeba_selected.sh <first case> <last case>. One process per GPU, because the runtime is reported.
cd "$(dirname "$0")/../.." || exit 1
export LD_LIBRARY_PATH=/usr/local/lib/ollama/cuda_v13:${LD_LIBRARY_PATH:-} CUDA_VISIBLE_DEVICES=${GPU:-0}
OUT=defaults/hynea/runs/blackbox_final_celeba
~/miniconda3/envs/hynea/bin/python experiments/blackbox/task_loop.py --task celeba --methods scan --cases $(seq "$1" "$2") --seed_base 20000000 --budget 100 --bank 1024 --gamma 2 --own --level 3 --groups 1 --out $OUT/final > "$OUT/final_$1.log" 2>&1
echo "SELECTED $1-$2 exit $? $(date)" >> $OUT/status.log
