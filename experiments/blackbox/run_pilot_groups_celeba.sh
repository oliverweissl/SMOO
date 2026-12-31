#!/usr/bin/env bash
# Pilot: the full CelebA search on 20 pilot faces with 1 to 4 groups of blocks, added in the order of their effect in group_probe_celeba.py
# (down-2, down-3, down-1, bottleneck), and the set of the first version (bottleneck, down-1, down-2). Usage: GPU=0 run_pilot_groups_celeba.sh "<groups>" ...
cd "$(dirname "$0")/../.." || exit 1
export LD_LIBRARY_PATH=/usr/local/lib/ollama/cuda_v13:${LD_LIBRARY_PATH:-} CUDA_VISIBLE_DEVICES=${GPU:-0}
OUT=defaults/hynea/runs/blackbox_group_pilot; mkdir -p $OUT
for g in "$@"; do
  name=groups_${g// /_}; mkdir -p $OUT/$name
  ln -sf "$(realpath defaults/hynea/runs/blackbox_final_celeba/depth_3/bank_1024.pt)" "$(realpath defaults/hynea/runs/blackbox_final_celeba/depth_3/directions_1024_3_own.pt)" $OUT/$name/
  ~/miniconda3/envs/hynea/bin/python experiments/blackbox/task_loop.py --task celeba --methods scan --cases $(seq 0 19) --bank 1024 --gamma 2 --own --level 3 --groups $g --out $OUT/$name > $OUT/$name.log 2>&1
  echo "DONE $name exit $? $(date)" >> $OUT/status.log
done
