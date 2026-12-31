#!/usr/bin/env bash
# Pilot: the full ImageNet search (WideResNet, 20 pilot seeds) with the mix given to some transformer blocks only. Usage: run_pilot_blocks.sh <first> <last>
cd "$(dirname "$0")/../.." || exit 1
export LD_LIBRARY_PATH=/usr/local/lib/ollama/cuda_v13:${LD_LIBRARY_PATH:-} CUDA_VISIBLE_DEVICES=${GPU:-1}
OUT=defaults/hynea/runs/blackbox_block_pilot; mkdir -p $OUT
~/miniconda3/envs/hynea/bin/python experiments/blackbox/boundary_loop.py --goal any --methods scan --cases $(seq 0 19) --scan 100 --budget 100 --blocks "$1" "$2" --out "$OUT/$1_$2" > "$OUT/$1_$2.log" 2>&1
echo "DONE $1-$2 exit $? $(date)" >> $OUT/status.log
