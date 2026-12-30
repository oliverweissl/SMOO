#!/usr/bin/env bash
# Final runs of version 5 on seeds that were never used before (base 20,000,000). 100 cases per SUT, 100 evaluations per case.
# Frozen on 2026-12-30 after the pilot. any: every wrong class counts (rule of GIFTbench). target: only the second class (rule of Mimicry).
# One job at a time, so the runtimes are comparable.
cd "$(dirname "$0")/../.." || exit 1
export LD_LIBRARY_PATH=/usr/local/lib/ollama/cuda_v13:${LD_LIBRARY_PATH:-} CUDA_VISIBLE_DEVICES=1
PY=~/miniconda3/envs/hynea/bin/python OUT=defaults/hynea/runs/blackbox_final_v5
mkdir -p $OUT
run() {  # goal method sut
  echo "START $* $(date)" >> $OUT/status.log
  $PY experiments/blackbox/boundary_loop.py --goal "$1" --methods "$2" --sut "$3" --cases $(seq 0 99) --seed_base 20000000 --scan 100 --budget 100 \
    --out "$OUT/$1" > "$OUT/$1_$2_$3.log" 2>&1 && echo "OK $* $(date)" >> $OUT/status.log || echo "FAILED $* $(date)" >> $OUT/status.log
}
for job in "any scan" "target scan" "any blindscan" "any search"; do for sut in default eff vit; do run $job $sut; done; done
echo "FINAL_DONE $(date)" >> $OUT/status.log
