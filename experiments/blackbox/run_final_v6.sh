#!/usr/bin/env bash
# Final runs of version 5 with one correction: the SUT judges the image rounded to 8 bit, as it is stored (see steering.to_8bit).
# Same seeds (base 20,000,000), 100 cases per SUT, 100 evaluations per case. The search itself is unchanged.
# Usage: run_final_v6.sh main (GPU 1, nothing else may run there, its runtimes are reported) | ablation (GPU 0, runtimes are not used)
cd "$(dirname "$0")/../.." || exit 1
export LD_LIBRARY_PATH=/usr/local/lib/ollama/cuda_v13:${LD_LIBRARY_PATH:-}
PY=~/miniconda3/envs/hynea/bin/python OUT=defaults/hynea/runs/blackbox_final_v6
mkdir -p $OUT
run() {  # space method sut
  echo "START $* $(date)" >> $OUT/status.log
  $PY experiments/blackbox/boundary_loop.py --goal any --space "$1" --methods "$2" --sut "$3" --cases $(seq 0 99) --seed_base 20000000 --scan 100 --budget 100 \
    --out "$OUT/$1" > "$OUT/$1_$2_$3.log" 2>&1 && echo "OK $* $(date)" >> $OUT/status.log || echo "FAILED $* $(date)" >> $OUT/status.log
}
case "$1" in
  main) export CUDA_VISIBLE_DEVICES=1
    for sut in default eff vit; do run class scan $sut; done
    for sut in eff vit; do run class blindscan $sut; done ;;
  ablation) export CUDA_VISIBLE_DEVICES=0
    run noise scan default; run class blindscan default
    for sut in default eff vit; do run class search $sut; done ;;
  *) sed -n 4p "$0"; exit 1 ;;
esac
echo "FINAL_DONE $1 $(date)" >> $OUT/status.log
