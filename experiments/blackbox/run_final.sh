#!/bin/bash
# Final black-box runs: 100 new seeds per SUT (10 per class), first the method, then the ablation without the projector.
# Finished cases are skipped, so it can be started again. Usage: [GPU=1] bash experiments/blackbox/run_final.sh
cd "$(dirname "$0")/../.."
OUT=defaults/hynea/runs/blackbox_final
for arm in lora_projector lora_evolution; do
  for sut in default eff vit; do
    echo "START $arm $sut $(date)"
    PYTHONPATH=. python experiments/blackbox/full_loop.py --gpu "${GPU:-0}" --sut $sut --arms $arm --cases 100 --seed_base 10000000 --out $OUT \
      > "$OUT/${arm}_$sut.log" 2>&1 && echo "OK $arm $sut $(date)" || echo "FAILED $arm $sut $(date)"
  done
done
echo FINAL_DONE
