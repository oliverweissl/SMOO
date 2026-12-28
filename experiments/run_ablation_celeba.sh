#!/bin/bash
# HyNeA ablation on CelebA, 20 paired cases per arm (10 attributes, 2 seeds), same limits as run_ablation.sh.
# CelebA was chosen before running any arm, because HyNeA needs the most steps there in RQ1.
# Usage: [GPU=0] bash experiments/run_ablation_celeba.sh [none|noise|no_fidelity|no_control ...]
set -e
cd "$(dirname "$0")/.."
[ $# -gt 0 ] || set -- none noise no_control no_fidelity
for arm in "$@"; do
  python experiments/test_hynea_script.py -o custom_binary -c 1 6 7 13 15 16 18 20 31 35 -n 2 \
    --case_seed 0 --max_steps 160 --ablation "$arm" --gpu "${GPU:-0}"
done
