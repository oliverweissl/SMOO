#!/bin/bash
# HyNeA ablation on ImageNet (WideResNet), 50 paired cases per arm.
# Usage: [GPU=0] bash experiments/run_ablation.sh [none|noise|no_fidelity|no_control ...]
set -e
cd "$(dirname "$0")/.."
[ $# -gt 0 ] || set -- none noise no_fidelity no_control
for arm in "$@"; do
  python experiments/test_hynea_script.py -o custom -c 1 2 3 4 5 6 7 8 850 963 -n 5 \
    --case_seed 0 --max_steps 160 --ablation "$arm" --gpu "${GPU:-0}"
done
