#!/bin/bash
# HyNeA test generation. Usage: [GPU=0] bash experiments/run_hynea.sh imagenet|celeba|yolo|seeds
set -e
cd "$(dirname "$0")/.."
run() { python experiments/test_hynea_script.py -n 10 --gpu "${GPU:-0}" "$@"; }

IMAGENET="1 2 3 4 5 6 7 8 850 963"
case "$1" in
  imagenet) for sut in default eff vit; do run -o custom -c $IMAGENET --sut $sut; done ;;
  celeba)   run -o custom_binary -c 1 6 7 13 15 16 18 20 31 35 ;;
  yolo)     run -o custom_yolo -c 2 5 7 9 11 ;;
  seeds)    for seed in 1 9127 23481 48673 938124; do run -o custom -c $IMAGENET --seed $seed; done ;;
  *)        sed -n 2p "$0"; exit 1 ;;
esac
