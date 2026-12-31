#!/bin/bash
# Mimicry baseline. Usage: [GPU=0] [RUN_DIR=runs] bash experiments/run_mimicry.sh imagenet|celeba
set -e
cd "$(dirname "$0")/.."
run() { python experiments/test_mimicry_script.py -n 10 -g 25 -p 100 --gpu "${GPU:-0}" --run_dir "${RUN_DIR:-runs}" "$@"; }

case "$1" in
  imagenet) for sut in default eff vit; do run -o custom -c 1 2 3 4 5 6 7 8 850 963 --sut $sut; done ;;
  celeba)   run -o custom_binary -c 0 5 13 15 16 17 18 20 21 31 ;;
  *)        sed -n 2p "$0"; exit 1 ;;
esac
