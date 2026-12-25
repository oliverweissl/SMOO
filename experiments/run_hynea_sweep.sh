#!/bin/bash
# Learning-rate sweeps (RQ4). Usage: [GPU=0] bash experiments/run_hynea_sweep.sh imagenet|celeba|yolo
set -e
cd "$(dirname "$0")/.."

case "$1" in
  imagenet) task=custom; out=_sweep_im; classes="1 2 3 4 5 6 7 8 850 963"
    pairs="1e-8_1e-6 3e-8_3e-6 1e-7_1e-5 3e-7_3e-5 1e-6_1e-4 3e-6_3e-4 1e-5_1e-3 3e-5_3e-3 1e-4_1e-2" ;;
  celeba)   task=custom_binary; out=_sweep_ca; classes="1 6 7 13 15 16 18 20 31 35"
    pairs="3e-8_1e-6 1e-7_4e-6 3e-7_1e-5 1e-6_4e-5 3e-6_1e-4 1e-5_4e-4 3e-5_1e-3 1e-4_4e-3 3e-4_1e-2" ;;
  yolo)     task=custom_yolo; out=_sweep_yo; classes="2 5 7 9 11"
    pairs="5e-6_8e-5 1e-5_4e-4 5e-5_8e-4 1e-4_4e-3 5e-4_8e-3 1e-3_4e-2 5e-3_8e-2 1e-2_4e-1 5e-2_8e-1" ;;
  *)        sed -n 2p "$0"; exit 1 ;;
esac

for pair in $pairs; do
  python experiments/test_hynea_script.py -o $task -c $classes -n 2 --gpu "${GPU:-0}" \
    --lr "${pair%_*}" --max_lr "${pair#*_}" --path "$out/${pair}_"
done
