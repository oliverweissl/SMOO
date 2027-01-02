#!/bin/bash
# Pilot: mixing latents (blend) against modulating the conditioning (class) on pilot seeds. Four streams on one GPU, so the runtimes are not comparable.
# usage: run_pilot_mix.sh <gpu> <wrn|eff|vit|celeba>
cd "$(dirname "$0")/../.." || exit 1
export LD_LIBRARY_PATH=/usr/local/lib/ollama/cuda_v13 OMP_NUM_THREADS=6 CUDA_VISIBLE_DEVICES=$1
OUT=defaults/hynea/runs/blackbox_mix_pilot; PY=~/miniconda3/envs/hynea/bin/python
imagenet() { $PY experiments/blackbox/boundary_loop.py --gpu 0 --sut "$1" --space "$2" --phases $3 --methods scan --scan 100 --budget 100 --cases $(seq 60 "$4") --out $OUT/imagenet_$2; }
celeba() { $PY experiments/blackbox/task_loop.py --task celeba --methods scan --bank 1024 --gamma 2 --own --level 3 --groups 1 --free --space "$1" --phases $2 --cases $(seq "$3" 159) --out $OUT/$4; }
case $2 in
  wrn) imagenet default blend "4 8 14 20" 159 ;;
  eff|vit) imagenet "$2" blend "4 8 14 20" 109 && imagenet "$2" class "0 4 8 14" 109 ;;
  celeba) celeba blend "11 18 25 31" 60 celeba_blend && celeba class "0 4 8 14" 100 celeba_modus ;;
esac
