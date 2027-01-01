#!/bin/bash
# Ablation on intermediate latents: the search of MODUS on the 100 final ImageNet cases (WideResNet), changing latents instead of the conditioning.
# "class" is the control for blend: MODUS itself with the start steps of blend.
# usage: run_final_latents.sh <blend|renoise|class> <gpu> <first case> <last case>
export LD_LIBRARY_PATH=/usr/local/lib/ollama/cuda_v13
OUT=defaults/hynea/runs/blackbox_latent_final; mkdir -p $OUT
P="0 4 8 14"; [ "$1" != renoise ] && P="4 8 14 20"  # blending has no effect at step 0
~/miniconda3/envs/hynea/bin/python experiments/blackbox/boundary_loop.py --gpu "$2" --goal any --space "$1" --methods scan --cases $(seq "$3" "$4") --seed_base 20000000 --scan 100 --budget 100 \
  --phases $P --out $OUT/$1 > "$OUT/$1_$3.log" 2>&1
