#!/bin/bash
# Pilot on pilot seeds: faces from prompts (Stable Diffusion 1.5 with the CelebA LoRA of GIFTbench), modulation (class) or mixed latents (blend).
# The start steps of blend have the noise levels of steps 4, 8, 14 and 20 on ImageNet. usage: LORA=<file> run_pilot_faces.sh <gpu> <class|blend> <first case> <last case>
cd "$(dirname "$0")/../.." || exit 1
export LD_LIBRARY_PATH=/usr/local/lib/ollama/cuda_v13 OMP_NUM_THREADS=6 CUDA_VISIBLE_DEVICES=$1
OUT=defaults/hynea/runs/blackbox_faces_pilot; P="0 4 8 14"; [ "$2" = blend ] && P="1 9 17 25"
~/miniconda3/envs/hynea/bin/python experiments/blackbox/task_loop.py --task faces --lora "$LORA" --space "$2" --phases $P --methods scan --cases $(seq "$3" "$4") --out $OUT/$2
