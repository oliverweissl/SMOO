#!/bin/bash
# Download all public checkpoints and the KITTI segmentation maps (~18 GB).
set -e
cd "$(dirname "$0")/.."
GEN=models/generators
mkdir -p $GEN

# HyNeA: ImageNet (REPA-E).
if [ ! -f $GEN/ldm_im.pt ]; then
  huggingface-cli download REPA-E/sit-repae-invae checkpoints/0400000.pt --local-dir $GEN
  mv $GEN/checkpoints/0400000.pt $GEN/ldm_im.pt
fi

# CelebA: attribute classifier (SUT), hosted by the MRM authors.
CLF=models/predictors/resnet_celeb_40_single.pth
if [ ! -f $CLF ]; then
  curl -fL -o celeb.zip "https://drive.usercontent.google.com/download?id=1vJryoK4GcStp39O5yK9Z3BmEWnHkKIrL&export=download&confirm=t"
  unzip -jq celeb.zip celeb_classifier/resnet_celeb_40_single.pth -d models/predictors && rm celeb.zip
fi
echo "b24ee884bfb316b44d5aeeff014f984cd854d63b504dc720810462158b35db80  $CLF" | sha256sum -c

# Driving: segmentation maps used as control signals.
if [ ! -d _data_semantics ]; then
  curl -fL -o data_semantics.zip https://s3.eu-central-1.amazonaws.com/avg-kitti/data_semantics.zip
  unzip -q data_semantics.zip -d _data_semantics && rm data_semantics.zip
fi

# Mimicry baseline: StyleGAN-XL (ImageNet) and StyleGAN2 (FFHQ).
[ -f $GEN/imagenet256.pkl ] || curl -fL -o $GEN/imagenet256.pkl https://s3.eu-central-1.amazonaws.com/avg-projects/stylegan_xl/models/imagenet256.pkl
[ -f $GEN/stylegan2-ffhq-1024x1024.pkl ] || curl -fL -o $GEN/stylegan2-ffhq-1024x1024.pkl https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan2/versions/1/files/stylegan2-ffhq-1024x1024.pkl

# HyNeA: Driving ControlNet. Gated: request access on Hugging Face, then `huggingface-cli login`.
huggingface-cli download cccccsys/fortuna --include "controlnet_segmentation/*" --local-dir $GEN/fortuna
