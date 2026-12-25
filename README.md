# HyNeA: HyperNet-Adaptation for Diffusion-Based Test Case Generation
Replication package, built on the [SMOO](https://github.com/oliverweissl/SMOO) framework. HyNeA itself consists of:
- `defaults/hynea/`: the testing loop
- `src/manipulator/diffusion_manipulator/*_hynea_manipulator.py` and `hypernets/`: the generation controllers

## Setup
Requires Linux and an NVIDIA GPU (experiments ran on a 48 GB L40S). Run everything from the repository root.
```bash
conda env create -f defaults/hynea/environment.yml && conda activate hynea
bash experiments/download_models.sh   # checkpoints and KITTI segmentation maps
```
Two files need manual steps:
- **Driving ControlNet** ([cccccsys/fortuna](https://huggingface.co/cccccsys/fortuna)) is gated: request access, then run `huggingface-cli login` before the download.
- **CelebA classifier**: request `resnet_celeb_40_single.pth` from _weissl@fortiss.org_ and place it in `models/predictors/`.

Quick check, one ImageNet test case (no manual steps needed):
```bash
python experiments/test_hynea_script.py -o custom -c 963 -n 1
```

## Experiments
Set `GPU=<id>` to choose a device. Each test case is a folder with the seed (`origin_*.png`), the result (`taget_*.png`), the loss per step (`data.csv`), and predictions, runtime and budget (`stats.json`).

| Paper | Command | Output |
|---|---|---|
| RQ1-RQ3, HyNeA | `bash experiments/run_hynea.sh imagenet\|celeba\|yolo` | `defaults/hynea/runs/` |
| RQ4, learning rates | `bash experiments/run_hynea_sweep.sh imagenet\|celeba\|yolo` | `defaults/hynea/_sweep_*/` |
| Seed sensitivity | `bash experiments/run_hynea.sh seeds` | `defaults/hynea/runs/` |
| RQ1-RQ3, Mimicry | `bash experiments/run_mimicry.sh imagenet\|celeba` | `defaults/mimicry/runs/` |

Mimicry needs its own environment (`defaults/mimicry/environment.yml`) and a CUDA toolkit in `/usr/local/cuda`.
For the MRM baseline, use the replication package of Maryam et al. and place it, with its results, in `runs/mrm/`.

## Analysis
Start with `PYTHONPATH=. jupyter lab`. Plots need a LaTeX installation and are written to `experiments/figures/`.

| Paper | Notebook |
|---|---|
| RQ1 | `RQ1_SUTLevel.ipynb`, `RQ1_ImageLevel.ipynb` |
| RQ2 | `RQ2.ipynb`, `RQ2_Flops.ipynb` |
| RQ3 | `RQ3_IM_Stats.ipynb` (survey data: `RQ3_anonymized.csv`) |
| RQ4 | `RQ4_Sweep{IN,CA,YO}.ipynb`, `RQ4_QualCorr.ipynb` (survey data: `RQ4_anonymized.csv`) |
| Seed sensitivity | `Val_SeedVar.ipynb` |
| MRM latent analysis | `Appx.ipynb` |

RQ3 runs from the included survey data; the other RQ notebooks need the experiment outputs.
FID uses ImageNet (`ILSVRC/imagenet-1k`) and driving images (`cccccsys/guericke_dataset_2`), both gated on Hugging Face.

## Citation
TBA
