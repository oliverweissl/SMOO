# HyNeA: HyperNet-Adaptation for Diffusion-Based Test Case Generation

HyNeA generates test images that make a vision model fail. It adapts a small control network on top of a pretrained diffusion model, separately for each test case. This is the replication package of the paper, built on the SMOO framework.

**You need:** Linux, conda, an NVIDIA GPU (we used a 48 GB L40S), and about 30 GB of disk space.

Prefer to let a coding agent do it? Jump to [Ask my agent to set it up](#ask-my-agent-to-set-it-up).

## MODUS

MODUS is the black-box successor of HyNeA. It needs only the outputs of the system under test and searches over *modulations* of a frozen diffusion model: the conditioning of another concept is mixed into selected blocks and denoising steps. It runs in the environment described below.

Every task, system under test, ablation, block selection and pilot runs through one script:

```bash
python experiments/test_modus_script.py search --task imagenet --sut vit --split final --out defaults/modus/runs/imagenet_vit
python experiments/test_modus_script.py blocks --task celeba --out defaults/modus/runs/celeba_blocks
python experiments/test_modus_script.py search --task imagenet --split final --set variant=latents --out defaults/modus/runs/latents
```

The settings of the paper are the defaults. Anything else has to be named with `--set` and is stored in `config.json` next to the results. A folder with results of other settings is refused. Pilot seeds are the default, `--split final` selects the seeds of the reported results.

| Part | Where |
|---|---|
| Procedure (seeds, search loop, block selection) | `defaults/modus/_modus_tester.py` |
| What differs between tasks | `defaults/modus/_tasks.py` |
| Search | `src/optimizer/_modulation_optimizer.py` |
| Modulation, one class per generator | `src/manipulator/diffusion_manipulator/modulation/` |
| Failure margin and visual change | `src/objectives/` (`FailureMargin`, `LPIPS`) |
| Evaluation, tables and figures of the paper | `experiments/evaluate.py`, `vlm_judge.py`, `realism.py`, `paper_tables.py`, `paper_figures.py`, `modus_extras.py` |

The driving task waits for the original ControlNet and has not been run with this script yet.

## Setup

Download this repository, then run all commands from its root folder.

**1. Create the environment**
```bash
conda env create -f defaults/hynea/environment.yml
conda activate hynea
```

**2. Get access to the driving model** (skip this if you do not need the driving task)

Request access to [cccccsys/fortuna](https://huggingface.co/cccccsys/fortuna) on Hugging Face. Once it is granted, log in:
```bash
huggingface-cli login
```

**3. Download the models**
```bash
bash experiments/download_models.sh
```
Without access to the driving model, the last download fails. Everything else is already in place by then.

**4. Check that it works**

Generate one test case for the ImageNet class "pizza":
```bash
python experiments/test_hynea_script.py -o custom -c 963 -n 1
```
The result is a new folder in `defaults/hynea/runs/hynea_custom/`:

| File | Content |
|---|---|
| `origin_963.png` | Generated seed image |
| `taget_<class>.png` | Test case, named after the target class |
| `data.csv` | Losses per step |
| `stats.json` | Predictions, runtime and number of SUT evaluations |

## Run the experiments

| Experiment | Command |
|---|---|
| HyNeA (RQ1, RQ2, RQ3) | `bash experiments/run_hynea.sh imagenet` |
| Learning rates (RQ4) | `bash experiments/run_hynea_sweep.sh imagenet` |
| Seed sensitivity | `bash experiments/run_hynea.sh seeds` |
| Mimicry baseline | `bash experiments/run_mimicry.sh imagenet` |

- Replace `imagenet` with `celeba` or `yolo` (driving) for the other tasks. Mimicry has no driving task.
- Put `GPU=1` in front of a command to use another GPU.
- Full runs take hours to days. On average, one HyNeA test case took us 1 to 4 minutes, and the slowest sweep settings up to 20 minutes.

**Baselines**
- **Mimicry** needs its own environment (`defaults/mimicry/environment.yml`) and a CUDA toolkit in `/usr/local/cuda`.
- **MRM** is not part of this repository. Run the [authors' package](https://github.com/deeptestai/genai_tigs_diversity) and place it, including its results, in `runs/mrm/`.

## Analyze the results

```bash
PYTHONPATH=. jupyter lab
```

| Research question | Notebooks in `experiments/` |
|---|---|
| RQ1 Effectiveness | `RQ1_SUTLevel`, `RQ1_ImageLevel` |
| RQ2 Efficiency | `RQ2`, `RQ2_Flops` |
| RQ3 Validity | `RQ3_IM_Stats` |
| RQ4 Sensitivity | `RQ4_SweepIN`, `RQ4_SweepCA`, `RQ4_SweepYO`, `RQ4_QualCorr` |
| Seed sensitivity | `Val_SeedVar` |
| MRM latent analysis | `Appx` |

- `RQ3_IM_Stats` works right away with the included survey answers. `Appx` needs no data. The others need the results of the experiments above, and RQ1 and RQ2 also need both baselines.
- Plots need a LaTeX installation and are saved to `experiments/figures/`.
- `RQ4_QualCorr` and `RQ4_SweepYO` download datasets that require access on Hugging Face: [ImageNet](https://huggingface.co/datasets/ILSVRC/imagenet-1k) and [driving images](https://huggingface.co/datasets/cccccsys/guericke_dataset_2).

## Ask my agent to set it up

Download this repository yourself, open its folder in a coding agent such as Claude Code, and paste:

```text
Set up this replication package by following README.md. The repository is already
downloaded and you are in its root folder, so do not clone anything.

1. Check the requirements: Linux, conda, an NVIDIA GPU with enough free memory
   (nvidia-smi) and about 30 GB of free disk space. Tell me if something is missing.
2. Create the conda environment from defaults/hynea/environment.yml.
3. Ask me whether I need the driving task. If yes, I have to request access to
   https://huggingface.co/cccccsys/fortuna and run `huggingface-cli login` myself.
   Never ask me to paste my token into the chat.
4. Run experiments/download_models.sh. Without access to the driving model only the
   last download fails, which is fine if I do not need that task.
5. Run the check from step 4 of the setup and show me the origin and target images.
6. Summarize what works, what does not, and which command to run next.

Do not change the code, hyperparameters or package versions to get around an error.
Show me the error and suggest a fix first. Do not start the full experiments without
asking, they take hours to days.
```

## Code overview

| Path | Content |
|---|---|
| `defaults/hynea/` | Testing loop |
| `src/manipulator/diffusion_manipulator/*_hynea_manipulator.py` | Generation controllers, one per diffusion model |
| `src/manipulator/diffusion_manipulator/hypernets/` | Control networks adapted for each test case |
| `experiments/` | Scripts and analysis notebooks |

Everything else belongs to the SMOO framework or the Mimicry baseline.

## Citation
TBA
