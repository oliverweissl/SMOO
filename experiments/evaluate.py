"""The one evaluation for all methods. Every test case of every method goes through the same code, no case is left out.

Stored logits are not used: the SUT classifies the stored seed and result images again. Nothing is normalized, filtered or weighted.
A reader only turns the files of a method into test cases (class, seed image, result image, evaluations, runtime).

Usage: python experiments/evaluate.py --task imagenet --sut default Mimicry=<folder> HyNeA=<folder> GIFTbench=<folder>
"""

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torchvision.transforms.v2.functional import center_crop, resize

sys.path.append(str(Path(__file__).resolve().parents[1]))
SIZE = 256  # Every image is compared at this size, all generators but the one of GIFTbench produce it or larger faces.
# Broad objects a human can tell apart. Decision of the user (2026-12-30): a result is still valid if the species is unclear but, for example,
# a shark is still visible. Classes that are not listed form their own group. Used for all methods.
GROUPS = [{2, 3, 4}, {5, 6}, {7, 8}]  # Sharks, rays, chickens.


def group(label: int) -> set[int]:
    return next((g for g in GROUPS if label in g), {label})


@dataclass
class Case:
    """One test case, images in [0, 1] with shape [3, H, W]."""

    label: int
    seed: Tensor
    result: Tensor
    evaluations: float
    runtime: float
    first_failure: float  # Evaluations until the first failure. Methods that stop at it have no other value.


def read_png(path: Path) -> Tensor:
    return torch.from_numpy(np.array(Image.open(path).convert("RGB"))).permute(2, 0, 1).float() / 255


def read_smoo(folder: Path) -> list[Case]:
    """Mimicry and HyNeA: one folder per test case. Evaluations include the sampling of seeds if it was recorded."""
    cases = []
    for file in sorted(folder.glob("*class_*/stats.json")):
        stats, d = json.loads(file.read_text()), file.parent
        (seed,), (result,) = d.glob("origin_*.png"), [*d.glob("best_*.png"), *d.glob("taget_*.png")]
        evaluations = sum(stats.get(k, 0) for k in ("budget_used", "w0_trials", "wn_trials"))
        first = next((h["used"] + stats["seed_trials"] for h in stats.get("curve", []) if h["best_lpips"] is not None), evaluations)
        cases.append(Case(int(re.search(r"class_(\d+)", d.name).group(1)), read_png(seed), read_png(result), evaluations, stats["runtime"], first))
    return cases


def read_gift(folder: Path) -> list[Case]:
    """GIFTbench stores the cropped and normalized classifier input as result, so this is undone, and the seed is cropped alike."""
    from torchvision.models import get_model_weights

    from models.predictors.load import IMAGENET_SUTS
    from src.sut import ImageNetPreprocessing

    model, weights = IMAGENET_SUTS[{"test_eff": "eff", "test_vit": "vit"}.get(folder.name, "default")]
    published = get_model_weights(model)[weights].transforms()

    mean, std = (torch.tensor(v)[:, None, None] for v in (ImageNetPreprocessing.MEAN, ImageNetPreprocessing.STD))
    cases = []
    for file in sorted(folder.glob("perturbresult/results_*.json")):
        stats = json.loads(file.read_text())
        i, label = re.search(r"results_(\d+)_(\d+)", file.name).groups()
        results = sorted(folder.glob(f"generated_images/image_{i}_iteration*_X{label}_*.npy"), key=lambda p: p.stat().st_mtime)
        result = (torch.from_numpy(np.load(results[-1])).float().squeeze(0) * std + mean).clamp(0, 1)
        (seed,) = folder.glob(f"image_{i}_X{label}_*.png")
        cases.append(Case(int(label), center_crop(resize(read_png(seed), published.resize_size, published.interpolation, antialias=True).clamp(0, 1),
                                                 published.crop_size), result,
                          stats["budget"], stats["runtime_seconds"], stats["budget"]))
    return cases


def read_gift_png(folder: Path) -> list[Case]:
    """GIFTbench on CelebA and Driving: stored images are in [0, 1] and not cropped."""
    cases, celeba = [], (folder / "perturb-result").exists()
    for file in sorted((folder if celeba else folder / "perturbresult").glob("results_*.json")):
        stats = json.loads(file.read_text())
        i, label = re.search(r"results_(\d+)_(\d+)", file.name).groups()
        if celeba:  # Results are counted per attribute, images over all attributes.
            i = sorted(int(p.name.split("_")[1]) for p in folder.glob(f"image_*_X{label}_*.png"))[int(i)]
        pattern = f"perturb-result/image_{i}_iteration*_X{label}_*.png" if celeba else f"generated_images/image_{i}_iteration*_X{label}_*.npy"
        result = max(folder.glob(pattern), key=lambda p: p.stat().st_mtime)
        assert not celeba or f"_iteration{stats['generations_completed']}_" in result.name, f"{file} does not belong to {result}."
        (seed,) = folder.glob(f"image_{i}_X{label}_*.png")
        cases.append(Case(int(label), read_png(seed), read_png(result) if celeba else torch.from_numpy(np.load(result)).float().clamp(0, 1),
                          stats["budget"], stats["runtime_seconds"], stats["budget"]))
    return cases


def read(folder: Path) -> list[Case]:
    if (folder / "perturb-result").exists() or "yolo_sd" in str(folder):
        return read_gift_png(folder)
    return read_gift(folder) if (folder / "perturbresult").exists() else read_smoo(folder)


class Detector(torch.nn.Module):
    """YOLOv8. Returns the classes of the five most confident candidates."""

    def __init__(self) -> None:
        super().__init__()
        from ultralytics import YOLO

        self.model = YOLO("yolov8n.pt").model

    def forward(self, x: Tensor) -> Tensor:
        confidence = self.model(x)[0][:, 4:84]
        top = confidence.max(1).values.topk(5).indices
        return confidence.gather(2, top[:, None].expand(-1, 80, -1)).argmax(1)


def spread(cases: list[Case], device) -> dict[str, np.ndarray]:
    """Diversity of the results and difference in spread between seeds and results. One value per method, not per test case."""
    from torchvision.models import resnet50
    from torchvision.transforms.v2.functional import normalize

    model = resnet50(weights="IMAGENET1K_V1").eval().to(device)
    model.fc = torch.nn.Identity()

    def variance(images):
        x = [normalize(center_crop(resize(i, [256], antialias=True).clamp(0, 1), [224, 224]), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]) for i in images]
        with torch.no_grad():
            return torch.cat([model(torch.stack(x[i : i + 32]).to(device)) for i in range(0, len(x), 32)]).var(0)

    before, after = variance([c.seed for c in cases]), variance([c.result for c in cases])
    return {"diversity": np.array([after.mean().item()]), "trace_difference": np.array([(before - after).abs().sum().item()])}


def evaluate(cases: list[Case], task: str, sut, referee, lpips) -> dict[str, np.ndarray]:
    """All measures per test case."""
    from sewar import msssim

    rows = []
    for c in cases:
        with torch.no_grad():
            before, after = (sut(x[None].to(lpips.device))[0].float().cpu() for x in (c.seed, c.result))
            a, b = (resize(x, [SIZE, SIZE], antialias=True).clamp(0, 1) for x in (c.seed, c.result))
            row = {"evaluations": c.evaluations, "first_failure": c.first_failure, "runtime": c.runtime,
                   "lpips": lpips(a[None].to(lpips.device) * 2 - 1, b[None].to(lpips.device) * 2 - 1).item(),
                   "ms_ssim": float(np.real(msssim(*((x.permute(1, 2, 0) * 255).round().byte().numpy() for x in (a, b)))))}
            if task == "imagenet":
                ranking = before.argsort(descending=True).tolist()
                row |= {"seed_correct": ranking[0] == c.label, "flip": after.argmax().item() != ranking[0],
                        "second_class": after.argmax().item() == ranking[1]}
                for name, x in (("referee_seed", c.seed), ("referee_result", c.result)):
                    seen = referee(x[None].to(lpips.device))[0].argmax().item()
                    row[name] = seen == c.label
                row["valid_flip"] = row["flip"] and row["referee_result"]
                row["object_flip"] = row["flip"] and seen in group(c.label)  # seen: class of the result according to the referee.
            elif task == "driving":  # The object was among the five most confident candidates and is no longer.
                row["seed_correct"] = (before == c.label).any().item()
                row["flip"] = row["seed_correct"] and not (after == c.label).any().item()
            else:
                changed = (before > 0) != (after > 0)
                row |= {"seed_value": (before[c.label] > 0).item(), "flip": changed[c.label].item(), "others_changed": (changed.sum() - changed[c.label].int()).item() / (len(changed) - 1)}
        if torch.equal(c.seed, c.result):  # The search found no failure and returned the seed, so there is no test case whose distance could be measured.
            row |= {k: float("nan") for k in ("lpips", "ms_ssim", "others_changed") if k in row}
        rows.append(row)
    return {k: np.array([r[k] for r in rows], dtype=float) for k in rows[0]} | spread([c for c in cases if not torch.equal(c.seed, c.result)], lpips.device)


def main(args):
    import lpips as lpips_package

    from models.predictors.load import load_celeba_classifier, load_imagenet_classifier

    device = torch.device(args.device)
    metric = lpips_package.LPIPS(net="vgg", verbose=False).eval().to(device)
    metric.device = device
    imagenet = args.task == "imagenet"
    sut = (load_imagenet_classifier(args.sut) if imagenet else load_celeba_classifier() if args.task == "celeba" else Detector()).eval().to(device)
    # An independent classifier says whether the original class is still visible. It is no replacement for humans.
    referee = load_imagenet_classifier("eff" if args.sut == "vit" else "vit").eval().to(device) if imagenet else None
    report = {}
    for entry in args.methods:
        name, folder = entry.split("=", 1)
        values = evaluate(read(Path(folder)), args.task, sut, referee, metric)
        report[name] = {k: v.tolist() for k, v in values.items()}
        print(f"\n{name} ({args.task}, {args.sut}), n = {len(values['flip'])}")
        for k, v in values.items():
            print(f"  {k:15} mean {np.nanmean(v):9.3f}  sd {np.nanstd(v):9.3f}  median {np.nanmedian(v):9.3f}")
    if args.out:
        Path(args.out).write_text(json.dumps(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("methods", nargs="+", help="<name>=<folder with the test cases>")
    p.add_argument("--task", choices=["imagenet", "celeba", "driving"], default="imagenet")
    p.add_argument("--sut", choices=["default", "eff", "vit"], default="default")
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--out", help="File for the values per test case")
    main(p.parse_args())
