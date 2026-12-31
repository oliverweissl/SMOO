"""Class the SUT predicts for the seed and the result of every ImageNet test case. vlm_judge.py needs it for the answer options, paper_tables.py for the variety of failures.

Run: python sut_predictions.py <output .json> imagenet:<sut>:<method>=<folder> ...   (sut "ablation": versions of the method on the default SUT)
"""

import json
import sys
from pathlib import Path

import torch
from torchvision.models import ResNet50_Weights

sys.path += [str(Path(__file__).parent), str(Path(__file__).resolve().parents[1])]


@torch.no_grad()
def main(out: str, args: list[str]) -> None:
    from evaluate import read
    from models.predictors.load import load_imagenet_classifier

    report, suts = {"names": ResNet50_Weights.DEFAULT.meta["categories"]}, {}
    for entry in args:
        key, folder = entry.split("=", 1)
        sut = key.split(":")[1].replace("ablation", "default")
        suts[sut] = suts.get(sut) or load_imagenet_classifier(sut).eval().cuda()
        cases = read(Path(folder))
        report[key] = {"label": [c.label for c in cases]} | {k: [suts[sut](getattr(c, k)[None].cuda())[0].argmax().item() for c in cases] for k in ("seed", "result")}
        print(key, len(cases), flush=True)
    Path(out).write_text(json.dumps(report))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
