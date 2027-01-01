"""Realism: kernel Inception distance (KID) between the test cases of a method and real images of the same dataset. Unlike the FID, its estimate does not depend on
the number of images: a hundred real photos have a FID of about 96 to the other photos, but a KID of about 0.

The real images of ImageNet are validation images of the classes that the method covers. Every image is cut to its central square and resized to 224 pixels.
The unbiased estimate with the usual cubic kernel is computed on all images and multiplied by 100.

Run: python realism.py <output .json> <folder with ImageNet validation parquet files> <CelebA parquet file> <folder with driving photos> <task>:<sut>:<method>=<folder> ...
"""

import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path += [str(Path(__file__).parent), str(Path(__file__).resolve().parents[1])]


def square(x):
    side = min(x.shape[-2:])
    top, left = ((n - side) // 2 for n in x.shape[-2:])
    return F.interpolate(x[None, :, top : top + side, left : left + side], (224, 224), mode="bicubic", antialias=True, align_corners=False)[0].clamp(0, 1)


def kid(a, b):
    def kernel(x, y):
        return (x @ y.T / x.shape[1] + 1) ** 3

    m, n, x, y = len(a), len(b), kernel(a, a), kernel(b, b)
    return float((x.sum() - np.trace(x)) / m / (m - 1) + (y.sum() - np.trace(y)) / n / (n - 1) - 2 * kernel(a, b).mean()) * 100


def main(out, imagenet, celeba, driving, *entries):
    import pyarrow.parquet as pq
    from pytorch_fid.inception import InceptionV3

    from evaluate import read
    from vlm_judge import IMAGENET

    net = InceptionV3([3]).cuda().eval()

    @torch.no_grad()
    def features(images):
        x = torch.stack([square(i) for i in images])
        return torch.cat([net(c.cuda())[0].flatten(1).cpu() for c in x.split(50)]).double().numpy()

    def load(source):
        return torch.from_numpy(np.array(Image.open(source).convert("RGB"))).permute(2, 0, 1).float() / 255

    photos, labels = [], []
    for file in sorted(Path(imagenet).glob("*.parquet")):
        table = pq.read_table(file)
        pick = [i for i, c in enumerate(table["label"].to_pylist()) if c in IMAGENET]
        labels += [table["label"][i].as_py() for i in pick]
        photos += [load(io.BytesIO(table["image"][i].as_py()["bytes"])) for i in pick]
    table, labels = pq.read_table(celeba), np.array(labels)
    real = {"imagenet": features(photos), "celeba": features([load(io.BytesIO(table["image"][i].as_py()["bytes"])) for i in range(1000)]),
            "driving": features([load(f) for f in sorted(Path(driving).glob("*.jpg"))])}
    order, report = np.random.default_rng(0).permutation(len(labels)), {}
    print("real ImageNet images against each other", round(kid(real["imagenet"][order[:100]], real["imagenet"][order[100:]]), 2), {k: len(v) for k, v in real.items()})
    for entry in entries:
        key, folder = entry.split("=", 1)
        task, cases = key.split(":")[0], read(Path(folder))
        reference = real[task][np.isin(labels, [c.label for c in cases])] if task == "imagenet" else real[task]
        report[key] = {k: kid(features([getattr(c, k) for c in cases]), reference) for k in ("seed", "result")}
        print(key, len(cases), {k: round(v, 2) for k, v in report[key].items()}, flush=True)
    Path(out).write_text(json.dumps(report))


if __name__ == "__main__":
    main(*sys.argv[1:])
