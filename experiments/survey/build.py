"""Draws the images of the human study (RQ3, ImageNet, WideResNet) in the design of the first study.

Two batches. Each has one image per class and method (10 MODUS, 10 Mimicry, 2 GIFTbench) and one attention check, so 23 images with two questions each.
Images are drawn at random with a fixed seed from all test cases with a changed prediction, by the same rule for every method, and nobody picks by hand.
Written before the final runs were finished (2026-12-30). <output dir>/site is the website (GitHub Pages). Its file names do not reveal the method;
key.csv does and must not be published before the study is over.

Usage: python build.py <output dir> <evaluation json> MODUS=<folder> Mimicry=<folder> GIFTbench=<folder>
"""

import csv
import json
import random
import secrets
import shutil
import sys
from pathlib import Path

from torchvision.transforms.v2.functional import resize
from torchvision.utils import save_image

sys.path.append(str(Path(__file__).parents[1]))
from evaluate import read  # noqa: E402

CLASSES = {1: "a goldfish", 2: "a great white shark", 3: "a tiger shark", 4: "a hammerhead shark", 5: "an electric ray", 6: "a stingray", 7: "a rooster",
           8: "a hen", 850: "a teddy bear", 963: "a pizza"}
BATCHES, SIZE, SEED = 2, 256, 2027


def main():
    out, report, rng = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), random.Random(SEED)
    batches = [[] for _ in range(BATCHES)]
    for method, folder in (a.split("=", 1) for a in sys.argv[3:]):
        cases, flip = read(Path(folder)), report[method]["flip"]
        assert len(cases) == len(flip), f"{method}: the evaluation does not belong to this folder."
        for label, name in CLASSES.items():
            pool = [i for i, c in enumerate(cases) if c.label == label and flip[i]]
            if not pool and not any(c.label == label for c in cases):
                continue  # GIFTbench supports two classes only.
            for batch, i in zip(batches, rng.sample(pool, BATCHES), strict=True):  # Another image in every batch.
                batch.append((cases[i].result, name, method, label, i, ""))
            if method == "MODUS" and label == 963:  # Attention check: an unchanged pizza, asked for a goldfish.
                for batch in batches:
                    batch.append((cases[rng.choice(pool)].seed, CLASSES[1], "attention", label, "", "No"))
    images, site = out / "site/images", []
    images.mkdir(parents=True)  # Fails if it exists, a published selection is never overwritten.
    for file in ("index.html", "config.js"):
        shutil.copy(Path(__file__).parent / file, out / "site" / file)
    (out / "site/.nojekyll").touch()
    with open(out / "key.csv", "w", newline="") as f:
        key = csv.writer(f)
        key.writerow(["item", "batch", "method", "class", "case", "expected_answer"])
        for b, batch in enumerate(batches, 1):
            rng.shuffle(batch)
            site.append([])
            for image, name, method, label, i, expected in batch:
                item = "i" + secrets.token_hex(5)
                save_image(resize(image, [SIZE, SIZE], antialias=True).clamp(0, 1), images / f"{item}.png")
                site[-1].append({"id": item, "object": name})
                key.writerow([item, b, method, label, i, expected])
            print(f"batch {b}: {len(batch)} images")
    (out / "site/items.json").write_text(json.dumps({"batches": site}))


if __name__ == "__main__":
    main()
