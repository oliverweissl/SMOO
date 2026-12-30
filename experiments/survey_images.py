"""Draws the images of the human study (RQ3, ImageNet, WideResNet) in the design of the first study.

Two batches. Each has one image per class and method (10 MODUS, 10 Mimicry, 2 GIFTbench) and one attention check, so 23 images with two questions each.
Images are drawn at random with a fixed seed from all test cases with a changed prediction, by the same rule for every method, and nobody picks by hand.
Written before the final runs were finished (2026-12-30). File names do not reveal the method, the key is in batch_<n>_key.csv and is not for the raters.

Usage: python survey_images.py <output dir> <evaluation json> MODUS=<folder> Mimicry=<folder> GIFTbench=<folder>
"""

import csv
import json
import random
import sys
from pathlib import Path

from torchvision.transforms.v2.functional import resize
from torchvision.utils import save_image

sys.path.append(str(Path(__file__).parent))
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
    for b, batch in enumerate(batches, 1):
        folder = out / f"batch_{b}"
        folder.mkdir(parents=True)  # Fails if it exists, a published selection is never overwritten.
        rng.shuffle(batch)
        with open(out / f"batch_{b}_questions.csv", "w", newline="") as q, open(out / f"batch_{b}_key.csv", "w", newline="") as k:
            questions, key = csv.writer(q), csv.writer(k)
            questions.writerow(["image", "question_1", "question_2"])
            key.writerow(["image", "method", "class", "case", "expected_answer"])
            for n, (image, name, method, label, i, expected) in enumerate(batch, 1):
                file = f"{n:02d}.png"
                save_image(resize(image, [SIZE, SIZE], antialias=True).clamp(0, 1), folder / file)
                questions.writerow([file, "How realistic is the image to you? (1 is very low realism, 5 is could happen in the real world)",
                                    f"Do you see {name} in the image? (Yes / No / Unsure)"])
                key.writerow([file, method, label, i, expected])
        print(f"batch {b}: {len(batch)} images")


if __name__ == "__main__":
    main()
