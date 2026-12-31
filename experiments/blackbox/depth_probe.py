"""Quick check for choosing how many blocks to steer: every attribute direction once at full share from the first step, without any search.
That is eight SUT evaluations per face and depth. Uses the pilot faces, which differ from the test cases. Also renders the example images of the depth figure:
the direction of the tested attribute at full share from the second phase on, for the first test case of two attributes.
Run once per depth: python depth_probe.py <depth> <folder of run_final_celeba.sh>
"""

import json
import sys
from argparse import Namespace
from pathlib import Path

import torch

sys.path += [str(Path(__file__).resolve().parents[2]), str(Path(__file__).parent), str(Path(__file__).resolve().parents[1])]
from task_loop import CelebA, Mix  # noqa: E402
from torchvision.utils import save_image  # noqa: E402

PILOT_FACES, PILOT_SEED, FINAL_SEED, EXAMPLES = 20, 2 * 10**6, 2 * 10**7, {"Bangs": 9, "Smiling": 8}


@torch.no_grad()
def main(depth: int, folder: Path) -> None:
    device = torch.device("cuda:0")
    task = CelebA(device, 20, Namespace(same=False, gamma=2.0, own=True, level=depth, bank=1024, out=folder / f"depth_{depth}"))
    space, labels, faces, out = Mix(task.render, 8, device), list(task.CLASSES), [], folder / "probe"
    out.mkdir(exist_ok=True)

    def path(concept, phase):
        z = torch.zeros(1, 4, 8, device=device)
        z[:, phase:, concept] = 1
        return z.flatten(1)

    for case in range(0 if (out / f"depth_{depth}.json").exists() else PILOT_FACES):
        label = labels[case % len(labels)]
        task.seed(label, torch.Generator(device).manual_seed(PILOT_SEED + case))
        logits = task.sut(space(torch.cat([path(j, 0) for j in range(8)]), 20))
        faces.append({"case": case, "label": label, "flips": (task.gain(label)(logits) > 0).tolist()})
    for name, case in EXAMPLES.items():
        assert task.CLASSES[labels[case % len(labels)]] == name
        seed = task.seed(labels[case % len(labels)], torch.Generator(device).manual_seed(FINAL_SEED + case))[0]
        save_image(seed, out / f"{name}_seed.png")
        save_image(space(path(0, 1), 1), out / f"{name}_{depth}.png")
    if not faces:  # The check is done already, only the images were rendered again.
        return
    (out / f"depth_{depth}.json").write_text(json.dumps(faces))
    print(depth, "faces with a flip", sum(any(f["flips"]) for f in faces), "of", len(faces), "flips", sum(sum(f["flips"]) for f in faces), "of", 8 * len(faces))


if __name__ == "__main__":
    main(int(sys.argv[1]), Path(sys.argv[2]))
