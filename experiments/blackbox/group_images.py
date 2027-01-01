"""Example images for the figure on single groups of blocks: one concept at full share from the first step, given to one group at a time.
The concept is the wrong class with the highest logit (ImageNet) or the direction of the tested attribute (CelebA), pilot seeds only.
Run: python group_images.py <folder with bank_1024.pt and directions_1024_3_own.pt> <output folder>"""

import sys
from argparse import Namespace
from pathlib import Path

import torch
from torchvision.utils import save_image

sys.path += [str(Path(__file__).resolve().parents[2]), str(Path(__file__).parent), str(Path(__file__).resolve().parents[1])]
from late_test import Bench  # noqa: E402
from steering import ConvexMix  # noqa: E402
from task_loop import CelebA, Mix  # noqa: E402


@torch.no_grad()
def main(bank: Path, out: Path) -> None:
    device = torch.device("cuda:0")
    b, z = Bench(0, "default", 8), torch.zeros(1, 4, 8, device=device)
    z[:, :, 0] = 1
    for name, case in (("Shark", 3), ("Bear", 8)):
        b.sampler.blocks = None
        origin, image, logits, states, _ = b.seed(case, 2 * 10**6)
        others = [c for c in logits.argsort(descending=True).tolist() if c != origin][:8]
        space, b.sampler.base = ConvexMix(b.sampler, b.table[origin][None], b.table[others]), b.table[origin][None]
        save_image(image, out / f"{name}_seed.png")
        for g in range(4):
            b.sampler.blocks = set(range(7 * g, 7 * g + 7))
            with b.half:
                latent = space(z.flatten(1), states, 8)
            x = b.decode(latent)
            save_image(x, out / f"{name}_{g}.png")
            print(name, "class", origin, "blocks", 7 * g, "to", 7 * g + 6, "prediction", b.sut(x).argmax().item(), "concept", others[0], flush=True)
    del b
    torch.cuda.empty_cache()
    task = CelebA(device, 8, Namespace(same=False, gamma=2.0, own=True, level=3, bank=1024, out=bank, free=True))
    space, labels = Mix(task.render, 8, device), list(task.CLASSES)
    for name, case in (("Bangs", 9), ("Smiling", 8)):
        label, task.groups = labels[case % len(labels)], None
        image = task.seed(label, torch.Generator(device).manual_seed(2 * 10**6 + case))[0]
        save_image(image, out / f"{name}_seed.png")
        for g in range(4):  # Hooks 0 to 3 are the blocks in the order of the network: down -3, down -2, down -1, bottleneck.
            task.groups = (g,)
            x = space(z.flatten(1), 8)
            save_image(x, out / f"{name}_{g}.png")
            print(name, task.CLASSES[label], "group", g, "flipped", (task.gain(label)(task.sut(x)) > 0).item(), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
