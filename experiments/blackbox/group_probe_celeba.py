"""Quick check for CelebA with single groups of blocks: every direction once at full share from the first step, 20 pilot faces, no search.
Same check as block_probe.py for ImageNet. Groups: the bottleneck and the three deepest down blocks, alone and in every combination.
Run: python group_probe_celeba.py <folder with bank_1024.pt> <output .json>
"""

import json
import sys
from argparse import Namespace
from itertools import combinations
from pathlib import Path

import lpips
import torch

sys.path += [str(Path(__file__).resolve().parents[2]), str(Path(__file__).parent), str(Path(__file__).resolve().parents[1])]
from task_loop import CelebA, Mix  # noqa: E402

NAMES = ["down-3", "down-2", "down-1", "bottleneck"]  # In the order of the hooks.


@torch.no_grad()
def main(folder: Path, out: Path) -> None:
    device = torch.device("cuda:0")
    task = CelebA(device, 8, Namespace(same=False, gamma=2.0, own=True, level=3, bank=1024, out=folder, free=True))
    space, labels, metric, rows = Mix(task.render, 8, device), list(task.CLASSES), lpips.LPIPS(net="vgg", verbose=False).eval().to(device), []
    z = torch.zeros(8, 4, 8, device=device)
    for j in range(8):
        z[j, :, j] = 1
    sets = [c for k in range(1, 5) for c in combinations(range(4), k)]
    for case in range(20):
        label = labels[case % len(labels)]
        task.groups = None
        image = task.seed(label, torch.Generator(device).manual_seed(2 * 10**6 + case))[0]
        for groups in sets:
            task.groups = groups
            x = space(z.flatten(1), 8)
            flips, change = task.gain(label)(task.sut(x)) > 0, metric(x * 2 - 1, image.expand(8, -1, -1, -1) * 2 - 1).flatten()
            rows += [{"case": case, "blocks": "+".join(NAMES[g] for g in groups), "flip": f, "lpips": d} for f, d in zip(flips.tolist(), change.tolist())]
        out.write_text(json.dumps(rows))
    for name in dict.fromkeys(r["blocks"] for r in rows):
        r = [x for x in rows if x["blocks"] == name]
        f = [x for x in r if x["flip"]]
        print(f"{name:35} faces with a flip {len({x['case'] for x in f}) / 20:.2f} flips {len(f) / len(r):.2f} lpips of flips {sum(x['lpips'] for x in f) / max(len(f), 1):.3f}", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
