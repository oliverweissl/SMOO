"""Images for the figure that explains the modulation: one seed, one concept, two start steps, growing share (pilot case 4, WideResNet)."""

import json
import sys
from pathlib import Path

import torch

sys.path += [str(Path(__file__).resolve().parents[2]), str(Path(__file__).parent)]
from late_test import Bench  # noqa: E402
from space_test import pick_target  # noqa: E402
from torchvision.transforms.functional import to_pil_image  # noqa: E402
from torchvision.models import Wide_ResNet50_2_Weights  # noqa: E402

names = Wide_ResNet50_2_Weights.IMAGENET1K_V2.meta["categories"]
out, shares = Path(sys.argv[1]), [0.3, 0.45, 0.6, 0.8, 1.0]
out.mkdir(parents=True, exist_ok=True)
b = Bench(0)
origin, image, logits, states, _ = b.seed(4)
target, y, report = pick_target(logits, origin), b.table[origin][None], {}
to_pil_image(image[0].cpu()).save(out / "seed.jpg", quality=92)
for start in (0, 8):
    w = torch.tensor(shares, device=b.device)[:, None]
    moved = y + w * (b.table[target] - y)
    with torch.no_grad(), b.half:
        z = b.sampler(states[start].expand(len(w), -1, -1, -1), lambda i: moved, start=start)
    x = b.decode(z)
    for s, img, p, d in zip(shares, x, b.sut(x).argmax(1).tolist(), b.distance(x, image).tolist()):
        to_pil_image(img.cpu()).save(out / f"step{start}_{round(s * 100)}.jpg", quality=92)
        report[f"step{start}_{round(s * 100)}"] = (names[p], round(d, 2))
print(json.dumps({"seed": names[origin], "target": names[target], **report}, indent=0))
