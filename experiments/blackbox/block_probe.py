"""Quick check for ImageNet: which and how many transformer blocks have to receive the mixed class embedding? The other blocks keep the class of the seed.
Every wrong class once at full share, from the first and from the third phase on, no search, pilot seeds only.
Run: python block_probe.py <output .json> [first last]...   (sets of blocks, default: quarters and growing sets from both ends and from the middle)
"""

import json
import sys
from pathlib import Path

import torch

sys.path += [str(Path(__file__).resolve().parents[2]), str(Path(__file__).parent), str(Path(__file__).resolve().parents[1])]
from late_test import Bench  # noqa: E402
from steering import ConvexMix  # noqa: E402

SEEDS, SEED_BASE, STARTS = 20, 2 * 10**6, (0, 2)


@torch.no_grad()
def main(out: Path) -> None:
    b, rows = Bench(0, "default", 20), []
    n = len(b.sampler.model.blocks)
    q = n // 4
    sets = {f"{i * q}-{(i + 1) * q - 1}": range(i * q, (i + 1) * q) for i in range(4)}
    sets |= {f"first {k * q}": range(k * q) for k in (2, 3)} | {f"last {k * q}": range(n - k * q, n) for k in (2, 3)} | {f"middle {2 * q}": range(q, 3 * q), "all": range(n)}
    for case in range(SEEDS):
        origin, image, logits, states, _ = b.seed(case, SEED_BASE)
        others = [c for c in logits.argsort(descending=True).tolist() if c != origin][:8]
        space, b.sampler.base = ConvexMix(b.sampler, b.table[origin][None], b.table[others]), b.table[origin][None]
        z = torch.zeros(16, 4, 8, device=b.device)
        for i in range(16):
            z[i, STARTS[i // 8] :, i % 8] = 1
        for name, blocks in sets.items():
            b.sampler.blocks = None if name == "all" else set(blocks)
            with b.half:
                latent = space(z.flatten(1), states, 16)
            x = b.decode(latent)
            answer, change = b.sut(x), b.distance(x, image)
            kept = b.referee(x.to(b.device)).argmax(1) == origin
            for i in range(16):
                rows.append({"case": case, "blocks": name, "start": STARTS[i // 8], "flip": answer[i].argmax().item() != origin, "lpips": change[i].item(), "kept": kept[i].item()})
        b.sampler.blocks = None
        out.write_text(json.dumps(rows))
    for start in STARTS:
        for name in sets:
            r = [x for x in rows if x["blocks"] == name and x["start"] == start]
            f = [x for x in r if x["flip"]]
            print(f"start phase {start} blocks {name:10} seeds with a flip {len({x['case'] for x in f}) / SEEDS:.2f} flips {len(f) / len(r):.2f} "
                  f"lpips of flips {sum(x['lpips'] for x in f) / max(len(f), 1):.3f} class kept among flips {sum(x['kept'] for x in f) / max(len(f), 1):.2f}", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
