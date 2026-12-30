"""Pilot: does another wrong class give a more natural boundary than the second most likely one?

For each of the closest wrong classes the same grid of real mixes is generated (4 start steps, 5 shares). A failure is any wrong prediction.
Per class, the failure with the smallest visual change plus lost class evidence is stored, as the search would choose it.
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path += [str(Path(__file__).resolve().parents[2]), str(Path(__file__).parent), str(Path(__file__).resolve().parents[1])]
from evaluate import group  # noqa: E402
from late_test import Bench  # noqa: E402
from steering import ConvexMix, class_evidence  # noqa: E402


def main(args):
    from torchvision.utils import save_image

    b, out = Bench(args.gpu, args.sut), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for case in args.cases:
        origin, image, logits, states, _ = b.seed(case)
        rivals, rows, shown = [c for c in logits.argsort(descending=True).tolist() if c != origin][: args.rivals], [], [image[0].cpu()]
        with b.half, torch.no_grad():
            final = b.sampler(states[-1], b.table[origin][None], start=len(states) - 1)
        for rank, target in enumerate(rivals):
            space = ConvexMix(b.sampler, b.table[origin][None], b.table[[target]])
            z = space.warm(20)
            with b.half, torch.no_grad():
                latent = space(z, states)
                evidence, seed_evidence = class_evidence(b.sit.model, latent, origin, target), class_evidence(b.sit.model, final, origin, target)[0]
            x = b.decode(latent)
            y, d, r = b.sut(x), b.distance(x, image), b.referee(x).argmax(1)
            e = 1 - (seed_evidence - evidence) / seed_evidence.clamp_min(0.005)
            flip = y.argmax(1) != origin
            cost = (d + (1 - e).clamp_min(0)).where(flip, torch.inf)
            i = cost.argmin().item()
            rows.append({"rank": rank, "target": target, "logits": y.cpu(), "lpips": d.cpu(), "evidence": e.cpu(), "raw": evidence.cpu(), "referee": r.cpu(), "best": i})
            shown.append(x[i].cpu())
            print(f"case {case} class {origin} rival {rank} {target}: flips {int(flip.sum()):2} cost {cost[i]:.2f} lpips {d[i]:.2f} evidence {e[i]:.2f} "
                  f"predicted {y[i].argmax().item()} object kept {bool(flip[i]) and r[i].item() in group(origin)}", flush=True)
        torch.save({"origin": origin, "seed": logits.cpu(), "rows": rows}, out / f"{args.sut}_{case}.pt")
        save_image(torch.stack(shown), out / f"{args.sut}_{case}.png", nrow=9, padding=4, pad_value=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--sut", default="default")
    p.add_argument("--rivals", type=int, default=8)
    p.add_argument("--cases", type=int, nargs="+", default=list(range(20)))
    p.add_argument("--out", default="defaults/hynea/runs/blackbox_rival_pilot")
    main(p.parse_args())
