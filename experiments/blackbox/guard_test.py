"""Pilot: does the generator itself see whether the original class is still there?

A class-conditional diffusion model denoises an image better under the class it shows. For flipped images of several spaces, the errors
under the original class and under the class the SUT predicts are compared, and stored next to the verdicts of two classifiers.
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path += [str(Path(__file__).resolve().parents[2]), str(Path(__file__).parent)]
from full_loop import SIGMA  # noqa: E402
from late_test import Bench  # noqa: E402

TIMES = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


@torch.no_grad()
def errors(b, latents, classes, times=TIMES, noises=2, batch=64):
    """Denoising error [image, class, time] of clean latents under each class, same noise for all of them."""
    m, g = b.sit.model, torch.Generator(b.device).manual_seed(0)
    eps = torch.randn(noises, *latents.shape[1:], generator=g, device=b.device)
    out = torch.zeros(len(latents), classes.size(1), len(times), device=b.device)
    jobs = [(i, c, t, n) for i in range(len(latents)) for c in range(classes.size(1)) for t in range(len(times)) for n in range(noises)]
    for s in range(0, len(jobs), batch):
        i, c, t, n = torch.tensor(jobs[s : s + batch], device=b.device).T
        time = torch.tensor(times, device=b.device)[t]
        x0, e = latents[i].float(), eps[n]
        xt = (1 - time.view(-1, 1, 1, 1)) * x0 + time.view(-1, 1, 1, 1) * e
        with b.half:
            h, y = m.x_embedder(xt) + m.pos_embed, m.t_embedder(time) + b.table[classes[i, c]]
            for block in m.blocks:
                h = block(h, y)
            v = m.unpatchify(m.final_layer(h, y))
        out.index_put_((i, c, t), ((v.float() - (e - x0)) ** 2).flatten(1).mean(1) / noises, accumulate=True)
    return out


def main(args):
    from models.predictors.load import load_imagenet_classifier

    b, out = Bench(args.gpu), Path(args.out)
    second = load_imagenet_classifier("eff").eval().to(b.device)
    out.mkdir(parents=True, exist_ok=True)
    for case in args.cases:
        origin, image, logits, states, _ = b.seed(case)
        keep = {k: [] for k in ("latent", "pred", "vit", "eff", "lpips", "space")}
        for j, (name, start) in enumerate(args_spaces):
            space, g = b.space(name, start, logits, origin), torch.Generator(b.device).manual_seed(100 + case)
            s = {"mix": 0.4, **SIGMA}[name] * 50 / (50 - start) * 2 ** (torch.rand(args.samples, 1, generator=g, device=b.device) * 3)
            z = s * torch.randn(args.samples, space.k, generator=g, device=b.device)
            with torch.no_grad(), b.half:
                latent = torch.cat([space(c, states[start], b.table[origin][None]) for c in z.split(16)])
            x = b.decode(latent) if len(latent) <= 16 else torch.cat([b.decode(c) for c in latent.split(16)])
            pred = b.sut(x).argmax(1)
            f = pred != origin
            if f.any():
                for k, v in (("latent", latent), ("pred", pred), ("vit", b.referee(x).argmax(1)), ("eff", b.run(second, x).argmax(1)),
                             ("lpips", b.distance(x, image)), ("space", torch.full_like(pred, j))):
                    keep[k].append(v[f])
        keep = {k: torch.cat(v) for k, v in keep.items()}
        classes = torch.stack([torch.full_like(keep["pred"], origin), keep["pred"]], 1)
        keep["errors"] = errors(b, keep["latent"], classes)
        torch.save({"origin": origin, **{k: v.float().cpu() for k, v in keep.items()}}, out / f"{case}.pt")
        print("case", case, len(keep["pred"]), flush=True)


args_spaces = [("mix", 5), ("mix", 15), ("mix", 30), ("lora", 0), ("shift", 15)]

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--cases", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--out", default="defaults/hynea/runs/blackbox_guard_pilot")
    main(p.parse_args())
