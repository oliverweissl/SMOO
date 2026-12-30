"""Pilot test of two changes to full_loop.py: rounds of 20 instead of 100 images, and shrinking the change after the first hit.

Uses the pilot seeds, never the final ones. Each stage is stored as its own arm, so evaluate.py can read all of them:
<method>20_first is the first hit, projector20_plus<n> the smallest change after n further evaluations.
"""

import argparse
import json
import sys
from pathlib import Path
from time import time

import torch

sys.path += [str(Path(__file__).resolve().parents[2]), str(Path(__file__).parent)]
from full_loop import SIGMA, lead, rival  # noqa: E402
from space_test import CLASSES, pick_target  # noqa: E402
from steering import Projector, Sampler, Space, contrast  # noqa: E402


def search(images, sut, k, seed_logits, target, sigma, gen, method, budget=2500, pop=20, top=8, window=200):
    """As full_loop.search, but the proposal uses the last `window` samples because one small round is too few to fit."""
    device = seed_logits.device
    anchor, anchor_logits, best = torch.zeros(k, device=device), seed_logits, lead(seed_logits[None], target)[0]
    direction, scale, used = None, sigma, 0
    zs, ls, ss = torch.empty(0, k, device=device), torch.empty(0, len(seed_logits), device=device), torch.empty(0, 1, device=device)
    while used < budget:
        n = min(pop, budget - used)
        strength = scale * 2 ** (torch.rand(n, 1, generator=gen, device=device) * 3 - 1)
        step = strength * torch.randn(n, k, generator=gen, device=device)
        if direction is not None:
            along = torch.rand(n, 1, generator=gen, device=device) * 2 * (torch.arange(n, device=device) % 2 == 0)[:, None]
            step = step + along * strength * k**0.5 * direction
        z = anchor + step
        x = images(z)
        logits = sut(x)
        used += n
        score = lead(logits, target)
        if (score > 0).any():
            return z, x, logits, score > 0, used
        zs, ls, ss = (torch.cat(p)[-window:] for p in ((zs, z), (ls, logits), (ss, strength)))
        scores = lead(ls, target)
        quarter = scores.topk(max(len(zs) // 4, 1)).indices
        scale = min(max(ss[quarter].log().median().exp().item(), sigma / 8), sigma * 16)
        if score.max() > best:
            i = score.argmax()
            best, anchor, anchor_logits = score[i], z[i], logits[i]
        if method == "projector":
            classes = anchor_logits.topk(top).indices
            if target not in classes:
                classes[-1] = target
            want = contrast(anchor_logits, classes, rival(anchor_logits, target), target)
            direction = Projector(zs, ls[:, classes] - seed_logits[classes])(want)
        else:
            direction = zs[quarter].mean(0) - zs.mean(0)
        direction = direction / direction.norm().clamp_min(1e-12)
    return z, x, logits, score > 0, used


def main(args):
    import lpips
    from torchvision.utils import save_image

    from models.predictors.load import load_imagenet_classifier
    from src.manipulator.diffusion_manipulator._load_models import load_default_sit

    device, out = torch.device(f"cuda:{args.gpu}"), Path(args.out)
    sit = load_default_sit("models/generators/ldm_im.pt", device)
    sampler = Sampler(sit.model)
    model = load_imagenet_classifier("default").eval().to(device)
    metric = lpips.LPIPS(net="vgg", verbose=False).eval().to(device)
    half = torch.autocast("cuda", torch.bfloat16)

    @torch.no_grad()
    @half
    def decode(z):
        return (sit.vae.decode(z / sit.latents_scale + sit.latents_bias).sample * 0.5 + 0.5).clamp(0, 1).float()

    def batched(f):
        return torch.no_grad()(lambda x: torch.cat([f(c.float()) for c in x.split(args.batch)]))

    sut = batched(model)
    shape, table = (sit.in_channels, sit.latent_size, sit.latent_size), sit.model.y_embedder.embedding_table.weight
    shift, tokens = torch.load("defaults/hynea/runs/blackbox_space_test/basis.pt")
    space, k = Space("lora", sampler, 32, 8, shift, tokens), 32

    for case in args.cases:
        origin = CLASSES[case % len(CLASSES)]
        gen = torch.Generator(device).manual_seed(2 * 10**6 + case)
        for trials in range(1, 101):
            noise = torch.randn(1, *shape, generator=gen, device=device)
            image = decode(half(sampler)(noise, table[origin][None]))
            seed_logits = sut(image)[0]
            if seed_logits.argmax() == origin:
                break
        target = pick_target(seed_logits, origin)
        images = lambda z: torch.cat([decode(half(space)(c, noise, table[origin][None])) for c in z.split(args.batch)])
        distance = batched(lambda c: metric(c * 2 - 1, image.expand_as(c) * 2 - 1).flatten())

        def store(arm, x, logits, used, start):
            folder = out / arm / "runs" / "hynea_custom" / f"custom_class_{origin}_{case}"
            folder.mkdir(parents=True, exist_ok=True)
            save_image(image, folder / f"origin_{origin}.png")
            save_image(x, folder / f"taget_{target}.png")
            (folder / "data.csv").write_text("used\n%d\n" % used)
            stats = {"origin": origin, "target": target, "success": bool(logits.argmax() == target), "budget_used": used + trials,
                     "seed_trials": trials, "runtime": time() - start, "lpips": distance(x[None])[0].item(),
                     "y_0": seed_logits.tolist(), "y_hat": logits.tolist()}
            (folder / "stats.json").write_text(json.dumps(stats))
            print(f"case {case} {arm}: evals {stats['budget_used']} lpips {stats['lpips']:.3f} success {stats['success']}", flush=True)

        for method in ("evolution", "projector"):
            start = time()
            z, x, logits, hit, used = search(images, sut, k, seed_logits, target, SIGMA["lora"],
                                             torch.Generator(device).manual_seed(case), method)
            d = distance(x).where(hit, torch.inf)
            i = d.argmin() if hit.any() else lead(logits, target).argmax()
            store(f"{method}20_first", x[i], logits[i], used, start)
        if not hit.any():
            continue
        g = torch.Generator(device).manual_seed(case)
        best, zb, xb, lb, spread = d[i], z[i], x[i], logits[i], 0.3
        for r in range(1, args.rounds + 1):
            # Pull towards the seed (z = 0) and jitter, keep the smallest change that is still predicted as the target.
            pull = 1 - torch.rand(20, 1, generator=g, device=device) * 0.5
            jitter = torch.rand(20, 1, generator=g, device=device) * spread * zb.norm() / k**0.5
            z = pull * zb + jitter * torch.randn(20, k, generator=g, device=device)
            x = images(z)
            logits = sut(x)
            used += 20
            d = distance(x).where(logits.argmax(1) == target, torch.inf)
            if d.min() < best:
                i = d.argmin()
                best, zb, xb, lb = d[i], z[i], x[i], logits[i]
            if r * 20 in args.store:
                store(f"projector20_plus{r * 20}", xb, lb, used, start)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--cases", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--rounds", type=int, default=15)
    p.add_argument("--store", type=int, nargs="+", default=[40, 100, 300])
    p.add_argument("--batch", type=int, default=10)
    p.add_argument("--out", default="defaults/hynea/runs/blackbox_refine_pilot")
    main(p.parse_args())
