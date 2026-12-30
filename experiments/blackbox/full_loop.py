"""Black-box HyNeA with the rules of the Mimicry baseline: 100 images per round, 2,500 SUT evaluations, stop at the target class.

There is no limit on the visual change. It is only measured, and used to choose among images that already reached the target.
The results are stored in the layout of the old HyNeA runs, so the analysis notebooks work with
HYNEA_RUNS=<out>/<space>_<method>.
"""

import argparse
import json
import sys
from pathlib import Path
from time import time

import torch

sys.path += [str(Path(__file__).resolve().parents[2]), str(Path(__file__).parent)]
from space_test import CLASSES, pick_target  # noqa: E402
from steering import Projector, Sampler, Space, collect, contrast  # noqa: E402

# Median strengths of the space test (median LPIPS 0.15). Only the start value, the search adapts it.
SIGMA = {"noise": 0.025, "class": 0.74, "shift": 0.23, "lora": 0.076}


def rival(logits, target):
    """The strongest class besides the target."""
    return pick_target(logits, target)


def lead(logits, target):
    """Target logit minus the strongest other logit, positive if the target is predicted."""
    others = logits.clone()
    others[:, target] = -torch.inf
    return logits[:, target] - others.max(1).values


def search(images, sut, k, seed_logits, target, sigma, gen, method="projector", budget=2500, pop=100, top=8):
    """Sample around the best image so far and along the proposed direction until the target class is predicted."""
    device = seed_logits.device
    anchor, anchor_logits, best = torch.zeros(k, device=device), seed_logits, lead(seed_logits[None], target)[0]
    direction, scale, used, history = None, sigma, 0, []
    while used < budget:
        n = min(pop, budget - used)
        # Strengths from half to four times the current one, so weak and strong changes are both tried.
        strength = scale * 2 ** (torch.rand(n, 1, generator=gen, device=device) * 3 - 1)
        step = strength * torch.randn(n, k, generator=gen, device=device)
        if direction is not None:  # Half of the images also move along the proposal.
            along = torch.rand(n, 1, generator=gen, device=device) * 2 * (torch.arange(n, device=device) % 2 == 0)[:, None]
            step = step + along * strength * k**0.5 * direction
        z = anchor + step
        x = images(z)
        logits = sut(x)
        used += n
        score = lead(logits, target)
        history.append({"round": len(history) + 1, "used": used, "best": score.max().item(), "scale": scale,
                        "flips": int((logits.argmax(1) != pick_target(seed_logits, -1)).sum()), "hits": int((score > 0).sum())})
        if (score > 0).any():
            return x, logits, score > 0, used, history
        quarter = score.topk(max(n // 4, 1)).indices
        scale = min(max(strength[quarter].log().median().exp().item(), sigma / 8), sigma * 16)
        if score.max() > best:
            i = score.argmax()
            best, anchor, anchor_logits = score[i], z[i], logits[i]
        if method == "projector":
            classes = anchor_logits.topk(top).indices
            if target not in classes:
                classes[-1] = target
            want = contrast(anchor_logits, classes, rival(anchor_logits, target), target)
            direction = Projector(z, logits[:, classes] - seed_logits[classes])(want)
        elif method == "evolution":
            direction = z[quarter].mean(0) - z.mean(0)
        else:
            raise ValueError(method)
        direction = direction / direction.norm().clamp_min(1e-12)
    return x, logits, score > 0, used, history


def main(args):
    import lpips
    import pandas as pd
    from torchvision.utils import save_image

    from models.predictors.load import load_imagenet_classifier
    from src.manipulator.diffusion_manipulator._load_models import load_default_sit

    device = torch.device(f"cuda:{args.gpu}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sit = load_default_sit("models/generators/ldm_im.pt", device)
    sampler = Sampler(sit.model)
    model = load_imagenet_classifier(args.sut).eval().to(device)
    judge = load_imagenet_classifier("eff" if args.sut == "vit" else "vit").eval().to(device)  # Only measures, never steers.
    metric = lpips.LPIPS(net="vgg", verbose=False).eval().to(device)

    # Half precision only for the generator: 3.4 times faster, logits differ by 0.014 on average.
    half = torch.autocast("cuda", torch.bfloat16)

    @torch.no_grad()
    @half
    def decode(z):
        return (sit.vae.decode(z / sit.latents_scale + sit.latents_bias).sample * 0.5 + 0.5).clamp(0, 1).float()

    def batched(f):
        return torch.no_grad()(lambda x: torch.cat([f(c.float()) for c in x.split(args.batch)]))

    sut, referee = batched(model), batched(judge)
    shape, table = (sit.in_channels, sit.latent_size, sit.latent_size), sit.model.y_embedder.embedding_table.weight
    basis = Path(args.basis)
    if not basis.exists():
        g = torch.Generator(device).manual_seed(12345)
        y = torch.randint(0, 1000, (256,), generator=g, device=device)
        torch.save(collect(sampler, torch.randn(256, *shape, generator=g, device=device), table[y], 8, args.k), basis)
    shift, tokens = torch.load(basis)
    suffix = "" if args.sut == "default" else f"_{args.sut}"

    for case in range(args.first, args.first + args.cases):
        origin = args.classes[case % len(args.classes)]
        gen = torch.Generator(device).manual_seed(args.seed_base + case)
        for trials in range(1, 101):  # As in Mimicry, a seed is valid if the SUT predicts its class.
            noise = torch.randn(1, *shape, generator=gen, device=device)
            image = decode(half(sampler)(noise, table[origin][None]))
            seed_logits = sut(image)[0]
            if seed_logits.argmax() == origin:
                break
        else:
            print(f"No valid seed for class {origin}.", flush=True)
            continue
        target = pick_target(seed_logits, origin)
        for arm in args.arms:
            name, method = arm.split("_")
            folder = out / arm / "runs" / f"hynea_custom{suffix}" / f"custom_class_{origin}_{case}"
            if (folder / "stats.json").exists():
                continue
            space, start = Space(name, sampler, args.k, 8, shift, tokens), time()
            images = lambda z: torch.cat([decode(half(space)(c, noise, table[origin][None])) for c in z.split(args.batch)])
            x, logits, hit, used, history = search(
                images, sut, args.k, seed_logits, target, SIGMA[name], torch.Generator(device).manual_seed(case), method, args.budget)
            runtime = time() - start
            with torch.no_grad():
                dist = torch.cat([metric(c * 2 - 1, image.expand_as(c) * 2 - 1).flatten() for c in x.split(args.batch)])
            # Smallest change among the images that reached the target, otherwise the image closest to it.
            i = (dist.where(hit, torch.inf).argmin() if hit.any() else lead(logits, target).argmax()).item()
            folder.mkdir(parents=True, exist_ok=True)
            save_image(image, folder / f"origin_{origin}.png")
            save_image(x[i], folder / f"taget_{target}.png")  # Spelling of the old runs, the notebooks search for it.
            pd.DataFrame(history).to_csv(folder / "data.csv", index=False)
            stats = {
                "origin": origin, "target": target, "success": bool(hit.any()), "budget_used": used + trials, "seed_trials": trials,
                "runtime": runtime, "lpips": dist[i].item(), "y_0": seed_logits.tolist(), "y_hat": logits[i].tolist(),
                "referee_keeps_origin": bool(referee(x[i][None]).argmax() == origin), "referee_accepts_seed": bool(referee(image).argmax() == origin),
            }
            (folder / "stats.json").write_text(json.dumps(stats))
            print(f"case {case} class {origin} {arm}: success {stats['success']} evals {used} lpips {stats['lpips']:.2f} "
                  f"referee keeps origin {stats['referee_keeps_origin']} {runtime:.0f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--sut", default="default", choices=["default", "eff", "vit"])
    p.add_argument("--arms", nargs="+", default=["class_projector", "lora_projector", "shift_projector", "class_evolution"],
                   help="<space>_<projector|evolution>")
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--cases", type=int, default=10)
    p.add_argument("--classes", type=int, nargs="+", default=CLASSES)
    p.add_argument("--seed_base", type=int, default=2 * 10**6, help="Pilot seeds. Use another base for the final evaluation.")
    p.add_argument("--budget", type=int, default=2500)
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--basis", default="defaults/hynea/runs/blackbox_space_test/basis.pt")
    p.add_argument("--out", default="defaults/hynea/runs/blackbox_loop_pilot")
    main(p.parse_args())
