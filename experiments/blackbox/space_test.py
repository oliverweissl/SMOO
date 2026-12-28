"""Which small space steers the logits best for the same visual change? One round of samples per case and space, no search.

SUT: WideResNet with the normalization it was trained with. A ViT only serves as referee for the original class.
The strength of every space is set per case so that the samples reach the same median LPIPS; this needs no SUT queries.
"""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path += [str(Path(__file__).resolve().parents[2]), str(Path(__file__).parent)]
from steering import Projector, Sampler, Space, collect, contrast, predictability  # noqa: E402

CLASSES = [1, 2, 3, 4, 5, 6, 7, 8, 850, 963]
SPACES = ["noise", "class", "shift", "lora"]


def pick_target(logits, origin, wanted=None):
    """The wanted class, or by default the most likely class besides the original one."""
    if wanted is not None:
        assert wanted != origin, "The target must differ from the original class."
        return wanted
    return next(c for c in logits.argsort(descending=True).tolist() if c != origin)


def run_case(space, decode, sut, referee, distance, noise, y_emb, seed_logits, seed_image, origin, args, gen):
    """One round for one case: calibrate, sample, fit the projector, try the proposals."""
    target = pick_target(seed_logits, origin, args.target)
    classes = seed_logits.topk(args.top).indices
    if target not in classes:  # The projector always sees the target.
        classes[-1] = target

    def images(z):
        return torch.cat([decode(space(c, noise, y_emb)) for c in z.split(args.batch)])

    def query(x):
        return torch.cat([sut(c) for c in x.split(args.batch)])

    def lpips(x):
        return torch.cat([distance(c, seed_image.expand(len(c), -1, -1, -1)) for c in x.split(args.batch)])

    draw = lambda n: torch.randn(n, space.k, generator=gen, device=noise.device)
    strengths, probe = torch.logspace(-2, 2, 9).tolist(), draw(args.batch)
    medians = [lpips(images(probe * s)).median().item() for s in strengths]
    sigma = strengths[-1]
    for i, m in enumerate(medians):
        if m >= args.lpips:
            sigma = strengths[i]
            if i:
                w = (args.lpips - medians[i - 1]) / (m - medians[i - 1])
                sigma = strengths[i - 1] * (strengths[i] / strengths[i - 1]) ** w
            break

    z = draw(args.samples) * sigma
    x = images(z)
    logits, dist = query(x), lpips(x)
    margin = logits[:, target] - logits[:, origin]
    delta, want = (logits - seed_logits)[:, classes], contrast(seed_logits, classes, origin, target)

    def flipped(l, img):
        return [{"flip": bool(p != origin), "target": bool(p == target), "referee_keeps_origin": bool(r == origin)}
                for p, r in zip(l.argmax(1).tolist(), referee(img).argmax(1).tolist())]

    best = margin.topk(max(args.samples // 4, 1)).indices
    directions = {
        "projector": Projector(z, delta)(want),
        "shuffled": Projector(z, delta[torch.randperm(len(z), generator=gen, device=z.device)])(want),
        "evolution": z[best].mean(0) - z.mean(0),
        "random": draw(1)[0],
    }
    length, proposals = z.norm(dim=1).median(), {}
    for name, d in directions.items():  # Same lengths for all, so only the direction differs.
        p = images(torch.stack([d / d.norm() * length * s for s in args.steps]))
        pl = query(p)
        proposals[name] = {"margin": (pl[:, target] - pl[:, origin]).tolist(), "lpips": lpips(p).tolist(), "result": flipped(pl, p)}
    return {
        "origin": origin, "target": target, "space": space.name, "sigma": sigma, "reached": max(medians) >= args.lpips, "calibration": medians,
        "seed_margin": (seed_logits[target] - seed_logits[origin]).item(), "margin": margin.tolist(), "lpips": dist.tolist(),
        "samples": flipped(logits, x), "r2_margin": predictability(z, margin), "proposals": proposals,
        "queries": args.samples + len(directions) * len(args.steps),
    }


def mix_classes(sampler, decode, sut, referee, distance, noise, y_emb, seed_logits, seed_image, origin, wanted=None):
    """Baseline without any search: move the class embedding towards the target class."""
    target = pick_target(seed_logits, origin, wanted)
    a = torch.linspace(0.1, 1, 10, device=noise.device, dtype=y_emb.dtype)[:, None]
    goal = sampler.model.y_embedder.embedding_table.weight[target]
    x = decode(sampler(noise.expand(10, -1, -1, -1), (1 - a) * y_emb + a * goal))
    logits = sut(x)
    return {
        "origin": origin, "target": target, "space": "class_mixing", "margin": (logits[:, target] - logits[:, origin]).tolist(),
        "lpips": distance(x, seed_image.expand_as(x)).tolist(), "queries": 10,
        "samples": [{"flip": p != origin, "target": p == target, "referee_keeps_origin": r == origin}
                    for p, r in zip(logits.argmax(1).tolist(), referee(x).argmax(1).tolist())],
    }


def main(args):
    import lpips
    from torchvision.models import vit_l_16, wide_resnet50_2
    from torchvision.transforms.functional import normalize, resize
    from torchvision.utils import save_image

    from src.manipulator.diffusion_manipulator._load_models import load_default_sit

    device = torch.device(f"cuda:{args.gpu}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sit = load_default_sit("models/generators/ldm_im.pt", device)
    sampler = Sampler(sit.model)
    norm = lambda x: normalize(x.float(), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    wrn, vit = (f(weights=w).eval().to(device) for f, w in ((wide_resnet50_2, "IMAGENET1K_V2"), (vit_l_16, "IMAGENET1K_V1")))
    metric = lpips.LPIPS(net="vgg", verbose=False).eval().to(device)

    @torch.no_grad()
    def decode(z):
        return (sit.vae.decode(z / sit.latents_scale + sit.latents_bias).sample * 0.5 + 0.5).clamp(0, 1)

    sut = torch.no_grad()(lambda x: wrn(norm(x)))
    referee = torch.no_grad()(lambda x: vit(norm(resize(x, [224, 224], antialias=True))))
    distance = torch.no_grad()(lambda a, b: metric(a * 2 - 1, b * 2 - 1).flatten())
    shape, table = (sit.in_channels, sit.latent_size, sit.latent_size), sit.model.y_embedder.embedding_table.weight

    basis = out / "basis.pt"
    if not basis.exists():
        g = torch.Generator(device).manual_seed(12345)
        y = torch.randint(0, 1000, (args.basis,), generator=g, device=device)
        torch.save(collect(sampler, torch.randn(args.basis, *shape, generator=g, device=device), table[y], args.depth, args.k), basis)
    shift, tokens = torch.load(basis)
    spaces = [Space(s, sampler, args.k, args.depth, shift, tokens) for s in SPACES]

    for case in range(args.cases):
        origin, gen = args.classes[case % len(args.classes)], torch.Generator(device).manual_seed(10**6 + case)
        for _ in range(100):  # The seed must be classified correctly by the SUT and the referee.
            noise = torch.randn(1, *shape, generator=gen, device=device)
            image = decode(sampler(noise, table[origin][None]))
            logits = sut(image)[0]
            if logits.argmax() == origin and referee(image).argmax() == origin:
                break
        else:
            print(f"No valid seed for class {origin}.", flush=True)
            continue
        save_image(image, out / f"seed_{case}.png")
        common = (decode, sut, referee, distance, noise, table[origin][None], logits, image, origin)
        jobs = [("class_mixing", lambda: mix_classes(sampler, *common, args.target))]
        jobs += [(s.name, lambda s=s: run_case(s, *common, args, torch.Generator(device).manual_seed(case))) for s in spaces]
        for name, job in jobs:
            file = out / f"case_{case}_{name}.json"
            if not file.exists():
                file.write_text(json.dumps(job()))
                print("done", file.name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--cases", type=int, default=10)
    p.add_argument("--classes", type=int, nargs="+", default=CLASSES)
    p.add_argument("--samples", type=int, default=100)
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--depth", type=int, default=8, help="Block whose output is used; aligned with DINOv2 in this SiT.")
    p.add_argument("--top", type=int, default=8, help="Number of classes the projector sees.")
    p.add_argument("--lpips", type=float, default=0.15, help="Median change of the samples.")
    p.add_argument("--steps", type=float, nargs="+", default=[1.0, 2.0, 3.0], help="Proposal length in sample lengths.")
    p.add_argument("--target", type=int, help="ImageNet class to aim for, default: second most likely class of the seed.")
    p.add_argument("--basis", type=int, default=256, help="Generated images for the directions.")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--out", default="defaults/hynea/runs/blackbox_space_test")
    main(p.parse_args())
