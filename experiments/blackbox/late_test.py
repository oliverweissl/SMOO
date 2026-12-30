"""Pilot: from which denoising step, and in which space, should the seed be changed? Random samples only, no search.

Stores for every sample the coefficients, LPIPS, logits and the class seen by the referee. Pilot seeds only.
Space mix moves the class embedding towards the classes the SUT finds most likely (z = one weight per class).
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path += [str(Path(__file__).resolve().parents[2]), str(Path(__file__).parent)]
from full_loop import SIGMA  # noqa: E402
from space_test import CLASSES, pick_target  # noqa: E402
from steering import Sampler, Space, to_8bit  # noqa: E402


class Bench:
    """Generator, SUT, referee and LPIPS on one GPU, shared by the pilots."""

    def __init__(self, gpu=1, sut="default", batch=16):
        import lpips

        from models.predictors.load import load_imagenet_classifier
        from src.manipulator.diffusion_manipulator._load_models import load_default_sit

        self.device, self.batch = torch.device(f"cuda:{gpu}"), batch
        self.sit = load_default_sit("models/generators/ldm_im.pt", self.device)
        self.sampler = Sampler(self.sit.model)
        self.table = self.sit.model.y_embedder.embedding_table.weight
        self.model = load_imagenet_classifier(sut).eval().to(self.device)
        self.judge = load_imagenet_classifier("eff" if sut == "vit" else "vit").eval().to(self.device)
        self.metric = lpips.LPIPS(net="vgg", verbose=False).eval().to(self.device)
        self.shift, self.tokens = torch.load("defaults/hynea/runs/blackbox_space_test/basis.pt")
        self.half = torch.autocast("cuda", torch.bfloat16)

    @torch.no_grad()
    def decode(self, z):
        with self.half:
            x = self.sit.vae.decode(z / self.sit.latents_scale + self.sit.latents_bias).sample
        return to_8bit(x.float() * 0.5 + 0.5)

    @torch.no_grad()
    def run(self, f, x):
        return torch.cat([f(c) for c in x.split(self.batch)])

    def sut(self, x):
        return self.run(self.model, x)

    def referee(self, x):
        return self.run(self.judge, x)

    def distance(self, x, image):
        return self.run(lambda c: self.metric(c * 2 - 1, image.expand_as(c) * 2 - 1).flatten(), x)

    @torch.no_grad()
    def seed(self, case, base=2 * 10**6):
        """The seed of a case as in full_loop.py, plus the latents before every step."""
        origin = CLASSES[case % len(CLASSES)]
        gen = torch.Generator(self.device).manual_seed(base + case)
        shape = (self.sit.in_channels, self.sit.latent_size, self.sit.latent_size)
        for trials in range(1, 101):
            noise, states = torch.randn(1, *shape, generator=gen, device=self.device), []
            with self.half:
                z = self.sampler(noise, self.table[origin][None], states=states)
            image = self.decode(z)
            logits = self.sut(image)[0]
            if logits.argmax() == origin:
                return origin, image, logits, states, trials
        return None

    def space(self, name, start, logits=None, origin=None):
        """One of the spaces of steering.py, or mix, which needs the seed logits."""
        space = Space("class" if name == "mix" else name, self.sampler, 32, 8, self.shift, self.tokens)
        space.start = start
        if name == "mix":
            top = [c for c in logits.argsort(descending=True).tolist() if c != origin][:8]
            space.basis, space.k = (self.table[top] - self.table[origin]).to(space.basis), 8
        return space

    @torch.no_grad()
    def images(self, space, z, states, origin):
        def f(c):
            with self.half:
                latent = space(c, states[space.start], self.table[origin][None])
            return self.decode(latent)

        return self.run(f, z)


def main(args):
    b, out = Bench(args.gpu, batch=args.batch), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for case in args.cases:
        origin, image, logits, states, _ = b.seed(case)
        target, rows = pick_target(logits, origin), {}
        for name in args.spaces:
            for start in args.starts:
                space, g = b.space(name, start, logits, origin), torch.Generator(b.device).manual_seed(case)
                sigma = {"mix": 0.2, **SIGMA}[name] * 50 / (50 - start)
                s = sigma * 2 ** (torch.rand(args.samples, 1, generator=g, device=b.device) * 5 - 2)
                z = s * torch.randn(args.samples, space.k, generator=g, device=b.device)
                x = b.images(space, z, states, origin)
                y, d, r = b.sut(x), b.distance(x, image), b.referee(x).argmax(1)
                rows[name, start] = {"z": z.cpu(), "s": s.cpu(), "logits": y.cpu(), "lpips": d.cpu(), "referee": r.cpu()}
                hit, flip = y.argmax(1) == target, y.argmax(1) != origin
                print(f"case {case} {name} {start}: hits {int(hit.sum())} flips {int(flip.sum())} valid {int((flip & (r == origin)).sum())} "
                      f"closest flip {d.where(flip, torch.inf).min().item():.3f} median {d.median().item():.3f}", flush=True)
        torch.save({"origin": origin, "target": target, "seed": logits.cpu(), "rows": rows}, out / f"{case}.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--cases", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--spaces", nargs="+", default=["lora", "shift", "class", "mix"])
    p.add_argument("--starts", type=int, nargs="+", default=[0, 15, 25, 35])
    p.add_argument("--samples", type=int, default=48)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--out", default="defaults/hynea/runs/blackbox_late_pilot")
    main(p.parse_args())
