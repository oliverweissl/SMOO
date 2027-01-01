"""Pilot: shrink a failure to the parts it needs, in the spirit of delta debugging (ImageNet, pilot seeds only).

The scan (boundary_loop.py) returns a failure that modulates the whole image from one denoising step on. The rest of the budget can remove parts of it:
  region  Only some cells of the image follow the modulation. After every denoising step, the other cells are set back to the stored latent of the seed.
          Round 1 removes random cells and fits how much every cell contributes to the failure and to the visual change. Later rounds keep the cells
          with the best ratio.
  window  Only some of the four phases are modulated, the later ones return to the class of the seed.
A smaller part is only accepted if the SUT still fails and the visual change is smaller, so the failure rate cannot fall.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path += [str(Path(__file__).resolve().parents[2]), str(Path(__file__).parent), str(Path(__file__).resolve().parents[1])]
from boundary_loop import Search  # noqa: E402
from late_test import Bench  # noqa: E402
from steering import ConvexMix  # noqa: E402

CELLS = 4  # Cells per side.


class Local:
    """Renders z (shares per phase and class) inside a mask [N, CELLS, CELLS], outside of it the image follows the seed."""

    def __init__(self, b, space, states, final):
        self.b, self.space, self.states, self.final = b, space, states, final

    @torch.no_grad()
    def __call__(self, z, mask):
        s, (phases, sampler) = self.space, (self.space.phases, self.b.sampler)
        w = z.view(len(z), len(phases), -1)
        used = (w.sum(-1) > 0).float()
        first = torch.where(used.any(1), used.argmax(1), len(phases) - 1)
        moved = s.y_emb + torch.einsum("npc,cd->npd", w, s.basis)
        size = self.final.shape[-1]
        soft = F.interpolate(mask[:, None].float(), (size, size), mode="bilinear", align_corners=False)
        out = torch.zeros(len(z), *self.final.shape[1:], device=z.device)
        with self.b.half:
            for f in first.unique().tolist():
                for idx in (first == f).nonzero()[:, 0].split(self.b.batch):
                    x, m = self.states[phases[f]].expand(len(idx), -1, -1, -1), soft[idx]
                    for i in range(phases[f], sampler.steps):  # One step at a time, so that the seed can be put back in between.
                        x = sampler(x, moved[idx][:, sum(i >= p for p in phases) - 1], start=i, stop=i + 1)
                        x = m * x + (1 - m) * (self.states[i + 1] if i + 1 < sampler.steps else self.final)
                    out[idx] = x.float()
        return torch.cat([self.b.decode(c) for c in out.split(self.b.batch)])


def regions(local, evaluate, best, rounds, gen, device):
    """Delta debugging over cells. evaluate(x) -> gain, lpips, logits. best: z, x, lpips, logits. Returns the smallest failure."""
    best = dict(best, mask=torch.ones(CELLS, CELLS, device=device))
    full = best["z"]
    masks, gains, changes = [torch.ones(1, CELLS**2, device=device)], [best["gain"][None]], [best["lpips"][None]]
    for r in range(rounds):
        if r == 0:
            keep = torch.rand(20, CELLS**2, generator=gen, device=device) < torch.linspace(0.3, 0.85, 20, device=device)[:, None]
            share = torch.ones(20, device=device)
        else:
            m, g, d = torch.cat(masks), torch.cat(gains), torch.cat(changes)
            solve = lambda y: torch.linalg.solve(m.T @ m + 0.5 * torch.eye(CELLS**2, device=device), m.T @ y)
            push, cost = solve(g - evaluate.start), solve(d).clamp_min(1e-4)
            order = (push / cost).argsort(descending=True)
            sizes = torch.linspace(1, CELLS**2 - 1, 10, device=device).round().long()
            keep = torch.zeros(20, CELLS**2, device=device, dtype=torch.bool)
            for n in range(20):
                score = (push / cost) if r == 1 else (push / cost) * (1 + 0.5 * torch.randn(CELLS**2, generator=gen, device=device))
                keep[n, score.argsort(descending=True)[: sizes[n % 10]]] = True
            share = torch.where(torch.arange(20, device=device) < 10, 1.0, 1.35)  # A smaller region may need a stronger modulation.
        z = local.space.project(full[None] * share[:, None])
        x = local(z, keep.view(-1, CELLS, CELLS))
        gain, d, logits = evaluate(x)
        same = share == 1
        masks.append(keep[same].float()), gains.append(gain[same]), changes.append(d[same])
        cost = d.where(gain > 0, torch.inf)
        i = cost.argmin()
        if cost[i] < best["lpips"]:
            best = {"z": z[i], "x": x[i], "lpips": d[i], "logits": logits[i], "gain": gain[i], "mask": keep[i].view(CELLS, CELLS).float()}
    return best


def windows(local, evaluate, best, rounds, gen, device):
    """Return to the class of the seed after one, two or three phases, with a stronger modulation before."""
    z0, ones = best["z"].view(len(local.space.phases), -1), torch.ones(20, CELLS, CELLS, device=device)
    first, concept = (z0.sum(1) > 0).nonzero()[0].item(), z0.sum(0).argmax().item()
    last, s0 = len(z0) - 1, z0.max().item()
    for r in range(rounds):
        z = torch.zeros(20, *z0.shape, device=device)
        for n in range(20):
            p = n % 4 if r == 0 else torch.randint(4, (1,), generator=gen, device=device).item()
            e = min(last, p + (n // 4) % 2)
            z[n, p : e + 1, concept] = (s0 * (1.0, 1.3, 1.7, 1.7, 1.0)[n // 4] if r == 0 else s0 * (0.7 + 1.1 * torch.rand(1, generator=gen, device=device).item()))
        z = local.space.project(z.flatten(1))
        x = local(z, ones)
        gain, d, logits = evaluate(x)
        cost = d.where(gain > 0, torch.inf)
        i = cost.argmin()
        if cost[i] < best["lpips"]:
            best = dict(best, z=z[i], x=x[i], lpips=d[i], logits=logits[i], gain=gain[i])
    return best


def main(args):
    from torchvision.utils import save_image

    b, out = Bench(args.gpu, "default", args.batch), Path(args.out)
    for case in args.cases:
        origin, image, logits, states, _ = b.seed(case, args.seed_base)
        others = [c for c in logits.argsort(descending=True).tolist() if c != origin][:8]
        space = ConvexMix(b.sampler, b.table[origin][None], b.table[others])
        with b.half, torch.no_grad():
            final = b.sampler(states[-1], b.table[origin][None], start=b.sampler.steps - 1).float()
        local = Local(b, space, states, final)

        @torch.no_grad()
        def probe(z):
            with b.half:
                latent = space(z, states, args.batch)
            x = torch.cat([b.decode(c) for c in latent.split(args.batch)])
            return x, b.sut(x), b.distance(x, image)

        s = Search(probe, space, logits, None, torch.Generator(b.device).manual_seed(case))

        def evaluate(x):
            l = b.sut(x)
            return s.gain(l), b.distance(x, image), l

        evaluate.start = s.gain(logits[None])[0]
        if case == args.cases[0]:  # Without a mask, the local renderer has to give the image of the search, and an empty mask the seed.
            z = s.path(torch.tensor([9, 17]), torch.tensor([0.5, 0.5])).to(b.device)
            x, one = probe(z)[0], torch.ones(2, CELLS, CELLS, device=b.device)
            print("check: full mask", (local(z, one) - x).abs().mean().item(), "empty mask", (local(z, 0 * one) - image).abs().mean().item(), flush=True)
        results = {}
        for used in range(20, 101, 20):
            s.scan(20)
            if s.best is None:
                continue
            best = dict(s.best, gain=s.gain(s.best["logits"][None])[0])
            gen = torch.Generator(b.device).manual_seed(10**6 + case)
            if used == 40:
                results["region60"] = regions(local, evaluate, best, 3, gen, b.device)
            if used == 60:
                results["region40"], results["window40"] = (f(local, evaluate, best, 2, gen, b.device) for f in (regions, windows))
            if used == 100:
                results["scan"], results["scan_region40"] = best, regions(local, evaluate, best, 2, gen, b.device)
        for name, best in results.items():
            folder = out / name / "runs/hynea_custom" / f"custom_class_{origin}_{case}"
            folder.mkdir(parents=True, exist_ok=True)
            save_image(image, folder / f"origin_{origin}.png")
            save_image(best["x"], folder / f"taget_{best['logits'].argmax().item()}.png")
            (folder / "stats.json").write_text(json.dumps({"origin": origin, "success": True, "budget_used": 100, "seed_trials": 1, "runtime": 0, "lpips": best["lpips"].item(),
                                                          "z": best["z"].tolist(), "mask": best["mask"].tolist() if "mask" in best else None, "others": others}))
        print(f"case {case} " + " ".join(f"{k} {v['lpips'].item():.3f}" + (f" ({int(v['mask'].sum())} cells)" if "mask" in v else "") for k, v in results.items()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--cases", type=int, nargs="+", default=list(range(20)))
    p.add_argument("--seed_base", type=int, default=2 * 10**6)
    p.add_argument("--batch", type=int, default=20)
    p.add_argument("--out", default="defaults/hynea/runs/blackbox_minimal_pilot")
    main(p.parse_args())
