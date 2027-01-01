"""Black-box HyNeA, version 5: find where the prediction of the SUT changes along realistic class mixes, with as little change as possible.

The search only uses the SUT logits. Realism comes from the space (steering.ConvexMix): only real mixes of classes, no other limit.
  1. Scan: push towards each of the closest wrong classes from different denoising steps (one path each). The logits tell where on a path the
     prediction will change, so the evaluations go to the paths with the earliest expected change (cycling over the classes).
  2. Combine: pull the best failure back towards the seed and let the projector (logit change -> z) propose the mix that restores it.
A failure is any wrong class (rule of GIFTbench), or with --goal target only the second most likely class (rule of Mimicry, no cycling).

Ablations: search (independent random mixes), blindscan (paths and shares at random instead of from the logits), and for step 2, always from
the same scan: projector, evolution, random (direction of the same length), scan (step 1 continues instead).
"""

import argparse
import json
import sys
from pathlib import Path
from time import time

import torch

sys.path += [str(Path(__file__).resolve().parents[2]), str(Path(__file__).parent), str(Path(__file__).resolve().parents[1])]
from full_loop import lead, rival  # noqa: E402
from steering import ConvexMix, class_evidence, LatentMix, NoiseMix, Projector, contrast  # noqa: E402


class Search:
    """Samples, logits and visual changes of one case. probe(z) returns images, logits and visual changes."""

    def __init__(self, probe, space, seed_logits, target, gen, pop=20, top=8, window=100, margin=0.1, guard=None):
        self.dump = None
        self.guard = guard  # guard(indices, predicted classes) says for failures of the last probe whether the image still shows the label. None: not checked.
        self.probe, self.space, self.seed, self.target, self.gen = probe, space, seed_logits, target, gen
        self.pop, self.top, self.window, self.margin = pop, top, window, margin
        self.origin, self.device = seed_logits.argmax().item(), seed_logits.device
        self.z, self.l, self.d = torch.zeros(1, space.k, device=self.device), seed_logits[None], torch.zeros(1, device=self.device)
        self.best, self.history = None, []
        self.classes, self.phases = len(space.basis), len(space.phases)
        paths = self.classes * self.phases
        # Per path: largest share without and smallest share with a failure, and the gain there. Share 0 is the seed.
        self.lo, self.lo_gain = torch.zeros(paths, device=self.device), self.gain(seed_logits[None]).expand(paths).clone()
        self.hi, self.hi_gain = torch.full((paths,), torch.inf, device=self.device), torch.full((paths,), torch.inf, device=self.device)
        self.slope = torch.full((paths,), torch.nan, device=self.device)  # LPIPS per share.
        self.bad = torch.zeros(paths, device=self.device)

    def copy(self):
        other = object.__new__(Search)
        other.__dict__ = {k: v.clone() if torch.is_tensor(v) else list(v) if isinstance(v, list) else v for k, v in self.__dict__.items()}
        return other

    def gain(self, logits):
        """Positive if the SUT fails."""
        return -lead(logits, self.origin) if self.target is None else lead(logits, self.target)

    def rand(self, *s):
        return torch.rand(*s, generator=self.gen, device=self.device)

    def randn(self, *s):
        return torch.randn(*s, generator=self.gen, device=self.device)

    def run(self, z):
        z = self.space.project(z)
        x, logits, d = self.probe(z)
        gain = self.gain(logits)
        self.z, self.l, self.d = torch.cat([self.z, z]), torch.cat([self.l, logits]), torch.cat([self.d, d])
        self.lost, hit = torch.zeros(len(z), dtype=torch.bool, device=self.device), (gain > 0).nonzero()[:, 0]
        if self.guard is not None and len(hit):
            self.lost[hit] = ~self.guard(hit, logits[hit].argmax(1))
        cost = (d + 10 * self.lost).where(gain > 0, torch.inf)  # A failure that lost the label is only returned if there is no other one.
        i = cost.argmin()
        if gain[i] > 0 and (self.best is None or cost[i] < self.best["cost"]):
            self.best = {"z": z[i], "x": x[i], "logits": logits[i], "lpips": d[i], "cost": cost[i]}
        if self.dump is not None:  # Every failure of the search, to study which one should be returned.
            self.dump += [{"x": (x[n] * 255).round().byte().cpu(), "lpips": d[n].item(), "gain": gain[n].item(), "z": z[n].cpu(), "round": len(self.history)}
                          for n in hit.tolist()]
        failures = self.l[1:][self.gain(self.l[1:]) > 0].argmax(1).unique().tolist()
        self.history.append({"used": len(self.z) - 1, "hits": int((gain > 0).sum()), "best_lpips": self.best["lpips"].item() if self.best else None,
                             "wrong_classes": failures, "x": self.best["x"].cpu() if self.best else None})
        return gain, d

    def path(self, i, share):
        """Share of class i % classes from phase i // classes on."""
        z = torch.zeros(len(i), self.phases, self.classes, device=self.device)
        for n, (j, s) in enumerate(zip(i.tolist(), share.tolist())):
            z[n, j // self.classes :, j % self.classes] = s
        return z.flatten(1)

    def scan(self, n, blind=False):
        """One round of step 1."""
        paths = len(self.lo)
        if blind:
            i, share = torch.randint(paths, (n,), generator=self.gen, device=self.device), self.rand(n)
        else:
            new = self.slope.isnan()
            if new.any():  # Every path once, half way.
                i = new.nonzero()[:n, 0]
                share = torch.full((len(i),), 0.5, device=self.device)
                if len(i) < n:  # Fill the round with the paths that are already promising.
                    j, s = self.promising(n - len(i))
                    i, share = torch.cat([i, j]), torch.cat([share, s])
            else:
                i, share = self.promising(n)
        gain, d = self.run(self.path(i, share))
        for j, s, g, c, lost in zip(i.tolist(), share.tolist(), gain, d, self.lost.tolist()):
            self.slope[j] = c / s
            self.bad[j] = lost if g > 0 else self.bad[j]
            if g > 0 and s < self.hi[j]:
                self.hi[j], self.hi_gain[j] = s, g
            elif g <= 0 and s > self.lo[j]:
                self.lo[j], self.lo_gain[j] = s, g

    def promising(self, n):
        """Paths with the smallest expected visual change at the flip, and the share where the logits predict it."""
        known, start = ~self.slope.isnan() & ((self.hi - self.lo) > 0.02) & (self.lo < 0.99), self.gain(self.seed[None])[0]
        inside = self.lo + (self.hi - self.lo) * (-self.lo_gain / (self.hi_gain - self.lo_gain)).clamp(0.15, 0.85)
        rate = ((self.lo_gain - start) / self.lo.clamp_min(1e-6)).clamp_min(1e-3)  # Without a failure yet: extend the line from the seed.
        beyond = torch.minimum(self.lo - self.lo_gain / rate * 1.1, (self.lo + 1) / 2 + 0.25).clamp(max=1).maximum(self.lo + 0.05).clamp(max=1)
        share = torch.where(self.hi.isinf(), beyond, inside)
        expected = (share * self.slope + 10 * self.bad).where(known, torch.inf)  # Paths that lost the label at their last failure come last.
        order = expected.argsort()[: min(n, int(known.sum()))]
        if len(order) == 0:
            order = torch.randint(len(self.lo), (n,), generator=self.gen, device=self.device)
            return order, self.rand(n)
        i = order.repeat(-(-n // len(order)))[:n]
        spread = torch.where(torch.arange(n, device=self.device) < len(order), 1.0, 0.0)  # Repeated paths get a random share in their bracket.
        wide = self.lo[i] + (self.hi[i].clamp(max=1) - self.lo[i]) * self.rand(n)
        return i, spread * share[i] + (1 - spread) * wide

    def combine(self, n, method):
        """One round of step 2."""
        if self.best is None:
            return self.scan(n)
        z = []
        for pull in (1 - self.rand(4) * 0.5).tolist():
            at, l_at, m = pull * self.best["z"], self.seed + pull * (self.best["logits"] - self.seed), -(-n // 4)
            near = (self.z - at).norm(dim=1).topk(min(self.window, len(self.z)), largest=False).indices
            goal = self.target if self.target is not None else rival(l_at, self.origin)
            against, classes = rival(l_at, goal) if self.target is not None else self.origin, l_at.topk(min(self.top, len(l_at))).indices
            for c in (goal, against):
                if c not in classes:
                    classes[-1 if c == goal else -2] = c
            step = Projector(self.z[near], self.l[near][:, classes] - self.seed[classes])(contrast(l_at, classes, against, goal, self.margin))
            if method != "projector":
                quarter = self.gain(self.l[near]).topk(max(len(near) // 4, 1)).indices
                other = self.randn(len(step)) if method == "random" else self.z[near][quarter].mean(0) - self.z[near].mean(0)
                step = other / other.norm().clamp_min(1e-12) * step.norm()
            jitter = 0.3 * self.rand(m, 1) * at.norm() / len(at) ** 0.5 * self.randn(m, len(at))
            jitter[0] = 0
            z.append(at + self.rand(m, 1) * 2 * step + jitter)
        self.run(torch.cat(z)[:n])


def main(args):
    from torchvision.utils import save_image

    from evaluate import group
    from late_test import Bench
    from space_test import pick_target

    b, out = Bench(args.gpu, args.sut, args.batch), Path(args.out)
    blocks = set(range(args.blocks[0], args.blocks[1] + 1)) if args.blocks else None
    for case in args.cases:
        b.sampler.blocks = None
        origin, image, logits, states, trials = b.seed(case, args.seed_base)
        b.sampler.blocks, b.sampler.base = blocks, b.table[origin][None]
        target = pick_target(logits, origin) if args.goal == "target" else None
        others = [c for c in logits.argsort(descending=True).tolist() if c != origin][: args.rivals if target is None else 1]
        space = ConvexMix(b.sampler, b.table[origin][None], b.table[others], tuple(args.phases))
        if args.space == "noise":
            g = torch.Generator(b.device).manual_seed(5 * 10**7 + case)
            space = NoiseMix(b.sampler, b.table[origin][None], torch.randn(space.k, *states[0].shape[1:], generator=g, device=b.device))
        elif args.space in ("blend", "renoise"):
            g = torch.Generator(b.device).manual_seed(6 * 10**7 + case)
            mixed = b.table[others] if args.space == "blend" else torch.randn(len(others), *states[0].shape[1:], generator=g, device=b.device)
            with torch.no_grad(), b.half:
                space = LatentMix(b.sampler, b.table[origin][None], states, mixed, tuple(args.phases), args.space)

        recent = {}

        @torch.no_grad()
        def guard(idx, predicted):
            """The generator itself judges: does it explain the image better with the original class than with the predicted one?"""
            with b.half:
                return torch.cat([class_evidence(b.sit.model, recent["latent"][i], origin, predicted[j]) > 0
                                  for i, j in zip(idx.split(args.batch), torch.arange(len(idx), device=b.device).split(args.batch))])

        @torch.no_grad()
        def probe(z):
            with b.half:
                latent = space(z, states, args.batch)
            recent["latent"] = latent
            x = torch.cat([b.decode(c) for c in latent.split(args.batch)])
            return x, b.sut(x), b.distance(x, image)

        shared, shared_time = None, 0.0
        for method in args.methods:
            folder = out / method / "runs" / ("hynea_custom" + ("" if args.sut == "default" else f"_{args.sut}")) / f"custom_class_{origin}_{case}"
            if (folder / "stats.json").exists():
                continue
            start, extra = time(), 0.0
            fresh = lambda: Search(probe, space, logits, target, torch.Generator(b.device).manual_seed(case), args.pop, guard=guard if args.guard else None)
            if method in ("search", "blindscan"):
                s = fresh()
                s.dump = [] if args.dump else None
                while len(s.z) <= args.budget:
                    n = min(args.pop, args.budget + 1 - len(s.z))
                    s.run(space.sample(n, s.gen)) if method == "search" else s.scan(n, blind=True)
            else:
                if shared is None:  # All variants of step 2 continue from the same scan.
                    shared = fresh()
                    shared.dump = [] if args.dump else None
                    while len(shared.z) <= args.scan:
                        shared.scan(min(args.pop, args.scan + 1 - len(shared.z)))
                    shared_time = time() - start
                else:
                    extra = shared_time
                s = shared.copy()
                s.gen = torch.Generator(b.device).manual_seed(10**6 + case)
                while len(s.z) <= args.budget:
                    n = min(args.pop, args.budget + 1 - len(s.z))
                    s.scan(n) if method == "scan" else s.combine(n, method)
            runtime, history = time() - start + extra, [dict(h) for h in s.history]
            for h in history:  # Only to measure, the search has ended.
                x = h.pop("x")
                h["valid"] = bool(b.referee(x[None].to(b.device)).argmax().item() in group(origin)) if x is not None else False
            best = s.best or {"z": s.z[-1], "x": image[0], "logits": logits, "lpips": torch.zeros(())}
            result = best["logits"].argmax().item()
            folder.mkdir(parents=True, exist_ok=True)
            if args.dump:
                torch.save({"seed": (image[0] * 255).round().byte().cpu(), "label": origin, "failures": s.dump}, folder / "failures.pt")
            save_image(image, folder / f"origin_{origin}.png")
            save_image(best["x"], folder / f"taget_{result}.png")
            (folder / "stats.json").write_text(json.dumps({
                "origin": origin, "target": result, "goal": args.goal, "success": s.best is not None, "budget_used": len(s.z) - 1 + trials, "seed_trials": trials,
                "runtime": runtime, "lpips": best["lpips"].item(), "y_0": logits.tolist(), "y_hat": best["logits"].tolist(), "z": best["z"].tolist(),
                "others": others, "curve": history}))
            print(f"case {case} {method}: first {next((h['used'] for h in history if h['best_lpips']), None)} "
                  + " ".join(f"{h['best_lpips'] or 9:.3f}" for h in history) + f" classes {len(history[-1]['wrong_classes'])} {runtime:.0f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--sut", default="default", choices=["default", "eff", "vit"])
    p.add_argument("--goal", default="any", choices=["any", "target"])
    p.add_argument("--space", default="class", choices=["class", "noise", "blend", "renoise"],
                   help="Ablations, the same search on the starting noise (noise) or on the latents between the steps (blend, renoise).")
    p.add_argument("--dump", action="store_true", help="Store every failure of the search in failures.pt.")
    p.add_argument("--phases", type=int, nargs=4, default=[0, 4, 8, 14], help="Denoising steps from which a modulation can start.")
    p.add_argument("--guard", action="store_true", help="Prefer failures for which the generator still sees the original class.")
    p.add_argument("--blocks", type=int, nargs=2, help="First and last transformer block that receive the mix, the others keep the class of the seed. Default: all.")
    p.add_argument("--methods", nargs="+", default=["projector", "scan", "random", "evolution", "search", "blindscan"])
    p.add_argument("--cases", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--seed_base", type=int, default=2 * 10**6)
    p.add_argument("--rivals", type=int, default=8)
    p.add_argument("--scan", type=int, default=100)
    p.add_argument("--budget", type=int, default=200)
    p.add_argument("--pop", type=int, default=20)
    p.add_argument("--batch", type=int, default=20)
    p.add_argument("--out", default="defaults/hynea/runs/blackbox_boundary_pilot")
    main(p.parse_args())
