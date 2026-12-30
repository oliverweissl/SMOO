"""Black-box HyNeA, version 2: reach a failure, then shrink the change and correct it with the projector.

Every round fits the projector (logit change -> z) on the samples closest to the current best one. Before the first failure it proposes
how to reach the target class. After it, the change is pulled back towards the seed, the logits this costs are predicted, and the
projector proposes the change of z that restores exactly those. The ablations replace only the proposal, everything else is equal:
evolution (mean of the best quarter), random (random direction of the same length). search has no feedback, only independent samples.
"""

import argparse
import json
import sys
from pathlib import Path
from time import time

import torch

sys.path += [str(Path(__file__).resolve().parents[2]), str(Path(__file__).parent)]
from full_loop import lead, rival  # noqa: E402
from steering import Projector, TimedMix, contrast  # noqa: E402


def shrink_search(images, sut, distance, k, seed_logits, target, sigma, gen, method="projector", budget=300, pop=20, top=8, window=100, margin=0.3):
    """Returns the failure with the smallest visual change, and the best one after every round.

    With target None every wrong class counts as a failure (the rule of GIFTbench), otherwise only the target (the rule of Mimicry).
    """
    device, origin = seed_logits.device, seed_logits.argmax().item()
    gain = (lambda l: lead(l, target)) if target is not None else (lambda l: -lead(l, origin))
    rand = lambda *s: torch.rand(*s, generator=gen, device=device)
    randn = lambda *s: torch.randn(*s, generator=gen, device=device)
    zs, ls = torch.zeros(1, k, device=device), seed_logits[None]  # The seed itself is the first sample, its logits are known.
    ds = torch.zeros(1, device=device)
    anchor, anchor_logits, anchor_lead = zs[0], seed_logits, gain(seed_logits[None])[0]
    best, scale, used, history = None, sigma, 0, []

    def propose(at, at_logits, buffer):
        """Unit direction and length in z that should bring the target ahead of its strongest rival by the margin."""
        near = (zs - at).norm(dim=1).topk(min(window, len(zs)), largest=False).indices
        z, l = zs[near], ls[near]
        goal = target if target is not None else rival(at_logits, origin)  # Without a target: the closest wrong class.
        against, classes = rival(at_logits, goal) if target is not None else origin, at_logits.topk(top).indices
        for c in (goal, against):
            if c not in classes:
                classes[-1 if c == goal else -2] = c
        want = contrast(at_logits, classes, against, goal, buffer)
        step = Projector(z, l[:, classes] - seed_logits[classes])(want)
        if method == "evolution":
            other = z[gain(l).topk(max(len(z) // 4, 1)).indices].mean(0) - z.mean(0)
        elif method == "random":
            other = randn(k)
        else:
            return step
        return other / other.norm().clamp_min(1e-12) * step.norm()

    while used < budget:
        n = min(pop, budget - used)
        if method == "search" or (len(zs) == 1):
            z = sigma * 2 ** (rand(n, 1) * 5 - 2) * randn(n, k)
        elif best is None:
            step = propose(anchor, anchor_logits, margin)
            z = anchor + 2 ** (rand(n, 1) * 3 - 1) * step + scale * 2 ** (rand(n, 1) * 3 - 2) * randn(n, k) * (torch.arange(n, device=device) % 4 > 0)[:, None]
        else:
            z_best, l_best = best["z"], best["logits"]
            z = []
            for pull in (1 - rand(4) * 0.6).tolist():  # Four strengths of shrinking per round, a few corrections for each.
                at, at_logits = pull * z_best, seed_logits + pull * (l_best - seed_logits)
                step, m = propose(at, at_logits, margin), -(-n // 4)
                jitter = 0.5 * rand(m, 1) * z_best.norm() / k**0.5 * randn(m, k)
                jitter[0] = 0
                z.append(at + rand(m, 1) * 1.5 * step + jitter * pull)
            z = torch.cat(z)[:n]
        x = images(z)
        logits, d = sut(x), distance(x)
        used += n
        zs, ls, ds = torch.cat([zs, z]), torch.cat([ls, logits]), torch.cat([ds, d])
        score = gain(logits)
        if score.max() > anchor_lead:
            i = score.argmax()
            anchor, anchor_logits, anchor_lead = z[i], logits[i], score[i]
        cost = d.where(score > 0, torch.inf)
        i = cost.argmin()
        if score[i] > 0 and (best is None or cost[i] < best["lpips"]):
            best = {"z": z[i], "x": x[i], "logits": logits[i], "lpips": cost[i], "used": used}
        history.append({"used": used, "hits": int((score > 0).sum()), "best_lead": anchor_lead.item(),
                        "best_lpips": best["lpips"].item() if best else None, "x": best["x"].cpu() if best else None})
    return best or {"z": z[0], "x": x[score.argmax()], "logits": logits[score.argmax()], "lpips": d[score.argmax()], "used": used}, history


def main(args):
    from torchvision.utils import save_image

    from late_test import Bench
    from space_test import pick_target

    b, out = Bench(args.gpu, args.sut, args.batch), Path(args.out)
    for case in args.cases:
        origin, image, logits, states, trials = b.seed(case, args.seed_base)
        target = pick_target(logits, origin)
        others = [c for c in logits.argsort(descending=True).tolist() if c != origin][:8]
        for arm in args.arms:
            name, method = arm.split("_")
            folder = out / arm / "runs" / ("hynea_custom" + ("" if args.sut == "default" else f"_{args.sut}")) / f"custom_class_{origin}_{case}"
            if (folder / "stats.json").exists():
                continue
            space = TimedMix(b.sampler, b.table[origin][None], b.table[others], *{"mix": ((15,), (1,)), "timed": ((15, 25, 37), (1, 2, 4))}[name])

            @torch.no_grad()
            def images(z):
                def f(c):
                    with b.half:
                        latent = space(c, states[space.start])
                    return b.decode(latent)
                return b.run(f, z)

            start = time()
            best, history = shrink_search(images, b.sut, lambda x: b.distance(x, image), space.k, logits, target if args.goal == "target" else None, 0.2 / len(space.phases) ** 0.5,
                                          torch.Generator(b.device).manual_seed(case), method, args.budget)
            runtime, curve = time() - start, []
            for h in history:
                x = h.pop("x")
                h["valid"] = bool(b.referee(x[None].to(b.device)).argmax() == origin) if x is not None else False
                curve.append(h)
            result = best["logits"].argmax().item()
            hit = result == target if args.goal == "target" else result != origin
            folder.mkdir(parents=True, exist_ok=True)
            save_image(image, folder / f"origin_{origin}.png")
            save_image(best["x"], folder / f"taget_{target if args.goal == 'target' else result}.png")
            (folder / "stats.json").write_text(json.dumps({
                "origin": origin, "target": target, "success": hit, "budget_used": args.budget + trials, "seed_trials": trials, "runtime": runtime,
                "lpips": best["lpips"].item(), "y_0": logits.tolist(), "y_hat": best["logits"].tolist(), "z": best["z"].tolist(), "curve": curve}))
            first = next((h["used"] for h in curve if h["best_lpips"]), None)
            print(f"case {case} {arm}: first {first} lpips " + " ".join(f"{h['best_lpips'] or 9:.2f}{'v' if h['valid'] else '-'}" for h in curve[::2]) + f" {runtime:.0f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--sut", default="default", choices=["default", "eff", "vit"])
    p.add_argument("--goal", default="target", choices=["target", "any"], help="Second most likely class as in Mimicry, or any wrong class as in GIFTbench.")
    p.add_argument("--arms", nargs="+", default=["timed_projector", "timed_evolution", "timed_random", "timed_search", "mix_projector", "mix_search"])
    p.add_argument("--cases", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--seed_base", type=int, default=2 * 10**6)
    p.add_argument("--budget", type=int, default=300)
    p.add_argument("--batch", type=int, default=20)
    p.add_argument("--out", default="defaults/hynea/runs/blackbox_shrink_pilot")
    main(p.parse_args())
