"""Black-box HyNeA, version 3: the projector gets two signals, the SUT logits and the class evidence of the generator itself.

The SUT logits say whether the SUT fails, the class evidence (steering.class_evidence) whether the original class is still there.
Round 1 pushes towards the target class with different strengths and phases, plus random samples. Then every round fits the projector
(change of both signals -> z) near the best sample and proposes a z that keeps the failure and restores the evidence.

Parts that can be replaced, everything else stays equal:
  projector  evolution (mean of the best quarter), random (random direction of the same length), search (independent samples only)
  evidence   blind: the evidence is neither used to choose nor by the projector
  start      cold: round 1 is random
No classifier but the SUT is used in the search. The referee is only applied to the results.
"""

import argparse
import json
import sys
from pathlib import Path
from time import time

import torch

sys.path += [str(Path(__file__).resolve().parents[2]), str(Path(__file__).parent)]
from full_loop import lead, rival  # noqa: E402
from steering import Projector, TimedMix, class_evidence, contrast  # noqa: E402


def guided_search(probe, k, seed_logits, seed_evidence, target, warm, sigma, gen, method="projector", blind=False, budget=300, pop=20, top=8,
                  window=100, margin=0.3, weight=1.0):
    """probe(z) returns images, logits, visual change and evidence. warm(n, gen) returns the first samples or None.

    Returns the best failure and the history. A failure is better if visual change + weight * lost share of the evidence is smaller.
    With target None every wrong class counts as a failure (the rule of GIFTbench), otherwise only the target (the rule of Mimicry).
    """
    device, origin = seed_logits.device, seed_logits.argmax().item()
    rand = lambda *s: torch.rand(*s, generator=gen, device=device)
    randn = lambda *s: torch.randn(*s, generator=gen, device=device)
    gain = (lambda l: lead(l, target)) if target is not None else (lambda l: -lead(l, origin))
    zs, ls, es = torch.zeros(1, k, device=device), seed_logits[None], torch.ones(1, device=device)  # Evidence as share of the seed's.
    merits = gain(ls)
    top_z, top_l, top_e, top_merit, best, used, history = zs[0], ls[0], es[0], merits[0], None, 0, []

    def propose(at, l_at, e_at):
        """Change of z that brings the target ahead by the margin and restores the evidence."""
        near = (zs - at).norm(dim=1).topk(min(window, len(zs)), largest=False).indices
        goal = target if target is not None else rival(l_at, origin)
        against, classes = rival(l_at, goal) if target is not None else origin, l_at.topk(top).indices
        for c in (goal, against):
            if c not in classes:
                classes[-1 if c == goal else -2] = c
        signals, want = ls[near][:, classes] - seed_logits[classes], contrast(l_at, classes, against, goal, margin)
        if not blind:
            signals = torch.cat([signals, es[near, None]], 1)
            want = torch.cat([want, (1 - e_at).clamp_min(0)[None]])
        step = Projector(zs[near], signals)(want)
        if method == "projector":
            return step
        other = randn(k) if method == "random" else zs[near][merits[near].topk(max(len(near) // 4, 1)).indices].mean(0) - zs[near].mean(0)
        return other / other.norm().clamp_min(1e-12) * step.norm()

    while used < budget:
        n = min(pop, budget - used)
        if method == "search" or used == 0:
            z = sigma * 2 ** (rand(n, 1) * 5 - 2) * randn(n, k)
            if used == 0 and warm is not None and method != "search":
                first = warm(n // 2)
                z[: len(first)] = first
        else:
            z = []
            base = (top_z, top_l, top_e) if best is None else (best["z"], best["logits"], best["evidence"])
            for pull in ([1.0] * 4 if best is None else (1 - rand(4) * 0.6).tolist()):
                at, l_at, e_at = pull * base[0], seed_logits + pull * (base[1] - seed_logits), 1 + pull * (base[2] - 1)
                step, m = propose(at, l_at, e_at), -(-n // 4)
                size = max(base[0].norm().item() / k**0.5, sigma / 4)
                jitter = 0.5 * rand(m, 1) * size * randn(m, k)
                jitter[0] = 0
                z.append(at + rand(m, 1) * (1.5 if best else 3) * step + jitter)
            z = torch.cat(z)[:n]
        x, logits, change, evidence = probe(z)
        used += n
        e = evidence / seed_evidence
        cost = change + (0 if blind else weight) * (1 - e).clamp_min(0)
        merit = gain(logits).clamp_max(margin) - cost
        zs, ls, es, merits = torch.cat([zs, z]), torch.cat([ls, logits]), torch.cat([es, e]), torch.cat([merits, merit])
        i = merit.argmax()
        if merit[i] > top_merit:
            top_z, top_l, top_e, top_merit = z[i], logits[i], e[i], merit[i]
        hits = gain(logits) > 0
        i = cost.where(hits, torch.inf).argmin()
        if hits[i] and (best is None or cost[i] < best["cost"]):
            best = {"z": z[i], "x": x[i], "logits": logits[i], "lpips": change[i], "evidence": e[i], "cost": cost[i]}
        history.append({"used": used, "hits": int(hits.sum()), "best_lpips": best["lpips"].item() if best else None,
                        "evidence": best["evidence"].item() if best else None, "cost": best["cost"].item() if best else None, "x": best["x"].cpu() if best else None})
    if best is None:
        i = gain(logits).argmax()
        best = {"z": z[i], "x": x[i], "logits": logits[i], "lpips": change[i], "evidence": e[i], "cost": cost[i]}
    return best, history


def main(args):
    from torchvision.utils import save_image

    from late_test import Bench
    from models.predictors.load import load_imagenet_classifier
    from space_test import pick_target

    b, out = Bench(args.gpu, args.sut, args.batch), Path(args.out)
    second = load_imagenet_classifier("default" if args.sut == "eff" else "eff" if args.sut == "default" else "default").eval().to(b.device)
    for case in args.cases:
        origin, image, logits, states, trials = b.seed(case, args.seed_base)
        target = pick_target(logits, origin)
        others = [c for c in logits.argsort(descending=True).tolist() if c != origin][:8]
        evidence = lambda latent: torch.cat([class_evidence(b.sit.model, c, origin, target) for c in latent.split(args.batch)])
        final = None
        for arm in args.arms:
            name, method, *flags = arm.split("_")
            folder = out / arm / "runs" / ("hynea_custom" + ("" if args.sut == "default" else f"_{args.sut}")) / f"custom_class_{origin}_{case}"
            if (folder / "stats.json").exists():
                continue
            phases = {"timed": (8, 18, 30), "joint": (8, 18, 30), "late": (15, 25, 37), "latejoint": (15, 25, 37)}[name]
            space = TimedMix(b.sampler, b.table[origin][None], b.table[others], phases, (1, 2, 4), b.shift[:16] if "joint" in name else None)
            start = time()
            with b.half:
                if final is None:  # The seed's own evidence.
                    final = b.sampler(states[-1], b.table[origin][None], start=len(states) - 1)
                seed_evidence = evidence(final)[0]

            @torch.no_grad()
            def probe(z):
                with b.half:
                    latent = torch.cat([space(c, states[space.start]) for c in z.split(args.batch)])
                    e = evidence(latent)
                x = torch.cat([b.decode(c) for c in latent.split(args.batch)])
                return x, b.sut(x), b.distance(x, image), e

            def warm(n):  # Only the weight of the target (the first of the others): all phases, then single phases.
                z = torch.zeros(n, space.k, device=b.device)
                for i in range(n):
                    phase, power = i % (len(phases) + 1), (i // (len(phases) + 1) + 1) / -(-n // (len(phases) + 1))
                    z[i, [8 * p for p in (range(len(phases)) if phase == 0 else [phase - 1])]] = 0.7 * power
                return z

            gen = torch.Generator(b.device).manual_seed(case)
            best, history = guided_search(probe, space.k, logits, seed_evidence, target if args.goal == "target" else None, None if "cold" in flags else warm,
                                          0.2 / len(phases) ** 0.5, gen, method, "blind" in flags, args.budget)
            runtime = time() - start
            for h in history:  # Only to measure, the search has ended.
                x = h.pop("x")
                h["valid"] = bool(b.referee(x[None].to(b.device)).argmax() == origin) if x is not None else False
                h["valid2"] = bool(second(x[None].to(b.device)).argmax() == origin) if x is not None else False
            result = best["logits"].argmax().item()
            hit = result == target if args.goal == "target" else result != origin
            folder.mkdir(parents=True, exist_ok=True)
            save_image(image, folder / f"origin_{origin}.png")
            save_image(best["x"], folder / f"taget_{target if args.goal == 'target' else result}.png")
            (folder / "stats.json").write_text(json.dumps({
                "origin": origin, "target": target, "success": hit, "budget_used": args.budget + trials, "seed_trials": trials, "runtime": runtime,
                "lpips": best["lpips"].item(), "seed_evidence": seed_evidence.item(), "y_0": logits.tolist(), "y_hat": best["logits"].tolist(),
                "z": best["z"].tolist(), "curve": history}))
            first = next((h["used"] for h in history if h["best_lpips"]), None)
            print(f"case {case} {arm}: first {first} " + " ".join(f"{h['best_lpips'] or 9:.2f}/{h['evidence'] or 0:.2f}{'v' if h['valid'] else '-'}{'v' if h['valid2'] else '-'}"
                                                                 for h in history[::3]) + f" {runtime:.0f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--sut", default="default", choices=["default", "eff", "vit"])
    p.add_argument("--goal", default="target", choices=["target", "any"])
    p.add_argument("--arms", nargs="+", default=["joint_projector", "timed_projector", "joint_random", "joint_evolution", "joint_search", "joint_projector_blind"])
    p.add_argument("--cases", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--seed_base", type=int, default=2 * 10**6)
    p.add_argument("--budget", type=int, default=300)
    p.add_argument("--batch", type=int, default=20)
    p.add_argument("--out", default="defaults/hynea/runs/blackbox_guided_pilot")
    main(p.parse_args())
