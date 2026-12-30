"""Pilot: move the class embedding only towards the target class, inside a window of denoising steps. Grid of window and weight, no search."""

import argparse
import sys
from pathlib import Path

import torch

sys.path += [str(Path(__file__).resolve().parents[2]), str(Path(__file__).parent)]
from late_test import Bench  # noqa: E402
from space_test import pick_target  # noqa: E402

WINDOWS = [(0, 50), (5, 50), (10, 50), (15, 50), (20, 50), (25, 50), (30, 50), (35, 50), (5, 15), (10, 20), (15, 25), (20, 30), (25, 35)]
WEIGHTS = [0.15, 0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0]


def main(args):
    b, out = Bench(args.gpu, args.sut), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for case in args.cases:
        origin, image, logits, states, _ = b.seed(case)
        target, rows = pick_target(logits, origin), {}
        y, w = b.table[origin][None], torch.tensor(WEIGHTS, device=b.device)[:, None]
        for start, end in WINDOWS:
            moved = y + w * (b.table[target] - y)
            with torch.no_grad(), b.half:
                z = b.sampler(states[start].expand(len(w), -1, -1, -1), lambda i: moved if start <= i < end else y.expand(len(w), -1), start=start)
            x = b.decode(z)
            rows[start, end] = {"logits": b.sut(x).cpu(), "lpips": b.distance(x, image).cpu(), "referee": b.referee(x).argmax(1).cpu()}
        torch.save({"origin": origin, "target": target, "seed": logits.cpu(), "rows": rows}, out / f"{args.sut}_{case}.pt")
        print("case", case, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--sut", default="default")
    p.add_argument("--cases", type=int, nargs="+", default=list(range(20)))
    p.add_argument("--out", default="defaults/hynea/runs/blackbox_window_pilot")
    main(p.parse_args())
