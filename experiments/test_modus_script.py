"""
Run MODUS. This is the only script for it: every task, SUT, ablation, block selection and pilot uses the same procedure (defaults/modus/_modus_tester.py).

The settings of the paper are the defaults. Anything else has to be named with --set, and is printed and stored in config.json next to the results.

Examples:
    python experiments/test_modus_script.py search --task imagenet --sut vit --split final --out <folder>
    python experiments/test_modus_script.py blocks --task celeba --out <folder>
    python experiments/test_modus_script.py search --task imagenet --split final --set variant=latents --out <folder>      (ablation)
    python experiments/test_modus_script.py compare --task celeba --split final --cases 0 4 --old <old results> --out <folder>
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

from defaults.modus import TASKS, ModusConfig, ModusTester
from src.objectives import CriterionCollection
from src.objectives.classifier_criteria import FailureMargin
from src.objectives.image_criteria import LPIPS
from src.optimizer import ModulationOptimizer


def build(config: ModusConfig) -> ModusTester:
    """
    Connect the components.

    :param config: The settings.
    :returns: The tester.
    """
    task, device = TASKS[config.task], torch.device("cuda")
    if config.variant == "latents" and "starts" not in config.changed:  # No effect at step 0. These steps have the same noise levels for every generator.
        config.change(starts=task.manipulator.LATENT_STARTS)
    shared = {"blocks": config.blocks, "starts": config.starts, "variant": config.variant, "batch_size": config.round_size}
    return ModusTester(
        sut=task.sut(config.sut, device),
        manipulator=task.manipulator(device, **task.fixed, **config.generator, **shared),
        optimizer=ModulationOptimizer(round_size=config.round_size, proposals=config.proposals),
        objectives=CriterionCollection(FailureMargin(task.output), LPIPS(device)),
        config=config,
    )


def parse(text: str) -> tuple[str, Any]:
    """
    Read NAME=VALUE, for example blocks=0,1 or blocks=none or own=false.

    :param text: The argument.
    :returns: The name and the value.
    """
    name, value = text.split("=", 1)

    def convert(v: str) -> Any:
        if v.lower() in ("none", "true", "false"):
            return {"none": None, "true": True, "false": False}[v.lower()]
        for kind in (int, float):
            try:
                return kind(v)
            except ValueError:
                pass
        return v

    if name in ("blocks", "starts") and value.lower() != "none":
        return name, tuple(int(v) for v in value.split(","))
    return name, convert(value)


def compare(cases: list[int], old: Path, new: Path) -> None:
    """
    Compare repeated test cases with stored ones, to make sure that a change of the code did not change the method.

    :param cases: The numbers of the test cases.
    :param old: The stored results.
    :param new: The repeated results.
    """
    for case in cases:
        a, b = (json.loads(next(f.glob(f"custom_class_*_{case}/stats.json")).read_text()) for f in (old, new))
        rounds = [[h["best_lpips"] or 9 for h in s["curve"]] for s in (a, b)]
        path = [[i for i, v in enumerate(s["z"]) if v] for s in (a, b)]
        largest = max(abs(x - y) for x, y in zip(*rounds))
        print(f"case {case}: LPIPS {a['lpips']:.4f} {b['lpips']:.4f}, largest difference in a round {largest:.4f}, same path {path[0] == path[1]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["search", "blocks", "compare"])
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--sut", default="default", help="ImageNet: default (WideResNet), eff or vit.")
    parser.add_argument("--split", choices=ModusTester.SEEDS, default="pilot")
    parser.add_argument("--cases", type=int, nargs=2, metavar=("FIRST", "LAST"), help="Default: 0 to 99, for the block selection 0 to 19.")
    parser.add_argument("--set", nargs="+", default=[], metavar="NAME=VALUE", help="Settings that differ from the paper.")
    parser.add_argument("--old", type=Path, help="For compare: the stored results.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    first, last = args.cases or (0, 19 if args.command == "blocks" else 99)
    numbers = list(range(first, last + 1))
    settings = ModusConfig(args.task, args.sut, args.split, blocks=TASKS[args.task].blocks, generator=dict(TASKS[args.task].generator))
    settings.change(**dict(map(parse, args.set)))
    tester = build(settings)
    print("Changed from the paper:", settings.changed or "nothing", flush=True)
    if args.command == "blocks":
        print(json.dumps(tester.select_blocks(numbers, args.out), indent=1))
    else:
        tester.test(numbers, args.out)
        if args.command == "compare":
            compare(numbers, args.old, args.out)
