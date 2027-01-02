"""
Numbers and images for the paper that need the generator of MODUS. Uses the components of test_modus_script.py, so nothing of the method is repeated here.

    python experiments/modus_extras.py cost <flops.json>                                     FLOPs of one denoising step and one decoded image, per task
    python experiments/modus_extras.py tflops <flops.json> <output .json> <name>=<results>   TFLOPs per test case, for example imagenet_default=<folder>
    python experiments/modus_extras.py images <task> <case> <folder>                         A pilot seed with its first concept: growing share from steps 0 and 8, and single groups of blocks
"""

import json
import sys
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torchvision.utils import save_image

from _flop import count_flops
from test_modus_script import TASKS, ModusConfig, build

SHARES = (0.3, 0.45, 0.6, 0.8, 1.0)


class Part(torch.nn.Module):
    """A function of a manipulator as a module, so that fvcore can count it."""

    def __init__(self, function: Any, *modules: torch.nn.Module) -> None:
        """
        Wrap a function.

        :param function: The function.
        :param modules: The networks it uses.
        """
        super().__init__()
        self.function, self.parts = function, torch.nn.ModuleList(modules)

    def forward(self, x: Tensor) -> Tensor:
        """
        Call the function.

        :param x: The input.
        :returns: The output.
        """
        return self.function(x)


def tester(task: str, **changes: Any) -> Any:
    """
    Build MODUS with the settings of the paper.

    :param task: The task.
    :param changes: Settings to change.
    :returns: The tester.
    """
    config = ModusConfig(task, blocks=TASKS[task].blocks, generator=dict(TASKS[task].generator))
    config.change(**changes)
    return build(config)


def cost(out: Path) -> None:
    """
    Count one step and one decoded image for every task of the paper that can be run.

    :param out: The output file.
    """
    report = {}
    for task in ("imagenet", "celeba"):
        t = tester(task)
        m = t._manipulator
        m.set_label(t._label(0))
        x = m.draw_noise(torch.Generator("cuda").manual_seed(0))
        networks = (m._model, m._container.vae) if task == "imagenet" else (m._unet, m._vae)
        report[f"{task}_step"] = count_flops(Part(lambda z, m=m: m.step(z, 0, None), networks[0]), x) / m.PASSES
        report[f"{task}_decode"] = count_flops(Part(m.decode, networks[1]), x)
        print(task, {k: round(v / 1e12, 4) for k, v in report.items() if k.startswith(task)}, flush=True)
    out.write_text(json.dumps(report))


def tflops(costs: Path, out: Path, *results: str) -> None:
    """
    Calculate the TFLOPs of the generator for every test case, including its seed.

    :param costs: The output of cost.
    :param out: The output file.
    :param results: NAME=FOLDER, the name starts with the task.
    """
    price, report = json.loads(costs.read_text()), {}
    for entry in results:
        name, folder = entry.split("=", 1)
        task, stats = name.split("_")[0], [json.loads(f.read_text()) for f in sorted(Path(folder).glob("*/stats.json"))]
        report[name] = [(s["generator_samples"] * price[f"{task}_step"] + s["budget_used"] * price[f"{task}_decode"]) / 1e12 for s in stats]
        print(name, len(stats), "cases, mean", round(sum(report[name]) / len(stats), 1), "TFLOPs")
    out.write_text(json.dumps(report))


def images(task: str, case: int, out: Path) -> None:
    """
    Generate the example images of the figures.

    :param task: The task.
    :param case: The number of the pilot case.
    :param out: The output folder.
    """
    t = tester(task, blocks=None)
    m, (candidate, image, y, _), label = t._manipulator, t._find_seed(case), t._label(case)
    out.mkdir(parents=True, exist_ok=True)
    save_image(image, out / "seed.png")
    report: dict[str, Any] = {"label": label, "concept": m.concepts[0]}

    def generate(first: int, shares: tuple[float, ...], names: list[str]) -> None:
        w = torch.zeros(len(shares), len(m.starts), len(m.concepts), device="cuda")
        w[:, first:, 0] = torch.tensor(shares, device="cuda")[:, None]
        candidate.weights = w
        x = m.get_images(m.manipulate([candidate]))
        outputs = t._process(x)
        margin, change = t._evaluate(x, outputs, image, y, label)
        for name, picture, o, g, d in zip(names, x, outputs, margin.tolist(), change.tolist()):
            save_image(picture, out / f"{name}.png")
            report[name] = {"failure": g > 0, "lpips": round(d, 3)} | ({"prediction": int(o.argmax())} if t._task.output == "multiclass" else {})

    for first, start in ((0, m.starts[0]), (2, m.starts[2])):
        generate(first, SHARES, [f"step{start}_{round(s * 100)}" for s in SHARES])
    for g in range(len(m.GROUPS)):
        m.blocks = (g,)
        generate(0, (1.0,), [f"group{g}"])
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report))


if __name__ == "__main__":
    command, *rest = sys.argv[1:]
    if command == "cost":
        cost(Path(rest[0]))
    elif command == "tflops":
        tflops(Path(rest[0]), Path(rest[1]), *rest[2:])
    elif command == "images":
        images(rest[0], int(rest[1]), Path(rest[2]))
    else:
        sys.exit(__doc__)
