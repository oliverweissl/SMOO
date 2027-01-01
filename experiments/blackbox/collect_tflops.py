"""TFLOPs of the generator per test case of MODUS: images per denoising step (count_steps.py) times the cost of a step, plus the decoder (flops_per_image.py).
Run: python collect_tflops.py <folder of the counting runs with flops.json> <output .json>"""

import json
import sys
from pathlib import Path

RUNS, OUT = Path(sys.argv[1]), Path(sys.argv[2])
COST = json.loads((RUNS / "flops.json").read_text())
FOLDERS = {"imagenet_default": "imagenet/scan/runs/hynea_custom", "imagenet_eff": "imagenet/scan/runs/hynea_custom_eff", "imagenet_vit": "imagenet/scan/runs/hynea_custom_vit",
           "celeba_default": "celeba_free/scan/runs/hynea_custom_binary"}
report = {}
for name, folder in FOLDERS.items():
    stats, task = [json.loads(f.read_text()) for f in (RUNS / folder).glob("*/stats.json")], name.split("_")[0]
    assert len(stats) == 100, (name, len(stats))
    report[name] = [(s["generator_samples"] * COST[f"{task}_step"] + s["budget_used"] * COST[f"{task}_decode"]) / 1e12 for s in stats]
    print(name, "mean TFLOPs", round(sum(report[name]) / 100, 1), "min", round(min(report[name])), "max", round(max(report[name])))
OUT.write_text(json.dumps(report))
