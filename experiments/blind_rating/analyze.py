"""Analyze the blind ratings: python experiments/blind_rating/analyze.py ratings.json [...]

Each file holds one rater ({"answers": {...}}) or a list of raters. Fixed before any rating was collected:
the unit is the image pair (mean over raters), tests are two-sided Wilcoxon signed-rank tests over pairs.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

KEY = Path(__file__).resolve().parents[2] / "defaults/hynea/runs/blind_rating/key.json"


def main(files: list[str]) -> None:
    key = json.loads(KEY.read_text())
    raters = []
    for f in files:
        d = json.loads(Path(f).read_text())
        raters += d if isinstance(d, list) else [d]
    real, label, counts = {}, {}, {"none": 0, "noise": 0, "same": 0}
    kept = {"none": [], "noise": []}
    for r in raters:
        for pair, a in r["answers"].items():
            arm = "same" if a["real"] == "same" else key[pair][a["real"]]
            counts[arm] += 1
            real.setdefault(pair, []).append({"none": 1, "noise": -1, "same": 0}[arm])
            keep = {key[pair][img]: v == "yes" for img, v in a["label"].items()}
            for k, v in keep.items():
                kept[k].append(v)
            label.setdefault(pair, []).append(int(keep["none"]) - int(keep["noise"]))
    print(f"{len(raters)} raters, {len(real)} pairs. More realistic: HyNeA {counts['none']}, "
          f"noise {counts['noise']}, no difference {counts['same']}")
    print(f"Class still visible: HyNeA {np.mean(kept['none']):.3f}, noise {np.mean(kept['noise']):.3f}")
    for name, d in (("realism", real), ("label", label)):
        x = np.array([np.mean(v) for v in d.values()])
        p = wilcoxon(x).pvalue if np.any(x) else 1.0
        print(f"{name}: mean preference for HyNeA {x.mean():+.3f} (-1 to 1), p={p:.4f}")


if __name__ == "__main__":
    main(sys.argv[1:])
