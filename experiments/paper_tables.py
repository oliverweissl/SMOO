"""Writes the result tables of the paper from the files of evaluate.py. Run: python paper_tables.py <results dir> <paper dir>

Results: <task>_<sut>.json (imagenet_default, imagenet_eff, imagenet_vit, celeba_default, driving_default) with the methods MODUS, Mimicry and
GIFTbench, and ablation.json with the versions of MODUS on the same test cases. The answers of the vision-language model are in vlm_*.json (vlm_judge.py). Anything that is not measured yet becomes \\pending, it is never guessed.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon

RESULTS, PAPER = Path(sys.argv[1]), Path(sys.argv[2])
SETTINGS = [("imagenet_default", "imagenet", "WRN"), ("imagenet_eff", "imagenet", "EN2"), ("imagenet_vit", "imagenet", "ViT"),
            ("celeba_default", "celeba", "RN50"), ("driving_default", "yolo", "YOLOv8")]
ROWS = {"MODUS": r"\hl\toolrow", "Mimicry": r"\mimicryrow", "GIFTbench": r"\mrmrow"}
# Generator cost per image in TFLOPs (RQ2_Flops.ipynb). The one of MODUS depends on the start steps, so it is counted per test case (modus_tflops.json, written by
# blackbox/collect_tflops.py from the runs of count_steps.py).
TFLOPS = {("Mimicry", "imagenet"): 401 / 268, ("Mimicry", "celeba"): 55 / 744, ("GIFTbench", "imagenet"): 7387 / 700, ("GIFTbench", "celeba"): 18963 / 1796,
          ("GIFTbench", "yolo"): 13486 / 232}
# Measure, better direction, decimals, show the standard deviation, tasks it exists for.
EFFECT = [("flip", 1, 2, False, "imagenet celeba yolo"), ("label_kept", 1, 2, False, "imagenet celeba yolo"),
          ("ms_ssim", 1, 3, True, "imagenet celeba yolo"), ("lpips", -1, 3, True, "imagenet celeba yolo"),
          ("diversity", 1, 3, False, "imagenet celeba yolo"), ("trace_difference", -1, 1, False, "imagenet celeba yolo")]
COST = [("evaluations", -1, 0, True, "imagenet celeba yolo"), ("first_failure", -1, 0, True, "imagenet celeba yolo"),
        ("runtime", -1, 1, False, "imagenet celeba yolo"), ("tflops", -1, 0, True, "imagenet celeba yolo")]

MODUS_TFLOPS = json.loads((RESULTS / "modus_tflops.json").read_text()) if (RESULTS / "modus_tflops.json").exists() else {}
ANSWERS = {k: v for file in sorted(RESULTS.glob("vlm_*.json")) for k, v in json.loads(file.read_text()).items()}


def load(name):
    file = RESULTS / f"{name}.json"
    data = {m: {k: np.array(v) for k, v in d.items()} for m, d in json.loads(file.read_text()).items()} if file.exists() else {}
    task, sut = name.split("_") if "_" in name else ("imagenet", "ablation")
    for m, d in data.items():  # Label kept: the prediction changed, but the image still shows what the SUT saw in the seed.
        answers = ANSWERS.get(f"{task}:{'default' if (sut, m) == ('ablation', 'MODUS') else sut}:{m}")
        if answers is not None:
            assert len(answers["result"]) == len(d["flip"]), (name, m)
            expected = d["seed_value"] > 0 if task == "celeba" else np.ones(len(d["flip"]), dtype=bool)
            d["label_kept"] = ((d["flip"] > 0) & ((np.array(answers["result"]) > 0.5) == expected)).astype(float)
            print(f"{name} {m}: the model agrees with the label of the seed in {((np.array(answers['seed']) > 0.5) == expected).mean():.3f} of the cases")
    return data


def center(key, values):
    return np.median(values) if key == "runtime" else np.nanmean(values)  # One stalled run would dominate the mean runtime.


def cells(data, method, measures, task, tests=None):
    """One row. A dagger marks a baseline that MODUS is significantly better than."""
    out = []
    for key, sign, digits, sd, tasks in measures:
        shade = r"\hl" if method == "MODUS" else ""
        if task not in tasks:
            out.append(shade + "--")
            continue
        values = {m: d[key] for m, d in data.items() if key in d}
        if method not in values:
            out.append(shade + r"\pending")
            continue
        shown = {m: round(center(key, v), digits) for m, v in values.items()}
        text = f"{shown[method]:.{digits}f}"
        if "MODUS" in values and len(values) > 1 and shown[method] == max(shown.values(), key=lambda v: sign * v):
            text = rf"\best{{{text}}}"
        if sd:
            text += rf"\sd{{{np.nanstd(values[method]):.{digits}f}}}"
        if tests is not None:
            text += r"\sig" if tests.get((method, key), 1) < 0.05 else ""
        elif method != "MODUS" and "MODUS" in values and len(values[method]) > 1:
            p = mannwhitneyu(values["MODUS"], values[method], nan_policy="omit", alternative="greater" if sign > 0 else "less").pvalue
            print(f"{method:10} {key:15} p = {p:.2g}")
            text += r"\sig" if p < 0.05 else ""
        out.append(shade + text)
    return out


def comparison(measures):
    lines = []
    for task in ("imagenet", "celeba", "yolo"):
        settings = [s for s in SETTINGS if s[1] == task]
        methods = [m for m in ROWS if (m, task) != ("Mimicry", "yolo")]  # Mimicry has no generator for driving scenes.
        first = rf"\multirow{{{len(settings) * len(methods)}}}{{*}}{{\{task}[icon]}}"
        for i, (name, _, sut) in enumerate(settings):
            data = load(name)
            for m, d in data.items():
                if (m, task) in TFLOPS:
                    d["tflops"] = d["evaluations"] * TFLOPS[m, task]
                elif m == "MODUS" and name in MODUS_TFLOPS:
                    d["tflops"] = np.array(MODUS_TFLOPS[name])
            print(f"\n{name}")
            for j, m in enumerate(methods):
                head = [first if i + j == 0 else "", rf"\multirow{{{len(methods)}}}{{*}}{{{sut}}}" if j == 0 else "", ROWS[m]]
                lines.append(" & ".join(head + cells(data, m, measures, task)) + r" \\")
            lines.append(rf"\cmidrule(lr){{2-{3 + len(measures)}}}" if i < len(settings) - 1 else r"\midrule")
    return lines[:-1]


def ablation():
    versions = [("MODUS", r"\hl\toolrow"), ("random_paths", "Random paths and shares"), ("random_mixes", "Random mixes"), ("noise", "Starting noise")]
    measures, data = EFFECT, load("ablation")
    difference = lambda d, k: (d[k] - data["MODUS"][k])[~np.isnan(d[k] - data["MODUS"][k])]  # Only test cases for which both versions found a failure.
    raw = [(wilcoxon(difference(d, k)).pvalue if np.any(difference(d, k)) else 1.0, m, k, np.mean(difference(d, k)) * sign)
           for m, d in data.items() if m != "MODUS" for k, sign in (("label_kept", 1), ("ms_ssim", 1), ("lpips", -1))]
    tests, adjusted = {}, 0.0
    for i, (p, m, k, gain) in enumerate(sorted(raw)):  # Holm correction, a dagger only where the version is worse than MODUS.
        adjusted = max(adjusted, min(1.0, p * (len(raw) - i)))
        tests[m, k] = adjusted if gain < 0 else 1.0
        print(f"ablation {m} {k}: gain {gain:+.3f}, corrected p = {adjusted:.2g}")
    return [" & ".join([label] + cells(data, m, measures, "imagenet", tests)) + r" \\" for m, label in versions]


for name, rows in (("rq1", comparison(EFFECT)), ("rq2", comparison(COST)), ("ablation", ablation())):
    (PAPER / "tables" / f"{name}_rows.tex").write_text("% Written by experiments/paper_tables.py, do not edit.\n" + "\n".join(rows) + "\n")
