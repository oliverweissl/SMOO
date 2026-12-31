"""Writes the result tables of the paper from the files of evaluate.py. Run: python paper_tables.py <results dir> <paper dir>

Results: <task>_<sut>.json (imagenet_default, imagenet_eff, imagenet_vit, celeba_default, driving_default) with the methods MODUS, Mimicry and
GIFTbench, and ablation.json with the versions of MODUS on the same test cases. The answers of the vision-language model are in answers_*.json (vlm_judge.py), the classes the SUT predicts in predictions_imagenet.json (sut_predictions.py). Anything that is not measured yet becomes \\pending, it is never guessed.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon

sys.path += [str(Path(__file__).parent), str(Path(__file__).resolve().parents[1])]
from evaluate import group

RESULTS, PAPER = Path(sys.argv[1]), Path(sys.argv[2])
LARGE = 0.71  # Usual threshold for a large Vargha-Delaney effect.
SETTINGS = [("imagenet_default", "imagenet", "WRN"), ("imagenet_eff", "imagenet", "EN2"), ("imagenet_vit", "imagenet", "ViT"),
            ("celeba_default", "celeba", "RN50"), ("driving_default", "yolo", "YOLOv8")]
ROWS = {"MODUS": r"\hl\toolrow", "Mimicry": r"\mimicryrow", "GIFTbench": r"\mrmrow"}
# Generator cost per image in TFLOPs (RQ2_Flops.ipynb). The one of MODUS depends on the start steps, so it is counted per test case (modus_tflops.json, written by
# blackbox/collect_tflops.py from the runs of count_steps.py).
TFLOPS = {("Mimicry", "imagenet"): 401 / 268, ("Mimicry", "celeba"): 55 / 744, ("GIFTbench", "imagenet"): 7387 / 700, ("GIFTbench", "celeba"): 18963 / 1796,
          ("GIFTbench", "yolo"): 13486 / 232}
# Measure, better direction, decimals, show the standard deviation, tasks it exists for.
EFFECT = [("flip", 1, 2, False, "imagenet celeba yolo"), ("label_kept", 1, 2, False, "imagenet celeba yolo"), ("wrong_classes", 1, 1, False, "imagenet"),
          ("ms_ssim", 1, 3, True, "imagenet celeba yolo"), ("lpips", -1, 3, True, "imagenet celeba yolo"),
          ("diversity", 1, 3, False, "imagenet celeba yolo"), ("trace_difference", -1, 1, False, "imagenet celeba yolo")]
COST = [("evaluations", -1, 0, True, "imagenet celeba yolo"), ("first_failure", -1, 0, True, "imagenet celeba yolo"),
        ("runtime", -1, 1, False, "imagenet celeba yolo"), ("tflops", -1, 0, True, "imagenet celeba yolo")]

MODUS_TFLOPS = json.loads((RESULTS / "modus_tflops.json").read_text()) if (RESULTS / "modus_tflops.json").exists() else {}
ANSWERS = {k: v for file in sorted(RESULTS.glob("answers_*.json")) for k, v in json.loads(file.read_text()).items()}
PREDICTIONS = json.loads((RESULTS / "predictions_imagenet.json").read_text())


def load(name):
    file = RESULTS / f"{name}.json"
    data = {m: {k: np.array(v) for k, v in d.items()} for m, d in json.loads(file.read_text()).items()} if file.exists() else {}
    task, sut = name.split("_") if "_" in name else ("imagenet", "ablation")
    for m, d in data.items():
        key = f"{task}:{'default' if (sut, m) == ('ablation', 'MODUS') else sut}:{m}"
        answers, seen = ANSWERS.get(key), PREDICTIONS.get(key)
        if answers is not None:  # Label kept: the prediction changed, but the model gives the same answer for the seed and the result.
            assert len(answers["result"]) == len(d["flip"]), (name, m)
            same = [b in group(a) if task == "imagenet" else a == b for a, b in zip(answers["seed"], answers["result"])]
            d["label_kept"] = ((d["flip"] > 0) & np.array(same)).astype(float)
            right = [a in group(c) for a, c in zip(answers["seed"], answers["label"])] if task == "imagenet" else np.array(answers["seed"]) == d.get("seed_value", 1)
            print(f"{name} {m}: the model agrees with the label of the seed in {np.mean(right):.3f} of the cases")
        if seen is not None:  # Variety of the failures: different wrong classes per seed class. Every method has about ten test cases for each class it supports.
            wrong = {c: {b for c2, a, b in zip(seen["label"], seen["seed"], seen["result"]) if c2 == c and a != b} for c in sorted(set(seen["label"]))}
            d["wrong_classes"] = np.array([len(v) for v in wrong.values()], dtype=float)
    return data


def center(key, values):
    return np.median(values) if key == "runtime" else np.nanmean(values)  # One stalled run would dominate the mean runtime.


def holm(raw):
    """Corrected p-values for a dictionary of p-values."""
    adjusted, highest = {}, 0.0
    for i, (k, p) in enumerate(sorted(raw.items(), key=lambda x: x[1])):
        highest = max(highest, min(1.0, p * (len(raw) - i)))
        adjusted[k] = highest
    return adjusted


def advantage(modus, other, sign):
    """Vargha-Delaney effect size: probability that a test case of MODUS has the better value, ties count half."""
    a, b = (x[~np.isnan(x)] * sign for x in (modus, other))
    return np.mean([(x > b).mean() + 0.5 * (x == b).mean() for x in a])


def mark(p, effect):
    return "" if p >= 0.05 else r"\sigl" if effect >= LARGE else r"\sig"


def cells(data, method, measures, task, tests):
    """One row. A dagger marks a baseline that MODUS is significantly better than, a double dagger a large effect."""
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
        text += mark(*tests.get((method, key), (1, 0)))
        out.append(shade + text)
    return out


def comparison(measures):
    """Rows of one table. All tests of the table are corrected together."""
    everything = {s[0]: load(s[0]) for s in SETTINGS}
    raw, effect = {}, {}
    for name, task, _ in SETTINGS:
        data = everything[name]
        for m, d in data.items():
            if (m, task) in TFLOPS:
                d["tflops"] = d["evaluations"] * TFLOPS[m, task]
            elif m == "MODUS" and name in MODUS_TFLOPS:
                d["tflops"] = np.array(MODUS_TFLOPS[name])
        for m, d in data.items():
            for key, sign, *_, tasks in measures:
                if m != "MODUS" and task in tasks and key in d and key in data.get("MODUS", {}) and len(d[key]) > 1:
                    raw[name, m, key] = mannwhitneyu(data["MODUS"][key], d[key], nan_policy="omit", alternative="greater" if sign > 0 else "less").pvalue
                    effect[name, m, key] = advantage(data["MODUS"][key], d[key], sign)
    tests = {k: (p, effect[k]) for k, p in holm(raw).items()}
    for (name, m, key), (p, e) in tests.items():
        print(f"{name:17} {m:10} {key:15} p = {raw[name, m, key]:.2g}, corrected {p:.2g}, effect {e:.2f}")
    print(len(raw), "tests")
    lines = []
    for task in ("imagenet", "celeba", "yolo"):
        settings = [s for s in SETTINGS if s[1] == task]
        methods = [m for m in ROWS if (m, task) != ("Mimicry", "yolo")]  # Mimicry has no generator for driving scenes.
        first = rf"\multirow{{{len(settings) * len(methods)}}}{{*}}{{\{task}[icon]}}"
        for i, (name, _, sut) in enumerate(settings):
            data, own = everything[name], {k[1:]: v for k, v in tests.items() if k[0] == name}
            for j, m in enumerate(methods):
                head = [first if i + j == 0 else "", rf"\multirow{{{len(methods)}}}{{*}}{{{sut}}}" if j == 0 else "", ROWS[m]]
                lines.append(" & ".join(head + cells(data, m, measures, task, own)) + r" \\")
            lines.append(rf"\cmidrule(lr){{2-{3 + len(measures)}}}" if i < len(settings) - 1 else r"\midrule")
    return lines[:-1]


def ablation():
    versions = [("MODUS", r"\hl\toolrow"), ("random_paths", "Random paths and shares"), ("random_mixes", "Random mixes"), ("noise", "Starting noise")]
    measures, data = EFFECT, load("ablation")
    difference = lambda d, k: (d[k] - data["MODUS"][k])[~np.isnan(d[k] - data["MODUS"][k])]  # Only test cases for which both versions found a failure.
    pairs = [(m, k, sign) for m in data if m != "MODUS" for k, sign in (("label_kept", 1), ("ms_ssim", 1), ("lpips", -1))]
    adjusted = holm({(m, k): wilcoxon(difference(data[m], k)).pvalue if np.any(difference(data[m], k)) else 1.0 for m, k, _ in pairs})
    tests = {}
    for m, k, sign in pairs:  # A mark only where the version is worse than MODUS.
        gain, size = np.mean(difference(data[m], k)) * sign, advantage(data["MODUS"][k], data[m][k], sign)
        tests[m, k] = (adjusted[m, k] if gain < 0 else 1.0, size)
        print(f"ablation {m} {k}: gain {gain:+.3f}, corrected p = {adjusted[m, k]:.2g}, effect {size:.2f}")
    return [" & ".join([label] + cells(data, m, measures, "imagenet", tests)) + r" \\" for m, label in versions]


for name, rows in (("rq1", comparison(EFFECT)), ("rq2", comparison(COST)), ("ablation", ablation())):
    (PAPER / "tables" / f"{name}_rows.tex").write_text("% Written by experiments/paper_tables.py, do not edit.\n" + "\n".join(rows) + "\n")
