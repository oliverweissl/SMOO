"""
Draws the result figures of the paper in one visual language.
Run: python paper_figures.py <output dir> <MODUS folder> <Mimicry folder> <GIFTbench folder> <Mimicry CelebA folder> <MODUS CelebA folder>
The first three folders hold the ImageNet runs with WideResNet.
"""
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

mpl.use("Agg")

HERE = Path(__file__).parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "figures"

# One color per method; the same values are defined in the paper's main.tex.
COLORS = {"hynea": "#1f5fae", "mimicry": "#d9661f", "mrm": "#1b9e82"}
NAMES = {"hynea": "MODUS", "mimicry": "Mimicry", "mrm": "GIFTbench"}
INK, MUTED, GRID, BOX = "#191919", "#666666", "#e3e3e3", "#ffd400"
TEXT_WIDTH = 5.48  # inches, acmsmall

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
    "pdf.fonttype": 42,
})

# Final runs of the black-box search, one line per SUT. SUTs that have not finished are left out.
RUNS = HERE.parent / "defaults/hynea/runs/blackbox_final_v6/class/scan/runs"
SUTS = {"WideResNet": ("hynea_custom", "#6a4ce2", "o"), "EfficientNetV2": ("hynea_custom_eff", "#a87900", "s"), "ViT": ("hynea_custom_vit", "#d6457f", "^")}
STARTS = [0, 4, 8, 14]  # First denoising step of every phase.
CASES = 100


def plot_budget():
    """(a) Visual change of the best failure so far, (b) different wrong classes found so far, (c) start step of the final modulation."""
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 1.6), gridspec_kw={"left": 0.07, "right": 0.995, "top": 0.8, "bottom": 0.23, "wspace": 0.32})
    done = {}
    for name, (folder, color, marker) in SUTS.items():
        stats = [json.loads(f.read_text()) for f in sorted((RUNS / folder).glob("*/stats.json"))]
        if len(stats) == CASES:
            done[name] = stats, color, marker
        else:
            print(f"{name}: only {len(stats)} of {CASES} cases, not drawn.")
    for k, (name, (stats, color, marker)) in enumerate(done.items()):
        used = [h["used"] for h in stats[0]["curve"]]
        lpips = np.array([[np.inf if h["best_lpips"] is None else h["best_lpips"] for h in s["curve"]] for s in stats])
        low, mid, high = (np.percentile(lpips, q, axis=0, method="nearest") for q in (25, 50, 75))
        axes[0].fill_between(used, low, high, color=color, alpha=0.13, lw=0)
        axes[0].plot(used, mid, color=color, marker=marker, lw=1.3, ms=3.4, mec="white", mew=0.4, label=name)
        axes[1].plot(used, np.mean([[len(h["wrong_classes"]) for h in s["curve"]] for s in stats], axis=0), color=color, marker=marker, lw=1.3, ms=3.4,
                     mec="white", mew=0.4)
        first = [next(p for p in range(4) if max(s["z"][8 * p : 8 * p + 8]) > 0) for s in stats]
        share, width = np.bincount(first, minlength=4) / len(first), 0.75 / len(done)
        axes[2].bar(np.arange(4) + (k - (len(done) - 1) / 2) * width, share, width * 0.92, color=color)
        print(name, "median LPIPS", mid.round(3), "start step", dict(zip(STARTS, share)))
    for ax, title, label in zip(axes, ("(a) Visual change", "(b) Wrong classes found", "(c) Start of the modulation"), ("SUT evaluations",) * 2 + ("Denoising step",)):
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel(label)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("LPIPS to the seed")
    axes[1].set_ylabel("Classes per test case")
    axes[2].set_ylabel("Share of test cases")
    axes[2].set_xticks(range(4), STARTS)
    for ax in axes[:2]:
        ax.set_xticks([20, 40, 60, 80, 100])
    if len(done) > 1:
        fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc="upper center", frameon=False, fontsize=6.5)
        axes[0].get_gridspec().update(top=0.7)  # The grid has its own margins, subplots_adjust does not change them.
    fig.savefig(OUT / "budget.pdf")


def pick_examples():
    """Images and changed prediction per method and row. For runs evaluated by evaluate.py, this is the test case with the median LPIPS among the
    successful ones, so the choice is not made by hand. The other images of GIFTbench are stored in examples/. Missing entries stay blank."""
    import torch

    sys.path += [str(HERE), str(HERE.parent)]
    from evaluate import read
    from models.predictors.load import load_imagenet_classifier
    from torchvision.models import Wide_ResNet50_2_Weights

    names, sut, picked = Wide_ResNet50_2_Weights.IMAGENET1K_V2.meta["categories"], load_imagenet_classifier("default").eval(), {}
    modus, mimicry, gift, mimicry_celeba, modus_celeba = sys.argv[2:7]
    for row, label, file, folders in (("imagenet_teddybear", 850, "imagenet_default", {"hynea": modus, "mimicry": mimicry, "mrm": gift}),
                                      ("celeba_smiling", 31, "celeba_default", {"hynea": modus_celeba, "mimicry": mimicry_celeba})):
        report = json.loads((HERE.parent / f"defaults/hynea/runs/evaluation/{file}.json").read_text())
        for m, folder in folders.items():
            cases, v = read(Path(folder)), report[NAMES[m]]
            assert len(cases) == len(v["flip"])
            hits = sorted((v["lpips"][i], i) for i, c in enumerate(cases) if c.label == label and v["flip"][i])
            c, predicted = cases[hits[(len(hits) - 1) // 2][1]], None
            if row.startswith("imagenet"):
                with torch.no_grad():
                    predicted = names[sut(c.result[None])[0].argmax().item()]
            picked[m, row] = [x.permute(1, 2, 0).numpy() for x in (c.seed, c.result)], predicted
    for row in ("celeba_smiling", "driving_car", "driving_trafficlight"):
        picked["mrm", row] = [Image.open(HERE / f"examples/{row}_mrm_{kind}.jpg") for kind in ("seed", "result")], None
    return picked


def plot_examples():
    """Seed/result pairs of all methods. Left: ImageNet and CelebA, right: two objects for Driving."""
    picked, boxes = pick_examples(), json.loads((HERE / "examples/driving_boxes.json").read_text())
    blocks = [(["hynea", "mimicry", "mrm"], [("imagenet_teddybear", "ImageNet", "Teddy bear"), ("celeba_smiling", "CelebA", "Smiling")]),
              (["hynea", "mrm"], [("driving_car", "Driving", "Car"), ("driving_trafficlight", "Driving", "Traffic light")])]
    s, gap, group_gap, label, head = 0.457, 0.025, 0.06, 0.225, 0.3
    height = 2 * s + gap + head
    fig = plt.figure(figsize=(TEXT_WIDTH, height))
    text = lambda x, y, t, **k: fig.text(x / TEXT_WIDTH, y / height, t, **{"ha": "center", "va": "center", "fontsize": 7, **k})
    x = 0.0
    for methods, rows in blocks:
        x += label
        for r, (_, task, target) in enumerate(rows):
            y = height - head - r * (s + gap) - s / 2
            text(x - 0.165, y, task, rotation=90, fontsize=6.5, fontweight="bold")
            text(x - 0.06, y, target, rotation=90, fontsize=6, color=MUTED)
        for m in methods:
            width = 2 * s + gap
            fig.add_artist(Rectangle((x / TEXT_WIDTH, (height - 0.165) / height), width / TEXT_WIDTH, 0.025 / height,
                                     color=COLORS[m], transform=fig.transFigure))
            text(x + width / 2, height - 0.07, NAMES[m], fontweight="bold")
            for c, kind in enumerate(("seed", "result")):
                left = x + c * (s + gap)
                text(left + s / 2, height - 0.23, kind.capitalize(), fontsize=6.5, color=MUTED)
                for r, (key, _, _) in enumerate(rows):
                    ax = fig.add_axes([left / TEXT_WIDTH, (height - head - r * (s + gap) - s) / height, s / TEXT_WIDTH, s / height])
                    if (m, key) not in picked:  # Not measured yet.
                        ax.set(xticks=[], yticks=[])
                        ax.spines[:].set(visible=True, color="#bbbbbb", linestyle=(0, (3, 3)))
                        continue
                    images, predicted = picked[m, key]
                    ax.imshow(images[c], aspect="auto")
                    ax.axis("off")
                    for bx, by, bw, bh, _ in boxes.get(f"{key}_{m}_{kind}", {}).get("boxes", []):
                        ax.add_patch(Rectangle((bx - bw / 2, by - bh / 2), bw, bh, fill=False, ec=BOX, lw=0.9))
                    if kind == "result" and predicted:
                        ax.text(0.5, 0.03, predicted, transform=ax.transAxes, ha="center", va="bottom", fontsize=4.2, color="white",
                                bbox={"facecolor": "black", "alpha": 0.6, "lw": 0, "pad": 0.8})
            x += width + group_gap
    assert x - group_gap <= TEXT_WIDTH, x
    fig.savefig(OUT / "examples.pdf", dpi=600)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    plot_budget()
    plot_examples()
