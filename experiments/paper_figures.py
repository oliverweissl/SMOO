"""
Draws the result figures of the paper in one visual language. Run: python paper_figures.py [output dir]

RQ4_sweep.json holds the per-case values of the learning-rate sweep. Its FID values were read off the previously
published figures (vector coordinates), all other values come from the runs and RQ4_anonymized.csv.
"""
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image
from scipy.stats import pearsonr, spearmanr

mpl.use("Agg")

HERE = Path(__file__).parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "figures"

# One color per method; the same values are defined in the paper's main.tex.
COLORS = {"hynea": "#1f5fae", "mimicry": "#d9661f", "mrm": "#1b9e82"}
NAMES = {"hynea": "HyNeA", "mimicry": "Mimicry", "mrm": "GIFTbench"}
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

# Maximum learning rate of the schedule used in RQ1-RQ3.
SELECTED = {"ImageNet": 1e-4, "CelebA": 4e-4, "Driving": 4e-3}


def _errorbar(ax, x, values):
    """Mean with 25th-75th percentile."""
    mean = np.array([np.mean(v) for v in values])
    low, high = (np.array([np.percentile(v, p) for v in values]) for p in (25, 75))
    ax.errorbar(x, mean, yerr=[np.maximum(mean - low, 0), np.maximum(high - mean, 0)], fmt="-o",
                color=COLORS["hynea"], lw=1.3, ms=3.2, elinewidth=0.7, capsize=1.5, capthick=0.7)


def plot_sweep(data):
    """
    (a) Small multiples: one column per task, one row per measure, never two y-scales in one panel.
    (b) Human realism on ImageNet, by learning rate and by FID.
    """
    height = 2.75
    fig = plt.figure(figsize=(TEXT_WIDTH, height))
    left = fig.add_gridspec(3, 3, left=0.085, right=0.655, top=0.865, bottom=0.125, hspace=0.2, wspace=0.24)
    right = fig.add_gridspec(2, 1, left=0.765, right=0.975, top=0.865, bottom=0.125, hspace=0.62, height_ratios=[1, 1.75])
    axes = np.array([[fig.add_subplot(left[r, c]) for c in range(3)] for r in range(3)])

    def shade(ax, task):
        ax.axvspan(SELECTED[task] / 1.7, SELECTED[task] * 1.7, color=COLORS["hynea"], alpha=0.16, lw=0)
        ax.minorticks_off()
        ax.grid(axis="x", visible=False)

    for col, (task, rows) in enumerate(data.items()):
        x = [r["lr_max"] for r in rows]
        _errorbar(axes[0, col], x, [r["runtime"] for r in rows])
        _errorbar(axes[1, col], x, [r["ms_ssim"] for r in rows])
        axes[2, col].plot(x, [r["fid"] for r in rows], "-o", color=COLORS["hynea"], lw=1.3, ms=3.2)
        axes[0, col].set(title=task, yscale="log", ylim=(5, 6000), yticks=[10, 100, 1000])
        axes[1, col].set(ylim=(0, 1.03), yticks=[0, 0.5, 1])
        axes[2, col].set(ylim=(150, 530), yticks=[200, 350, 500])
        for row, ax in enumerate(axes[:, col]):
            ax.set_xscale("log")
            ax.set_xticks([1e-6, 1e-4, 1e-2] if task != "Driving" else [1e-4, 1e-2, 1])
            ax.tick_params(labelbottom=row == 2, labelleft=col == 0)
            shade(ax, task)
    for ax, label in zip(axes[:, 0], ("Runtime (s) ↓", "MS-SSIM ↑", "FID ↓")):
        ax.set_ylabel(label)
    fig.align_ylabels(axes[:, 0])
    axes[2, 1].set_xlabel("Maximum learning rate")

    rows = data["ImageNet"]
    fid, realism = [r["fid"] for r in rows], [np.mean(r["realism"]) for r in rows]
    r, rho = pearsonr(fid, realism), spearmanr(fid, realism)
    print(f"FID vs. realism: Pearson {r.statistic:.3f} (p={r.pvalue:.2g}), Spearman {rho.statistic:.3f} (p={rho.pvalue:.2g})")
    by_rate, by_fid = fig.add_subplot(right[0]), fig.add_subplot(right[1])
    _errorbar(by_rate, [r["lr_max"] for r in rows], [r["realism"] for r in rows])
    by_rate.set(xscale="log", ylim=(0, 1.03), yticks=[0, 0.5, 1], xlabel="Maximum learning rate", ylabel="Realism ↑", title="ImageNet")
    by_rate.set_xticks([1e-6, 1e-4, 1e-2])
    shade(by_rate, "ImageNet")
    used = [r["lr_max"] == SELECTED["ImageNet"] for r in rows]
    by_fid.scatter(np.array(fid)[used], np.array(realism)[used], s=95, color=COLORS["hynea"], alpha=0.2, lw=0)
    by_fid.scatter(fid, realism, s=16, color=COLORS["hynea"], edgecolor="white", linewidth=0.5, zorder=3)
    for x, y, row in zip(fid, realism, rows):
        if row["lr_max"] > 9e-4:
            name = {1e-3: "$10^{-3}$", 3e-3: r"$3{\cdot}10^{-3}$", 1e-2: "$10^{-2}$"}[row["lr_max"]]
            by_fid.annotate(name, (x, y), (-5, -2), textcoords="offset points", ha="right", fontsize=6.5)
    by_fid.set(xlabel="FID ↓", ylabel="Realism ↑", ylim=(0, 0.8), yticks=[0, 0.25, 0.5, 0.75], xlim=(250, 405), xticks=[260, 330, 400])
    fig.align_ylabels([by_rate, by_fid])
    for x, label in ((0.37, "(a) Trade-off per task"), (0.87, "(b) Human ratings")):
        fig.text(x, 0.97, label, ha="center", va="center", fontsize=7.5, fontweight="bold")
    fig.savefig(OUT / "sweep_tradeoff.pdf")


def plot_examples():
    """Seed/result pairs of all methods. Left: ImageNet and CelebA, right: two objects for Driving."""
    boxes = json.loads((HERE / "examples/driving_boxes.json").read_text())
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
                    image = f"{key}_{m}_{kind}"
                    ax.imshow(Image.open(HERE / f"examples/{image}.jpg"), aspect="auto")
                    ax.axis("off")
                    for bx, by, bw, bh, _ in boxes.get(image, {}).get("boxes", []):
                        ax.add_patch(Rectangle((bx - bw / 2, by - bh / 2), bw, bh, fill=False, ec=BOX, lw=0.9))
            x += width + group_gap
    assert x - group_gap <= TEXT_WIDTH, x
    fig.savefig(OUT / "examples.pdf", dpi=600)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    sweep = json.loads((HERE / "RQ4_sweep.json").read_text())
    plot_sweep(sweep)
    plot_examples()
