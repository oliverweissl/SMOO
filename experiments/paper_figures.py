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
    """Small multiples: one column per task, one row per measure, never two y-scales in one panel."""
    fig, axes = plt.subplots(3, 3, figsize=(TEXT_WIDTH * 0.69, 2.75), sharex="col")
    for col, (task, rows) in enumerate(data.items()):
        x = [r["lr_max"] for r in rows]
        _errorbar(axes[0, col], x, [r["runtime"] for r in rows])
        _errorbar(axes[1, col], x, [r["ms_ssim"] for r in rows])
        axes[2, col].plot(x, [r["fid"] for r in rows], "-o", color=COLORS["hynea"], lw=1.3, ms=3.2)
        axes[0, col].set(title=task, yscale="log", ylim=(5, 6000), yticks=[10, 100, 1000])
        axes[1, col].set(ylim=(0, 1.03), yticks=[0, 0.5, 1])
        axes[2, col].set(ylim=(150, 530), yticks=[200, 350, 500], xscale="log")
        axes[2, col].set_xticks([1e-6, 1e-4, 1e-2] if task != "Driving" else [1e-4, 1e-2, 1], minor=False)
        for row, ax in enumerate(axes[:, col]):
            ax.minorticks_off()
            ax.grid(axis="x", visible=False)
            ax.axvspan(SELECTED[task] / 1.7, SELECTED[task] * 1.7, color=COLORS["hynea"], alpha=0.16, lw=0)
            if col:
                ax.tick_params(labelleft=False)
    axes[0, 0].text(SELECTED["ImageNet"], 5200, "used", ha="center", va="top", fontsize=6.5, color=INK)
    for ax, label in zip(axes[:, 0], ("Runtime (s) ↓", "MS-SSIM ↑", "FID ↓")):
        ax.set_ylabel(label)
    fig.align_ylabels(axes[:, 0])
    axes[2, 1].set_xlabel("Maximum learning rate")
    fig.tight_layout(pad=0.2, h_pad=0.6, w_pad=0.6)
    fig.savefig(OUT / "sweep_tradeoff.pdf")


def plot_fid_realism(rows):
    fid, realism = [r["fid"] for r in rows], [np.mean(r["realism"]) for r in rows]
    r, rho = pearsonr(fid, realism), spearmanr(fid, realism)
    print(f"FID vs. realism: Pearson {r.statistic:.3f} (p={r.pvalue:.2g}), Spearman {rho.statistic:.3f} (p={rho.pvalue:.2g})")
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH * 0.29, 2.75))
    ax.scatter(fid, realism, s=20, color=COLORS["hynea"], edgecolor="white", linewidth=0.6, zorder=3)
    for x, y, row in zip(fid, realism, rows):
        if row["lr_max"] == SELECTED["ImageNet"]:
            ax.annotate("used", (x, y), (-5, -2), textcoords="offset points", ha="right", fontsize=6.5)
        elif row["lr_max"] >= 9e-4:
            ax.annotate(f"$10^{{{round(np.log10(row['lr_max']))}}}$" if row["lr_max"] != 3e-3 else r"$3{\cdot}10^{-3}$",
                        (x, y), (-5, -3), textcoords="offset points", ha="right", fontsize=6.5)
    ax.set(xlabel="FID ↓", ylabel="Human realism ↑", ylim=(0, 0.8), xlim=(232, 410), xticks=[250, 325, 400], title="ImageNet")
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / "fid_realism.pdf")


def plot_examples():
    """Seed/result pairs of all methods, grouped by task."""
    boxes = json.loads((HERE / "examples/driving_boxes.json").read_text())
    groups = [("CelebA", ["hynea", "mimicry", "mrm"], [("smiling", "Smiling"), ("bangs", "Bangs")]),
              ("Driving", ["hynea", "mrm"], [("car", "Car"), ("trafficlight", "Traffic light")])]
    s, gap, group_gap, label = 0.472, 0.025, 0.06, 0.13
    height = 2 * (s + gap) + 0.42
    fig = plt.figure(figsize=(TEXT_WIDTH, height))
    text = lambda x, y, t, **k: fig.text(x / TEXT_WIDTH, y / height, t, **{"ha": "center", "va": "center", "fontsize": 7, **k})
    x = 0.0
    for task, methods, rows in groups:
        x += label
        start = x
        for r, (_, name) in enumerate(rows):
            text(x - label / 2 - 0.01, height - 0.42 - r * (s + gap) - s / 2, name, rotation=90, fontsize=6.5)
        for m in methods:
            width = 2 * s + gap
            fig.add_artist(Rectangle((x / TEXT_WIDTH, (height - 0.285) / height), width / TEXT_WIDTH, 0.025 / height,
                                     color=COLORS[m], transform=fig.transFigure))
            text(x + width / 2, height - 0.195, NAMES[m], fontweight="bold")
            for c, kind in enumerate(("seed", "result")):
                left = x + c * (s + gap)
                text(left + s / 2, height - 0.35, kind.capitalize(), fontsize=6.5, color=MUTED)
                for r, (key, _) in enumerate(rows):
                    ax = fig.add_axes([left / TEXT_WIDTH, (height - 0.42 - r * (s + gap) - s) / height, s / TEXT_WIDTH, s / height])
                    image = f"{task.lower()}_{key}_{m}_{kind}"
                    ax.imshow(Image.open(HERE / f"examples/{image}.jpg"), aspect="auto")
                    ax.axis("off")
                    for bx, by, bw, bh, _ in boxes.get(image, {}).get("boxes", []):
                        ax.add_patch(Rectangle((bx - bw / 2, by - bh / 2), bw, bh, fill=False, ec=BOX, lw=0.9))
            x += width + group_gap
        text((start + x - group_gap) / 2, height - 0.06, task, fontsize=7.5)
        x += 0.02
    print("example figure uses", round(x, 2), "of", TEXT_WIDTH, "inches")
    fig.savefig(OUT / "examples.pdf", dpi=600)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    sweep = json.loads((HERE / "RQ4_sweep.json").read_text())
    plot_sweep(sweep)
    plot_fid_realism(sweep["ImageNet"])
    plot_examples()
