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
# Measures of our approach get their own colors and markers, since the colors above stand for methods.
MEASURES = {"Runtime": ("#6a4ce2", "o"), "MS-SSIM": ("#a87900", "s"), "FID": ("#d6457f", "^"), "Human realism": ("#444444", "D")}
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


def plot_sweep(data):
    """
    (a) One panel per task: all measures relative to their maximum, so that they share one y-scale.
    (b) Inverted FID and human realism on ImageNet, both scaled to their range, to show how far they agree.
    """
    height = 1.85
    fig = plt.figure(figsize=(TEXT_WIDTH, height))
    axes = fig.add_gridspec(1, 3, left=0.075, right=0.715, top=0.735, bottom=0.185, wspace=0.12).subplots(sharey=True)
    corr_ax = fig.add_axes([0.8, 0.185, 0.195, 0.55])

    def line(ax, x, y, measure, spread=None):
        color, marker = MEASURES[measure]
        if spread is not None:
            ax.fill_between(x, *spread, color=color, alpha=0.13, lw=0)
        ax.plot(x, y, marker=marker, color=color, lw=1.3, ms=3.4, mec="white", mew=0.4, label=measure)

    def style(ax, task):
        ax.axvspan(SELECTED[task] / 1.7, SELECTED[task] * 1.7, color="#8a8a8a", alpha=0.22, lw=0, zorder=0)
        ax.set(xscale="log", title=task, ylim=(-0.03, 1.06), yticks=[0, 0.5, 1])
        ax.set_xticks([1e-6, 1e-4, 1e-2] if task != "Driving" else [1e-4, 1e-2, 1])
        ax.minorticks_off()
        ax.grid(axis="x", visible=False)

    for ax, (task, rows) in zip(axes, data.items()):
        x = [r["lr_max"] for r in rows]
        for key, measure in (("runtime", "Runtime"), ("ms_ssim", "MS-SSIM")):
            mean = np.array([np.mean(r[key]) for r in rows])
            low, high = (np.array([np.percentile(r[key], p) for r in rows]) for p in (25, 75))
            line(ax, x, mean / mean.max(), measure, (np.minimum(low, mean) / mean.max(), np.maximum(high, mean) / mean.max()))
        fid = np.array([r["fid"] for r in rows])
        line(ax, x, fid / fid.max(), "FID")
        style(ax, task)
    axes[0].set_ylabel("Share of maximum")
    axes[1].set_xlabel("Maximum learning rate")

    rows = data["ImageNet"]
    x = [r["lr_max"] for r in rows]
    fid, realism = np.array([r["fid"] for r in rows]), np.array([np.mean(r["realism"]) for r in rows])
    r, rho = pearsonr(fid, realism), spearmanr(fid, realism)
    print(f"FID vs. realism: Pearson {r.statistic:.3f} (p={r.pvalue:.2g}), Spearman {rho.statistic:.3f} (p={rho.pvalue:.2g})")
    line(corr_ax, x, (fid.max() - fid) / np.ptp(fid), "FID")
    line(corr_ax, x, (realism - realism.min()) / np.ptp(realism), "Human realism")
    style(corr_ax, "ImageNet")
    corr_ax.set(ylabel="Scaled to range", xlabel="Maximum learning rate")
    corr_ax.text(0.04, 0.06, f"Pearson {abs(r.statistic):.2f}\nSpearman {abs(rho.statistic):.2f}", transform=corr_ax.transAxes, fontsize=6.5)

    legend = dict(ncol=3, loc="center", frameon=False, fontsize=6.5, handlelength=1.6, columnspacing=1.2, handletextpad=0.4)
    fig.legend(*axes[0].get_legend_handles_labels(), bbox_to_anchor=(0.395, 0.875), **legend)
    handles, _ = corr_ax.get_legend_handles_labels()
    fig.legend(handles, ["FID (inverted)", "Realism"], bbox_to_anchor=(0.88, 0.875), **{**legend, "columnspacing": 0.7})
    for x, label in ((0.395, "(a) Trade-off per task"), (0.88, "(b) FID vs. humans")):
        fig.text(x, 0.965, label, ha="center", va="center", fontsize=7.5, fontweight="bold")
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
