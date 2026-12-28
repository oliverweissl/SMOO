"""Draw the conceptual search space figure of the discussion (no measured data).

Usage: python -m experiments.fig_search_space OUT.pdf
"""

from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from experiments.paper_assets import CMAP, DARK, GREY, LIGHT, WIDTH



def tint(colour, share):
    """Mix a palette colour with white."""
    return tuple(share * c + 1 - share for c in to_rgb(colour))


# Palette of the paper: blue is robust and red is failure, as in the heatmaps.
FAIL = CMAP(1.0)
AMBIGUOUS = tint(GREY, 0.18)
X, Y = np.meshgrid(np.linspace(-1.25, 1.25, 500), np.linspace(-1.25, 1.25, 500))


def blob(x, y, size, waves):
    """Distance from the centre relative to the edge of an organic shape (below 1 is inside)."""
    a = np.arctan2(y, x)
    return np.hypot(x, y) / (size * (1 + sum(h * np.cos(k * a + s) for k, h, s in waves)))


def regions(ax, x, y, keep, ambiguous, fails):
    """Fill both human regions and draw the model's failure boundary."""
    ax.contourf(x, y, ambiguous, levels=[0, 1], colors=[AMBIGUOUS])
    ax.contour(x, y, ambiguous, levels=[1], colors=GREY, linewidths=0.6)
    ax.contourf(x, y, keep, levels=[0, 1], colors=[LIGHT])
    ax.contour(x, y, keep, levels=[1], colors=DARK, linewidths=0.9)
    ax.contour(x, y, fails, levels=[0], colors=FAIL, linewidths=1.2)


def points(ax, xy, fails):
    for x, y in xy:
        bad = fails(x, y) > 0
        ax.plot(x, y, "X" if bad else "o", ms=4.6 if bad else 3.6, mfc=FAIL if bad else "white",
                mec="white" if bad else DARK, mew=0.4 if bad else 0.8, zorder=5)


def original(ax, x, y):
    ax.plot(x, y, "*", ms=8, color=DARK, mec="white", mew=0.4, zorder=6, clip_on=False)


def main(out: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.25))
    fig.subplots_adjust(left=0.01, right=0.995, top=0.9, bottom=0.25, wspace=0.12)
    waves = [(2, 0.12, 0.6), (3, 0.09, 1.9), (5, 0.03, 0.3)]
    panels = [
        ("(a) Prompt changes", 0.50, 0.68, lambda x, y: x + 0.35 * y + 0.10 * np.sin(4 * y) - 0.20,
         [(-0.22, 0.2), (-0.3, -0.12), (0.02, -0.3), (0.3, 0.12), (0.41, -0.1), (0.16, 0.33),
          (0.52, 0.22), (0.85, 0.42), (0.8, -0.35), (-0.75, 0.55)]),
        ("(b) Image changes", 0.78, 0.97, lambda x, y: x + 0.35 * y + 0.10 * np.sin(4 * y) - 0.72,
         [(-0.55, 0.3), (-0.35, -0.4), (0.15, 0.45), (0.35, -0.3), (-0.05, -0.5), (0.4, 0.08),
          (-0.25, 0.55), (0.71, 0.13), (0.93, 0.02), (0.75, 0.72)]),
    ]
    for ax, (title, keep, ambiguous, fails, xy) in zip(axes, panels):
        regions(ax, X, Y, blob(X, Y, keep, waves), blob(X, Y, ambiguous, waves), fails(X, Y))
        points(ax, xy, fails)
        original(ax, 0, 0)
        ax.set(title=title, xlim=(-1.2, 1.2), ylim=(-1.12, 1.12), xticks=[], yticks=[], aspect="equal")
        ax.spines[:].set(visible=True, color=GREY, linewidth=0.5)

    # Joint space, both axes on the same scale: the prompt leaves the preserved region much earlier.
    ax = axes[2]
    x, y = np.meshgrid(np.linspace(0, 1.38, 500), np.linspace(0, 1.2, 500))
    edge = lambda sx, sy: ((x / sx) ** 3 + (y / sy) ** 3) ** (1 / 3)
    fails = lambda x, y: y - 0.38 * (1 - (x / 0.86) ** 0.8)
    regions(ax, x, y, edge(1.0, 0.50), edge(1.24, 0.68), fails(x, y))
    for end, label, at in (((0, 0.43), "prompt only", (0.06, 0.435)), ((0.42, 0.24), "joint", (0.47, 0.29)),
                           ((0.92, 0), "image only", (0.585, 0.175))):
        ax.annotate("", end, (0, 0), arrowprops={"arrowstyle": "-|>", "color": DARK, "lw": 0.9,
                                               "shrinkA": 3, "shrinkB": 2, "mutation_scale": 7}, zorder=4)
        ax.plot(*end, "X", ms=5.5, mfc=FAIL, mec="white", mew=0.4, zorder=6, clip_on=False)
        ax.text(*at, label, fontsize=7, color=DARK, va="center")
    points(ax, [(0.13, 0.17), (0.38, 0.08)], fails)
    original(ax, 0, 0)
    ax.set(title="(c) Joint changes", xlim=(0, 1.38), ylim=(0, 1.2), xticks=[], yticks=[], aspect="equal")
    ax.set_xlabel("Image distance $\\rightarrow$", labelpad=2)
    ax.set_ylabel("Prompt distance $\\rightarrow$", labelpad=2)

    marker = {"ls": "none", "mew": 0.6}
    fig.legend(
        handles=[
            Line2D([], [], marker="*", ms=8, color=DARK, mec="white", ls="none", label="Original input"),
            Line2D([], [], marker="o", ms=4, mfc="white", mec=DARK, **marker, label="Model passes"),
            Line2D([], [], marker="X", ms=5, mfc=FAIL, mec="white", **marker, label="Model fails"),
            Patch(fc=LIGHT, ec=DARK, lw=0.8, label="Meaning preserved"),
            Patch(fc=AMBIGUOUS, ec=GREY, lw=0.6, label="Ambiguous to humans"),
            Patch(fc="white", ec=GREY, lw=0.5, label="Different or garbled"),
            Line2D([], [], color=FAIL, lw=1.2, label="Model failure boundary"),
        ],
        loc="lower center", ncol=4, frameon=False, handletextpad=0.4, columnspacing=1.2,
    )
    fig.savefig(out)


if __name__ == "__main__":
    main(sys.argv[1])
