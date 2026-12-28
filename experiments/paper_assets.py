"""Generate every result figure and table of the paper in one uniform style.

One blue scale plus greys. Only the two heatmaps use a diverging scale: red is failure, blue is
robust. Regimes are always called joint, image, and text. Figures are drawn at print size.

Usage: python -m experiments.paper_assets --paper <paper dir> [--interim | --legacy]
       --interim keeps superseded runs, marked in red, for (model, scene) blocks whose rerun is unfinished.
       --legacy uses the first NSGA-II runs and is for layout previews only.
"""

from __future__ import annotations

import argparse
import importlib
import sys
import types
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Polygon  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.analysis.loader import (  # noqa: E402
    RUNS_PER_MODEL,
    STUDY_MODELS,
    load_all_results,
    load_nsga2,
    load_nsga2_interim,
    success_only,
)
from experiments.analysis.metrics import compute_image_metrics, compute_swtd, compute_text_metrics  # noqa: E402
from experiments.rq_random_search import KEY, RANDOM_SEARCH_ROOT, finished_blocks, paired_frame  # noqa: E402
from experiments.analysis.termination import (  # noqa: E402
    IMG_LIMIT,
    TXT_LIMIT,
    add_cumulative_asr_outcomes,
    classify_termination_series,
)

MODELS = {"qwen": "Qwen3-VL", "kimi": "Kimi-VL", "intern": "InternVL3.5", "nemotron": "Nemotron3"}
EXCLUDED = {"gemma": "Gemma3", "deepseek": "DeepSeek-VL2"}
SCENES = {"udacity": "Driving", "multi": "MC", "single/multi": "SC-MI", "single/solo": "SC-SI"}
REGIMES = {"multi": "Joint", "image": "Image", "text": "Text"}

DARK, MID, LIGHT, GREY = "#08306b", "#4a90c4", "#b5d3ea", "#7f7f7f"
LINES = [  # told apart by colour and marker; dashed lines are reserved for random search
    dict(color=DARK, ls="-", marker="o"),
    dict(color=MID, ls="-", marker="s"),
    dict(color=GREY, ls="-", marker="^"),
    dict(color="black", ls="-", marker="D"),
]
# Heatmaps: robust (blue) to failure (red), distinguishable with colour vision deficiency.
CMAP = LinearSegmentedColormap.from_list("paper", [DARK, MID, "#f7f7f7", "#e08060", "#8c1a1a"])
PENDING: set[tuple[str, str]] = set()  # (model, scene) blocks shown with superseded runs, in red (--interim)
WIDTH = 5.5  # text width of acmsmall in inches

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42,
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6, "hatch.linewidth": 0.5,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False,
})


def mark(model: str | None = None, scene: str | None = None) -> str:
    """Colour of a label: red if it covers a pending block (of the model, of the scene, or any)."""
    return "red" if any(model in (None, m) and scene in (None, s) for m, s in PENDING) else "black"


def all_pending(model: str) -> bool:
    return all((model, s) in PENDING for s in SCENES)


def save(fig: plt.Figure, out: Path, name: str) -> None:
    fig.savefig(out / "figures" / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ---------------------------------------------------------------- figures

def fig_curves(df: pd.DataFrame, out: Path) -> None:
    ts = np.linspace(0, 1, 41)

    def reached(runs: pd.DataFrame) -> pd.Series:
        """Smallest IoU threshold at which a run counts for the main ASR (never: infinity)."""
        kind = classify_termination_series(runs)["termination_type"]
        counts = (kind.isin(["Terminated with BBOX", "No objects found"])
                  & runs["img_dist"].le(IMG_LIMIT) & runs["txt_dist"].le(TXT_LIMIT))
        return runs["final_iou"].where(counts, np.inf)

    def curve(ax, iou, **style):
        ax.plot(ts, [100 * (iou <= t).mean() for t in ts], lw=1.2, ms=3, markevery=(4, 8), **style)

    df = df.assign(reached=reached(df))
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.1), sharey=True, layout="constrained")
    for ax, title in zip(axes, ["(a) by model", "(b) by scene", "(c) by regime"]):
        ax.axvline(0.25, color="0.75", lw=0.8, zorder=0)
        ax.set(title=title, xlim=(0, 1), ylim=(0, 102), xticks=[0, 0.25, 0.5, 0.75, 1],
               xticklabels=["0", ".25", ".5", ".75", "1"], xlabel=r"IoU threshold $\tau$")
    # Below the panels, because the curves can reach every part of them.
    legend_style = dict(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncols=2, handlelength=1.6,
                        borderaxespad=0, labelspacing=0.25, columnspacing=0.8, handletextpad=0.4)
    for ax, col, names in [(axes[0], "model", MODELS), (axes[1], "obj_category", SCENES)]:
        for style, (key, label) in zip(LINES, names.items()):
            curve(ax, df.loc[df[col] == key, "reached"], label=label, **style)
        for text, key in zip(ax.legend(**legend_style).get_texts(), names):
            text.set_color(mark(model=key) if col == "model" else mark(scene=key))

    # Panel (c): both searches on the same inputs, so only blocks in which both are complete.
    blocks = finished_blocks()
    print(f"MoST and random search by regime: {len(blocks)} of {len(MODELS) * len(SCENES)} blocks")
    rs = success_only(load_all_results(models=list(MODELS), results_root=RANDOM_SEARCH_ROOT))
    rs = rs.assign(reached=reached(rs))
    pairs = df[KEY + ["reached"]].merge(rs[KEY + ["reached"]], on=KEY, suffixes=("", "_rs"))
    pairs = pairs[[b in blocks for b in zip(pairs["model"], pairs["obj_category"])]]
    print(pairs.groupby("genome_mode").size().to_dict())
    ax, handles = axes[2], []
    for style, (key, label) in zip(LINES, REGIMES.items()):
        sub = pairs[pairs["genome_mode"] == key]
        curve(ax, sub["reached"], **style)
        curve(ax, sub["reached_rs"], color=style["color"], ls=(0, (2.5, 1.5)))
        handles.append(Line2D([], [], lw=1.2, ms=3, label=label, **style))
    handles += [Line2D([], [], color="black", lw=1.2, ls=ls, label=label)
                for ls, label in [("-", "MoST"), ((0, (2.5, 1.5)), "RS")]]
    ax.legend(handles=handles, **legend_style)
    if len(blocks) < len(MODELS) * len(SCENES):
        ax.title.set_color("red")
    axes[0].set_ylabel("ASR (%)")
    save(fig, out, "curves_rq1")


def fig_termination(df_all: pd.DataFrame, out: Path) -> None:
    term = classify_termination_series(df_all)
    kinds = [
        ("Terminated with BBOX", "Boxes returned", dict(color=DARK), "white"),
        ("No objects found", "No objects", dict(color=MID), "black"),
        ("JSON malformed", "Malformed", dict(color=LIGHT), "black"),
        ("Baseline Failure", "Baseline failure",
         dict(facecolor="white", edgecolor="0.7", hatch="////", lw=0.5), "black"),
    ]
    names = {**MODELS, **EXCLUDED}
    fig, ax = plt.subplots(figsize=(0.72 * WIDTH, 1.65), layout="constrained")
    left = np.zeros(len(names))
    for kind, label, style, text in kinds:
        share = np.array([100 * (term.loc[term["model"] == m, "termination_type"] == kind).mean() for m in names])
        share = np.nan_to_num(share)
        ax.barh(range(len(names)), share, left=left, height=0.68, label=label, **style)
        for y, (v, x) in enumerate(zip(share, left)):
            if v >= 5:
                ax.text(x + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=7, color=text,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.8) if "hatch" in style else None)
        left += share
    ax.axhline(len(MODELS) - 0.5, color="black", lw=0.6, ls=":")
    ax.set(yticks=range(len(names)), yticklabels=names.values(), xlim=(0, 100), xlabel="Share of runs (%)")
    for tick, model in zip(ax.get_yticklabels(), names):
        tick.set_color(mark(model))
    ax.invert_yaxis()
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncols=4,
               handlelength=1.2, columnspacing=1.0)
    save(fig, out, "termination_bars")


def import_rq3():
    """Import rq3_validity even if the packages for its agreement coefficients are missing."""
    # Not used by any caller of this function.
    for name, attr in [("irrCAC.raw", "CAC"), ("statsmodels.stats.inter_rater", "fleiss_kappa")]:
        try:
            importlib.import_module(name)
        except ImportError:
            parts = name.split(".")
            for k in range(1, len(parts) + 1):
                sys.modules.setdefault(".".join(parts[:k]), types.ModuleType(".".join(parts[:k])))
            setattr(sys.modules[name], attr, None)
    from experiments.analysis import rq3_validity as rq3

    return rq3


def fig_human(out: Path) -> None:
    rq3 = import_rq3()
    root = Path(__file__).resolve().parents[1]
    survey, meta = rq3.load_survey(root / "experiments/survey_responses.csv"), rq3.load_case_metadata(root / "survey")
    meta = rq3.rescore_with_all_boxes(meta, root / "survey", root / "dataset")
    human = rq3.case_human_iou(rq3.compute_human_task_iou(survey, rq3.load_case_lookup(root / "survey"), meta))
    vlm = rq3.case_model_iou(meta)
    series = [
        ("Human, accepted cases", human.groupby("model")["iou_given_accept"], dict(color=DARK)),
        ("Human*, rejections count as 0", human.groupby("model")["iou_robust"], dict(color=MID)),
        ("VLM", vlm.groupby("model")["iou"], dict(color=LIGHT)),
    ]
    fig, ax = plt.subplots(figsize=(0.72 * WIDTH, 1.6), layout="constrained")
    x = np.arange(len(MODELS))
    for i, (label, g, style) in enumerate(series):
        mean, sd = g.mean().reindex(MODELS), g.std().reindex(MODELS)
        pos = x + (i - 1) * 0.27
        ax.bar(pos, mean, 0.25, label=label, **style)
        ax.errorbar(pos, mean, yerr=[np.minimum(sd, mean), sd], fmt="none", ecolor="0.45", elinewidth=0.6)
        for p, v in zip(pos, mean):
            ax.text(p + 0.02, v + 0.015, f"{v:.2f}".lstrip("0"), ha="left", va="bottom", fontsize=6.5)
    ax.set(xticks=x, xticklabels=MODELS.values(), ylim=(0, 0.85), yticks=[0, 0.25, 0.5, 0.75], ylabel="Mean IoU")
    ax.tick_params(axis="x", length=0)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncols=3, handlelength=1.2,
               columnspacing=1.0)
    save(fig, out, "rq3_human_vs_model_iou")


def fig_scene_heatmap(df: pd.DataFrame, out: Path) -> None:
    norm = TwoSlopeNorm(vmin=0, vcenter=0.25, vmax=0.7)  # neutral at the failure threshold
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 1.45), sharey=True, layout="constrained")
    for ax, (model, label) in zip(axes, MODELS.items()):
        m = (df[df["model"] == model].pivot_table(index="obj_category", columns="genome_mode",
             values="final_iou", aggfunc="mean").reindex(index=SCENES, columns=REGIMES))
        im = ax.imshow(m, cmap=CMAP.reversed(), norm=norm, aspect="auto")
        for (i, j), v in np.ndenumerate(m.to_numpy()):
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}".lstrip("0"), ha="center", va="center", fontsize=7.5,
                        color="white" if abs(norm(v) - 0.5) > 0.3 else "black")
        ax.set(title=label, xticks=range(3), xticklabels=REGIMES.values(), yticks=range(4),
               yticklabels=SCENES.values())
        ax.title.set_color("red" if all_pending(model) else "black")
        if not all_pending(model):  # partly final: frame the rows that are still pending
            for i, scene in enumerate(SCENES):
                if (model, scene) in PENDING:
                    ax.add_patch(plt.Rectangle((-0.46, i - 0.44), 2.92, 0.88, fill=False, ec="red", lw=1.0))
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    bar = fig.colorbar(im, ax=axes, pad=0.01, aspect=14)
    bar.set_ticks([0, 0.25, 0.5, 0.7])
    bar.ax.invert_yaxis()  # failure on top, as in the budget figure
    bar.set_label("Mean final IoU")
    bar.outline.set_linewidth(0.4)
    save(fig, out, "rq4_scene_modality_heatmap")


def fig_budget(df: pd.DataFrame, out: Path) -> None:
    grid = np.linspace(0, 1, 250)
    gx, gy = np.meshgrid(grid, grid)
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 1.6), sharey=True, layout="constrained")
    for ax, (model, label) in zip(axes, MODELS.items()):
        sub = df[(df["model"] == model) & (df["genome_mode"] == "multi")].dropna(
            subset=["img_budget_used", "txt_budget_used", "iou_reduction"])
        total, weighted = np.zeros_like(gx), np.zeros_like(gx)
        for x, y, v in sub[["img_budget_used", "txt_budget_used", "iou_reduction"]].to_numpy(float):
            w = np.exp(-((gx - x) ** 2 + (gy - y) ** 2) / (2 * 0.03**2))
            total += w
            weighted += w * v
        value = np.divide(weighted, total, out=np.zeros_like(total), where=total > 1e-12)
        rgba = CMAP(np.clip(value, 0, 1))
        rgba[..., 3] = total > 0.2  # grey background where there are no test cases
        ax.set_facecolor("0.87")
        ax.imshow(rgba, origin="lower", extent=[0, 1, 0, 1], aspect="equal")
        ax.add_patch(Polygon([(0, 1), (1, 1), (1, 0)], facecolor="white", edgecolor="0.8", hatch="////", lw=0))
        ax.plot([0, 1], [1, 0], color="black", lw=0.6)
        ax.plot([0, 0.5], [0, 0.5], color="0.4", lw=0.6, ls=":")
        ax.set(title=label, xticks=[0, 0.5, 1], yticks=[0, 0.5, 1], xticklabels=["0", ".5", "1"],
               yticklabels=["0", ".5", "1"], xlim=(0, 1), ylim=(0, 1))
        ax.title.set_color(mark(model))
    axes[0].set_ylabel("Text budget")
    fig.supxlabel("Image budget", fontsize=8)
    bar = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(0, 100), CMAP), ax=axes, pad=0.01, aspect=14)
    bar.set_label("IoU reduction (%)")
    bar.outline.set_linewidth(0.4)
    save(fig, out, "rq4_budget_heatmap")


# ---------------------------------------------------------------- tables

def block_table(df, columns, caption, label, rs=None, n_of=None, colsep="3pt") -> str:
    """Rows: scene and regime. Columns: the metrics of ``columns`` for each model, best regime bold.

    ``columns`` maps a metric to (header, higher is better, regimes, formatter of a value series).
    ``rs`` holds the paired random search runs of the finished blocks, shown below each value.
    The table keeps its natural width and only shrinks if it is wider than the text.
    """
    k = len(columns)
    red = {m: r"\color{red}" if all_pending(m) else "" for m in MODELS}
    spec = (r"@{\hskip 8pt}" + "r" * k) * len(MODELS)
    lines = [
        r"\begin{table*}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\footnotesize",
        rf"\setlength{{\tabcolsep}}{{{colsep}}}", r"\begin{adjustbox}{max width=\linewidth}",
        r"\begin{tabular}{@{}cl" + spec + "@{}}", r"\toprule",
        " & " + "".join(rf" & \multicolumn{{{k}}}{{c}}{{{red[m]}{name}}}" for m, name in MODELS.items()) + r" \\",
        "".join(rf"\cmidrule(lr){{{3 + i * k}-{2 + (i + 1) * k}}}" for i in range(len(MODELS))),
        " & Regime" + "".join(f" & {red[m]}{c[0]}" for m in MODELS for c in columns.values()) + r" \\",
    ]
    for scene, s_label in SCENES.items():
        with_rs = rs is not None and (rs["obj_category"] == scene).any()
        n_rows = len(REGIMES) * (2 if with_rs else 1) + (n_of is not None)
        lines.append(r"\midrule")
        # The scene name is rotated and spans all rows of its block.
        first = rf"\multirow{{{n_rows}}}{{*}}{{\rotatebox[origin=c]{{90}}{{\textbf{{{s_label}}}}}}}"
        if n_of is not None:
            colour = {m: r"\color{red}" if (m, scene) in PENDING else "" for m in MODELS}
            lines.append(f"{first} & " + "".join(
                rf" & \multicolumn{{{k}}}{{c}}{{{colour[m]}\textit{{{n_of(m, scene)}}}}}" for m in MODELS) + r" \\")
            first = ""
        cells: dict[str, list[str]] = {r: [] for r in REGIMES}
        rs_cells: dict[str, list[str]] = {r: [] for r in REGIMES}  # a thin grey row below each regime
        for model in MODELS:
            sub = df[(df["model"] == model) & (df["obj_category"] == scene)]
            cell_red = r"\color{red}" if (model, scene) in PENDING else ""
            for metric, (_, higher, regimes, fmt) in columns.items():
                values = {r: pd.to_numeric(sub.loc[sub["genome_mode"] == r, metric], errors="coerce")
                          .astype(float).dropna() for r in regimes}
                shown = {r: fmt(v) for r, v in values.items() if len(v)}
                key = {r: float(t) for r, t in shown.items()}
                best = (max if higher else min)(key.values()) if key else None
                for r in REGIMES:
                    text = shown.get(r, "--")
                    cells[r].append(cell_red + (rf"\textbf{{{text}}}" if r in shown and key[r] == best else text))
                    if rs is not None:
                        other = rs.loc[(rs["model"] == model) & (rs["obj_category"] == scene)
                                       & (rs["genome_mode"] == r), f"{metric}_rs"].astype(float).dropna()
                        value = fmt(other) if len(other) and r in shown else ""
                        if value and (float(value) - key[r]) * (1 if higher else -1) > 0:
                            value = rf"\underline{{{value}}}"
                        rs_cells[r].append(rf"\rsv{{{value}}}" if value else "")
        for r, r_label in REGIMES.items():
            lines.append(f"{first} & {r_label} & " + " & ".join(cells[r]) + (r" \\[-1.5pt]" if with_rs else r" \\"))
            first = ""
            if with_rs:
                lines.append(r" & \rsv{\quad RS} & " + " & ".join(rs_cells[r]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table*}", ""]
    return "\n".join(lines)


def percent(v: pd.Series) -> str:
    return f"{100 * v.mean():.0f}"


def decimal(v: pd.Series) -> str:
    return f"{v.mean():.2f}".removeprefix("0")


def integer(v: pd.Series) -> str:
    return f"{v.mean():.0f}"


# Shared with the layout checks, so that every table uses the same columns.
EVERY = tuple(REGIMES)
RQ1_COLUMNS = {
    "asr": ("ASR", True, EVERY, percent), "asr_bbox": ("ASR$_B$", True, EVERY, percent),
    "swtd": ("SWTD", True, EVERY, decimal), "ms_ssim": ("SSIM", True, ("multi", "image"), decimal),
    "ned": ("NED", False, ("multi", "text"), decimal),
}
RQ2_COLUMNS = {
    "img_budget_used": (r"$B_{\mathrm{img}}$", False, ("multi", "image"), decimal),
    "txt_budget_used": (r"$B_{\mathrm{txt}}$", False, ("multi", "text"), decimal),
    "total_evaluations": (r"\#Eval", False, EVERY, integer), "runtime": ("Time", False, EVERY, integer),
}


def rq1_table(df: pd.DataFrame, n_of, rs: pd.DataFrame) -> str:
    return block_table(
        df, RQ1_COLUMNS,
        r"Attack effectiveness (ASR$\uparrow$ and ASR$_B\uparrow$ in \%, SWTD$\uparrow$) and modification size "
        r"(SSIM$\uparrow$, NED$\downarrow$) by scene and regime. Bold marks the best \tool regime. Grey rows are "
        r"random search (RS) on the same inputs, underlined where it is better than \tool.",
        "tab:rq1new", rs=rs, n_of=n_of, colsep="2.5pt",
    )


def rq2_table(df: pd.DataFrame) -> str:
    return block_table(
        df, RQ2_COLUMNS,
        r"Search cost by scene and regime: mean budgets$\downarrow$, SUT evaluations$\downarrow$, and runtime in "
        r"seconds$\downarrow$. Bold marks the best value per model and scene.",
        "tab:efficiency",
    )


def write_tables(df: pd.DataFrame, df_all: pd.DataFrame, out: Path) -> None:
    def eligible(model: str, scene: str) -> str:
        sub = df_all[(df_all["model"] == model) & (df_all["obj_category"] == scene) & (df_all["genome_mode"] == "multi")]
        fails = sub["status"].eq("baseline_fail")
        return rf"$n={int((~fails).sum())}$, BL fail {100 * fails.mean():.0f}\%" if len(sub) else "--"

    (out / "tables/rq1_new.tex").write_text(rq1_table(df, eligible, paired_frame(finished_blocks())))
    (out / "tables/rq2_new.tex").write_text(rq2_table(df))
    stats = df.groupby(["model", "obj_category", "genome_mode"])[
        ["ms_ssim", "ned", "swtd", "img_budget_used", "txt_budget_used", "total_evaluations", "runtime"]
    ].agg(["count", "mean", "std", "median"])
    stats.columns = ["_".join(c) for c in stats.columns]
    stats.to_csv(Path(__file__).parent / "stats/rq12_descriptives.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--legacy", action="store_true")
    source.add_argument("--interim", action="store_true")
    args = parser.parse_args()

    if args.interim:
        df_all, pending = load_nsga2_interim()
        PENDING.update(pending)
        print(f"pending blocks, marked in red: {pending}")
    else:
        df_all = load_nsga2(legacy=args.legacy)
        counts = df_all.groupby("model").size()
        if not args.legacy and any(counts.get(m, 0) < RUNS_PER_MODEL for m in STUDY_MODELS):
            raise SystemExit(f"NSGA-II rerun incomplete, need {RUNS_PER_MODEL} runs per model:\n{counts}")
    df = success_only(df_all).copy()
    df["iou_reduction"] = pd.to_numeric(df["iou_reduction"], errors="coerce")
    excluded = load_all_results(models=list(EXCLUDED))

    fig_curves(df, args.paper)
    fig_termination(pd.concat([df_all, excluded], ignore_index=True), args.paper)
    fig_human(args.paper)
    fig_scene_heatmap(df, args.paper)
    fig_budget(df, args.paper)

    df = compute_swtd(compute_text_metrics(compute_image_metrics(df)))
    df.loc[df["genome_mode"] == "image", "ned"] = np.nan
    df = add_cumulative_asr_outcomes(df, iou_threshold=0.25)
    df.loc[df["termination_type"] == "JSON malformed", "swtd"] = np.nan
    write_tables(df, df_all, args.paper)
    print("done")


if __name__ == "__main__":
    main()
