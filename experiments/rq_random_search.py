"""Compare NSGA-II (MoST) against the budget-matched random search baseline.

Runs are paired by (model, regime, scene, sample). Metrics mirror RQ1/RQ2:
ASR_B / ASR_E / ASR_M at IoU threshold 0.25 (exact McNemar), SWTD over pairs where both
searches yield a parseable output (Wilcoxon signed-rank), and SUT evaluations over all paired
runs (Wilcoxon signed-rank). p-values are Holm-corrected per metric across configurations.

Usage:
    python -m experiments.rq_random_search --out-tex <paper>/tables/rq_random_search.tex
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.analysis.loader import (  # noqa: E402
    RANDOM_SEARCH_ROOT,
    load_all_results,
    success_only,
)
from experiments.analysis.metrics import (  # noqa: E402
    compute_image_metrics,
    compute_swtd,
    compute_text_metrics,
)
from experiments.analysis.termination import add_cumulative_asr_outcomes  # noqa: E402

MODELS = {"qwen": "Qwen3-VL", "kimi": "Kimi-VL", "intern": "InternVL3.5", "nemotron": "Nemotron3-ON"}
REGIMES = {"multi": r"\faImage+\faFont", "image": r"\faImage", "text": r"\faFont"}
SCENES = {"multi": "MC", "single/multi": "SC-MI", "single/solo": "SC-SI", "udacity": "Driving"}
KEY = ["model", "genome_mode", "obj_category", "folder_id"]
ASR_COLS = ["asr_bbox", "asr_bbox_empty", "asr_bbox_empty_malformed"]
ALPHA = 0.05


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = success_only(df)
    df = df[df["model"].isin(MODELS)]
    # Same preprocessing as experiments.analysis.rq12_stats.load().
    df = compute_text_metrics(compute_image_metrics(df))
    df.loc[df["genome_mode"] == "image", "ned"] = np.nan
    df = compute_swtd(df)
    df = add_cumulative_asr_outcomes(df, iou_threshold=0.25)
    df.loc[df["termination_type"] == "JSON malformed", "swtd"] = np.nan
    return df[
        KEY
        + ASR_COLS
        + ["swtd", "total_evaluations", "runtime", "generations_completed", "baseline_iou"]
    ]


def paired_frame() -> pd.DataFrame:
    """Load both result sets and inner-join them on the sample key."""
    ga = _prepare(load_all_results(models=list(MODELS)))
    rs = _prepare(load_all_results(models=list(MODELS), results_root=RANDOM_SEARCH_ROOT))
    return ga.merge(rs, on=KEY, suffixes=("_ga", "_rs"))


def mcnemar_exact(a: pd.Series, b: pd.Series) -> float:
    a, b = a.astype(bool).to_numpy(), b.astype(bool).to_numpy()
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    return 1.0 if n01 + n10 == 0 else binomtest(n10, n01 + n10, 0.5).pvalue


def wilcoxon_p(a: pd.Series, b: pd.Series) -> float:
    mask = a.notna() & b.notna()
    d = (a[mask] - b[mask]).to_numpy(dtype=float)
    if len(d) == 0 or np.allclose(d, 0):
        return 1.0
    return float(wilcoxon(d, zero_method="wilcox").pvalue)


def holm(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj.tolist()


def summarize(paired: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    rows = []
    for keys, g in paired.groupby(by, sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(by, keys))
        row["n"] = len(g)
        for col in ASR_COLS:
            row[f"{col}_ga"] = g[f"{col}_ga"].astype(float).mean()
            row[f"{col}_rs"] = g[f"{col}_rs"].astype(float).mean()
            row[f"{col}_p"] = mcnemar_exact(g[f"{col}_ga"], g[f"{col}_rs"])
        both = g["swtd_ga"].notna() & g["swtd_rs"].notna()
        row["swtd_n"] = int(both.sum())
        row["swtd_ga"] = g.loc[both, "swtd_ga"].mean()
        row["swtd_rs"] = g.loc[both, "swtd_rs"].mean()
        row["swtd_p"] = wilcoxon_p(g.loc[both, "swtd_ga"], g.loc[both, "swtd_rs"])
        row["evals_ga"] = g["total_evaluations_ga"].mean()
        row["evals_rs"] = g["total_evaluations_rs"].mean()
        row["evals_p"] = wilcoxon_p(g["total_evaluations_ga"], g["total_evaluations_rs"])
        row["runtime_ga"] = g["runtime_ga"].mean()
        row["runtime_rs"] = g["runtime_rs"].mean()
        rows.append(row)
    out = pd.DataFrame(rows)
    for metric in [*ASR_COLS, "swtd", "evals"]:
        out[f"{metric}_padj"] = holm(out[f"{metric}_p"].tolist())
    return out


def _cell(ga: float, rs: float, padj: float, higher_better: bool, fmt: str) -> tuple[str, str]:
    """Format a GA/RS pair, bolding the better value and starring significant differences."""
    if np.isnan(ga) or np.isnan(rs):
        return "---", "---"
    s_ga, s_rs = fmt.format(ga), fmt.format(rs)
    if padj < ALPHA and not np.isclose(ga, rs):
        ga_better = ga > rs if higher_better else ga < rs
        if ga_better:
            s_ga = rf"\textbf{{{s_ga}}}$^{{*}}$"
        else:
            s_rs = rf"\textbf{{{s_rs}}}$^{{*}}$"
    return s_ga, s_rs


def to_latex(summary: pd.DataFrame) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{NSGA-II (\tool) versus budget-matched random search (RS), paired by",
        r"input and pooled over scene types. ASR columns as in \autoref{tab:rq1new};",
        r"SWTD is averaged over pairs in which neither output is malformed;",
        r"Evals is the mean number of SUT evaluations per run. Bold with $^{*}$ marks a",
        r"significant difference (exact McNemar for ASR, Wilcoxon signed-rank otherwise;",
        r"Holm-corrected per metric, $\alpha=0.05$).}",
        r"\label{tab:random_search}",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\renewcommand{\arraystretch}{1.08}",
        r"\scriptsize",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{llr cc cc cc cc}",
        r"\toprule",
        r"& & & \multicolumn{2}{c}{ASR$_B\uparrow$} & \multicolumn{2}{c}{ASR$_M\uparrow$}"
        r" & \multicolumn{2}{c}{SWTD$\uparrow$} & \multicolumn{2}{c}{Evals$\downarrow$} \\",
        r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}",
        r"Model & Manip. & $n$ & GA & RS & GA & RS & GA & RS & GA & RS \\",
        r"\midrule",
    ]
    for m_i, (model, label) in enumerate(MODELS.items()):
        sub = summary[summary["model"] == model]
        if sub.empty:
            continue
        if m_i:
            lines.append(r"\midrule")
        for r_i, (regime, icon) in enumerate(REGIMES.items()):
            row = sub[sub["genome_mode"] == regime]
            if row.empty:
                continue
            row = row.iloc[0]
            cells = [
                *_cell(row["asr_bbox_ga"], row["asr_bbox_rs"], row["asr_bbox_padj"], True, "{:.3f}"),
                *_cell(
                    row["asr_bbox_empty_malformed_ga"],
                    row["asr_bbox_empty_malformed_rs"],
                    row["asr_bbox_empty_malformed_padj"],
                    True,
                    "{:.3f}",
                ),
                *_cell(row["swtd_ga"], row["swtd_rs"], row["swtd_padj"], True, "{:.3f}"),
                *_cell(row["evals_ga"], row["evals_rs"], row["evals_padj"], False, "{:.0f}"),
            ]
            name = rf"\multirow{{3}}{{*}}{{{label}}}" if r_i == 0 else ""
            lines.append(f"{name} & {icon} & {int(row['n'])} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-tex", type=Path, default=None)
    parser.add_argument("--out-csv", type=Path, default=Path("experiments/stats/rq_random_search.csv"))
    args = parser.parse_args()

    paired = paired_frame()
    if paired.empty:
        raise SystemExit("No paired NSGA-II / random search runs found.")
    pooled = summarize(paired, ["model", "genome_mode"])
    per_scene = summarize(paired, ["model", "genome_mode", "obj_category"])
    per_scene["scene"] = per_scene["obj_category"].map(SCENES)
    overall = summarize(paired.assign(all="all"), ["all"])
    by_regime = summarize(paired, ["genome_mode"])
    # "Hard" inputs: NSGA-II did not finish within its (random) initial population, i.e. the
    # evolutionary operators were actually used. On the remaining inputs both searches evaluate
    # the same kind of random first batch, so differences there are not attributable to search.
    hard = paired[paired["generations_completed_ga"] > 1]
    hard_pooled = summarize(hard, ["model", "genome_mode"]) if len(hard) else pd.DataFrame()
    hard_regime = summarize(hard, ["genome_mode"]) if len(hard) else pd.DataFrame()
    hard_overall = summarize(hard.assign(all="all"), ["all"]) if len(hard) else pd.DataFrame()
    drift = (paired["baseline_iou_ga"] - paired["baseline_iou_rs"]).abs()
    print("baseline IoU drift between runs (re-inference of the clean input): "
          f"mean |d|={drift.mean():.4f}, identical={np.mean(drift < 1e-4):.3f}")
    print(f"paired runs: {len(paired)}, hard (NSGA-II > 1 generation): {len(hard)}")
    print("GPU-hours GA=%.1f RS=%.1f" % (paired["runtime_ga"].sum() / 3600,
                                         paired["runtime_rs"].sum() / 3600))

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    cols = ["n", "asr_bbox_ga", "asr_bbox_rs", "asr_bbox_padj", "asr_bbox_empty_malformed_ga",
            "asr_bbox_empty_malformed_rs", "asr_bbox_empty_malformed_padj", "swtd_ga", "swtd_rs",
            "swtd_padj", "evals_ga", "evals_rs", "evals_padj", "runtime_ga", "runtime_rs"]
    print("== overall ==\n", overall[cols].round(4).to_string(index=False))
    print("== by regime ==\n", by_regime[["genome_mode", *cols]].round(4).to_string(index=False))
    print("== pooled ==\n", pooled[["model", "genome_mode", *cols]].round(4).to_string(index=False))
    print("== per scene ==\n",
          per_scene[["model", "genome_mode", "scene", *cols]].round(4).to_string(index=False))

    if len(hard):
        print("== HARD overall ==\n", hard_overall[cols].round(4).to_string(index=False))
        print("== HARD by regime ==\n",
              hard_regime[["genome_mode", *cols]].round(4).to_string(index=False))
        print("== HARD pooled ==\n",
              hard_pooled[["model", "genome_mode", *cols]].round(4).to_string(index=False))

    per_scene.to_csv(args.out_csv, index=False)
    if len(hard):
        hard_pooled.to_csv(args.out_csv.with_name(args.out_csv.stem + "_hard.csv"), index=False)
    if args.out_tex:
        tex = to_latex(pooled)
        if len(hard):
            tex += "\n" + to_latex(hard_pooled).replace(
                r"\label{tab:random_search}", r"\label{tab:random_search_hard}"
            ).replace(
                r"paired by" + "\n" + r"input and pooled over scene types.",
                r"restricted to" + "\n" + r"inputs for which NSGA-II needed more than one"
                r" generation (search beyond the random initial population), pooled over scene types.",
            )
        args.out_tex.write_text(tex)
        print(f"Wrote {args.out_tex}")


if __name__ == "__main__":
    main()
