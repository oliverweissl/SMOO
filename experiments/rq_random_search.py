"""Compare NSGA-II (MoST) against the budget-matched random search baseline.

Runs are paired by (model, regime, scene, sample). Metrics mirror RQ1/RQ2:
ASR_B / ASR_E / ASR_M at IoU threshold 0.25 (exact McNemar), SWTD over pairs where both
searches yield a parseable output (Wilcoxon signed-rank), and SUT evaluations over all paired
runs (Wilcoxon signed-rank). p-values are Holm-corrected per metric across configurations.

LaTeX is only written once every NSGA-II run has a random search counterpart (a result or a
failed baseline), so a partial sweep cannot end up in the paper; --allow-partial overrides this.

Usage:
    python -m experiments.rq_random_search --out-tex <paper>/tables/rq_random_search.tex \\
        --out-numbers <paper>/tables/rq_random_search_numbers.tex
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.analysis.loader import (  # noqa: E402
    RANDOM_SEARCH_ROOT,
    RESULTS_ROOT,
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


# IoU the clean prediction needs for an input to be eligible (stored NSGA-II Driving runs: 0.25).
DRIVING_GATE = 0.25


def missing_runs(results_root: Path = RESULTS_ROOT, rs_root: Path = RANDOM_SEARCH_ROOT) -> list[Path]:
    """Return the NSGA-II runs that random search has not covered yet.

    A Driving baseline failure at or above the Driving gate was recorded with the stricter
    ImageNet gate and still has to be rerun, so it counts as missing.
    """
    missing = []
    for model in MODELS:
        for path in (results_root / model).rglob("best_result.json"):
            rel = path.parent.relative_to(results_root)
            if (rs_root / rel / "best_result.json").exists():
                continue
            fail = rs_root / rel / "baseline_fail.json"
            if fail.exists():
                iou = json.loads(fail.read_text()).get("baseline_iou") or 0.0
                if "udacity" not in rel.parts or iou < DRIVING_GATE:
                    continue
            missing.append(rel)
    return missing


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
        r"\caption{\tool versus random search (RS) with the same evaluation budget, paired by",
        r"input and pooled over scene types. SWTD covers pairs in which neither output is",
        r"malformed. Bold with $^{*}$ marks the better value where the difference is",
        r"significant (Holm-corrected, $\alpha=0.05$).}",
        r"\label{tab:random_search}",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\renewcommand{\arraystretch}{1.08}",
        r"\scriptsize",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{llr cc cc cc cc}",
        r"\toprule",
        r"& & & \multicolumn{2}{c}{ASR$_B\uparrow$} & \multicolumn{2}{c}{ASR$_M\uparrow$}"
        r" & \multicolumn{2}{c}{SWTD$\uparrow$} & \multicolumn{2}{c}{\#Eval$\downarrow$} \\",
        r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}",
        r"Model & Manip. & $n$ & \tool & RS & \tool & RS & \tool & RS & \tool & RS \\",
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


def _significant(summary: pd.DataFrame, metric: str, higher_better: bool) -> tuple[int, int]:
    """Count configurations in which NSGA-II / random search is significantly better."""
    sig = summary[f"{metric}_padj"] < ALPHA
    diff = summary[f"{metric}_ga"] - summary[f"{metric}_rs"]
    diff = diff if higher_better else -diff
    return int((sig & (diff > 0)).sum()), int((sig & (diff < 0)).sum())


def to_macros(overall: pd.Series, pooled: pd.DataFrame, n_eligible: int) -> str:
    r"""Return the \newcommand definitions for the numbers quoted in the paper's text."""
    values = {
        "rsPairs": f"{int(overall['n']):,}".replace(",", "{,}"),
        "rsDropped": str(n_eligible - int(overall["n"])),
        "rsConfigs": str(len(pooled)),
    }
    for name, metric, higher, fmt in [
        ("Asr", "asr_bbox", True, "{:.3f}"),
        ("AsrM", "asr_bbox_empty_malformed", True, "{:.3f}"),
        ("Swtd", "swtd", True, "{:.3f}"),
        ("Evals", "evals", False, "{:.0f}"),
    ]:
        values[f"rs{name}Most"] = fmt.format(overall[f"{metric}_ga"])
        values[f"rs{name}Random"] = fmt.format(overall[f"{metric}_rs"])
        ga_better, rs_better = _significant(pooled, metric, higher)
        values[f"rs{name}SigMost"], values[f"rs{name}SigRandom"] = str(ga_better), str(rs_better)
    lines = ["% Generated by experiments/rq_random_search.py; do not edit."]
    lines += [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in values.items()]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-tex", type=Path, default=None)
    parser.add_argument("--out-csv", type=Path, default=Path("experiments/stats/rq_random_search.csv"))
    parser.add_argument("--out-numbers", type=Path, default=None)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()

    missing = missing_runs()
    if missing:
        print(f"WARNING: {len(missing)} NSGA-II runs have no random search counterpart yet")
        if (args.out_tex or args.out_numbers) and not args.allow_partial:
            raise SystemExit("Refusing to write LaTeX from a partial sweep (see --allow-partial).")

    paired = paired_frame()
    if paired.empty:
        raise SystemExit("No paired NSGA-II / random search runs found.")
    pooled = summarize(paired, ["model", "genome_mode"])
    per_scene = summarize(paired, ["model", "genome_mode", "obj_category"])
    per_scene["scene"] = per_scene["obj_category"].map(SCENES)
    overall = summarize(paired.assign(all="all"), ["all"])
    by_regime = summarize(paired, ["genome_mode"])
    drift = (paired["baseline_iou_ga"] - paired["baseline_iou_rs"]).abs()
    print("baseline IoU drift between runs (re-inference of the clean input): "
          f"mean |d|={drift.mean():.4f}, identical={np.mean(drift < 1e-4):.3f}")
    print(f"paired runs: {len(paired)}")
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

    per_scene.to_csv(args.out_csv, index=False)
    if args.out_tex:
        args.out_tex.write_text(to_latex(pooled))
        print(f"Wrote {args.out_tex}")
    if args.out_numbers:
        n_eligible = len(success_only(load_all_results(models=list(MODELS))))
        args.out_numbers.write_text(to_macros(overall.iloc[0], pooled, n_eligible))
        print(f"Wrote {args.out_numbers}")


if __name__ == "__main__":
    main()
