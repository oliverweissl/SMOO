"""Check the search targets (IoU, image, prompt distance) against the human study.

One rule for all: at the limit, at least half of the human assessments should still succeed.
Intervals are 95% bootstrap intervals over test cases.

Usage: python -m experiments.human_limits
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr

from experiments.analysis.loader import RESULTS_ROOT
from experiments.paper_assets import import_rq3

ROOT = Path(__file__).resolve().parents[1]


def half_point(d: pd.DataFrame, col: str) -> float:
    """Distance at which a logistic fit reaches 50% acceptance (inf if it does not decrease)."""
    x = np.column_stack([np.ones(len(d)), d[col]])
    y, n = d["accepted"].to_numpy(), d["n"].to_numpy()
    b = minimize(lambda b: np.sum(n * np.logaddexp(0, x @ b) - y * (x @ b)), np.zeros(2), method="BFGS").x
    return -b[0] / b[1] if b[1] < 0 else np.inf


def main() -> None:
    rq3, rng = import_rq3(), np.random.default_rng(0)
    meta = rq3.rescore_with_all_boxes(rq3.load_case_metadata(ROOT / "survey"), ROOT / "survey", ROOT / "dataset")
    survey = rq3.load_survey(ROOT / "experiments/survey_responses.csv")
    ratings = rq3.compute_human_task_iou(survey, rq3.load_case_lookup(ROOT / "survey"), meta)
    ratings["iou0"] = pd.to_numeric(ratings["iou_adjusted"]).fillna(0)  # rejections count as 0
    cases = rq3.case_human_iou(ratings)
    cases["n"] = ratings.groupby("case_id").size()
    cases["accepted"] = cases["accept_rate"] * cases["n"]
    for cid in cases.index:  # the study used cases of the first runs
        m = meta[cid]
        path = RESULTS_ROOT / m["model"] / m["modality"] / m["category"] / str(m["folder_id"])
        obj = json.loads((path / "best_result.json").read_text())["objectives"]
        cases.loc[cid, ["img", "txt"]] = obj["img_dist"], obj["txt_dist"]

    for col, other, limit in (("img", "text", 0.1), ("txt", "image", 0.3)):
        d = cases[~cases["modality"].str.contains(other)]
        boot = [half_point(d.iloc[rng.integers(0, len(d), len(d))], col) for _ in range(1000)]
        rho, p = spearmanr(d[col], d["accept_rate"])
        print(f"{col}: 50% acceptance at {half_point(d, col):.3f}, CI {np.percentile(boot, [2.5, 97.5], method='nearest').round(3)}, "
              f"largest tested {d[col].max():.3f}, rho={rho:.2f} (p={p:.3g}), limit {limit}")
    groups = [g.to_numpy() for _, g in ratings.groupby("case_id")["iou0"]]
    boot = [np.median(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])) for _ in range(20000)]
    print(f"iou: median {ratings['iou0'].median():.3f}, CI {np.percentile(boot, [2.5, 97.5]).round(3)}, "
          f"share reaching 0.25: {(ratings['iou0'] >= 0.25).mean():.3f}")
    inside = cases[(cases["img"] <= 0.1) & (cases["txt"] <= 0.3)]
    print(f"cases within both limits: {len(inside)} of {len(cases)}, mean acceptance {inside['accept_rate'].mean():.3f}, "
          f"accepted by a majority {(inside['accept_rate'] > 0.5).mean():.3f}")


if __name__ == "__main__":
    main()
