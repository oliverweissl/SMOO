"""Compare the ablation versions with full HyNeA on the same test cases (runs from run_ablation.sh)."""

import json
from glob import glob
from pathlib import Path

import numpy as np
from _analysis import (
    get_embedding_diversity,
    get_embeddings,
    get_lpips,
    get_ssim,
    get_trace_difference,
)
from scipy.stats import wilcoxon

RUNS = Path(__file__).parent.parent / "defaults/hynea/runs"
ARMS = ["none", "noise", "no_control", "no_fidelity"]
METRICS = ["evaluations", "ms_ssim", "lpips"]


def load(arm: str) -> dict:
    """Load one version, sorted by test case."""
    cases = [(json.loads(p.read_text()), p.parent) for p in RUNS.glob(f"hynea_custom_ablation_{arm}/*/stats.json")]
    cases.sort(key=lambda c: (c[0]["class_id"], c[0]["sample_idx"]))
    origins = [glob(f"{d}/origin*.png")[0] for _, d in cases]
    results = [glob(f"{d}/taget*.png")[0] for _, d in cases]
    before = np.array([np.argmax(s["y_0"]) for s, _ in cases])
    after = np.array([np.argmax(s["y_hat"]) for s, _ in cases])
    change_rate = (before != after).mean()
    emb_origins, emb_results = get_embeddings(origins), get_embeddings(results)
    return {
        "change_rate": change_rate,
        "ecr_n": (after != [s["target"] for s, _ in cases]).mean() / change_rate,
        "diversity": get_embedding_diversity(emb_results),
        "trace_difference": get_trace_difference(emb_origins, emb_results),
        "ids": [(s["class_id"], s["sample_idx"], s["target"]) for s, _ in cases],
        "success": np.array([s["success"] for s, _ in cases]),
        "evaluations": np.array([s["budget_used"] for s, _ in cases], dtype=float),
        "ms_ssim": np.array(get_ssim(origins, results)),
        "lpips": np.array(get_lpips(origins, results)),
    }


if __name__ == "__main__":
    data = {arm: load(arm) for arm in ARMS}
    full, tests = data["none"], []
    for arm, d in data.items():
        assert d["ids"] == full["ids"], f"{arm} has other test cases than full HyNeA."
        print(f"{arm}: n={len(d['ids'])}, target reached {d['success'].sum()}")
        for m in ("change_rate", "ecr_n", "diversity", "trace_difference"):
            print(f"\t{m}: {d[m]:.3f}")
        for m in METRICS:
            print(f"\t{m}: {d[m].mean():.3f} +- {d[m].std():.3f}, median {np.median(d[m]):.3f}")
            if arm != "none":
                tests.append((wilcoxon(d[m] - full[m]).pvalue, arm, m, (d[m] - full[m]).mean()))
    print("Two-sided Wilcoxon signed-rank tests against full HyNeA, Holm-corrected:")
    adjusted = 0.0
    for i, (p, arm, m, diff) in enumerate(sorted(tests)):
        adjusted = max(adjusted, min(1.0, p * (len(tests) - i)))
        print(f"\t{arm} {m}: mean difference {diff:+.3f}, p={p:.4f}, corrected p={adjusted:.4f}")
