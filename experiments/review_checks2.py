"""Second set of reviewer checks on stored results: replay by source model, initial budgets, image limit,
baseline IoU and box format, repeated unmodified inputs, effect sizes, operators.

No model needed. Usage: python -m experiments.review_checks2 (after `python -m experiments.replay report`)
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import minimize
from scipy.stats import fisher_exact

from defaults.mmm._scoring import prepare_bbox_pairs
from experiments import rq_random_search as R
from experiments.analysis.loader import NSGA2_ROOT
from experiments.analysis.rq12_stats import mcnemar_exact
from experiments.analysis.termination import add_cumulative_asr_outcomes
from experiments.config.models import MODEL_SPECS
from src.objectives.image_criteria import VLMBBoxIoU

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220, "display.max_columns", 40)
MODELS = ["qwen", "kimi", "intern", "nemotron"]
FOLDER = {"multi": "multimodal", "image": "unimodal/image", "text": "unimodal/text"}
rng = np.random.default_rng(0)


def prep(d):
    d = add_cumulative_asr_outcomes(R.success_only(d), iou_threshold=0.25).copy()
    d["asr"] = d["asr"].astype(bool)
    d["malf"] = d["termination_type"].eq("JSON malformed")
    d["empty"] = d["termination_type"].eq("No objects found")
    d["genome"] = [json.loads(Path(p).read_text())["genome"] for p in d["_result_json_path"]]
    return d


ga, rs = prep(R.load_nsga2()), prep(R.load_all_results(models=MODELS, results_root=R.RANDOM_SEARCH_ROOT))

print("\n== M7 replay: specific to own model, by source and type")
r = pd.read_csv("experiments/stats/replay.csv")
f = r[(r["set"] == "search") & (r["first"] != "none")]
t = f[f.source != f.target].groupby("id").fails.agg(["sum", "count"])
z = f.drop_duplicates("id").set_index("id").join(t)
z["own"] = f[f.source == f.target].set_index("id").fails
z = z[z.own & z["count"].notna()].assign(only=lambda d: d["sum"] == 0)
print(z.groupby(["source", "first"]).only.agg(["mean", "size"]).round(3).unstack().to_string())
for m in ("qwen", "nemotron"):
    a, b = (z[(z.source == m) & (z["first"] == k)].only for k in ("wrong", "empty"))
    print(m, "wrong vs empty", a.mean().round(3), b.mean().round(3), "Fisher p=%.2g" % fisher_exact([[a.sum(), (~a).sum()], [b.sum(), (~b).sum()]])[1])
q = z[z.source.isin(["qwen", "nemotron"]) & z["first"].isin(["wrong", "empty"])]
X = np.column_stack([np.ones(len(q)), q["first"] == "empty", q.source == "qwen", q["mode"] == "text", q["mode"] == "image", q["count"] == 2, q["count"] == 3]).astype(float)
def fit(X, y):
    return minimize(lambda b: np.sum(np.logaddexp(0, X @ b) - y * (X @ b)), np.zeros(X.shape[1]), method="BFGS").x
y = q.only.to_numpy(float); b = fit(X, y)
seeds = (q.scene + "/" + q.folder.astype(str)).to_numpy(); groups = [np.flatnonzero(seeds == s) for s in np.unique(seeds)]
B = [fit(X[i], y[i])[1] for i in (np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))]) for _ in range(300))]
print("logit empty vs wrong OR %.2f CI %s (adjusted for model, regime, eligible models)" % (np.exp(b[1]), np.exp(np.percentile(B, [2.5, 97.5])).round(2)))

print("\n== M2 budgets: initial expectation joint img .30 txt .20, uni .50; returned")
for n, d in (("MoST", ga), ("RS", rs)):
    j = d[d.genome_mode == "multi"]; g = np.vstack(j.genome); print(n, "joint img %.3f txt %.3f" % (g[:, :12].sum(1).mean(), g[:, 12:].sum(1).mean()), {m: round(np.vstack(d[d.genome_mode == m].genome).sum(1).mean(), 3) for m in ("image", "text")})

print("\n== M3 image limit: share of runs failing (IoU<=.25 or empty, readable) by image limit")
for lim in (0.1, 0.15, 0.19, 9):
    d = ga.assign(a=~ga.malf & ga.final_iou.le(0.25) & ga.img_dist.le(lim) & ga.txt_dist.le(0.3))
    print(lim, d.groupby(["model", "genome_mode"]).a.mean().round(3).unstack().to_string().replace("\n", "\n   "))
txt = ga[(ga.genome_mode == "text") & ga.asr].copy(); G = np.vstack(txt.genome)
txt["natural"] = (G[:, 5:] <= 0.1).all(1); txt["nochar"] = txt.natural & (G[:, 1] <= 0.01)
print("successful text-only without instruction-level ops", txt.groupby("model").natural.agg(["mean", "sum", "size"]).round(2).to_string()); print(txt.natural.mean(), txt.nochar.mean())

print("\n== M4 baseline IoU")
o = ga[ga.genome_mode == "multi"]; print(o.groupby("model").baseline_iou.describe().round(2).to_string())
hi = ga[ga.baseline_iou >= 0.75]; print("baseline>=.75\n", hi.groupby(["model", "genome_mode"]).asr.agg(["mean", "size"]).round(2).unstack().to_string())
crit, rows = VLMBBoxIoU(), []
for m in MODELS:
    for p in (NSGA2_ROOT / m / "multimodal").rglob("baseline_fail.json"):
        d = json.loads(p.read_text()); src = Path(d["data_source"]["folder_path"]); img = next(src.glob("data_point.*[Gg]"))
        w, h = Image.open(img).size; pr = d["predicted_bboxes"]; row = {"model": m, "scene": d["data_source"]["category"], "stored": d["baseline_iou"], "none": not pr, "fail_code": str(d.get("fail_code"))[:20]}
        for name, size, sc, order in (("used", (w, h), MODEL_SPECS[m]["coord_scale"], "xyxy"), ("swapped", (w, h), MODEL_SPECS[m]["coord_scale"], "yxyx"), ("pixel", (1, 1), 1, "xyxy"), ("kilo", (w, h), 1000, "xyxy"), ("unit", (w, h), 1, "xyxy")):
            try:
                a, g = prepare_bbox_pairs(d["ground_truth_bboxes"], size, pr, sc, order); row[name] = float(crit.evaluate(boxes=[g, a])) if len(a) else 0.0
            except Exception:
                row[name] = 0.0
        rows.append(row)
bf = pd.DataFrame(rows); thr = np.where(bf.scene == "udacity", 0.25, 0.5)
for c in ("used", "swapped", "pixel", "kilo", "unit"):
    bf[c + "_ok"] = bf[c] >= thr
print(bf.groupby("model")[["none", "used_ok", "swapped_ok", "pixel_ok", "kilo_ok", "unit_ok"]].mean().round(3).assign(n=bf.groupby("model").size()).to_string())
print(bf.groupby("model")[["stored", "used", "swapped", "pixel", "kilo", "unit"]].mean().round(3).to_string()); print(bf.groupby(["model", "scene"])[["stored", "pixel", "none"]].mean().round(2).to_string())

print("\n== M5 repeated unmodified inputs")
bl = []
for n, root in (("ga", NSGA2_ROOT), ("rs", R.RANDOM_SEARCH_ROOT)):
    for m in MODELS:
        for k, fo in FOLDER.items():
            for nm in ("best_result.json", "baseline_fail.json"):
                for p in (Path(root) / m / fo).rglob(nm):
                    bl.append((m, str(p.parent.relative_to(Path(root) / m / fo)), n + k, json.loads(p.read_text())["baseline_iou"]))
bl = pd.DataFrame(bl, columns=["model", "key", "run", "iou"]).pivot_table(index=["model", "key"], columns="run", values="iou")
el = bl[bl["gamulti"] >= np.where(bl.index.get_level_values(1).str.contains("udacity"), 0.25, 0.5)]
rep = el.drop(columns="gamulti"); v = rep.stack(); base = el["gamulti"]
print("eligible", len(el), "repeats", len(v), "fail (<=.25)", (v <= 0.25).sum(), (v <= 0.25).mean(), "by model", (v <= 0.25).groupby(level=0).mean().round(4).to_dict(), "inputs per run", rep.notna().sum().to_dict(), "identical", np.isclose(v, base.reindex(v.index.droplevel(2)).to_numpy()).mean())

print("\n== M8 effect sizes, MoST minus random search")
P = ga.merge(rs, on=R.KEY, suffixes=("_m", "_r"))
for k, d in P.groupby("genome_mode"):
    diff = d.asr_m.astype(int).to_numpy() - d.asr_r.astype(int).to_numpy(); bs = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(5000)]
    print(k, len(d), "diff %.3f CI %s OR(discordant) %.2f p=%.2g" % (diff.mean(), np.percentile(bs, [2.5, 97.5]).round(3), (diff > 0).sum() / max(1, (diff < 0).sum()), mcnemar_exact(d.asr_m, d.asr_r)))

print("\n== M9 operators: mean budget share in successful cases (initial expectation: equal)")
IMG = "jpeg pixelate defocus motion noise fog snow contrast elastic cutout hue gray".split(); TXT = "fragment charnoise homophone synonym typo suffix contextrot reinforce".split()
for k, names in (("image", IMG), ("text", TXT), ("multi", IMG + TXT)):
    d = ga[(ga.genome_mode == k) & ga.asr]; G = np.vstack(d.genome); G = G / G.sum(1, keepdims=True); s = pd.DataFrame(G, columns=names); s["m"] = d.model.to_numpy()
    top = pd.Series(np.array(names)[G.argmax(1)]).value_counts(normalize=True); print(k, len(d), "mean share\n", s.groupby("m").mean().round(2).assign().to_string(), "\n all", s[names].mean().round(3).sort_values(ascending=False).to_dict(), "\n dominant", top.round(2).to_dict())
print("\nKimi unmodified malformed", bf[bf.model == "kimi"].none.mean())
