"""Replay every returned MoST test case, and the 144 human study cases, on all four models.

A case counts for a model only if that model solves the unmodified input, i.e. has a search result for it.
Results: RES/replay/<model>.jsonl, one line per case; finished cases are skipped on a restart.

Usage: python -m experiments.replay check             rescore the stored answers, no model needed
       python -m experiments.replay run MODEL PORT    needs a running vLLM server
       python -m experiments.replay report
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image

from defaults.mmm._data import load_sample
from defaults.mmm._parsing import extract_json_array
from defaults.mmm._scoring import prepare_bbox_pairs
from experiments.analysis.loader import NSGA2_ROOT, RESULTS_ROOT
from experiments.analysis.termination import IMG_LIMIT, TXT_LIMIT
from experiments.config.models import MODEL_SPECS
from src.objectives.image_criteria import VLMBBoxIoU

ROOT = Path(__file__).resolve().parents[1]
OUT = RESULTS_ROOT / "replay"
MODELS = ["qwen", "kimi", "intern", "nemotron"]
MODES = {"multi": "multimodal", "image": "unimodal/image", "text": "unimodal/text"}
STUDY_MODES = {"multimodal": "multi", "image": "image", "text": "text"}


def cases() -> list[dict]:
    """Return all stored test cases: search results first, then the human study cases."""
    out = []
    for model in MODELS:
        for mode, folder in MODES.items():
            root = NSGA2_ROOT / model / folder
            for path in sorted(root.rglob("best_result.json")):
                rel = path.parent.relative_to(root)
                out.append({"set": "search", "source": model, "mode": mode, "scene": rel.parent.as_posix(),
                            "folder": rel.name, "id": f"{model}/{mode}/{rel}", "json": path,
                            "image": path.with_name("best_result.png")})
    samples = ROOT / "survey/samples"
    for c in json.loads((samples / "manifest.json").read_text())["cases"]:
        path = samples / c["directory"] / "metadata.json"
        src = json.loads(path.read_text())["result"]["data_source"]
        # The images shown to the assessors are stored with the first runs.
        image = RESULTS_ROOT / c["model"] / MODES[STUDY_MODES[c["modality"]]] / src["category"] / str(src["folder_id"])
        out.append({"set": "study", "source": c["model"], "mode": STUDY_MODES[c["modality"]],
                    "scene": src["category"], "folder": str(src["folder_id"]), "id": f"study/{c['survey_case_id']}",
                    "json": path, "image": image / "best_result.png"})
    return out


def content(case: dict) -> dict:
    data = json.loads(case["json"].read_text())
    return data["result"] if case["set"] == "study" else data


def eligible(case: dict, model: str) -> bool:
    return (NSGA2_ROOT / model / MODES[case["mode"]] / case["scene"] / case["folder"] / "best_result.json").exists()


def score(case: dict, model: str, response: str) -> dict:
    """Return the outcome type and IoU of one answer, scored as during the search."""
    driving = case["scene"] == "udacity"
    selection = "selection_driving" if driving else "selection_imagenet"
    sample = load_sample(ROOT / "dataset" / selection / case["scene"] / case["folder"], 64, category=case["scene"],
                         folder_id=case["folder"], min_bbox_area_fraction=0.015 if driving else 0.0)
    spec = MODEL_SPECS[model]
    try:
        predictions = extract_json_array(response)
        pred, gt = prepare_bbox_pairs(sample.ground_truth_boxes, sample.original_size, predictions,
                                      spec["coord_scale"], spec["bbox_order"])
    except (ValueError, TypeError, KeyError):
        return {"type": "malformed", "iou": 0.0}
    if not predictions:
        return {"type": "empty", "iou": 0.0}
    iou = float(VLMBBoxIoU().evaluate(boxes=[gt, pred]))
    return {"type": "wrong" if iou <= 0.25 else "none", "iou": iou}


def check() -> None:
    """Rescore the stored answer of every search case; IoU and outcome must match the stored result."""
    bad, total = [], 0
    for case in (c for c in cases() if c["set"] == "study"):
        stored = json.loads(case["image"].with_name("best_result.json").read_text())
        assert case["image"].exists() and stored["genome"] == content(case)["genome"], case["id"]
    for case in (c for c in cases() if c["set"] == "search"):
        result = content(case)
        got = score(case, case["source"], result["vlm_output"]["raw_response"])
        assert case["image"].exists() and result["vlm_output"]["perturbed_prompt"]
        same_type = (got["type"] == "malformed") == bool(result.get("fail_code"))
        total += 1
        if abs(got["iou"] - result["objectives"]["iou"]) > 1e-4 or not same_type:
            bad.append((case["id"], got, result["objectives"]["iou"], result.get("fail_code")))
    print(f"{total} stored answers rescored, {len(bad)} differ", *bad[:10], sep="\n")
    todo = pd.DataFrame([{"set": c["set"], "target": m} for c in cases() for m in MODELS if eligible(c, m)])
    print("replays per model:\n", todo.groupby(["set", "target"]).size())
    if bad:
        raise SystemExit(1)


def run(model: str, port: int) -> None:
    from src.sut import VLMSUT

    spec = MODEL_SPECS[model]
    sut = VLMSUT(model=spec["model"], coord_scale=spec["coord_scale"], bbox_order=spec["bbox_order"], seed=42669,
                 served_ports=(port,), sampling_params=spec.get("sampling_params"), extra_body=spec.get("extra_body"))
    if sut._served_url is None:
        raise SystemExit(f"no server for {model} on port {port}")
    OUT.mkdir(exist_ok=True)
    path = OUT / f"{model}.jsonl"
    done = {json.loads(line)["id"] for line in path.read_text().splitlines()} if path.exists() else set()
    todo = [c for c in cases() if c["id"] not in done and eligible(c, model)]
    print(f"{model}: {len(done)} done, {len(todo)} to do", flush=True)

    def answer(case: dict) -> dict:
        result = content(case)
        with Image.open(case["image"]) as image:
            try:
                response = sut.run_inference(image, result["vlm_output"]["perturbed_prompt"])[0]
            except ValueError as exc:  # the client rejects an answer without any text
                if "empty string" not in str(exc):
                    raise
                response = ""
        keys = ("id", "set", "source", "mode", "scene", "folder")
        return {**{k: case[k] for k in keys}, "target": model, **score(case, model, response), "response": response}

    # Same number of parallel requests as one search generation.
    with ThreadPoolExecutor(50) as pool, path.open("a") as out:
        for i, row in enumerate(pool.map(answer, todo), 1):
            out.write(json.dumps(row) + "\n")
            out.flush()
            if i % 200 == 0:
                print(f"{model}: {i}/{len(todo)}", flush=True)
    print(f"{model}: complete", flush=True)


def report() -> None:
    """Print how often failures repeat on their own model and transfer to the others."""
    rows = [json.loads(line) for m in MODELS for line in (OUT / f"{m}.jsonl").read_text().splitlines()]
    replay = pd.DataFrame(rows).drop(columns="response")
    first = {}
    for case in cases():
        result = content(case)
        outcome = score(case, case["source"], result["vlm_output"]["raw_response"])["type"]
        dist = result["objectives"]
        first[case["id"]] = (outcome, dist["img_dist"] <= IMG_LIMIT and dist["txt_dist"] <= TXT_LIMIT)
    replay["first"] = replay["id"].map(lambda i: first[i][0])
    replay["within"] = replay["id"].map(lambda i: first[i][1])
    replay["fails"] = replay["type"] != "none"
    replay["same_type"] = replay["type"] == replay["first"]
    failing = replay[(replay["first"] != "none") & (replay["set"] == "search")]
    own, other = failing[failing["source"] == failing["target"]], failing[failing["source"] != failing["target"]]
    for name, part in (("own model", own), ("other models", other), ("other models, within targets", other[other["within"]])):
        for by in (["source", "mode"], ["source", "first"], ["mode", "first"], ["source", "target", "mode"]):
            print(f"\n{name} by {by}\n", part.groupby(by)[["fails", "same_type"]].agg(["mean", "count"]).round(3))
    # One verdict per failing search case.
    verdicts = {}
    for case_id, group in failing.groupby("id"):
        own_fails = group.loc[group["source"] == group["target"], "fails"]
        others = group.loc[group["source"] != group["target"], "fails"]
        if own_fails.empty or not own_fails.all():
            verdicts[case_id] = "not repeated on own model"
        elif others.empty:
            verdicts[case_id] = "no other model eligible"
        else:
            verdicts[case_id] = "only own model" if not others.any() else "all models" if others.all() else "some models"
    one = failing.drop_duplicates("id").assign(verdict=lambda d: d["id"].map(verdicts))
    for by in (["source"], ["mode"], ["first"], ["source", "mode"]):
        print(f"\nverdict by {by}\n", pd.crosstab([one[c] for c in by], one["verdict"]))
    replay.to_csv(ROOT / "experiments/stats/replay.csv", index=False)


if __name__ == "__main__":
    command = sys.argv[1]
    run(sys.argv[2], int(sys.argv[3])) if command == "run" else {"check": check, "report": report}[command]()
