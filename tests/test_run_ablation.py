import argparse
import json
from pathlib import Path
from PIL import Image
import experiments.run_ablation as runner


def _fixture(tmp_path: Path) -> tuple[Path, Path]:
    source, sample = tmp_path / "results", tmp_path / "selection" / "scene" / "42"
    sample.mkdir(parents=True)
    Image.new("RGB", (20, 10)).save(sample / "data_point.JPEG")
    result = source / "qwen" / "multimodal" / "scene" / "42"
    result.mkdir(parents=True)
    Image.new("RGB", (20, 10)).save(result / "best_result.png")
    record = {"data_source": {"folder_path": str(sample), "folder_id": "42", "category": "scene", "filename": "x.jpg"}, "baseline_iou": 0.8, "objectives": {"iou": 0.2}, "original_prompt": "clean", "ground_truth_bboxes": [[1, 1, 8, 8]], "vlm_output": {"perturbed_prompt": "adv"}}
    (result / "best_result.json").write_text(json.dumps(record), encoding="utf-8")
    return source, result


def test_discovery_output_and_resume(tmp_path, monkeypatch):
    source, _ = _fixture(tmp_path)
    cases = runner.discover_testcases(source, "qwen")
    assert len(cases) == 1
    assert runner.output_path(tmp_path / "out", 0.25, "qwen", cases[0], 1).as_posix().endswith("temperature_0.25/qwen/multimodal/scene/42/replicate_001.json")
    monkeypatch.setattr(runner, "build_sut", lambda *args: object())
    calls = []
    monkeypatch.setattr(runner, "evaluate_testcase", lambda *args: calls.append(1) or {"status": "complete"})
    args = argparse.Namespace(model="qwen", source_results_dir=source, ablation_results_dir=tmp_path / "out", temperatures=[0.25], replicate_count=1, overwrite=False, dry_run=False, limit=None, served_port=1)
    assert runner.run(args) == 0
    assert runner.run(args) == 0
    assert calls == [1]


def test_failure_is_persisted(tmp_path, monkeypatch):
    source, _ = _fixture(tmp_path)
    monkeypatch.setattr(runner, "build_sut", lambda *args: object())
    monkeypatch.setattr(runner, "evaluate_testcase", lambda *args: (_ for _ in ()).throw(RuntimeError("boom")))
    args = argparse.Namespace(model="qwen", source_results_dir=source, ablation_results_dir=tmp_path / "out", temperatures=[1.0], replicate_count=1, overwrite=False, dry_run=False, limit=None, served_port=1)
    runner.run(args)
    payload = json.loads(next((tmp_path / "out").rglob("replicate_001.json")).read_text())
    assert payload["status"] == "failure" and "boom" in payload["error"]
