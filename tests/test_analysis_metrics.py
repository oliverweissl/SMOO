import json
from pathlib import Path

import pandas as pd
import pytest

from experiments._analysis import add_cumulative_asr_outcomes, classify_termination, compute_swad
from experiments._loader import _parse_best_result


def test_cumulative_asr_outcomes_and_baseline_denominator():
    frame = pd.DataFrame(
        [
            {"status": "success", "fail_code": "", "pred_count": 1, "final_iou": 0.2},
            {"status": "success", "fail_code": "", "pred_count": 1, "final_iou": 0.4},
            {"status": "success", "fail_code": "", "pred_count": 0, "final_iou": 0.0},
            {"status": "success", "fail_code": "Failed to decode VLM JSON array", "pred_count": 0, "final_iou": 0.0},
            {"status": "baseline_fail", "fail_code": "", "pred_count": 1, "final_iou": 0.0},
        ]
    )
    actual = add_cumulative_asr_outcomes(frame)
    assert actual["termination_type"].tolist() == [
        "Terminated with BBOX",
        "Terminated with BBOX",
        "No objects found",
        "JSON malformed",
        "Baseline Failure",
    ]
    assert actual["asr_bbox"].tolist()[:4] == [True, True, False, False]
    assert actual["asr_bbox_empty"].tolist()[:4] == [True, True, True, False]
    assert actual["asr_bbox_empty_malformed"].tolist()[:4] == [True, True, True, True]
    assert pd.isna(actual.loc[4, "asr_bbox_empty_malformed"])

    schema_error = frame.iloc[0].copy()
    schema_error["fail_code"] = "Expected VLM JSON payload to be a list, got int."
    assert classify_termination(schema_error) == "JSON malformed"


def test_swad_averages_bounded_degradation_and_combined_stealth():
    frame = pd.DataFrame(
        [
            {"baseline_iou": 1.0, "final_iou": 0.0, "ms_ssim": 0.8, "ned": 0.25},
            {"baseline_iou": 0.5, "final_iou": 0.75, "ms_ssim": 0.8, "ned": 0.1},
            {"baseline_iou": 1.0, "final_iou": 0.0, "ms_ssim": -0.5, "ned": 0.0},
        ]
    )
    actual = compute_swad(frame)
    assert actual["stealth"].tolist() == pytest.approx([0.775, 0.85, 0.5])
    assert actual["swad"].tolist() == pytest.approx([0.775, 0.0, 0.5])

    zero_baseline = compute_swad(pd.DataFrame([{"baseline_iou": 0.0, "final_iou": 0.0, "ms_ssim": 1.0, "ned": 0.0}]))
    assert pd.isna(zero_baseline.loc[0, "swad"])


def test_legacy_evaluations_use_fifty_candidate_population(tmp_path: Path):
    result = tmp_path / "qwen" / "multimodal" / "scene" / "1" / "best_result.json"
    result.parent.mkdir(parents=True)
    result.write_text(
        json.dumps(
            {
                "data_source": {},
                "baseline_iou": 0.8,
                "generations_completed": 100,
                "objectives": {"iou": 0.2},
                "vlm_output": {"parsed_predictions": []},
            }
        ),
        encoding="utf-8",
    )
    parsed = _parse_best_result(result, "qwen")
    assert parsed is not None
    assert parsed["total_evaluations"] == 5000
    assert parsed["evaluation_count_source"] == "estimated"


def test_recorded_evaluations_take_precedence(tmp_path: Path):
    result = tmp_path / "qwen" / "multimodal" / "scene" / "1" / "best_result.json"
    result.parent.mkdir(parents=True)
    result.write_text(
        json.dumps(
            {
                "data_source": {},
                "baseline_iou": 0.8,
                "generations_completed": 100,
                "population_size": 50,
                "total_evaluations": 4975,
                "objectives": {"iou": 0.2},
                "vlm_output": {"parsed_predictions": []},
            }
        ),
        encoding="utf-8",
    )
    parsed = _parse_best_result(result, "qwen")
    assert parsed is not None
    assert parsed["total_evaluations"] == 4975
    assert parsed["evaluation_count_source"] == "recorded"
