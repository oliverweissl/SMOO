"""Every annotated instance has to be a localization target, not only the first of each category."""

import json
import unittest
from pathlib import Path

from defaults.mmm._data import load_sample

SELECTION = Path(__file__).resolve().parents[1] / "dataset"


class GroundTruthBoxesTests(unittest.TestCase):
    def _check(self, root: Path, min_fraction: float) -> int:
        checked = 0
        for path in sorted(root.rglob("original.json")):
            data = json.loads(path.read_text())
            width, height = data["original_dims"]
            expected = sorted(
                [b["xmin"], b["ymin"], b["xmax"], b["ymax"]]
                for b in data["ground_truth"].values()
                if (b["xmax"] - b["xmin"]) * (b["ymax"] - b["ymin"]) >= min_fraction * width * height
            )
            if not expected:
                continue
            sample = load_sample(path.parent, 64, category="", folder_id="", min_bbox_area_fraction=min_fraction)
            self.assertEqual(sorted(sample.ground_truth_boxes), expected, path)
            checked += 1
        return checked

    def test_imagenet(self) -> None:
        self.assertEqual(self._check(SELECTION / "selection_imagenet", 0.0), 300)

    def test_driving(self) -> None:
        self.assertEqual(self._check(SELECTION / "selection_driving", 0.015), 56)


if __name__ == "__main__":
    unittest.main()
