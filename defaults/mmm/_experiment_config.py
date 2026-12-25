from dataclasses import dataclass
from typing import Optional


@dataclass
class ExperimentConfig:
    """A dataclass to unify experimental configurations."""

    seed: int
    generations: int
    pop_size: int
    budget_max: float
    baseline_iou: float
    mode: str
    save_as: str

    results_dir: str = "results"
    selection_dir: str = "selection"
    max_resolution: int = 1024
    min_bbox_area_fraction: float = 0.0
    min_perturbation_scale: float = 0.01
    solution_shape: Optional[tuple[int, ...]] = None
    # If set, only samples with a best_result.json under this results root (same model/mode
    # layout) are processed, i.e. inputs that passed the baseline filter in a reference run.
    reference_save_as: Optional[str] = None
