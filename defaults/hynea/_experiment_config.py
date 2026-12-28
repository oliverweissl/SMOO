from dataclasses import dataclass
from typing import Optional


@dataclass
class ExperimentConfig:
    """A dataclass to unify experimental configurations."""

    classes: list[int]  # A list of classes to test for.
    samples_per_class: int  # How many test cases are generated per class.
    generations: int  # How many generations to optimize for.
    pop_size: int  # Steps per generation (generations * pop_size = maximum SUT evaluations).
    save_as: str  # Output directory, relative to defaults/hynea.
    max_steps: Optional[int] = None  # Stop earlier than generations * pop_size, keeps the LR schedule.
    case_seed: Optional[int] = None  # Seed every test case on its own, so that runs share their seeds.
    optimize_noise: bool = False  # Ablation: optimize the starting noise instead of the HyperNet.
    sample_ids: Optional[list[int]] = None  # Run only these samples, overrides samples_per_class.
