from dataclasses import dataclass


@dataclass
class ExperimentConfig:
    """A dataclass to unify experimental configurations."""

    classes: list[int]  # A list of classes to test for.
    samples_per_class: int  # How many test cases are generated per class.
    generations: int  # How many generations to optimize for.
    pop_size: int  # Steps per generation (generations * pop_size = maximum SUT evaluations).
    save_as: str  # Output directory, relative to defaults/hynea.
