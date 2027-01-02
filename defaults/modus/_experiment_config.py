from dataclasses import asdict, dataclass, field, fields
from typing import Any, Optional


@dataclass
class ModusConfig:
    """The settings of a run. The defaults are those of the paper and the same for every task."""

    task: str
    sut: str = "default"
    split: str = "pilot"  # Seeds: pilot for every choice and every experiment, final only for the reported results.
    budget: int = 100  # SUT evaluations per test case.
    round_size: int = 20
    starts: tuple[int, ...] = (0, 4, 8, 14)
    variant: str = "conditioning"  # What is mixed, everything else is an ablation.
    proposals: str = "guided"  # Who chooses the next images, everything else is an ablation.
    blocks: Optional[tuple[int, ...]] = None  # Groups of blocks that receive the mix. The default of a task is the result of the block selection.
    generator: dict[str, Any] = field(default_factory=dict)  # Parameters of the generator and its concepts, set per task.

    changed: dict[str, Any] = field(default_factory=dict)  # Everything that differs from the defaults. Filled by change().

    def change(self, **values: Any) -> None:
        """
        Deviate from the defaults. Only known settings are accepted, and the deviation is stored with the results.

        :param values: The new values.
        :raises KeyError: If a setting does not exist.
        """
        common = {f.name for f in fields(self)} - {"task", "sut", "split", "generator", "changed"}
        for name, value in values.items():
            if name not in common and name not in self.generator:
                raise KeyError(f"Unknown setting {name}, known are {sorted(common | self.generator.keys())}.")
            if (getattr(self, name) if name in common else self.generator[name]) == value:
                continue
            if name in common:
                setattr(self, name, value)
            else:
                self.generator[name] = value
            self.changed[name] = value

    def to_dict(self) -> dict[str, Any]:
        """
        Get all settings.

        :returns: The settings.
        """
        return asdict(self)
