import torch
from torch import Tensor

from ._classifier_criterion import ClassifierCriterion


class FailureMargin(ClassifierCriterion):
    """Implements how far a prediction is from a failure of the SUT, positive if it fails. Any wrong prediction counts, there is no target class."""

    _name: str = "FailureMargin"

    def __init__(self, kind: str, top: int = 5) -> None:
        """
        Initialize the criterion.

        :param kind: The output of the SUT: one class (multiclass), independent attributes (binary), or candidate objects sorted by confidence (detection).
        :param top: For detection: how many of the most confident candidates have to miss the tested class.
        """
        super().__init__(allow_batched=True)
        assert kind in ("multiclass", "binary", "detection"), f"Unknown kind of output {kind}."
        self._kind, self._top = kind, top

    def evaluate(self, *, logits: Tensor, initial_predictions: Tensor, label: int, **_) -> Tensor:
        """
        Calculate the margin.

        :param logits: The outputs of the SUT, shape: [B, Classes] or [B, Classes, Candidates].
        :param initial_predictions: The output of the SUT for the seed, without batch dimension.
        :param label: The tested class or attribute.
        :param _: Unused kwargs.
        :returns: One margin per element.
        """
        if self._kind == "binary":  # The attribute changes its predicted value.
            return logits[:, label] * (-1 if initial_predictions[label] > 0 else 1)
        if self._kind == "detection":
            logits = logits[:, :, : self._top]
        others = logits.clone()
        others[:, label] = -torch.inf
        margin = others.max(1).values - logits[:, label]
        return margin.min(-1).values if self._kind == "detection" else margin
