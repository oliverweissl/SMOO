"""A collection of criteria used for classification tasks."""

from ._accuracy import Accuracy
from ._adversarial_distance import AdversarialDistance
from ._binary_change import BinaryChange
from ._dynamic_confidence_balance import DynamicConfidenceBalance
from ._failure_margin import FailureMargin
from ._is_misclassified import IsMisclassified
from ._naive_confidence_balance import NaiveConfidenceBalance
from ._torch_loss_criteria import TorchLossCriterion
from ._uncertainty_threshold import UncertaintyThreshold

__all__ = [
    "FailureMargin",
    "Accuracy",
    "UncertaintyThreshold",
    "IsMisclassified",
    "NaiveConfidenceBalance",
    "DynamicConfidenceBalance",
    "AdversarialDistance",
    "BinaryChange",
    "TorchLossCriterion",
]
