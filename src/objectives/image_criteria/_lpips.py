import torch
from torch import Tensor
from torchvision.transforms.v2.functional import resize

from ._image_criterion import ImageCriterion


class LPIPS(ImageCriterion):
    """Implements the learned perceptual image patch similarity, 0 for identical images."""

    _name: str = "LPIPS"

    def __init__(self, device: torch.device, size: int = 256, batch_size: int = 20) -> None:
        """
        Initialize the criterion.

        :param device: The device of the network.
        :param size: The images are compared at this size, so that the distances of generators with different resolutions are comparable.
        :param batch_size: How many images are compared at once.
        """
        from lpips import LPIPS as Network

        super().__init__(allow_batched=True)
        self._network = Network(net="vgg", verbose=False).eval().to(device)
        self._size, self._batch_size = [size, size], batch_size

    def evaluate(self, *, images: list[Tensor], **_) -> Tensor:
        """
        Calculate the distance of every image to one reference.

        :param images: The reference [1, C, H, W] and the images to compare [B, C, H, W], both in [0, 1].
        :param _: Unused kwargs.
        :returns: One distance per image.
        """
        reference, others = (resize(i, self._size, antialias=True).clamp(0, 1) * 2 - 1 for i in images)
        with torch.no_grad():
            return torch.cat([self._network(c, reference.expand(len(c), -1, -1, -1)).flatten() for c in others.split(self._batch_size)])
