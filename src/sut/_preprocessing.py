from torch import Tensor, nn
from torchvision.transforms.v2.functional import normalize, resize


class ImageNetPreprocessing(nn.Module):
    """Give a classifier its images as in its training: scaled to its input size and normalized with the ImageNet statistics."""

    MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

    def __init__(self, model: nn.Module, size: int) -> None:
        """
        Wrap a classifier.

        :param model: The classifier.
        :param size: The input size of the classifier. The whole image is scaled, nothing is cropped.
        """
        super().__init__()
        self.model = model
        self.size = size

    def forward(self, x: Tensor) -> Tensor:
        """
        Preprocess and classify.

        :param x: Images in [0, 1], shape: [B, C, H, W].
        :returns: The output of the classifier.
        """
        if x.shape[-2:] != (self.size, self.size):
            x = resize(x, [self.size, self.size], antialias=True)
        return self.model(normalize(x, self.MEAN, self.STD))
