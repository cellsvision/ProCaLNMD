import timm
import torch
from torch import nn

from decoder import DeepLabV3PlusDecoder


class ProstateSegmenter(nn.Module):
    """DeepLabV3+ with a RegNetY-040 encoder (output stride 16)."""

    def __init__(self, imagenet=False):
        super().__init__()
        self.encoder = timm.create_model("regnety_040", pretrained=imagenet)
        del self.encoder.head
        for layer in self.encoder.s4.modules():
            if isinstance(layer, nn.Conv2d):
                layer.stride = (1, 1)
                layer.dilation = (2, 2)
                layer.padding = tuple((k // 2) * 2 for k in layer.kernel_size)

        self.decoder = DeepLabV3PlusDecoder(low_channels=128, high_channels=1088)
        self.segmentation_head = nn.Sequential(
            nn.Conv2d(256, 2, kernel_size=1),
            nn.UpsamplingBilinear2d(scale_factor=4),
            nn.Softmax(dim=1),
        )

    def forward(self, image):
        low = self.encoder.s1(self.encoder.stem(image))
        x = self.encoder.s2(low)
        x = self.encoder.s3(x)
        high = self.encoder.s4(x)
        return self.segmentation_head(self.decoder(low, high))


def load_weights(model, path):
    weights = torch.load(path, map_location="cpu")
    weights = {k[7:] if k.startswith("module.") else k: v for k, v in weights.items()}
    model.load_state_dict(weights, strict=True)
