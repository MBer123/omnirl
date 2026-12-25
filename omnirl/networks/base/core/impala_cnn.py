import torch.nn as nn
import torch.nn.functional as F

from .mlp import MLP
from .resnet import ResidualBlock


class ImpalaCNN(nn.Module):
    """
    IMPALA image encoder with max pooling before each group of residual blocks.

    Args:
        state_dim: HWC observation shape.
        stage_channels: Output channels for each convolutional stage.
        blocks_per_stage: Number of residual blocks in each stage.
        impala_hidden_dims: Hidden sizes after flattening the final feature map.
        normalize_images: Divide raw pixel values in [0, 255] by 255.
    """

    recurrent = False

    def __init__(
        self,
        state_dim: tuple[int, int, int],
        stage_channels: tuple[int, ...] = (16, 32, 32),
        blocks_per_stage: tuple[int, ...] = (2, 2, 2),
        impala_hidden_dims: tuple[int, ...] = (256,),
        normalize_images: bool = False,
    ):
        super().__init__()
        self.normalize_images = normalize_images

        height, width, in_channels = state_dim
        stages = []
        for out_channels, num_blocks in zip(stage_channels, blocks_per_stage):
            layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)]
            layers.append(nn.MaxPool2d(kernel_size=3, stride=2, padding=1))
            for _ in range(num_blocks):
                layers.append(ResidualBlock(out_channels, out_channels))

            stages.append(nn.Sequential(*layers))
            in_channels = out_channels
            height = (height + 1) // 2
            width = (width + 1) // 2

        self.stages = nn.Sequential(*stages)
        self.projection = MLP(in_channels * height * width, impala_hidden_dims)
        self.output_dim = self.projection.output_dim

    def forward(self, state):
        """Return projected features for a batch of images."""
        state = state.permute(0, 3, 1, 2)
        if state.device.type != "cpu":
            state = state.contiguous()
        if self.normalize_images:
            state = state / 255.0
        x = self.stages(state)
        return self.projection(F.relu(x).flatten(1))
