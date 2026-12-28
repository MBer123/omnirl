import torch
import torch.nn as nn
import torch.nn.functional as F

from .mlp import MLP


def _prepare_images(state, normalize):
    """Convert batched HWC images for convolution and optionally scale pixels."""
    state = state.permute(0, 3, 1, 2)
    if state.device.type != "cpu":
        state = state.contiguous()
    return state / 255.0 if normalize else state


class ResidualBlock(nn.Module):
    """
    A two-convolution residual block with optional spatial downsampling.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        stride: Stride for the first convolution and shortcut projection.
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        if stride == 1 and in_channels == out_channels:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Conv2d(in_channels, out_channels, 1, stride=stride)

    def forward(self, x):
        """Return the residual block output."""
        residual = self.shortcut(x)
        x = self.conv1(F.relu(x))
        x = self.conv2(F.relu(x))
        return x + residual


class CNN(nn.Module):
    """
    A simple convolutional neural network.

    Args:
        state_dim: HWC observation shape.
        conv_layers: CNN layer configurations.
        conv_hidden_dims: Hidden sizes of fully-connected layers after CNN trunk.
        normalize_images: Divide raw pixel values in [0, 255] by 255.
    """

    recurrent = False

    def __init__(
        self,
        state_dim: tuple[int, int, int],
        conv_layers: tuple[tuple[int, ...], ...] = ((32, 8, 4, 0),),
        conv_hidden_dims: tuple[int, ...] = (256,),
        normalize_images: bool = False,
    ):
        super().__init__()
        self.normalize_images = normalize_images
        H, W, C = state_dim

        layers = []
        in_channels = C
        for out_channels, kernel_size, stride, padding in conv_layers:
            conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
            layers.extend((conv, nn.ReLU()))
            in_channels = out_channels

        self.layers = nn.Sequential(*layers)
        with torch.no_grad():
            dummy = torch.zeros(1, C, H, W)
            flatten = self.layers(dummy).numel()

        self.projection = MLP(flatten, conv_hidden_dims)
        self.output_dim = self.projection.output_dim

    def forward(self, state):
        """Return flattened CNN features."""
        state = _prepare_images(state, self.normalize_images)
        x = self.layers(state).flatten(1)
        return self.projection(x)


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
        state = _prepare_images(state, self.normalize_images)
        x = self.stages(state)
        return self.projection(F.relu(x).flatten(1))


class ResNet(nn.Module):
    """
    A residual image encoder with global average pooling.

    Args:
        state_dim: HWC observation shape.
        stem_channels: Number of channels produced by the input stem.
        stage_channels: Output channels for each convolutional stage.
        blocks_per_stage: Number of residual blocks in each stage.
        resnet_hidden_dims: Hidden sizes after global average pooling.
        normalize_images: Divide raw pixel values in [0, 255] by 255.
    """

    recurrent = False

    def __init__(
        self,
        state_dim: tuple[int, int, int],
        stem_channels: int = 64,
        stage_channels: tuple[int, ...] = (64, 128, 256, 512),
        blocks_per_stage: tuple[int, ...] = (2, 2, 2, 2),
        resnet_hidden_dims: tuple[int, ...] = (512,),
        normalize_images: bool = False,
    ):
        super().__init__()
        self.normalize_images = normalize_images

        _, _, in_channels = state_dim
        conv = nn.Conv2d(in_channels, stem_channels, 7, stride=2, padding=3)
        pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.stem = nn.Sequential(conv, nn.ReLU(), pool)

        stages = []
        in_channels = stem_channels
        stage_zip = zip(stage_channels, blocks_per_stage, strict=True)
        for stage_index, (out_channels, num_blocks) in enumerate(stage_zip):
            stride = 1 if stage_index == 0 else 2
            blocks = [ResidualBlock(in_channels, out_channels, stride=stride)]
            for _ in range(1, num_blocks):
                blocks.append(ResidualBlock(out_channels, out_channels))

            stages.append(nn.Sequential(*blocks))
            in_channels = out_channels

        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.projection = MLP(in_channels, resnet_hidden_dims)
        self.output_dim = self.projection.output_dim

    def forward(self, state):
        """Return projected residual image features."""
        state = _prepare_images(state, self.normalize_images)
        x = self.stem(state)
        x = self.stages(x)
        x = self.pool(F.relu(x)).flatten(1)
        return self.projection(x)
