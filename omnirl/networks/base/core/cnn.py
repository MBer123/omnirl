import torch
import torch.nn as nn

from .mlp import MLP


class CNN(nn.Sequential):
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
            layers.append(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=padding,
                )
            )
            layers.append(nn.ReLU())
            in_channels = out_channels

        self.layers = nn.Sequential(*layers)
        with torch.no_grad():
            dummy = torch.zeros(1, C, H, W)
            x = self.layers(dummy)
            flatten = x.view(1, -1).size(1)

        self.projection = MLP(flatten, conv_hidden_dims)
        self.output_dim = self.projection.output_dim

    def forward(self, state):
        """Return flattened CNN features."""
        state = state.permute(0, 3, 1, 2)
        if state.device.type != "cpu":
            state = state.contiguous()
        if self.normalize_images:
            state = state / 255.0
        x = self.layers(state).flatten(1)
        return self.projection(x)
