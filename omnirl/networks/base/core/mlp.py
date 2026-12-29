import math
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


class NoisyLinear(nn.Linear):
    """
    Linear layer with learnable scales and factorized Gaussian noise.

    Args:
        in_features: Number of input features.
        out_features: Number of output features.
        sigma0: Initial noise scale before normalization.
    """

    def __init__(self, in_features: int, out_features: int, sigma0: float = 0.5):
        super().__init__(in_features, out_features)

        weight_scale = sigma0 / math.sqrt(in_features)
        bias_scale = sigma0 / math.sqrt(out_features)
        self.weight_sigma = nn.Parameter(torch.full_like(self.weight, weight_scale))
        self.bias_sigma = nn.Parameter(torch.full_like(self.bias, bias_scale))

        noise = torch.zeros(in_features + out_features)
        self.register_buffer("noise", noise, persistent=False)

    def reset_noise(self):
        """Resample Gaussian noise in place."""
        self.noise.normal_()

    def forward(self, x):
        """Share one noise realization across all rows of the input."""
        noise = self.noise.sign() * self.noise.abs().sqrt()
        inputs, outputs = noise.split((self.in_features, self.out_features))

        weight = self.weight + self.weight_sigma * torch.outer(outputs, inputs)
        bias = self.bias + self.bias_sigma * outputs
        return F.linear(x, weight, bias)


class MLP(nn.Sequential):
    """
    A simple multi-layer perceptron.

    Args:
        input_dim: Dimension of the input features.
        mlp_hidden_dims: Hidden sizes of MLP layers.
        linear_layer: Callable that builds each hidden linear layer.
    """

    recurrent = False

    def __init__(
        self,
        input_dim: int,
        mlp_hidden_dims: tuple[int, ...] = (256, 256),
        linear_layer: Callable = nn.Linear,
    ):
        layers = []
        in_dim = input_dim
        for out_dim in mlp_hidden_dims:
            layers.append(linear_layer(in_dim, out_dim))
            layers.append(nn.ReLU())
            in_dim = out_dim

        super().__init__(*layers)
        self.output_dim = mlp_hidden_dims[-1]
