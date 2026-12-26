import math

import torch
import torch.nn as nn

from omnirl.networks.base import Network


class StochasticActorNetwork(Network):
    """
    A simple actor network.

    Args:
        input_spec: Observation specification or encoded feature dimension.
        action_spec: Specifications for discrete and continuous action fields.
        layer_type: Type of feature network to use.
        network_kwargs: Keyword arguments used to build the feature network.
        log_std_min: Minimum value for log standard deviation.
        log_std_max: Maximum value for log standard deviation.
    """

    def __init__(
        self,
        input_spec: dict | int,
        action_spec: dict,
        layer_type: str,
        network_kwargs: dict,
        log_std_min: float = -20.0,
        log_std_max: float = 2.0,
    ):
        super().__init__(input_spec, layer_type, network_kwargs)

        # Initialize network configuration
        self.action_spec = action_spec
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

        # Initialize the actor head based on the action type
        head_dim = self.layers.output_dim
        self.heads = nn.ModuleDict()
        for name, spec in action_spec.items():
            head = nn.ModuleDict()
            if spec["type"] == "discrete":
                head["logits"] = nn.Linear(head_dim, spec["n"])
            else:
                action_dim = math.prod(spec["shape"])
                head["mean"] = nn.Linear(head_dim, action_dim)
                head["log_std"] = nn.Linear(head_dim, action_dim)
            self.heads[name] = head

    def _forward_head(self, features):
        """Return logits or Gaussian parameters keyed by action name."""
        output = {}
        for name, head in self.heads.items():
            spec = self.action_spec[name]
            if spec["type"] == "discrete":
                output[name] = {"logits": head["logits"](features)}
            else:
                action_mean = head["mean"](features)
                action_log_std = head["log_std"](features)
                if len(spec["shape"]) != 1:
                    shape = features.shape[:-1] + spec["shape"]
                    action_mean = action_mean.reshape(shape)
                    action_log_std = action_log_std.reshape(shape)
                action_log_std = torch.clamp(
                    action_log_std,
                    min=self.log_std_min,
                    max=self.log_std_max,
                )
                output[name] = {"mean": action_mean, "log_std": action_log_std}
        return output


class DeterministicActorNetwork(Network):
    """
    A simple actor network.

    Args:
        input_spec: Observation specification or encoded feature dimension.
        action_spec: Specifications for continuous action fields.
        layer_type: Type of feature network to use.
        network_kwargs: Keyword arguments used to build the feature network.
    """

    def __init__(
        self,
        input_spec: dict | int,
        action_spec: dict,
        layer_type: str,
        network_kwargs: dict,
    ):
        super().__init__(input_spec, layer_type, network_kwargs)

        self.action_spec = action_spec

        # Initialize action heads
        head_dim = self.layers.output_dim
        self.heads = nn.ModuleDict()
        for name, spec in action_spec.items():
            action_dim = math.prod(spec["shape"])
            self.heads[name] = nn.Linear(head_dim, action_dim)

    def _forward_head(self, features):
        """Return normalized deterministic actions keyed by action name."""
        output = {}
        for name, head in self.heads.items():
            shape = self.action_spec[name]["shape"]
            action = torch.tanh(head(features))
            if len(shape) != 1:
                action = action.reshape(features.shape[:-1] + shape)
            output[name] = action
        return output
