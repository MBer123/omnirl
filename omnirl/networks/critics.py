import math
from functools import partial

import torch
import torch.nn as nn

from omnirl.networks.base import Network
from omnirl.networks.base.core.mlp import NoisyLinear


class ValueCriticNetwork(Network):
    """
    A simple critic network.

    Args:
        input_spec: Observation specification or encoded feature dimension.
        network_kwargs: Keyword arguments used to build the network.
    """

    def __init__(self, input_spec: dict | int, network_kwargs: dict):
        super().__init__(input_spec, network_kwargs)

        # Initialize the value head
        self.output = nn.Linear(self.layers.output_dim, 1)

    def _forward_head(self, features):
        """Return the value of the encoded state."""
        return self.output(features)


class QCriticNetwork(Network):
    """
    Predict Q-values for all discrete combinations given the continuous actions.

    Args:
        input_spec: Observation specification or encoded feature dimension.
        action_spec: Specifications for discrete and continuous action fields.
        network_kwargs: Keyword arguments used to build the network.
    """

    def __init__(self, input_spec: dict | int, action_spec: dict, network_kwargs: dict):
        self.continuous_fields = {}
        self.continuous_dim = 0
        self.discrete_dim = 1
        for name, spec in action_spec.items():
            if spec["type"] == "continuous":
                self.continuous_fields[name] = len(spec["shape"])
                self.continuous_dim += math.prod(spec["shape"])
            else:
                self.discrete_dim *= spec["n"]

        super().__init__(input_spec, network_kwargs)
        self.action_spec = action_spec

        # Initialize the Q-network head
        self.head_dim = self.layers.output_dim
        self.output = self._build_output()

    def _build_layers(self, input_dim, layer_type, layer_kwargs):
        """Include continuous actions in the critic's input width."""
        if self.continuous_dim:
            input_dim += self.continuous_dim
        return super()._build_layers(input_dim, layer_type, layer_kwargs)

    def _build_output(self):
        """Initialize the Q-network head."""
        return nn.Linear(self.head_dim, self.discrete_dim)

    def _forward_head(self, features):
        """Return Q-values along the joint discrete action axis."""
        return self.output(features)

    def forward(self, state, hidden_states=None, action=None):
        """Condition on continuous fields in action specification order."""
        state, hidden_states = self._encode(state, hidden_states)
        if not self.continuous_dim:
            return self._predict(state, hidden_states)

        inputs = [state]
        for name, ndim in self.continuous_fields.items():
            value = action[name]
            value = value.flatten(-ndim) if ndim else value.unsqueeze(-1)
            if self.recurrent and state.ndim == 2 and value.ndim == 3:
                value = value[:, -1]
            inputs.append(value)

        joint_features = torch.cat(inputs, dim=-1)
        return self._predict(joint_features, hidden_states)


class QuantileCriticNetwork(QCriticNetwork):
    """
    Predict return quantiles for each joint action.

    Args:
        input_spec: Observation specification or encoded feature dimension.
        action_spec: Specifications for discrete and continuous action fields.
        network_kwargs: Keyword arguments used to build the network.
    """

    def __init__(self, input_spec: dict | int, action_spec: dict, network_kwargs: dict):
        network_kwargs = network_kwargs.copy()
        self.num_quantiles = network_kwargs.pop("num_quantiles", 25)
        super().__init__(input_spec, action_spec, network_kwargs)

    def _build_output(self):
        """Initialize the quantile critic head."""
        return nn.Linear(self.head_dim, self.discrete_dim * self.num_quantiles)

    def _forward_head(self, features):
        """Keep the action axis even for purely continuous actions."""
        x = self.output(features)
        return x.unflatten(-1, (self.discrete_dim, self.num_quantiles))

    def q_values(self, output):
        """Return the mean of the quantiles for each joint action."""
        return output.mean(dim=-1)


class RainbowQNetwork(QCriticNetwork):
    """
    Predict scalar Q-values or C51 logits with optional dueling heads and noise.

    Args:
        input_spec: Observation specification or encoded feature dimension.
        action_spec: Specifications for discrete action fields.
        network_kwargs: Keyword arguments used to build the network.
    """

    def __init__(self, input_spec: dict | int, action_spec: dict, network_kwargs: dict):
        network_kwargs = network_kwargs.copy()
        self.dueling = network_kwargs.pop("dueling", False)
        self.noisy_net = network_kwargs.pop("noisy_net", False)
        sigma0 = network_kwargs.pop("sigma0", 0.5)

        self.linear_layer = nn.Linear
        if self.noisy_net:
            self.linear_layer = partial(NoisyLinear, sigma0=sigma0)
            if network_kwargs["layer_type"].upper() == "MLP":
                network_kwargs["linear_layer"] = self.linear_layer

        self.num_atoms = network_kwargs.pop("num_atoms", 1)
        self.v_min = network_kwargs.pop("v_min", -100)
        self.v_max = network_kwargs.pop("v_max", 100)
        super().__init__(input_spec, action_spec, network_kwargs)

        if self.num_atoms > 1:
            support = torch.linspace(self.v_min, self.v_max, self.num_atoms)
            self.register_buffer("support", support, persistent=False)

    def reset_noise(self):
        """Resample noise for all noisy layers."""
        for layer in self.modules():
            if isinstance(layer, NoisyLinear):
                layer.reset_noise()

    def _build_output(self):
        """Initialize a single output or separate value and advantage heads."""
        output_dim = self.discrete_dim * self.num_atoms
        if not self.dueling:
            return self.linear_layer(self.head_dim, output_dim)

        def build_head(width):
            hidden = self.linear_layer(self.head_dim, self.head_dim)
            output = self.linear_layer(self.head_dim, width)
            return nn.Sequential(hidden, nn.ReLU(), output)

        heads = {"V": build_head(self.num_atoms), "A": build_head(output_dim)}
        return nn.ModuleDict(heads)

    def _forward_head(self, features):
        """Center advantages across actions independently for each atom."""
        shape = (self.discrete_dim, self.num_atoms)
        if self.dueling:
            V = self.output["V"](features)
            A = self.output["A"](features)

            V = V.unsqueeze(-2)
            A = A.unflatten(-1, shape)
            output = V + A - A.mean(dim=-2, keepdim=True)
        else:
            output = self.output(features)
            output = output.unflatten(-1, shape)

        return output.squeeze(-1)

    def q_values(self, output):
        """Return the expected value of each joint action."""
        if self.num_atoms == 1:
            return output
        probabilities = output.softmax(dim=-1)
        return (probabilities * self.support).sum(dim=-1)
