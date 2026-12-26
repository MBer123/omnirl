import math

import torch
import torch.nn as nn

from omnirl.networks.base import Network


class ValueCriticNetwork(Network):
    """
    A simple critic network.

    Args:
        input_spec: Observation specification or encoded feature dimension.
        layer_type: Type of feature network to use.
        network_kwargs: Keyword arguments used to build the feature network.
    """

    def __init__(
        self,
        input_spec: dict | int,
        layer_type: str,
        network_kwargs: dict,
    ):
        super().__init__(input_spec, layer_type, network_kwargs)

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
        self.continuous_fields = {}
        self.continuous_dim = 0
        self.discrete_dim = 1
        for name, spec in action_spec.items():
            if spec["type"] == "continuous":
                self.continuous_fields[name] = len(spec["shape"])
                self.continuous_dim += math.prod(spec["shape"])
            else:
                self.discrete_dim *= spec["n"]

        super().__init__(input_spec, layer_type, network_kwargs)
        self.action_spec = action_spec

        # Initialize the Q-network head
        self.head_dim = self.layers.output_dim
        self.output = self._build_output()

    def _build_layers(self, input_dim, layer_type, network_kwargs):
        """Include continuous actions in the critic's input width."""
        if self.continuous_dim:
            input_dim += self.continuous_dim
        return super()._build_layers(input_dim, layer_type, network_kwargs)

    def _build_output(self):
        """Initialize the Q-network head."""
        return nn.Linear(self.head_dim, self.discrete_dim)

    def _forward_head(self, features):
        """Return Q-values along the joint discrete action axis."""
        return self.output(features)

    def forward(self, state, hidden_states=None, *, action=None):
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
        layer_type: Type of feature network to use.
        network_kwargs: Keyword arguments used to build the feature network.
        num_quantiles: Number of quantiles.
    """

    def __init__(
        self,
        input_spec: dict | int,
        action_spec: dict,
        layer_type: str,
        network_kwargs: dict,
        num_quantiles: int = 25,
    ):
        self.num_quantiles = num_quantiles
        super().__init__(input_spec, action_spec, layer_type, network_kwargs)

    def _build_output(self):
        """Initialize the quantile critic head."""
        return nn.Linear(self.head_dim, self.discrete_dim * self.num_quantiles)

    def _forward_head(self, features):
        """Keep the action axis even for purely continuous actions."""
        x = self.output(features)
        return x.unflatten(-1, (self.discrete_dim, self.num_quantiles))


class DuelingQNetwork(QCriticNetwork):
    """
    A dueling Q-network.

    Args:
        input_spec: Observation specification or encoded feature dimension.
        action_spec: Specifications for discrete action fields.
        layer_type: Type of feature network to use.
        network_kwargs: Keyword arguments used to build the feature network.
    """

    def _build_output(self):
        """Initialize the value and advantage heads."""
        state_value = nn.Sequential(
            nn.Linear(self.head_dim, self.head_dim),
            nn.ReLU(),
            nn.Linear(self.head_dim, 1),
        )
        advantage = nn.Sequential(
            nn.Linear(self.head_dim, self.head_dim),
            nn.ReLU(),
            nn.Linear(self.head_dim, self.discrete_dim),
        )
        return nn.ModuleDict({"V": state_value, "A": advantage})

    def _forward_head(self, features):
        """Return Q-values for all actions given the input state."""
        V = self.output["V"](features)
        A = self.output["A"](features)
        return V + A - A.mean(dim=-1, keepdim=True)


class CategoricalQNetwork(QCriticNetwork):
    """
    A simple categorical Q-network.

    Args:
        input_spec: Observation specification or encoded feature dimension.
        action_spec: Specifications for discrete action fields.
        layer_type: Type of feature network to use.
        network_kwargs: Keyword arguments used to build the feature network.
        num_atoms: Number of atoms for C51.
    """

    def __init__(
        self,
        input_spec: dict | int,
        action_spec: dict,
        layer_type: str,
        network_kwargs: dict,
        num_atoms: int = 51,
    ):
        self.num_atoms = num_atoms
        super().__init__(input_spec, action_spec, layer_type, network_kwargs)

    def _build_output(self):
        """Initialize the distributional Q-network head."""
        return nn.Linear(self.head_dim, self.discrete_dim * self.num_atoms)

    def _forward_head(self, features):
        """Return Q-logits for all actions given the input state."""
        x = self.output(features)
        return x.unflatten(-1, (self.discrete_dim, self.num_atoms))
