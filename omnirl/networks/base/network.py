from abc import ABC, abstractmethod

import torch.nn as nn

from omnirl.utils import tree_map

from .core import CNN, LSTM, MLP, ImpalaCNN, ResNet


class Network(nn.Module, ABC):
    """
    An observation encoder followed by an actor or critic head.

    Args:
        state_dim: Dimension of the environment state space.
        layer_type: Type of feature network to use.
        network_kwargs: Keyword arguments used to build the feature network.
    """

    def __init__(
        self,
        state_dim: int | tuple[int, ...],
        layer_type: str,
        network_kwargs: dict | None = None,
    ):
        super().__init__()
        network_kwargs = dict(network_kwargs or {})
        layer_type = layer_type.upper()
        self.recurrent = False

        if layer_type == "MLP":
            self.layers = MLP(state_dim, **network_kwargs)
        elif layer_type == "CNN":
            self.layers = CNN(state_dim, **network_kwargs)
        elif layer_type in {"IMPALA_CNN", "IMPALA-CNN", "IMPALACNN"}:
            self.layers = ImpalaCNN(state_dim, **network_kwargs)
        elif layer_type == "RESNET":
            self.layers = ResNet(state_dim, **network_kwargs)
        elif layer_type == "LSTM":
            if isinstance(state_dim, tuple):
                _, state_dim = state_dim
            self.layers = LSTM(state_dim, **network_kwargs)
            self.recurrent = True
        else:
            raise ValueError(f"Unsupported layer type: {layer_type}")

    def reset_hidden_states(self, hidden_states, rows=None):
        """Reset all hidden states or selected rows along the batch axis (dim 1)."""
        if rows is None:
            return self.layers.reset_hidden_states(hidden_states)

        selected = tree_map(lambda state: state[:, rows], hidden_states)
        initial = self.layers.reset_hidden_states(selected)

        def replace_rows(state, value):
            updated = state.clone()
            updated[:, rows] = value
            return updated

        return tree_map(replace_rows, hidden_states, initial)

    def _encode(self, state, hidden_states=None):
        if self.recurrent:
            return self.layers(state, hidden_states)
        return self.layers(state), None

    @abstractmethod
    def _forward_head(self, features):
        """Compute the network prediction from the features passed to the head."""
        raise NotImplementedError

    def forward(self, state, hidden_states=None):
        """Return the prediction, paired with the next (h, c) for LSTM encoders."""
        features, next_hidden_states = self._encode(state, hidden_states)
        output = self._forward_head(features)
        if next_hidden_states is None:
            return output
        return output, next_hidden_states
