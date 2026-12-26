from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from omnirl.utils import tree_map

from .encoder import Encoder


class Network(nn.Module, ABC):
    """
    An observation encoder followed by an actor or critic head.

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
        super().__init__()
        network_kwargs = network_kwargs.copy()
        encoders = network_kwargs.pop("encoders", None)
        layer_type = layer_type.upper()

        self.encoder = None
        self.input_name = None

        if isinstance(input_spec, int):
            input_dim = input_spec
        elif encoders:
            self.encoder = Encoder(input_spec, encoders)
            input_dim = self.encoder.output_dim
        else:
            (self.input_name,) = input_spec
            shape = input_spec[self.input_name]["shape"]
            layer = Encoder.layer_types[layer_type]
            input_dim = shape[-1] if layer_type == "MLP" or layer.recurrent else shape

        self.layers = self._build_layers(input_dim, layer_type, network_kwargs)
        encoder_recurrent = self.encoder is not None and self.encoder.recurrent
        self.recurrent = self.layers.recurrent or encoder_recurrent

    def _build_layers(self, input_dim, layer_type, network_kwargs):
        """Build the feature network for the encoded observations."""
        return Encoder.layer_types[layer_type](input_dim, **network_kwargs)

    @staticmethod
    def reset_hidden_states(hidden_states, rows=None):
        """Reset all hidden states or selected rows along the batch axis (dim 1)."""
        if rows is None:
            return tree_map(torch.zeros_like, hidden_states)

        def replace_rows(state):
            updated = state.clone()
            updated[:, rows] = 0
            return updated

        return tree_map(replace_rows, hidden_states)

    def _encode(self, state, hidden_states=None):
        """Encode observations or extract the single input field."""
        if self.encoder is not None:
            if self.encoder.recurrent:
                return self.encoder(state, hidden_states)
            state = self.encoder(state)
        elif self.input_name is not None:
            state = state[self.input_name]
        return state, hidden_states

    @abstractmethod
    def _forward_head(self, features):
        """Compute the network prediction from the features passed to the head."""
        raise NotImplementedError

    def _predict(self, state, hidden_states):
        """Apply the feature layers and output head to the prepared input."""
        layers = self.layers
        if layers.recurrent:
            features, hidden_states = layers(state, hidden_states)
        else:
            features = layers(state)

        output = self._forward_head(features)
        return (output, hidden_states) if self.recurrent else output

    def forward(self, state, hidden_states=None):
        """Return the prediction and the next hidden states for recurrent networks."""
        state, hidden_states = self._encode(state, hidden_states)
        return self._predict(state, hidden_states)
