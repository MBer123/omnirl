import torch
import torch.nn as nn

from .core import CNN, LSTM, MLP, ImpalaCNN, ResNet


class Encoder(nn.Module):
    """
    Encode named observations and optionally fuse their concatenated features.

    Args:
        obs_spec: Shape and data type of each observation field.
        encoders: Configuration for observation encoding and feature fusion.
    """

    layer_types = {
        "MLP": MLP,
        "CNN": CNN,
        "IMPALA_CNN": ImpalaCNN,
        "IMPALA-CNN": ImpalaCNN,
        "IMPALACNN": ImpalaCNN,
        "RESNET": ResNet,
        "LSTM": LSTM,
    }

    def __init__(self, obs_spec: dict, encoders: dict):
        super().__init__()

        fusion_kwargs = encoders.copy()
        names = [name for name in encoders if name in obs_spec]
        self.feature_names = tuple(obs_spec) if len(obs_spec) == 1 else tuple(names)

        self.layers = nn.ModuleDict()
        self.fusion = None
        self.output_dim = 0
        self.recurrent = False

        for name in self.feature_names:
            config = fusion_kwargs.pop(name, None)
            shape = obs_spec[name]["shape"]
            if config is None:
                self.output_dim += shape[-1]
                continue

            kwargs = config.copy()
            layer_type = kwargs.pop("layer_type").upper()
            input_dim = shape[-1] if layer_type == "MLP" else shape

            layer = self.layer_types[layer_type](input_dim, **kwargs)
            self.layers[name] = layer
            self.output_dim += layer.output_dim

        if fusion_kwargs:
            layer_type = fusion_kwargs.pop("layer_type").upper()
            self.fusion = self.layer_types[layer_type](self.output_dim, **fusion_kwargs)
            self.recurrent = self.fusion.recurrent
            self.output_dim = self.fusion.output_dim

    def forward(self, state, hidden_states=None):
        """Return fused features and the next hidden states for recurrent fusion."""
        features = []
        for name in self.feature_names:
            value = state[name]
            if name in self.layers:
                layer = self.layers[name]
                if value.ndim == 5:
                    batch_shape = value.shape[:2]
                    value = layer(value.flatten(0, 1))
                    value = value.unflatten(0, batch_shape)
                else:
                    value = layer(value)
            features.append(value)

        combined = features[0] if len(features) == 1 else torch.cat(features, dim=-1)
        if self.recurrent:
            return self.fusion(combined, hidden_states)
        if self.fusion is not None:
            return self.fusion(combined)
        return combined
