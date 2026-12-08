import torch
import torch.nn as nn


class LSTM(nn.Module):
    """
    Encode a batch of vector observations or observation sequences.

    Args:
        input_dim: Number of features in one observation.
        lstm_hidden_dim: Number of hidden features per LSTM layer.
        lstm_num_layers: Number of stacked LSTM layers.
    """

    def __init__(
        self,
        input_dim: int,
        lstm_hidden_dim: int = 256,
        lstm_num_layers: int = 1,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=lstm_hidden_dim,
            num_layers=lstm_num_layers,
            batch_first=True,
        )
        self.output_dim = lstm_hidden_dim

    def reset_hidden_states(self, hidden_states):
        """Return zero tensors matching the supplied hidden and cell states."""
        hidden, cell = hidden_states
        return torch.zeros_like(hidden), torch.zeros_like(cell)

    def forward(self, state, hidden_states=None):
        """Return the last step's features and updated (hidden, cell) states."""
        if state.ndim == 2:
            state = state.unsqueeze(1)

        features, next_hidden_states = self.lstm(state, hidden_states)
        return features[:, -1], next_hidden_states
