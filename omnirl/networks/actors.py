import torch
import torch.nn as nn

from omnirl.networks.base import Network


class StochasticActorNetwork(Network):
    """
    A simple actor network.

    Args:
        state_dim: Dimension of the environment state space.
        action_dim: Dimension of the environment action space.
        layer_type: Type of feature network to use.
        is_continuous: Whether the action space is continuous.
        log_std_min: Minimum value for log standard deviation.
        log_std_max: Maximum value for log standard deviation.
        network_kwargs: Keyword arguments used to build the feature network.
    """

    def __init__(
        self,
        state_dim: int | tuple[int, ...],
        action_dim: int,
        layer_type: str,
        is_continuous: bool = False,
        log_std_min: float = -20.0,
        log_std_max: float = 2.0,
        network_kwargs: dict | None = None,
    ):
        super().__init__(state_dim, layer_type, network_kwargs)

        # Initialize network configuration
        self.is_continuous = is_continuous
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

        # Initialize the actor head based on the action type
        head_dim = self.layers.output_dim
        if self.is_continuous:
            self.action_mean = nn.Linear(head_dim, action_dim)
            self.action_log_std = nn.Linear(head_dim, action_dim)
        else:
            self.action_logits = nn.Linear(head_dim, action_dim)

    def _forward_head(self, features):
        """Return mean and log_std for continuous action, logits for discrete action."""
        if self.is_continuous:
            action_mean = self.action_mean(features)
            action_log_std = self.action_log_std(features)
            action_log_std = torch.clamp(
                action_log_std,
                min=self.log_std_min,
                max=self.log_std_max,
            )
            return action_mean, action_log_std

        return self.action_logits(features)


class DeterministicActorNetwork(Network):
    """
    A simple actor network.

    Args:
        state_dim: Dimension of the environment state space.
        action_dim: Dimension of the environment action space.
        layer_type: Type of feature network to use.
        network_kwargs: Keyword arguments used to build the feature network.
    """

    def __init__(
        self,
        state_dim: int | tuple[int, ...],
        action_dim: int,
        layer_type: str,
        network_kwargs: dict | None = None,
    ):
        super().__init__(state_dim, layer_type, network_kwargs)

        # Initialize the actor head
        head_dim = self.layers.output_dim
        self.output = nn.Linear(head_dim, action_dim)

    def _forward_head(self, features):
        """Return deterministic action."""
        return torch.tanh(self.output(features))
