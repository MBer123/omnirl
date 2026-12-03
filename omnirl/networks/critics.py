import torch
import torch.nn as nn

from omnirl.networks.base import Network


class ValueCriticNetwork(Network):
    """
    A simple critic network.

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
        super().__init__(state_dim, layer_type, network_kwargs)

        # Initialize the value head
        self.output = nn.Linear(self.layers.output_dim, 1)

    def _forward_head(self, features):
        """Return the value of the encoded state."""
        return self.output(features)


# ==================== Continuous Q Networks ====================


class QCriticNetwork(Network):
    """
    A simple critic network.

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

        # Initialize the Q-network head
        self.head_dim = self.layers.output_dim
        self.output = nn.Sequential(
            nn.Linear(self.head_dim + action_dim, self.head_dim),
            nn.ReLU(),
            nn.Linear(self.head_dim, self.head_dim),
            nn.ReLU(),
            nn.Linear(self.head_dim, 1),
        )

    def _forward_head(self, features):
        """Apply the Q head to the combined state and action features."""
        return self.output(features)

    def forward(self, state, action, hidden_states=None):
        """Return Q(s, a) for continuous actions and any updated recurrent state."""
        features, next_hidden_states = self._encode(state, hidden_states)
        joint_features = torch.cat([features, action], dim=-1)
        prediction = self._forward_head(joint_features)
        if next_hidden_states is not None:
            return prediction, next_hidden_states
        return prediction


class QuantileCriticNetwork(QCriticNetwork):
    """
    A simple quantile critic network.

    Args:
        state_dim: Dimension of the environment state space.
        action_dim: Dimension of the environment action space.
        layer_type: Type of feature network to use.
        num_quantiles: Number of quantiles.
        network_kwargs: Keyword arguments used to build the feature network.
    """

    def __init__(
        self,
        state_dim: int | tuple[int, ...],
        action_dim: int,
        layer_type: str,
        num_quantiles: int = 25,
        network_kwargs: dict | None = None,
    ):
        super().__init__(state_dim, action_dim, layer_type, network_kwargs)

        # Initialize the quantile head
        self.output = nn.Sequential(
            nn.Linear(self.head_dim + action_dim, self.head_dim),
            nn.ReLU(),
            nn.Linear(self.head_dim, self.head_dim),
            nn.ReLU(),
            nn.Linear(self.head_dim, num_quantiles),
        )


# ==================== Discret Q Networks ====================


class DeepQNetwork(Network):
    """
    A simple Q-network.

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

        # Initialize the Q-network head
        self.action_dim = action_dim
        self.head_dim = self.layers.output_dim
        self.output = nn.Linear(self.head_dim, self.action_dim)

    def _forward_head(self, features):
        """Return Q-values for all actions."""
        return self.output(features)


class DuelingQNetwork(DeepQNetwork):
    """
    A dueling Q-network.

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
        super().__init__(state_dim, action_dim, layer_type, network_kwargs)

        # Initialize the value and advantage heads
        self.output = nn.ModuleDict(
            {
                "V": nn.Sequential(
                    nn.Linear(self.head_dim, self.head_dim),
                    nn.ReLU(),
                    nn.Linear(self.head_dim, 1),
                ),
                "A": nn.Sequential(
                    nn.Linear(self.head_dim, self.head_dim),
                    nn.ReLU(),
                    nn.Linear(self.head_dim, self.action_dim),
                ),
            }
        )

    def _forward_head(self, features):
        """Return Q-values for all actions given the input state."""
        V = self.output["V"](features)
        A = self.output["A"](features)
        return V + A - A.mean(dim=-1, keepdim=True)


class QuantileQNetwork(DeepQNetwork):
    """
    A simple quantile Q-network.

    Args:
        state_dim: Dimension of the environment state space.
        action_dim: Dimension of the environment action space.
        layer_type: Type of feature network to use.
        num_quantiles: Number of quantiles.
        network_kwargs: Keyword arguments used to build the feature network.
    """

    def __init__(
        self,
        state_dim: int | tuple[int, ...],
        action_dim: int,
        layer_type: str,
        num_quantiles: int = 25,
        network_kwargs: dict | None = None,
    ):
        super().__init__(state_dim, action_dim, layer_type, network_kwargs)

        # Initialize the quantile head
        self.num_quantiles = num_quantiles
        self.output = nn.Linear(self.head_dim, action_dim * num_quantiles)

    def _forward_head(self, features):
        """Return quantile values for all actions given the input state."""
        x = self.output(features)
        return x.view(-1, self.action_dim, self.num_quantiles)


class CategoricalQNetwork(DeepQNetwork):
    """
    A simple categorical Q-network.

    Args:
        state_dim: Dimension of the environment state space.
        action_dim: Dimension of the environment action space.
        layer_type: Type of feature network to use.
        num_atoms: Number of atoms for C51.
        network_kwargs: Keyword arguments used to build the feature network.
    """

    def __init__(
        self,
        state_dim: int | tuple[int, ...],
        action_dim: int,
        layer_type: str,
        num_atoms: int = 51,
        network_kwargs: dict | None = None,
    ):
        super().__init__(state_dim, action_dim, layer_type, network_kwargs)

        # Initialize the distributional Q-network head
        self.num_atoms = num_atoms
        self.output = nn.Linear(self.head_dim, action_dim * num_atoms)

    def _forward_head(self, features):
        """Return Q-logits for all actions given the input state."""
        x = self.output(features)
        return x.view(-1, self.action_dim, self.num_atoms)
