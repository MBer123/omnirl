import numpy as np
import torch

from omnirl.algorithms.base.policy import EpsilonGreedyPolicy
from omnirl.networks import QuantileQNetwork


class Policy(EpsilonGreedyPolicy):
    """
    QR-DQN policy used for local inference.

    Args:
        state_dim: Dimension of the environment state space.
        action_dim: Dimension of the environment action space.
        is_continuous: Whether the action space is continuous.
        action_low: Lower bounds of the continuous action space.
        action_high: Upper bounds of the continuous action space.
        network_kwargs: Keyword arguments used to build the Q-network.
        epsilon_start: Initial epsilon for epsilon-greedy exploration.
        epsilon_end: Final epsilon after decay.
        decay_steps: Number of learner updates over which epsilon decays.
        random_warmup: Whether fresh training uses random warm-up actions.
        num_quantiles: Number of quantiles used by the value distribution.
        device: Torch device to run the network on.
    """

    def __init__(
        self,
        state_dim: int | tuple[int, ...],
        action_dim: int,
        is_continuous: bool = False,
        action_low: np.ndarray | None = None,
        action_high: np.ndarray | None = None,
        network_kwargs: dict | None = None,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        decay_steps: int = 100000,
        random_warmup: bool = True,
        num_quantiles: int = 25,
        device: str = "cpu",
    ):
        # Initialize device
        self.device = torch.device("cuda:0" if device == "gpu" else "cpu")

        # Initialize online network
        network_kwargs = dict(network_kwargs or {})
        layer_type = network_kwargs.pop("layer_type")
        q_net = QuantileQNetwork(
            state_dim=state_dim,
            action_dim=action_dim,
            layer_type=layer_type,
            num_quantiles=num_quantiles,
            network_kwargs=network_kwargs,
        )
        super().__init__(
            action_dim=action_dim,
            epsilon_start=epsilon_start,
            epsilon_end=epsilon_end,
            decay_steps=decay_steps,
            random_warmup=random_warmup,
            recurrent=q_net.recurrent,
        )

        self.q_eval = q_net.to(self.device)
        self.q_eval.eval()

    def reset_hidden_states(self, states, rows=None):
        """Reset the Q-network's hidden states for all or selected batch entries."""
        return self.q_eval.reset_hidden_states(states, rows=rows)

    def set_weights(self, weights, version=None):
        """Load external network weights into the online Q-network."""
        self.q_eval.load_state_dict(weights)
        if version is not None:
            self.version = version
            new_epsilon = self.epsilon_start * self.epsilon_decay**self.version
            self.epsilon = max(self.epsilon_end, new_epsilon)

    @torch.no_grad()
    def choose_action(self, observations, hidden_states=None):
        """Select greedy actions for a batch of observations."""
        observations = np.asarray(observations, dtype=np.float32)
        state = torch.as_tensor(observations, device=self.device)

        if self.recurrent:
            quantiles, hidden_states = self.q_eval(state, hidden_states)
        else:
            quantiles = self.q_eval(state)
        q_values = quantiles.mean(dim=-1)

        action = torch.argmax(q_values, dim=-1)
        return {"env_action": action.cpu().numpy(), "hidden_states": hidden_states}
