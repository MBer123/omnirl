import torch

from omnirl.algorithms.base.policy import EpsilonGreedyPolicy, policy_inference
from omnirl.networks import QuantileCriticNetwork


class Policy(EpsilonGreedyPolicy):
    """
    QR-DQN policy used for local inference.

    Args:
        obs_spec: Shape and data type of each observation field.
        action_spec: Specifications for discrete action fields.
        network_kwargs: Keyword arguments used to build the network.
        epsilon_start: Initial epsilon for epsilon-greedy exploration.
        epsilon_end: Final epsilon after decay.
        decay_steps: Number of learner updates over which epsilon decays.
        random_warmup: Whether fresh training uses random warm-up actions.
        num_quantiles: Number of quantiles.
        use_cuda_graph: Capture and replay the feedforward Q-network on CUDA.
        device: Torch device to run the network on.
    """

    def __init__(
        self,
        obs_spec: dict,
        action_spec: dict,
        network_kwargs: dict,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        decay_steps: int = 100000,
        random_warmup: bool = True,
        num_quantiles: int = 25,
        use_cuda_graph: bool = False,
        device: str = "cpu",
    ):
        # Initialize device
        self.device = torch.device("cuda:0" if device == "gpu" else "cpu")

        # Initialize online network
        network_kwargs = network_kwargs.copy()
        layer_type = network_kwargs.pop("layer_type")
        q_net = QuantileCriticNetwork(
            input_spec=obs_spec,
            action_spec=action_spec,
            layer_type=layer_type,
            num_quantiles=num_quantiles,
            network_kwargs=network_kwargs,
        )
        super().__init__(
            action_spec=action_spec,
            epsilon_start=epsilon_start,
            epsilon_end=epsilon_end,
            decay_steps=decay_steps,
            random_warmup=random_warmup,
        )

        self.q_eval = q_net.to(self.device)
        self.q_eval.eval()
        self._init_inference(self.q_eval, use_cuda_graph)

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

    @policy_inference
    def choose_action(self, observations, hidden_states=None):
        """Select greedy actions for a batch of observations."""
        quantiles, hidden_states = self._forward(observations, hidden_states)
        q_values = quantiles.mean(dim=-1)

        env_action = self._greedy_action(q_values)
        return {"env_action": env_action, "hidden_states": hidden_states}
