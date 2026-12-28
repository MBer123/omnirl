import torch

from omnirl.algorithms.base.policy import DQNPolicy, policy_inference
from omnirl.networks import CategoricalQNetwork


class Policy(DQNPolicy):
    """
    C51 policy used for local inference.

    Args:
        obs_spec: Shape and data type of each observation field.
        action_spec: Specifications for discrete action fields.
        network_kwargs: Keyword arguments used to build the network.
        epsilon_start: Initial epsilon for epsilon-greedy exploration.
        epsilon_end: Final epsilon after decay.
        decay_steps: Number of learner updates over which epsilon decays.
        random_warmup: Whether fresh training uses random warm-up actions.
        num_atoms: Number of atoms for C51.
        v_min: Minimum support value.
        v_max: Maximum support value.
        use_cuda_graph: Capture and replay the feedforward network on CUDA.
        device: Torch device to run the networks on.
    """

    network_type = CategoricalQNetwork

    def __init__(
        self,
        obs_spec: dict,
        action_spec: dict,
        network_kwargs: dict,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        decay_steps: int = 100000,
        random_warmup: bool = True,
        num_atoms: int = 51,
        v_min: float = -100,
        v_max: float = 100,
        use_cuda_graph: bool = False,
        device: str = "cpu",
    ):
        network_kwargs = {**network_kwargs, "num_atoms": num_atoms}
        super().__init__(
            obs_spec=obs_spec,
            action_spec=action_spec,
            network_kwargs=network_kwargs,
            epsilon_start=epsilon_start,
            epsilon_end=epsilon_end,
            decay_steps=decay_steps,
            random_warmup=random_warmup,
            use_cuda_graph=use_cuda_graph,
            device=device,
        )
        self.support = torch.linspace(v_min, v_max, num_atoms, device=self.device)

    @policy_inference
    def choose_action(self, observations, hidden_states=None):
        """Select greedy actions for a batch of observations."""
        q_logits, hidden_states = self._forward(observations, hidden_states)
        q_probabilities = torch.softmax(q_logits, dim=-1)
        q_values = (q_probabilities * self.support.view(1, 1, -1)).sum(dim=-1)

        env_action = self._greedy_action(q_values)
        return {"env_action": env_action, "hidden_states": hidden_states}
