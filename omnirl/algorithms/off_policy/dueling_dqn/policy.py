from omnirl.algorithms.base.policy import DQNPolicy
from omnirl.networks import DuelingQNetwork


class Policy(DQNPolicy):
    """
    Dueling DQN policy used for local inference.

    Args:
        obs_spec: Shape and data type of each observation field.
        action_spec: Specifications for discrete action fields.
        network_kwargs: Keyword arguments used to build the network.
        epsilon_start: Initial epsilon for epsilon-greedy exploration.
        epsilon_end: Final epsilon after decay.
        decay_steps: Number of learner updates over which epsilon decays.
        random_warmup: Whether fresh training uses random warm-up actions.
        use_cuda_graph: Capture and replay the feedforward network on CUDA.
        device: Torch device to run the networks on.
    """

    network_type = DuelingQNetwork
