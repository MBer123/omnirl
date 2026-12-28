from collections.abc import Callable
from typing import Any

import ray
import torch

from omnirl.utils import set_global_seed


@ray.remote
class Evaluator:
    """
    Generic distributed evaluation worker.

    Args:
        policy_builder: Callable that builds a policy on the given device.
        evaluation_builder: Callable that builds the evaluation loop in this worker.
        num_episodes_per_env: Number of episodes per environment during evaluation.
        device: Torch device to run the networks on.
        seed: Random seed used to ensure consistent results across runs.
    """

    def __init__(
        self,
        policy_builder: Callable[..., Any],
        evaluation_builder: Callable[[], Any],
        num_episodes_per_env: int = 1,
        device: str = "cpu",
        seed: int | None = None,
    ):
        # Limit PyTorch CPU threads
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)

        # Initialize random seed
        if seed is not None:
            set_global_seed(seed)

        # Initialize policy and evaluation loop
        self.policy = policy_builder(device=device)
        self.evaluation = evaluation_builder()
        self.num_episodes_per_env = num_episodes_per_env

    def evaluate(self, weights, version):
        """Evaluate the current policy through the injected evaluation loop."""
        self.policy.set_weights(weights, version)
        result = self.evaluation.run(self.policy, self.num_episodes_per_env)
        return {"version": version, **result}
