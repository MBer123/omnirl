from collections.abc import Callable
from typing import Any

import ray
import torch

from omnirl.utils.seed import set_global_seed


@ray.remote
class Evaluator:
    """
    Generic distributed evaluation worker.

    Args:
        env_builder: Callable that builds an environment instance.
        policy_builder: Callable that builds a policy on the given device.
        evaluation_cls: Environment-specific evaluation loop class.
        num_envs_per_evaluator: Number of environments sharing one inference batch.
        num_episodes_per_env: Number of episodes per environment during evaluation.
        device: Torch device to run the policy on.
        seed: Random seed used to ensure consistent results across runs.
    """

    def __init__(
        self,
        env_builder: Callable[[], Any],
        policy_builder: Callable[..., Any],
        evaluation_cls: type,
        num_envs_per_evaluator: int = 1,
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

        # Initialize policy
        self.policy = policy_builder(device=device)

        # Initialize environment components
        self.evaluation = evaluation_cls(
            env_builder=env_builder,
            seed=seed,
            num_envs=num_envs_per_evaluator,
        )
        self.num_episodes_per_env = num_episodes_per_env

    def evaluate(self, weights, version):
        """Evaluate the current policy through the injected evaluation loop."""
        self.policy.set_weights(weights, version)
        result = self.evaluation.run(self.policy, self.num_episodes_per_env)
        return {"version": version, **result}
