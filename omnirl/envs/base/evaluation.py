from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from omnirl.utils import batch_dicts


class BaseEvaluationLoop(ABC):
    """
    Shared evaluation interface used by evaluators.

    Args:
        env_builder: Callable that builds a new environment instance.
        seed: Base seed for environment resets. Each environment adds its index.
        num_envs: Number of environments sharing each policy inference batch.
    """

    default_metrics = {}

    @abstractmethod
    def __init__(
        self,
        env_builder: Callable[[], Any],
        seed: int | None = None,
        num_envs: int = 1,
    ) -> None:
        """Initialize the evaluation loop inside the evaluator."""
        raise NotImplementedError

    @staticmethod
    def _choose_actions(policy, observations, states):
        """Run one policy inference for the environments still being evaluated."""
        batch = batch_dicts(observations)
        decision = policy.choose_action(batch, hidden_states=states)
        return decision["env_action"], decision.get("hidden_states")

    @abstractmethod
    def run(self, policy: Any, num_episodes_per_env: int) -> dict:
        """Evaluate episodes per environment and return results for aggregation."""
        raise NotImplementedError

    @staticmethod
    @abstractmethod
    def aggregate(eval_infos: list[dict]) -> dict:
        """Aggregate evaluation results into episode counts and metrics."""
        raise NotImplementedError
