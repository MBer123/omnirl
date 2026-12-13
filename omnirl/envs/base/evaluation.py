from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any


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

    @abstractmethod
    def run(self, policy: Any, num_episodes_per_env: int) -> dict:
        """Evaluate episodes per environment and return results for aggregation."""
        raise NotImplementedError

    @staticmethod
    @abstractmethod
    def aggregate(eval_infos: list[dict]) -> dict:
        """Aggregate evaluation results into episode counts and metrics."""
        raise NotImplementedError
