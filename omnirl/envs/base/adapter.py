from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any


class BaseEnvAdapter(ABC):
    """Shared interface for environment adapters."""

    @staticmethod
    @abstractmethod
    def get_spec(env_builder: Callable[[], Any]) -> dict:
        """Return the observation and action specifications."""
        raise NotImplementedError

    @abstractmethod
    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple:
        """Reset the environment and return observation, info."""
        raise NotImplementedError

    @abstractmethod
    def step(self, action: Any) -> tuple:
        """Return observation, reward, terminated, truncated, info."""
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        """Close the environment and release its resources."""
        raise NotImplementedError
