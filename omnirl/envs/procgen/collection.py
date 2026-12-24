from collections.abc import Callable
from typing import Any

from omnirl.envs.base.collection import GymnasiumCollectionLoop


class CollectionLoop(GymnasiumCollectionLoop):
    """
    Collect transitions from a range of Procgen levels.

    Args:
        env_builder: Callable that builds a new environment instance.
        seed: Base seed for environment resets. Each environment adds its index.
        num_envs: Number of environments sharing each policy inference batch.
        vector_mode: Run environments sequentially or in parallel.
        start_level: First level in the training range.
        num_levels: Number of training levels, or 0 for an unlimited range.
    """

    def __init__(
        self,
        env_builder: Callable[[], Any],
        seed: int | None = None,
        num_envs: int = 1,
        vector_mode: str = "sync",
        start_level: int = 0,
        num_levels: int = 500,
    ):
        options = {"start_level": start_level, "num_levels": num_levels}
        super().__init__(env_builder, seed, num_envs, vector_mode, options)
