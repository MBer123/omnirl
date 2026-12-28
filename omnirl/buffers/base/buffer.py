from abc import ABC, abstractmethod
from typing import TypedDict

import numpy as np

from omnirl.utils import tree_map


class BufferStats(TypedDict):
    """Collection counters and the next required policy version."""

    available_data: int
    collected_data: int
    collection_version: int | None


class BaseBuffer(ABC):
    """Shared interface for buffers used by samplers and learners."""

    @abstractmethod
    def add(self, rollout: dict) -> None:
        """Store a rollout with leading [num_envs, num_steps] dimensions."""
        raise NotImplementedError

    @abstractmethod
    def get_batch(self, rank: int, world_size: int) -> dict | None:
        """Return a rank-specific training batch, or None when not ready."""
        raise NotImplementedError

    @abstractmethod
    def on_learn(self, train_infos: list[dict]) -> None:
        """Update buffer state using feedback from the learners."""
        raise NotImplementedError

    @abstractmethod
    def ready(self) -> bool:
        """Return whether enough data is available to start training."""
        raise NotImplementedError

    @abstractmethod
    def needs_backpressure(self) -> bool:
        """Return whether collectors must wait for permission to collect."""
        raise NotImplementedError

    @abstractmethod
    def can_sample(self, version: int) -> bool:
        """Return whether a collector with this policy version may collect."""
        raise NotImplementedError

    @abstractmethod
    def supports_prefetch(self) -> bool:
        """Return whether batches can be fetched before an update finishes."""
        raise NotImplementedError

    @abstractmethod
    def needs_fresh_weights(self) -> bool:
        """Return whether collection requires new weights after every update."""
        raise NotImplementedError

    @abstractmethod
    def stats(self) -> BufferStats:
        """Return available_data, collected_data, and collection_version."""
        raise NotImplementedError


class TransitionBuffer(BaseBuffer):
    """
    Store named transitions in NumPy arrays for replay or complete rollouts.

    Args:
        obs_spec: Shape and data type of each observation field.
        action_spec: Shape and data type of each named action field.
        shape: Leading dimensions of the stored transitions.
    """

    def __init__(self, obs_spec: dict, action_spec: dict, shape: tuple[int, ...]):
        def allocate(fields):
            memory = {}
            for name, spec in fields.items():
                field_shape = (*shape, *spec["shape"])
                memory[name] = np.zeros(field_shape, dtype=spec["dtype"])
            return memory

        self.state_memory = allocate(obs_spec)
        self.next_state_memory = allocate(obs_spec)
        self.action_memory = allocate(action_spec)
        self.reward_memory = np.zeros(shape, dtype=np.float32)
        self.terminal_memory = np.zeros(shape, dtype=np.bool_)
        self.extra_data_memory = {}

    @staticmethod
    def _batch_range(size, rank, world_size):
        """Assign any remainder to the last learner."""
        per_learner = size // world_size
        start = rank * per_learner
        end = size if rank == world_size - 1 else start + per_learner
        return start, end

    def _write_transitions(self, rollout, store):
        """Write each field using the buffer's row selection and layout."""
        for name, memory in self.state_memory.items():
            store(memory, rollout["states"][name])
            store(self.next_state_memory[name], rollout["next_states"][name])
        for name, memory in self.action_memory.items():
            store(memory, rollout["action"][name])
        store(self.reward_memory, rollout["rewards"])
        store(self.terminal_memory, rollout["terminals"])

    def _read_transitions(self, indices, sample_info):
        """Select the same rows from each field, including nested recurrent states."""

        def select(fields):
            return {name: memory[indices] for name, memory in fields.items()}

        batch = {
            "states": select(self.state_memory),
            "actions": select(self.action_memory),
            "rewards": self.reward_memory[indices],
            "next_states": select(self.next_state_memory),
            "terminals": self.terminal_memory[indices],
            **sample_info,
        }
        for name, memory in self.extra_data_memory.items():
            batch[name] = tree_map(lambda array: array[indices], memory)
        return batch
