import numpy as np

from omnirl.utils import tree_map

from .base import BaseBuffer


class RolloutBuffer(BaseBuffer):
    """
    Rollout buffer for experience store.

    Args:
        obs_spec: Shape and data type of each observation field.
        action_spec: Shape and data type of each named action field.
        batch_size: Transitions per update, rounded down to complete chunks.
        collection_fragment_length: Number of steps collected per environment.
        track_version: Whether to reject stale rollouts and track learner versions.
    """

    def __init__(
        self,
        obs_spec: dict,
        action_spec: dict,
        batch_size: int = 2048,
        collection_fragment_length: int = 1,
        track_version: bool = True,
    ):
        self.unroll_length = collection_fragment_length
        self.max_chunks = batch_size // self.unroll_length
        self.track_version = track_version

        self.collected_chunks = 0
        self.available_chunks = 0

        self.is_ready = False
        self.version = -1

        chunk_shape = (self.max_chunks, self.unroll_length)
        self.state_memory = {}
        self.next_state_memory = {}
        for name, spec in obs_spec.items():
            shape = (*chunk_shape, *spec["shape"])
            self.state_memory[name] = np.zeros(shape, dtype=spec["dtype"])
            self.next_state_memory[name] = np.zeros(shape, dtype=spec["dtype"])

        self.action_memory = {}
        for name, spec in action_spec.items():
            shape = (*chunk_shape, *spec["shape"])
            self.action_memory[name] = np.zeros(shape, dtype=spec["dtype"])

        self.reward_memory = np.zeros(chunk_shape, dtype=np.float32)
        self.terminal_memory = np.zeros(chunk_shape, dtype=np.bool_)
        self.done_memory = np.zeros(chunk_shape, dtype=np.bool_)
        self.extra_data_memory = {}

    def _allocate_field(self, values):
        """Allocate one row per chunk and preserve the field's remaining dimensions."""
        shape = (self.max_chunks, *values.shape[1:])
        return np.zeros(shape, dtype=values.dtype)

    def add(self, rollout):
        """Store a rollout with leading [num_envs, unroll_length] dimensions."""
        if self.track_version and rollout["version"] < self.version:
            return

        if self.is_ready:
            return

        size = min(rollout["rewards"].shape[0], self.max_chunks - self.available_chunks)
        start = self.available_chunks
        end = start + size

        states = rollout["states"]
        next_states = rollout["next_states"]
        for name in self.state_memory:
            self.state_memory[name][start:end] = states[name][:size]
            self.next_state_memory[name][start:end] = next_states[name][:size]

        actions = rollout["action"]
        for name in self.action_memory:
            self.action_memory[name][start:end] = actions[name][:size]

        self.reward_memory[start:end] = rollout["rewards"][:size]
        self.terminal_memory[start:end] = rollout["terminals"][:size]
        self.done_memory[start:end] = rollout["dones"][:size]

        extra_data = rollout["extra_data"]
        initial_states = rollout.get("initial_hidden_states")
        if initial_states is not None:
            extra_data = extra_data.copy()
            extra_data["initial_hidden_states"] = initial_states

        def store(memory, values):
            memory[start:end] = values[:size]

        for name, values in extra_data.items():
            if name not in self.extra_data_memory:
                self.extra_data_memory[name] = tree_map(self._allocate_field, values)
            tree_map(store, self.extra_data_memory[name], values)

        self.collected_chunks += size
        self.available_chunks = end

        if self.available_chunks == self.max_chunks:
            self.is_ready = True

    def get_batch(self, rank, world_size):
        """Return collected transitions from the rollout buffer."""
        if not self.ready():
            return None

        chunk_per_worker = self.max_chunks // world_size
        start = rank * chunk_per_worker
        end = self.max_chunks if rank == world_size - 1 else start + chunk_per_worker

        states = {}
        next_states = {}
        for name in self.state_memory:
            states[name] = self.state_memory[name][start:end]
            next_states[name] = self.next_state_memory[name][start:end]

        actions = {}
        for name in self.action_memory:
            actions[name] = self.action_memory[name][start:end]

        extra_data = {}
        for name, memory in self.extra_data_memory.items():
            extra_data[name] = tree_map(lambda array: array[start:end], memory)

        batch = {
            "states": states,
            "actions": actions,
            "rewards": self.reward_memory[start:end],
            "next_states": next_states,
            "terminals": self.terminal_memory[start:end],
            "dones": self.done_memory[start:end],
            **extra_data,
        }
        return batch

    def _clear(self):
        """Clear all stored transitions in the rollout buffer."""
        self.available_chunks = 0
        self.is_ready = False

    def on_learn(self, train_infos):
        """Update internal state after the learner finishes one training step."""
        self._clear()
        if self.track_version:
            self.version = train_infos[0]["version"]

    def ready(self):
        """Return True if the buffer has enough samples to start training."""
        return self.is_ready

    def needs_backpressure(self):
        """Return True because collection must wait for capacity and policy versions."""
        return True

    def can_sample(self, version):
        """Allow another fragment when space and the policy version permit it."""
        return not self.is_ready and (not self.track_version or version >= self.version)

    def supports_prefetch(self):
        """Return False because batches must be collected after the last update."""
        return False

    def needs_fresh_weights(self):
        """Version-tracked rollouts require the latest learner weights."""
        return self.track_version

    def stats(self):
        """Return statistics describing the current state of the rollout buffer."""
        version = self.version if self.track_version and not self.is_ready else None
        return {
            "available_data": self.available_chunks * self.unroll_length,
            "collected_data": self.collected_chunks * self.unroll_length,
            "collection_version": version,
        }
