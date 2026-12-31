import numpy as np

from omnirl.utils import tree_map

from .base import TransitionBuffer


class RolloutBuffer(TransitionBuffer):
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
        self.reserved_chunks = 0

        self.version = -1

        chunk_shape = (self.max_chunks, self.unroll_length)
        super().__init__(obs_spec, action_spec, chunk_shape)
        self.done_memory = np.zeros(chunk_shape, dtype=np.bool_)

    def _allocate_field(self, values):
        """Allocate one row per chunk and preserve the field's remaining dimensions."""
        shape = (self.max_chunks, *values.shape[1:])
        return np.zeros(shape, dtype=values.dtype)

    def add(self, rollout):
        """Store a rollout with leading [num_envs, unroll_length] dimensions."""
        if self.ready() or (self.track_version and rollout["version"] < self.version):
            return

        start = self.available_chunks
        size = min(len(rollout["rewards"]), self.max_chunks - start)
        end = start + size

        def store(memory, values):
            memory[start:end] = values[:size]

        self._write_transitions(rollout, store)
        store(self.done_memory, rollout["dones"])

        extra_data = rollout["extra_data"]
        initial_states = rollout.get("initial_hidden_states")
        if initial_states is not None:
            extra_data["initial_hidden_states"] = initial_states

        for name, values in extra_data.items():
            if name not in self.extra_data_memory:
                self.extra_data_memory[name] = tree_map(self._allocate_field, values)
            tree_map(store, self.extra_data_memory[name], values)

        self.collected_chunks += size
        self.available_chunks = end

    def get_batch(self, rank, world_size):
        """Return collected transitions from the rollout buffer."""
        if not self.ready():
            return None

        start, end = self._batch_range(self.max_chunks, rank, world_size)
        rows = slice(start, end)
        return self._read_transitions(rows, {"dones": self.done_memory[rows]})

    def on_learn(self, train_infos):
        """Update internal state after the learner finishes one training step."""
        self.available_chunks = 0
        if self.track_version:
            self.reserved_chunks = 0
            self.version = train_infos[0]["version"]

    def ready(self):
        """Return True if the buffer has enough samples to start training."""
        return self.available_chunks == self.max_chunks

    def capabilities(self):
        """Require fresh weights only for version-tracked rollouts."""
        return {
            "needs_backpressure": True,
            "supports_prefetch": False,
            "needs_fresh_weights": self.track_version,
        }

    def request_collection(self, version, num_envs):
        """Reserve one fragment for the current version or wait for capacity."""
        if not self.track_version:
            return {"granted": not self.ready(), "required_version": None}

        start = self.reserved_chunks
        if start == self.max_chunks:
            return {"granted": False, "required_version": None}

        if self.version < 0:
            self.version = version
        if version != self.version:
            required_version = self.version if version < self.version else None
            return {"granted": False, "required_version": required_version}

        self.reserved_chunks = min(start + num_envs, self.max_chunks)
        return {"granted": True, "required_version": None}

    def stats(self):
        """Return statistics describing the current state of the rollout buffer."""
        return {
            "available_data": self.available_chunks * self.unroll_length,
            "collected_data": self.collected_chunks * self.unroll_length,
        }
