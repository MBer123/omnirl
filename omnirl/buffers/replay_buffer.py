import numpy as np

from omnirl.utils import tree_map

from .base import BaseBuffer


class ReplayBuffer(BaseBuffer):
    """
    Replay buffer for experience replay.

    Args:
        obs_spec: Shape and data type of each observation field.
        action_spec: Shape and data type of each named action field.
        batch_size: Mini-batch size sampled from the buffer.
        warmup_size: Minimum number of transitions required before training.
        max_size: Maximum number of replay transitions stored in the buffer.
        collection_fragment_length: Number of steps collected per environment.
        replay_ratio: Number of training rows per new transition.
    """

    def __init__(
        self,
        obs_spec: dict,
        action_spec: dict,
        batch_size: int = 64,
        warmup_size: int = 0,
        max_size: int = 1000000,
        collection_fragment_length: int = 1,
        replay_ratio: float | None = None,
    ):
        self.replay_ratio = replay_ratio
        self.unroll_length = collection_fragment_length
        self.batch_size = batch_size
        self.warmup_size = warmup_size
        self.max_size = max_size
        self.rng = np.random.default_rng()

        self.collected_size = 0
        self.available_size = 0
        self.replayed_size = 0
        self.last_rollout_size = 0

        self.state_memory = {}
        self.next_state_memory = {}
        for name, spec in obs_spec.items():
            shape = (max_size, *spec["shape"])
            self.state_memory[name] = np.zeros(shape, dtype=spec["dtype"])
            self.next_state_memory[name] = np.zeros(shape, dtype=spec["dtype"])

        self.action_memory = {}
        for name, spec in action_spec.items():
            shape = (max_size, *spec["shape"])
            self.action_memory[name] = np.zeros(shape, dtype=spec["dtype"])

        self.reward_memory = np.zeros(max_size, dtype=np.float32)
        self.terminal_memory = np.zeros(max_size, dtype=np.bool_)
        self.extra_data_memory = {}
        self.fragment_memory = {}

    def _store_fragment_data(self, dones, initial_states):
        """Store done flags and initial hidden states in matching fragment slots."""
        num_envs = len(dones)
        steps = self.unroll_length
        max_chunks = self.max_size // steps
        fields = dict(dones=dones, initial_hidden_states=initial_states)
        if not self.fragment_memory:
            self.max_size = max_chunks * steps
            self.batch_size = max(1, self.batch_size // steps) * steps

            def allocate(values):
                return np.empty((max_chunks, *values.shape[1:]), dtype=values.dtype)

            self.fragment_memory = tree_map(allocate, fields)

        chunks = min(num_envs, max_chunks)
        end = self.collected_size // steps + num_envs
        slots = np.arange(end - chunks, end) % max_chunks

        def store(memory, values):
            memory[slots] = values[-chunks:]

        tree_map(store, self.fragment_memory, fields)

    def add(self, rollout):
        """Store a rollout with leading [num_envs, num_steps] dimensions."""
        initial_states = rollout.get("initial_hidden_states")
        if initial_states is not None:
            self._store_fragment_data(rollout["dones"], initial_states)

        count = rollout["rewards"].size
        size = min(count, self.max_size)
        offset = count - size
        start = (self.collected_size + offset) % self.max_size
        end = min(start + size, self.max_size)
        first_size = end - start
        remaining_size = size - first_size

        # Initialize extra data storage.
        extra_data = rollout["extra_data"]
        if self.collected_size == 0:
            for n, v in extra_data.items():
                memory = np.empty((self.max_size, *v.shape[2:]), dtype=v.dtype)
                self.extra_data_memory[n] = memory

        for name, memory in self.state_memory.items():
            next_memory = self.next_state_memory[name]
            shape = (count, *memory.shape[1:])
            states = rollout["states"][name].reshape(shape)[offset:]
            next_states = rollout["next_states"][name].reshape(shape)[offset:]

            memory[start:end] = states[:first_size]
            next_memory[start:end] = next_states[:first_size]
            if remaining_size:
                memory[:remaining_size] = states[first_size:]
                next_memory[:remaining_size] = next_states[first_size:]

        for name, memory in self.action_memory.items():
            shape = (count, *memory.shape[1:])
            actions = rollout["action"][name].reshape(shape)[offset:]
            memory[start:end] = actions[:first_size]
            if remaining_size:
                memory[:remaining_size] = actions[first_size:]

        rewards = rollout["rewards"].reshape(count)[offset:]
        terminals = rollout["terminals"].reshape(count)[offset:]

        self.reward_memory[start:end] = rewards[:first_size]
        self.terminal_memory[start:end] = terminals[:first_size]

        if remaining_size:
            self.reward_memory[:remaining_size] = rewards[first_size:]
            self.terminal_memory[:remaining_size] = terminals[first_size:]
        for name, values in extra_data.items():
            values = values.reshape(count, *values.shape[2:])[offset:]
            memory = self.extra_data_memory[name]
            memory[start:end] = values[:first_size]
            if remaining_size:
                memory[:remaining_size] = values[first_size:]

        self.last_rollout_size = count
        self.collected_size += count
        self.available_size = min(self.max_size, self.collected_size)

    def _sample(self, size):
        """Return sampled indices and any sampling-specific batch fields."""
        steps = self.unroll_length if self.fragment_memory else 1
        slots = self.rng.choice(self.available_size // steps, size=size, replace=False)
        return slots, {}

    def get_batch(self, rank, world_size):
        """Sample a rank-specific mini-batch from the replay buffer."""
        if not self.ready():
            return None

        steps = self.unroll_length if self.fragment_memory else 1
        samples = self.batch_size // steps
        batch_per_worker = samples // world_size
        start = rank * batch_per_worker
        end = samples if rank == world_size - 1 else start + batch_per_worker
        size = end - start

        indices, sample_info = self._sample(size)
        if self.fragment_memory:
            fields = tree_map(lambda array: array[indices], self.fragment_memory)
            sample_info.update(fields)
            indices = indices[:, None] * steps + np.arange(steps)

        states = {}
        next_states = {}
        for name in self.state_memory:
            states[name] = self.state_memory[name][indices]
            next_states[name] = self.next_state_memory[name][indices]

        actions = {}
        for name, memory in self.action_memory.items():
            actions[name] = memory[indices]

        extra_data = {}
        for name, memory in self.extra_data_memory.items():
            extra_data[name] = memory[indices]

        batch = {
            "states": states,
            "actions": actions,
            "rewards": self.reward_memory[indices],
            "next_states": next_states,
            "terminals": self.terminal_memory[indices],
            **sample_info,
            **extra_data,
        }
        return batch

    def on_learn(self, train_infos):
        """Update internal state after the learner finishes one training step."""
        self.replayed_size += self.batch_size

    def ready(self, extra_credit=0):
        """Require stored samples and credit for a batch plus the extra margin."""
        batch_ok = self.available_size >= self.batch_size
        warmup_ok = self.collected_size >= self.warmup_size

        prefill_size = max(self.batch_size, self.warmup_size)
        new_samples = max(0, self.collected_size - prefill_size)
        budget_ok = True
        if self.replay_ratio is not None:
            replay_budget = self.replay_ratio * new_samples
            required_size = self.batch_size + extra_credit
            budget_ok = self.replayed_size + required_size <= replay_budget
        return batch_ok and warmup_ok and budget_ok

    def needs_backpressure(self):
        """Enable the sampler's existing admission check only for rate control."""
        return self.replay_ratio is not None

    def can_sample(self, version):
        """Reserve one rollout's replay credit while collecting the next."""
        if self.replay_ratio is None:
            return True
        extra_credit = max(self.batch_size, self.last_rollout_size * self.replay_ratio)
        return not self.ready(extra_credit=extra_credit)

    def supports_prefetch(self):
        """Rate control uses one in-flight update so credit cannot be overspent."""
        return self.replay_ratio is None

    def needs_fresh_weights(self):
        """Replay accepts samples collected with older policy weights."""
        return False

    def stats(self):
        """Return statistics describing the current state of the replay buffer."""
        return {
            "available_data": self.available_size,
            "collected_data": self.collected_size,
            "collection_version": None,
        }


class PrioritizedReplayBuffer(ReplayBuffer):
    """
    Prioritized replay buffer for experience replay.

    Args:
        obs_spec: Shape and data type of each observation field.
        action_spec: Shape and data type of each named action field.
        alpha: Priority exponent alpha=0 reduces to uniform replay.
        beta: Initial importance-sampling exponent.
        beta_anneal_steps: Number of learner updates used to anneal beta.
        batch_size: Mini-batch size sampled from the buffer.
        warmup_size: Minimum number of transitions required before training.
        max_size: Maximum number of replay transitions stored in the buffer.
        collection_fragment_length: Number of steps collected per environment.
        replay_ratio: Number of training rows per new transition.
    """

    def __init__(
        self,
        obs_spec: dict,
        action_spec: dict,
        alpha: float = 0.6,
        beta: float = 0.4,
        beta_anneal_steps: int = 1000000,
        batch_size: int = 64,
        warmup_size: int = 0,
        max_size: int = 1000000,
        collection_fragment_length: int = 1,
        replay_ratio: float | None = None,
    ):
        super().__init__(
            obs_spec=obs_spec,
            action_spec=action_spec,
            batch_size=batch_size,
            warmup_size=warmup_size,
            max_size=max_size,
            collection_fragment_length=collection_fragment_length,
            replay_ratio=replay_ratio,
        )

        self.alpha = alpha
        self.beta_start = beta
        self.beta = beta
        self.beta_anneal_steps = beta_anneal_steps
        self.max_priority = 1.0

    def _update_priorities(self, indices, priorities):
        """Update unique slots and their ancestors in both priority trees."""
        self.priority_memory[indices] = priorities
        nodes = indices + self.tree_capacity
        scaled_priorities = priorities.astype(np.float64) ** self.alpha
        self.sum_tree[nodes] = scaled_priorities
        self.min_tree[nodes] = scaled_priorities

        nodes = np.unique(nodes // 2)
        while nodes.size > 1:
            left = 2 * nodes
            right = left + 1
            self.sum_tree[nodes] = self.sum_tree[left] + self.sum_tree[right]
            self.min_tree[nodes] = np.minimum(self.min_tree[left], self.min_tree[right])
            nodes = np.unique(nodes // 2)

        node = int(nodes[0]) if nodes.size else 0
        while node:
            left = 2 * node
            right = left + 1
            self.sum_tree[node] = self.sum_tree[left] + self.sum_tree[right]
            self.min_tree[node] = np.minimum(self.min_tree[left], self.min_tree[right])
            node //= 2

    def add(self, rollout):
        """Store a rollout and initialize priorities for the written slots."""
        first_add = self.collected_size == 0
        super().add(rollout)

        steps = self.unroll_length if self.fragment_memory else 1
        capacity = self.max_size // steps
        if first_add:
            self.priority_memory = np.zeros(capacity, dtype=np.float32)
            self.generation_memory = np.zeros(capacity, dtype=np.int64)
            self.tree_capacity = 1 << (capacity - 1).bit_length()
            self.sum_tree = np.zeros(2 * self.tree_capacity, dtype=np.float64)
            self.min_tree = np.full(2 * self.tree_capacity, np.inf, dtype=np.float64)

        size = min(self.last_rollout_size // steps, capacity)
        end = self.collected_size // steps
        indices = np.arange(end - size, end) % capacity
        self.generation_memory[indices] += 1
        priorities = np.full(size, self.max_priority, dtype=np.float32)
        self._update_priorities(indices, priorities)

    def _sample(self, size):
        """Sample by priority and return slot versions and importance weights."""
        total = self.sum_tree[1]
        masses = self.rng.random(size) * total
        masses = np.minimum(masses, np.nextafter(total, 0.0))
        nodes = np.ones(size, dtype=np.int64)
        for _ in range(self.tree_capacity.bit_length() - 1):
            nodes *= 2
            left_sums = self.sum_tree[nodes]
            go_right = masses >= left_sums
            masses -= np.where(go_right, left_sums, 0.0)
            nodes += go_right
            masses = np.minimum(masses, np.nextafter(self.sum_tree[nodes], 0.0))

        indices = nodes - self.tree_capacity
        weights = (self.sum_tree[nodes] / self.min_tree[1]) ** (-self.beta)
        return indices, {
            "indices": indices,
            "generations": self.generation_memory[indices],
            "weights": weights.astype(np.float32),
        }

    def on_learn(self, train_infos):
        """Update internal state after the learner finishes one training step."""
        super().on_learn(train_infos)

        anneal = self.replayed_size / (self.batch_size * self.beta_anneal_steps)
        progress = min(1.0, anneal)

        self.beta = self.beta_start + progress * (1.0 - self.beta_start)

        indices = np.concatenate([info["indices"] for info in train_infos], axis=0)
        generations = np.concatenate([info["generations"] for info in train_infos])
        td_errors = np.concatenate([info["td_errors"] for info in train_infos], axis=0)

        indices = indices.reshape(-1)
        current = generations.reshape(-1) == self.generation_memory[indices]
        indices = indices[current]
        priorities = np.abs(td_errors)
        if self.fragment_memory and priorities.ndim == 2:
            priorities = priorities.max(axis=1)
        priorities = priorities.reshape(-1)[current] + 1e-6
        if indices.size == 0:
            return

        unique_indices, inverse = np.unique(indices, return_inverse=True)
        unique_priorities = np.zeros(unique_indices.size, dtype=np.float32)
        np.maximum.at(unique_priorities, inverse, priorities)
        self._update_priorities(unique_indices, unique_priorities)

        batch_max_priority = unique_priorities.max()
        if batch_max_priority > self.max_priority:
            self.max_priority = batch_max_priority
