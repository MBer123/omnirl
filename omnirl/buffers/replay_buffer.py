import numpy as np

from omnirl.utils import tree_map

from .base import TransitionBuffer


class ReplayBuffer(TransitionBuffer):
    """
    Replay buffer for experience replay.

    Args:
        obs_spec: Shape and data type of each observation field.
        action_spec: Shape and data type of each named action field.
        n_step: Maximum return horizon within each episode and fragment.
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
        n_step: int = 1,
        batch_size: int = 64,
        warmup_size: int = 0,
        max_size: int = 1000000,
        collection_fragment_length: int = 1,
        replay_ratio: float | None = None,
    ):
        super().__init__(obs_spec, action_spec, (max_size,))
        self.n_step = n_step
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

    def _prepare_n_step(self, rollout):
        """Update the rollout in place up to each episode or fragment boundary."""
        rewards = rollout["rewards"]
        dones = rollout["dones"]
        rows, steps = np.indices(rewards.shape, dtype=np.int32)
        end = steps.copy()

        future_rewards = np.empty((*rewards.shape, self.n_step - 1), dtype=np.float32)
        for offset in range(self.n_step - 1):
            advance = (end < rewards.shape[1] - 1) & ~dones[rows, end]
            end += advance
            future_rewards[..., offset] = np.where(advance, rewards[rows, end], 0)

        rollout["extra_data"]["future_rewards"] = future_rewards
        rollout["extra_data"]["n_steps"] = end - steps + 1
        rollout["terminals"] = rollout["terminals"][rows, end]

        if rollout.get("initial_hidden_states") is None:
            items = rollout["next_states"].items()
            rollout["next_states"] = {name: obs[rows, end] for name, obs in items}

    def add(self, rollout):
        """Store a rollout with leading [num_envs, num_steps] dimensions."""
        if self.n_step > 1:
            self._prepare_n_step(rollout)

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

        def store(memory, values):
            rows = values.reshape(count, *memory.shape[1:])[offset:]
            memory[start:end] = rows[:first_size]
            if remaining_size:
                memory[:remaining_size] = rows[first_size:]

        self._write_transitions(rollout, store)
        for name, values in rollout["extra_data"].items():
            if self.collected_size == 0:
                shape = (self.max_size, *values.shape[2:])
                self.extra_data_memory[name] = np.empty(shape, dtype=values.dtype)
            store(self.extra_data_memory[name], values)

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
        start, end = self._batch_range(samples, rank, world_size)
        indices, sample_info = self._sample(end - start)
        if self.fragment_memory:
            fields = tree_map(lambda array: array[indices], self.fragment_memory)
            sample_info.update(fields)
            indices = indices[:, None] * steps + np.arange(steps)

        return self._read_transitions(indices, sample_info)

    def on_learn(self, train_infos):
        """Update internal state after the learner finishes one training step."""
        self.replayed_size += self.batch_size

    def ready(self, extra_credit=0):
        """Require stored samples and credit for a batch plus the extra margin."""
        if self.available_size < self.batch_size:
            return False
        if self.collected_size < self.warmup_size:
            return False
        if self.replay_ratio is None:
            return True

        prefill = max(self.batch_size, self.warmup_size)
        budget = self.replay_ratio * (self.collected_size - prefill)
        return self.replayed_size + self.batch_size + extra_credit <= budget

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
        n_step: Maximum return horizon within each episode and fragment.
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
        n_step: int = 1,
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
            n_step=n_step,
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
        """Update replay slots with nonnegative priorities from the learners."""
        super().on_learn(train_infos)

        anneal = self.replayed_size / (self.batch_size * self.beta_anneal_steps)
        progress = min(1.0, anneal)

        self.beta = self.beta_start + progress * (1.0 - self.beta_start)

        indices = np.concatenate([info["indices"] for info in train_infos], axis=0)
        generations = np.concatenate([info["generations"] for info in train_infos])
        priorities = np.concatenate([info["priorities"] for info in train_infos])

        indices = indices.reshape(-1)
        current = generations.reshape(-1) == self.generation_memory[indices]
        indices = indices[current]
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
