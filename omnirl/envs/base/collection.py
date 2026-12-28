from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import numpy as np

from omnirl.utils import tree_map

from .core.vector import AsyncVectorEnv, SyncVectorEnv


class BaseCollectionLoop(ABC):
    """
    Shared collection interface used by samplers.

    Args:
        env_builder: Callable that builds a new environment instance.
        seed: Base seed for environment resets. Each environment adds its index.
        num_envs: Number of environments sharing each policy inference batch.
        vector_mode: Run environments sequentially or in parallel.
    """

    @abstractmethod
    def __init__(
        self,
        env_builder: Callable[[], Any],
        seed: int | None = None,
        num_envs: int = 1,
        vector_mode: str = "sync",
    ) -> None:
        """Initialize the collection loop inside the sampler."""
        raise NotImplementedError

    @staticmethod
    def _sample_action(policy, observations, states):
        """Sample actions and return the full decision and updated hidden states."""
        decision = policy.sample_action(observations, hidden_states=states)
        return decision, decision.get("hidden_states")

    @abstractmethod
    def run(self, policy: Any, num_steps: int) -> dict:
        """Return a rollout with leading [num_envs, num_steps] dimensions."""
        raise NotImplementedError


class GymnasiumCollectionLoop(BaseCollectionLoop):
    """
    Collect transitions from environments that implement reset and step.

    Args:
        env_builder: Callable that builds a new environment instance.
        seed: Base seed for environment resets. Each environment adds its index.
        num_envs: Number of environments sharing each policy inference batch.
        vector_mode: Run environments sequentially or in parallel.
        options: Options passed to the environment on each reset.
    """

    def __init__(
        self,
        env_builder: Callable[[], Any],
        seed: int | None = None,
        num_envs: int = 1,
        vector_mode: str = "sync",
        options: dict | None = None,
    ):
        if vector_mode == "sync":
            self.vector_env = SyncVectorEnv(env_builder, num_envs)
        else:
            self.vector_env = AsyncVectorEnv(env_builder, num_envs)

        self.num_envs = num_envs
        self.options = options
        self.observations, _ = self.vector_env.reset(seed=seed, options=self.options)
        self.hidden_states = None

    @staticmethod
    def _snapshot_hidden_state(state):
        """Copy a state tensor to a NumPy array with the environment axis first."""
        batch_first = state.detach().transpose(0, 1)
        return batch_first.to(device="cpu", copy=True).numpy()

    def run(self, policy, num_steps):
        """Return a rollout with leading [num_envs, num_steps] dimensions."""
        batch_shape = (self.num_envs, num_steps)
        rollout = {
            "states": {},
            "action": {},
            "next_states": {},
            "terminals": np.empty(batch_shape, dtype=bool),
            "dones": np.empty(batch_shape, dtype=bool),
            "extra_data": {},
        }
        for name, values in self.observations.items():
            shape = (*batch_shape, *values.shape[1:])
            rollout["states"][name] = np.empty(shape, dtype=values.dtype)
            rollout["next_states"][name] = np.empty(shape, dtype=values.dtype)

        reward_steps = []
        initial_states = None
        for step in range(num_steps):
            observations = self.observations
            states = self.hidden_states
            if step == 0 and states is not None:
                initial_states = tree_map(self._snapshot_hidden_state, states)
            decision, states = self._sample_action(policy, observations, states)
            if step == 0 and states is not None and initial_states is None:
                template = tree_map(lambda state: state.detach().clone(), states)
                initial = policy.reset_hidden_states(template)
                initial_states = tree_map(self._snapshot_hidden_state, initial)

            result = self.vector_env.step(decision["env_action"])
            self.observations, rewards, terminated, truncated, _ = result
            dones = terminated | truncated

            for name, values in observations.items():
                rollout["states"][name][:, step] = values
                rollout["next_states"][name][:, step] = self.observations[name]

            for field in ("action", "extra_data"):
                for name, values in decision[field].items():
                    if step == 0:
                        shape = (*batch_shape, *values.shape[1:])
                        rollout[field][name] = np.empty(shape, dtype=values.dtype)
                    rollout[field][name][:, step] = values

            reward_steps.append(rewards)
            rollout["terminals"][:, step] = terminated
            rollout["dones"][:, step] = dones

            done_envs = dones.nonzero()[0].tolist()
            if done_envs:
                obs, _ = self.vector_env.reset(options=self.options, indices=done_envs)
                for name, values in obs.items():
                    self.observations[name][done_envs] = values
                if states is not None:
                    states = policy.reset_hidden_states(states, rows=done_envs)
            self.hidden_states = states

        rollout["rewards"] = np.stack(reward_steps, axis=1)
        if initial_states is not None:
            rollout["initial_hidden_states"] = initial_states
        return rollout
