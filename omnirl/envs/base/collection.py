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
    """

    def __init__(
        self,
        env_builder: Callable[[], Any],
        seed: int | None = None,
        num_envs: int = 1,
        vector_mode: str = "sync",
    ):
        if vector_mode == "sync":
            self.vector_env = SyncVectorEnv(env_builder, num_envs)
        else:
            self.vector_env = AsyncVectorEnv(env_builder, num_envs)

        self.observations, _ = self.vector_env.reset(seed=seed)
        self.hidden_states = None

    @staticmethod
    def _snapshot_hidden_state(state):
        """Copy a state tensor to a NumPy array with the environment axis first."""
        batch_first = state.detach().transpose(0, 1)
        return batch_first.to(device="cpu", copy=True).numpy()

    def run(self, policy, num_steps):
        """Return a rollout with leading [num_envs, num_steps] dimensions."""
        fields = ("states", "action", "rewards", "next_states", "terminals", "dones")
        rollouts = [{name: [] for name in fields} for _ in self.observations]
        rollouts = [{**rollout, "extra_data": {}} for rollout in rollouts]

        initial_states = None
        for step in range(num_steps):
            observations = self.observations
            states = self.hidden_states
            if step == 0 and states is not None:
                initial_states = tree_map(self._snapshot_hidden_state, states)
            kwargs = {} if states is None else {"hidden_states": states}
            decision = policy.sample_action(observations, **kwargs)

            states = decision.get("hidden_states")
            if step == 0 and states is not None and initial_states is None:
                template = tree_map(lambda state: state.detach().clone(), states)
                initial = policy.reset_hidden_states(template)
                initial_states = tree_map(self._snapshot_hidden_state, initial)

            result = self.vector_env.step(decision["env_action"])
            self.observations, rewards, terminated, truncated, _ = result
            dones = terminated | truncated

            done_envs = []
            for i, rollout in enumerate(rollouts):
                next_state = self.observations[i]
                if dones[i]:
                    done_envs.append(i)
                    next_state = np.array(next_state, copy=True)

                rollout["states"].append(observations[i])
                rollout["action"].append(np.array(decision["action"][i], copy=True))
                rollout["rewards"].append(rewards[i])
                rollout["next_states"].append(next_state)
                rollout["terminals"].append(terminated[i])
                rollout["dones"].append(dones[i])
                for name, values in decision["extra_data"].items():
                    value = np.array(values[i], copy=True)
                    rollout["extra_data"].setdefault(name, []).append(value)

            if done_envs:
                reset_obs, _ = self.vector_env.reset(indices=done_envs)
                self.observations[done_envs] = reset_obs
                if states is not None:
                    states = policy.reset_hidden_states(states, rows=done_envs)
            self.hidden_states = states

        rollout = {}
        for name in fields:
            values = [item[name] for item in rollouts]
            rollout[name] = np.asarray(values)

        extra_data = {}
        for name in rollouts[0]["extra_data"]:
            values = [item["extra_data"][name] for item in rollouts]
            extra_data[name] = np.asarray(values)
        rollout["extra_data"] = extra_data
        if initial_states is not None:
            rollout["initial_hidden_states"] = initial_states
        return rollout
