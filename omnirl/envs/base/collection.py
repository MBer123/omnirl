from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import numpy as np


class BaseCollectionLoop(ABC):
    """Shared collection interface used by samplers."""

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
    """

    def __init__(
        self,
        env_builder: Callable[[], Any],
        seed: int | None = None,
        num_envs: int = 1,
    ):
        self.envs = [env_builder() for _ in range(num_envs)]
        self.observations = []
        for i, env in enumerate(self.envs):
            obs, _ = env.reset(seed=None if seed is None else seed + i)
            self.observations.append(np.array(obs, copy=True))

    def run(self, policy, num_steps):
        """Return a rollout with leading [num_envs, num_steps] dimensions."""
        fields = ("states", "action", "rewards", "next_states", "terminals", "dones")
        rollouts = [{name: [] for name in fields} for _ in self.envs]
        rollouts = [{**rollout, "extra_data": {}} for rollout in rollouts]

        for _ in range(num_steps):
            observations = np.asarray(self.observations)
            decision = policy.sample_action(observations)

            for i, env in enumerate(self.envs):
                action = decision["env_action"][i]
                next_observation, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated

                rollout = rollouts[i]
                rollout["states"].append(observations[i])
                rollout["action"].append(np.array(decision["action"][i], copy=True))
                rollout["rewards"].append(reward)
                next_state = np.array(next_observation, copy=True)
                rollout["next_states"].append(next_state)
                rollout["terminals"].append(terminated)
                rollout["dones"].append(done)
                for name, values in decision["extra_data"].items():
                    value = np.array(values[i], copy=True)
                    rollout["extra_data"].setdefault(name, []).append(value)

                if done:
                    next_observation, _ = env.reset()
                    next_state = np.array(next_observation, copy=True)
                self.observations[i] = next_state

        rollout = {}
        for name in fields:
            values = [item[name] for item in rollouts]
            rollout[name] = np.asarray(values)

        extra_data = {}
        for name in rollouts[0]["extra_data"]:
            values = [item["extra_data"][name] for item in rollouts]
            extra_data[name] = np.asarray(values)
        rollout["extra_data"] = extra_data
        return rollout
