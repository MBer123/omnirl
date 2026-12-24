from contextlib import closing
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from omnirl.envs.base import BaseEnvAdapter


class EnvAdapter(BaseEnvAdapter):
    """
    Build and adapt a Gymnasium environment.

    Args:
        id: Registered environment ID.
        one_hot_observation: Encode a bounded scalar integer Box as a one-hot vector.
        **kwargs: Additional options passed to gym.make.
    """

    def __init__(
        self,
        id: str,
        one_hot_observation: bool = False,
        **kwargs: Any,
    ):
        env = gym.make(id, **kwargs)

        # Support integer Box observations used by JAX CliffWalking
        def to_state_id(obs):
            return np.asarray(obs).item()

        if one_hot_observation:
            obs_space = env.observation_space
            start = int(obs_space.low.item())
            count = int(obs_space.high.item()) - start + 1
            categories = spaces.Discrete(count, start=start)
            env = gym.wrappers.TransformObservation(env, to_state_id, categories)

        # Support Discrete and Tuple observations used by FrozenLake and Blackjack
        if isinstance(env.observation_space, (spaces.Discrete, spaces.Tuple)):
            env = gym.wrappers.FlattenObservation(env)

        # Support discrete actions stored in an integer Box
        def to_box_action(index):
            return np.asarray([low + int(index)], dtype=space.dtype)

        space = env.action_space
        is_box = isinstance(space, spaces.Box)
        is_integer = np.issubdtype(space.dtype, np.integer)
        is_integer_box = is_box and is_integer
        if is_integer_box and space.shape == (1,) and space.is_bounded():
            low, high = space.low.item(), space.high.item()
            discrete_space = spaces.Discrete(high - low + 1)
            env = gym.wrappers.TransformAction(env, to_box_action, discrete_space)

        self.env = env
        self.dict_observation = isinstance(env.observation_space, spaces.Dict)

    @staticmethod
    def get_spec(env_builder):
        """Describe the adapted observation and action spaces."""
        with closing(env_builder()) as adapter:
            env = adapter.env
            obs_space = env.observation_space
            if not isinstance(obs_space, spaces.Dict):
                obs_space = {"state": obs_space}

            obs_spec = {}
            for name, space in obs_space.items():
                obs_spec[name] = {"shape": space.shape, "dtype": space.dtype}

            space = env.action_space
            if isinstance(space, spaces.Discrete):
                action = {
                    "type": "discrete",
                    "shape": (),
                    "dtype": np.int64,
                    "n": int(space.n),
                }
            else:
                action = {
                    "type": "continuous",
                    "shape": space.shape,
                    "dtype": np.float32,
                    "low": np.asarray(space.low, dtype=np.float32),
                    "high": np.asarray(space.high, dtype=np.float32),
                }
            action_spec = {"action": action}

        return {"obs_spec": obs_spec, "action_spec": action_spec}

    def reset(self, seed=None, options=None):
        """Return the initial observation dictionary and reset info."""
        obs, info = self.env.reset(seed=seed, options=options)
        if not self.dict_observation:
            obs = {"state": obs}
        return obs, info

    def step(self, action):
        """Apply an action dictionary and return the next observation and outcome."""
        obs, reward, terminated, truncated, info = self.env.step(action["action"])
        if not self.dict_observation:
            obs = {"state": obs}
        return obs, reward, terminated, truncated, info

    def render(self):
        """Render the environment."""
        return self.env.render()

    def close(self):
        """Close the environment."""
        return self.env.close()
