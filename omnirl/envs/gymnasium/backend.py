from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from omnirl.envs.base import BaseEnv, BaseEnvProvider


class EnvAdapter(BaseEnv):
    """
    Build and adapt a Gymnasium environment.

    Args:
        env_id: Registered environment ID.
        render_mode: Render mode passed to the environment.
        one_hot_observation: Encode a bounded scalar integer Box as a one-hot vector.
        **kwargs: Additional options passed to gym.make.
    """

    def __init__(
        self,
        env_id: str,
        render_mode: str | None = None,
        one_hot_observation: bool = False,
        **kwargs: Any,
    ):
        env = gym.make(env_id, render_mode=render_mode, **kwargs)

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

        super().__init__(env)


class EnvProvider(BaseEnvProvider):
    """Build and describe Gymnasium environments."""

    @staticmethod
    def build(backend_kwargs, role=None):
        """Build a Gymnasium environment for the requested role."""
        backend_kwargs = backend_kwargs.copy()
        env_id = backend_kwargs.pop("id")
        render_mode = backend_kwargs.pop("render_mode", None)

        if role in {"collection", "specification"}:
            render_mode = None

        return EnvAdapter(env_id, render_mode=render_mode, **backend_kwargs)

    @classmethod
    def get_spec(cls, backend_kwargs):
        """Describe an environment without exposing Gymnasium spaces."""
        env = cls.build(backend_kwargs=backend_kwargs, role="specification")

        obs_shape = env.observation_space.shape
        state_dim = obs_shape[0] if len(obs_shape) == 1 else obs_shape
        state_dtype = env.observation_space.dtype

        if isinstance(env.action_space, spaces.Discrete):
            action_dim = env.action_space.n
            is_continuous = False
            action_low = None
            action_high = None
        else:
            action_dim = env.action_space.shape[0]
            is_continuous = True
            action_low = np.asarray(env.action_space.low, dtype=np.float32)
            action_high = np.asarray(env.action_space.high, dtype=np.float32)

        env_spec = {
            "state_dim": state_dim,
            "action_dim": action_dim,
            "is_continuous": is_continuous,
        }
        env.close()

        return {
            "env_spec": env_spec,
            "state_spec": {**env_spec, "state_dtype": state_dtype},
            "action_spec": {
                **env_spec,
                "action_high": action_high,
                "action_low": action_low,
            },
        }
