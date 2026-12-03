from collections import deque
from collections.abc import Sequence
from functools import cached_property

import gym
import numpy as np
from gym import spaces

from omnirl.envs.base import BaseEnv, BaseEnvProvider


class EnvAdapter(BaseEnv):
    """
    Adapt a Procgen game and stack normalized RGB frames along the channel axis.

    Args:
        env_id: Registered environment ID.
        render_mode: Render mode passed to the environment.
        distribution_mode: Procgen level distribution.
        num_stack: Number of RGB frames stacked along the channel axis.
        train_start_level: First level in the training range.
        train_num_levels: Number of training levels, or 0 for an unlimited range.
        eval_start_levels: First level in each evaluation range.
        eval_num_levels: Number of levels in each evaluation range.
    """

    def __init__(
        self,
        env_id: str,
        render_mode: str | None = None,
        distribution_mode: str = "hard",
        num_stack: int = 4,
        train_start_level: int = 0,
        train_num_levels: int = 500,
        eval_start_levels: Sequence[int] = (0, 1000),
        eval_num_levels: int = 100,
    ):
        super().__init__(env=None)

        self.env_id = env_id
        self._render_mode = render_mode
        self.distribution_mode = distribution_mode
        self.num_stack = num_stack
        self.train_start_level = train_start_level
        self.train_num_levels = train_num_levels
        self.eval_start_levels = tuple(eval_start_levels)
        self.eval_num_levels = eval_num_levels

        self.frames = deque(maxlen=num_stack)
        self._level = None
        self._episode_active = False

    def _make_env(self, level=None, seed=None):
        """Create a game on the training range or a single requested level."""
        kwargs = {"distribution_mode": self.distribution_mode, "rand_seed": seed}
        if self.distribution_mode != "exploration":
            kwargs["start_level"] = self.train_start_level if level is None else level
            kwargs["num_levels"] = self.train_num_levels if level is None else 1

        return gym.make(self.env_id, render_mode=self.render_mode, **kwargs)

    def _get_env(self):
        """Return the current game, creating the default game on first use."""
        if self.env is None:
            self.env = self._make_env()
        return self.env

    @cached_property
    def observation_space(self):
        """Return the observation space for channel-stacked RGB frames in [0, 1]."""
        env = self._get_env()
        height, width, channels = env.observation_space.shape
        shape = (height, width, channels * self.frames.maxlen)
        return spaces.Box(0.0, 1.0, shape=shape, dtype=np.float32)

    @property
    def action_space(self):
        """Return the discrete action space, creating the game if needed."""
        return self._get_env().action_space

    @property
    def render_mode(self):
        """Return the configured render mode without creating the game."""
        return self._render_mode

    def reset(self, seed=None, options=None):
        """Reset the frame stack, optionally selecting a single Procgen level."""
        level = None
        if options and self.distribution_mode != "exploration":
            level = options.get("start_level")

        if seed is not None or level != self._level or self._episode_active:
            self.close()
            self.env = self._make_env(level=level, seed=seed)
            self._level = level

        obs = self._get_env().reset()
        frame = obs.astype(np.float32) / 255.0
        self.frames.clear()
        self.frames.extend([frame] * self.frames.maxlen)
        self._episode_active = True
        return np.concatenate(self.frames, axis=-1), {}

    def step(self, action):
        """Convert the legacy Gym step and append its normalized RGB frame."""
        obs, reward, done, info = self.env.step(action)
        frame = obs.astype(np.float32) / 255.0
        self.frames.append(frame)
        self._episode_active = not done
        observation = np.concatenate(self.frames, axis=-1)
        return observation, reward, bool(done), False, info

    def render(self):
        """Render with the mode selected at construction."""
        return self.env.render(mode=self.render_mode)

    def close(self):
        """Close the game and clear the current level and episode status."""
        if self.env is not None:
            self.env.close()
            self.env = None
        self._level = None
        self._episode_active = False


class EnvProvider(BaseEnvProvider):
    """Build and describe Procgen environments."""

    @staticmethod
    def build(env_config, role=None):
        """Build a Procgen environment for the requested runtime role."""
        config = dict(env_config)
        env_id = config.pop("id")
        render_mode = config.pop("render_mode", None)

        if role in {"collection", "specification"}:
            render_mode = None

        return EnvAdapter(env_id, render_mode=render_mode, **config)

    @classmethod
    def get_spec(cls, env_config):
        """Describe the stacked observations and discrete actions of a game."""
        env = cls.build(env_config=env_config, role="specification")

        obs_space = env.observation_space
        state_dim = obs_space.shape
        state_dtype = obs_space.dtype
        action_dim = env.action_space.n

        env_spec = {
            "state_dim": state_dim,
            "action_dim": action_dim,
            "is_continuous": False,
        }
        env.close()

        return {
            "env_spec": env_spec,
            "state_spec": {**env_spec, "state_dtype": state_dtype},
            "action_spec": {**env_spec, "action_low": None, "action_high": None},
        }
