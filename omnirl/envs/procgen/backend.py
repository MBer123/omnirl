from collections import deque
from functools import cached_property

import gym
import numpy as np
from gym import spaces

from omnirl.envs.base import BaseEnv, BaseEnvProvider


class EnvAdapter(BaseEnv):
    """
    Adapt a Procgen game and stack raw RGB frames along the channel axis.

    Args:
        id: Registered environment ID.
        render_mode: Render mode passed to the environment.
        distribution_mode: Procgen level distribution.
        num_stack: Number of RGB frames stacked along the channel axis.
    """

    def __init__(
        self,
        id: str,
        render_mode: str | None = None,
        distribution_mode: str = "hard",
        num_stack: int = 4,
    ):
        super().__init__(env=None)

        self.id = id
        self._render_mode = render_mode
        self.distribution_mode = distribution_mode

        self.frames = deque(maxlen=num_stack)
        self._level_options = {}
        self._episode_active = False

    def _get_env(self, seed=None):
        """Create the game for the requested level range on first use."""
        if self.env is None:
            self.env = gym.make(
                self.id,
                render_mode=self.render_mode,
                distribution_mode=self.distribution_mode,
                rand_seed=seed,
                **self._level_options,
            )
        return self.env

    @cached_property
    def observation_space(self):
        """Return the observation space for stacked uint8 RGB frames in [0, 255]."""
        env = self._get_env()
        height, width, channels = env.observation_space.shape
        shape = (height, width, channels * self.frames.maxlen)
        return spaces.Box(0, 255, shape=shape, dtype=np.uint8)

    @property
    def action_space(self):
        """Return the discrete action space, creating the game if needed."""
        return self._get_env().action_space

    @property
    def render_mode(self):
        """Return the configured render mode without creating the game."""
        return self._render_mode

    def reset(self, seed=None, options=None):
        """Reset the frame stack and select a level or range of levels."""
        level_options = {}
        if options and self.distribution_mode != "exploration":
            level_options = options.copy()

        levels_changed = level_options != self._level_options
        if seed is not None or levels_changed or self._episode_active:
            self.close()
            self._level_options = level_options

        frame = self._get_env(seed=seed).reset()
        self.frames.clear()
        self.frames.extend([frame] * self.frames.maxlen)
        self._episode_active = True
        return np.concatenate(self.frames, axis=-1), {}

    def step(self, action):
        """Convert the legacy Gym step and append its raw RGB frame."""
        frame, reward, done, info = self.env.step(action)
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
        self._level_options = {}
        self._episode_active = False


class EnvProvider(BaseEnvProvider):
    """Build and describe Procgen environments."""

    @staticmethod
    def build(backend_kwargs, role=None):
        """Build a Procgen environment for the requested role."""
        if role in {"collection", "specification"}:
            backend_kwargs = backend_kwargs.copy()
            backend_kwargs["render_mode"] = None

        return EnvAdapter(**backend_kwargs)

    @classmethod
    def get_spec(cls, backend_kwargs):
        """Describe the stacked observations and discrete actions of a game."""
        env = cls.build(backend_kwargs=backend_kwargs, role="specification")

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
