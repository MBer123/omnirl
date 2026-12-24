from collections import deque
from contextlib import closing

import gym
import numpy as np

from omnirl.envs.base import BaseEnvAdapter


class EnvAdapter(BaseEnvAdapter):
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
        self.env = None
        self.id = id
        self.render_mode = render_mode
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

    @staticmethod
    def get_spec(env_builder):
        """Describe stacked RGB frames and discrete actions."""
        with closing(env_builder()) as adapter:
            env = adapter._get_env()
            obs_space = env.observation_space
            height, width, channels = obs_space.shape
            shape = (height, width, channels * adapter.frames.maxlen)
            obs_spec = {"state": {"shape": shape, "dtype": obs_space.dtype}}

            action_spec = {
                "action": {
                    "type": "discrete",
                    "shape": (),
                    "dtype": np.int64,
                    "n": int(env.action_space.n),
                },
            }

        return {"obs_spec": obs_spec, "action_spec": action_spec}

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
        obs = {"state": np.concatenate(self.frames, axis=-1)}
        return obs, {}

    def step(self, action):
        """Convert the legacy Gym step and append its raw RGB frame."""
        frame, reward, done, info = self.env.step(action["action"])
        self.frames.append(frame)
        self._episode_active = not done
        observation = np.concatenate(self.frames, axis=-1)
        return {"state": observation}, reward, bool(done), False, info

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
