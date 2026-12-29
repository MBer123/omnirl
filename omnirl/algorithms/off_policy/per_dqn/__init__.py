"""DQN with prioritized experience replay components."""

from omnirl.algorithms.base.policy import DQNPolicy as Policy
from omnirl.buffers import PrioritizedReplayBuffer

from .learner import Learner

Memory = {"prioritized": PrioritizedReplayBuffer}

__all__ = ["Learner", "Memory", "Policy"]
