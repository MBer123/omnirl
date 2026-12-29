"""Configurable DQN with Double Q, dueling heads, prioritized replay and C51."""

from omnirl.algorithms.base.policy import DQNPolicy as Policy
from omnirl.buffers import PrioritizedReplayBuffer, ReplayBuffer

from .learner import Learner

Memory = {
    "uniform": ReplayBuffer,
    "prioritized": PrioritizedReplayBuffer,
}

__all__ = ["Learner", "Memory", "Policy"]
