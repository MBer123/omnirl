"""Double DQN algorithm components."""

from omnirl.algorithms.base.policy import DQNPolicy as Policy
from omnirl.buffers import ReplayBuffer

from .learner import Learner

Memory = {"uniform": ReplayBuffer}

__all__ = ["Learner", "Memory", "Policy"]
